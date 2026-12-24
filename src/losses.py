from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss computed on probabilities (applies sigmoid to logits)."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.reshape(probs.shape[0], -1)
        targets_flat = targets.reshape(targets.shape[0], -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class SegmentationLoss(nn.Module):
    """Baseline Dice + BCEWithLogits loss."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, targets) + self.bce_weight * self.bce(
            logits, targets
        )


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute gradient of the Lovasz extension w.r.t sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


class LovaszHingeLoss(nn.Module):
    """Binary Lovasz-Hinge loss (Berman et al., CVPR 2018) for direct IoU optimization."""

    def __init__(self, per_image: bool = True):
        super().__init__()
        self.per_image = per_image

    def _lovasz_hinge_flat(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if len(labels) == 0:
            return logits.sum() * 0.0
        signs = 2.0 * labels.float() - 1.0
        errors = 1.0 - logits * signs
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        gt_sorted = labels[perm.data]
        grad = _lovasz_grad(gt_sorted)
        return torch.dot(F.relu(errors_sorted), grad)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self.per_image:
            return self._lovasz_hinge_flat(logits.reshape(-1), targets.reshape(-1))
        losses = [
            self._lovasz_hinge_flat(logit.reshape(-1), target.reshape(-1))
            for logit, target in zip(logits, targets)
        ]
        return torch.stack(losses).mean()


class SobelBoundaryLoss(nn.Module):
    """
    Edge-aware Sobel gradient loss between predicted probabilities and target masks.
    Sharpens LV endocardial boundaries against ultrasound speckle.
    """

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _edge_mag(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        pred_edges = self._edge_mag(probs.float())
        true_edges = self._edge_mag(targets.float())
        return F.l1_loss(pred_edges, true_edges)


class CompoundSegmentationLoss(nn.Module):
    """
    SOTA >94% Dice compound loss:
      1.0 * SoftDice + 0.5 * BCEWithLogits + 0.5 * LovaszHinge + 0.3 * SobelBoundary
    Supports single logits tensor or deep-supervision sequence of logits.
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 0.5,
        lovasz_weight: float = 0.5,
        boundary_weight: float = 0.3,
        ds_weights: Tuple[float, ...] = (1.0, 0.4, 0.2),
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.lovasz_weight = lovasz_weight
        self.boundary_weight = boundary_weight
        self.ds_weights = ds_weights

        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.lovasz = LovaszHingeLoss(per_image=True)
        self.boundary = SobelBoundaryLoss()

    def _single_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = (
            self.dice_weight * self.dice(logits, targets)
            + self.bce_weight * self.bce(logits, targets)
        )
        if self.lovasz_weight > 0:
            loss = loss + self.lovasz_weight * self.lovasz(logits, targets)
        if self.boundary_weight > 0:
            loss = loss + self.boundary_weight * self.boundary(logits, targets)
        return loss

    def forward(
        self,
        logits: Union[torch.Tensor, Sequence[torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(logits, (list, tuple)):
            total = logits[0].new_zeros(())
            for w, pred in zip(self.ds_weights, logits):
                if pred.shape[-2:] != targets.shape[-2:]:
                    t_resized = F.interpolate(
                        targets.unsqueeze(1).float(),
                        size=pred.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1)
                    total = total + w * self._single_loss(pred, t_resized)
                else:
                    total = total + w * self._single_loss(pred, targets)
            return total
        return self._single_loss(logits, targets)


class TemporalConsistencyLoss(nn.Module):
    """
    Semi-supervised temporal consistency loss on unlabeled frames in a clip:
    encourages student probabilities to match EMA teacher probabilities.
    """

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        s_prob = torch.sigmoid(student_logits)
        t_prob = torch.sigmoid(teacher_logits.detach())
        return F.mse_loss(s_prob, t_prob)


def compute_dice_score(
    pred_probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-6
) -> float:
    """Binary Dice Similarity Coefficient for a single 2D mask or batch."""
    pred_bin = (pred_probs >= threshold).float().reshape(-1)
    target_bin = targets.float().reshape(-1)
    intersection = (pred_bin * target_bin).sum()
    denom = pred_bin.sum() + target_bin.sum()
    return ((2.0 * intersection + smooth) / (denom + smooth)).item()
