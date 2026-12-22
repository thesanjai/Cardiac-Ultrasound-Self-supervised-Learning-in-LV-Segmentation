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
    """Combined Dice + BCEWithLogits + Tversky/Focal-style loss for sharp LV boundaries."""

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


def compute_dice_score(
    pred_probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-6
) -> float:
    """Binary Dice Similarity Coefficient for a single 2D mask or batch."""
    pred_bin = (pred_probs >= threshold).float().reshape(-1)
    target_bin = targets.float().reshape(-1)
    intersection = (pred_bin * target_bin).sum()
    denom = pred_bin.sum() + target_bin.sum()
    return ((2.0 * intersection + smooth) / (denom + smooth)).item()
