import argparse
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import CHECKPOINTS_DIR, DEVICE, SEED
from .dataset import EchoSegDataset, build_tracings_index, load_splits
from .losses import (
    CompoundSegmentationLoss,
    SegmentationLoss,
    TemporalConsistencyLoss,
    compute_dice_score,
)
from .models import SimLVSegResUNet3D, SimLVSegSuperImage, TemporalStackUnetPP


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class ModelEMA:
    """Exponential Moving Average of model parameters for sharper, more stable Dice."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd[k]
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(model_v.detach(), alpha=1.0 - d)
            else:
                ema_v.copy_(model_v)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int, min_lr: float = 1e-6
):
    base_lr = optimizer.param_groups[0]["lr"]

    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = (epoch_idx - warmup_epochs) / max(1, epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr / base_lr, cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def validate(model, val_loader, arch: str) -> float:
    model.eval()
    dices = []
    for clips, masks, indices in val_loader:
        clips = clips.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        indices = indices.to(DEVICE, non_blocking=True)
        model_in = clips.repeat(1, 3, 1, 1, 1) if arch == "si" else clips

        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            if arch == "t25d":
                pred_logits = model(clips.squeeze(1)).squeeze(1)  # (B, H, W)
            else:
                out = model(model_in)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                logits = out.squeeze(1)  # (B, F, H, W)
                batch_idx = torch.arange(clips.shape[0], device=DEVICE)
                pred_logits = logits[batch_idx, indices]  # (B, H, W)
            pred_probs = torch.sigmoid(pred_logits)

        for i in range(clips.shape[0]):
            dices.append(compute_dice_score(pred_probs[i], masks[i]))
    return float(np.mean(dices))


def main():
    parser = argparse.ArgumentParser(description="SimLVSeg Weakly Supervised Segmentation (6 GB VRAM)")
    parser.add_argument("--arch", choices=["3d", "si", "t25d"], default="3d")
    parser.add_argument("--encoder", type=str, default="tu-convnextv2_tiny.fcmae_ft_in22k_in1k")
    parser.add_argument("--decoder-attn", type=str, default="scse")
    parser.add_argument("--use-scse", action="store_true", help="Enable 3D scSE attention")
    parser.add_argument("--use-mednext", action="store_true", help="Use MedNeXt 3D encoder blocks")
    parser.add_argument("--deep-supervision", action="store_true", help="Enable 3D deep supervision")
    parser.add_argument("--use-temporal-attn", action="store_true", help="Enable 2.5D temporal stem")
    parser.add_argument("--loss-mode", choices=["compound", "basic"], default="compound")
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--pretrained-ssl", type=str, default=None)
    parser.add_argument("--resume", "--resume-weights", dest="resume", type=str, default=None)
    parser.add_argument(
        "--init-best-val",
        type=float,
        default=None,
        help="Optional initial best Val Dice (e.g. 0.9300); auto-validated if omitted on resume",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--clip-length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--img-size", type=int, default=128, help="Input size for t25d (128 or 224)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-name", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    tracings_index = build_tracings_index()
    # Strict FileList.csv TRAIN / VAL separation; drop videos with < 2 traced frames
    train_files, val_files, _, _ = load_splits(tracings_index=tracings_index, min_tracings=2)

    train_ds = EchoSegDataset(
        train_files,
        tracings_index,
        clip_length=args.clip_length,
        stride=args.stride,
        is_train=True,
        augment=True,
        center_only=(args.arch == "t25d"),
        p_reverse=0.5,
    )
    val_ds = EchoSegDataset(
        val_files,
        tracings_index,
        clip_length=args.clip_length,
        stride=args.stride,
        is_train=False,
        augment=False,
        center_only=(args.arch == "t25d"),
        p_reverse=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.arch == "3d":
        model = SimLVSegResUNet3D(
            in_channels=1,
            out_channels=1,
            use_scse=args.use_scse,
            use_mednext=args.use_mednext,
            deep_supervision=args.deep_supervision,
        ).to(DEVICE)
        save_name = args.save_name or "seg_3d_best.pth"
    elif args.arch == "si":
        model = SimLVSegSuperImage(
            encoder_name=args.encoder,
            encoder_weights="imagenet",
            in_channels=3,
            out_channels=1,
            num_frames=args.clip_length,
            decoder_attention_type=args.decoder_attn if args.decoder_attn != "none" else None,
        ).to(DEVICE)
        save_name = args.save_name or "seg_si_best.pth"
    else:
        model = TemporalStackUnetPP(
            encoder_name=args.encoder,
            encoder_weights=True,
            in_channels=args.clip_length,
            out_channels=1,
            use_temporal_attn=args.use_temporal_attn,
            decoder_attention_type=args.decoder_attn if args.decoder_attn != "none" else None,
            img_size=args.img_size,
        ).to(DEVICE)
        save_name = args.save_name or "seg_t25d_best.pth"

    if args.pretrained_ssl:
        ssl_path = Path(args.pretrained_ssl)
        if not ssl_path.is_absolute():
            ssl_path = CHECKPOINTS_DIR / ssl_path
        state = torch.load(ssl_path, map_location=DEVICE, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[SEG] Loaded SSL weights from {ssl_path} (missing={len(missing)}, unexpected={len(unexpected)})")

    if args.resume:
        rpath = Path(args.resume)
        if not rpath.is_absolute():
            rpath = CHECKPOINTS_DIR / rpath
        rstate = torch.load(rpath, map_location=DEVICE, weights_only=True)
        model.load_state_dict(rstate, strict=True)
        print(f"[SEG] Resumed {len(rstate)} tensors (strict=True) from {rpath}")

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=True
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    if args.loss_mode == "compound":
        criterion = CompoundSegmentationLoss().to(DEVICE)
    else:
        criterion = SegmentationLoss(dice_weight=1.0, bce_weight=0.5).to(DEVICE)
    consistency_fn = TemporalConsistencyLoss().to(DEVICE)

    best_val_dice = 0.0
    if args.resume or args.init_best_val is not None:
        eval_init = ema.ema if ema is not None else model
        best_val_dice = validate(eval_init, val_loader, args.arch)
        if args.init_best_val is not None:
            best_val_dice = max(best_val_dice, float(args.init_best_val))
        print(f"[SEG] Initial baseline Val Dice before Epoch 1: {best_val_dice*100:.2f}%")
    save_path = Path(CHECKPOINTS_DIR) / save_name

    print(
        f"[SEG] arch={args.arch} | F={args.clip_length}, T={args.stride} | "
        f"loss={args.loss_mode} | ema={args.ema_decay} | ds={args.deep_supervision} | "
        f"train={len(train_ds)}, val={len(val_ds)} | bs={args.batch_size}x{args.grad_accum} | device={DEVICE}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"SEG Epoch {epoch}/{args.epochs}", leave=False)
        for step, (clips, masks, indices) in enumerate(pbar):
            clips = clips.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            indices = indices.to(DEVICE, non_blocking=True)
            model_in = clips.repeat(1, 3, 1, 1, 1) if args.arch == "si" else clips
            batch_idx = torch.arange(clips.shape[0], device=DEVICE)

            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                if args.arch == "t25d":
                    pred_logits = model(clips.squeeze(1)).squeeze(1)  # (B, H, W)
                    loss = criterion(pred_logits, masks)
                else:
                    out = model(model_in)
                    if isinstance(out, (list, tuple)):
                        pred_logits = [o.squeeze(1)[batch_idx, indices] for o in out]
                        main_logits_full = out[0].squeeze(1)
                    else:
                        main_logits_full = out.squeeze(1)
                        pred_logits = main_logits_full[batch_idx, indices]

                    loss = criterion(pred_logits, masks)

                    # Semi-supervised temporal consistency on unlabeled clip frames
                    if ema is not None and args.consistency_weight > 0:
                        with torch.no_grad():
                            t_out = ema.ema(model_in)
                            if isinstance(t_out, (list, tuple)):
                                t_out = t_out[0]
                            t_logits_full = t_out.squeeze(1)
                        loss = loss + args.consistency_weight * consistency_fn(
                            main_logits_full, t_logits_full
                        )

                loss = loss / args.grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            loss_val = loss.item() * args.grad_accum
            running_loss += loss_val
            pbar.set_postfix(loss=f"{loss_val:.4f}")

        scheduler.step()
        eval_model = ema.ema if ema is not None else model
        val_dice = validate(eval_model, val_loader, args.arch)
        avg_loss = running_loss / len(train_loader)
        elapsed = time.time() - t0

        marker = ""
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(eval_model.state_dict(), save_path)
            marker = "  <-- BEST"

        print(
            f"Epoch {epoch:03d}/{args.epochs} | Loss: {avg_loss:.4f} | "
            f"Val Dice: {val_dice*100:.2f}% | LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.1f}s{marker}"
        )

    print(f"[SEG] Done! Best Val Dice: {best_val_dice*100:.2f}% saved to {save_path}")


if __name__ == "__main__":
    main()
