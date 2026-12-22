import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import CHECKPOINTS_DIR, DEVICE, SEED
from .dataset import EchoSegDataset, build_tracings_index, load_splits
from .losses import SegmentationLoss, compute_dice_score
from .models import SimLVSegResUNet3D, SimLVSegSuperImage, TemporalStackUnetPP


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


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
                logits = model(model_in).squeeze(1)  # (B, F, H, W)
                batch_idx = torch.arange(clips.shape[0], device=DEVICE)
                pred_logits = logits[batch_idx, indices]  # (B, H, W)
            pred_probs = torch.sigmoid(pred_logits)

        for i in range(clips.shape[0]):
            dices.append(compute_dice_score(pred_probs[i], masks[i]))
    return float(np.mean(dices))


def main():
    parser = argparse.ArgumentParser(description="SimLVSeg Weakly Supervised Segmentation")
    parser.add_argument("--arch", choices=["3d", "si", "t25d"], default="3d")
    parser.add_argument("--encoder", type=str, default="tu-convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--pretrained-ssl", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--clip-length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-name", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    train_files, val_files, _, _ = load_splits()
    tracings_index = build_tracings_index()

    train_ds = EchoSegDataset(
        train_files,
        tracings_index,
        clip_length=args.clip_length,
        stride=args.stride,
        is_train=True,
        augment=True,
        center_only=(args.arch == "t25d"),
    )
    val_ds = EchoSegDataset(
        val_files,
        tracings_index,
        clip_length=args.clip_length,
        stride=args.stride,
        is_train=False,
        augment=False,
        center_only=(args.arch == "t25d"),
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
        model = SimLVSegResUNet3D(in_channels=1, out_channels=1).to(DEVICE)
        save_name = args.save_name or "seg_3d_best.pth"
    elif args.arch == "si":
        model = SimLVSegSuperImage(
            encoder_name=args.encoder,
            encoder_weights="imagenet",
            in_channels=3,
            out_channels=1,
            num_frames=args.clip_length,
        ).to(DEVICE)
        save_name = args.save_name or "seg_si_best.pth"
    else:
        model = TemporalStackUnetPP(
            encoder_name=args.encoder,
            encoder_weights=True,
            in_channels=args.clip_length,
            out_channels=1,
        ).to(DEVICE)
        save_name = args.save_name or "seg_t25d_best.pth"

    if args.pretrained_ssl:
        ssl_path = Path(args.pretrained_ssl)
        if not ssl_path.is_absolute():
            ssl_path = CHECKPOINTS_DIR / ssl_path
        state = torch.load(ssl_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        print(f"[SEG] Loaded SSL weights from {ssl_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    criterion = SegmentationLoss(dice_weight=1.0, bce_weight=0.5)

    best_val_dice = 0.0
    save_path = Path(CHECKPOINTS_DIR) / save_name

    print(
        f"[SEG] arch={args.arch} | F={args.clip_length}, T={args.stride} | "
        f"train={len(train_ds)} samples, val={len(val_ds)} samples | device={DEVICE}"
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

            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                if args.arch == "t25d":
                    pred_logits = model(clips.squeeze(1)).squeeze(1)  # (B, H, W)
                else:
                    logits = model(model_in).squeeze(1)  # (B, F, H, W)
                    batch_idx = torch.arange(clips.shape[0], device=DEVICE)
                    pred_logits = logits[batch_idx, indices]  # (B, H, W)
                loss = criterion(pred_logits, masks) / args.grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_val = loss.item() * args.grad_accum
            running_loss += loss_val
            pbar.set_postfix(loss=f"{loss_val:.4f}")

        scheduler.step()
        val_dice = validate(model, val_loader, args.arch)
        avg_loss = running_loss / len(train_loader)
        elapsed = time.time() - t0

        marker = ""
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), save_path)
            marker = "  <-- BEST"

        print(
            f"Epoch {epoch:03d}/{args.epochs} | Loss: {avg_loss:.4f} | "
            f"Val Dice: {val_dice*100:.2f}% | LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.1f}s{marker}"
        )

    print(f"[SEG] Done! Best Val Dice: {best_val_dice*100:.2f}% saved to {save_path}")


if __name__ == "__main__":
    main()
