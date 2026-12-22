import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import CHECKPOINTS_DIR, DEVICE, SEED
from .dataset import EchoPretrainDataset, load_splits
from .models import SimLVSegResUNet3D, SimLVSegSuperImage


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def apply_temporal_and_spatiotemporal_mask(
    clips: torch.Tensor, mask_ratio: float = 0.6, spatial_block_prob: float = 0.3
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mask `mask_ratio` of frames per clip (temporal masking, SimLVSeg optimum = 0.60),
    and optionally mask a random spatial block on remaining frames for stronger SSL.
    Returns (masked_clips, bool_mask_of_masked_pixels_or_frames).
    """
    b, c, f, h, w = clips.shape
    masked = clips.clone()
    num_masked_frames = max(1, int(round(f * mask_ratio)))

    # Mask per sample in batch
    mask_indicator = torch.zeros((b, 1, f, 1, 1), device=clips.device, dtype=torch.bool)
    for i in range(b):
        chosen = torch.randperm(f, device=clips.device)[:num_masked_frames]
        masked[i, :, chosen, :, :] = 0.0
        mask_indicator[i, :, chosen, :, :] = True

        # Optional spatial block masking on unmasked frames
        if spatial_block_prob > 0 and random.random() < spatial_block_prob:
            bh = random.randint(h // 6, h // 3)
            bw = random.randint(w // 6, w // 3)
            top = random.randint(0, h - bh)
            left = random.randint(0, w - bw)
            masked[i, :, :, top : top + bh, left : left + bw] = 0.0

    return masked, mask_indicator


def main():
    parser = argparse.ArgumentParser(description="SimLVSeg Self-Supervised Pre-training")
    parser.add_argument("--arch", choices=["3d", "si"], default="3d")
    parser.add_argument("--encoder", type=str, default="tu-convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--clip-length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--mask-ratio", type=float, default=0.6)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-name", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    train_files, _, _, _ = load_splits()
    dataset = EchoPretrainDataset(
        train_files, clip_length=args.clip_length, stride=args.stride, augment=True
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    if args.arch == "3d":
        model = SimLVSegResUNet3D(in_channels=1, out_channels=1).to(DEVICE)
        save_name = args.save_name or "ssl_3d_best.pth"
    else:
        model = SimLVSegSuperImage(
            encoder_name=args.encoder,
            encoder_weights="imagenet",
            in_channels=3,
            out_channels=1,
            num_frames=args.clip_length,
        ).to(DEVICE)
        save_name = args.save_name or "ssl_si_best.pth"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    mse = nn.MSELoss()

    best_loss = float("inf")
    save_path = Path(CHECKPOINTS_DIR) / save_name

    print(
        f"[SSL] arch={args.arch} | F={args.clip_length}, T={args.stride} | "
        f"epochs={args.epochs} | bs={args.batch_size} | device={DEVICE}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"SSL Epoch {epoch}/{args.epochs}", leave=False)
        for step, clips in enumerate(pbar):
            clips = clips.to(DEVICE, non_blocking=True)
            masked_clips, _ = apply_temporal_and_spatiotemporal_mask(
                clips, mask_ratio=args.mask_ratio
            )

            model_in = masked_clips.repeat(1, 3, 1, 1, 1) if args.arch == "si" else masked_clips

            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                recon = torch.sigmoid(model(model_in))
                loss = mse(recon, clips) / args.grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_val = loss.item() * args.grad_accum
            running_loss += loss_val
            pbar.set_postfix(loss=f"{loss_val:.5f}")

        scheduler.step()
        avg_loss = running_loss / len(loader)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs} | SSL MSE: {avg_loss:.6f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

    print(f"[SSL] Done! Best MSE: {best_loss:.6f} saved to {save_path}")


if __name__ == "__main__":
    main()
