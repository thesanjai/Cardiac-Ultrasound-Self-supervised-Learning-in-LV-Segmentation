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
    clips: torch.Tensor,
    mask_ratio: float = 0.6,
    spatial_block_prob: float = 0.5,
    num_spatial_blocks: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Dual Spatiotemporal FCMAE-style Masking:
      1. Temporal masking: zero `mask_ratio` of frames per clip (SimLVSeg optimum = 0.60).
      2. Spatial block masking: on remaining frames, randomly mask `num_spatial_blocks`
         rectangular patches with probability `spatial_block_prob`.
    Returns (masked_clips, pixel_mask_bool of shape (B, 1, F, H, W)).
    """
    b, c, f, h, w = clips.shape
    masked = clips.clone()
    num_masked_frames = max(1, int(round(f * mask_ratio)))

    pixel_mask = torch.zeros((b, 1, f, h, w), device=clips.device, dtype=torch.bool)
    for i in range(b):
        chosen = torch.randperm(f, device=clips.device)[:num_masked_frames]
        masked[i, :, chosen, :, :] = 0.0
        pixel_mask[i, :, chosen, :, :] = True

        if spatial_block_prob > 0 and random.random() < spatial_block_prob:
            for _ in range(num_spatial_blocks):
                bh = random.randint(h // 8, h // 3)
                bw = random.randint(w // 8, w // 3)
                top = random.randint(0, h - bh)
                left = random.randint(0, w - bw)
                masked[i, :, :, top : top + bh, left : left + bw] = 0.0
                pixel_mask[i, :, :, top : top + bh, left : left + bw] = True

    return masked, pixel_mask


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


def main():
    parser = argparse.ArgumentParser(description="SimLVSeg Self-Supervised Pre-training (6 GB VRAM)")
    parser.add_argument("--arch", choices=["3d", "si"], default="3d")
    parser.add_argument("--encoder", type=str, default="tu-convnextv2_tiny.fcmae_ft_in22k_in1k")
    parser.add_argument("--decoder-attn", type=str, default="scse")
    parser.add_argument("--use-scse", action="store_true", help="Enable 3D scSE attention")
    parser.add_argument("--use-mednext", action="store_true", help="Use MedNeXt 3D encoder blocks")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--clip-length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--mask-ratio", type=float, default=0.6)
    parser.add_argument("--spatial-block-prob", type=float, default=0.5)
    parser.add_argument("--masked-weight", type=float, default=2.0)
    parser.add_argument("--unmasked-weight", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None)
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
        model = SimLVSegResUNet3D(
            in_channels=1,
            out_channels=1,
            use_scse=args.use_scse,
            use_mednext=args.use_mednext,
            deep_supervision=False,
        ).to(DEVICE)
        save_name = args.save_name or "ssl_3d_best.pth"
    else:
        model = SimLVSegSuperImage(
            encoder_name=args.encoder,
            encoder_weights="imagenet",
            in_channels=3,
            out_channels=1,
            num_frames=args.clip_length,
            decoder_attention_type=args.decoder_attn if args.decoder_attn != "none" else None,
        ).to(DEVICE)
        save_name = args.save_name or "ssl_si_best.pth"

    if args.resume:
        rpath = Path(args.resume)
        if not rpath.is_absolute():
            rpath = CHECKPOINTS_DIR / rpath
        model.load_state_dict(torch.load(rpath, map_location=DEVICE, weights_only=True))
        print(f"[SSL] Resumed weights from {rpath}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        amsgrad=True,
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_loss = float("inf")
    save_path = Path(CHECKPOINTS_DIR) / save_name

    print(
        f"[SSL] arch={args.arch} | F={args.clip_length}, T={args.stride} | "
        f"epochs={args.epochs} (warmup={args.warmup_epochs}) | "
        f"bs={args.batch_size}x{args.grad_accum} | scse={args.use_scse} | device={DEVICE}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"SSL Epoch {epoch}/{args.epochs}", leave=False)
        for step, clips in enumerate(pbar):
            clips = clips.to(DEVICE, non_blocking=True)
            masked_clips, pixel_mask = apply_temporal_and_spatiotemporal_mask(
                clips,
                mask_ratio=args.mask_ratio,
                spatial_block_prob=args.spatial_block_prob,
            )

            model_in = masked_clips.repeat(1, 3, 1, 1, 1) if args.arch == "si" else masked_clips

            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                recon = torch.sigmoid(model(model_in))
                sq_err = (recon - clips) ** 2
                weights = torch.where(pixel_mask, args.masked_weight, args.unmasked_weight)
                loss = (sq_err * weights).mean() / args.grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
