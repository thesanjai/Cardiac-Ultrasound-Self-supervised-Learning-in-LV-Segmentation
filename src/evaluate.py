import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.signal import savgol_filter
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm

from .config import CHECKPOINTS_DIR, DEVICE, RESULTS_DIR
from .dataset import EchoEvalDataset, build_tracings_index, load_splits
from .losses import compute_dice_score
from .models import SimLVSegResUNet3D, SimLVSegSuperImage, TemporalStackUnetPP


def make_center_weights(clip_length: int, device: torch.device) -> torch.Tensor:
    """Triangular/Gaussian-like weights peaking at clip center to down-weight edge frames."""
    x = torch.linspace(-1.0, 1.0, clip_length, device=device)
    w = torch.exp(-1.5 * (x ** 2))
    return w.view(clip_length, 1, 1)


@torch.no_grad()
def predict_full_video(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W) on DEVICE
    arch: str,
    clip_length: int,
    stride: int,
    step: Optional[int] = None,
) -> torch.Tensor:
    """
    Sliding-window strided inference over a full video, returning probability map (T, H, W).
    For stride T > 1, sweeps all phase offsets [0..T-1] and blends overlapping windows.
    """
    _, total_frames, h, w = video.shape
    if step is None:
        step = max(1, clip_length // 2)

    prob_sum = torch.zeros((total_frames, h, w), device=DEVICE, dtype=torch.float32)
    weight_sum = torch.zeros((total_frames, 1, 1), device=DEVICE, dtype=torch.float32)
    center_w = make_center_weights(clip_length, DEVICE)

    span = (clip_length - 1) * stride + 1
    batch_clips = []
    batch_meta = []

    def flush_batch():
        if not batch_clips:
            return
        x = torch.stack(batch_clips, dim=0)  # (B, 1, F, H, W)
        if arch == "si":
            x = x.repeat(1, 3, 1, 1, 1)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            probs = torch.sigmoid(model(x)).squeeze(1)  # (B, F, H, W)
        for p, (indices, valid_mask) in zip(probs, batch_meta):
            for f_i, t_idx in enumerate(indices):
                if 0 <= t_idx < total_frames:
                    prob_sum[t_idx] += p[f_i] * center_w[f_i]
                    weight_sum[t_idx] += center_w[f_i]
        batch_clips.clear()
        batch_meta.clear()

    for phase in range(stride):
        starts = list(range(phase, max(phase + 1, total_frames - span + 1), step * stride))
        if not starts:
            starts = [0]
        last_possible = max(0, total_frames - span)
        if starts[-1] < last_possible:
            starts.append(last_possible)

        for s in starts:
            indices = [s + i * stride for i in range(clip_length)]
            clip = torch.zeros((1, clip_length, h, w), device=DEVICE, dtype=video.dtype)
            for out_i, t_idx in enumerate(indices):
                if 0 <= t_idx < total_frames:
                    clip[0, out_i] = video[0, t_idx]
            batch_clips.append(clip)
            batch_meta.append((indices, None))
            if len(batch_clips) >= 8:
                flush_batch()
    flush_batch()

    return prob_sum / weight_sum.clamp(min=1e-6)


@torch.no_grad()
def predict_full_video_t25d(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W) on DEVICE
    clip_length: int = 7,
    stride: int = 2,
    batch_size: int = 32,
) -> torch.Tensor:
    """Center-aligned per-frame inference for 2.5D Temporal-Stack U-Net++."""
    _, total_frames, h, w = video.shape
    half = clip_length // 2
    probs_out = torch.zeros((total_frames, h, w), device=DEVICE, dtype=torch.float32)

    batch_clips = []
    batch_t = []

    def flush():
        if not batch_clips:
            return
        x = torch.stack(batch_clips, dim=0)  # (B, F, H, W)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            p = torch.sigmoid(model(x)).squeeze(1)  # (B, H, W)
        for ti, pi in zip(batch_t, p):
            probs_out[ti] = pi
        batch_clips.clear()
        batch_t.clear()

    for t in range(total_frames):
        clip = torch.zeros((clip_length, h, w), device=DEVICE, dtype=video.dtype)
        for i in range(clip_length):
            src = t + (i - half) * stride
            if 0 <= src < total_frames:
                clip[i] = video[0, src]
        batch_clips.append(clip)
        batch_t.append(t)
        if len(batch_clips) >= batch_size:
            flush()
    flush()
    return probs_out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(values)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser(description="SimLVSeg Test Set Evaluation")
    parser.add_argument("--arch", choices=["3d", "si", "t25d", "ensemble"], default="3d")
    parser.add_argument("--ckpt-3d", type=str, default="seg_3d_best.pth")
    parser.add_argument("--ckpt-si", type=str, default="seg_si_best.pth")
    parser.add_argument("--ckpt-t25d", type=str, default="seg_t25d_best.pth")
    parser.add_argument("--encoder", type=str, default="tu-convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--encoder-t25d", type=str, default="tu-convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--clip-length-3d", type=int, default=32)
    parser.add_argument("--stride-3d", type=int, default=1)
    parser.add_argument("--clip-length-si", type=int, default=16)
    parser.add_argument("--stride-si", type=int, default=5)
    parser.add_argument("--clip-length-t25d", type=int, default=7)
    parser.add_argument("--stride-t25d", type=int, default=2)
    parser.add_argument("--weight-3d", type=float, default=0.35)
    parser.add_argument("--weight-t25d", type=float, default=0.65)
    args = parser.parse_args()

    _, _, test_files, file_list_df = load_splits()
    tracings_index = build_tracings_index()
    eval_ds = EchoEvalDataset(test_files, file_list_df, tracings_index)

    model_3d = None
    model_si = None
    model_t25d = None
    if args.arch in ("3d", "ensemble"):
        model_3d = SimLVSegResUNet3D(in_channels=1, out_channels=1).to(DEVICE)
        p3d = CHECKPOINTS_DIR / args.ckpt_3d
        model_3d.load_state_dict(torch.load(p3d, map_location=DEVICE, weights_only=True))
        model_3d.eval()
        print(f"Loaded 3D model from {p3d}")

    if args.arch == "si":
        model_si = SimLVSegSuperImage(
            encoder_name=args.encoder,
            encoder_weights=None,
            in_channels=3,
            out_channels=1,
            num_frames=args.clip_length_si,
        ).to(DEVICE)
        psi = CHECKPOINTS_DIR / args.ckpt_si
        model_si.load_state_dict(torch.load(psi, map_location=DEVICE, weights_only=True))
        model_si.eval()
        print(f"Loaded SI model from {psi}")

    if args.arch in ("t25d", "ensemble"):
        model_t25d = TemporalStackUnetPP(
            encoder_name=args.encoder_t25d,
            encoder_weights=None,
            in_channels=args.clip_length_t25d,
            out_channels=1,
        ).to(DEVICE)
        pt25 = CHECKPOINTS_DIR / args.ckpt_t25d
        model_t25d.load_state_dict(torch.load(pt25, map_location=DEVICE, weights_only=True))
        model_t25d.eval()
        print(f"Loaded T25D model from {pt25}")

    overall_dices, ed_dices, es_dices = [], [], []
    true_efs, pred_efs_raw, pred_efs_smooth = [], [], []

    for i in tqdm(range(len(eval_ds)), desc=f"Evaluating ({args.arch})"):
        item = eval_ds[i]
        if item is None:
            continue

        video = item["video"].to(DEVICE)  # (1, T, H, W)
        true_masks = item["true_masks"].to(DEVICE)  # (2, H, W)
        mask_indices = item["mask_indices"]
        true_ef = item["true_ef"]

        if args.arch == "3d":
            probs = predict_full_video(model_3d, video, "3d", args.clip_length_3d, args.stride_3d)
        elif args.arch == "si":
            probs = predict_full_video(model_si, video, "si", args.clip_length_si, args.stride_si)
        elif args.arch == "t25d":
            probs = predict_full_video_t25d(model_t25d, video, args.clip_length_t25d, args.stride_t25d)
        else:
            p3 = predict_full_video(model_3d, video, "3d", args.clip_length_3d, args.stride_3d)
            pt = predict_full_video_t25d(model_t25d, video, args.clip_length_t25d, args.stride_t25d)
            probs = args.weight_3d * p3 + args.weight_t25d * pt

        # Dice on the 2 annotated frames (larger true mask = ED, smaller = ES)
        d0 = compute_dice_score(probs[mask_indices[0]], true_masks[0])
        d1 = compute_dice_score(probs[mask_indices[1]], true_masks[1])
        if true_masks[0].sum() >= true_masks[1].sum():
            ed_dices.append(d0)
            es_dices.append(d1)
        else:
            ed_dices.append(d1)
            es_dices.append(d0)
        overall_dices.append(0.5 * (d0 + d1))

        # EF calculation from predicted LV area curve (Vol ~ A^1.5 with boundary trim + P95/P5)
        areas = (probs >= 0.5).sum(dim=(1, 2)).cpu().numpy().astype(np.float64)
        a_ed_raw, a_es_raw = areas.max(), areas.min()
        ef_raw = 100.0 * (a_ed_raw - a_es_raw) / a_ed_raw if a_ed_raw > 0 else 0.0

        a_trim = areas[4:-4] if len(areas) > 16 else areas
        if len(a_trim) >= 9:
            a_trim = savgol_filter(a_trim, window_length=9, polyorder=2)
        vols = np.maximum(a_trim, 1.0) ** 1.5
        v_ed, v_es = np.percentile(vols, 95), np.percentile(vols, 5)
        ef_s = 100.0 * (v_ed - v_es) / v_ed if v_ed > 0 else 0.0

        true_efs.append(true_ef)
        pred_efs_raw.append(ef_raw)
        pred_efs_smooth.append(ef_s)

    overall_arr = np.array(overall_dices) * 100.0
    ed_arr = np.array(ed_dices) * 100.0
    es_arr = np.array(es_dices) * 100.0

    ci_all = bootstrap_ci(overall_arr)
    ci_ed = bootstrap_ci(ed_arr)
    ci_es = bootstrap_ci(es_arr)

    mae_raw = mean_absolute_error(true_efs, pred_efs_raw)
    mae_smooth = mean_absolute_error(true_efs, pred_efs_smooth)
    r_smooth = float(np.corrcoef(true_efs, pred_efs_smooth)[0, 1])

    summary = {
        "arch": args.arch,
        "num_test_videos": len(overall_dices),
        "overall_dice_pct": round(float(overall_arr.mean()), 2),
        "overall_dice_95ci": [round(ci_all[0], 2), round(ci_all[1], 2)],
        "ed_dice_pct": round(float(ed_arr.mean()), 2),
        "ed_dice_95ci": [round(ci_ed[0], 2), round(ci_ed[1], 2)],
        "es_dice_pct": round(float(es_arr.mean()), 2),
        "es_dice_95ci": [round(ci_es[0], 2), round(ci_es[1], 2)],
        "ef_mae_raw": round(float(mae_raw), 3),
        "ef_mae_smooth": round(float(mae_smooth), 3),
        "ef_pearson_r": round(r_smooth, 4),
    }

    out_path = RESULTS_DIR / f"eval_{args.arch}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
