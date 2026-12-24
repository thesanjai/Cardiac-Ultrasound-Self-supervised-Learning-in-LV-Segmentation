import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.ndimage import binary_fill_holes, label as cc_label
from scipy.signal import savgol_filter
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm

from .config import CHECKPOINTS_DIR, DEVICE, RESULTS_DIR
from .dataset import EchoEvalDataset, build_tracings_index, load_splits
from .ef_estimator import EF_METHODS, compute_ef_from_curves, mask_to_simpson_volume
from .losses import compute_dice_score
from .models import SimLVSegResUNet3D, SimLVSegSuperImage, TemporalStackUnetPP


def make_center_weights(clip_length: int, device: torch.device) -> torch.Tensor:
    """Gaussian-like weights peaking at clip center to down-weight edge frames."""
    x = torch.linspace(-1.0, 1.0, clip_length, device=device)
    w = torch.exp(-1.5 * (x ** 2))
    return w.view(clip_length, 1, 1)


def postprocess_binary_mask(mask_bin: np.ndarray) -> np.ndarray:
    """
    Apply hole filling + Largest Connected Component (LCC) to a 2D binary mask.
    Keeps the largest foreground blob if non-empty.
    """
    filled = binary_fill_holes(mask_bin > 0)
    labeled, num_features = cc_label(filled)
    if num_features <= 1:
        return filled.astype(np.float32)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background
    largest_id = int(counts.argmax())
    return (labeled == largest_id).astype(np.float32)


def postprocess_probs_2d(prob: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Apply binary_fill_holes + LCC to a 2D probability map and return a binary tensor."""
    mask_np = (prob.detach().cpu().numpy() >= threshold).astype(np.uint8)
    clean_np = postprocess_binary_mask(mask_np)
    return torch.from_numpy(clean_np).to(prob.device)


def postprocess_probs_video(probs: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Apply binary_fill_holes + LCC frame-by-frame to a (T, H, W) probability map."""
    probs_np = (probs.detach().cpu().numpy() >= threshold).astype(np.uint8)
    out = np.stack([postprocess_binary_mask(probs_np[t]) for t in range(probs_np.shape[0])], axis=0)
    return torch.from_numpy(out).to(probs.device)


@torch.no_grad()
def _predict_full_video_single(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W) on DEVICE
    arch: str,
    clip_length: int,
    stride: int,
    step: Optional[int] = None,
) -> torch.Tensor:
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
            out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            probs = torch.sigmoid(out).squeeze(1)  # (B, F, H, W)
        for p, indices in zip(probs, batch_meta):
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
            batch_meta.append(indices)
            if len(batch_clips) >= 8:
                flush_batch()
    flush_batch()

    return prob_sum / weight_sum.clamp(min=1e-6)


@torch.no_grad()
def predict_full_video(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W) on DEVICE
    arch: str,
    clip_length: int,
    stride: int,
    step: Optional[int] = None,
    tta: bool = False,
) -> torch.Tensor:
    """
    Sliding-window strided inference over a full video, returning probability map (T, H, W).
    When tta=True, averages original + horizontal-flip predictions.
    """
    probs = _predict_full_video_single(model, video, arch, clip_length, stride, step=step)
    if not tta:
        return probs

    video_flip = torch.flip(video, dims=[-1])
    probs_flip = torch.flip(
        _predict_full_video_single(model, video_flip, arch, clip_length, stride, step=step),
        dims=[-1],
    )
    return 0.5 * (probs + probs_flip)


@torch.no_grad()
def _predict_full_video_t25d_single(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W) on DEVICE
    clip_length: int = 7,
    stride: int = 2,
    batch_size: int = 32,
) -> torch.Tensor:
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


@torch.no_grad()
def predict_full_video_t25d(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W) on DEVICE
    clip_length: int = 7,
    stride: int = 2,
    batch_size: int = 32,
    tta: bool = False,
) -> torch.Tensor:
    """
    Center-aligned per-frame inference for 2.5D Temporal-Stack U-Net++.
    When tta=True, averages original + horizontal-flip + temporal-shift (-1, 0, +1) smoothing.
    """
    probs = _predict_full_video_t25d_single(model, video, clip_length, stride, batch_size)
    if not tta:
        return probs

    video_flip = torch.flip(video, dims=[-1])
    probs_flip = torch.flip(
        _predict_full_video_t25d_single(model, video_flip, clip_length, stride, batch_size),
        dims=[-1],
    )
    avg = 0.5 * (probs + probs_flip)
    if avg.shape[0] >= 3:
        prev_f = torch.cat([avg[:1], avg[:-1]], dim=0)
        next_f = torch.cat([avg[1:], avg[-1:]], dim=0)
        avg = 0.70 * avg + 0.15 * prev_f + 0.15 * next_f
    return avg


def _extract_center_clip_3d(
    video: torch.Tensor,  # (1, T, H, W)
    center_t: int,
    clip_length: int,
    stride: int,
) -> tuple[torch.Tensor, int]:
    """Extract deterministic center-aligned clip (1, F, H, W) matching Base_paper/dataset.py."""
    _, total_frames, h, w = video.shape
    pos = clip_length // 2
    clip = torch.zeros((1, clip_length, h, w), device=video.device, dtype=video.dtype)
    for i in range(clip_length):
        src = center_t + (i - pos) * stride
        if 0 <= src < total_frames:
            clip[0, i] = video[0, src]
    return clip, pos


def _extract_center_clip_t25d(
    video: torch.Tensor,  # (1, T, H, W)
    center_t: int,
    clip_length: int,
    stride: int,
) -> torch.Tensor:
    """Extract deterministic center-aligned 2.5D stack (F, H, W)."""
    _, total_frames, h, w = video.shape
    half = clip_length // 2
    clip = torch.zeros((clip_length, h, w), device=video.device, dtype=video.dtype)
    for i in range(clip_length):
        src = center_t + (i - half) * stride
        if 0 <= src < total_frames:
            clip[i] = video[0, src]
    return clip


@torch.no_grad()
def predict_center_frames_3d(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W)
    mask_indices: torch.Tensor,  # (K,)
    arch: str,
    clip_length: int,
    stride: int,
    tta: bool = False,
) -> torch.Tensor:
    """
    Deterministic center-aligned clip inference for annotated frames (K, H, W).
    With tta=True, averages HFlip + temporal-offset shifts (when stride==1).
    """
    _, total_frames, _, _ = video.shape
    pos = clip_length // 2

    def run_batch(clips_list: list[torch.Tensor], read_positions: list[int]) -> torch.Tensor:
        x = torch.stack(clips_list, dim=0)  # (N, 1, F, H, W)
        if arch == "si":
            x = x.repeat(1, 3, 1, 1, 1)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            probs = torch.sigmoid(out).squeeze(1)  # (N, F, H, W)
        idx_t = torch.arange(len(read_positions), device=probs.device)
        pos_t = torch.tensor(read_positions, device=probs.device, dtype=torch.long)
        return probs[idx_t, pos_t]  # (N, H, W)

    base_clips = []
    base_pos = []
    for t in mask_indices.tolist():
        c, p = _extract_center_clip_3d(video, int(t), clip_length, stride)
        base_clips.append(c)
        base_pos.append(p)

    probs_orig = run_batch(base_clips, base_pos)
    if not tta:
        return probs_orig

    flip_clips = [torch.flip(c, dims=[-1]) for c in base_clips]
    probs_flip = torch.flip(run_batch(flip_clips, base_pos), dims=[-1])
    avg = 0.5 * (probs_orig + probs_flip)

    if stride == 1 and pos - 1 >= 0 and pos + 1 < clip_length and total_frames >= 3:
        shift_clips = []
        shift_pos = []
        for t in mask_indices.tolist():
            t_int = int(t)
            c_m1, _ = _extract_center_clip_3d(video, t_int - 1, clip_length, stride)
            c_p1, _ = _extract_center_clip_3d(video, t_int + 1, clip_length, stride)
            shift_clips.extend([c_m1, c_p1])
            shift_pos.extend([pos + 1, pos - 1])
        s_probs = run_batch(shift_clips, shift_pos)
        s_m1 = s_probs[0::2]
        s_p1 = s_probs[1::2]
        avg = 0.70 * avg + 0.15 * s_m1 + 0.15 * s_p1

    return avg


@torch.no_grad()
def predict_center_frames_t25d(
    model: torch.nn.Module,
    video: torch.Tensor,  # (1, T, H, W)
    mask_indices: torch.Tensor,  # (K,)
    clip_length: int,
    stride: int,
    tta: bool = False,
) -> torch.Tensor:
    """
    Deterministic center-aligned 2.5D inference for annotated frames (K, H, W).
    With tta=True, averages HFlip + temporal-shift (-1, 0, +1) predictions.
    """
    _, total_frames, _, _ = video.shape

    def run_batch(clips_list: list[torch.Tensor]) -> torch.Tensor:
        x = torch.stack(clips_list, dim=0)  # (N, F, H, W)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            return torch.sigmoid(model(x)).squeeze(1)  # (N, H, W)

    base_clips = [_extract_center_clip_t25d(video, int(t), clip_length, stride) for t in mask_indices.tolist()]
    probs_orig = run_batch(base_clips)
    if not tta:
        return probs_orig

    flip_clips = [torch.flip(c, dims=[-1]) for c in base_clips]
    probs_flip = torch.flip(run_batch(flip_clips), dims=[-1])
    avg = 0.5 * (probs_orig + probs_flip)

    if total_frames >= 3:
        shift_clips = []
        for t in mask_indices.tolist():
            t_int = int(t)
            t_m1 = max(0, t_int - 1)
            t_p1 = min(total_frames - 1, t_int + 1)
            shift_clips.append(_extract_center_clip_t25d(video, t_m1, clip_length, stride))
            shift_clips.append(_extract_center_clip_t25d(video, t_p1, clip_length, stride))
        s_probs = run_batch(shift_clips)
        s_flip = torch.flip(run_batch([torch.flip(c, dims=[-1]) for c in shift_clips]), dims=[-1])
        s_avg = 0.5 * (s_probs + s_flip)
        avg = 0.70 * avg + 0.15 * s_avg[0::2] + 0.15 * s_avg[1::2]

    return avg


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(values)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _load_ckpt_compat(model: torch.nn.Module, ckpt_path: Path):
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()


def _predict_sliding_probs(
    video: torch.Tensor,
    args,
    model_3d,
    model_t25d,
    model_t25d2,
    model_si,
    weights: tuple[float, float, float, float],
) -> torch.Tensor:
    w3, wt1, wt2, ws = weights
    if args.arch == "3d":
        return predict_full_video(
            model_3d, video, "3d", args.clip_length_3d, args.stride_3d, tta=args.tta
        )
    if args.arch == "si":
        return predict_full_video(
            model_si, video, "si", args.clip_length_si, args.stride_si, tta=args.tta
        )
    if args.arch == "t25d":
        return predict_full_video_t25d(
            model_t25d, video, args.clip_length_t25d, args.stride_t25d, tta=args.tta
        )
    p3 = predict_full_video(
        model_3d, video, "3d", args.clip_length_3d, args.stride_3d, tta=args.tta
    )
    pt1 = predict_full_video_t25d(
        model_t25d, video, args.clip_length_t25d, args.stride_t25d, tta=args.tta
    )
    probs = w3 * p3 + wt1 * pt1
    if model_t25d2 is not None and wt2 > 0:
        pt2 = predict_full_video_t25d(
            model_t25d2, video, args.clip_length_t25d2, args.stride_t25d2, tta=args.tta
        )
        probs = probs + wt2 * pt2
    if model_si is not None and ws > 0:
        psi = predict_full_video(
            model_si, video, "si", args.clip_length_si, args.stride_si, tta=args.tta
        )
        probs = probs + ws * psi
    return probs


def eval_ef_val_ablation(
    val_ds: EchoEvalDataset,
    model_3d,
    model_t25d,
    model_t25d2,
    model_si,
    weights: tuple[float, float, float, float],
    threshold: float,
    use_postprocess: bool,
    args,
):
    """
    Single-pass VAL inference computing both area and Simpson volume curves per frame,
    then comparing all candidate EF formulas in milliseconds -> results/val_ef_ablation.json.
    """
    true_efs = []
    curves = []  # (areas, simpson_vols, fps)
    for i in tqdm(range(len(val_ds)), desc="VAL EF Ablation (single pass)"):
        item = val_ds[i]
        if item is None:
            continue
        video = item["video"].to(DEVICE)
        probs = _predict_sliding_probs(
            video, args, model_3d, model_t25d, model_t25d2, model_si, weights
        )
        if use_postprocess:
            bin_video = postprocess_probs_video(probs, threshold=threshold)
        else:
            bin_video = (probs >= threshold).to(torch.uint8)
        masks_np = bin_video.cpu().numpy()
        areas = masks_np.sum(axis=(1, 2)).astype(np.float64)
        simpson_vols = np.array(
            [mask_to_simpson_volume(masks_np[t]) for t in range(masks_np.shape[0])],
            dtype=np.float64,
        )
        fps = 50.0
        stem = item["video_name"]
        if stem in val_ds.file_list_df.index and "FPS" in val_ds.file_list_df.columns:
            fps = float(val_ds.file_list_df.loc[stem]["FPS"])
        true_efs.append(float(item["true_ef"]))
        curves.append((areas, simpson_vols, fps))

    results = {}
    best_method = None
    best_mae = float("inf")
    true_arr = np.array(true_efs, dtype=np.float64)

    for method in EF_METHODS:
        preds = np.array(
            [compute_ef_from_curves(a, sv, method=method, fps=fps) for a, sv, fps in curves],
            dtype=np.float64,
        )
        mae = float(mean_absolute_error(true_arr, preds))
        rmse = float(np.sqrt(np.mean((true_arr - preds) ** 2)))
        r = float(np.corrcoef(true_arr, preds)[0, 1])
        results[method] = {
            "ef_mae": round(mae, 3),
            "ef_rmse": round(rmse, 3),
            "ef_pearson_r": round(r, 4),
        }
        if mae < best_mae:
            best_mae = mae
            best_method = method

    out = {
        "num_val_videos": len(true_efs),
        "weights": {"3d": weights[0], "t25d": weights[1], "t25d2": weights[2], "si": weights[3]},
        "threshold": threshold,
        "postprocess": use_postprocess,
        "tta": args.tta,
        "methods": results,
        "winner": best_method,
        "winner_ef_mae": round(best_mae, 3),
    }
    out_path = RESULTS_DIR / "val_ef_ablation.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== VAL EF ABLATION ===")
    print(json.dumps(out, indent=2))
    print(f"Saved to {out_path}")
    return out


def calibrate_on_val(
    val_ds: EchoEvalDataset,
    model_3d,
    model_t25d,
    model_t25d2,
    model_si,
    args,
) -> tuple[tuple[float, float, float, float], float, bool]:
    """
    Tune ensemble blend weights, threshold, and (in center mode) postprocess on VAL split ONLY.
    Returns ((w_3d, w_t25d, w_t25d2, w_si), best_threshold, best_postprocess).
    """
    cached = []
    for i in tqdm(range(len(val_ds)), desc=f"Calibrating on VAL ({args.eval_mode})"):
        item = val_ds[i]
        if item is None:
            continue
        video = item["video"].to(DEVICE)
        true_masks = item["true_masks"]  # CPU (2, H, W)
        idx = item["mask_indices"]

        if args.eval_mode == "center":
            p3 = (
                predict_center_frames_3d(
                    model_3d, video, idx, "3d", args.clip_length_3d, args.stride_3d, tta=args.tta
                ).cpu()
                if model_3d is not None
                else None
            )
            pt1 = (
                predict_center_frames_t25d(
                    model_t25d, video, idx, args.clip_length_t25d, args.stride_t25d, tta=args.tta
                ).cpu()
                if model_t25d is not None
                else None
            )
            pt2 = (
                predict_center_frames_t25d(
                    model_t25d2, video, idx, args.clip_length_t25d2, args.stride_t25d2, tta=args.tta
                ).cpu()
                if model_t25d2 is not None
                else None
            )
            psi = (
                predict_center_frames_3d(
                    model_si, video, idx, "si", args.clip_length_si, args.stride_si, tta=args.tta
                ).cpu()
                if model_si is not None
                else None
            )
        else:
            p3 = (
                predict_full_video(
                    model_3d, video, "3d", args.clip_length_3d, args.stride_3d, tta=args.tta
                )[idx].cpu()
                if model_3d is not None
                else None
            )
            pt1 = (
                predict_full_video_t25d(
                    model_t25d, video, args.clip_length_t25d, args.stride_t25d, tta=args.tta
                )[idx].cpu()
                if model_t25d is not None
                else None
            )
            pt2 = (
                predict_full_video_t25d(
                    model_t25d2, video, args.clip_length_t25d2, args.stride_t25d2, tta=args.tta
                )[idx].cpu()
                if model_t25d2 is not None
                else None
            )
            psi = (
                predict_full_video(
                    model_si, video, "si", args.clip_length_si, args.stride_si, tta=args.tta
                )[idx].cpu()
                if model_si is not None
                else None
            )
        cached.append((p3, pt1, pt2, psi, true_masks))

    weight_grid = []
    if model_t25d2 is not None and model_si is None:
        for w3 in (0.2, 0.3, 0.4, 0.5):
            for wt1 in (0.2, 0.3, 0.4, 0.5):
                wt2 = round(1.0 - w3 - wt1, 2)
                if wt2 >= 0.1:
                    weight_grid.append((w3, wt1, wt2, 0.0))
    elif model_si is not None and model_t25d2 is None:
        for w3 in (0.2, 0.3, 0.4):
            for wt1 in (0.4, 0.5, 0.6):
                ws = round(1.0 - w3 - wt1, 2)
                if ws >= 0.0:
                    weight_grid.append((w3, wt1, 0.0, ws))
    elif model_t25d2 is not None and model_si is not None:
        for w3 in (0.2, 0.3):
            for wt1 in (0.3, 0.4):
                for wt2 in (0.2, 0.3):
                    ws = round(1.0 - w3 - wt1 - wt2, 2)
                    if ws >= 0.0:
                        weight_grid.append((w3, wt1, wt2, ws))
    else:
        for w3 in (0.25, 0.35, 0.45, 0.55):
            weight_grid.append((w3, round(1.0 - w3, 2), 0.0, 0.0))

    thresh_grid = (0.40, 0.45, 0.50, 0.55, 0.60) if args.eval_mode == "center" else (0.45, 0.50, 0.55)
    pp_grid = (False, True) if args.eval_mode == "center" else (args.postprocess,)

    best_dice = -1.0
    best_weights = (args.weight_3d, args.weight_t25d, args.weight_t25d2, args.weight_si)
    best_thresh = args.threshold
    best_pp = args.postprocess
    ablation_by_pp = {}

    for pp in pp_grid:
        pp_best_dice = -1.0
        pp_best_cfg = None
        for w3, wt1, wt2, ws in weight_grid:
            for thr in thresh_grid:
                dices = []
                for p3_i, pt1_i, pt2_i, psi_i, tm in cached:
                    prob = torch.zeros_like(tm)
                    if p3_i is not None:
                        prob = prob + w3 * p3_i
                    if pt1_i is not None:
                        prob = prob + wt1 * pt1_i
                    if pt2_i is not None:
                        prob = prob + wt2 * pt2_i
                    if psi_i is not None:
                        prob = prob + ws * psi_i

                    if pp:
                        m0 = postprocess_probs_2d(prob[0], threshold=thr)
                        m1 = postprocess_probs_2d(prob[1], threshold=thr)
                        d0 = compute_dice_score(m0, tm[0], threshold=0.5)
                        d1 = compute_dice_score(m1, tm[1], threshold=0.5)
                    else:
                        d0 = compute_dice_score(prob[0], tm[0], threshold=thr)
                        d1 = compute_dice_score(prob[1], tm[1], threshold=thr)
                    dices.append(0.5 * (d0 + d1))
                mean_d = float(np.mean(dices))
                if mean_d > pp_best_dice:
                    pp_best_dice = mean_d
                    pp_best_cfg = {
                        "val_dice_pct": round(mean_d * 100.0, 4),
                        "weights": {"3d": w3, "t25d": wt1, "t25d2": wt2, "si": ws},
                        "threshold": thr,
                        "postprocess": pp,
                    }
                if mean_d > best_dice:
                    best_dice = mean_d
                    best_weights = (w3, wt1, wt2, ws)
                    best_thresh = thr
                    best_pp = pp
        ablation_by_pp[f"postprocess_{str(pp).lower()}"] = pp_best_cfg

    if args.eval_mode == "center":
        ablation_out = {
            "eval_mode": args.eval_mode,
            "tta": args.tta,
            "num_val_videos": len(cached),
            "sliding_val_baseline_pct": 93.26,
            "ablation": ablation_by_pp,
            "winner": {
                "val_dice_pct": round(best_dice * 100.0, 4),
                "weights": {
                    "3d": best_weights[0],
                    "t25d": best_weights[1],
                    "t25d2": best_weights[2],
                    "si": best_weights[3],
                },
                "threshold": best_thresh,
                "postprocess": best_pp,
            },
        }
        ablation_path = RESULTS_DIR / "val_ablation_eval_mode.json"
        ablation_path.write_text(json.dumps(ablation_out, indent=2))
        print(f"[VAL Ablation] Saved comparison to {ablation_path}")

    print(
        f"[VAL Calibration] Best Val Dice={best_dice*100:.2f}% | "
        f"weights=(3d={best_weights[0]}, t25d={best_weights[1]}, "
        f"t25d2={best_weights[2]}, si={best_weights[3]}) | "
        f"threshold={best_thresh} | postprocess={best_pp}"
    )
    return best_weights, best_thresh, best_pp


def main():
    parser = argparse.ArgumentParser(description="SimLVSeg Test Set Evaluation")
    parser.add_argument("--arch", choices=["3d", "si", "t25d", "ensemble"], default="3d")
    parser.add_argument("--eval-mode", choices=["sliding", "center"], default="sliding")
    parser.add_argument("--out-name", type=str, default=None)
    parser.add_argument("--ckpt-3d", type=str, default="seg_3d_best.pth")
    parser.add_argument("--ckpt-si", type=str, default=None)
    parser.add_argument("--ckpt-t25d", type=str, default="seg_t25d_best.pth")
    parser.add_argument("--ckpt-t25d2", type=str, default=None)
    parser.add_argument("--encoder", type=str, default="tu-convnextv2_tiny.fcmae_ft_in22k_in1k")
    parser.add_argument("--encoder-t25d", type=str, default="tu-convnextv2_tiny.fcmae_ft_in22k_in1k")
    parser.add_argument("--encoder-t25d2", type=str, default="tu-swin_tiny_patch4_window7_224")
    parser.add_argument("--decoder-attn", type=str, default="scse")
    parser.add_argument("--use-scse", action="store_true")
    parser.add_argument("--use-mednext", action="store_true")
    parser.add_argument("--use-temporal-attn", action="store_true")
    parser.add_argument("--clip-length-3d", type=int, default=32)
    parser.add_argument("--stride-3d", type=int, default=1)
    parser.add_argument("--clip-length-si", type=int, default=16)
    parser.add_argument("--stride-si", type=int, default=5)
    parser.add_argument("--clip-length-t25d", type=int, default=9)
    parser.add_argument("--stride-t25d", type=int, default=2)
    parser.add_argument("--img-size-t25d", type=int, default=128)
    parser.add_argument("--clip-length-t25d2", type=int, default=9)
    parser.add_argument("--stride-t25d2", type=int, default=2)
    parser.add_argument("--img-size-t25d2", type=int, default=224)
    parser.add_argument("--weight-3d", type=float, default=0.30)
    parser.add_argument("--weight-t25d", type=float, default=0.40)
    parser.add_argument("--weight-t25d2", type=float, default=0.30)
    parser.add_argument("--weight-si", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tta", action="store_true", help="Enable HFlip + temporal TTA")
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help="Apply binary_fill_holes + Largest Connected Component post-processing",
    )
    parser.add_argument(
        "--calibrate-on-val",
        action="store_true",
        help="Tune ensemble weights & threshold on VAL split before single TEST run",
    )
    parser.add_argument(
        "--ef-method",
        choices=list(EF_METHODS),
        default="simpson_peaks",
        help="EF estimation formula for full-video sliding evaluation",
    )
    parser.add_argument(
        "--ef-ablation",
        action="store_true",
        help="Run single-pass VAL inference to compare all EF_METHODS -> results/val_ef_ablation.json",
    )
    args = parser.parse_args()

    tracings_index = build_tracings_index()
    _, val_files, test_files, file_list_df = load_splits(
        tracings_index=tracings_index, min_tracings=2
    )
    eval_ds = EchoEvalDataset(test_files, file_list_df, tracings_index)

    model_3d = None
    model_si = None
    model_t25d = None
    model_t25d2 = None

    if args.arch in ("3d", "ensemble"):
        model_3d = SimLVSegResUNet3D(
            in_channels=1,
            out_channels=1,
            use_scse=args.use_scse,
            use_mednext=args.use_mednext,
            deep_supervision=False,
        ).to(DEVICE)
        p3d = CHECKPOINTS_DIR / args.ckpt_3d
        _load_ckpt_compat(model_3d, p3d)
        print(f"Loaded 3D model from {p3d}")

    if args.arch == "si" or (args.arch == "ensemble" and args.ckpt_si):
        model_si = SimLVSegSuperImage(
            encoder_name=args.encoder,
            encoder_weights=None,
            in_channels=3,
            out_channels=1,
            num_frames=args.clip_length_si,
            decoder_attention_type=args.decoder_attn if args.decoder_attn != "none" else None,
        ).to(DEVICE)
        psi = CHECKPOINTS_DIR / (args.ckpt_si or "seg_si_best.pth")
        _load_ckpt_compat(model_si, psi)
        print(f"Loaded SI model from {psi}")

    if args.arch in ("t25d", "ensemble"):
        model_t25d = TemporalStackUnetPP(
            encoder_name=args.encoder_t25d,
            encoder_weights=None,
            in_channels=args.clip_length_t25d,
            out_channels=1,
            use_temporal_attn=args.use_temporal_attn,
            decoder_attention_type=args.decoder_attn if args.decoder_attn != "none" else None,
            img_size=args.img_size_t25d,
        ).to(DEVICE)
        pt25 = CHECKPOINTS_DIR / args.ckpt_t25d
        _load_ckpt_compat(model_t25d, pt25)
        print(f"Loaded T25D model from {pt25}")

    if args.arch == "ensemble" and args.ckpt_t25d2:
        model_t25d2 = TemporalStackUnetPP(
            encoder_name=args.encoder_t25d2,
            encoder_weights=None,
            in_channels=args.clip_length_t25d2,
            out_channels=1,
            use_temporal_attn=args.use_temporal_attn,
            decoder_attention_type=args.decoder_attn if args.decoder_attn != "none" else None,
            img_size=args.img_size_t25d2,
        ).to(DEVICE)
        pt25_2 = CHECKPOINTS_DIR / args.ckpt_t25d2
        _load_ckpt_compat(model_t25d2, pt25_2)
        print(f"Loaded T25D-2 model from {pt25_2}")

    w3, wt1, wt2, ws = args.weight_3d, args.weight_t25d, args.weight_t25d2, args.weight_si
    if args.arch == "ensemble" and model_t25d2 is None and model_si is None:
        total_w = w3 + wt1
        w3, wt1, wt2, ws = w3 / total_w, wt1 / total_w, 0.0, 0.0

    threshold = args.threshold
    use_postprocess = args.postprocess
    if args.ef_ablation:
        val_ds = EchoEvalDataset(val_files, file_list_df, tracings_index)
        eval_ef_val_ablation(
            val_ds,
            model_3d,
            model_t25d,
            model_t25d2,
            model_si,
            (w3, wt1, wt2, ws),
            threshold,
            use_postprocess,
            args,
        )
        return

    if args.arch == "ensemble" and args.calibrate_on_val:
        val_ds = EchoEvalDataset(val_files, file_list_df, tracings_index)
        (w3, wt1, wt2, ws), threshold, use_postprocess = calibrate_on_val(
            val_ds, model_3d, model_t25d, model_t25d2, model_si, args
        )

    overall_dices, ed_dices, es_dices = [], [], []
    true_efs, pred_efs_raw, pred_efs_smooth = [], [], []

    for i in tqdm(
        range(len(eval_ds)),
        desc=f"Evaluating ({args.arch}, mode={args.eval_mode}, tta={args.tta}, pp={use_postprocess})",
    ):
        item = eval_ds[i]
        if item is None:
            continue

        video = item["video"].to(DEVICE)  # (1, T, H, W)
        true_masks = item["true_masks"].to(DEVICE)  # (2, H, W)
        mask_indices = item["mask_indices"]
        true_ef = item["true_ef"]

        if args.eval_mode == "center":
            if args.arch == "3d":
                probs_k = predict_center_frames_3d(
                    model_3d, video, mask_indices, "3d", args.clip_length_3d, args.stride_3d, tta=args.tta
                )
            elif args.arch == "si":
                probs_k = predict_center_frames_3d(
                    model_si, video, mask_indices, "si", args.clip_length_si, args.stride_si, tta=args.tta
                )
            elif args.arch == "t25d":
                probs_k = predict_center_frames_t25d(
                    model_t25d, video, mask_indices, args.clip_length_t25d, args.stride_t25d, tta=args.tta
                )
            else:
                p3 = predict_center_frames_3d(
                    model_3d, video, mask_indices, "3d", args.clip_length_3d, args.stride_3d, tta=args.tta
                )
                pt1 = predict_center_frames_t25d(
                    model_t25d, video, mask_indices, args.clip_length_t25d, args.stride_t25d, tta=args.tta
                )
                probs_k = w3 * p3 + wt1 * pt1
                if model_t25d2 is not None and wt2 > 0:
                    pt2 = predict_center_frames_t25d(
                        model_t25d2,
                        video,
                        mask_indices,
                        args.clip_length_t25d2,
                        args.stride_t25d2,
                        tta=args.tta,
                    )
                    probs_k = probs_k + wt2 * pt2
                if model_si is not None and ws > 0:
                    psi = predict_center_frames_3d(
                        model_si, video, mask_indices, "si", args.clip_length_si, args.stride_si, tta=args.tta
                    )
                    probs_k = probs_k + ws * psi

            if use_postprocess:
                m0 = postprocess_probs_2d(probs_k[0], threshold=threshold)
                m1 = postprocess_probs_2d(probs_k[1], threshold=threshold)
                d0 = compute_dice_score(m0, true_masks[0], threshold=0.5)
                d1 = compute_dice_score(m1, true_masks[1], threshold=0.5)
                areas_2 = np.array([m0.sum().item(), m1.sum().item()], dtype=np.float64)
            else:
                d0 = compute_dice_score(probs_k[0], true_masks[0], threshold=threshold)
                d1 = compute_dice_score(probs_k[1], true_masks[1], threshold=threshold)
                areas_2 = (probs_k >= threshold).sum(dim=(1, 2)).cpu().numpy().astype(np.float64)

            a_ed = max(areas_2[0], areas_2[1])
            a_es = min(areas_2[0], areas_2[1])
            ef_raw = 100.0 * (a_ed - a_es) / a_ed if a_ed > 0 else 0.0
            v_ed, v_es = max(a_ed, 1.0) ** 1.5, max(a_es, 1.0) ** 1.5
            ef_s = 100.0 * (v_ed - v_es) / v_ed if v_ed > 0 else 0.0
        else:
            probs = _predict_sliding_probs(
                video, args, model_3d, model_t25d, model_t25d2, model_si, (w3, wt1, wt2, ws)
            )

            if use_postprocess:
                bin_video = postprocess_probs_video(probs, threshold=threshold)
                d0 = compute_dice_score(bin_video[mask_indices[0]], true_masks[0], threshold=0.5)
                d1 = compute_dice_score(bin_video[mask_indices[1]], true_masks[1], threshold=0.5)
                masks_np = bin_video.cpu().numpy()
            else:
                d0 = compute_dice_score(probs[mask_indices[0]], true_masks[0], threshold=threshold)
                d1 = compute_dice_score(probs[mask_indices[1]], true_masks[1], threshold=threshold)
                masks_np = (probs >= threshold).cpu().numpy().astype(np.uint8)

            areas = masks_np.sum(axis=(1, 2)).astype(np.float64)
            a_ed_raw, a_es_raw = areas.max(), areas.min()
            ef_raw = 100.0 * (a_ed_raw - a_es_raw) / a_ed_raw if a_ed_raw > 0 else 0.0

            if args.ef_method.startswith("simpson_"):
                simpson_vols = np.array(
                    [mask_to_simpson_volume(masks_np[t]) for t in range(masks_np.shape[0])],
                    dtype=np.float64,
                )
            else:
                simpson_vols = areas
            fps = 50.0
            stem = item["video_name"]
            if stem in file_list_df.index and "FPS" in file_list_df.columns:
                fps = float(file_list_df.loc[stem]["FPS"])
            ef_s = compute_ef_from_curves(areas, simpson_vols, method=args.ef_method, fps=fps)

        if true_masks[0].sum() >= true_masks[1].sum():
            ed_dices.append(d0)
            es_dices.append(d1)
        else:
            ed_dices.append(d1)
            es_dices.append(d0)
        overall_dices.append(0.5 * (d0 + d1))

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
        "eval_mode": args.eval_mode,
        "ef_method": args.ef_method,
        "tta": args.tta,
        "postprocess": use_postprocess,
        "threshold": threshold,
        "weights": {"3d": w3, "t25d": wt1, "t25d2": wt2, "si": ws},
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

    if args.out_name:
        out_name = args.out_name
    elif args.eval_mode == "center":
        out_name = f"eval_{args.arch}_center.json"
    else:
        out_name = f"eval_{args.arch}.json"
    out_path = RESULTS_DIR / out_name
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
