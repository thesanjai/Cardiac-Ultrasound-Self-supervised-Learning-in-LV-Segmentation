import numpy as np
from scipy.signal import find_peaks, savgol_filter


def mask_to_simpson_volume(mask: np.ndarray, n_disks: int = 20) -> float:
    """
    Modified Simpson's Rule (Method of Disks) single-plane LV volume from a 2D binary mask.
    1. Finds LV major axis via PCA (np.linalg.eigh on foreground pixel coordinates).
    2. Projects foreground pixels onto major axis [t_min, t_max], L = t_max - t_min, dL = L / n_disks.
    3. Bins into `n_disks` slabs and measures each slab's perpendicular width d_i (max - min).
    4. Returns V = (pi / 4) * sum(d_i^2) * dL.
    Returns 0.0 for empty or tiny (<10 px) masks.
    """
    coords = np.argwhere(mask > 0)  # (N, 2) as (y, x)
    if coords.shape[0] < 10:
        return 0.0

    pts = coords.astype(np.float64)
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns eigenvalues in ascending order: index 1 is major axis, index 0 is minor axis
    major_vec = eigvecs[:, 1]
    minor_vec = eigvecs[:, 0]

    t = centered @ major_vec
    u = centered @ minor_vec

    t_min = float(t.min())
    t_max = float(t.max())
    length = t_max - t_min
    if length <= 1e-6:
        return 0.0

    dL = length / float(n_disks)
    # Map each point to disk index [0, n_disks - 1]
    bin_idx = np.clip(((t - t_min) / length * n_disks).astype(np.int64), 0, n_disks - 1)

    d_sq_sum = 0.0
    for k in range(n_disks):
        u_k = u[bin_idx == k]
        if u_k.size >= 2:
            d_i = float(u_k.max() - u_k.min())
            d_sq_sum += d_i * d_i

    return float((np.pi / 4.0) * d_sq_sum * dL)


def _smooth_and_trim(vols: np.ndarray, window: int, trim: int) -> np.ndarray:
    arr = np.asarray(vols, dtype=np.float64)
    v_trim = arr[trim:-trim] if (trim > 0 and len(arr) > 2 * trim + 8) else arr
    if len(v_trim) >= window and window >= 3 and window % 2 == 1:
        return savgol_filter(v_trim, window_length=window, polyorder=2)
    return v_trim


def compute_ef_p95_p5(vols: np.ndarray, window: int = 9, trim: int = 4) -> float:
    """Legacy percentile EF: Savitzky-Golay smooth + P95/P5."""
    vols_s = _smooth_and_trim(vols, window=window, trim=trim)
    if vols_s.size == 0:
        return 0.0
    v_ed = float(np.percentile(vols_s, 95))
    v_es = float(np.percentile(vols_s, 5))
    return float(100.0 * (v_ed - v_es) / v_ed) if v_ed > 0 else 0.0


def compute_ef_p98_p2(vols: np.ndarray, window: int = 5, trim: int = 4) -> float:
    """Tighter percentile EF: Savitzky-Golay(w=5) + P98/P2."""
    vols_s = _smooth_and_trim(vols, window=window, trim=trim)
    if vols_s.size == 0:
        return 0.0
    v_ed = float(np.percentile(vols_s, 98))
    v_es = float(np.percentile(vols_s, 2))
    return float(100.0 * (v_ed - v_es) / v_ed) if v_ed > 0 else 0.0


def compute_ef_cycle_peaks(
    vols: np.ndarray,
    fps: float = 50.0,
    window: int = 5,
    trim: int = 4,
) -> float:
    """
    Beat-by-beat cardiac-cycle EF using Savitzky-Golay(w=5) + find_peaks on ED peaks
    and ES troughs, returning the median beat EF. Falls back to P98/P2 if <1 pair found.
    """
    vols_s = _smooth_and_trim(vols, window=window, trim=trim)
    if vols_s.size < 4:
        return compute_ef_p98_p2(vols, window=window, trim=trim)

    spread = float(np.percentile(vols_s, 95) - np.percentile(vols_s, 5))
    if spread <= 1e-6:
        return 0.0

    distance = max(8, int(round(fps * 0.35)))
    prominence = 0.15 * spread

    ed_peaks, _ = find_peaks(vols_s, distance=distance, prominence=prominence)
    es_troughs, _ = find_peaks(-vols_s, distance=distance, prominence=prominence)

    beat_efs = []
    if len(ed_peaks) > 0 and len(es_troughs) > 0:
        # Pair each ED peak with its following ES trough (or nearest ES trough)
        for p in ed_peaks:
            following = es_troughs[es_troughs > p]
            if len(following) > 0:
                t = int(following[0])
            else:
                # Fallback to nearest preceding trough if peak is at the end of the clip
                preceding = es_troughs[es_troughs < p]
                if len(preceding) == 0:
                    continue
                t = int(preceding[-1])
            v_ed = float(vols_s[int(p)])
            v_es = float(vols_s[t])
            if v_ed > 0 and v_ed > v_es:
                beat_efs.append(100.0 * (v_ed - v_es) / v_ed)

    if len(beat_efs) >= 1:
        return float(np.median(beat_efs))

    return compute_ef_p98_p2(vols, window=window, trim=trim)


EF_METHODS = (
    "area_p95_p5",
    "area_peaks",
    "simpson_peaks",
    "simpson_p98_p2",
    "simpson_p95_p5",
)


def compute_ef_from_curves(
    areas: np.ndarray,
    simpson_vols: np.ndarray,
    method: str = "simpson_peaks",
    fps: float = 50.0,
) -> float:
    """Compute EF (%) from per-frame area and Simpson volume curves."""
    if method == "area_p95_p5":
        return compute_ef_p95_p5(np.maximum(areas, 1.0) ** 1.5, window=9, trim=4)
    if method == "area_peaks":
        return compute_ef_cycle_peaks(np.maximum(areas, 1.0) ** 1.5, fps=fps, window=5, trim=4)
    if method == "simpson_peaks":
        return compute_ef_cycle_peaks(simpson_vols, fps=fps, window=5, trim=4)
    if method == "simpson_p98_p2":
        return compute_ef_p98_p2(simpson_vols, window=5, trim=4)
    if method == "simpson_p95_p5":
        return compute_ef_p95_p5(simpson_vols, window=5, trim=4)
    raise ValueError(f"Unknown EF method: {method}. Expected one of {EF_METHODS}")
