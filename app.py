import subprocess
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Video does not have browser-compatible container")

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter

from src.config import CHECKPOINTS_DIR, DEVICE, IMAGE_SIZE, PROJECT_ROOT
from src.ef_estimator import compute_ef_cycle_peaks
from src.evaluate import predict_full_video, predict_full_video_t25d
from src.models import SimLVSegResUNet3D, TemporalStackUnetPP

SAMPLE_DIR = PROJECT_ROOT / "sample_videos"
SAMPLE_META_PATH = SAMPLE_DIR / "sample_metadata.csv"

MODEL_CHOICES = [
    "Upgraded 3-Model Ensemble (3D + ConvNeXtV2 + Swin)",
    "SimLVSeg-3D (scSE + DeepSup)",
    "ConvNeXtV2-224 (2.5D)",
    "Swin-Tiny-224 (2.5D)",
]

_MODELS = {}


def get_models():
    if "3d" not in _MODELS:
        p3d_new = CHECKPOINTS_DIR / "seg_3d_94_best.pth"
        p3d_leg = CHECKPOINTS_DIR / "seg_3d_best.pth"
        if p3d_new.exists():
            m3d = SimLVSegResUNet3D(
                in_channels=1, out_channels=1, use_scse=True, deep_supervision=True
            ).to(DEVICE)
            m3d.load_state_dict(
                torch.load(p3d_new, map_location=DEVICE, weights_only=True), strict=False
            )
            m3d.eval()
            _MODELS["3d"] = m3d
        elif p3d_leg.exists():
            m3d = SimLVSegResUNet3D(in_channels=1, out_channels=1).to(DEVICE)
            m3d.load_state_dict(torch.load(p3d_leg, map_location=DEVICE, weights_only=True))
            m3d.eval()
            _MODELS["3d"] = m3d

    if "cnx224" not in _MODELS:
        pcnx = CHECKPOINTS_DIR / "seg_t25d_cnx224_best.pth"
        pt25_leg = CHECKPOINTS_DIR / "seg_t25d_best.pth"
        if pcnx.exists():
            mcnx = TemporalStackUnetPP(
                encoder_name="tu-convnextv2_tiny.fcmae_ft_in22k_in1k",
                encoder_weights=None,
                in_channels=9,
                out_channels=1,
                use_temporal_attn=True,
                decoder_attention_type="scse",
                img_size=224,
            ).to(DEVICE)
            mcnx.load_state_dict(torch.load(pcnx, map_location=DEVICE, weights_only=True))
            mcnx.eval()
            _MODELS["cnx224"] = (mcnx, 9, 2)
        elif pt25_leg.exists():
            mt25 = TemporalStackUnetPP(
                encoder_name="tu-convnext_small.fb_in22k_ft_in1k",
                encoder_weights=None,
                in_channels=7,
                out_channels=1,
            ).to(DEVICE)
            mt25.load_state_dict(torch.load(pt25_leg, map_location=DEVICE, weights_only=True))
            mt25.eval()
            _MODELS["cnx224"] = (mt25, 7, 2)

    if "swin224" not in _MODELS:
        pswin = CHECKPOINTS_DIR / "seg_t25d_swin224_best.pth"
        if pswin.exists():
            mswin = TemporalStackUnetPP(
                encoder_name="tu-swin_tiny_patch4_window7_224",
                encoder_weights=None,
                in_channels=9,
                out_channels=1,
                use_temporal_attn=True,
                decoder_attention_type="scse",
                img_size=224,
            ).to(DEVICE)
            mswin.load_state_dict(torch.load(pswin, map_location=DEVICE, weights_only=True))
            mswin.eval()
            _MODELS["swin224"] = (mswin, 9, 2)

    return _MODELS


def load_any_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    frames_gray = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != (IMAGE_SIZE, IMAGE_SIZE):
            gray = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        frames_gray.append(gray)
    cap.release()
    if not frames_gray:
        raise ValueError("Could not read any frames from the uploaded video.")
    return np.stack(frames_gray, axis=0), float(fps)


def render_overlay_video(frames: np.ndarray, masks: np.ndarray, fps: float) -> str:
    raw_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    h264_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    scale = 3
    h, w = IMAGE_SIZE * scale, IMAGE_SIZE * scale
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_path, fourcc, min(fps, 50.0), (w, h))

    for i in range(len(frames)):
        bgr = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_CUBIC)
        m = cv2.resize(masks[i].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        overlay = bgr.copy()
        overlay[m == 1] = (230, 190, 40)
        blended = cv2.addWeighted(overlay, 0.35, bgr, 0.65, 0)

        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (0, 255, 255), 2)
        cv2.putText(
            blended,
            f"Frame {i+1}/{len(frames)}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        writer.write(blended)
    writer.release()

    res = subprocess.run(
        ["ffmpeg", "-y", "-i", raw_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", h264_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return h264_path if res.returncode == 0 else raw_path


def make_summary_plot(frames: np.ndarray, masks: np.ndarray, areas: np.ndarray, areas_s: np.ndarray):
    ed_idx = int(np.argmax(areas_s)) + (4 if len(areas) > 16 else 0)
    es_idx = int(np.argmin(areas_s)) + (4 if len(areas) > 16 else 0)
    ed_idx = min(ed_idx, len(frames) - 1)
    es_idx = min(es_idx, len(frames) - 1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    for ax, idx, title in [
        (axes[0], ed_idx, f"End-Diastole (Frame {ed_idx})"),
        (axes[1], es_idx, f"End-Systole (Frame {es_idx})"),
    ]:
        ax.imshow(frames[idx], cmap="gray")
        masked = np.ma.masked_where(masks[idx] == 0, masks[idx])
        ax.imshow(masked, cmap="cool", alpha=0.45)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    axes[2].plot(areas, color="#94a3b8", alpha=0.6, label="Raw LV Area")
    offset = 4 if len(areas) > 16 else 0
    axes[2].plot(
        np.arange(offset, offset + len(areas_s)),
        areas_s,
        color="#0284c7",
        linewidth=2,
        label="Smoothed Area",
    )
    axes[2].axvline(ed_idx, color="#16a34a", linestyle="--", linewidth=1.2, label="ED")
    axes[2].axvline(es_idx, color="#dc2626", linestyle="--", linewidth=1.2, label="ES")
    axes[2].set_title("LV Area Across Cardiac Cycle")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Pixels")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    plt.tight_layout()
    return fig


def classify_ef(ef: float) -> str:
    if ef < 40:
        return "Reduced EF (<40%)"
    if ef < 50:
        return "Mildly Reduced EF (40–49%)"
    if ef <= 70:
        return "Normal EF (50–70%)"
    return "Hyperdynamic EF (>70%)"


def build_sample_choices():
    choices = []
    if SAMPLE_META_PATH.exists():
        meta = pd.read_csv(SAMPLE_META_PATH)
        for _, row in meta.iterrows():
            fn = row["FileName"]
            p = SAMPLE_DIR / f"{fn}.avi"
            if p.exists():
                choices.append((f"{fn}.avi (GT EF: {row['EF']:.1f}%)", str(p)))
    else:
        for p in sorted(SAMPLE_DIR.glob("*.avi")):
            choices.append((p.name, str(p)))
    return choices


def run_inference(
    sample_path: str | None,
    uploaded_file: str | None,
    model_choice: str,
    enable_tta: bool = False,
):
    video_path = uploaded_file if uploaded_file else sample_path
    if not video_path:
        raise gr.Error("Please select a sample video or upload an .avi / .mp4 file.")

    models = get_models()
    if not models:
        raise gr.Error("No trained checkpoints found in checkpoints/. Run train_seg.py first.")

    frames, fps = load_any_video(video_path)
    video_t = torch.from_numpy(frames.astype(np.float32) / 255.0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        if model_choice == MODEL_CHOICES[0]:
            # VAL-calibrated 3-model weights: 0.4 (3D) / 0.3 (ConvNeXtV2) / 0.3 (Swin)
            parts = []
            weights = []
            if "3d" in models:
                parts.append(predict_full_video(models["3d"], video_t, "3d", 32, 1, tta=enable_tta))
                weights.append(0.4)
            if "cnx224" in models:
                m_cnx, cl_c, st_c = models["cnx224"]
                parts.append(predict_full_video_t25d(m_cnx, video_t, cl_c, st_c, tta=enable_tta))
                weights.append(0.3)
            if "swin224" in models:
                m_swin, cl_s, st_s = models["swin224"]
                parts.append(predict_full_video_t25d(m_swin, video_t, cl_s, st_s, tta=enable_tta))
                weights.append(0.3)
            w_sum = sum(weights)
            probs = sum((w / w_sum) * p for w, p in zip(weights, parts))
        elif model_choice == MODEL_CHOICES[1] and "3d" in models:
            probs = predict_full_video(models["3d"], video_t, "3d", 32, 1, tta=enable_tta)
        elif model_choice == MODEL_CHOICES[2] and "cnx224" in models:
            m_cnx, cl_c, st_c = models["cnx224"]
            probs = predict_full_video_t25d(m_cnx, video_t, cl_c, st_c, tta=enable_tta)
        elif model_choice == MODEL_CHOICES[3] and "swin224" in models:
            m_swin, cl_s, st_s = models["swin224"]
            probs = predict_full_video_t25d(m_swin, video_t, cl_s, st_s, tta=enable_tta)
        elif "3d" in models:
            probs = predict_full_video(models["3d"], video_t, "3d", 32, 1, tta=enable_tta)
        else:
            key = "cnx224" if "cnx224" in models else "swin224"
            m_t25, cl, st = models[key]
            probs = predict_full_video_t25d(m_t25, video_t, cl, st, tta=enable_tta)

    masks = (probs >= 0.5).cpu().numpy().astype(np.uint8)
    areas = masks.sum(axis=(1, 2)).astype(np.float64)
    a_trim = areas[4:-4] if len(areas) > 16 else areas
    areas_s = savgol_filter(a_trim, 5, 2) if len(a_trim) >= 5 else a_trim

    # VAL-winning EF estimator: area_peaks (A^1.5, w=5, find_peaks)
    vols_area = np.maximum(areas, 1.0) ** 1.5
    pred_ef = compute_ef_cycle_peaks(vols_area, fps=fps, window=5, trim=4)

    gt_text = "N/A (custom upload)"
    stem = Path(video_path).stem
    if SAMPLE_META_PATH.exists():
        meta = pd.read_csv(SAMPLE_META_PATH)
        match = meta[meta["FileName"] == stem]
        if not match.empty:
            gt_ef = float(match.iloc[0]["EF"])
            gt_text = f"{gt_ef:.2f}% (Error: {abs(pred_ef - gt_ef):.2f}%)"

    out_video = render_overlay_video(frames, masks, fps)
    fig = make_summary_plot(frames, masks, areas, areas_s)

    summary_md = (
        f"### Prediction Summary\n"
        f"- **Video:** `{Path(video_path).name}`\n"
        f"- **Model:** `{model_choice}` (TTA=`{enable_tta}`) on `{DEVICE}`\n"
        f"- **Frames:** `{len(frames)}` @ `{fps:.0f} FPS`\n"
        f"- **Predicted Ejection Fraction (EF):** **`{pred_ef:.2f}%`** — *{classify_ef(pred_ef)}*\n"
        f"- **Ground-Truth EF:** `{gt_text}`\n"
    )
    return out_video, fig, summary_md


sample_choices = build_sample_choices()

with gr.Blocks(title="Cardiac Ultrasound LV Segmentation") as demo:
    gr.Markdown(
        "# Cardiac Ultrasound: Left Ventricular Segmentation & EF Estimation\n"
        "Select one of the **10 sample EchoNet-Dynamic test videos** or upload any `.avi` / `.mp4` echocardiogram video."
    )
    with gr.Row():
        with gr.Column(scale=1):
            sample_in = gr.Dropdown(
                choices=sample_choices,
                value=sample_choices[3][1] if len(sample_choices) > 3 else None,
                label="Select Sample Test Video (10 EchoNet-Dynamic Videos)",
            )
            file_in = gr.File(
                label="Or Upload Custom Echocardiogram (.avi / .mp4)",
                file_types=[".avi", ".mp4"],
                type="filepath",
            )
            model_in = gr.Radio(
                choices=MODEL_CHOICES,
                value=MODEL_CHOICES[0],
                label="Model",
            )
            tta_in = gr.Checkbox(
                value=False,
                label="Enable TTA (HFlip) — slower, slightly higher accuracy",
            )
            run_btn = gr.Button("Segment LV & Estimate EF", variant="primary")
        with gr.Column(scale=1):
            video_out = gr.Video(label="Predicted LV Segmentation Overlay (H.264 MP4)")
            summary_out = gr.Markdown()

    plot_out = gr.Plot(label="ED / ES Segmentation & LV Area Curve")

    run_btn.click(
        fn=run_inference,
        inputs=[sample_in, file_in, model_in, tta_in],
        outputs=[video_out, plot_out, summary_out],
    )

if __name__ == "__main__":
    print("Starting Cardiac Ultrasound LV Segmentation UI...")
    demo.launch(server_name="127.0.0.1", inbrowser=True)
