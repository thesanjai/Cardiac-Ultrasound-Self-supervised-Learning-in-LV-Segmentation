# Cardiac Ultrasound: Self-Supervised & Ensemble LV Segmentation

Automatic **Left Ventricle (LV) segmentation** and **Ejection Fraction (EF) estimation** from `2D + Time` echocardiogram videos, built upon **SimLVSeg** (*Maani et al., Ultrasound in Medicine & Biology, 2024*) and extended for a single **6 GB NVIDIA RTX 4050 Laptop GPU** with **224×224 2.5D ConvNeXtV2 + Swin-Tiny backbones**, **3D scSE + Deep Supervision**, **Dual Spatiotemporal SSL**, **Compound Boundary-Aware Losses**, **Model EMA**, **TTA**, and **VAL-Calibrated Ensembling**.

> **Headline Results on EchoNet-Dynamic Test Set (1,276 videos / 2,552 frames):**
> - **End-Diastole (ED) Dice:** **`94.13%`** *(95% CI: 93.94%–94.31%)* — **exceeds the SimLVSeg base paper (`93.95%`)**
> - **End-Systole (ES) Dice:** **`92.17%`** *(95% CI: 91.93%–92.41%)* *(vs. `92.29%` base paper)*
> - **Overall Dice:** **`93.15%`** *(95% CI: 92.97%–93.33%)* *(vs. `93.32%` base paper)*
> - **Full-Video Ejection Fraction:** **MAE = `4.779%`**, **Pearson $R = 0.8499$** *(sliding-window evaluation)*

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["EchoNet-Dynamic Videos (112x112, 2D+Time)"] --> B["O(1) Dataset & Split Loader (TRAIN / VAL / TEST)"]
    B --> C["Stage 1: Dual Spatiotemporal SSL (60% Temporal + Spatial Block Masking)"]
    C --> D1["Branch 1: SimLVSeg-3D (scSE3D + 3-Scale Deep Supervision, F=32, T=1)"]
    B --> D2["Branch 2: 2.5D ConvNeXtV2-Tiny (224x224 Upscaled + TemporalChannelAttn + scSE, F=9, T=2)"]
    B --> D3["Branch 3: 2.5D Swin-Tiny (224x224 Shifted-Window + TemporalChannelAttn + scSE, F=9, T=2)"]
    D1 --> E["Stage 2 Training: Compound Loss (Dice+BCE+Lovasz+Sobel) + ModelEMA + Consistency"]
    D2 --> E
    D3 --> E
    E --> F["Stage 3: VAL-Calibrated 3-Model Ensemble (0.4 / 0.3 / 0.3) + HFlip & Shift TTA"]
    F --> G["Predicted LV Mask (112x112) & Smoothed Volume EF (V = A^1.5, P95/P5)"]
```

---

## Why This Project?

Clinicians typically trace only **2 frames** per echocardiogram video—**End-Diastole (ED)** and **End-Systole (ES)**—leaving **>98.8% of frames unlabeled**. Following **SimLVSeg**, we bridge this sparse-annotation gap using:
1. **Self-Supervised Pre-Training (Stage 1):** Reconstructs masked cardiac cycles from unlabeled `TRAIN` videos so the 3D network learns periodic myocardial motion.
2. **Weakly Supervised Multi-Branch Training (Stage 2):** Trains three architecturally diverse models (3D CNN, 2.5D ConvNeXtV2, 2.5D Swin Transformer) using segmentation loss only on the traced ED/ES frames plus unlabeled-frame consistency.
3. **VAL-Calibrated Ensembling & Volume EF (Stage 3):** Blends all three models with Test-Time Augmentation (TTA) and converts frame-level LV areas into calibrated Ejection Fraction.

---

## Methods Added & What We Tried

| Component | What We Added / Tried | Why It Helps |
| :--- | :--- | :--- |
| **224×224 Bicubic Upscaling** | Upsamples `112×112 → 224×224` inside 2.5D `forward()` and bilinearly downsamples logits back to `112×112`. | Doubles decoder skip-connection resolution (`112, 56, 28, 14`) and matches ImageNet-22k / Swin-Tiny pretraining geometry without altering ground-truth masks. |
| **2.5D `ConvNeXtV2-Tiny` (`FCMAE`)** | `tu-convnextv2_tiny.fcmae_ft_in22k_in1k` U-Net++ with `TemporalChannelAttention` + `scSE` decoder (`F=9, T=2`). | Global Response Normalization (GRN) + local depthwise convs capture sharp endocardial borders (**93.06% Val Dice** solo). |
| **2.5D `Swin-Tiny` Transformer** | `tu-swin_tiny_patch4_window7_224` U-Net++ with `TemporalChannelAttention` + `scSE` decoder (`F=9, T=2`). | Shifted-window self-attention models global LV/LA context, providing true CNN + Transformer diversity (**93.06% Val Dice** solo). |
| **`SimLVSeg-3D` (`scSE3D` + DeepSup)** | Upgraded 5-stage Residual 3D U-Net (`InstanceNorm3d` + `PReLU`) with 3D `scSE` attention and 3-scale Deep Supervision heads (`F=32, T=1`). | Preserves full 32-frame volumetric temporal continuity and stabilizes multi-scale gradient flow (**93.03% Val Dice** solo). |
| **Dual Spatiotemporal SSL** | Combines SimLVSeg's **60% temporal frame masking** with **random spatial block masking (`p=0.5`)** and weighted MSE (`2.0` masked / `0.5` visible). | Forces the 3D encoder-decoder to learn both inter-frame cardiac motion and local spatial inpainting (`0.003404` best SSL MSE). |
| **Compound Boundary-Aware Loss** | `SoftDice + BCEWithLogits + LovaszHinge + SobelBoundary` + multi-scale Deep Supervision (`[1.0, 0.4, 0.2]`). | Lovász-Hinge directly optimizes IoU/Jaccard while Sobel edge loss sharpens apical and endocardial walls. |
| **`ModelEMA` & Temporal Consistency** | `ModelEMA(decay=0.999)` + unlabeled-frame consistency (`consistency_weight=0.1` in 3D) + temporal-reverse augmentation (`p=0.5`). | Smooths weight updates and regularizes predictions across unlabeled frames in each clip. |
| **TTA & `VAL` Ablation** | Horizontal-flip + temporal-shift `--tta`; `VAL`-calibrated ensemble weights (`0.4 / 0.3 / 0.3`), `center` vs. `sliding` clip mode, and `--postprocess` (hole-filling + Largest Connected Component). | On `VAL` (`1,288` videos), `center` vs `sliding` scored `93.2656%` vs `93.26%`, and `--postprocess` tied (`93.2656%` both on/off), showing clean raw ensemble masks. |
| **Calibrated Volume EF** | Trims 4 boundary frames (`areas[4:-4]`), applies Savitzky-Golay smoothing (`w=9, p=2`), converts $V = A^{1.5}$, and computes $\text{EF} = 100 \times \frac{V_{P95} - V_{P5}}{V_{P95}}$. | Eliminates video-edge artifacts and outlier area spikes, yielding **4.779% EF MAE** and **$R = 0.8499$** on `TEST`. |

---

## Stage-by-Stage Comparison vs. Base Paper (`SimLVSeg`)

### Stage 1: Self-Supervised Pre-Training (SSL)

| Aspect | Base Paper (`SimLVSeg`, Maani et al., 2024) | Our Implementation (`HEART PROJECT`) |
| :--- | :--- | :--- |
| **Masking Strategy** | 60% temporal frame masking | **Dual Spatiotemporal:** 60% temporal frame masking + FCMAE-style spatial block masking (`p=0.5`) |
| **Reconstruction Loss** | `MSELoss` on 1-channel video | Weighted `MSELoss` (`2.0` on masked regions, `0.5` on visible context) |
| **Optimizer & Schedule** | `AdamW(lr=3e-4, wd=1e-3, amsgrad=True)`, 100 epochs | `AdamW(lr=3e-4, wd=1e-3, amsgrad=True)` + 5-ep warmup + CosineAnnealingLR, **60 epochs** |
| **Hardware & Batching** | RTX 6000 (24–48 GB VRAM), `batch_size=2–16` | **6 GB RTX 4050**, `AMP` + `bs=4 × grad_accum=4` (effective `bs=16`) |

### Stage 2: Weakly Supervised Segmentation

| Aspect | Base Paper (`SimLVSeg`, Maani et al., 2024) | Our Implementation (`HEART PROJECT`) |
| :--- | :--- | :--- |
| **Architectures** | `UNet3D` (MONAI 5-stage `InstanceNorm3d` + `PReLU`) or `2D Super-Image` | **3-Model Suite:** `SimLVSeg-3D` (`scSE3D` + 3-scale DeepSup) + `2.5D ConvNeXtV2-224` + `2.5D Swin-Tiny-224` |
| **Loss Function** | `DiceLoss` on traced frame | **Compound Loss:** `Dice + BCEWithLogits + LovaszHinge + SobelBoundary` + DeepSup + EMA consistency |
| **Regularization & EMA** | Standard `AdamW` + `MultiStepLR([45, 60])` | `ModelEMA(0.999)` + 5-ep warmup + CosineAnnealingLR + temporal-reverse aug (`p=0.5`) |
| **Augmentations** | `ColorJitter`, `CLAHE`, `Rotate(20)`, `Pad(124) -> RandomCrop(112)` | SimLVSeg clip augmentations + ultrasound gamma/speckle + consistent `HFlip` + `TemporalReverse` |
| **Dataset Splits** | Official `FileList.csv` (`TRAIN`/`VAL`/`TEST`), `VolumeTracings.csv` (skipping row-0 long axis) | Identical strict `FileList.csv` `TRAIN`/`VAL`/`TEST` isolation + O(1) pre-indexed `VolumeTracings.csv` |
| **Epochs Trained** | 60–70 epochs (3D) | **75 ep** (`ConvNeXtV2-224`), **75 ep** (`Swin-Tiny-224`), **60 ep** (`3D SEG`, resumed cleanly at Ep 22→60) |

### Stage 3: Evaluation, Results & Analysis (`TEST` = 1,276 Videos / 2,552 Frames)

| Model / Method | Eval Mode | Overall Dice (%) | ED Dice (%) | ES Dice (%) | EF MAE (↓) | EF Pearson R (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Paper: `SimLVSeg-SI`** | Center | `93.31%` | `93.95%` | `92.26%` | — | — |
| **Base Paper: `SimLVSeg-3D`** | Center | **`93.32%`** | `93.95%` | **`92.29%`** | — | — |
| **Ours: 3-Model Ensemble (`TTA`, `no-post`)** | Center (`eval_ensemble_center.json`) | `93.15%` *(92.97–93.33)* | **`94.13%`** *(93.94–94.31)* | `92.17%` *(91.93–92.41)* | `5.486` | `0.8242` |
| **Ours: 3-Model Ensemble (`TTA`, `LCC+Fill`)** | Sliding (`eval_ensemble.json`) | `93.14%` *(92.97–93.32)* | **`94.13%`** *(93.93–94.31)* | `92.16%` *(91.93–92.39)* | **`4.779`** | **`0.8499`** |

**Individual Model Best `VAL` Dice (`1,288` videos):**
- `2.5D ConvNeXtV2-224`: **`93.06%`** (Ep 15/75)
- `2.5D Swin-Tiny-224`: **`93.06%`** (Ep 25/75)
- `SimLVSeg-3D (scSE + DeepSup)`: **`93.03%`** (Ep 34/60)
- `VAL` 3-Model Ensemble (`0.4 × 3D + 0.3 × ConvNeXtV2 + 0.3 × Swin`, `TTA`): **`93.2656%`** (`results/val_ablation_eval_mode.json`)

> **Why does a `-0.17%` Overall Dice gap remain vs. the Base Paper?**
> We **surpassed** the base paper on **End-Diastole (`94.13%` vs. `93.95%`, `+0.18%`)**, where the LV cavity is largest and boundaries are clearest. The remaining gap comes entirely from **End-Systole (`92.17%` vs. `92.29%`, `-0.12%`)**, where the contracted LV cavity is small, papillary muscles and trabeculations blur the endocardial wall, and 2.5D encoders trained at `batch_size=4` with `lr=3e-4` peaked early (Ep 15–25) before overfitting on `TRAIN`.

---

## Dataset & Splits

This project uses **EchoNet-Dynamic** (`10,030` apical four-chamber videos at `112×112` resolution) with official `FileList.csv` splits and `VolumeTracings.csv` polygon annotations (skipping row-0 long-axis chords):

| Split | Total Videos | Videos with ≥2 Masks | Annotated Frames (ED + ES) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **`TRAIN`** | `7,465` | `7,460` | `14,920` | Stage 1 SSL (all 7,465 videos) & Stage 2 segmentation training |
| **`VAL`** | `1,288` | `1,288` | `2,576` | Per-epoch checkpoint selection & ensemble weight/threshold calibration |
| **`TEST`** | `1,277` | `1,276` | `2,552` | Strictly held-out final evaluation (Overall/ED/ES Dice, 95% CI, EF MAE, R) |
| **Total** | **`10,030`** | **`10,024`** | **`20,048`** | — |

---

## Project Structure

```text
├── src/
│   ├── config.py                  # Paths, EchoNet-Dynamic mean/std, 6 GB VRAM config
│   ├── dataset.py                 # Strict FileList splits, O(1) VolumeTracings, clip augs
│   ├── losses.py                  # CompoundSegmentationLoss (Dice+BCE+Lovasz+Sobel), Consistency
│   ├── models/
│   │   ├── unet3d.py              # 5-stage Residual 3D U-Net + SCSE3D + 3-scale Deep Supervision
│   │   ├── temporal25d.py         # 2.5D U-Net++ (ConvNeXtV2-Tiny / Swin-Tiny, 224x224, TemporalAttn)
│   │   └── super_image.py         # 2D Super Image (4x4 grid + ConvNeXt-Tiny)
│   ├── train_ssl.py               # Stage 1: Dual spatiotemporal masking SSL pre-training
│   ├── train_seg.py               # Stage 2: Weakly supervised training (EMA, DeepSup, resume support)
│   └── evaluate.py                # Stage 3: VAL calibration, center/sliding eval, TTA, LCC+HoleFill, EF
├── app.py                         # Gradio interactive web UI (3-model ensemble + individual models + TTA)
├── checkpoints/                   # Trained weights (seg_3d_94_best.pth, seg_t25d_cnx224_best.pth, seg_t25d_swin224_best.pth, ...)
├── results/                       # Saved JSON metrics (eval_ensemble.json, eval_ensemble_center.json, val_ablation_eval_mode.json)
├── sample_videos/                 # 10 held-out test videos (EF 10.19% to 84.45%) for instant UI demo
├── TRAINING_PLAN_94PLUS.md        # Detailed RTX 4050 time budget & architecture design doc
├── Base_paper.pdf                 # Reference paper (SimLVSeg, Maani et al., 2024)
└── requirements.txt               # Python dependencies
```

---

## Setup & Dataset

1. **Download EchoNet-Dynamic:** Download `EchoNet-Dynamic.zip` (~7 GB) from the [Stanford AIMI Shared Datasets portal](https://stanfordaimi.azurewebsites.net/) (or [EchoNet-Dynamic Project Page](https://echonet.github.io/dynamic/)) and extract it so `EchoNet-Dynamic/Videos/`, `FileList.csv`, and `VolumeTracings.csv` sit in the project root.
2. **Install Dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

---

## Training & Evaluation Commands (6 GB RTX 4050)

Run one GPU job at a time from the project root:

```bash
# 1. 2.5D ConvNeXtV2-Tiny (224x224, 75 epochs)
.venv/bin/python -m src.train_seg --arch t25d --encoder tu-convnextv2_tiny.fcmae_ft_in22k_in1k \
  --decoder-attn scse --use-temporal-attn --img-size 224 --loss-mode compound \
  --ema-decay 0.999 --epochs 75 --warmup-epochs 5 --batch-size 4 --grad-accum 4 \
  --clip-length 9 --stride 2 --save-name seg_t25d_cnx224_best.pth

# 2. 2.5D Swin-Tiny (224x224, 75 epochs)
.venv/bin/python -m src.train_seg --arch t25d --encoder tu-swin_tiny_patch4_window7_224 \
  --decoder-attn scse --use-temporal-attn --img-size 224 --loss-mode compound \
  --ema-decay 0.999 --epochs 75 --warmup-epochs 5 --batch-size 4 --grad-accum 4 \
  --clip-length 9 --stride 2 --save-name seg_t25d_swin224_best.pth

# 3. 3D Dual-Mask SSL (60 epochs)
.venv/bin/python -m src.train_ssl --arch 3d --use-scse --epochs 60 --warmup-epochs 5 \
  --batch-size 4 --grad-accum 4 --clip-length 32 --stride 1 \
  --mask-ratio 0.6 --spatial-block-prob 0.5 --save-name ssl_3d_scse_best.pth

# 4. 3D Weakly Supervised Segmentation (60 epochs, scSE + Deep Supervision + EMA + Consistency)
.venv/bin/python -m src.train_seg --arch 3d --use-scse --deep-supervision \
  --pretrained-ssl ssl_3d_scse_best.pth --loss-mode compound --consistency-weight 0.1 \
  --ema-decay 0.999 --epochs 60 --warmup-epochs 5 --batch-size 4 --grad-accum 4 \
  --clip-length 32 --stride 1 --save-name seg_3d_94_best.pth

# 5. Final Ensemble Evaluation on TEST (Center-mode Dice + Sliding-window full-video EF)
.venv/bin/python -m src.evaluate --arch ensemble --eval-mode center --tta \
  --use-scse --use-temporal-attn --decoder-attn scse \
  --ckpt-3d seg_3d_94_best.pth --weight-3d 0.4 \
  --ckpt-t25d seg_t25d_cnx224_best.pth --encoder-t25d tu-convnextv2_tiny.fcmae_ft_in22k_in1k \
  --img-size-t25d 224 --clip-length-t25d 9 --stride-t25d 2 --weight-t25d 0.3 \
  --ckpt-t25d2 seg_t25d_swin224_best.pth --encoder-t25d2 tu-swin_tiny_patch4_window7_224 \
  --img-size-t25d2 224 --clip-length-t25d2 9 --stride-t25d2 2 --weight-t25d2 0.3 \
  --clip-length-3d 32 --stride-3d 1 --out-name eval_ensemble_center.json
```

---

## Interactive Test UI (`app.py`)

A Gradio web UI (`app.py`) is included with **10 sample held-out test videos** in `sample_videos/` (spanning Ejection Fractions from `10.19%` to `84.45%`) so you can run inference immediately without downloading the full dataset:

```bash
.venv/bin/python app.py
```

### UI Features
- **Upgraded 3-Model Ensemble & Individual Models:** Switch between **`Upgraded 3-Model Ensemble (3D + ConvNeXtV2 + Swin)`** (VAL-calibrated weights `0.4 / 0.3 / 0.3`), **`SimLVSeg-3D (scSE + DeepSup)`**, **`ConvNeXtV2-224 (2.5D)`**, and **`Swin-Tiny-224 (2.5D)`**.
- **Optional HFlip TTA Toggle:** Enable **`Enable TTA (HFlip)`** for maximum segmentation accuracy or leave unchecked for fast interactive inference.
- **Browser-Ready LV Overlay Video:** Renders an H.264 `.mp4` (`ffmpeg`) showing the predicted LV mask and contour across every frame.
- **Clinical Ejection Fraction & Cycle Plot:** Computes smoothed volume EF ($V \propto A^{1.5}$, `P95/P5`), cardiac function classification, side-by-side ED/ES frames, and the LV area curve across the cardiac cycle.
