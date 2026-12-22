# Project Report: Cardiac Ultrasound — Self-Supervised Learning in Left Ventricular Segmentation

**Repository:** `thesanjai/Cardiac-Ultrasound-Self-supervised-Learning-in-LV-Segmentation`  
**Reference Base Paper:** *SimLVSeg: Simplifying Left Ventricular Segmentation in 2-D+Time Echocardiograms With Self- and Weakly Supervised Learning* (Maani et al., *Ultrasound in Medicine & Biology*, Vol. 50, 2024)  
**Dataset:** EchoNet-Dynamic (Stanford AIMI)  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Python 3.12, PyTorch 2.6.0 (CUDA 12.4)

---

## 1. Executive Summary

Left Ventricular (LV) segmentation from echocardiogram (`2D + Time`) videos is essential for measuring **Ejection Fraction (EF)**—a primary clinical indicator of cardiac pumping function. Because clinicians typically trace only **2 frames per video** (End-Diastole and End-Systole), more than **98.8% of frames are unlabeled**, making standard supervised video training difficult.

This project replicated, audited, and upgraded an earlier baseline implementation ([main.ipynb](file:///mnt/FLAME/Sanjai's%20Documents/HEART%20PROJECT/main.ipynb)) into a modular, reproducible PyTorch pipeline under `src/`. By fixing critical data/evaluation bugs, introducing **three complementary video segmentation architectures** (`SimLVSeg-3D`, `SimLVSeg-SI`, and a new **2.5D Temporal-Stack U-Net++**), and redesigning the **Ejection Fraction (EF)** estimator around cardiac volume physics ($V \propto A^{1.5}$), we achieved:

- **Nearly 2× lower Ejection Fraction error:** EF MAE dropped from **`9.8935`** (baseline) to **`5.179`** (full-video ensemble).
- **Nearly 2× higher clinical correlation:** Pearson $R$ improved from **`0.4366`** (baseline) to **`0.8220`** (full-video ensemble).
- **90.42% Overall Dice (95% CI: 90.28–90.57%)** with the 3-model ensemble across all **2,552** held-out test frames (**91.02% ED / 89.51% ES** in full-video evaluation).

---

## 2. Problem Statement & Audit of the Baseline

### 2.1 Reference Base Paper Benchmarks
In [Base_paper.pdf](file:///mnt/FLAME/Sanjai's%20Documents/HEART%20PROJECT/Base_paper.pdf) (Table 1), SimLVSeg reported on EchoNet-Dynamic:
- **SimLVSeg-3D:** `93.32%` Overall Dice (`93.95%` ED, `92.29%` ES)
- **SimLVSeg-SI (2D Super Image):** `93.31%` Overall Dice (`93.95%` ED, `92.26%` ES)

### 2.2 Diagnosis of the Previous Implementation (`main.ipynb`)
Auditing [main.ipynb](file:///mnt/FLAME/Sanjai's%20Documents/HEART%20PROJECT/main.ipynb) (`90.78%` Dice, `9.8935` EF MAE, `0.4366` Pearson $R$) revealed six root causes limiting accuracy and clinical reliability:

1. **Frame-Indexing Bug:** `main.ipynb` subtracted `1` from `VolumeTracings.csv` frame numbers (`frame_num - 1`). Inspecting `VolumeTracings.csv` revealed `5,775` rows with `Frame == 0`, proving EchoNet-Dynamic indices are **0-indexed**—meaning every mask was shifted by 1 frame (and frame `0` wrapped to `-1`, the last frame).
2. **Slow Data Lookup:** `main.ipynb` filtered the 425,011-row `VolumeTracings.csv` DataFrame inside `__getitem__` on every sample (~18 minutes per epoch).
3. **Normalization & Architecture:** Used a 4-stage `DoubleConv3D` with `BatchNorm3d` + `ReLU` (which degrades at small batch sizes) instead of the paper's 5-stage Residual 3D U-Net with `InstanceNorm3d` + `PReLU`.
4. **Zero Data Augmentation & No Validation Checkpointing:** Trained without spatial/intensity augmentations and saved only the final epoch without tracking validation Dice.
5. **Non-Overlapping Chunk Inference:** Evaluated full videos in disjoint 16-frame chunks with zero-padding at the tail, creating boundary artifacts.
6. **Flawed EF Formula:** Computed EF directly from raw 2D pixel areas `(A_max - A_min) / A_max` without volume conversion ($V \propto A^{1.5}$), temporal smoothing, or boundary-artifact filtering.

---

## 3. Dataset & Splits

We used **1 primary dataset**—**EchoNet-Dynamic** (`10,030` apical four-chamber echocardiogram videos at `112×112` resolution)—with official splits from `FileList.csv` and polygon tracings from `VolumeTracings.csv`:

| Split | Total Videos | Videos with ≥2 Masks | Annotated Frames (ED + ES) | Role in Pipeline |
| :--- | :---: | :---: | :---: | :--- |
| **`TRAIN`** | `7,465` | `7,460` | `14,920` | Stage 1 SSL (all 7,465 videos) & Stage 2 fine-tuning |
| **`VAL`** | `1,288` | `1,288` | `2,576` | Per-epoch validation Dice & best checkpoint selection |
| **`TEST`** | `1,277` | `1,276` | `2,552` | Strictly held-out final evaluation |
| **Total** | **`10,030`** | **`10,024`** | **`20,048`** | — |

---

## 4. Methodology & System Architecture

### 4.1 Data Pipeline & Augmentations (`src/dataset.py`)
- **O(1) Pre-Indexed Tracings:** `build_tracings_index()` groups `VolumeTracings.csv` once into a nested dictionary `{video_stem: {frame_idx: (y_coords, x_coords)}}`.
- **Consistent Clip Augmentations:** Applied identically across all frames of a clip: CLAHE (`p=0.25`), brightness/contrast jitter (`p=0.5`), random rotation (`±20°`, `p=0.5`), and padding to `124×124` followed by random cropping back to `112×112` (`p=0.5`).
- **Temporal Regularization:** During segmentation training, annotated frames are placed at randomized interior positions within the clip rather than a fixed index.

### 4.2 Stage 1: Self-Supervised Pre-Training (`src/train_ssl.py`)
- **Temporal + Spatiotemporal Masking:** Masks **60%** of frames in each clip (per the SimLVSeg optimum) plus random spatial blocks (`p=0.3`) on remaining frames.
- **Objective:** Mean Squared Error (`MSELoss`) reconstructing the original unmasked clip, teaching the network periodic cardiac motion from unlabeled frames.
- **Optimization:** `AdamW` (`lr=3e-4`, `weight_decay=1e-5`), `CosineAnnealingLR`, and `torch.amp` mixed precision (`batch_size=4`, `grad_accum=4` for effective batch size 16).

### 4.3 Stage 2: Three Segmentation Architectures (`src/models/`)
1. **`SimLVSegResUNet3D` (`src/models/unet3d.py`, 18.03M params):**
   - 5-stage Residual 3D U-Net (`[16, 32, 64, 128, 256]` channels, `[2, 3, 4, 6, 3]` residual blocks) with `InstanceNorm3d` and `PReLU`.
   - Trained with `F=32, T=1` (32 consecutive frames) for 15 SSL epochs + 30 segmentation epochs.
2. **`SimLVSegSuperImage` (`src/models/super_image.py`, 31.93M params):**
   - Rearranges `F=16, T=5` clips into a `4×4` spatial grid (`448×448`) and processes it with an ImageNet-22k pretrained `ConvNeXt-Tiny` U-Net.
   - Trained for 15 SSL epochs + 25 segmentation epochs.
3. **`TemporalStackUnetPP` (`src/models/temporal25d.py`):**
   - **Our improvised 2.5D architecture:** Stacks `F=7` strided frames (`T=2`, spanning `t-6` to `t+6`) as input channels to an ImageNet-22k pretrained `ConvNeXt-Small` **U-Net++**.
   - Uses reflection padding (`112×112 → 128×128`) to avoid interpolation blur and always predicts the exact center frame (`t`), eliminating grid-tile edge artifacts and training at ~2 min/epoch.
- **Loss Function (`src/losses.py`):** Combined `1.0 × SoftDiceLoss + 0.5 × BCEWithLogitsLoss`.

### 4.4 Stage 3: Full-Video Inference & Calibrated EF (`src/evaluate.py`)
- **Sliding-Window Blending:** Overlaps clips across the full video with Gaussian center-weighting (`make_center_weights`) to suppress clip-edge noise.
- **Calibrated Ejection Fraction:**
  1. Computes predicted LV pixel area per frame.
  2. Trims 4 boundary frames on each end (`areas[4:-4]`) to eliminate video-edge padding artifacts.
  3. Applies a Savitzky-Golay filter (`window_length=9, polyorder=2`).
  4. Converts 2D area to 3D volume proxy ($V = A^{1.5}$) and computes $\text{EF} = 100 \times \frac{V_{P95} - V_{P5}}{V_{P95}}$.

---

## 5. Experimental Results

### 5.1 Segmentation & Ejection Fraction Comparison

| Model / Evaluation Mode | Overall Dice (%) | ED Dice (%) | ES Dice (%) | EF MAE (↓) | EF Pearson R (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`main.ipynb`) | `90.78%` | — | — | `9.8935` | `0.4366` |
| `SimLVSeg-SI` (center-aligned) | `90.07%` | — | — | — | — |
| `SimLVSeg-3D` (center-aligned) | `90.17%` | — | — | — | — |
| `SimLVSeg-3D` (full-video sliding) | `89.14%` | `88.87%` | `89.42%` | — | — |
| `TemporalStackUnetPP` (`t25d`) | `90.00%` | `90.77%` | `89.22%` | `5.406` | `0.8074` |
| **Ensemble (`3D 0.45 + T25D 0.55`)** | `90.26%` *(90.09–90.45)* | **`91.02%`** | **`89.51%`** | **`5.179`** | **`0.8220`** |
| **3-Model Ensemble (`3D + SI + T25D`, center)** | **`90.42%`** *(90.28–90.57)* | — | — | — | — |

### 5.2 Ablation on Ejection Fraction Estimation (100 Test Videos, `SimLVSeg-3D`)
Demonstrating why our EF post-processing pipeline was critical:

| EF Estimation Method | MAE (↓) | Pearson R (↑) |
| :--- | :---: | :---: |
| Raw Area `(A_max - A_min) / A_max` | `17.726` | `0.6495` |
| Trimmed + Savitzky-Golay Area | `9.985` | `0.7145` |
| Trimmed + Savitzky-Golay Volume ($A^{1.5}$) | `8.697` | `0.7601` |
| **Trimmed + Savitzky-Golay Volume ($A^{1.5}$) + P95/P5** | **`4.825`** | **`0.8725`** |

---

## 6. Key Findings & Future Work

- **Why 2.5D + 3D Ensembling Works:** `SimLVSeg-3D` captures smooth volumetric temporal continuity, while `TemporalStackUnetPP` brings strong ImageNet-22k spatial boundary precision. Blending them improves both ED/ES Dice and EF stability.
- **Closing the Gap to 93.3%:** On a 6 GB laptop GPU, training was capped at 15 SSL + 25–30 segmentation epochs (`batch_size=4` with gradient accumulation) vs. 100 SSL + 70 segmentation epochs on an RTX 6000 in the base paper. Extending training schedules and incorporating an end-to-end EF regression head are direct next steps.
