# Cardiac Ultrasound: Self-Supervised Learning in LV Segmentation

Automatic **Left Ventricle (LV) segmentation** and **Ejection Fraction (EF) estimation** from echocardiogram videos (`2D + Time`), inspired by **SimLVSeg** (*Maani et al., Ultrasound in Medicine & Biology, 2024*) and extended with an ImageNet-pretrained **2.5D Temporal-Stack U-Net++** and **multi-model ensembling**.

---

## Why This Project?

Clinicians typically annotate only **2 frames** per echocardiogram video—**End-Diastole (ED)** and **End-Systole (ES)**—leaving >98% of frames unlabeled. This project solves sparse annotation by:
1. **Self-Supervised Pre-training (SSL):** Masks 60% of frames (+ random spatial blocks) and trains the network to reconstruct missing cardiac motion.
2. **Weakly Supervised Fine-Tuning:** Trains on full video clips while computing segmentation loss (`Dice + BCE`) only on the annotated ED/ES frames.
3. **Multi-Architecture Ensembling & Calibrated EF:** Combines **SimLVSeg-3D**, **SimLVSeg-SI (2D Super Image)**, and **TemporalStackUnetPP (2.5D)**, and estimates Ejection Fraction using smoothed LV volume ($V \propto A^{1.5}$) with `P95/P5` percentiles.

---

## Dataset & Splits

This project uses **1 dataset** (**EchoNet-Dynamic**, Stanford AIMI) containing **10,030** apical four-chamber (`112×112` px) echocardiogram videos. *(The reference SimLVSeg paper also evaluates out-of-distribution generalization on the 500-video **CAMUS** dataset.)*

Only **2 frames per video** (End-Diastole and End-Systole) have ground-truth LV polygon tracings in `VolumeTracings.csv` (<1.2% of all frames). Videos are categorized using the official `Split` column in `FileList.csv`:

| Split | Total Videos | Videos with ≥2 Masks | Annotated Frames (ED + ES) | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **`TRAIN`** | `7,465` | `7,460` | `14,920` | Stage 1 SSL pre-training (all 7,465 videos) & Stage 2 fine-tuning |
| **`VAL`** | `1,288` | `1,288` | `2,576` | Per-epoch validation Dice & best checkpoint selection |
| **`TEST`** | `1,277` | `1,276` | `2,552` | Held-out final evaluation (Dice, 95% CI, EF MAE, Pearson R) |
| **Total** | **`10,030`** | **`10,024`** | **`20,048`** | — |

---

## Results on EchoNet-Dynamic Test Set (1,276 Videos / 2,552 Frames)

| Model / Method | Overall Dice (%) | ED Dice (%) | ES Dice (%) | EF MAE (↓) | EF Pearson R (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Notebook (`main.ipynb`) | `90.78%` | — | — | `9.8935` | `0.4366` |
| **SimLVSeg-SI** (`ConvNeXt-Tiny`, `F=16, T=5`) | `90.07%` | — | — | — | — |
| **SimLVSeg-3D** (`ResUNet3D`, `F=32, T=1`) | `90.17%` | — | — | — | — |
| **TemporalStackUnetPP** (`ConvNeXt-Small`, `F=7, T=2`) | `90.00%` | `90.77%` | `89.22%` | `5.406` | `0.8074` |
| **Full-Video Ensemble (`3D + T25D`)** | `90.26%` | `91.02%` | `89.51%` | **`5.179`** | **`0.8220`** |
| **3-Model Center-Aligned Ensemble (`3D + SI + T25D`)** | **`90.42%`** | — | — | — | — |

> **Key Improvement:** Ejection Fraction MAE improved nearly **2×** (`9.89 → 5.18`) and Pearson correlation nearly **2×** (`0.4366 → 0.8220`).

---

## Project Structure

```text
├── src/
│   ├── config.py               # Paths, image sizes, and device config
│   ├── dataset.py              # O(1) indexed VolumeTracings, clip sampling & augmentations
│   ├── losses.py               # Soft Dice + BCEWithLogits loss and Dice metric
│   ├── models/
│   │   ├── unet3d.py           # 5-stage Residual 3D U-Net (InstanceNorm3d + PReLU)
│   │   ├── super_image.py      # 2D Super Image (4x4 grid + ConvNeXt-Tiny)
│   │   └── temporal25d.py      # 2.5D 7-frame Temporal-Stack U-Net++ (ConvNeXt-Small)
│   ├── train_ssl.py            # Stage 1: Self-supervised temporal masking pre-training
│   ├── train_seg.py            # Stage 2: Weakly supervised segmentation fine-tuning
│   └── evaluate.py             # Sliding-window test evaluation & EF estimation
├── app.py                      # Gradio interactive web UI for LV segmentation & EF
├── sample_videos/              # 10 held-out test videos (low -> high EF) + metadata
├── results/                    # Saved JSON evaluation metrics
├── OLD /                       # Original baseline notebook (main.ipynb) & thesis PDF
├── Base_paper.pdf              # Reference paper (SimLVSeg, 2024)
└── PROJECT_REPORT.md           # Full end-to-end technical project report
```

---

## Setup & Dataset

### 1. Download EchoNet-Dynamic
Download `EchoNet-Dynamic.zip` (~7 GB) from the [Stanford AIMI Shared Datasets portal](https://stanfordaimi.azurewebsites.net/) (or [EchoNet-Dynamic Project Page](https://echonet.github.io/dynamic/)) and extract it into the project root so the structure looks like:
```text
EchoNet-Dynamic/
└── Videos/
    ├── 0X100009310A3BD7FC.avi
    └── ...
FileList.csv
VolumeTracings.csv
```

### 2. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## How to Train & Evaluate

### 1. Self-Supervised Pre-training (Stage 1)
```bash
# SimLVSeg-3D (32 frames, stride 1)
python -m src.train_ssl --arch 3d --clip-length 32 --stride 1 --epochs 15 --batch-size 4 --grad-accum 4

# SimLVSeg-SI (16 frames, stride 5)
python -m src.train_ssl --arch si --clip-length 16 --stride 5 --epochs 15 --batch-size 4 --grad-accum 4
```

### 2. Weakly Supervised Segmentation (Stage 2)
```bash
# SimLVSeg-3D
python -m src.train_seg --arch 3d --clip-length 32 --stride 1 --pretrained-ssl ssl_3d_best.pth --epochs 30 --batch-size 4 --grad-accum 4

# SimLVSeg-SI
python -m src.train_seg --arch si --clip-length 16 --stride 5 --pretrained-ssl ssl_si_best.pth --epochs 25 --batch-size 4 --grad-accum 4

# 2.5D Temporal-Stack U-Net++
python -m src.train_seg --arch t25d --encoder tu-convnext_small.fb_in22k_ft_in1k --clip-length 7 --stride 2 --epochs 30 --batch-size 16 --grad-accum 1
```

### 3. Evaluate on Test Set
```bash
# Evaluate 3D + T25D Ensemble
python -m src.evaluate --arch ensemble --weight-3d 0.45 --weight-t25d 0.55
```

### 4. Interactive Test UI (`app.py`)

A Gradio web UI (`app.py`) is included along with **10 sample EchoNet-Dynamic test videos** in `sample_videos/` (spanning low, normal, and high Ejection Fraction from `10.19%` to `84.45%`) so you can test the models without downloading the full 7 GB dataset.

#### How to Run the UI
```bash
# Option 1: Using the project virtual environment directly
.venv/bin/python app.py

# Option 2: With activated virtual environment
source .venv/bin/activate
python app.py
```
The app automatically finds a free local port, prints the URL (`http://127.0.0.1:<port>`), and opens in your browser.

#### UI Features
- **10 Built-In Sample Test Videos (`Dropdown`):** Instantly select any of the 10 held-out test `.avi` videos with their Ground-Truth EF displayed.
- **Custom Video Upload (`.avi` / `.mp4`):** Upload your own echocardiogram video—automatically resized and normalized to `112×112` grayscale.
- **Model Selector:** Switch between **`Ensemble (3D + T25D)`** (recommended), **`SimLVSeg-3D`**, and **`TemporalStackUnetPP (T25D)`**.
- **Browser-Ready LV Overlay Video:** Renders an H.264 `.mp4` video (`ffmpeg`) showing the predicted left ventricle mask and contour across every frame.
- **Clinical Ejection Fraction (EF) Summary:** Estimates EF (%) using smoothed LV volume ($V \propto A^{1.5}$, `P95/P5`), classifies cardiac function (*Reduced*, *Mildly Reduced*, *Normal*, or *Hyperdynamic*), and compares against Ground-Truth EF when testing sample videos.
- **ED / ES & Cardiac Cycle Plot:** Displays side-by-side **End-Diastole (ED)** and **End-Systole (ES)** segmentation frames alongside the raw & smoothed **LV Area Curve** across the cardiac cycle.
