# EchoNet-Dynamic >=94% Dice Training Plan (6 GB RTX 4050)

## 1. Objective & Baseline Gap Analysis
- **Target:** **>=94.0%–94.5% Overall Test Dice** on EchoNet-Dynamic (`FileList.csv` `TEST` split), surpassing SimLVSeg's published **93.32%** benchmark.
- **Hardware Constraint:** NVIDIA **RTX 4050 Laptop GPU (6 GB VRAM)** using `torch.amp` mixed precision (`fp16`) + gradient accumulation (**one GPU job at a time**, never parallel GPU jobs).

### Algorithmic Upgrades Driving >=94% Dice
1. **High-Resolution `224x224` 2.5D ConvNeXtV2-Tiny (`src/models/temporal25d.py`):**
   - `TemporalStackUnetPP` with `tu-convnextv2_tiny.fcmae_ft_in22k_in1k` (FCMAE-pretrained Global Response Normalization), `TemporalChannelAttention` stem, `scSE` decoder attention, and bicubic upscaling `112x112 -> 224x224` (doubling decoder skip resolutions to `112, 56, 28, 14` instead of a `4x4` bottleneck at `128x128`) + bilinear logit downsampling back to `112x112`.
2. **Diverse 2nd `224x224` 2.5D Transformer Backbone (`tu-swin_tiny_patch4_window7_224`):**
   - Hierarchical shifted-window self-attention (`Swin-Tiny` U-Net++ with `scSE` + `TemporalChannelAttention`) provides global LV/LA boundary context complementary to ConvNeXtV2's local depthwise convolutions.
3. **Upgraded 3D Backbone (`src/models/unet3d.py`):**
   - `SimLVSegResUNet3D` enhanced with 3D Spatial-Channel Squeeze-and-Excitation (`SCSE3D`) and 3-scale Deep Supervision (`ds_weights=(1.0, 0.4, 0.2)`), pretrained via Dual Spatiotemporal FCMAE-style SSL (`60%` temporal + multi-block spatial masking).
4. **Compound Boundary-Aware + Consistency Loss (`src/losses.py`):**
   - `1.0 * SoftDice + 0.5 * BCEWithLogits + 0.5 * LovaszHinge + 0.3 * SobelBoundary`
   - Semi-supervised `TemporalConsistencyLoss` (`weight=0.1`) between student and EMA teacher on unlabeled clip frames.
5. **Training, TTA & Post-Processing (`src/train_seg.py`, `src/evaluate.py`):**
   - `ModelEMA` (`decay=0.999`), linear warmup + `CosineAnnealingLR`, gradient clipping (`max_norm=1.0`), temporal-reverse augmentation (`p=0.5` with `pos` update), and SimLVSeg-aligned spatial/intensity augmentations + ultrasound speckle.
   - HFlip + temporal-shift TTA (`--tta`), `binary_fill_holes` + Largest Connected Component (`--postprocess`), and **VAL-only ensemble weight & threshold calibration** (`--calibrate-on-val`).

---

## 2. Strict `FileList.csv` Split Discipline
All scripts enforce `load_splits(tracings_index=tracings_index, min_tracings=2)` in `src/dataset.py`:
- **`TRAIN` split:** Used exclusively by `train_ssl.py` and `train_seg.py` training loaders.
- **`VAL` split:** Used exclusively for checkpoint selection in `train_seg.py` and ensemble weight/threshold calibration (`--calibrate-on-val`) in `evaluate.py`.
- **`TEST` split:** Held out completely until the single final evaluation run in `evaluate.py`.
- **`VolumeTracings.csv`:** Row 0 (long-axis line) is skipped when `len(grp) > 2`; remaining short-axis chord endpoints are rasterized with `skimage.draw.polygon`. Videos with `<2` traced frames are excluded.

---

## 3. RTX 4050 (6 GB VRAM) Resource & Time Budget

### Measured & Scaled Per-Epoch Speeds on RTX 4050
- **3D SSL (`F=32, T=1, bs=4, grad_accum=4, AMP`):** ~**5.8 min/epoch** (~4.6–4.9 GB VRAM)
- **3D SEG (`F=32, T=1, bs=4, grad_accum=4, AMP`):** ~**12.5 min/epoch** (~4.8–5.2 GB VRAM)
- **SI SSL (`F=16, T=5, bs=4, grad_accum=4, AMP`):** ~**3.7 min/epoch** (~4.2–4.6 GB VRAM)
- **2.5D SEG (`128x128`, `F=9, T=2, bs=8, grad_accum=2, AMP`):** ~**2.0 min/epoch** (~2.8–3.3 GB VRAM)
- **2.5D SEG (`224x224`, `F=9, T=2, bs=4, grad_accum=4, AMP`):** ~**3.5–4.0 min/epoch est.** (~3.5–4.5 GB VRAM)

### Increased-Epoch Schedule for >=94% Dice (Sequential Execution)
| Stage | Architecture | Epochs | Min / Epoch | Stage Time | Output Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1: 2.5D ConvNeXtV2-224** | `ConvNeXtV2-Tiny` + `scSE` + `TemporalAttn` (`224x224, F=9, T=2`) | 75 | ~3.75 min est. | **~4.69 hrs** | `seg_t25d_cnx224_best.pth` |
| **2: 2.5D Swin-Tiny-224** | `Swin-Tiny` + `scSE` + `TemporalAttn` (`224x224, F=9, T=2`) | 75 | ~3.75 min est. | **~4.69 hrs** | `seg_t25d_swin224_best.pth` |
| **3A: 3D Dual-Mask SSL** | `SimLVSegResUNet3D` + `scSE` (`F=32, T=1`) | 60 | 5.8 min | **5.80 hrs** | `ssl_3d_scse_best.pth` |
| **3B: 3D SEG (DeepSup+EMA)** | `SimLVSegResUNet3D` + `scSE` + DeepSup + EMA (`F=32, T=1`) | 60 | 12.5 min | **12.50 hrs** | `seg_3d_94_best.pth` |
| **4: Final Eval (TTA+PP)** | 3-Model VAL-Calibrated Ensemble + HFlip/Temporal TTA + LCC | — | — | **~0.25 hrs** | `results/eval_ensemble.json` |
| **Total (3-Model Diverse)** | **ConvNeXtV2-224 + Swin-224 + 3D-scSE** | **270** | — | **~27.93 hrs** | `results/eval_ensemble.json` |

*(Optional 4th model: **SI SSL** 40 ep × 3.7 min = **2.47 hrs** + **SI SEG** 50 ep × ~4.5 min est. = **~3.75 hrs**.)*

---

## 4. Exact Sequential Commands for `@trainer`

> Run from `/mnt/FLAME/Sanjai's Documents/HEART PROJECT` using `.venv/bin/python`, **one GPU job at a time**.

### Stage 1: 2.5D ConvNeXtV2-Tiny (`224x224`, 75 epochs)
```bash
.venv/bin/python -m src.train_seg \
  --arch t25d \
  --encoder tu-convnextv2_tiny.fcmae_ft_in22k_in1k \
  --decoder-attn scse --use-temporal-attn --img-size 224 \
  --loss-mode compound --ema-decay 0.999 \
  --epochs 75 --warmup-epochs 5 \
  --batch-size 4 --grad-accum 4 \
  --clip-length 9 --stride 2 \
  --save-name seg_t25d_cnx224_best.pth
```

### Stage 2: 2.5D Swin-Tiny (`224x224`, 75 epochs)
```bash
.venv/bin/python -m src.train_seg \
  --arch t25d \
  --encoder tu-swin_tiny_patch4_window7_224 \
  --decoder-attn scse --use-temporal-attn --img-size 224 \
  --loss-mode compound --ema-decay 0.999 \
  --epochs 75 --warmup-epochs 5 \
  --batch-size 4 --grad-accum 4 \
  --clip-length 9 --stride 2 \
  --save-name seg_t25d_swin224_best.pth
```

### Stage 3A: 3D Dual-Mask Self-Supervised Pretraining (60 epochs)
```bash
.venv/bin/python -m src.train_ssl \
  --arch 3d --use-scse \
  --epochs 60 --warmup-epochs 5 \
  --batch-size 4 --grad-accum 4 \
  --clip-length 32 --stride 1 \
  --mask-ratio 0.6 --spatial-block-prob 0.5 \
  --save-name ssl_3d_scse_best.pth
```

### Stage 3B: 3D Weakly Supervised Segmentation (60 epochs)
```bash
.venv/bin/python -m src.train_seg \
  --arch 3d --use-scse --deep-supervision \
  --pretrained-ssl ssl_3d_scse_best.pth \
  --loss-mode compound --consistency-weight 0.1 --ema-decay 0.999 \
  --epochs 60 --warmup-epochs 5 \
  --batch-size 4 --grad-accum 4 \
  --clip-length 32 --stride 1 \
  --save-name seg_3d_94_best.pth
```

### Stage 4: VAL-Calibrated 3-Model Ensemble + TTA + LCC/Hole-Fill Evaluation (Single Final TEST Run)
```bash
.venv/bin/python -m src.evaluate \
  --arch ensemble --tta --postprocess --calibrate-on-val \
  --use-scse --use-temporal-attn --decoder-attn scse \
  --ckpt-3d seg_3d_94_best.pth \
  --ckpt-t25d seg_t25d_cnx224_best.pth \
  --encoder-t25d tu-convnextv2_tiny.fcmae_ft_in22k_in1k \
  --img-size-t25d 224 --clip-length-t25d 9 --stride-t25d 2 \
  --ckpt-t25d2 seg_t25d_swin224_best.pth \
  --encoder-t25d2 tu-swin_tiny_patch4_window7_224 \
  --img-size-t25d2 224 --clip-length-t25d2 9 --stride-t25d2 2 \
  --clip-length-3d 32 --stride-3d 1
```
