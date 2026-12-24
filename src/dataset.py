import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from skimage.draw import polygon
from torch.utils.data import Dataset

from .config import FILE_LIST_CSV, IMAGE_SIZE, PAD_SIZE, VIDEOS_DIR, VOLUME_TRACINGS_CSV


def load_splits(
    file_list_csv=FILE_LIST_CSV,
    tracings_index: Optional[Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]]] = None,
    min_tracings: int = 0,
) -> Tuple[List[str], List[str], List[str], pd.DataFrame]:
    """
    Load strict TRAIN / VAL / TEST splits from FileList.csv.
    When `tracings_index` and `min_tracings > 0` are provided, drops videos with
    fewer than `min_tracings` traced frames (matching SimLVSeg's >=2 filter).
    """
    df = pd.read_csv(file_list_csv)
    df["Split"] = df["Split"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates(subset=["FileName"])

    if tracings_index is not None and min_tracings > 0:
        valid_mask = df["FileName"].map(
            lambda s: len(tracings_index.get(str(s), {})) >= min_tracings
        )
        df = df[valid_mask]

    train_files = df[df["Split"] == "TRAIN"]["FileName"].tolist()
    val_files = df[df["Split"] == "VAL"]["FileName"].tolist()
    test_files = df[df["Split"] == "TEST"]["FileName"].tolist()
    return train_files, val_files, test_files, df.set_index("FileName")


def build_tracings_index(
    tracings_csv=VOLUME_TRACINGS_CSV,
) -> Dict[str, Dict[int, np.ndarray]]:
    """
    Pre-index VolumeTracings.csv into {video_stem: {frame_idx: binary_mask (112, 112)}}.
    Pre-computing or pre-grouping makes Dataset.__getitem__ O(1) instead of scanning 425k rows.
    """
    df = pd.read_csv(tracings_csv)
    # Strip .avi once
    df["stem"] = df["FileName"].str.replace(".avi", "", regex=False)
    index: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)

    for (stem, frame), grp in df.groupby(["stem", "Frame"], sort=False):
        # Row 0 in EchoNet-Dynamic VolumeTracings.csv is the long-axis line (apex to mitral valve);
        # rows 1..N are the short-axis chords defining the LV endocardial contour.
        if len(grp) > 2:
            y_coords = np.concatenate([grp["Y1"].values[1:], grp["Y2"].values[1:][::-1]])
            x_coords = np.concatenate([grp["X1"].values[1:], grp["X2"].values[1:][::-1]])
        else:
            y_coords = np.concatenate([grp["Y1"].values, grp["Y2"].values[::-1]])
            x_coords = np.concatenate([grp["X1"].values, grp["X2"].values[::-1]])
        index[stem][int(frame)] = (y_coords, x_coords)

    return index


def coords_to_mask(
    coords: Tuple[np.ndarray, np.ndarray], height: int = IMAGE_SIZE, width: int = IMAGE_SIZE
) -> np.ndarray:
    y_coords, x_coords = coords
    y_coords = np.clip(y_coords, 0.0, height - 1.0)
    x_coords = np.clip(x_coords, 0.0, width - 1.0)
    mask = np.zeros((height, width), dtype=np.float32)
    rr, cc = polygon(y_coords, x_coords, shape=(height, width))
    mask[rr, cc] = 1.0
    return mask


def load_video_gray(video_stem: str, videos_dir=VIDEOS_DIR) -> Optional[np.ndarray]:
    """Load an .avi video as uint8 array of shape (T, H, W)."""
    video_path = str(videos_dir / f"{video_stem}.avi")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        return None
    return np.stack(frames, axis=0)


def apply_clip_augmentations(
    clip: np.ndarray,
    mask: Optional[np.ndarray] = None,
    p_clahe: float = 0.5,
    p_jitter: float = 0.5,
    p_gamma: float = 0.3,
    p_speckle: float = 0.25,
    p_rotate: float = 0.75,
    p_crop: float = 0.5,
    p_hflip: float = 0.25,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Apply consistent spatial/intensity augmentations across all frames of a clip.
    Follows SimLVSeg (CLAHE, ColorJitter, Rotate +/-20, Pad 124 -> RandomCrop 112)
    plus ultrasound speckle, gamma, and optional horizontal flip.
    clip: (F, H, W) uint8
    mask: optional (H, W) float32
    """
    f, h, w = clip.shape

    if random.random() < p_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clip = np.stack([clahe.apply(clip[i]) for i in range(f)], axis=0)

    clip_f = clip.astype(np.float32) / 255.0

    if random.random() < p_jitter:
        alpha = random.uniform(0.8, 1.2)  # contrast
        beta = random.uniform(-0.15, 0.15)  # brightness
        clip_f = np.clip(clip_f * alpha + beta, 0.0, 1.0)

    if random.random() < p_gamma:
        gamma = random.uniform(0.85, 1.15)
        clip_f = np.power(np.clip(clip_f, 1e-6, 1.0), gamma)

    if random.random() < p_speckle:
        noise = np.random.normal(0.0, random.uniform(0.01, 0.04), size=clip_f.shape).astype(
            np.float32
        )
        clip_f = np.clip(clip_f + clip_f * noise, 0.0, 1.0)

    if random.random() < p_hflip:
        clip_f = clip_f[:, :, ::-1].copy()
        if mask is not None:
            mask = mask[:, ::-1].copy()

    if random.random() < p_rotate:
        angle = random.uniform(-20.0, 20.0)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        clip_f = np.stack(
            [
                cv2.warpAffine(
                    clip_f[i], mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
                )
                for i in range(f)
            ],
            axis=0,
        )
        if mask is not None:
            mask = cv2.warpAffine(
                mask, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            mask = (mask >= 0.5).astype(np.float32)

    if random.random() < p_crop:
        pad = (PAD_SIZE - h) // 2
        clip_pad = np.pad(clip_f, ((0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=0)
        top = random.randint(0, PAD_SIZE - h)
        left = random.randint(0, PAD_SIZE - w)
        clip_f = clip_pad[:, top : top + h, left : left + w]
        if mask is not None:
            mask_pad = np.pad(mask, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
            mask = mask_pad[top : top + h, left : left + w]

    return clip_f, mask


def extract_strided_clip(
    video: np.ndarray,
    center_or_start: int,
    clip_length: int,
    stride: int,
    is_center: bool = True,
    target_pos: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Extract a clip of `clip_length` frames with temporal `stride`.
    Zero-pads or clamps cleanly at video boundaries.
    Returns (clip (F, H, W), index_in_clip_of_center_frame).
    """
    total_frames, h, w = video.shape
    if is_center:
        pos = target_pos if target_pos is not None else (clip_length // 2)
        indices = [center_or_start + (i - pos) * stride for i in range(clip_length)]
    else:
        pos = 0
        indices = [center_or_start + i * stride for i in range(clip_length)]

    clip = np.zeros((clip_length, h, w), dtype=video.dtype)
    for out_idx, src_idx in enumerate(indices):
        if 0 <= src_idx < total_frames:
            clip[out_idx] = video[src_idx]
    return clip, pos


class EchoPretrainDataset(Dataset):
    """Self-supervised pre-training dataset sampling random strided clips."""

    def __init__(
        self,
        file_list: List[str],
        clip_length: int = 32,
        stride: int = 1,
        augment: bool = True,
    ):
        self.file_list = file_list
        self.clip_length = clip_length
        self.stride = stride
        self.augment = augment

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> torch.Tensor:
        video = load_video_gray(self.file_list[idx])
        if video is None:
            return self.__getitem__(random.randint(0, len(self) - 1))

        total_frames = video.shape[0]
        span = (self.clip_length - 1) * self.stride + 1
        if total_frames > span:
            start = random.randint(0, total_frames - span)
        else:
            start = 0

        clip, _ = extract_strided_clip(
            video, start, self.clip_length, self.stride, is_center=False
        )
        if self.augment:
            clip_f, _ = apply_clip_augmentations(clip, mask=None, p_clahe=0.2, p_crop=0.3)
        else:
            clip_f = clip.astype(np.float32) / 255.0

        return torch.from_numpy(clip_f).unsqueeze(0)  # (1, F, H, W)


class EchoSegDataset(Dataset):
    """
    Weakly supervised segmentation dataset.
    - During training: picks an annotated frame (ED or ES) and places it at a random
      position inside [clip_length//4, 3*clip_length//4] for temporal regularization.
    - During validation: deterministically evaluates BOTH annotated frames centered.
    """

    def __init__(
        self,
        file_list: List[str],
        tracings_index: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]],
        clip_length: int = 32,
        stride: int = 1,
        is_train: bool = True,
        augment: bool = True,
        center_only: bool = False,
        p_reverse: float = 0.5,
    ):
        self.clip_length = clip_length
        self.stride = stride
        self.is_train = is_train
        self.augment = augment
        self.center_only = center_only
        self.p_reverse = p_reverse
        self.tracings_index = tracings_index

        self.samples: List[Tuple[str, Optional[int]]] = []
        if is_train:
            # Keep videos that have at least 1 traced frame; sample both frames per epoch
            for stem in file_list:
                frames = sorted(tracings_index.get(stem, {}).keys())
                for f in frames:
                    self.samples.append((stem, f))
        else:
            for stem in file_list:
                frames = sorted(tracings_index.get(stem, {}).keys())
                for f in frames:
                    self.samples.append((stem, f))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        stem, frame_idx = self.samples[idx]
        video = load_video_gray(stem)
        if video is None or frame_idx is None:
            return self.__getitem__(random.randint(0, len(self) - 1))

        total_frames = video.shape[0]
        # Clamp frame_idx just in case
        safe_frame_idx = min(max(frame_idx, 0), total_frames - 1)
        coords = self.tracings_index[stem][frame_idx]
        mask = coords_to_mask(coords)

        if self.is_train and not self.center_only:
            target_pos = random.randint(self.clip_length // 4, (3 * self.clip_length) // 4)
        else:
            target_pos = self.clip_length // 2

        clip, pos = extract_strided_clip(
            video,
            safe_frame_idx,
            self.clip_length,
            self.stride,
            is_center=True,
            target_pos=target_pos,
        )

        if self.is_train and self.augment:
            clip_f, mask = apply_clip_augmentations(clip, mask=mask)
            if self.p_reverse > 0 and random.random() < self.p_reverse:
                clip_f = clip_f[::-1].copy()
                pos = self.clip_length - 1 - pos
        else:
            clip_f = clip.astype(np.float32) / 255.0

        return (
            torch.from_numpy(clip_f).unsqueeze(0),  # (1, F, H, W)
            torch.from_numpy(mask),  # (H, W)
            pos,
        )


class EchoEvalDataset(Dataset):
    """Full-video evaluation dataset for Test Dice and Ejection Fraction (EF)."""

    def __init__(
        self,
        file_list: List[str],
        file_list_df: pd.DataFrame,
        tracings_index: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]],
    ):
        self.file_list = [
            stem for stem in file_list if len(tracings_index.get(stem, {})) >= 2
        ]
        self.file_list_df = file_list_df
        self.tracings_index = tracings_index

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int):
        stem = self.file_list[idx]
        video = load_video_gray(stem)
        if video is None:
            return None

        true_ef = float(self.file_list_df.loc[stem]["EF"])
        frame_nums = sorted(self.tracings_index[stem].keys())[:2]
        true_masks = np.stack(
            [coords_to_mask(self.tracings_index[stem][f]) for f in frame_nums], axis=0
        )

        return {
            "video_name": stem,
            "video": torch.from_numpy(video.astype(np.float32) / 255.0).unsqueeze(0),  # (1, T, H, W)
            "true_ef": true_ef,
            "true_masks": torch.from_numpy(true_masks),  # (2, H, W)
            "mask_indices": torch.tensor(frame_nums, dtype=torch.long),  # (2,)
        }
