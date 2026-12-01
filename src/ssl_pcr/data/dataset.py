from __future__ import annotations

import math
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ssl_pcr.data.preprocessing import (
    DEFAULT_SPATIAL_SIZE,
    DEFAULT_TARGET_SPACING,
    ENHANCED_CT_WIN_MAX,
    ENHANCED_CT_WIN_MIN,
    preprocess_volume,
)

ARM_TO_INT = {"ncrt": 0, "nict": 1}


def _rand_flip_3d(vol: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    for ax in (1, 2, 3):
        if torch.rand(1).item() < p:
            vol = vol.flip(ax)
    return vol


def _rand_rotate_3d(vol: torch.Tensor, max_angle_deg: float = 10.0, p: float = 0.5) -> torch.Tensor:
    if torch.rand(1).item() >= p:
        return vol
    rx = (torch.rand(1).item() * 2 - 1) * max_angle_deg * math.pi / 180
    ry = (torch.rand(1).item() * 2 - 1) * max_angle_deg * math.pi / 180
    rz = (torch.rand(1).item() * 2 - 1) * max_angle_deg * math.pi / 180
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    R = torch.tensor(
        [
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
            [-sy, cy * sx, cx * cy],
        ],
        dtype=vol.dtype,
    )
    theta = torch.cat([R, torch.zeros(3, 1, dtype=vol.dtype)], dim=1).unsqueeze(0)
    grid = F.affine_grid(theta, vol.unsqueeze(0).shape, align_corners=False)
    out = F.grid_sample(vol.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.squeeze(0)


def _rand_zoom_3d(vol: torch.Tensor, min_zoom: float = 0.85, max_zoom: float = 1.15, p: float = 0.3) -> torch.Tensor:
    if torch.rand(1).item() >= p:
        return vol
    s = min_zoom + torch.rand(1).item() * (max_zoom - min_zoom)
    theta = torch.tensor([[[s, 0, 0, 0], [0, s, 0, 0], [0, 0, s, 0]]], dtype=vol.dtype)
    grid = F.affine_grid(theta, vol.unsqueeze(0).shape, align_corners=False)
    out = F.grid_sample(vol.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.squeeze(0)


def _rand_gamma(vol: torch.Tensor, gamma_min: float = 0.7, gamma_max: float = 1.5, p: float = 0.3) -> torch.Tensor:
    if torch.rand(1).item() >= p:
        return vol
    g = gamma_min + torch.rand(1).item() * (gamma_max - gamma_min)
    return torch.clamp(vol.pow(g), 0.0, 1.0)


def _rand_noise(vol: torch.Tensor, std: float = 0.02, p: float = 0.3) -> torch.Tensor:
    if torch.rand(1).item() >= p:
        return vol
    return torch.clamp(vol + torch.randn_like(vol) * std, 0.0, 1.0)


def _rand_shift_scale(vol: torch.Tensor, shift: float = 0.05, scale: float = 0.05, p: float = 0.5) -> torch.Tensor:
    if torch.rand(1).item() >= p:
        return vol
    s = 1.0 + (torch.rand(1).item() * 2 - 1) * scale
    b = (torch.rand(1).item() * 2 - 1) * shift
    return torch.clamp(vol * s + b, 0.0, 1.0)


def weak_aug(vol: torch.Tensor) -> torch.Tensor:
    vol = _rand_flip_3d(vol, p=0.5)
    vol = _rand_shift_scale(vol, shift=0.03, scale=0.03, p=0.5)
    return vol


def strong_aug(vol: torch.Tensor) -> torch.Tensor:
    vol = _rand_flip_3d(vol, p=0.5)
    vol = _rand_rotate_3d(vol, max_angle_deg=12.0, p=0.6)
    vol = _rand_zoom_3d(vol, min_zoom=0.85, max_zoom=1.15, p=0.5)
    vol = _rand_gamma(vol, gamma_min=0.7, gamma_max=1.5, p=0.4)
    vol = _rand_noise(vol, std=0.02, p=0.4)
    vol = _rand_shift_scale(vol, shift=0.05, scale=0.05, p=0.5)
    return vol


class SemiPcrDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_cols: list[str],
        split: str,
        spatial_size: tuple[int, int, int] = DEFAULT_SPATIAL_SIZE,
        target_spacing: tuple[float, float, float] = DEFAULT_TARGET_SPACING,
        win_min: float = ENHANCED_CT_WIN_MIN,
        win_max: float = ENHANCED_CT_WIN_MAX,
        train_mode: bool = False,
    ) -> None:
        split_df = df[df["split"].str.lower() == split.lower()].reset_index(drop=True)
        if len(split_df) == 0:
            raise ValueError(f"No rows found for split={split}")

        self.df = split_df
        self.label_cols = label_cols
        self.spatial_size = spatial_size
        self.target_spacing = target_spacing
        self.win_min = win_min
        self.win_max = win_max
        self.train_mode = train_mode

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        base_img = preprocess_volume(
            str(row["path_nii_roi"]),
            spatial_size=self.spatial_size,
            target_spacing=self.target_spacing,
            win_min=self.win_min,
            win_max=self.win_max,
        )

        arm = ARM_TO_INT[str(row["arm"]).strip().lower()]

        labels = []
        masks = []
        for c in self.label_cols:
            v = row[c]
            if pd.isna(v):
                labels.append(0.0)
                masks.append(0.0)
            else:
                labels.append(float(v))
                masks.append(1.0)

        out: dict[str, Any] = {
            "arm": torch.tensor(arm, dtype=torch.long),
            "label": torch.tensor(labels, dtype=torch.float32),
            "label_mask": torch.tensor(masks, dtype=torch.float32),
            "patient_id": str(row["patient_id"]),
            "path": str(row["path_nii_roi"]),
        }

        if self.train_mode:
            out["image_weak"] = weak_aug(base_img.clone())
            out["image_strong"] = strong_aug(base_img.clone())
        else:
            out["image"] = base_img

        return out


def build_loader(
    manifest_df: pd.DataFrame,
    label_cols: list[str],
    split: str,
    batch_size: int,
    num_workers: int,
    train_mode: bool,
    spatial_size: tuple[int, int, int],
    target_spacing: tuple[float, float, float],
    win_min: float,
    win_max: float,
    drop_last: bool = True,
) -> DataLoader:
    ds = SemiPcrDataset(
        df=manifest_df,
        label_cols=label_cols,
        split=split,
        spatial_size=spatial_size,
        target_spacing=target_spacing,
        win_min=win_min,
        win_max=win_max,
        train_mode=train_mode,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train_mode,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train_mode and drop_last,
    )
