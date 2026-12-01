from __future__ import annotations

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

ENHANCED_CT_WIN_MIN: float = -150.0
ENHANCED_CT_WIN_MAX: float = 250.0
DEFAULT_SPATIAL_SIZE: tuple[int, int, int] = (96, 96, 96)
DEFAULT_TARGET_SPACING: tuple[float, float, float] = (1.0, 1.0, 1.0)


def window_and_normalize(
    data: np.ndarray,
    win_min: float = ENHANCED_CT_WIN_MIN,
    win_max: float = ENHANCED_CT_WIN_MAX,
) -> np.ndarray:
    x = data.astype(np.float32)
    x = np.clip(x, win_min, win_max)
    x = (x - win_min) / (win_max - win_min)
    return x.astype(np.float32)


def load_nifti_volume(path: str) -> tuple[torch.Tensor, tuple[float, float, float]]:
    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    elif data.ndim != 3:
        raise ValueError(f"Expected 3-D or 4-D NIfTI, got {data.shape}")
    zooms = img.header.get_zooms()[:3]
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    return torch.from_numpy(data).unsqueeze(0), spacing


def resample_to_target_spacing(
    vol: torch.Tensor,
    source_spacing: tuple[float, float, float],
    target_spacing: tuple[float, float, float],
) -> torch.Tensor:
    src = np.asarray(source_spacing, dtype=np.float32)
    tgt = np.asarray(target_spacing, dtype=np.float32)
    if np.any(tgt <= 0):
        raise ValueError(f"target_spacing must be > 0, got {target_spacing}")

    if np.allclose(src, tgt, atol=1e-4):
        return vol

    in_shape = np.asarray(vol.shape[1:], dtype=np.float32)
    out_shape = np.maximum(np.round(in_shape * (src / tgt)).astype(int), 1)
    out_size = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
    return F.interpolate(
        vol.unsqueeze(0),
        size=out_size,
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)


def preprocess_volume(
    path: str,
    spatial_size: tuple[int, int, int] = DEFAULT_SPATIAL_SIZE,
    target_spacing: tuple[float, float, float] | None = DEFAULT_TARGET_SPACING,
    win_min: float = ENHANCED_CT_WIN_MIN,
    win_max: float = ENHANCED_CT_WIN_MAX,
) -> torch.Tensor:
    vol, source_spacing = load_nifti_volume(path)
    arr = vol.squeeze(0).numpy()
    arr = window_and_normalize(arr, win_min=win_min, win_max=win_max)
    vol = torch.from_numpy(arr).unsqueeze(0)
    if target_spacing is not None:
        vol = resample_to_target_spacing(
            vol,
            source_spacing=source_spacing,
            target_spacing=target_spacing,
        )
    vol = F.interpolate(
        vol.unsqueeze(0),
        size=spatial_size,
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)
    return vol
