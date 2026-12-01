from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn.functional import interpolate


def preprocess_roi(path: Path) -> torch.Tensor:
    image = nib.load(str(path))
    volume = np.asarray(image.dataobj, dtype=np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float32)
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"Expected a finite 3D CT ROI in {path.name}")
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError(f"Invalid voxel spacing in {path.name}")
    normalized = (np.clip(volume, 50.0, 400.0) - 50.0) / 350.0
    tensor = torch.from_numpy(normalized)[None, None]
    if not np.allclose(spacing, 1.0, atol=1e-4):
        shape = np.asarray(volume.shape, dtype=np.float32)
        size = tuple(np.maximum(np.round(shape * spacing).astype(int), 1).tolist())
        tensor = interpolate(tensor, size=size, mode="trilinear", align_corners=False)
    return interpolate(tensor, size=(96, 96, 96), mode="trilinear", align_corners=False)
