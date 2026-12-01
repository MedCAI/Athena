"""Prepare one CT ROI from a CT image and an aligned tumour mask."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    ct, mask = nib.load(str(args.ct)), nib.load(str(args.mask))
    if len(ct.shape) != 3 or ct.shape != mask.shape or not np.allclose(ct.affine, mask.affine):
        raise SystemExit("CT and mask must be aligned 3D images on the same grid")
    positions = np.argwhere(np.asarray(mask.dataobj) == 1)
    if not positions.size:
        raise SystemExit("The mask has no tumour voxels with label 1")
    low, high = positions.min(axis=0), positions.max(axis=0)
    size = np.ceil((high - low + 1) * 1.4).astype(int)
    start = np.floor((low + high) / 2.0 - size / 2.0).astype(int)
    end = np.minimum(start + size, ct.shape)
    start = np.maximum(start, 0)
    slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(start, end))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(ct.slicer[slices], str(args.output))


if __name__ == "__main__":
    main()
