"""Generate one artificial CT ROI and a matching CSV manifest."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    grid = np.indices((64, 64, 64), dtype=np.float32) - 31.5
    roi = np.full((64, 64, 64), 45, dtype=np.float32)
    roi[np.sum(grid ** 2, axis=0) < 14 ** 2] = 125
    nib.save(nib.Nifti1Image(roi, np.eye(4)), args.output_dir / "synthetic_001.nii.gz")
    (args.output_dir / "manifest.csv").write_text(
        "case_id,roi_path\nsynthetic_001,synthetic_001.nii.gz\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
