"""Generate a small, entirely synthetic cohort for checking the training workflow."""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo_training"))
    args = parser.parse_args()
    rois = args.output_dir / "rois"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rois.mkdir()
    rng = np.random.default_rng(42)
    grid = np.indices((24, 24, 24), dtype=np.float32) - 11.5
    tumour = np.sum(grid**2, axis=0) < 6**2
    with (args.output_dir / "cohort.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("patient_id", "arm", "label_pcr", "path_nii_roi"))
        for arm in ("ncrt", "nict"):
            for label in (0, 1):
                for index in range(5):
                    name = f"synthetic_{arm}_{label}_{index}"
                    volume = rng.normal(70, 5, tumour.shape).astype(np.float32)
                    volume[tumour] += 45
                    filename = f"{name}.nii.gz"
                    nib.save(nib.Nifti1Image(volume, np.eye(4)), rois / filename)
                    writer.writerow((name, arm, label, f"rois/{filename}"))


if __name__ == "__main__":
    main()
