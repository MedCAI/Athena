#!/usr/bin/env python3
"""Generate patient-level treatment/outcome-stratified development folds."""
import argparse
import os
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from train_semi import load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = load_manifest(args.manifest)
    if "split" in data and data["split"].astype(str).str.lower().eq("test").any():
        raise ValueError("Provide a development-only manifest and keep held-out cases separate")
    strata = data["arm"] + "_" + data["label_pcr"].astype(int).astype(str)
    if strata.nunique() != 4 or strata.value_counts().min() < args.n_folds:
        raise ValueError("Every treatment × pCR stratum must have at least n-folds cases")
    destination = args.manifest.resolve().parent / "folds"
    destination.mkdir(exist_ok=False)

    def relative_or_absolute(path):
        try:
            return os.path.relpath(path, destination)
        except ValueError:
            return path

    data["path_nii_roi"] = data["path_nii_roi"].map(relative_or_absolute)
    splitter = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    for fold, (train, val) in enumerate(splitter.split(data, strata)):
        rows = data.copy()
        rows["split"] = "train"
        rows.loc[val, "split"] = "val"
        rows.to_csv(destination / f"fold_{fold}.csv", index=False, mode="x")
        print(f"Fold {fold}: {len(train)} training, {len(val)} validation")


if __name__ == "__main__":
    main()
