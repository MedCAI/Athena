import argparse
import csv
import re
from pathlib import Path


def load_manifest(path):
    cases = []
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"case_id", "roi_path"}.issubset(reader.fieldnames or ()):
            raise ValueError("Manifest requires case_id and roi_path columns")
        for row in reader:
            case_id = (row["case_id"] or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", case_id) or case_id in seen:
                raise ValueError(f"Invalid or duplicate case_id in line {reader.line_num}")
            roi_path = path.parent / (row["roi_path"] or "").strip()
            if not roi_path.is_file():
                raise FileNotFoundError(f"Missing ROI for case_id {case_id}")
            seen.add(case_id)
            cases.append((case_id, roi_path))
    if not cases:
        raise ValueError("Manifest is empty")
    return cases


def parse_args():
    parser = argparse.ArgumentParser(description="Predict pCR scores for NCRT and NICT from 3D CT ROIs.")
    parser.add_argument("--manifest", type=Path, required=True)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path, help="Single final ATHENA checkpoint")
    weights.add_argument("--weights-dir", type=Path, help="Directory containing fold_N/last.pt")
    weights.add_argument("--fold-bundle", type=Path, help="Portable archive of five trained student models")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.checkpoint and args.folds is not None:
        parser.error("--folds requires --weights-dir or --fold-bundle")
    return args


def main():
    args = parse_args()
    cases = load_manifest(args.manifest)
    if args.checkpoint:
        jobs = [(None, args.checkpoint, args.output_dir / "predictions.csv")]
    else:
        folds = list(dict.fromkeys(args.folds if args.folds is not None else range(5)))
        jobs = [(fold, args.fold_bundle or args.weights_dir / f"fold_{fold}" / "last.pt",
                 args.output_dir / f"fold_{fold}_test.csv") for fold in folds]
    for _, checkpoint, destination in jobs:
        if not checkpoint.is_file():
            raise SystemExit(f"Checkpoint missing: {checkpoint}")
        if destination.exists():
            raise SystemExit(f"Output already exists: {destination}")

    import torch

    from .model import Athena
    from .preprocessing import preprocess_roi

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this PyTorch environment")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = Athena().to(device).eval()
    bundle = torch.load(args.fold_bundle, map_location="cpu", weights_only=True) if args.fold_bundle else None
    if bundle is not None and bundle.get("format") != "athena-swin-folds-v1":
        raise ValueError("Unrecognised ATHENA fold bundle")
    for fold, checkpoint, destination in jobs:
        if bundle is None:
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if weights.get("format") == "athena-swin-single-v1":
                load_predictor_tensors(model, weights["model"])
            else:
                model.load_state_dict(weights["model"] if "model" in weights else weights, strict=True)
            del weights
        else:
            load_predictor_tensors(model, bundle["folds"][fold])
        scores = []
        with torch.no_grad():
            for case_id, path in cases:
                ncrt, nict = model(preprocess_roi(path).to(device))[0].cpu().tolist()
                scores.append((case_id, ncrt, nict))
        with destination.open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("case_id", "ncrt_prob", "nict_prob"))
            writer.writerows(scores)
        print(f"Wrote {len(scores)} predictions to {destination}")


def predictor_tensor(key):
    return key.startswith(("encoder.backbone.swinViT.", "head_arm0.", "head_arm1."))


def load_predictor_tensors(model, state):
    expected = {key for key in model.state_dict() if predictor_tensor(key)}
    if expected != state.keys():
        raise ValueError("Missing or unexpected inference weights")
    model.load_state_dict(state, strict=False)


if __name__ == "__main__":
    main()
