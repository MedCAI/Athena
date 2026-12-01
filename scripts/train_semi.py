#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssl_pcr.data.dataset import build_loader
from ssl_pcr.models.semi_head import SemiMultiLabelModel
from ssl_pcr.train.semi_trainer import SemiSupervisedTrainer


def _resolve_label_cols(df: pd.DataFrame, cfg: dict) -> list[str]:
    cfg_cols = cfg["data"].get("label_cols")
    if cfg_cols:
        cols = [f"label_{str(c).strip().lower()}" if not str(c).startswith("label_") else str(c) for c in cfg_cols]
    else:
        cols = [c for c in df.columns if str(c).startswith("label_")]
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise ValueError("No label columns found in manifest. Expect columns like label_pcr")
    return cols


def load_manifest(manifest_path: Path, fold: int = -1) -> pd.DataFrame:
    path = manifest_path if fold < 0 else manifest_path.parent / "folds" / f"fold_{fold}.csv"
    df = pd.read_csv(path, dtype={"patient_id": str, "path_nii_roi": str})
    required = {"patient_id", "arm", "path_nii_roi", "label_pcr"}
    if not required <= set(df) or df.empty or df[list(required)].isna().any().any():
        raise ValueError(f"{path.name}: expected non-empty columns {sorted(required)}")
    df["patient_id"] = df["patient_id"].str.strip()
    df["arm"] = df["arm"].str.strip().str.lower()
    if df["patient_id"].eq("").any() or df["patient_id"].duplicated().any():
        raise ValueError(f"{path.name}: subject IDs must be unique and non-empty")
    if not df["arm"].isin(["ncrt", "nict"]).all() or not df["label_pcr"].isin([0, 1]).all():
        raise ValueError(f"{path.name}: expected binary pCR labels and NCRT/NICT arms")
    df["path_nii_roi"] = df["path_nii_roi"].map(
        lambda value: str((path.resolve().parent / value).resolve(strict=True))
    )
    if df["path_nii_roi"].duplicated().any() or not df["path_nii_roi"].map(lambda p: Path(p).is_file()).all():
        raise ValueError(f"{path.name}: expected one distinct CT ROI file per subject")
    return df


def _compute_pos_weight(
    df: pd.DataFrame,
    label_cols: list[str],
    enabled: bool,
    max_pos_weight: float,
) -> torch.Tensor | None:
    if not enabled:
        return None
    train_df = df[df["split"].str.lower() == "train"].reset_index(drop=True)
    if len(train_df) == 0:
        return None

    weights: list[float] = []
    for c in label_cols:
        vals = train_df[c].dropna().astype(float)
        if len(vals) == 0:
            weights.append(1.0)
            continue
        pos = float((vals == 1.0).sum())
        neg = float((vals == 0.0).sum())
        if pos <= 0:
            w = float(max_pos_weight)
        else:
            w = neg / max(pos, 1.0)
            w = max(1.0, min(w, max_pos_weight))
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)


def _train_one_fold(cfg: dict, fold: int, seed: int, *, full_data: bool, check_only: bool) -> None:
    torch.manual_seed(seed)

    manifest_path = Path(cfg["data"]["manifest"])
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = load_manifest(manifest_path, fold)
    if full_data:
        df["split"] = "train"
    else:
        if "split" not in df or not {"train", "val"} <= set(df["split"]):
            raise ValueError("The fold manifest must contain train and val rows")
    label_cols = _resolve_label_cols(df, cfg)
    print(f"[data] {df.groupby('split').size().to_dict()}", flush=True)
    if check_only:
        return

    pp = cfg["preprocess"]
    tr = cfg["training"]
    enc = cfg["encoder"]
    mod = cfg["model"]
    pretrained = Path(enc["pretrained_path"])
    if not pretrained.is_file():
        raise FileNotFoundError(f"VoCo initialization not found: {pretrained}")

    train_loader = build_loader(
        manifest_df=df,
        label_cols=label_cols,
        split="train",
        batch_size=int(tr["batch_size"]),
        num_workers=int(tr.get("num_workers", 4)),
        train_mode=True,
        spatial_size=tuple(pp["spatial_size"]),
        target_spacing=tuple(pp.get("target_spacing", [1.0, 1.0, 1.0])),
        win_min=float(pp["win_min"]),
        win_max=float(pp["win_max"]),
        drop_last=not full_data,
    )
    val_loader = None if full_data else build_loader(
        manifest_df=df,
        label_cols=label_cols,
        split="val",
        batch_size=int(tr["batch_size"]),
        num_workers=int(tr.get("num_workers", 4)),
        train_mode=False,
        spatial_size=tuple(pp["spatial_size"]),
        target_spacing=tuple(pp.get("target_spacing", [1.0, 1.0, 1.0])),
        win_min=float(pp["win_min"]),
        win_max=float(pp["win_max"]),
    )

    model = SemiMultiLabelModel(
        num_labels=len(label_cols),
        finetune_mode=enc["finetune_mode"],
        pretrained_path=enc.get("pretrained_path"),
        img_size=tuple(pp["spatial_size"]),
        hidden_dim=int(mod["hidden_dim"]),
        head_depth=int(mod["head_depth"]),
        dropout=float(mod["dropout"]),
        lora_rank=int(enc.get("lora_rank", 8)),
        lora_alpha=float(enc.get("lora_alpha", 16.0)),
        use_checkpoint=bool(enc.get("use_checkpoint", True)),
    )

    fold_tag = "full" if full_data else f"fold_{fold}" if fold >= 0 else "single"
    output_dir = Path(cfg["output"]["dir"]) / f"semi_{enc['finetune_mode']}" / fold_tag
    output_dir.mkdir(parents=True, exist_ok=False)
    pos_weight = _compute_pos_weight(
        df=df,
        label_cols=label_cols,
        enabled=bool(tr.get("use_class_balance", True)),
        max_pos_weight=float(tr.get("max_pos_weight", 10.0)),
    )

    trainer = SemiSupervisedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        label_cols=label_cols,
        output_dir=output_dir,
        lr=float(tr["lr"]),
        lr_encoder=float(tr.get("lr_encoder", tr["lr"])) if enc["finetune_mode"] != "probe" else None,
        weight_decay=float(tr.get("weight_decay", 1e-4)),
        max_epochs=int(tr["max_epochs"]),
        patience=int(tr.get("patience", 30)),
        grad_clip=float(tr.get("grad_clip", 1.0)),
        ema_decay=float(tr.get("ema_decay", 0.99)),
        pseudo_threshold=float(tr.get("pseudo_threshold", 0.6)),
        pseudo_temperature=float(tr.get("pseudo_temperature", 1.0)),
        lambda_unsup=float(tr.get("lambda_unsup", 0.5)),
        rampup_epochs=int(tr.get("rampup_epochs", 15)),
        pos_weight=pos_weight,
        use_amp=bool(tr.get("amp", True)),
    )
    trainer.train()


def main() -> None:
    parser = argparse.ArgumentParser(description="Semi-supervised multi-label pCR training")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "train_semi.yaml"))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--pretrained", type=Path, help="Local VoCo SwinUNETR initialization checkpoint")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--fp32", action="store_true", help="Disable mixed-precision training")
    parser.add_argument("--check_only", action="store_true", help="Validate manifests and exit")
    parser.add_argument("--finetune_mode", choices=["probe", "lora", "full"], default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=0, help="Fold index (0-based). Use -1 for single split.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all_folds", action="store_true", help="Train all folds sequentially")
    mode.add_argument("--full_data", action="store_true", help="Fit on all rows without validation")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.manifest:
        cfg["data"]["manifest"] = args.manifest
    if args.pretrained is not None:
        cfg["encoder"]["pretrained_path"] = str(args.pretrained)
    if args.output_dir is not None:
        cfg["output"]["dir"] = str(args.output_dir)
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.fp32:
        cfg["training"]["amp"] = False
    if args.finetune_mode:
        cfg["encoder"]["finetune_mode"] = args.finetune_mode
    if args.max_epochs:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["training"]["lr"] = args.lr

    n_folds = int(cfg["data"].get("n_folds", 5))
    if args.all_folds:
        for k in range(n_folds):
            print(f"\n[train] fold {k}/{n_folds - 1}")
            _train_one_fold(cfg, fold=k, seed=args.seed + k, full_data=False, check_only=args.check_only)
    else:
        _train_one_fold(cfg, fold=-1 if args.full_data else args.fold, seed=args.seed,
                        full_data=args.full_data, check_only=args.check_only)


if __name__ == "__main__":
    main()
