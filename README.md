<h1 align="center">ATHENA</h1>
<p align="center"><strong>CT-based prediction of pathological complete response under two neoadjuvant therapies</strong></p>
<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training">Training</a> ·
  <a href="#repository-layout">Repository</a> ·
  <a href="#data-and-weights">Data and weights</a>
</p>

ATHENA takes a three-dimensional CT tumour ROI and returns two pCR scores for the same scan: one from the neoadjuvant chemoradiotherapy (NCRT) head and one from the neoadjuvant immunochemotherapy (NICT) head. The training code implements the VoCo-initialised SwinUNETR encoder, low-rank adaptation (LoRA), and the teacher–student training procedure. ATHENA is a research implementation.

## Installation

Use Python 3.10 or 3.11. CUDA is recommended for training. Run the following commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -m athena.predict --help
python scripts/train_semi.py --help
```

## Quick start

Place an ATHENA student checkpoint at `weights/last.pt`. The accompanying single-checkpoint archive contains a demonstration checkpoint from fold 0 of the original cross-validation run. A separately trained full-cohort checkpoint can be used with the same command.

```bash
python examples/create_demo.py
python -m athena.predict --manifest demo/manifest.csv --checkpoint weights/last.pt --output-dir predictions
```

The demo generates an artificial 3D CT volume. The prediction command writes `predictions/predictions.csv` with `case_id`, `ncrt_prob`, and `nict_prob`. Specify `--device cpu` to run on CPU. For five fold-specific checkpoints, use `--weights-dir weights` with `weights/fold_0/last.pt` through `weights/fold_4/last.pt`.

### Prepare your own CT inputs

Supply one 3D NIfTI tumour ROI (`.nii` or `.nii.gz`) per case, with intensities in Hounsfield units. To crop an ROI from a full CT and a spatially aligned tumour mask with label `1`, run:

```bash
python -m athena.crop --ct private/ct.nii.gz --mask private/mask.nii.gz --output private/roi.nii.gz
```

The crop expands the tumour bounding-box side lengths by a factor of 1.4. The model pipeline clips intensities to 50–400 HU, maps them to [0, 1], resamples to intermediate 1-mm isotropic spacing and resizes each ROI to 96 × 96 × 96 voxels.

The inference manifest uses `case_id,roi_path`. IDs must be unique, de-identified strings. Relative image paths are resolved relative to the manifest's directory.

## Training

### 1 · Prepare a labelled cohort

Create a UTF-8 manifest with one row per subject. Use unique, de-identified IDs across sites and a binary observed pCR label. The example below is fictional.

```csv
patient_id,arm,label_pcr,path_nii_roi
example_001,ncrt,1,rois/example_001.nii.gz
example_002,nict,0,rois/example_002.nii.gz
```

Save the development manifest as `data/cohort.csv`. Keep external or held-out test cases in separate manifests. Image paths are resolved relative to the manifest. Supply the compatible public VoCo SwinUNETR-B initialization checkpoint as `weights/VoCo_B_SSL_head.pt` or pass its location with `--pretrained`.

### 2 · Train the cross-validation models

```bash
python scripts/make_folds.py --manifest data/cohort.csv --seed 42
python scripts/train_semi.py --manifest data/cohort.csv --all_folds --check_only
python scripts/train_semi.py --manifest data/cohort.csv --pretrained weights/VoCo_B_SSL_head.pt --all_folds
```

The split generator creates five shuffled folds stratified jointly by observed treatment and pCR. Use `--fold 0` to train only the first fold. To reuse an existing split, provide `data/folds/fold_0.csv` through `fold_4.csv` with the same columns and a `split` column containing `train` or `val`. The trainer stores outputs under `outputs/semi_lora/fold_N/`. Each directory contains per-epoch checkpoints, `best.pt` selected by validation ROC AUC, `last.pt`, and `history.csv`.

To check the fold and training inputs with synthetic data, run:

```bash
python examples/create_training_demo.py
python scripts/make_folds.py --manifest demo_training/cohort.csv
python scripts/train_semi.py --manifest demo_training/cohort.csv --all_folds --check_only
```

The final command validates the splits without fitting a model or loading a checkpoint.

### 3 · Fit a single final model

```bash
python scripts/train_semi.py --manifest data/cohort.csv --pretrained weights/VoCo_B_SSL_head.pt --full_data --max_epochs 20 --batch_size 1 --fp32
```

This mode fits every row in the supplied manifest and writes `outputs/semi_lora/full/last.pt`. Each completed epoch is checkpointed. Evaluate the final model on an independent cohort. To rerun an experiment, use a fresh destination with `--output_dir`. The YAML file in `configs/` records the optimizer, learning rates, augmentation-independent preprocessing settings and teacher–student hyperparameters. Batch size, precision and workers can be adjusted with `--batch_size`, `--fp32` and `--num_workers`.

### Training objective

The student receives a strongly augmented ROI and the EMA teacher receives a weakly augmented view of the same ROI. A class-weighted binary cross-entropy loss uses the student's head for the observed treatment. The teacher supplies confidence-filtered pseudolabels for the unobserved treatment head. A ramped consistency loss supervises the corresponding student head, and the teacher is updated with an exponential moving average of the student parameters.

## Repository layout

```text
athena/             ROI cropping and portable inference
configs/            Training configuration
examples/           Synthetic CT demonstration
scripts/            Development folds and training entry point
src/ssl_pcr/        Training data pipeline, encoder, heads and EMA trainer
```

## Data and weights

Keep clinical data, subject-level manifests, and predictions outside version control. The repository excludes these artifacts, generated experiment outputs, and local weights. The optional single-checkpoint distribution provides model tensors for inference. The VoCo initialization checkpoint and ATHENA training outputs serve different purposes and have separate file paths.

**Encoder pretraining reference.** Wu L, Zhuang J, Chen H. *Large-Scale 3D Medical Image Pre-Training With Geometric Context Priors*. IEEE Transactions on Pattern Analysis and Machine Intelligence. 2026, 48(3), 3801–3818. [Paper](https://doi.org/10.1109/TPAMI.2025.3639593).
