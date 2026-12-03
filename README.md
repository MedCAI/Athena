# ATHENA

## Which Treatment Is More Likely to Work?

[🔬 Study overview](#study-overview) · [🚀 Quick start](#quick-start) · [📦 Model weights](weights/last.pt) · [🧠 Training](#training) · [📊 Interpreting the outputs](#interpreting-the-outputs) · [📄 License](#license)

<img src="assets/athena-logo.png" align="right" width="230" alt="ATHENA logo featuring a helmeted profile">

### Updates

- **Inference weights available.** Start with the [synthetic CT demo](#quick-start) using the included checkpoint.
- **Training code available.** See the [training guide](#training) for five-fold cross-validation and full-cohort fitting.

ATHENA estimates the probability of pathological complete response (pCR) under two neoadjuvant regimens from the same pretreatment contrast-enhanced CT. A VoCo-initialised 3D SwinUNETR encoder reads a tumour region of interest (ROI) and feeds separate heads for neoadjuvant chemoradiotherapy (NCRT) and neoadjuvant immunochemotherapy (NICT).

<br clear="both">

## Study overview

The accompanying retrospective study, *AI-guided neoadjuvant therapy tailoring from CT images reveals differential treatment benefit in esophageal squamous cell carcinoma*, included 1,893 patients with locally advanced, resectable esophageal squamous cell carcinoma (ESCC) from seven centres. The development cohort (511 patients) was used for five-fold cross-validation. The internal test cohort (57 patients) and external validation cohort (1,325 patients) were held out for evaluation.

The study assessed discrimination against observed pCR within each treatment arm. It separately examined associations between agreement with the model's directional recommendation and observed pCR, overall survival, and disease-free survival. This repository provides CT preprocessing, model training and inference. The cohort-level statistical analyses and Grad-CAM figures are outside this repository's scope.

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

The repository includes an ATHENA inference checkpoint at [`weights/last.pt`](weights/last.pt), tracked with Git LFS (about 80 MiB). After cloning the repository, run the following from the repository root with Git LFS installed:

```bash
git lfs install --local
git lfs pull --include="weights/last.pt"
```

Then run the synthetic CT demo with the downloaded checkpoint:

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

## Interpreting the outputs

The CLI exports the two treatment-specific pCR probabilities for each checkpoint. For the manuscript's five-model analysis, average the predictions across folds separately for each treatment, then compute **ΔpCR = mean NICT probability − mean NCRT probability**. The study selected a margin of 0.01 using out-of-fold predictions from the development cohort. It classified ΔpCR ≥ 0.01 as favouring NICT, ΔpCR ≤ −0.01 as favouring NCRT, and values between those bounds as no directional recommendation.

The contrast is a model-based comparison. Concordance analyses use observed outcomes in a retrospective cohort and cannot establish the benefit a patient would experience if assigned the alternative regimen. ATHENA is intended for research use.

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

The manuscript describes selecting checkpoints by validation ROC AUC. To use `best.pt` with the five-checkpoint CLI, copy each selected file into a separate inference directory as `fold_N/last.pt` and pass that directory to `--weights-dir`. This filename is the CLI's convention for locating the supplied checkpoint.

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

ATHENA updates the teacher as an exponential moving average of the student parameters, following Mean Teacher ([Tarvainen and Valpola, 2017](https://proceedings.neurips.cc/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html)). The teacher predicts from a weakly augmented ROI. ATHENA filters these predictions by confidence and uses them to supervise the student on a strongly augmented view, following the weak-to-strong consistency approach in FixMatch ([Sohn et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)).

The observed pCR outcome supervises the student's head for the treatment received through class-weighted binary cross-entropy. For the unreceived treatment, a ramped consistency loss supervises the corresponding student head using a confidence-filtered target that averages the teacher's hard pseudo-label and temperature-scaled soft probability.

## Repository layout

```text
athena/             ROI cropping and portable inference
configs/            Training configuration
examples/           Synthetic CT demonstration
scripts/            Development folds and training entry point
src/ssl_pcr/        Training data pipeline, encoder, heads and EMA trainer
```

## Data and weights

Patient-level study data are available from the corresponding author upon reasonable request, subject to institutional review board approval from all participating centres. Keep clinical data, subject-level manifests, predictions, and locally generated checkpoints outside version control.

The included `weights/last.pt` is a single ATHENA inference checkpoint. To run the five-model analysis, provide the five fold-specific checkpoints. To train ATHENA, provide a compatible VoCo initialization checkpoint.

**Encoder pretraining reference.** Wu L, Zhuang J, Chen H. *Large-Scale 3D Medical Image Pre-Training With Geometric Context Priors*. IEEE Transactions on Pattern Analysis and Machine Intelligence. 2026, 48(3), 3801–3818. [Paper](https://doi.org/10.1109/TPAMI.2025.3639593).

## License

ATHENA's source code and accompanying documentation are available under the [PolyForm Noncommercial License 1.0.0](LICENSE). Noncommercial use, modification, and redistribution are permitted subject to the license terms. Commercial use is prohibited under this license.

The license applies to the project's source code and documentation. Patient data and model checkpoints are outside its scope. Third-party components remain subject to their own licenses.
