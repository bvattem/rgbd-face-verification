# Quickstart

This guide gets you to a complete **train → evaluate** run using the current project workflow.

## Prerequisites

- Python 3.10+
- (Optional) GPU + CUDA for faster training
- Kaggle credentials (the BIWI dataset is downloaded via `kagglehub` on first run)

## Install

```bash
cd rgbd-face-verification
pip install -r requirements.txt
```

## Train

**Linux/macOS (Bash):**
```bash
# Option A: script
bash scripts/run_train.sh

# Option B: direct
PYTHONPATH=src python -m faceid_rgbd.train --config configs/train.yaml
```

**Windows (PowerShell):**
```powershell
# Option A: script
.\scripts\run_train.ps1

# Option B: direct
$env:PYTHONPATH="src"
python -m faceid_rgbd.train --config configs/train.yaml
```

**Outputs:**
- `checkpoints/best_model.weights.h5`
- `outputs/training_metrics.json`
- `plots/training_loss.png`

## Evaluate

**Linux/macOS (Bash):**
```bash
# Option A: script
bash scripts/run_eval.sh configs/train.yaml checkpoints/best_model.weights.h5

# Option B: direct
PYTHONPATH=src python -m faceid_rgbd.evaluate \
  --config configs/train.yaml \
  --checkpoint checkpoints/best_model.weights.h5
```

**Windows (PowerShell):**
```powershell
# Option A: script
.\scripts\run_eval.ps1 -Config configs\train.yaml -Checkpoint checkpoints\best_model.weights.h5

# Option B: direct
$env:PYTHONPATH="src"
python -m faceid_rgbd.evaluate --config configs\train.yaml --checkpoint checkpoints\best_model.weights.h5
```

**Outputs:**
- `outputs/evaluation_metrics.json`
- `outputs/evaluation_plots/roc_curve.png`
- `outputs/evaluation_plots/distance_distributions.png`

## Run tests

**Linux/macOS:**
```bash
python -m pytest -v
```

**Windows (PowerShell):**
```powershell
.\scripts\run_tests.ps1
# or
python -m pytest -v
```

## Configuration

Edit `configs/train.yaml` to control training, dataset split, and evaluation settings.

## Notebook

```bash
cd notebooks
jupyter notebook 01_explore.ipynb
```

## 🆘 Troubleshooting

### Dataset download issues
- Ensure Kaggle credentials are configured for your environment.
- Or set `dataset_root` in `configs/train.yaml` to a local dataset path.

### Import errors
Run commands from the repo root and ensure `PYTHONPATH=src` (or use the provided scripts).

For deeper details, see `README.md`.

