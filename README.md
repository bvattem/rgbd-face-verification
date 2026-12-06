# RGBD Face Verification with Siamese Networks

Face verification on RGB + depth images. A Siamese network maps each 4-channel RGBD face crop to a 128-dimensional L2-normalised embedding, trained with contrastive loss so that images of the same person land close together and images of different people land at least a margin apart. Two faces are declared a match when the distance between their embeddings falls below a threshold.

The model is trained and evaluated on the [BIWI Kinect Head Pose Database](https://www.kaggle.com/datasets/kmader/biwi-kinect-head-pose-database), with a subject-disjoint split: the people seen at evaluation time never appear in training.

## Highlights

- **RGBD input**: a Kinect depth channel stacked onto the RGB image, giving the network facial geometry as well as appearance.
- **Lightweight backbone**: a SqueezeNet-style network of Fire modules, followed by a dense embedding head.
- **Verification metrics**: accuracy, precision, recall, F1, ROC AUC and Equal Error Rate (EER), plus ROC and distance-distribution plots.
- **Reproducible pipeline**: YAML configuration, fixed seeds, command-line entry points for training and evaluation, a unit-test suite and GitHub Actions CI.

## How it works

### Preprocessing

Each BIWI frame is a 480×640 RGB image plus a run-length-encoded depth map (`*_depth.bin`), decoded in pure NumPy.

1. Crop a fixed 200×200 window around the face (`rows 140:340, cols 220:420`) from both RGB and depth.
2. Scale RGB to `[0, 1]`.
3. Clip depth: values above 1200 mm, or negative, are set to 1200. Then normalise as `(d - mean) / max`.
4. Stack into a `200 × 200 × 4` array: `[R, G, B, D]`.

### Model

```
RGBD input (200×200×4)
 └─ Conv 5×5/2 (64) → BatchNorm → ReLU → MaxPool 3×3/2
 └─ 2× Fire(16) → MaxPool → 2× Fire(32) → MaxPool → 2× Fire(48) → 2× Fire(64)
 └─ Dropout(0.2) → Conv 1×1 (512)
 └─ Flatten → Dense(512, ReLU) → Dropout → Dense(128) → L2 normalise
       = 128-D embedding
```

The Siamese model runs both images through this shared embedding network and outputs the Euclidean distance between the two embeddings.

### Training

Batches alternate between same-person and different-person pairs, sampled on the fly. The loss is the contrastive loss of Hadsell et al. (2006):

```
L = y · d²  +  (1 − y) · max(margin − d, 0)²
```

where `y = 1` for a same-person pair and `d` is the embedding distance. The model is trained with Adam, and the checkpoint with the lowest validation loss is kept.

## Dataset

The dataset is **not** included in this repository. You don't need to download it by hand: on the first run, `train` and `evaluate` fetch it from Kaggle with [`kagglehub`](https://github.com/Kaggle/kagglehub), unpack `faces_0`, and cache it locally.

- If Kaggle asks for credentials, create an API token at *kaggle.com → Settings → API → Create New Token* and save `kaggle.json` to `~/.kaggle/` (on Windows, `C:\Users\<you>\.kaggle\`).
- To use a copy you already have, set `dataset_root` in the config to your `faces_0` folder, or place it at `data/biwi/faces_0`.

The dataset has 24 subjects, stored as folders `01`–`24`. Subjects 01–18 are used for training and 19–24 for validation and evaluation.

## Setup

Requires Python 3.10 or 3.11. A GPU is recommended for full training but not required.

```bash
git clone https://github.com/bvattem/rgbd-face-verification.git
cd rgbd-face-verification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

All commands are run from the repository root. Scripts for Bash (`.sh`) and PowerShell (`.ps1`) are provided in `scripts/`; the equivalent direct commands are shown below.

**Train**

```bash
PYTHONPATH=src python -m faceid_rgbd.train --config configs/train.yaml
# PowerShell: $env:PYTHONPATH="src"; python -m faceid_rgbd.train --config configs/train.yaml
```

**Evaluate**

```bash
PYTHONPATH=src python -m faceid_rgbd.evaluate \
    --config configs/train.yaml \
    --checkpoint checkpoints/best_model.weights.h5
```

**Quick check.** `configs/smoke_test.yaml` runs two tiny epochs and a small evaluation, to confirm the whole pipeline works before committing to a full run.

**Visualise embeddings**

```python
from faceid_rgbd.model import build_siamese_model
from faceid_rgbd.visualize import visualize_embeddings_tsne

_, embedding_model = build_siamese_model()
embedding_model.load_weights("checkpoints/final_embedding.weights.h5")
visualize_embeddings_tsne(embedding_model, val_folders,
                          identity_ids=["19", "20", "21", "22", "23", "24"],
                          output_path="plots/tsne_embeddings.png")
```

### Configuration

Everything is controlled from `configs/train.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `epochs`, `steps_per_epoch`, `validation_steps` | 50, 30, 20 | Training length |
| `batch_size_train`, `batch_size_val` | 16, 4 | Pairs per batch |
| `learning_rate` | 0.001 | Adam learning rate |
| `margin` | 1.0 | Contrastive-loss margin |
| `embedding_dim`, `dropout_rate` | 128, 0.2 | Embedding head |
| `eval_threshold` | 0.5 | Distance below which a pair counts as the same person |
| `eval_num_pairs` | 200 | Evaluation pairs per class |
| `seed` | 42 | Random seed |
| `dataset_root` | `""` | Path to `faces_0`; empty means download automatically |

### Outputs

| Path | Contents |
|---|---|
| `checkpoints/best_model.weights.h5` | Siamese weights with the lowest validation loss |
| `checkpoints/final_*.weights.h5` | Final Siamese and embedding weights |
| `outputs/training_history.json`, `training_log.csv` | Per-epoch losses |
| `outputs/evaluation_metrics.json` | Accuracy, precision, recall, F1, AUC, EER |
| `outputs/evaluation_plots/` | ROC curve and same/different distance histograms |
| `plots/training_loss.png` | Training and validation loss curves |

Weight files are about 385 MB each and are excluded from git. Use `scripts/clean_outputs.sh` or `scripts/clean_outputs.ps1` to clear them.

## Results

<!-- Replace with the numbers from outputs/evaluation_metrics.json after a full run. -->

| Metric | Value |
|---|---|
| Accuracy | – |
| AUC | – |
| EER | – |

Evaluation uses 200 same-person and 200 different-person pairs drawn from the six held-out subjects.

## Testing

```bash
python -m pytest -v
```

The tests cover depth decoding and preprocessing shapes, pair sampling against a synthetic mini-dataset, model forward passes (output shapes, L2-normalised embeddings, zero distance for identical inputs) and the contrastive loss. CI runs the tests and `flake8` on Python 3.10 and 3.11 for every push and pull request.

## Project structure

```
├── configs/
│   ├── train.yaml            # Full training configuration
│   └── smoke_test.yaml       # Tiny run to check the pipeline
├── src/faceid_rgbd/
│   ├── data_io.py            # Depth decoding, RGBD preprocessing, dataset download
│   ├── pairs.py              # Same/different pair sampling and batch generators
│   ├── model.py              # SqueezeNet-style backbone and Siamese model
│   ├── losses.py             # Euclidean distance and contrastive loss
│   ├── train.py              # Training CLI
│   ├── evaluate.py           # Evaluation CLI, metrics and plots
│   ├── visualize.py          # t-SNE / PCA embedding plots, loss curves
│   ├── config.py, seed.py, utils.py
├── tests/                    # pytest suite
├── scripts/                  # Bash and PowerShell runners
├── notebooks/
│   ├── Main.ipynb            # Original end-to-end notebook
│   └── 01_explore.ipynb      # Exploration using the package
└── docs/notebook_exports/    # PDF exports of notebook runs
```

## Limitations and next steps

- The held-out subjects are used both to select the best checkpoint and to report final metrics. A separate test split would give an unbiased estimate.
- The face crop is a fixed window, so it assumes the head is roughly centred. Head detection, or the pose annotations BIWI provides, would make cropping more robust.
- Pairs are sampled at random. Hard-negative mining or a triplet loss could improve the separation between similar-looking people.

## Acknowledgements

This project builds on Norman Di Palo's 2018 notebook *FaceID recreation using face embeddings and RGBD images*; a PDF export is in `docs/notebook_exports/`. That notebook has been restructured here into a tested Python package with a configurable training and evaluation pipeline, additional verification metrics (ROC AUC, EER), embedding visualisation and CI.

If you use the BIWI dataset, please cite:

```bibtex
@inproceedings{fanelli2011biwi,
  title     = {Real time head pose estimation with random regression forests},
  author    = {Fanelli, Gabriele and Gall, Juergen and Van Gool, Luc},
  booktitle = {CVPR},
  pages     = {617--624},
  year      = {2011}
}
```

## License

Released for educational and research purposes. The BIWI dataset is subject to its own licence terms.
