"""
Evaluation module for FaceID RGBD model.

This module provides evaluation functions including:
- Distance computation for pairs
- Accuracy, precision, recall, F1 metrics
- ROC curve and AUC
- Equal Error Rate (EER)
- Visualization of results
"""

import logging
import argparse
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)
import tensorflow as tf

from .config import FaceIDConfig
from .data_io import get_identity_folders, download_biwi_dataset
from .pairs import create_couple_rgbd, create_wrong_rgbd
from .model import build_siamese_model
from .seed import set_seed
from .utils import setup_logging, save_metrics, ensure_dir_exists


def compute_eer(y_true: np.ndarray, distances: np.ndarray) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER) and its threshold.

    EER is the point where False Acceptance Rate (FAR) equals
    False Rejection Rate (FRR).

    Args:
        y_true: Ground truth labels (1 for same, 0 for different)
        distances: Predicted distances

    Returns:
        Tuple of (eer, eer_threshold)
    """
    # For verification: lower distance = more similar
    # We need to convert this so higher score = same person
    scores = -distances

    fpr, tpr, thresholds = roc_curve(y_true, scores)

    # FRR = 1 - TPR (False Rejection Rate)
    frr = 1 - tpr

    # FAR = FPR (False Acceptance Rate)
    far = fpr

    # Find where FAR and FRR are closest
    abs_diff = np.abs(far - frr)
    min_idx = np.argmin(abs_diff)

    eer = (far[min_idx] + frr[min_idx]) / 2
    eer_threshold = -thresholds[min_idx]  # Convert back to distance

    return float(eer), float(eer_threshold)


def evaluate_model(
    model: tf.keras.Model,
    val_folders: list,
    num_pairs: int = 200,
    threshold: float = 0.5,
    plots_dir: str = None
) -> Dict[str, float]:
    """
    Comprehensive evaluation of the FaceID model.

    Args:
        model: Trained Siamese model
        val_folders: List of validation identity folder paths
        num_pairs: Number of pairs per class (same/different) to evaluate
        threshold: Distance threshold for classification (same vs different)
        plots_dir: Directory to save plots (if None, plots are not saved)

    Returns:
        Dictionary containing all evaluation metrics
    """
    logging.info(f"Evaluating model with {num_pairs} pairs per class...")

    same_pairs = []
    diff_pairs = []
    labels = []  # 1 = same person, 0 = different person

    # Build SAME-person pairs
    logging.info("Generating same-person pairs...")
    for _ in range(num_pairs):
        pair = create_couple_rgbd(val_folders)  # (2, 200, 200, 4)
        same_pairs.append(pair)
        labels.append(1)

    # Build DIFFERENT-person pairs
    logging.info("Generating different-person pairs...")
    for _ in range(num_pairs):
        pair = create_wrong_rgbd(val_folders)  # (2, 200, 200, 4)
        diff_pairs.append(pair)
        labels.append(0)

    # Combine all pairs
    pairs = np.concatenate(
        [np.array(same_pairs), np.array(diff_pairs)],
        axis=0
    )  # shape: (2*num_pairs, 2, 200, 200, 4)
    labels = np.array(labels, dtype=np.int32)

    # Split into x1, x2
    x1 = pairs[:, 0]  # (N, 200, 200, 4)
    x2 = pairs[:, 1]  # (N, 200, 200, 4)

    # Compute distances
    logging.info("Computing distances...")
    dists = model.predict([x1, x2], verbose=0).reshape(-1)  # (N,)

    # Threshold -> predictions
    preds = (dists < threshold).astype(int)  # 1 = same, 0 = different

    # Compute metrics
    logging.info("Computing metrics...")
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)

    # ROC / AUC (use -dists so higher = "more same")
    fpr, tpr, roc_thresholds = roc_curve(labels, -dists)
    roc_auc = auc(fpr, tpr)

    # Equal Error Rate
    eer, eer_threshold = compute_eer(labels, dists)

    # Log results
    logging.info(f"Validation pairs per class: {num_pairs}")
    logging.info(f"Distance threshold: {threshold}")
    logging.info(f"Accuracy : {acc:.4f}")
    logging.info(f"Precision: {prec:.4f}")
    logging.info(f"Recall   : {rec:.4f}")
    logging.info(f"F1 score : {f1:.4f}")
    logging.info(f"AUC      : {roc_auc:.4f}")
    logging.info(f"EER      : {eer:.4f} (at threshold {eer_threshold:.4f})")

    # Create plots if directory provided
    if plots_dir:
        plots_dir = ensure_dir_exists(plots_dir)

        # ROC curve
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", linewidth=2)
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title("ROC Curve (FaceID Verification)", fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        roc_path = plots_dir / "roc_curve.png"
        plt.savefig(roc_path, dpi=150)
        logging.info(f"ROC curve saved to {roc_path}")
        plt.close()

        # Distance histograms
        plt.figure(figsize=(7, 5))
        plt.hist(dists[labels == 1], bins=30, alpha=0.6, label="Same person", color='green')
        plt.hist(dists[labels == 0], bins=30, alpha=0.6, label="Different person", color='red')
        plt.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f"Threshold={threshold}")
        plt.axvline(eer_threshold, color='blue', linestyle='--', linewidth=2,
                    label=f"EER threshold={eer_threshold:.3f}")
        plt.xlabel("Distance", fontsize=12)
        plt.ylabel("Count", fontsize=12)
        plt.title("Distance Distributions", fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        dist_path = plots_dir / "distance_distributions.png"
        plt.savefig(dist_path, dpi=150)
        logging.info(f"Distance distributions saved to {dist_path}")
        plt.close()

    return {
        "threshold": threshold,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auc": float(roc_auc),
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "num_pairs": num_pairs,
    }


def main():
    """
    Main evaluation script with CLI interface.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate FaceID RGBD model"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.weights.h5 file)"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)
    logging.info("=== FaceID RGBD Evaluation ===")

    # Load config
    config = FaceIDConfig.from_yaml(args.config)
    logging.info(f"Configuration loaded from {args.config}")

    set_seed(config.seed)

    # Get validation folders
    if not config.dataset_root or not Path(config.dataset_root).exists():
        logging.info("Dataset root not found. Attempting to download BIWI dataset...")
        data_root = download_biwi_dataset(
            preferred_local=Path("data/biwi/faces_0")
        )
        config.dataset_root = str(data_root)
        logging.info(f"Dataset loaded from {data_root}")

    # Verify dataset exists after download attempt
    if not Path(config.dataset_root).exists():
        raise ValueError(
            f"Dataset root '{config.dataset_root}' not found after download attempt. "
            "Please check your internet connection or manually download the dataset."
        )

    _, val_folders = get_identity_folders(
        Path(config.dataset_root),
        config.num_train_identities
    )

    # Build model
    logging.info("Building model...")
    input_shape = (config.image_height, config.image_width, config.channels)
    siamese_model, embedding_model = build_siamese_model(
        input_shape=input_shape,
        embedding_dim=config.embedding_dim,
        dropout_rate=config.dropout_rate
    )

    # Load weights
    logging.info(f"Loading weights from {args.checkpoint}")
    siamese_model.load_weights(args.checkpoint)

    # Evaluate
    plots_dir = Path(config.output_dir) / "evaluation_plots"
    metrics = evaluate_model(
        model=siamese_model,
        val_folders=val_folders,
        num_pairs=config.eval_num_pairs,
        threshold=config.eval_threshold,
        plots_dir=plots_dir
    )

    # Save metrics
    metrics_path = Path(config.output_dir) / "evaluation_metrics.json"
    save_metrics(metrics, str(metrics_path))

    logging.info("=== Evaluation Complete ===")


if __name__ == "__main__":
    main()
