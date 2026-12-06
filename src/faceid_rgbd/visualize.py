"""
Visualization module for embeddings and predictions.

This module provides functions for visualizing:
- Embeddings using t-SNE and PCA
- Sample predictions with images
- Training history
"""

import logging
from typing import List, Dict
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import tensorflow as tf

from .pairs import sample_rgbd_for_id


def visualize_embeddings_tsne(
    embedding_model: tf.keras.Model,
    folder_list: List[str],
    identity_ids: List[str],
    samples_per_id: int = 10,
    output_path: str = None
) -> None:
    """
    Visualize embeddings using t-SNE dimensionality reduction.

    Args:
        embedding_model: Trained embedding model
        folder_list: List of identity folder paths
        identity_ids: List of identity IDs to visualize (e.g., ["01", "02", ...])
        samples_per_id: Number of samples per identity
        output_path: Path to save plot (if None, plot is displayed)
    """
    logging.info(f"Collecting embeddings for {len(identity_ids)} identities...")

    embeddings = []
    labels = []

    for pid in identity_ids:
        for _ in range(samples_per_id):
            # Sample one RGBD frame
            rgbd = sample_rgbd_for_id(pid, folder_list)
            x = rgbd[None, ...]  # (1, 200, 200, 4)

            # Get embedding
            emb = embedding_model.predict(x, verbose=0)[0]  # (128,)
            embeddings.append(emb)
            labels.append(pid)

    embeddings = np.asarray(embeddings, dtype="float32")
    labels = np.array(labels)

    logging.info(f"Embeddings shape: {embeddings.shape}")
    logging.info("Running PCA (128 → 3)...")

    # Optional: reduce 128 → 3 with PCA (helps t-SNE)
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(embeddings)

    logging.info("Running t-SNE (3 → 2)...")

    # t-SNE 3 → 2
    tsne = TSNE(
        n_components=2,
        perplexity=min(20, len(embeddings) // 3),
        random_state=42,
    )
    X_tsne = tsne.fit_transform(X_pca)

    logging.info("Creating t-SNE visualization...")

    # Plot
    plt.figure(figsize=(10, 8))

    unique_ids = sorted(set(labels))
    id_to_color = {pid: f"C{i % 10}" for i, pid in enumerate(unique_ids)}

    for i, (x, y) in enumerate(X_tsne):
        pid = labels[i]
        plt.scatter(x, y, color=id_to_color[pid], s=50, alpha=0.7)

    # Add legend (one point per id)
    for pid in unique_ids:
        plt.scatter([], [], color=id_to_color[pid], label=f"ID {pid}", s=100)

    plt.title("t-SNE Visualization of Face Embeddings", fontsize=16)
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.legend(title="Subject ID", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logging.info(f"t-SNE plot saved to {output_path}")
    else:
        plt.show()

    plt.close()


def visualize_embeddings_pca(
    embedding_model: tf.keras.Model,
    folder_list: List[str],
    identity_ids: List[str],
    samples_per_id: int = 10,
    output_path: str = None
) -> None:
    """
    Visualize embeddings using PCA dimensionality reduction.

    Args:
        embedding_model: Trained embedding model
        folder_list: List of identity folder paths
        identity_ids: List of identity IDs to visualize
        samples_per_id: Number of samples per identity
        output_path: Path to save plot (if None, plot is displayed)
    """
    logging.info("Collecting embeddings for PCA visualization...")

    embeddings = []
    labels = []

    for pid in identity_ids:
        for _ in range(samples_per_id):
            rgbd = sample_rgbd_for_id(pid, folder_list)
            x = rgbd[None, ...]
            emb = embedding_model.predict(x, verbose=0)[0]
            embeddings.append(emb)
            labels.append(pid)

    embeddings = np.asarray(embeddings, dtype="float32")
    labels = np.array(labels)

    logging.info("Running PCA (128 → 2)...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(embeddings)

    # Plot
    plt.figure(figsize=(10, 8))

    unique_ids = sorted(set(labels))
    id_to_color = {pid: f"C{i % 10}" for i, pid in enumerate(unique_ids)}

    for i, (x, y) in enumerate(X_pca):
        pid = labels[i]
        plt.scatter(x, y, color=id_to_color[pid], s=50, alpha=0.7)

    for pid in unique_ids:
        plt.scatter([], [], color=id_to_color[pid], label=f"ID {pid}", s=100)

    plt.title("PCA Visualization of Face Embeddings", fontsize=16)
    plt.xlabel("PC 1", fontsize=12)
    plt.ylabel("PC 2", fontsize=12)
    plt.legend(title="Subject ID", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logging.info(f"PCA plot saved to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_training_history(
    history_dict: Dict,
    output_path: str = None
) -> None:
    """
    Plot training and validation loss curves.

    Args:
        history_dict: Dictionary with 'loss' and 'val_loss' keys
        output_path: Path to save plot (if None, plot is displayed)
    """
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(history_dict["loss"]) + 1)

    plt.plot(epochs, history_dict["loss"], 'b-', label="Training Loss", linewidth=2)
    plt.plot(epochs, history_dict["val_loss"], 'r-', label="Validation Loss", linewidth=2)

    plt.title("Training vs Validation Loss", fontsize=16)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        logging.info(f"Training history plot saved to {output_path}")
    else:
        plt.show()

    plt.close()
