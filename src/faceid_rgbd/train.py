"""
Training module for FaceID RGBD Siamese network.

This module provides the main training loop with CLI interface.
"""

import logging
import argparse
from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

from .config import FaceIDConfig
from .seed import set_seed
from .data_io import get_identity_folders, download_biwi_dataset
from .pairs import generator, val_generator
from .model import build_siamese_model
from .losses import make_contrastive_loss
from .utils import setup_logging, check_gpu_availability, Timer, ensure_dir_exists, save_metrics
from .visualize import plot_training_history


def train_model(config: FaceIDConfig) -> dict:
    """
    Train the FaceID RGBD Siamese network.

    Args:
        config: Configuration object with all training parameters

    Returns:
        Dictionary containing training history
    """
    # Set random seed for reproducibility
    set_seed(config.seed)

    # Check GPU availability
    check_gpu_availability()

    # Get dataset
    if not config.dataset_root or not Path(config.dataset_root).exists():
        logging.info("Dataset root not found. Attempting to download BIWI dataset...")
        data_root = download_biwi_dataset(
            preferred_local=Path("data/biwi/faces_0")
        )
        config.dataset_root = str(data_root)

    # Get train and validation folders
    train_folders, val_folders = get_identity_folders(
        Path(config.dataset_root),
        config.num_train_identities
    )

    logging.info(f"Training identities: {config.num_train_identities}")
    logging.info(f"Validation identities: {config.num_val_identities}")

    # Build model
    input_shape = (config.image_height, config.image_width, config.channels)

    with Timer("Model building"):
        siamese_model, embedding_model = build_siamese_model(
            input_shape=input_shape,
            embedding_dim=config.embedding_dim,
            dropout_rate=config.dropout_rate
        )

    # Print model summaries
    logging.info("\n" + "="*60)
    logging.info("SIAMESE MODEL SUMMARY")
    logging.info("="*60)
    siamese_model.summary(print_fn=logging.info)

    logging.info("\n" + "="*60)
    logging.info("EMBEDDING MODEL SUMMARY")
    logging.info("="*60)
    embedding_model.summary(print_fn=logging.info)

    # Compile model
    optimizer = Adam(learning_rate=config.learning_rate)
    siamese_model.compile(optimizer=optimizer, loss=make_contrastive_loss(config.margin))
    logging.info(f"Model compiled with Adam optimizer (lr={config.learning_rate})")

    # Create data generators
    logging.info("Creating data generators...")
    train_gen = generator(config.batch_size_train, train_folders)
    val_gen = val_generator(config.batch_size_val, val_folders)

    # Create output directories
    checkpoint_dir = ensure_dir_exists(config.checkpoint_dir)
    plots_dir = ensure_dir_exists(config.plots_dir)
    output_dir = ensure_dir_exists(config.output_dir)

    # Setup callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / "best_model.weights.h5"),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            mode='min',
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(
            filename=str(output_dir / "training_log.csv"),
            append=False
        )
    ]

    # Train model
    logging.info("\n" + "="*60)
    logging.info("STARTING TRAINING")
    logging.info("="*60)
    logging.info(f"Epochs: {config.epochs}")
    logging.info(f"Steps per epoch: {config.steps_per_epoch}")
    logging.info(f"Validation steps: {config.validation_steps}")
    logging.info(f"Batch size (train): {config.batch_size_train}")
    logging.info(f"Batch size (val): {config.batch_size_val}")

    with Timer("Training"):
        history = siamese_model.fit(
            train_gen,
            steps_per_epoch=config.steps_per_epoch,
            epochs=config.epochs,
            validation_data=val_gen,
            validation_steps=config.validation_steps,
            callbacks=callbacks,
            verbose=1
        )

    logging.info("Training completed!")

    # Save final weights
    final_siamese_path = checkpoint_dir / "final_siamese.weights.h5"
    final_embedding_path = checkpoint_dir / "final_embedding.weights.h5"

    siamese_model.save_weights(str(final_siamese_path))
    embedding_model.save_weights(str(final_embedding_path))

    logging.info(f"Final Siamese model weights saved to {final_siamese_path}")
    logging.info(f"Final embedding model weights saved to {final_embedding_path}")

    # Save training history
    history_dict = history.history
    history_path = output_dir / "training_history.json"

    with open(history_path, 'w') as f:
        json.dump(history_dict, f, indent=2)

    logging.info(f"Training history saved to {history_path}")

    # Plot training curves
    plot_path = plots_dir / "training_loss.png"
    plot_training_history(history_dict, str(plot_path))

    # Save final metrics
    final_metrics = {
        "final_train_loss": float(history_dict["loss"][-1]),
        "final_val_loss": float(history_dict["val_loss"][-1]),
        "best_val_loss": float(min(history_dict["val_loss"])),
        "total_epochs": len(history_dict["loss"]),
    }

    metrics_path = output_dir / "training_metrics.json"
    save_metrics(final_metrics, str(metrics_path))

    # Save config used for training
    config_path = output_dir / "config_used.yaml"
    config.to_yaml(str(config_path))
    logging.info(f"Configuration saved to {config_path}")

    return history_dict


def main():
    """
    Main training script with CLI interface.
    """
    parser = argparse.ArgumentParser(
        description="Train FaceID RGBD Siamese network"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration YAML file"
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
    logging.info("=== FaceID RGBD Training ===")

    # Load config
    config = FaceIDConfig.from_yaml(args.config)
    logging.info(f"Configuration loaded from {args.config}")

    # Train
    train_model(config)

    logging.info("=== Training Complete ===")


if __name__ == "__main__":
    main()
