"""
Utility functions for training and evaluation.
"""

import logging
import time
import json
from pathlib import Path
from typing import Dict, Any
import tensorflow as tf


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure logging for the application.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def save_metrics(metrics: Dict[str, Any], output_path: str) -> None:
    """
    Save metrics dictionary to JSON file.

    Args:
        metrics: Dictionary of metrics to save
        output_path: Path to save JSON file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert any numpy values to Python native types
    metrics_serializable = {}
    for key, value in metrics.items():
        if hasattr(value, 'item'):  # numpy scalar
            metrics_serializable[key] = value.item()
        elif hasattr(value, 'tolist'):  # numpy array
            metrics_serializable[key] = value.tolist()
        else:
            metrics_serializable[key] = value

    with open(output_path, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)

    logging.info(f"Metrics saved to {output_path}")


def load_metrics(metrics_path: str) -> Dict[str, Any]:
    """
    Load metrics dictionary from JSON file.

    Args:
        metrics_path: Path to JSON file

    Returns:
        Dictionary of metrics
    """
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    logging.info(f"Metrics loaded from {metrics_path}")
    return metrics


def check_gpu_availability() -> None:
    """
    Check and log GPU availability for TensorFlow.
    """
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        logging.info(f"Found {len(gpus)} GPU(s):")
        for gpu in gpus:
            logging.info(f"  - {gpu}")
    else:
        logging.info("No GPU found. Running on CPU.")


class Timer:
    """
    Simple timer context manager for measuring execution time.

    Example:
        with Timer("Training"):
            train_model()
    """

    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = None

    def __enter__(self):
        self.start_time = time.time()
        logging.info(f"{self.name} started...")
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        logging.info(f"{self.name} completed in {self.elapsed:.2f} seconds")


def ensure_dir_exists(path: str) -> Path:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        path: Directory path

    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
