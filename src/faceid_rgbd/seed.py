"""
Seed management for reproducibility.
"""

import logging
import random
import numpy as np
import tensorflow as tf


def set_seed(seed: int) -> None:
    """
    Set random seed for Python, NumPy, and TensorFlow for reproducibility.

    Args:
        seed: Random seed value (integer)
    """
    logging.info(f"Setting random seed to {seed}")

    # Python built-in random module
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # TensorFlow
    tf.random.set_seed(seed)

    logging.info("Random seed set successfully")
