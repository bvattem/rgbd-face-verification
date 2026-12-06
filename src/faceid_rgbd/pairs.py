"""
Pair generation for Siamese network training.

This module generates positive (same person) and negative (different person)
pairs for training the face verification model.

All pair generation logic matches the original notebook exactly.
"""

import random
from pathlib import Path
from typing import List, Tuple
import numpy as np

from .data_io import load_rgbd_frame


def create_couple_rgbd(
    folder_list: List[str],
    person_id: str = None
) -> np.ndarray:
    """
    Create a same-person (positive) pair of RGBD images.

    Chooses ONE identity folder from the provided list and samples TWO
    different frames from that person.

    Args:
        folder_list: List of identity folder paths (strings)
        person_id: Optional specific person ID (e.g., "01", "02").
                   If None, picks a random identity.

    Returns:
        Array of shape (2, 200, 200, 4) containing two RGBD images
        from the same person

    Raises:
        ValueError: If person_id specified but not found in folder_list
        RuntimeError: If not enough frames available for the chosen identity
    """
    # Choose which identity folder to use
    if person_id is None:
        # Random identity (original behavior)
        folder_str = random.choice(folder_list)
    else:
        # Try to find a folder whose name matches this person_id
        # e.g. person_id "1" or "01" -> folder "01"
        matches = [f for f in folder_list if Path(f).name == str(person_id).zfill(2)]
        if not matches:
            raise ValueError(
                f"No folder found for person_id {person_id} in this split."
            )
        folder_str = matches[0]

    folder = Path(folder_str)

    # Choose two different RGB frames for this identity
    rgb_files = sorted(folder.glob("*_rgb.png"))
    if len(rgb_files) < 2:
        raise RuntimeError(f"Not enough RGB frames in {folder}")

    rgb_file1, rgb_file2 = random.sample(rgb_files, 2)

    # Corresponding depth files
    depth_file1 = folder / rgb_file1.name.replace("_rgb.png", "_depth.bin")
    depth_file2 = folder / rgb_file2.name.replace("_rgb.png", "_depth.bin")

    # Load both RGBD frames
    full1 = load_rgbd_frame(rgb_file1, depth_file1)
    full2 = load_rgbd_frame(rgb_file2, depth_file2)

    # Return stacked pair: (2, 200, 200, 4)
    return np.array([full1, full2], dtype="float32")


def create_wrong_rgbd(folder_list: List[str]) -> np.ndarray:
    """
    Create a different-person (negative) pair of RGBD images.

    Picks TWO DIFFERENT identity folders from the provided list and samples
    one frame from each person.

    Args:
        folder_list: List of identity folder paths (strings)

    Returns:
        Array of shape (2, 200, 200, 4) containing two RGBD images
        from different persons

    Raises:
        RuntimeError: If not enough frames available for either chosen identity
    """
    # Pick two different identities
    folder1_str, folder2_str = random.sample(folder_list, 2)
    folder1 = Path(folder1_str)
    folder2 = Path(folder2_str)

    # List all RGB frames for each identity
    rgb_files1 = sorted(folder1.glob("*_rgb.png"))
    rgb_files2 = sorted(folder2.glob("*_rgb.png"))

    if len(rgb_files1) == 0 or len(rgb_files2) == 0:
        raise RuntimeError("Not enough RGB frames to form a wrong pair")

    # Pick one RGB frame from each identity
    rgb_file1 = random.choice(rgb_files1)
    rgb_file2 = random.choice(rgb_files2)

    # Matching depth files
    depth_file1 = folder1 / rgb_file1.name.replace("_rgb.png", "_depth.bin")
    depth_file2 = folder2 / rgb_file2.name.replace("_rgb.png", "_depth.bin")

    # Load both RGBD frames
    full1 = load_rgbd_frame(rgb_file1, depth_file1)
    full2 = load_rgbd_frame(rgb_file2, depth_file2)

    # Return stacked pair: (2, 200, 200, 4)
    return np.array([full1, full2], dtype="float32")


def sample_rgbd_for_id(
    person_id: str,
    folder_list: List[str]
) -> np.ndarray:
    """
    Returns ONE RGBD frame for a given person_id.

    This is a helper function used for visualization and evaluation.
    It reuses create_couple_rgbd to load from one identity, then picks
    one of the two images.

    Args:
        person_id: Subject ID (e.g., "01", "02", ...)
        folder_list: List of identity folder paths for the split

    Returns:
        Single RGBD frame of shape (200, 200, 4)
    """
    # Use create_couple_rgbd to force loading from one identity
    pair = create_couple_rgbd(folder_list, person_id=person_id)  # (2, 200, 200, 4)

    # Pick ONE of the two images from that pair
    idx = random.randint(0, 1)
    rgbd = pair[idx]  # (200, 200, 4)

    return rgbd.astype("float32")


def generator(
    batch_size: int,
    train_folders: List[str]
) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Training data generator for Siamese network.

    Alternates between positive (same person) and negative (different person)
    pairs to create balanced batches.

    Args:
        batch_size: Number of pairs per batch
        train_folders: List of training identity folder paths

    Yields:
        ((X1, X2), y) where:
            X1: First images of shape (batch_size, 200, 200, 4)
            X2: Second images of shape (batch_size, 200, 200, 4)
            y: Labels of shape (batch_size, 1), 1.0 for same, 0.0 for different
    """
    while True:
        X = []
        y = []
        switch = True  # Alternate between positive and negative pairs

        for _ in range(batch_size):
            if switch:
                # Correct (same identity) pair
                pair = create_couple_rgbd(train_folders)
                label = 1.0
            else:
                # Wrong (different identity) pair
                pair = create_wrong_rgbd(train_folders)
                label = 0.0

            X.append(pair)      # pair shape: (2, 200, 200, 4)
            y.append([label])   # label shape: (1,)

            switch = not switch

        X = np.asarray(X, dtype="float32")  # (batch, 2, 200, 200, 4)
        y = np.asarray(y, dtype="float32")  # (batch, 1)

        # Split pairs into two inputs for siamese network
        X1 = X[:, 0, ...]  # (batch, 200, 200, 4)
        X2 = X[:, 1, ...]  # (batch, 200, 200, 4)

        yield (X1, X2), y


def val_generator(
    batch_size: int,
    val_folders: List[str]
) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Validation data generator for Siamese network.

    Identical to training generator but uses validation identity folders.

    Args:
        batch_size: Number of pairs per batch
        val_folders: List of validation identity folder paths

    Yields:
        ((X1, X2), y) where:
            X1: First images of shape (batch_size, 200, 200, 4)
            X2: Second images of shape (batch_size, 200, 200, 4)
            y: Labels of shape (batch_size, 1), 1.0 for same, 0.0 for different
    """
    while True:
        X = []
        y = []
        switch = True

        for _ in range(batch_size):
            if switch:
                pair = create_couple_rgbd(val_folders)
                label = 1.0
            else:
                pair = create_wrong_rgbd(val_folders)
                label = 0.0

            X.append(pair)
            y.append([label])
            switch = not switch

        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32")

        X1 = X[:, 0, ...]
        X2 = X[:, 1, ...]

        yield (X1, X2), y
