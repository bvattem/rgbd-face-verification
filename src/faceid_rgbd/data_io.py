"""
Data loading and RGBD image creation for BIWI dataset.

This module handles:
- Loading compressed depth .bin files from BIWI dataset
- Loading RGB images
- Creating RGBD (4-channel) images with proper normalization
- Dataset path management

All preprocessing matches the original notebook exactly.
"""

import logging
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image


def load_depth_bin(path: Path) -> np.ndarray:
    """
    Reads a BIWI compressed depth .bin file and returns a (H, W) float32 array.

    This is a Python implementation of the C++ loadDepthImageCompressed function
    used in the BIWI dataset. The depth data is run-length encoded.

    Args:
        path: Path to the .bin depth file

    Returns:
        Depth image as float32 array of shape (480, 640)

    Raises:
        RuntimeError: If file cannot be read or is corrupted
    """
    path = Path(path)

    with open(path, "rb") as f:
        # Width & height are stored as 2 int32 at the start
        header = np.fromfile(f, dtype=np.int32, count=2)
        if header.size < 2:
            raise RuntimeError(f"Could not read width/height from {path}")

        im_width, im_height = int(header[0]), int(header[1])

        depth = np.zeros(im_width * im_height, dtype=np.int16)
        p = 0

        # Run-length decode (numempty zeros, then numfull actual depth values)
        while p < im_width * im_height:
            empty_arr = np.fromfile(f, dtype=np.int32, count=1)
            if empty_arr.size == 0:
                break
            numempty = int(empty_arr[0])
            depth[p:p + numempty] = 0
            p += numempty

            full_arr = np.fromfile(f, dtype=np.int32, count=1)
            if full_arr.size == 0:
                break
            numfull = int(full_arr[0])

            vals = np.fromfile(f, dtype=np.int16, count=numfull)
            if vals.size < numfull:
                break
            depth[p:p + numfull] = vals
            p += numfull

        depth = depth.reshape((im_height, im_width)).astype("float32")
        return depth


def process_depth(depth: np.ndarray) -> np.ndarray:
    """
    Process depth image with clipping and normalization.

    Matches the original notebook preprocessing:
    - Clips values >1200 or <0 to 1200
    - Crops central region (140:340, 220:420) to get 200x200
    - Normalizes: (x - mean) / max

    Args:
        depth: Raw depth image of shape (480, 640)

    Returns:
        Processed depth of shape (200, 200)
    """
    # Clip depth values (BIWI-specific preprocessing)
    depth[depth > 1200] = 1200
    depth[depth < 0] = 1200

    # Crop central region (same as original notebook)
    depth_crop = depth[140:340, 220:420]  # (200, 200)

    # Normalize: (x - mean) / max
    depth_crop = (depth_crop - np.mean(depth_crop)) / (np.max(depth_crop) + 1e-6)

    return depth_crop.astype("float32")


def load_and_process_rgb(rgb_path: Path) -> np.ndarray:
    """
    Load and process RGB image from BIWI dataset.

    Args:
        rgb_path: Path to RGB .png file

    Returns:
        Processed RGB image of shape (200, 200, 3), normalized to [0, 1]
    """
    # Load full RGB (BIWI RGB is 480x640)
    rgb_full = np.array(Image.open(rgb_path).convert("RGB")).astype("float32") / 255.0

    # Crop same central region as depth (140:340, 220:420)
    rgb_crop = rgb_full[140:340, 220:420, :]  # (200, 200, 3)

    return rgb_crop


def load_rgbd_frame(rgb_path: Path, depth_path: Path) -> np.ndarray:
    """
    Load and combine RGB and depth into a single RGBD image.

    Args:
        rgb_path: Path to RGB .png file
        depth_path: Path to depth .bin file

    Returns:
        RGBD image of shape (200, 200, 4) where channels are [R, G, B, D]
    """
    # Load and process RGB
    rgb_crop = load_and_process_rgb(rgb_path)

    # Load and process depth
    depth_full = load_depth_bin(depth_path)  # (480, 640)
    depth_crop = process_depth(depth_full)   # (200, 200)

    # Assemble RGBD: (200, 200, 4)
    rgbd = np.zeros((200, 200, 4), dtype="float32")
    rgbd[:, :, :3] = rgb_crop
    rgbd[:, :, 3] = depth_crop

    return rgbd


def get_identity_folders(
    data_root: Path,
    num_train_identities: int = 18
) -> Tuple[List[str], List[str]]:
    """
    Get train and validation identity folder paths from BIWI dataset.

    The BIWI dataset has 24 identities named 01, 02, ..., 24.
    Following the original notebook:
    - First 18 identities (01-18) are for training
    - Last 6 identities (19-24) are for validation

    Args:
        data_root: Path to BIWI faces_0 directory
        num_train_identities: Number of identities for training (default: 18)

    Returns:
        Tuple of (train_folders, val_folders) where each is a list of folder paths
    """
    data_root = Path(data_root)

    # Get all identity folders (01, 02, ..., 24)
    identities = sorted([d.name for d in data_root.iterdir() if d.is_dir()])

    logging.info(f"Found {len(identities)} identities: {identities}")

    # Split into train and val
    train_ids = identities[:num_train_identities]
    val_ids = identities[num_train_identities:]

    # Convert to full paths (strings) exactly like original notebook
    train_folders = [str(data_root / pid) for pid in train_ids]
    val_folders = [str(data_root / pid) for pid in val_ids]

    logging.info(f"Train identities ({len(train_ids)}): {train_ids}")
    logging.info(f"Val identities ({len(val_ids)}): {val_ids}")

    return train_folders, val_folders


def download_biwi_dataset(preferred_local: Path = None) -> Path:
    """
    Download BIWI dataset from Kaggle using kagglehub.

    Args:
        preferred_local: Optional path to use if dataset already exists locally

    Returns:
        Path to the faces_0 directory containing the dataset

    Raises:
        FileNotFoundError: If dataset cannot be found or downloaded
    """
    import kagglehub
    import zipfile

    # Check if preferred local path exists
    if preferred_local and preferred_local.exists():
        logging.info(f"Using existing local dataset at {preferred_local}")
        return preferred_local.resolve()

    logging.info("Downloading BIWI dataset from Kaggle via kagglehub...")

    # Step 1: Download dataset
    dataset_dir = Path(kagglehub.dataset_download("kmader/biwi-kinect-head-pose-database"))
    logging.info(f"Downloaded dataset to: {dataset_dir}")

    # Step 2: Check if faces_0 folder already exists inside download
    faces_dirs = list(dataset_dir.rglob("faces_0"))
    if faces_dirs:
        data_root = faces_dirs[0].resolve()
        logging.info(f"Found faces_0 at: {data_root}")
        return data_root

    # Step 3: Unzip faces_0.zip
    faces_zips = list(dataset_dir.rglob("faces_0.zip"))
    if not faces_zips:
        raise FileNotFoundError(
            "Could not find faces_0 or faces_0.zip inside the Kaggle dataset!"
        )

    faces_zip = faces_zips[0]
    extract_dir = faces_zip.with_suffix("")  # faces_0.zip → faces_0

    if not extract_dir.exists():
        logging.info("Unzipping faces_0.zip...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(faces_zip, "r") as zf:
            zf.extractall(extract_dir)

    data_root = extract_dir.resolve()
    logging.info(f"Unzipped and using data_root: {data_root}")

    return data_root
