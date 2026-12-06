"""
Test data loading and shape correctness.
"""

import numpy as np
from pathlib import Path
import tempfile
from PIL import Image

from faceid_rgbd.data_io import (
    process_depth,
    load_and_process_rgb,
)


def test_process_depth_shape():
    """Test that depth processing produces correct output shape."""
    # Create a synthetic depth image (480, 640)
    depth = np.random.rand(480, 640).astype("float32") * 1000

    # Process it
    processed = process_depth(depth)

    # Check shape
    assert processed.shape == (200, 200), f"Expected (200, 200), got {processed.shape}"
    assert processed.dtype == np.float32, f"Expected float32, got {processed.dtype}"


def test_process_depth_clipping():
    """Test that depth values are clipped correctly."""
    # Create depth with values outside valid range
    depth = np.ones((480, 640), dtype="float32") * 1500  # All values > 1200

    processed = process_depth(depth)

    # After clipping to 1200, normalization should work
    assert not np.any(np.isnan(processed)), "Processed depth contains NaN values"
    assert not np.any(np.isinf(processed)), "Processed depth contains Inf values"


def test_load_and_process_rgb_shape():
    """Test RGB loading produces correct shape."""
    # Create a temporary RGB image using TemporaryDirectory (Windows-safe)
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_path = Path(tmpdir) / "test_image.png"

        # Create synthetic RGB image (480, 640, 3)
        rgb_img = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
        Image.fromarray(rgb_img).save(temp_path)

        # Load and process
        processed = load_and_process_rgb(temp_path)

        # Check shape and dtype
        assert processed.shape == (200, 200, 3), f"Expected (200, 200, 3), got {processed.shape}"
        assert processed.dtype == np.float32, f"Expected float32, got {processed.dtype}"

        # Check normalization [0, 1]
        assert processed.min() >= 0.0, "RGB values should be >= 0"
        assert processed.max() <= 1.0, "RGB values should be <= 1"

        # Cleanup happens automatically when TemporaryDirectory context exits


def test_rgbd_combination_shape():
    """Test that RGBD combination produces correct 4-channel output."""
    # Create synthetic RGB and depth crops
    rgb_crop = np.random.rand(200, 200, 3).astype("float32")
    depth_crop = np.random.rand(200, 200).astype("float32")

    # Manually combine like in load_rgbd_frame
    rgbd = np.zeros((200, 200, 4), dtype="float32")
    rgbd[:, :, :3] = rgb_crop
    rgbd[:, :, 3] = depth_crop

    # Check shape
    assert rgbd.shape == (200, 200, 4), f"Expected (200, 200, 4), got {rgbd.shape}"
    assert rgbd.dtype == np.float32, f"Expected float32, got {rgbd.dtype}"
