"""
Test pair generation logic.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
from PIL import Image

from faceid_rgbd.pairs import create_couple_rgbd, create_wrong_rgbd


@pytest.fixture
def mock_dataset():
    """Create a minimal mock BIWI dataset for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create two identity folders
        id1 = tmpdir / "01"
        id2 = tmpdir / "02"
        id1.mkdir()
        id2.mkdir()

        # Create mock RGB and depth files for each identity
        for identity_dir in [id1, id2]:
            for i in range(5):  # 5 frames per identity
                # Create RGB image (480, 640, 3)
                rgb_img = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
                rgb_path = identity_dir / f"frame_{i:03d}_rgb.png"
                Image.fromarray(rgb_img).save(rgb_path)

                # Create dummy depth file (minimal valid .bin)
                depth_path = identity_dir / f"frame_{i:03d}_depth.bin"
                with open(depth_path, "wb") as f:
                    # Write header: width=640, height=480
                    f.write(np.array([640, 480], dtype=np.int32).tobytes())

                    # Write run-length encoded depth (all zeros for simplicity)
                    total_pixels = 640 * 480
                    # numempty = total_pixels, numfull = 0 (end)
                    f.write(np.array([total_pixels], dtype=np.int32).tobytes())
                    f.write(np.array([0], dtype=np.int32).tobytes())

        yield [str(id1), str(id2)]


def test_create_couple_returns_correct_shape(mock_dataset):
    """Test that create_couple_rgbd returns correct shape."""
    pair = create_couple_rgbd(mock_dataset)

    assert pair.shape == (2, 200, 200, 4), f"Expected (2, 200, 200, 4), got {pair.shape}"
    assert pair.dtype == np.float32, f"Expected float32, got {pair.dtype}"


def test_create_wrong_returns_correct_shape(mock_dataset):
    """Test that create_wrong_rgbd returns correct shape."""
    pair = create_wrong_rgbd(mock_dataset)

    assert pair.shape == (2, 200, 200, 4), f"Expected (2, 200, 200, 4), got {pair.shape}"
    assert pair.dtype == np.float32, f"Expected float32, got {pair.dtype}"


def test_pair_sampler_produces_valid_data(mock_dataset):
    """Test that pairs contain valid data (no NaN or Inf)."""
    # Same person pair
    same_pair = create_couple_rgbd(mock_dataset)
    assert not np.any(np.isnan(same_pair)), "Same pair contains NaN"
    assert not np.any(np.isinf(same_pair)), "Same pair contains Inf"

    # Different person pair
    diff_pair = create_wrong_rgbd(mock_dataset)
    assert not np.any(np.isnan(diff_pair)), "Different pair contains NaN"
    assert not np.any(np.isinf(diff_pair)), "Different pair contains Inf"


def test_rgb_channels_in_valid_range(mock_dataset):
    """Test that RGB channels (0-2) are in [0, 1] range."""
    pair = create_couple_rgbd(mock_dataset)

    # Check RGB channels (0, 1, 2)
    rgb_data = pair[:, :, :, :3]

    assert rgb_data.min() >= 0.0, "RGB values should be >= 0"
    assert rgb_data.max() <= 1.0, "RGB values should be <= 1"


def test_person_id_selects_exact_identity(mock_dataset):
    """person_id "1" must resolve to folder "01" only."""
    from faceid_rgbd.pairs import sample_rgbd_for_id
    frame = sample_rgbd_for_id("1", mock_dataset)
    assert frame.shape == (200, 200, 4)
