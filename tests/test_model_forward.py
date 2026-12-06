"""
Test model forward pass and output shapes.
"""

import numpy as np

from faceid_rgbd.model import (
    build_squeezenet_base,
    build_embedding_model,
    build_siamese_model,
)


def test_squeezenet_base_forward():
    """Test SqueezeNet base model forward pass."""
    model = build_squeezenet_base(input_shape=(200, 200, 4))

    # Create dummy input
    x = np.random.rand(2, 200, 200, 4).astype("float32")

    # Forward pass
    output = model.predict(x, verbose=0)

    # Check output is not None and has batch dimension
    assert output is not None, "Model output is None"
    assert output.shape[0] == 2, f"Expected batch size 2, got {output.shape[0]}"

    # Check no NaN or Inf
    assert not np.any(np.isnan(output)), "Model output contains NaN"
    assert not np.any(np.isinf(output)), "Model output contains Inf"


def test_embedding_model_forward():
    """Test embedding model produces correct output shape."""
    model = build_embedding_model(
        input_shape=(200, 200, 4),
        embedding_dim=128,
        dropout_rate=0.2
    )

    # Create dummy input (batch_size=2)
    x = np.random.rand(2, 200, 200, 4).astype("float32")

    # Forward pass
    embeddings = model.predict(x, verbose=0)

    # Check shape
    expected_shape = (2, 128)
    assert embeddings.shape == expected_shape, f"Expected {expected_shape}, got {embeddings.shape}"

    # Check L2 normalization (embeddings should have unit norm)
    norms = np.linalg.norm(embeddings, axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5, err_msg="Embeddings are not L2-normalized")


def test_siamese_model_forward():
    """Test Siamese model produces correct distance output."""
    siamese_model, embedding_model = build_siamese_model(
        input_shape=(200, 200, 4),
        embedding_dim=128,
        dropout_rate=0.2
    )

    # Create dummy inputs (batch_size=2)
    x1 = np.random.rand(2, 200, 200, 4).astype("float32")
    x2 = np.random.rand(2, 200, 200, 4).astype("float32")

    # Forward pass
    distances = siamese_model.predict([x1, x2], verbose=0)

    # Check shape
    expected_shape = (2, 1)
    assert distances.shape == expected_shape, f"Expected {expected_shape}, got {distances.shape}"

    # Check distances are non-negative
    assert np.all(distances >= 0), "Distances should be non-negative"

    # Check no NaN or Inf
    assert not np.any(np.isnan(distances)), "Distances contain NaN"
    assert not np.any(np.isinf(distances)), "Distances contain Inf"


def test_siamese_model_same_input_gives_zero_distance():
    """Test that identical inputs produce smaller distance than different inputs."""
    siamese_model, _ = build_siamese_model(
        input_shape=(200, 200, 4),
        embedding_dim=128,
        dropout_rate=0.0  # No dropout for this test
    )

    # Create dummy inputs
    x = np.random.rand(1, 200, 200, 4).astype("float32")
    y = np.random.rand(1, 200, 200, 4).astype("float32")

    # Pass same input twice vs different inputs
    distance_same = siamese_model.predict([x, x], verbose=0)
    distance_diff = siamese_model.predict([x, y], verbose=0)

    # Distance between identical inputs should be much smaller than different inputs
    # This is more robust than checking absolute threshold (handles floating point variations)
    assert distance_same[0, 0] < distance_diff[0, 0], \
        f"Expected distance(x,x)={distance_same[0, 0]} < distance(x,y)={distance_diff[0, 0]}"

    # Also check that same-input distance is very small (relaxed threshold for Windows/TF)
    assert distance_same[0, 0] < 1e-3, \
        f"Expected near-zero distance for identical inputs, got {distance_same[0, 0]}"


def test_embedding_model_deterministic():
    """Test that embedding model gives same output for same input (with dropout off)."""
    # Build model without dropout
    model = build_embedding_model(
        input_shape=(200, 200, 4),
        embedding_dim=128,
        dropout_rate=0.0
    )

    # Create dummy input
    x = np.random.rand(1, 200, 200, 4).astype("float32")

    # Get embeddings twice
    emb1 = model.predict(x, verbose=0)
    emb2 = model.predict(x, verbose=0)

    # Should be identical (no randomness with dropout=0)
    np.testing.assert_allclose(emb1, emb2, rtol=1e-6, err_msg="Embeddings are not deterministic")
