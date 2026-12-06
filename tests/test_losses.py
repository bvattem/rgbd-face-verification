"""
Tests for the contrastive loss.
"""

import numpy as np

from faceid_rgbd.losses import contrastive_loss, make_contrastive_loss


def test_same_pair_with_zero_distance_has_zero_loss():
    y_true = np.array([[1.0]], dtype="float32")
    y_pred = np.array([[0.0]], dtype="float32")
    assert float(contrastive_loss(y_true, y_pred)) == 0.0


def test_different_pair_beyond_margin_has_zero_loss():
    y_true = np.array([[0.0]], dtype="float32")
    y_pred = np.array([[1.5]], dtype="float32")
    assert float(contrastive_loss(y_true, y_pred)) == 0.0


def test_margin_is_configurable():
    y_true = np.array([[0.0]], dtype="float32")
    y_pred = np.array([[1.5]], dtype="float32")
    loss = make_contrastive_loss(margin=2.0)(y_true, y_pred)
    np.testing.assert_allclose(float(loss), 0.25, rtol=1e-6)
