import numpy as np
import pytest

from hanzo_jin.alignment import fit_orthogonal_alignment


def test_recovers_cross_space_map_on_independent_observations():
    rng = np.random.default_rng(92)
    x = rng.normal(size=(80, 8))
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    bias = rng.normal(size=8)
    alignment = fit_orthogonal_alignment(x, x @ rotation + bias)
    heldout = rng.normal(size=(30, 8))
    np.testing.assert_allclose(alignment.transform(heldout), heldout @ rotation + bias, atol=1e-12)


def test_same_space_rotation_cannot_improve_similarities():
    rng = np.random.default_rng(93)
    x = rng.normal(size=(40, 8))
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    np.testing.assert_allclose(x @ x.T, (x @ rotation) @ (x @ rotation).T, atol=1e-12)


def test_rank_deficient_or_nonfinite_map_is_rejected():
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_orthogonal_alignment(np.ones((10, 3)), np.ones((10, 3)))
    with pytest.raises(ValueError, match="nonfinite"):
        fit_orthogonal_alignment(np.full((10, 3), np.nan), np.ones((10, 3)))
    with pytest.raises(ValueError, match="out-of-range"):
        fit_orthogonal_alignment(np.full((10, 3), 1e308), np.ones((10, 3)))
