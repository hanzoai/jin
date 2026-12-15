"""Closed-form cross-space alignment baseline; no optimizer or model download."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OrthogonalAlignment:
    rotation: np.ndarray
    source_mean: np.ndarray
    target_mean: np.ndarray

    def transform(self, features):
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.source_mean) or not np.isfinite(values).all() or np.any(np.abs(values) > 1e20):
            raise ValueError("invalid source features")
        result = (values - self.source_mean) @ self.rotation + self.target_mean
        if not np.isfinite(result).all():
            raise ValueError("nonfinite alignment output")
        return result


def fit_orthogonal_alignment(source, target):
    """Fit on TRAIN correspondences only, after any train-only common-rank PCA.

    Orthogonal transforms preserve similarities within one space. This baseline
    is meaningful for correspondences between distinct frozen encoders.
    """
    x, y = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or y.shape != x.shape or x.shape[1] < 1 or x.shape[0] <= x.shape[1]:
        raise ValueError("need equal-shaped paired matrices with more samples than dimensions")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.abs(x) > 1e20) or np.any(np.abs(y) > 1e20):
        raise ValueError("nonfinite or out-of-range alignment inputs")
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - x_mean, y - y_mean
    if np.linalg.matrix_rank(xc) < x.shape[1] or np.linalg.matrix_rank(yc) < y.shape[1]:
        raise ValueError("rank-deficient features; lower the shared rank on training data")
    u, _, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    return OrthogonalAlignment(u @ vt, x_mean, y_mean)

