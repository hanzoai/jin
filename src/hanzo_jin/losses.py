"""Clean-room losses for bounded, frozen-feature JEPA experiments.

The sliced characteristic-function penalty is SIGReg-inspired, not a claim to
reproduce an upstream implementation or benchmark. No noncommercial reference
package is imported. Inputs stay unnormalized during regularization.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
import math

import torch
from torch import Tensor, nn


def _batch(features: Tensor) -> None:
    if features.ndim != 2 or features.shape[0] < 2 or features.shape[1] < 1:
        raise ValueError("regularization requires a [batch >= 2, dimensions >= 1] tensor")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("regularization requires finite floating-point features")


def paired_view_loss(views: Mapping[str, Tensor]) -> Tensor:
    """Symmetric same-state alignment; transitions do not belong in this loss."""
    if len(views) < 2:
        raise ValueError("at least two observations of the same state are required")
    values = [views[name] for name in sorted(views)]
    for features in values:
        _batch(features)
    if len({tuple(features.shape) for features in values}) != 1:
        raise ValueError("projected views must have identical batch and latent dimensions")
    terms = [torch.mean((left - right).square()) for left, right in combinations(values, 2)]
    return torch.stack(terms).mean()


def variance_covariance_regularizer(
    features: Tensor,
    *,
    minimum_std: float = 1.0,
    covariance_weight: float = 0.1,
    eps: float = 1e-4,
) -> Tensor:
    """VICReg-style variance floor and off-diagonal covariance penalty.

    Same-state invariance is supplied separately by ``paired_view_loss``.
    The covariance diagonal is deliberately excluded.
    """
    _batch(features)
    if not math.isfinite(minimum_std) or minimum_std <= 0:
        raise ValueError("minimum_std must be positive and finite")
    if not math.isfinite(covariance_weight) or covariance_weight < 0:
        raise ValueError("covariance_weight must be nonnegative and finite")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    centered = features - features.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (features.shape[0] - 1)
    standard_deviation = torch.sqrt(torch.diagonal(covariance) + eps)
    variance_loss = torch.relu(minimum_std - standard_deviation).mean()
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = off_diagonal.square().sum() / features.shape[1]
    return variance_loss + covariance_weight * covariance_loss


class SlicedGaussianRegularizer(nn.Module):
    """Match one-dimensional empirical characteristic functions to N(0, 1).

    Directions and frequencies are fixed by explicit constructor parameters.
    The finite-direction penalty is a diagnostic ablation; small loss is not a
    proof of isotropy, semantic usefulness, or a calibrated model.
    """

    def __init__(
        self,
        dimension: int,
        *,
        num_projections: int = 32,
        num_frequencies: int = 17,
        maximum_frequency: float = 3.0,
        seed: int = 17,
    ) -> None:
        super().__init__()
        for name, value in (("dimension", dimension), ("num_projections", num_projections)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(num_frequencies, bool) or not isinstance(num_frequencies, int) or num_frequencies < 2:
            raise ValueError("num_frequencies must be at least two")
        if not math.isfinite(maximum_frequency) or maximum_frequency <= 0:
            raise ValueError("maximum_frequency must be positive and finite")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        directions = torch.randn(dimension, num_projections, generator=generator)
        directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-12)
        self.register_buffer("directions", directions)
        self.register_buffer("frequencies", torch.linspace(0.0, maximum_frequency, num_frequencies))

    def forward(self, features: Tensor) -> Tensor:
        _batch(features)
        if features.shape[1] != self.directions.shape[0]:
            raise ValueError("regularizer dimension mismatch")
        directions = self.directions.to(device=features.device, dtype=features.dtype)
        frequencies = self.frequencies.to(device=features.device, dtype=features.dtype)
        projected = features @ directions
        phases = projected.unsqueeze(-1) * frequencies
        target = torch.exp(-0.5 * frequencies.square())
        real = phases.cos().mean(dim=0)
        imaginary = phases.sin().mean(dim=0)
        error = (real - target).square() + imaginary.square()
        # Gaussian frequency weighting and quadrature are explicit recipe choices.
        weighted = error * target
        integral = torch.trapezoid(weighted, frequencies, dim=-1)
        normalizer = torch.trapezoid(target, frequencies)
        return (integral / normalizer).mean()
