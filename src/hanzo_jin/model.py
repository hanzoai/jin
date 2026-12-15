"""Small learned heads over frozen features; no tokenizer or encoder downloads.

The exported operators are affine projections and residual linear dynamics so
that the same weights can run in the native Jin runtime. These heads are not a
pretrained multimodal foundation model.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import re

import torch
from torch import Tensor, nn


def _positive_dimension(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096:
        raise ValueError(f"{name} must be an integer from 1 to 4096")
    return value


def _feature_tensor(value: Tensor, width: int, name: str) -> None:
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != width:
        raise ValueError(f"{name} must have shape [batch, {width}]")
    if value.shape[0] == 0 or not value.is_floating_point():
        raise ValueError(f"{name} must contain nonempty floating-point features")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")


class FeatureJEPA(nn.Module):
    """Multiview feature projections with an action-conditioned latent predictor.

    ``project`` maps one frozen encoder's feature space into Jin's learned space.
    ``predict`` implements ``z + W_state z + W_action action + bias``. Predictions
    are not observations, calibrated success probabilities, or permissions.
    """

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        latent_dim: int = 32,
        action_dim: int = 4,
        *,
        seed: int = 17,
    ) -> None:
        super().__init__()
        if not isinstance(modality_dims, Mapping) or not modality_dims:
            raise ValueError("modality_dims must be a nonempty mapping")
        if len(modality_dims) > 16:
            raise ValueError("at most 16 modalities are supported")
        self.modality_dims = dict(sorted(modality_dims.items()))
        for name, width in self.modality_dims.items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
                raise ValueError("modality names must be short lowercase identifiers")
            _positive_dimension(width, f"{name} dimension")
        self.latent_dim = _positive_dimension(latent_dim, "latent_dim")
        self.action_dim = _positive_dimension(action_dim, "action_dim")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")

        # Initialization is reproducible without altering the caller's RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.projections = nn.ModuleDict(
                {name: nn.Linear(width, self.latent_dim) for name, width in self.modality_dims.items()}
            )
            self.state_delta = nn.Linear(self.latent_dim, self.latent_dim, bias=True)
            self.action_delta = nn.Linear(self.action_dim, self.latent_dim, bias=False)
            # The initial dynamics baseline is persistence, not random motion.
            nn.init.zeros_(self.state_delta.weight)
            nn.init.zeros_(self.state_delta.bias)
            nn.init.zeros_(self.action_delta.weight)

    def project(self, modality: str, features: Tensor) -> Tensor:
        if modality not in self.projections:
            raise ValueError(f"unknown modality: {modality}")
        _feature_tensor(features, self.modality_dims[modality], modality)
        layer = self.projections[modality]
        if features.device != layer.weight.device or features.dtype != layer.weight.dtype:
            raise ValueError("features must match the model device and floating-point dtype")
        return layer(features)

    def forward(self, views: Mapping[str, Tensor]) -> dict[str, Tensor]:
        if set(views) != set(self.modality_dims):
            raise ValueError("views must contain exactly the model's modalities")
        projected = {name: self.project(name, views[name]) for name in self.modality_dims}
        if len({value.shape[0] for value in projected.values()}) != 1:
            raise ValueError("all same-state views must have the same batch size")
        return projected

    def predict(self, state: Tensor, actions: Tensor) -> Tensor:
        _feature_tensor(state, self.latent_dim, "state")
        _feature_tensor(actions, self.action_dim, "actions")
        if state.shape[0] != actions.shape[0]:
            raise ValueError("state and actions must have the same batch size")
        weight = self.state_delta.weight
        if any(value.device != weight.device or value.dtype != weight.dtype for value in (state, actions)):
            raise ValueError("state and actions must match the model device and dtype")
        return state + self.state_delta(state) + self.action_delta(actions)

    def export_tensors(self) -> dict:
        """Return finite f32 row-major operators, without claiming qualification."""

        def values(tensor: Tensor) -> list[float]:
            array = tensor.detach().cpu().to(torch.float32).contiguous().reshape(-1).tolist()
            if not all(math.isfinite(value) for value in array):
                raise ValueError("cannot export non-finite model weights")
            return array

        def matrix(tensor: Tensor) -> dict:
            if tensor.ndim != 2:
                raise ValueError("exported matrix must be rank two")
            return {"rows": tensor.shape[0], "cols": tensor.shape[1], "data": values(tensor)}

        return {
            "latent_dim": self.latent_dim,
            "action_dim": self.action_dim,
            "projections": {
                name: {"weight": matrix(layer.weight), "bias": values(layer.bias)}
                for name, layer in self.projections.items()
            },
            "dynamics": {
                "state_weight": matrix(self.state_delta.weight),
                "action_weight": matrix(self.action_delta.weight),
                "bias": values(self.state_delta.bias),
            },
        }
