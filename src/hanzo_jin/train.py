"""Bounded learning over cached features, with separate state and transition loss."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch import Tensor

from .losses import SlicedGaussianRegularizer, paired_view_loss, variance_covariance_regularizer
from .model import FeatureJEPA


@dataclass(frozen=True)
class PairedFeatureBatch:
    """Rows are matched observations; next_views refer to a different timepoint."""

    views: Mapping[str, Tensor]
    actions: Tensor
    next_views: Mapping[str, Tensor]
    group_ids: tuple[str, ...]

    def validate(self, model: FeatureJEPA) -> None:
        if len(model.modality_dims) < 2:
            raise ValueError("paired training and evaluation require at least two modalities")
        if set(self.views) != set(model.modality_dims) or set(self.next_views) != set(model.modality_dims):
            raise ValueError("batch modalities do not match the model")
        size = len(self.group_ids)
        if size < 2 or any(not isinstance(group, str) or not group for group in self.group_ids):
            raise ValueError("a batch requires at least two rows with provenance groups")
        if tuple(self.actions.shape) != (size, model.action_dim):
            raise ValueError("action shape does not match batch and action dimensions")
        for name, width in model.modality_dims.items():
            for values in (self.views[name], self.next_views[name]):
                if tuple(values.shape) != (size, width):
                    raise ValueError("view shape does not match batch and feature dimensions")
        for values in [self.actions, *self.views.values(), *self.next_views.values()]:
            if not values.is_floating_point() or not torch.isfinite(values).all():
                raise ValueError("batch values must be finite floating-point tensors")

    def subset(self, indices: Tensor, *, device: torch.device, dtype: torch.dtype) -> PairedFeatureBatch:
        ids = indices.cpu().tolist()

        def select(value: Tensor) -> Tensor:
            # Cached encoders are a hard boundary: only Jin's heads receive grads.
            return value.detach().index_select(0, indices.to(value.device)).to(device=device, dtype=dtype)

        return PairedFeatureBatch(
            views={name: select(values) for name, values in self.views.items()},
            actions=select(self.actions),
            next_views={name: select(values) for name, values in self.next_views.items()},
            group_ids=tuple(self.group_ids[index] for index in ids),
        )


def make_batch(payload: dict, indices: Sequence[int]) -> PairedFeatureBatch:
    """Convert a provenance-validated dataset to detached cached tensors."""
    from .data import validate_dataset

    checked = validate_dataset(payload)
    if len(indices) < 2 or len(set(indices)) != len(indices):
        raise ValueError("indices must select at least two distinct episodes")
    if any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(checked["episodes"]) for index in indices):
        raise ValueError("episode index out of range")
    episodes = [checked["episodes"][index] for index in indices]
    modalities = sorted(checked["feature_spaces"])
    return PairedFeatureBatch(
        views={name: torch.tensor([row["views"][name] for row in episodes], dtype=torch.float32) for name in modalities},
        actions=torch.tensor([row["transition"]["action"] for row in episodes], dtype=torch.float32),
        next_views={name: torch.tensor([row["transition"]["next_views"][name] for row in episodes], dtype=torch.float32) for name in modalities},
        group_ids=tuple(row["provenance_group"] for row in episodes),
    )


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 400
    batch_size: int = 64
    learning_rate: float = 0.01
    weight_decay: float = 1e-5
    agreement_weight: float = 1.0
    dynamics_weight: float = 1.0
    regularizer_weight: float = 1.0
    regularizer: str = "variance_covariance"
    minimum_std: float = 1.0
    covariance_weight: float = 0.1
    max_grad_norm: float = 10.0
    log_every: int = 50
    seed: int = 17

    def __post_init__(self) -> None:
        for name, minimum, maximum in (("steps", 1, 10000), ("batch_size", 2, 4096), ("log_every", 1, 10000)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
        if self.regularizer not in {"variance_covariance", "sliced_gaussian"}:
            raise ValueError("unknown regularizer")
        for name in ("learning_rate", "minimum_std", "max_grad_norm", "regularizer_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("weight_decay", "agreement_weight", "dynamics_weight", "covariance_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.agreement_weight == 0 and self.dynamics_weight == 0:
            raise ValueError("at least one task loss must be active")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")


def train(model: FeatureJEPA, batch: PairedFeatureBatch, config: TrainConfig) -> dict:
    """Perform the declared number of optimizer updates, never a foundation edit."""
    batch.validate(model)
    model.train()
    first_parameter = next(model.parameters())
    device, dtype = first_parameter.device, first_parameter.dtype
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    sliced = SlicedGaussianRegularizer(model.latent_dim, seed=config.seed).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history = []
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    count = len(batch.group_ids)
    for step in range(1, config.steps + 1):
        indices = torch.randperm(count, generator=generator)[: min(config.batch_size, count)]
        sample = batch.subset(indices, device=device, dtype=dtype)
        optimizer.zero_grad(set_to_none=True)
        projected = model(sample.views)
        agreement = paired_view_loss(projected)
        # The next state is a prediction target, never an invariant view of now.
        with torch.no_grad():
            future = model(sample.next_views)
        dynamics = torch.stack([
            (model.predict(projected[name], sample.actions) - future[name]).square().mean()
            for name in sorted(projected)
        ]).mean()
        if config.regularizer == "sliced_gaussian":
            regularization = torch.stack([sliced(values) for values in projected.values()]).mean()
        else:
            regularization = torch.stack([
                variance_covariance_regularizer(values, minimum_std=config.minimum_std,
                                                covariance_weight=config.covariance_weight)
                for values in projected.values()
            ]).mean()
        loss = config.agreement_weight * agreement + config.dynamics_weight * dynamics + config.regularizer_weight * regularization
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at update {step}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError(f"non-finite parameter at update {step}")
        if step == 1 or step % config.log_every == 0 or step == config.steps:
            history.append({
                "step": step,
                "loss": float(loss.detach()),
                "agreement": float(agreement.detach()),
                "dynamics": float(dynamics.detach()),
                "regularization": float(regularization.detach()),
                "gradient_norm_before_clip": float(gradient_norm.detach()),
            })
    return {
        "optimizer_steps": config.steps,
        "trainable_parameters": parameter_count,
        "frozen_feature_inputs": True,
        "foundation_model_optimizer_steps": 0,
        "reinforcement_learning": False,
        "config": asdict(config),
        "history": history,
    }


@torch.no_grad()
def evaluate(model: FeatureJEPA, batch: PairedFeatureBatch) -> dict:
    """Representation/dynamics diagnostics, not application-quality benchmarks."""
    batch.validate(model)
    parameter = next(model.parameters())
    sample = batch.subset(torch.arange(len(batch.group_ids)), device=parameter.device, dtype=parameter.dtype)
    projected = model(sample.views)
    future = model(sample.next_views)
    predictions = {name: model.predict(values, sample.actions) for name, values in projected.items()}
    dynamics = torch.stack([(predictions[name] - future[name]).square().mean() for name in projected]).mean()
    persistence = torch.stack([(projected[name] - future[name]).square().mean() for name in projected]).mean()
    # Same final encoder basis and target as the actual-action predictor. A fixed
    # one-row cyclic permutation tests action use without consuming random state.
    zero_actions = torch.zeros_like(sample.actions)
    shuffled_actions = sample.actions.roll(shifts=1, dims=0)
    zero_action_error = torch.stack([
        (model.predict(values, zero_actions) - future[name]).square().mean()
        for name, values in projected.items()
    ]).mean()
    shuffled_action_error = torch.stack([
        (model.predict(values, shuffled_actions) - future[name]).square().mean()
        for name, values in projected.items()
    ]).mean()
    names = sorted(projected)
    # Bound the diagnostic's quadratic similarity matrix independently of input
    # size. This is an explicit fixed prefix subset, not a full retrieval eval.
    retrieval_count = min(len(batch.group_ids), 1024)
    left = torch.nn.functional.normalize(projected[names[0]][:retrieval_count], dim=-1)
    right = torch.nn.functional.normalize(projected[names[1]][:retrieval_count], dim=-1)
    similarity = left @ right.T
    gold = torch.arange(similarity.shape[0], device=similarity.device)
    recall = 0.5 * ((similarity.argmax(dim=1) == gold).float().mean() + (similarity.argmax(dim=0) == gold).float().mean())
    per_modality = {}
    for name, values in projected.items():
        centered = values - values.mean(dim=0, keepdim=True)
        energy = torch.linalg.svdvals(centered).square()
        if float(energy.sum()) > 1e-12:
            probabilities = energy / energy.sum()
            effective_rank = float(torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()))
        else:
            effective_rank = 0.0
        standard_deviation = values.std(dim=0, correction=1)
        per_modality[name] = {"latent_std_min": float(standard_deviation.min()),
                              "latent_std_mean": float(standard_deviation.mean()),
                              "effective_rank": effective_rank}

    def error_ratio(denominator: Tensor) -> float | None:
        return float(dynamics / denominator) if float(denominator) > 1e-12 else None

    return {
        "classification": "representation_diagnostics_only",
        "metric_space": "checkpoint_specific_learned_latent_basis; raw MSE is not comparable across checkpoints",
        "samples": len(batch.group_ids),
        "provenance_groups": len(set(batch.group_ids)),
        "same_state_mse": float(paired_view_loss(projected)),
        "cross_view_recall_at_1": float(recall),
        "cross_view_recall_at_1_candidates": retrieval_count,
        "cross_view_recall_at_1_selection": "fixed_prefix_at_most_1024",
        "cross_view_recall_at_1_modality_pair": names[:2],
        "dynamics_mse": float(dynamics),
        "persistence_mse": float(persistence),
        "zero_action_dynamics_mse": float(zero_action_error),
        "shuffled_action_dynamics_mse": float(shuffled_action_error),
        "action_shuffle": "one_row_cyclic_shift",
        "dynamics_mse_over_persistence": error_ratio(persistence),
        "dynamics_mse_over_zero_action": error_ratio(zero_action_error),
        "dynamics_mse_over_shuffled_action": error_ratio(shuffled_action_error),
        "collapse_diagnostics": "centered per modality; summaries are minima across modalities",
        "per_modality": per_modality,
        "latent_std_min": min(value["latent_std_min"] for value in per_modality.values()),
        "latent_std_mean": min(value["latent_std_mean"] for value in per_modality.values()),
        "effective_rank": min(value["effective_rank"] for value in per_modality.values()),
    }


def train_dataset(
    dataset_path: str | Path,
    output: str | Path,
    *,
    latent_dim: int = 32,
    config: TrainConfig | None = None,
    cpu_threads: int = 1,
    model_id: str = "jin-development",
) -> dict:
    """Fit heads to authorized cached features and produce a scoped dev bundle.

    The caller is responsible for authorizing the source dataset. This function
    preserves its declared data policy; it never promotes a trained artifact to
    qualified, downloads a model, executes an action, or copies raw features to
    the output directory. Test metrics are recorded, never used for tuning.
    """
    from .artifact import write_bundle
    from .data import canonical_bytes, dataset_data_policy, dataset_digest, grouped_split, load_dataset, split_digest

    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 8:
        raise ValueError("cpu_threads must be an integer in [1, 8]")
    if not isinstance(model_id, str) or not model_id or len(model_id) > 128:
        raise ValueError("model_id must be a nonempty identifier of at most 128 characters")
    recipe = config or TrainConfig()
    dataset = load_dataset(dataset_path)
    policy = dataset_data_policy(dataset)
    directory = Path(output)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError("training output must be a new or empty directory")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Learned weights can encode private data even without the original rows.
    directory.chmod(0o700)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(cpu_threads)
    try:
        start = time.perf_counter()
        split = grouped_split(dataset, seed=recipe.seed)
        batches = {name: make_batch(dataset, indices) for name, indices in split.items()}
        action_dim = len(dataset["episodes"][0]["transition"]["action"])
        model = FeatureJEPA({name: space["dimension"] for name, space in dataset["feature_spaces"].items()},
                            latent_dim=latent_dim, action_dim=action_dim, seed=recipe.seed)
        before = {name: evaluate(model, batches[name]) for name in ("development", "test")}
        optimization = train(model, batches["train"], recipe)
        after = {name: evaluate(model, batches[name]) for name in ("development", "test")}
        groups = {name: {dataset["episodes"][index]["provenance_group"] for index in indices}
                  for name, indices in split.items()}
        overlap = {f"{left}__{right}": len(groups[left] & groups[right])
                   for left, right in (("train", "development"), ("train", "test"), ("development", "test"))}
        source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ("model.py", "losses.py", "train.py", "data.py", "artifact.py")}
        receipt = {
            "schema": "hanzo.jin.training_receipt.v1",
            "classification": "development_cached_features_only",
            "method": "frozen_feature_multiview_linear_jepa_with_residual_action_dynamics",
            "data_policy": policy,
            "data_classification": dataset["classification"],
            "actual_pretrained_encoders_loaded": False,
            "foundation_model_weights_modified": False,
            "production_changes": False,
            "gpu_used": False,
            "model_quality_claim": None,
            "dataset_sha256": dataset_digest(dataset),
            "split_sha256": split_digest(split),
            "source_sha256": source_hashes,
            "runtime": {"python": platform.python_version(), "torch": torch.__version__, "device": "cpu", "torch_threads": cpu_threads},
            "samples": {name: len(indices) for name, indices in split.items()},
            "groups": {name: len(value) for name, value in groups.items()},
            "group_overlap": overlap,
            "optimization": optimization,
            "before": before,
            "after": after,
            "elapsed_seconds": time.perf_counter() - start,
        }
        artifacts = write_bundle(directory, model=model, feature_spaces=dataset["feature_spaces"],
                                 action_schema=dataset["action_schema"], dataset_sha256=receipt["dataset_sha256"],
                                 split_sha256=receipt["split_sha256"], training_receipt=receipt,
                                 data_policy=policy, model_id=model_id)
        evaluation = {
            "schema": "hanzo.jin.evaluation_receipt.v1",
            "classification": "development_cached_features_only",
            "data_policy": policy,
            "bundle_sha256": artifacts["bundle_sha256"],
            "training_receipt_sha256": artifacts["training_receipt_sha256"],
            "dataset_sha256": receipt["dataset_sha256"],
            "split_sha256": receipt["split_sha256"],
            "before": before["test"], "after": after["test"],
            "group_overlap": overlap,
            "qualification": "not_qualified",
            "limitations": ["cached-feature head training only", "no task-quality or deployment qualification", "source authorization is the caller's responsibility"],
        }
        for name, payload in (("split.json", split), ("evaluation_receipt.json", evaluation)):
            destination = directory / name
            destination.write_bytes(canonical_bytes(payload) + b"\n")
            destination.chmod(0o600)
        return {"artifacts": artifacts, "evaluation": evaluation, "elapsed_seconds": receipt["elapsed_seconds"],
                "optimizer_steps": recipe.steps, "trainable_parameters": optimization["trainable_parameters"]}
    finally:
        torch.set_num_threads(original_threads)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Jin's small heads on provenance-validated frozen features (CPU, development only).")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new or empty run directory; raw features are not copied")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--model-id", default="jin-development")
    parser.add_argument("--regularizer", choices=("variance_covariance", "sliced_gaussian"), default="variance_covariance")
    args = parser.parse_args(argv)
    recipe = TrainConfig(steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
                         seed=args.seed, regularizer=args.regularizer)
    result = train_dataset(args.dataset, args.output, latent_dim=args.latent_dim, config=recipe,
                           cpu_threads=args.cpu_threads, model_id=args.model_id)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
