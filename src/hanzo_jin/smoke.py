"""Reproducible CPU development smoke; synthetic features, no model download.

This checks learning and export mechanics on known linear dynamics. Its numbers
are not Hanzo task, language, vision, routing, or production-quality results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .artifact import write_bundle
from .data import canonical_bytes, content_digest, dataset_data_policy, dataset_digest, grouped_split, split_digest, validate_dataset
from .model import FeatureJEPA
from .train import TrainConfig, evaluate, make_batch, train


def synthetic_dataset(*, seed: int = 17, episodes: int = 512) -> dict:
    """Create noisy linear views and action transitions with explicit provenance.

    Feature-space hashes describe the actual fixture matrices. They must never
    be represented as hashes of pretrained text or vision encoders.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(episodes) is not int or not 24 <= episodes <= 10000:
        raise ValueError("episodes must be an integer in [24, 10000]")
    rng = np.random.default_rng(seed)
    state_dim, action_dim = 8, 3
    matrices = {name: rng.normal(size=(width, state_dim)).astype(np.float32) / np.sqrt(state_dim)
                for name, width in {"text": 12, "image": 10}.items()}
    action_effect = rng.normal(size=(state_dim, action_dim)).astype(np.float32) * 0.35
    preprocessing = {"schema": "hanzo.jin.synthetic.preprocess.v1", "normalization": "none", "dtype": "float32"}
    feature_spaces = {
        name: {
            "encoder_sha256": content_digest({"type": "synthetic_linear_fixture", "matrix": matrix.tolist()}),
            "preprocessing_sha256": content_digest(preprocessing),
            "feature_schema": f"hanzo.jin.synthetic.{name}.v1",
            "dimension": matrix.shape[0],
        }
        for name, matrix in matrices.items()
    }
    states = rng.normal(size=(episodes, state_dim)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(episodes, action_dim)).astype(np.float32)
    following = states + actions @ action_effect.T
    group_sources = {}
    for group in range((episodes + 3) // 4):
        begin, end = group * 4, min(episodes, (group + 1) * 4)
        group_sources[group] = content_digest({
            "fixture": "linear_multiview_transition_v1", "seed": seed,
            "states": states[begin:end].tolist(), "actions": actions[begin:end].tolist(),
            "action_effect": action_effect.tolist(),
            "encoder_digests": {name: value["encoder_sha256"] for name, value in feature_spaces.items()},
        })

    def views(state: np.ndarray) -> dict[str, list[float]]:
        return {name: (matrix @ state + rng.normal(0, 0.01, size=matrix.shape[0])).astype(np.float32).tolist()
                for name, matrix in matrices.items()}

    rows = []
    for index, (state, action, next_state) in enumerate(zip(states, actions, following)):
        rows.append({
            "episode_id": f"synthetic-{index:06d}",
            "provenance_group": f"synthetic-group-{index // 4:06d}",
            "scope": {"org_id": "synthetic", "project_id": "jin-smoke"},
            "source_sha256": group_sources[index // 4],
            "state_sha256": content_digest({"fixture_state": state.tolist()}),
            "views": views(state),
            "transition": {"action": action.tolist(), "next_views": views(next_state),
                           "next_state_sha256": content_digest({"fixture_state": next_state.tolist()})},
        })
    return validate_dataset({
        "schema": "hanzo.jin.dataset.v1",
        "classification": "synthetic",
        "action_schema": "hanzo.jin.fixture.action.v1",
        "feature_spaces": feature_spaces,
        "episodes": rows,
    })


def _write_json(path: Path, value: dict) -> None:
    path.write_bytes(canonical_bytes(value) + b"\n")


def run_smoke(
    output: str | Path,
    *,
    steps: int = 400,
    seed: int = 17,
    regularizer: str = "variance_covariance",
    episodes: int = 512,
) -> dict:
    """Train only the tiny heads, export them, and save measured diagnostics."""
    directory = Path(output)
    # A receipt directory is an immutable run. Never overwrite an earlier run.
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("smoke output must be a new or empty directory")
    directory.mkdir(parents=True, exist_ok=True)
    config = TrainConfig(steps=steps, seed=seed, regularizer=regularizer)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        start = time.perf_counter()
        dataset = synthetic_dataset(seed=seed, episodes=episodes)
        split = grouped_split(dataset, seed=seed)
        train_batch = make_batch(dataset, split["train"])
        development = make_batch(dataset, split["development"])
        test = make_batch(dataset, split["test"])
        model = FeatureJEPA({name: space["dimension"] for name, space in dataset["feature_spaces"].items()},
                            latent_dim=8, action_dim=3, seed=seed)
        before = {"development": evaluate(model, development), "test": evaluate(model, test)}
        # Fixed recipe, no tuning against either held-out partition in this smoke.
        optimization = train(model, train_batch, config)
        after = {"development": evaluate(model, development), "test": evaluate(model, test)}
        source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ("model.py", "losses.py", "train.py", "smoke.py", "data.py", "artifact.py")}
        groups = {name: {dataset["episodes"][index]["provenance_group"] for index in indices}
                  for name, indices in split.items()}
        overlap = {f"{left}__{right}": len(groups[left] & groups[right])
                   for left, right in (("train", "development"), ("train", "test"), ("development", "test"))}
        receipt = {
            "schema": "hanzo.jin.training_receipt.v1",
            "classification": "development_synthetic_only",
            "method": "frozen_feature_multiview_linear_jepa_with_residual_action_dynamics",
            "data_classification": "synthetic",
            "actual_pretrained_encoders_loaded": False,
            "foundation_model_weights_modified": False,
            "production_changes": False,
            "gpu_used": False,
            "model_quality_claim": None,
            "seed": seed,
            "dataset_sha256": dataset_digest(dataset),
            "split_sha256": split_digest(split),
            "source_sha256": source_hashes,
            "runtime": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": "cpu", "torch_threads": 1},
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
                                 data_policy=dataset_data_policy(dataset),
                                 model_id="jin-synthetic-smoke-v1")
        _write_json(directory / "dataset.json", dataset)
        _write_json(directory / "split.json", split)
        first = dataset["episodes"][split["test"][0]]
        modality = "text"
        features = torch.tensor([first["views"][modality]], dtype=torch.float32)
        action = torch.tensor([first["transition"]["action"]], dtype=torch.float32)
        with torch.no_grad():
            latent = model.project(modality, features)
            predicted = model.predict(latent, action)
        parity = {
            "schema": "hanzo.jin.parity_fixture.v1",
            "classification": "development_synthetic_only",
            "bundle_sha256": artifacts["bundle_sha256"],
            "scope": first["scope"],
            "modality": modality,
            "feature_space": dataset["feature_spaces"][modality],
            "features": first["views"][modality],
            "action_schema": dataset["action_schema"],
            "action": first["transition"]["action"],
            "expected_projection": latent[0].tolist(),
            "expected_prediction": predicted[0].tolist(),
            "absolute_tolerance": 1e-5,
        }
        _write_json(directory / "parity_case.json", parity)
        evaluation = {
            "schema": "hanzo.jin.evaluation_receipt.v1",
            "classification": "development_synthetic_only",
            "bundle_sha256": artifacts["bundle_sha256"],
            "training_receipt_sha256": artifacts["training_receipt_sha256"],
            "dataset_sha256": receipt["dataset_sha256"],
            "split_sha256": receipt["split_sha256"],
            "before": before["test"], "after": after["test"],
            "group_overlap": overlap,
            "qualification": "not_qualified",
            "limitations": ["synthetic linear observations and transitions", "no pretrained encoder or foundation model loaded",
                            "no real routing, decision, tool-use, language or vision benchmark", "native parity requires the separate Rust check"],
        }
        _write_json(directory / "evaluation_receipt.json", evaluation)
        return {"artifacts": artifacts, "evaluation": evaluation, "elapsed_seconds": receipt["elapsed_seconds"],
                "optimizer_steps": config.steps, "trainable_parameters": optimization["trainable_parameters"]}
    finally:
        torch.set_num_threads(original_threads)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new or empty run directory")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--regularizer", choices=("variance_covariance", "sliced_gaussian"), default="variance_covariance")
    args = parser.parse_args(argv)
    result = run_smoke(args.output, steps=args.steps, seed=args.seed, episodes=args.episodes, regularizer=args.regularizer)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
