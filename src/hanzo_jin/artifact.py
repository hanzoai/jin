"""Export small fitted heads to a native JSON artifact; never pickle weights."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

from .data import MAX_DIMENSION, MAX_FILE_BYTES, _identifier, _keys, _vector, canonical_bytes, require_sha256, validate_feature_space


def _matrix(value: dict, rows: int, cols: int) -> None:
    _keys(value, {"rows", "cols", "data"}, "matrix")
    if type(value["rows"]) is not int or type(value["cols"]) is not int or value["rows"] != rows or value["cols"] != cols:
        raise ValueError("matrix shape differs from declared dimensions")
    if rows * cols > 4 * 1024 * 1024:
        raise ValueError("matrix exceeds the native value limit")
    _vector(value["data"], rows * cols, "matrix")


def _data_policy(value: dict) -> None:
    _keys(value, {"classification", "scope"}, "data_policy")
    if value["classification"] not in {"synthetic", "public", "private"}:
        raise ValueError("invalid data classification")
    if value["classification"] == "private":
        scope = _keys(value["scope"], {"org_id", "project_id"}, "private scope")
        for key, label in scope.items():
            _identifier(label, key)
    elif value["scope"] is not None:
        raise ValueError("public or synthetic artifacts must not claim a private scope")


def _write_atomic(path: Path, data: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_bundle(output_dir: str | Path, *, model: Any, feature_spaces: dict, action_schema: str, data_policy: dict, dataset_sha256: str, split_sha256: str, training_receipt: dict, model_id: str = "jin-smoke") -> dict:
    """Write a DEVELOPMENT bundle, binding exact receipt bytes and source hashes.

    Production qualification is never inferred from a successful optimizer run.
    The separate runtime requires an independently approved evaluation receipt.
    """
    require_sha256(dataset_sha256, "dataset_sha256")
    require_sha256(split_sha256, "split_sha256")
    _data_policy(data_policy)
    if not isinstance(feature_spaces, dict) or not 2 <= len(feature_spaces) <= 16:
        raise ValueError("between two and sixteen feature spaces are required")
    for name, value in feature_spaces.items():
        _identifier(name, "modality")
        validate_feature_space(value)
    if not isinstance(training_receipt, dict) or not training_receipt:
        raise ValueError("a measured training receipt is required")
    for key, expected in (("dataset_sha256", dataset_sha256), ("split_sha256", split_sha256)):
        if training_receipt.get(key) != expected:
            raise ValueError(f"training receipt disagrees with {key}")
    if training_receipt.get("data_classification") != data_policy["classification"]:
        raise ValueError("training receipt disagrees with data classification")
    _identifier(action_schema, "action_schema")
    _identifier(model_id, "model_id")
    tensors = model.export_tensors()
    _keys(tensors, {"latent_dim", "action_dim", "projections", "dynamics"}, "exported tensors")
    for field in ("latent_dim", "action_dim"):
        if type(tensors[field]) is not int or not 1 <= tensors[field] <= MAX_DIMENSION:
            raise ValueError(f"invalid {field}")
    if set(tensors["projections"]) != set(feature_spaces):
        raise ValueError("model and feature-space modalities differ")
    projections = {}
    for name, projection in tensors["projections"].items():
        _keys(projection, {"weight", "bias"}, "projection")
        if projection["weight"]["cols"] != feature_spaces[name]["dimension"]:
            raise ValueError("projection and encoder dimensions differ")
        _matrix(projection["weight"], tensors["latent_dim"], feature_spaces[name]["dimension"])
        _vector(projection["bias"], tensors["latent_dim"], "projection bias")
        projections[name] = {"feature_space": feature_spaces[name], **projection}
    dynamics = _keys(tensors["dynamics"], {"state_weight", "action_weight", "bias"}, "dynamics")
    _matrix(dynamics["state_weight"], tensors["latent_dim"], tensors["latent_dim"])
    _matrix(dynamics["action_weight"], tensors["latent_dim"], tensors["action_dim"])
    _vector(dynamics["bias"], tensors["latent_dim"], "dynamics bias")
    receipt_bytes = canonical_bytes(training_receipt) + b"\n"
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
    bundle = {
        "schema": "hanzo.jin.bundle.v1",
        "model_id": model_id,
        "classification": "development",
        "data_policy": data_policy,
        "latent_dim": tensors["latent_dim"],
        "action_dim": tensors["action_dim"],
        "action_schema": action_schema,
        "projections": projections,
        "dynamics": tensors["dynamics"],
        "provenance": {"dataset_sha256": dataset_sha256, "split_sha256": split_sha256, "training_receipt_sha256": receipt_sha},
        "qualification": None,
    }
    bundle_bytes = canonical_bytes(bundle) + b"\n"
    if len(bundle_bytes) > MAX_FILE_BYTES:
        raise ValueError("bundle exceeds the native byte limit")
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    _write_atomic(directory / "training_receipt.json", receipt_bytes)
    _write_atomic(directory / "bundle.json", bundle_bytes)
    _write_atomic(directory / "bundle.sha256", (bundle_sha + "  bundle.json\n").encode())
    return {"bundle_path": str(directory / "bundle.json"), "bundle_sha256": bundle_sha, "training_receipt_sha256": receipt_sha, "classification": "development"}
