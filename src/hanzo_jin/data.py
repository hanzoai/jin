"""Strict, versioned frozen-feature datasets and provenance-grouped splits.

Provenance fields bind claims to their source. Structural validation cannot prove
that two observations really depict the same state; a dataset verifier must do so.
No token, private trace, image or model is downloaded by this module.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

SCHEMA = "hanzo.jin.dataset.v1"
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_DIMENSION = 4096
MAX_EPISODES = 100_000
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def content_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value) or value == "0" * 64:
        raise ValueError(f"{field} must be a nonzero lowercase SHA-256 digest")
    return value


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"invalid {field}")
    return value


def _keys(value: Any, expected: set[str], field: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{field} requires exactly {sorted(expected)}")
    return value


def validate_feature_space(value: Any) -> dict:
    _keys(value, {"encoder_sha256", "preprocessing_sha256", "feature_schema", "dimension"}, "feature_space")
    require_sha256(value["encoder_sha256"], "encoder_sha256")
    require_sha256(value["preprocessing_sha256"], "preprocessing_sha256")
    _identifier(value["feature_schema"], "feature_schema")
    dim = value["dimension"]
    if type(dim) is not int or not 1 <= dim <= MAX_DIMENSION:
        raise ValueError("feature dimension is outside the supported range")
    return value


def _vector(value: Any, dimension: int, field: str) -> None:
    if not isinstance(value, list) or len(value) != dimension:
        raise ValueError(f"{field} dimension mismatch")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{field} requires numeric values")
        if abs(item) > 1e20 or not math.isfinite(item):
            raise ValueError(f"{field} contains nonfinite or out-of-range values")


def validate_dataset(payload: Any) -> dict:
    _keys(payload, {"schema", "classification", "action_schema", "feature_spaces", "episodes"}, "dataset")
    if payload["schema"] != SCHEMA:
        raise ValueError("unsupported dataset schema")
    if payload["classification"] not in {"synthetic", "public", "private"}:
        raise ValueError("unsupported data classification")
    _identifier(payload["action_schema"], "action_schema")
    spaces = payload["feature_spaces"]
    if not isinstance(spaces, dict) or not 2 <= len(spaces) <= 16:
        raise ValueError("paired learning needs between two and sixteen feature spaces")
    for modality, space in spaces.items():
        _identifier(modality, "modality")
        validate_feature_space(space)
    episodes = payload["episodes"]
    if not isinstance(episodes, list) or not 3 <= len(episodes) <= MAX_EPISODES:
        raise ValueError("dataset needs between three and 100000 episodes")
    episode_ids: set[str] = set()
    groups_by_source: dict[str, str] = {}
    groups_by_state: dict[str, str] = {}
    scopes: set[tuple[str, str]] = set()
    action_dim = None
    for episode in episodes:
        _keys(episode, {"episode_id", "provenance_group", "scope", "source_sha256", "state_sha256", "views", "transition"}, "episode")
        eid = _identifier(episode["episode_id"], "episode_id")
        group = _identifier(episode["provenance_group"], "provenance_group")
        if eid in episode_ids:
            raise ValueError("duplicate episode_id")
        episode_ids.add(eid)
        scope = _keys(episode["scope"], {"org_id", "project_id"}, "scope")
        for field, value in scope.items():
            _identifier(value, field)
        scopes.add((scope["org_id"], scope["project_id"]))
        if payload["classification"] == "private" and len(scopes) != 1:
            raise ValueError("private fitting is restricted to one authorized project")
        for field, group_map in (("source_sha256", groups_by_source), ("state_sha256", groups_by_state)):
            digest = require_sha256(episode[field], field)
            identity = digest
            if identity in group_map and group_map[identity] != group:
                raise ValueError(f"{field} crosses provenance groups")
            group_map[identity] = group
        transition = _keys(episode["transition"], {"action", "next_views", "next_state_sha256"}, "transition")
        next_state = require_sha256(transition["next_state_sha256"], "next_state_sha256")
        if next_state in groups_by_state and groups_by_state[next_state] != group:
            raise ValueError("next_state_sha256 crosses provenance groups")
        groups_by_state[next_state] = group
        if action_dim is None:
            if not isinstance(transition["action"], list):
                raise ValueError("action must be a vector")
            action_dim = len(transition["action"])
            if not 1 <= action_dim <= MAX_DIMENSION:
                raise ValueError("action dimension outside supported range")
        _vector(transition["action"], action_dim, "action")
        for field, views in (("views", episode["views"]), ("next_views", transition["next_views"])):
            _keys(views, set(spaces), field)
            for modality, vector in views.items():
                _vector(vector, spaces[modality]["dimension"], f"{field}.{modality}")
    return copy.deepcopy(payload)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _bad_constant(value):
    raise ValueError(f"invalid JSON numeric constant: {value}")


def load_dataset(path: str | Path) -> dict:
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("dataset exceeds the byte limit")
    payload = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    return validate_dataset(payload)


def dataset_digest(payload: dict) -> str:
    return content_digest(validate_dataset(payload))


def dataset_data_policy(payload: dict) -> dict:
    """Bind private fitted heads to one project; authentication is host-owned.

    This validates metadata, not consent or rights to the data. The fitting host
    must authorize source access before extracting/caching features.
    """
    checked = validate_dataset(payload)
    return {
        "classification": checked["classification"],
        "scope": copy.deepcopy(checked["episodes"][0]["scope"]) if checked["classification"] == "private" else None,
    }


def grouped_split(payload: dict, seed: int = 17, train_fraction: float = 0.6, dev_fraction: float = 0.2) -> dict[str, list[int]]:
    dataset = validate_dataset(payload)
    if not 0 < train_fraction < 1 or not 0 < dev_fraction < 1 or train_fraction + dev_fraction >= 1:
        raise ValueError("invalid split fractions")
    # A provenance group is global within a dataset, including repeated/forked
    # examples. Do not split merely because org/project differs.
    groups = sorted({episode["provenance_group"] for episode in dataset["episodes"]})
    if len(groups) < 3:
        raise ValueError("at least three independent provenance groups are required")
    random.Random(seed).shuffle(groups)
    train_n = max(1, min(len(groups) - 2, int(len(groups) * train_fraction)))
    dev_n = max(1, min(len(groups) - train_n - 1, int(len(groups) * dev_fraction)))
    assignment = {group: "train" if i < train_n else "development" if i < train_n + dev_n else "test" for i, group in enumerate(groups)}
    result = {"train": [], "development": [], "test": []}
    for index, episode in enumerate(dataset["episodes"]):
        result[assignment[episode["provenance_group"]]].append(index)
    validate_split(dataset, result)
    return result


def validate_split(payload: dict, split: dict[str, list[int]]) -> None:
    _keys(split, {"train", "development", "test"}, "split")
    seen_indices: set[int] = set()
    seen_groups: dict[str, str] = {}
    for name, indices in split.items():
        if not isinstance(indices, list) or not indices:
            raise ValueError("every split must contain episodes")
        for index in indices:
            if type(index) is not int or not 0 <= index < len(payload["episodes"]) or index in seen_indices:
                raise ValueError("invalid or duplicated split index")
            seen_indices.add(index)
            group = payload["episodes"][index]["provenance_group"]
            if group in seen_groups and seen_groups[group] != name:
                raise ValueError("provenance group crosses splits")
            seen_groups[group] = name
    if len(seen_indices) != len(payload["episodes"]):
        raise ValueError("split does not cover the dataset")


def split_digest(split: dict[str, list[int]]) -> str:
    return content_digest(split)

