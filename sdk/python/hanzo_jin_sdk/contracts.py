"""Public wire types, validation, and builders for Hanzo Jin contracts."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

STATE_SCHEMA = "hanzo.jin.state.v1"
RANKING_SCHEMA = "hanzo.jin.ranking.v1"
ENSO_ADVICE_SCHEMA = "hanzo.jin.enso_advice.v1"
ZEN_EVIDENCE_SCHEMA = "hanzo.jin.zen_evidence.v1"
LATENT_FEATURE_SCHEMA = "hanzo.jin.latent.v1"
SCORE_SEMANTICS = "latent_rmse_uncalibrated"
ABSTAIN_LABEL = "__jin_abstain__"
DEFAULT_BASE_URL = "https://api.hanzo.ai"

MAX_DIM = 4096
MAX_CANDIDATES = 64
MAX_EVIDENCE_BYTES = 16 * 1024
MAX_CONTEXT_BYTES = 8192
MAX_DESCRIPTION_BYTES = 1024

KAI_INSTRUCTIONS = (
    "Evaluate the candidate descriptions and task evidence. Jin distances are "
    "uncalibrated predictions, not probabilities or proof of reachability. "
    "Choose abstention if evidence is insufficient. This decision does not "
    "authorize execution."
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CLASSIFICATIONS = frozenset({"development", "qualified"})
_DATA_CLASSIFICATIONS = frozenset({"synthetic", "public", "private"})
_STATE_KINDS = frozenset({"observed", "predicted"})


class JinContractError(ValueError):
    """Raised when a payload violates a Jin public wire contract."""


def _require_non_empty(value: str, field: str, max_bytes: int = 256) -> str:
    if not isinstance(value, str) or not value.strip():
        raise JinContractError(f"{field} must be a non-empty string")
    if len(value.encode("utf-8")) > max_bytes:
        raise JinContractError(f"{field} exceeds {max_bytes} bytes")
    return value


def _require_sha256(value: str, field: str = "bundle_sha256") -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise JinContractError(f"{field} must be a 64-character lowercase hex digest")
    return value


def _require_finite_vector(values: Sequence[float], field: str) -> List[float]:
    if not isinstance(values, (list, tuple)) or not (1 <= len(values) <= MAX_DIM):
        raise JinContractError(f"{field} length must be in 1..={MAX_DIM}")
    out: List[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise JinContractError(f"{field} must contain only finite numbers")
        out.append(float(v))
    return out


def _bounded_json_bytes(payload: Mapping[str, Any], max_bytes: int) -> bytes:
    if max_bytes <= 0 or max_bytes > MAX_EVIDENCE_BYTES:
        raise JinContractError(f"max_bytes must be in 1..={MAX_EVIDENCE_BYTES}")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > max_bytes:
        raise JinContractError(
            f"serialized payload ({len(encoded)} bytes) exceeds budget ({max_bytes} bytes)"
        )
    return encoded


@dataclass(frozen=True)
class Scope:
    org_id: str
    project_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.org_id, "scope.org_id")
        _require_non_empty(self.project_id, "scope.project_id")

    def to_dict(self) -> Dict[str, str]:
        return {"org_id": self.org_id, "project_id": self.project_id}


@dataclass(frozen=True)
class DataPolicy:
    classification: str
    scope: Optional[Scope] = None

    def __post_init__(self) -> None:
        if self.classification not in _DATA_CLASSIFICATIONS:
            raise JinContractError(f"invalid data_policy.classification: {self.classification!r}")
        if self.classification == "private" and self.scope is None:
            raise JinContractError("private data_policy requires a non-null scope")

    def validate_access(self, authenticated: Scope) -> None:
        if self.classification == "private" and self.scope != authenticated:
            raise JinContractError("authenticated scope does not match private data_policy scope")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "classification": self.classification,
            "scope": self.scope.to_dict() if self.scope is not None else None,
        }


@dataclass(frozen=True)
class LatentState:
    scope: Scope
    model_id: str
    bundle_sha256: str
    classification: str
    source_id: str
    kind: str
    values: Sequence[float]
    schema: str = STATE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != STATE_SCHEMA:
            raise JinContractError(f"state.schema must be {STATE_SCHEMA!r}")
        _require_non_empty(self.model_id, "state.model_id")
        _require_sha256(self.bundle_sha256, "state.bundle_sha256")
        if self.classification not in _CLASSIFICATIONS:
            raise JinContractError(f"invalid state.classification: {self.classification!r}")
        _require_non_empty(self.source_id, "state.source_id")
        if self.kind not in _STATE_KINDS:
            raise JinContractError(f"invalid state.kind: {self.kind!r}")
        object.__setattr__(self, "values", tuple(_require_finite_vector(self.values, "state.values")))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "scope": self.scope.to_dict(),
            "model_id": self.model_id,
            "bundle_sha256": self.bundle_sha256,
            "classification": self.classification,
            "source_id": self.source_id,
            "kind": self.kind,
            "values": list(self.values),
        }


@dataclass(frozen=True)
class RankedCandidate:
    id: str
    distance_to_goal: float
    predicted_state: LatentState

    def __post_init__(self) -> None:
        _require_non_empty(self.id, "candidate.id")
        if self.id == ABSTAIN_LABEL:
            raise JinContractError(f"candidate.id cannot use reserved label {ABSTAIN_LABEL!r}")
        if (
            isinstance(self.distance_to_goal, bool)
            or not isinstance(self.distance_to_goal, (int, float))
            or not math.isfinite(float(self.distance_to_goal))
            or float(self.distance_to_goal) < 0.0
        ):
            raise JinContractError("candidate.distance_to_goal must be a finite number >= 0")
        if self.predicted_state.kind != "predicted":
            raise JinContractError("candidate.predicted_state.kind must be 'predicted'")
        object.__setattr__(self, "distance_to_goal", float(self.distance_to_goal))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "distance_to_goal": self.distance_to_goal,
            "predicted_state": self.predicted_state.to_dict(),
        }


@dataclass(frozen=True)
class Ranking:
    scope: Scope
    model_id: str
    bundle_sha256: str
    classification: str
    candidates: Sequence[RankedCandidate]
    score_semantics: str = SCORE_SEMANTICS
    horizon: int = 1
    schema: str = RANKING_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RANKING_SCHEMA:
            raise JinContractError(f"ranking.schema must be {RANKING_SCHEMA!r}")
        _require_non_empty(self.model_id, "ranking.model_id")
        _require_sha256(self.bundle_sha256, "ranking.bundle_sha256")
        if self.classification not in _CLASSIFICATIONS:
            raise JinContractError(f"invalid ranking.classification: {self.classification!r}")
        if self.score_semantics != SCORE_SEMANTICS:
            raise JinContractError(f"ranking.score_semantics must be {SCORE_SEMANTICS!r}")
        if isinstance(self.horizon, bool) or self.horizon != 1:
            raise JinContractError("ranking.horizon must be 1")
        if not (1 <= len(self.candidates) <= MAX_CANDIDATES):
            raise JinContractError(f"ranking.candidates length must be in 1..={MAX_CANDIDATES}")
        seen = set()
        for c in self.candidates:
            if c.id in seen:
                raise JinContractError(f"duplicate candidate id: {c.id!r}")
            seen.add(c.id)
            if (
                c.predicted_state.scope != self.scope
                or c.predicted_state.model_id != self.model_id
                or c.predicted_state.bundle_sha256 != self.bundle_sha256
                or c.predicted_state.classification != self.classification
            ):
                raise JinContractError(f"candidate {c.id!r} predicted_state metadata mismatches ranking")
        object.__setattr__(self, "candidates", tuple(self.candidates))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "scope": self.scope.to_dict(),
            "model_id": self.model_id,
            "bundle_sha256": self.bundle_sha256,
            "classification": self.classification,
            "score_semantics": self.score_semantics,
            "horizon": self.horizon,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass(frozen=True)
class EnsoAdvice:
    scope: Scope
    model_id: str
    bundle_sha256: str
    classification: str
    data_policy: DataPolicy
    features: Sequence[float]
    schema: str = ENSO_ADVICE_SCHEMA
    feature_schema: str = LATENT_FEATURE_SCHEMA
    calibration_status: str = "uncalibrated"
    route_override: bool = False

    def __post_init__(self) -> None:
        if self.schema != ENSO_ADVICE_SCHEMA:
            raise JinContractError(f"enso_advice.schema must be {ENSO_ADVICE_SCHEMA!r}")
        if self.feature_schema != LATENT_FEATURE_SCHEMA:
            raise JinContractError(f"enso_advice.feature_schema must be {LATENT_FEATURE_SCHEMA!r}")
        if self.calibration_status != "uncalibrated":
            raise JinContractError("enso_advice.calibration_status must be 'uncalibrated'")
        if self.route_override is not False:
            raise JinContractError("enso_advice.route_override must be False")
        self.data_policy.validate_access(self.scope)
        object.__setattr__(self, "features", tuple(_require_finite_vector(self.features, "features")))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "scope": self.scope.to_dict(),
            "model_id": self.model_id,
            "bundle_sha256": self.bundle_sha256,
            "classification": self.classification,
            "data_policy": self.data_policy.to_dict(),
            "feature_schema": self.feature_schema,
            "features": list(self.features),
            "calibration_status": self.calibration_status,
            "route_override": self.route_override,
        }


@dataclass(frozen=True)
class ZenEvidence:
    scope: Scope
    bundle_sha256: str
    classification: str
    data_policy: DataPolicy
    candidates: Sequence[Dict[str, Any]]
    schema: str = ZEN_EVIDENCE_SCHEMA
    evidence_kind: str = "unverified_prediction"
    score_semantics: str = SCORE_SEMANTICS
    execution_verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "scope": self.scope.to_dict(),
            "bundle_sha256": self.bundle_sha256,
            "classification": self.classification,
            "data_policy": self.data_policy.to_dict(),
            "evidence_kind": self.evidence_kind,
            "score_semantics": self.score_semantics,
            "execution_verified": self.execution_verified,
            "candidates": list(self.candidates),
        }

    def to_json(self, max_bytes: int = MAX_EVIDENCE_BYTES) -> str:
        return _bounded_json_bytes(self.to_dict(), max_bytes).decode("utf-8")


def build_enso_advice(
    state: LatentState,
    data_policy: DataPolicy,
    authenticated_scope: Scope,
) -> EnsoAdvice:
    """Build an uncalibrated hanzo.jin.enso_advice.v1 payload."""
    if state.scope != authenticated_scope:
        raise JinContractError("state.scope does not match authenticated_scope")
    data_policy.validate_access(authenticated_scope)
    return EnsoAdvice(
        scope=authenticated_scope,
        model_id=state.model_id,
        bundle_sha256=state.bundle_sha256,
        classification=state.classification,
        data_policy=data_policy,
        features=state.values,
    )


def build_kai_decision_request(
    ranking: Ranking,
    descriptions: Mapping[str, str],
    context: str,
    data_policy: DataPolicy,
    authenticated_scope: Scope,
    model: str = "kai",
) -> Dict[str, Any]:
    """Build a schema-conforming POST /v1/decisions request for Kai."""
    if ranking.scope != authenticated_scope:
        raise JinContractError("ranking.scope does not match authenticated_scope")
    data_policy.validate_access(authenticated_scope)
    _require_non_empty(model, "model", 128)
    _require_non_empty(context, "context", MAX_CONTEXT_BYTES)
    if len(descriptions) != len(ranking.candidates):
        raise JinContractError("descriptions must match ranked candidates exactly")

    criteria: Dict[str, str] = {}
    predictions: List[Dict[str, Any]] = []
    for candidate in ranking.candidates:
        if candidate.id not in descriptions:
            raise JinContractError(f"missing description for candidate {candidate.id!r}")
        desc = _require_non_empty(
            descriptions[candidate.id], f"descriptions[{candidate.id!r}]", MAX_DESCRIPTION_BYTES
        )
        criteria[candidate.id] = desc
        predictions.append(
            {
                "candidate_id": candidate.id,
                "predicted_latent_distance": candidate.distance_to_goal,
                "evidence_kind": "prediction",
            }
        )

    criteria[ABSTAIN_LABEL] = "Insufficient verified evidence to prefer a candidate"

    payload: Dict[str, Any] = {
        "model": model,
        "state": {
            "context": context,
            "scope": authenticated_scope.to_dict(),
            "jin": {
                "bundle_sha256": ranking.bundle_sha256,
                "classification": ranking.classification,
                "data_policy": data_policy.to_dict(),
                "score_semantics": ranking.score_semantics,
                "candidate_predictions": predictions,
                "execution_verified": False,
            },
        },
        "questions": {
            "candidate": {
                "type": "choice",
                "instructions": KAI_INSTRUCTIONS,
                "criteria": criteria,
            }
        },
    }
    _bounded_json_bytes(payload, MAX_EVIDENCE_BYTES)
    return payload


def build_zen_evidence(
    ranking: Ranking,
    data_policy: DataPolicy,
    authenticated_scope: Scope,
    max_bytes: int = MAX_EVIDENCE_BYTES,
) -> ZenEvidence:
    """Build bounded untrusted prediction evidence for a Zen retrieval/tool envelope."""
    if ranking.scope != authenticated_scope:
        raise JinContractError("ranking.scope does not match authenticated_scope")
    data_policy.validate_access(authenticated_scope)
    candidates = [
        {
            "candidate_id": c.id,
            "predicted_latent_distance": c.distance_to_goal,
        }
        for c in ranking.candidates
    ]
    evidence = ZenEvidence(
        scope=authenticated_scope,
        bundle_sha256=ranking.bundle_sha256,
        classification=ranking.classification,
        data_policy=data_policy,
        candidates=candidates,
    )
    _bounded_json_bytes(evidence.to_dict(), max_bytes)
    return evidence
