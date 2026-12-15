"""Offline unit tests for hanzo_jin_sdk contracts and builders."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hanzo_jin_sdk import (
    ABSTAIN_LABEL,
    ENSO_ADVICE_SCHEMA,
    MAX_EVIDENCE_BYTES,
    RANKING_SCHEMA,
    SCORE_SEMANTICS,
    STATE_SCHEMA,
    ZEN_EVIDENCE_SCHEMA,
    DataPolicy,
    HanzoJinClient,
    JinContractError,
    LatentState,
    RankedCandidate,
    Ranking,
    Scope,
    build_enso_advice,
    build_kai_decision_request,
    build_zen_evidence,
)

DIGEST = "a" * 64


def sample_fixture():
    scope = Scope(org_id="hanzo-demo", project_id="routing-eval")
    policy = DataPolicy(classification="public", scope=None)
    observed = LatentState(
        scope=scope,
        model_id="jin-latent-v1",
        bundle_sha256=DIGEST,
        classification="qualified",
        source_id="obs-001",
        kind="observed",
        values=[0.12, -0.34, 0.56, 0.78],
    )
    cand_a = RankedCandidate(
        id="retry_with_backoff",
        distance_to_goal=0.18,
        predicted_state=LatentState(
            scope=scope,
            model_id="jin-latent-v1",
            bundle_sha256=DIGEST,
            classification="qualified",
            source_id="pred-retry_with_backoff",
            kind="predicted",
            values=[0.14, -0.31, 0.55, 0.79],
        ),
    )
    cand_b = RankedCandidate(
        id="failover_region",
        distance_to_goal=0.41,
        predicted_state=LatentState(
            scope=scope,
            model_id="jin-latent-v1",
            bundle_sha256=DIGEST,
            classification="qualified",
            source_id="pred-failover_region",
            kind="predicted",
            values=[0.22, -0.19, 0.42, 0.65],
        ),
    )
    ranking = Ranking(
        scope=scope,
        model_id="jin-latent-v1",
        bundle_sha256=DIGEST,
        classification="qualified",
        candidates=[cand_a, cand_b],
    )
    descriptions = {
        "retry_with_backoff": "Retry idempotent request with exponential backoff",
        "failover_region": "Route traffic to secondary region after health verification",
    }
    return scope, policy, observed, ranking, descriptions


class TestJinSdkContracts(unittest.TestCase):
    def test_state_and_ranking_serialization(self) -> None:
        scope, _, observed, ranking, _ = sample_fixture()
        self.assertEqual(observed.to_dict()["schema"], STATE_SCHEMA)
        self.assertEqual(ranking.to_dict()["schema"], RANKING_SCHEMA)
        self.assertEqual(ranking.to_dict()["score_semantics"], SCORE_SEMANTICS)
        self.assertEqual(ranking.to_dict()["horizon"], 1)
        self.assertEqual(ranking.to_dict()["scope"], scope.to_dict())

    def test_enso_advice_invariants(self) -> None:
        scope, policy, observed, _, _ = sample_fixture()
        advice = build_enso_advice(observed, policy, scope).to_dict()
        self.assertEqual(advice["schema"], ENSO_ADVICE_SCHEMA)
        self.assertEqual(advice["calibration_status"], "uncalibrated")
        self.assertIs(advice["route_override"], False)
        self.assertEqual(advice["feature_schema"], "hanzo.jin.latent.v1")

    def test_kai_decision_request_includes_abstain_and_unverified_flag(self) -> None:
        scope, policy, _, ranking, descriptions = sample_fixture()
        req = build_kai_decision_request(
            ranking=ranking,
            descriptions=descriptions,
            context="Upstream latency spiked to p99=1800ms on primary pool.",
            data_policy=policy,
            authenticated_scope=scope,
        )
        self.assertEqual(req["model"], "kai")
        self.assertIs(req["state"]["jin"]["execution_verified"], False)
        self.assertEqual(req["state"]["jin"]["score_semantics"], SCORE_SEMANTICS)
        criteria = req["questions"]["candidate"]["criteria"]
        self.assertIn(ABSTAIN_LABEL, criteria)
        self.assertIn("retry_with_backoff", criteria)
        self.assertIn("failover_region", criteria)

    def test_zen_evidence_is_untrusted_and_bounded(self) -> None:
        scope, policy, _, ranking, _ = sample_fixture()
        ev = build_zen_evidence(ranking, policy, scope)
        raw = ev.to_json()
        self.assertLessEqual(len(raw.encode("utf-8")), MAX_EVIDENCE_BYTES)
        parsed = json.loads(raw)
        self.assertEqual(parsed["schema"], ZEN_EVIDENCE_SCHEMA)
        self.assertEqual(parsed["evidence_kind"], "unverified_prediction")
        self.assertIs(parsed["execution_verified"], False)

    def test_rejects_reserved_abstain_candidate_id(self) -> None:
        scope, _, _, ranking, _ = sample_fixture()
        with self.assertRaises(JinContractError):
            RankedCandidate(
                id=ABSTAIN_LABEL,
                distance_to_goal=0.1,
                predicted_state=ranking.candidates[0].predicted_state,
            )

    def test_rejects_cross_tenant_private_policy(self) -> None:
        scope, _, observed, _, _ = sample_fixture()
        other = Scope(org_id="other-org", project_id="other-proj")
        private_policy = DataPolicy(classification="private", scope=other)
        with self.assertRaises(JinContractError):
            build_enso_advice(observed, private_policy, scope)

    def test_rejects_nonfinite_and_oversized_evidence(self) -> None:
        scope, policy, _, ranking, _ = sample_fixture()
        with self.assertRaises(JinContractError):
            LatentState(
                scope=scope,
                model_id="jin-latent-v1",
                bundle_sha256=DIGEST,
                classification="qualified",
                source_id="bad",
                kind="observed",
                values=[float("nan")],
            )
        with self.assertRaises(JinContractError):
            build_zen_evidence(ranking, policy, scope, max_bytes=32)

    def test_client_requires_api_key_for_live_calls(self) -> None:
        client = HanzoJinClient(api_key="")
        with self.assertRaises(ValueError):
            client.decide_with_kai({"model": "kai"})


if __name__ == "__main__":
    unittest.main()
