#!/usr/bin/env python3
"""End-to-end Hanzo Jin public contract workflow (offline by default, optional --live)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Allow running directly from the repository without installing the wheel first.
REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_PATH = REPO_ROOT / "sdk" / "python"
if str(SDK_PATH) not in sys.path:
    sys.path.insert(0, str(SDK_PATH))

from hanzo_jin_sdk import (  # noqa: E402
    DataPolicy,
    HanzoJinClient,
    LatentState,
    RankedCandidate,
    Ranking,
    Scope,
    build_enso_advice,
    build_kai_decision_request,
    build_zen_evidence,
)

SAMPLE_DIGEST = "a" * 64


def build_sample_payloads(kai_model: str = "kai"):
    scope = Scope(org_id="hanzo-demo", project_id="routing-eval")
    policy = DataPolicy(classification="public", scope=None)

    observed_state = LatentState(
        scope=scope,
        model_id="jin-latent-v1",
        bundle_sha256=SAMPLE_DIGEST,
        classification="qualified",
        source_id="obs-001",
        kind="observed",
        values=[0.12, -0.34, 0.56, 0.78],
    )

    ranking = Ranking(
        scope=scope,
        model_id="jin-latent-v1",
        bundle_sha256=SAMPLE_DIGEST,
        classification="qualified",
        candidates=[
            RankedCandidate(
                id="retry_with_backoff",
                distance_to_goal=0.18,
                predicted_state=LatentState(
                    scope=scope,
                    model_id="jin-latent-v1",
                    bundle_sha256=SAMPLE_DIGEST,
                    classification="qualified",
                    source_id="pred-retry_with_backoff",
                    kind="predicted",
                    values=[0.14, -0.31, 0.55, 0.79],
                ),
            ),
            RankedCandidate(
                id="failover_region",
                distance_to_goal=0.41,
                predicted_state=LatentState(
                    scope=scope,
                    model_id="jin-latent-v1",
                    bundle_sha256=SAMPLE_DIGEST,
                    classification="qualified",
                    source_id="pred-failover_region",
                    kind="predicted",
                    values=[0.22, -0.19, 0.42, 0.65],
                ),
            ),
        ],
    )

    descriptions = {
        "retry_with_backoff": "Retry idempotent request with exponential backoff",
        "failover_region": "Route traffic to secondary region after health verification",
    }
    context = (
        "Primary inference pool p99 latency reached 1800ms after a burst in traffic; "
        "health checks remain green."
    )

    enso_advice = build_enso_advice(observed_state, policy, scope)
    kai_request = build_kai_decision_request(
        ranking=ranking,
        descriptions=descriptions,
        context=context,
        data_policy=policy,
        authenticated_scope=scope,
        model=kai_model,
    )
    zen_evidence = build_zen_evidence(ranking, policy, scope)
    return observed_state, ranking, enso_advice, kai_request, zen_evidence


def main() -> int:
    parser = argparse.ArgumentParser(description="Hanzo Jin public wire contract workflow")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send the Kai decision and Zen synthesis requests to api.hanzo.ai (requires HANZO_API_KEY).",
    )
    args = parser.parse_args()

    kai_model = os.environ.get("KAI_MODEL", "kai")
    zen_model = os.environ.get("ZEN_MODEL", "zen")
    observed_state, ranking, enso_advice, kai_request, zen_evidence = build_sample_payloads(kai_model)

    summary = {
        "state": observed_state.to_dict(),
        "ranking": ranking.to_dict(),
        "enso_advice": enso_advice.to_dict(),
        "kai_request": kai_request,
        "zen_evidence": zen_evidence.to_dict(),
    }

    if not args.live:
        print(json.dumps(summary, indent=2))
        return 0

    client = HanzoJinClient()
    kai_response = client.decide_with_kai(kai_request)
    zen_response = client.chat_with_zen(
        evidence=zen_evidence,
        user_prompt="Summarize the operational trade-offs between the candidate actions without assuming any prediction is verified.",
        model=zen_model,
    )
    print(
        json.dumps(
            {
                "kai_response": kai_response,
                "zen_response": zen_response,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
