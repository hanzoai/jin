#!/usr/bin/env bash
# Hanzo Jin candidate ranking evidence -> Kai /v1/decisions example.
# Usage:
#   ./examples/curl/jin_kai_decision.sh --dry-run   # print schema-conforming JSON offline
#   HANZO_API_KEY=... ./examples/curl/jin_kai_decision.sh
#   KAI_MODEL="typesafe/jev-1.13" HANZO_API_KEY=... ./examples/curl/jin_kai_decision.sh

set -euo pipefail

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
  shift
fi

MODEL="${KAI_MODEL:-kai}"
BASE_URL="${HANZO_BASE_URL:-https://api.hanzo.ai}"
BASE_URL="${BASE_URL%/}"

PAYLOAD=$(cat <<JSON
{
  "model": "${MODEL}",
  "state": {
    "context": "Primary inference pool p99 latency reached 1800ms after a burst in traffic; health checks remain green.",
    "scope": {
      "org_id": "hanzo-demo",
      "project_id": "routing-eval"
    },
    "jin": {
      "bundle_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "classification": "qualified",
      "data_policy": {
        "classification": "public",
        "scope": null
      },
      "score_semantics": "latent_rmse_uncalibrated",
      "candidate_predictions": [
        {
          "candidate_id": "retry_with_backoff",
          "predicted_latent_distance": 0.18,
          "evidence_kind": "prediction"
        },
        {
          "candidate_id": "failover_region",
          "predicted_latent_distance": 0.41,
          "evidence_kind": "prediction"
        }
      ],
      "execution_verified": false
    }
  },
  "questions": {
    "candidate": {
      "type": "choice",
      "instructions": "Evaluate the candidate descriptions and task evidence. Jin distances are uncalibrated predictions, not probabilities or proof of reachability. Choose abstention if evidence is insufficient. This decision does not authorize execution.",
      "criteria": {
        "retry_with_backoff": "Retry idempotent request with exponential backoff",
        "failover_region": "Route traffic to secondary region after health verification",
        "__jin_abstain__": "Insufficient verified evidence to prefer a candidate"
      }
    }
  }
}
JSON
)

if [ "$DRY_RUN" -eq 1 ]; then
  printf '%s\n' "$PAYLOAD"
  exit 0
fi

API_KEY="${HANZO_API_KEY:-${1:-}}"
if [ -z "$API_KEY" ]; then
  echo "Error: HANZO_API_KEY is required (or pass --dry-run for offline payload inspection)" >&2
  exit 1
fi

curl -sS --fail-with-body -X POST "${BASE_URL}/v1/decisions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD" | jq .
