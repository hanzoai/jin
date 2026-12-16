#!/usr/bin/env bash
# Offline validation suite for Hanzo Jin public wire schemas, SDKs, and examples.
# Requires no API key and no network calls during test execution.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"

PASS=0
FAIL=0

run_check() {
  local label="$1"
  shift
  local out
  if out=$("$@" 2>&1); then
    PASS=$((PASS + 1))
    printf '[pass] %s\n' "$label"
  else
    FAIL=$((FAIL + 1))
    printf '[FAIL] %s\n' "$label" >&2
    printf '%s\n' "$out" | sed 's/^/    /' >&2
  fi
}

echo "=== 1. Repository hygiene ==="
run_check "public OSS boundary check" python3 - <<'PY'
from pathlib import Path
import sys

root = Path(".")
forbidden = [
    root / "ARCHIVED.md",
    root / "src",
    root / "crates",
]
present = [str(p) for p in forbidden if p.exists()]
if present:
    sys.exit(f"Forbidden paths present in public repo: {present}")

required = [
    "README.md",
    "MODEL_CARD.md",
    "LLM.md",
    "LICENSE",
    "hanzo.yml",
    "test.sh",
    "receipts/2026-12-15-open-science-jin-ablation.json",
    "schemas/jin-state.v1.schema.json",
    "schemas/jin-ranking.v1.schema.json",
    "schemas/jin-enso-advice.v1.schema.json",
    "schemas/jin-kai-decision-request.v1.schema.json",
    "schemas/jin-zen-evidence.v1.schema.json",
    "schemas/hanzo.jin.action_proposal.v1.schema.json",
    "schemas/hanzo.sekai.plan.v1.schema.json",
]
missing = [p for p in required if not (root / p).is_file()]
if missing:
    sys.exit(f"Missing required files: {missing}")

broken = [str(p) for p in root.rglob("*") if p.is_symlink() and not p.exists()]
if broken:
    sys.exit(f"Broken symlinks found: {broken}")
PY

echo "=== 2. JSON Schema structural & cross-language payload validation ==="
run_check "JSON Schemas valid Draft 2020-12" python3 - <<'PY'
import json
from pathlib import Path
import re
import sys

schema_dir = Path("schemas")
expected_files = [
    "jin-state.v1.schema.json",
    "jin-ranking.v1.schema.json",
    "jin-enso-advice.v1.schema.json",
    "jin-kai-decision-request.v1.schema.json",
    "jin-zen-evidence.v1.schema.json",
    "hanzo.jin.action_proposal.v1.schema.json",
    "hanzo.sekai.plan.v1.schema.json",
]
for name in expected_files:
    path = schema_dir / name
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc.get("$schema") == "https://json-schema.org/draft/2020-12/schema", f"{name}: bad $schema"
    assert doc.get("$id", "").startswith("https://schemas.hanzo.ai/jin/"), f"{name}: bad $id"
    assert doc.get("type") == "object", f"{name}: root must be object"
    assert doc.get("additionalProperties") is False, f"{name}: root must set additionalProperties=false"
    assert isinstance(doc.get("required"), list) and doc["required"], f"{name}: missing required"
PY

run_check "action_proposal.v1 & sekai.plan.v1 contract validation tests" python3 - <<'PY'
import json
import math
from pathlib import Path
import re

SHA256 = re.compile(r"^[0-9a-f]{64}$")
DIGEST = "a" * 64

action_schema = json.loads(Path("schemas/hanzo.jin.action_proposal.v1.schema.json").read_text(encoding="utf-8"))
sekai_schema = json.loads(Path("schemas/hanzo.sekai.plan.v1.schema.json").read_text(encoding="utf-8"))

assert action_schema["properties"]["schema"]["const"] == "hanzo.jin.action_proposal.v1"
assert action_schema["properties"]["execution_verified"]["const"] is False
assert set(action_schema["required"]) >= {
    "schema", "model_id", "bundle_sha256", "scope",
    "data_policy", "score_semantics", "execution_verified", "proposals",
}

assert sekai_schema["properties"]["schema"]["const"] == "hanzo.sekai.plan.v1"
assert sekai_schema["properties"]["model_id"]["const"] == "sekai-1"
assert sekai_schema["properties"]["dynamics_model_id"]["const"] == "jin-2"
assert sekai_schema["properties"]["score_semantics"]["const"] == "latent_rmse_uncalibrated"
assert sekai_schema["properties"]["execution_verified"]["const"] is False
assert sekai_schema["properties"]["route_override"]["const"] is False
assert set(sekai_schema["required"]) >= {
    "schema", "model_id", "dynamics_model_id", "scope", "outcome",
    "horizon_hops", "waypoints", "top_k_actions", "total_free_energy",
    "pragmatic_cost", "epistemic_value", "score_semantics",
    "execution_verified", "route_override",
}

def check_scope(obj):
    assert isinstance(obj, dict) and set(obj.keys()) == {"org_id", "project_id"}
    assert all(isinstance(v, str) and 1 <= len(v.strip()) <= 256 for v in obj.values())

def check_data_policy(obj):
    assert isinstance(obj, dict) and set(obj.keys()) == {"classification", "scope"}
    assert obj["classification"] in {"synthetic", "public", "private"}
    if obj["classification"] == "private":
        check_scope(obj["scope"])
    elif obj["scope"] is not None:
        check_scope(obj["scope"])

def validate_action_proposal(obj):
    allowed = set(action_schema["properties"].keys())
    required = set(action_schema["required"])
    assert isinstance(obj, dict)
    assert required <= set(obj.keys()) <= allowed
    assert obj["schema"] == "hanzo.jin.action_proposal.v1"
    assert isinstance(obj["model_id"], str) and 1 <= len(obj["model_id"]) <= 256
    assert isinstance(obj["bundle_sha256"], str) and SHA256.match(obj["bundle_sha256"])
    check_scope(obj["scope"])
    check_data_policy(obj["data_policy"])
    assert obj["score_semantics"] in {"latent_action_logit_uncalibrated", "latent_rmse_uncalibrated"}
    assert obj["execution_verified"] is False
    if "classification" in obj:
        assert obj["classification"] in {"development", "qualified"}
    if "top_k" in obj:
        assert isinstance(obj["top_k"], int) and not isinstance(obj["top_k"], bool) and 1 <= obj["top_k"] <= 64
    props = obj["proposals"]
    assert isinstance(props, list) and 1 <= len(props) <= 64
    item_allowed = set(action_schema["$defs"]["proposed_action"]["properties"].keys())
    for item in props:
        assert isinstance(item, dict) and {"action_id", "score", "rank"} <= set(item.keys()) <= item_allowed
        assert isinstance(item["action_id"], str) and 1 <= len(item["action_id"]) <= 256
        assert item["action_id"] != "__jin_abstain__"
        assert not isinstance(item["score"], bool) and isinstance(item["score"], (int, float)) and math.isfinite(item["score"])
        assert isinstance(item["rank"], int) and not isinstance(item["rank"], bool) and 1 <= item["rank"] <= 64

def validate_sekai_plan(obj):
    allowed = set(sekai_schema["properties"].keys())
    required = set(sekai_schema["required"])
    assert isinstance(obj, dict)
    assert required <= set(obj.keys()) <= allowed
    assert obj["schema"] == "hanzo.sekai.plan.v1"
    assert obj["model_id"] == "sekai-1"
    assert obj["dynamics_model_id"] == "jin-2"
    check_scope(obj["scope"])
    if "data_policy" in obj:
        check_data_policy(obj["data_policy"])
    if "bundle_sha256" in obj:
        assert isinstance(obj["bundle_sha256"], str) and SHA256.match(obj["bundle_sha256"])
    assert obj["outcome"] in {"plan", "abstain"}
    assert isinstance(obj["horizon_hops"], int) and not isinstance(obj["horizon_hops"], bool) and 0 <= obj["horizon_hops"] <= 64
    assert isinstance(obj["waypoints"], list) and len(obj["waypoints"]) <= 65
    assert isinstance(obj["top_k_actions"], list) and len(obj["top_k_actions"]) <= 64
    assert not isinstance(obj["total_free_energy"], bool) and isinstance(obj["total_free_energy"], (int, float)) and math.isfinite(obj["total_free_energy"])
    assert not isinstance(obj["pragmatic_cost"], bool) and isinstance(obj["pragmatic_cost"], (int, float)) and math.isfinite(obj["pragmatic_cost"]) and obj["pragmatic_cost"] >= 0
    assert not isinstance(obj["epistemic_value"], bool) and isinstance(obj["epistemic_value"], (int, float)) and math.isfinite(obj["epistemic_value"])
    assert obj["score_semantics"] == "latent_rmse_uncalibrated"
    assert obj["execution_verified"] is False
    assert obj["route_override"] is False
    if obj["outcome"] == "plan":
        assert obj["horizon_hops"] >= 1
        assert len(obj["waypoints"]) >= 1
        assert len(obj["top_k_actions"]) >= 1
    else:
        assert obj["horizon_hops"] == 0
        assert len(obj["waypoints"]) == 0
        assert len(obj["top_k_actions"]) == 0
    wp_allowed = set(sekai_schema["$defs"]["waypoint"]["properties"].keys())
    for wp in obj["waypoints"]:
        assert isinstance(wp, dict) and {"hop", "node_id", "distance_to_goal"} <= set(wp.keys()) <= wp_allowed
        assert isinstance(wp["hop"], int) and not isinstance(wp["hop"], bool) and 0 <= wp["hop"] <= 64
        assert isinstance(wp["node_id"], str) and 1 <= len(wp["node_id"]) <= 256
        assert not isinstance(wp["distance_to_goal"], bool) and isinstance(wp["distance_to_goal"], (int, float)) and wp["distance_to_goal"] >= 0
    act_allowed = set(sekai_schema["$defs"]["planned_action"]["properties"].keys())
    for act in obj["top_k_actions"]:
        assert isinstance(act, dict) and {"action_id", "rank", "expected_free_energy"} <= set(act.keys()) <= act_allowed
        assert isinstance(act["action_id"], str) and 1 <= len(act["action_id"]) <= 256 and act["action_id"] != "__jin_abstain__"
        assert isinstance(act["rank"], int) and not isinstance(act["rank"], bool) and 1 <= act["rank"] <= 64
        assert not isinstance(act["expected_free_energy"], bool) and isinstance(act["expected_free_energy"], (int, float)) and math.isfinite(act["expected_free_energy"])

valid_proposal = {
    "schema": "hanzo.jin.action_proposal.v1",
    "model_id": "jin-open-opt-resmlp-d32-enso16",
    "bundle_sha256": DIGEST,
    "scope": {"org_id": "hanzo-demo", "project_id": "routing-eval"},
    "data_policy": {"classification": "public", "scope": None},
    "score_semantics": "latent_action_logit_uncalibrated",
    "execution_verified": False,
    "proposals": [
        {"action_id": "run_unit_tests", "score": 2.41, "rank": 1},
        {"action_id": "inspect_diff", "score": 1.18, "rank": 2},
    ],
}
validate_action_proposal(valid_proposal)

valid_plan = {
    "schema": "hanzo.sekai.plan.v1",
    "model_id": "sekai-1",
    "dynamics_model_id": "jin-2",
    "scope": {"org_id": "hanzo-demo", "project_id": "short-hops-eval"},
    "outcome": "plan",
    "horizon_hops": 5,
    "waypoints": [
        {"hop": 1, "node_id": "state_inspect", "distance_to_goal": 0.42},
        {"hop": 5, "node_id": "state_verified", "distance_to_goal": 0.08},
    ],
    "top_k_actions": [
        {"action_id": "inspect_test_failure", "rank": 1, "expected_free_energy": 0.31},
    ],
    "total_free_energy": 0.31,
    "pragmatic_cost": 0.42,
    "epistemic_value": 0.11,
    "score_semantics": "latent_rmse_uncalibrated",
    "execution_verified": False,
    "route_override": False,
}
validate_sekai_plan(valid_plan)

valid_abstain = {
    "schema": "hanzo.sekai.plan.v1",
    "model_id": "sekai-1",
    "dynamics_model_id": "jin-2",
    "scope": {"org_id": "hanzo-demo", "project_id": "short-hops-eval"},
    "outcome": "abstain",
    "abstain_reason": "unreachable_goal_outside_short_hops_graph",
    "horizon_hops": 0,
    "waypoints": [],
    "top_k_actions": [],
    "total_free_energy": 0.0,
    "pragmatic_cost": 0.0,
    "epistemic_value": 0.0,
    "score_semantics": "latent_rmse_uncalibrated",
    "execution_verified": False,
    "route_override": False,
}
validate_sekai_plan(valid_abstain)

# Negative invariant tests (fail-closed)
def must_fail(fn, payload, label):
    try:
        fn(payload)
    except AssertionError:
        return
    raise SystemExit(f"Expected validation failure for {label}")

must_fail(validate_action_proposal, {**valid_proposal, "execution_verified": True}, "action_proposal execution_verified=True")
must_fail(validate_action_proposal, {**valid_proposal, "proposals": [{"action_id": "__jin_abstain__", "score": 1.0, "rank": 1}]}, "action_proposal reserved abstain id")
must_fail(validate_action_proposal, {**valid_proposal, "data_policy": {"classification": "private", "scope": None}}, "action_proposal private null scope")
must_fail(validate_action_proposal, {**valid_proposal, "unexpected": 1}, "action_proposal unknown field")

must_fail(validate_sekai_plan, {**valid_plan, "execution_verified": True}, "sekai_plan execution_verified=True")
must_fail(validate_sekai_plan, {**valid_plan, "route_override": True}, "sekai_plan route_override=True")
must_fail(validate_sekai_plan, {**valid_plan, "horizon_hops": 0}, "sekai_plan plan with 0 hops")
must_fail(validate_sekai_plan, {**valid_abstain, "horizon_hops": 2}, "sekai_plan abstain with >0 hops")
must_fail(validate_sekai_plan, {**valid_plan, "dynamics_model_id": "other"}, "sekai_plan wrong dynamics_model_id")

# If jsonschema is installed, also validate directly against the JSON Schema Draft 2020-12 documents
try:
    from jsonschema import Draft202012Validator, ValidationError
    v_act = Draft202012Validator(action_schema)
    v_sek = Draft202012Validator(sekai_schema)
    v_act.validate(valid_proposal)
    v_sek.validate(valid_plan)
    v_sek.validate(valid_abstain)
    for bad, v in [
        ({**valid_proposal, "execution_verified": True}, v_act),
        ({**valid_plan, "route_override": True}, v_sek),
        ({**valid_abstain, "horizon_hops": 1}, v_sek),
    ]:
        try:
            v.validate(bad)
            raise SystemExit("Draft202012Validator unexpectedly accepted invalid payload")
        except ValidationError:
            pass
except ImportError:
    pass

# Validate Open Science receipt hygiene & integrity
receipt_path = Path("receipts/2026-12-15-open-science-jin-ablation.json")
receipt_text = receipt_path.read_text(encoding="utf-8")
receipt = json.loads(receipt_text)
assert receipt["qualification"] == "not_qualified"
assert receipt["epistemic_status"] == "measured"
assert receipt["license_hygiene"]["all_datasets_and_checkpoints_permissive"] is True
assert receipt["license_hygiene"]["private_hostnames_or_lan_ips_logged"] is False
assert receipt["license_hygiene"]["secrets_or_private_user_text_logged"] is False
assert receipt["track1_jin2_open_dataset_swe_smith"]["dataset"]["source_license"] == "MIT"
assert receipt["track1_jin2_open_dataset_swe_smith"]["dataset"]["transitions_total"] == 18000
assert receipt["track2_batch_b_lewm_and_sadl_pusht"]["b2a_temporal_causal_bn_proof"]["temporal_causal_bn_ON_pr8"]["strictly_causal"] is True
PY

echo "=== 3. Python SDK & example ==="
run_check "python py_compile" python3 -m py_compile \
  sdk/python/hanzo_jin_sdk/__init__.py \
  sdk/python/hanzo_jin_sdk/contracts.py \
  sdk/python/hanzo_jin_sdk/client.py \
  sdk/python/tests/test_sdk.py \
  examples/python/jin_workflow.py
run_check "python SDK unit tests" python3 -m unittest discover -s sdk/python/tests -p 'test_*.py' -v
run_check "python example offline run + schema verification" python3 - <<'PY'
import json
import math
import re
import subprocess
import sys

SHA256 = re.compile(r"^[0-9a-f]{64}$")

def check_scope(obj, ctx):
    assert isinstance(obj, dict) and set(obj.keys()) == {"org_id", "project_id"}, f"{ctx}: bad scope keys"
    assert all(isinstance(v, str) and v.strip() for v in obj.values()), f"{ctx}: empty scope field"

def check_data_policy(obj, ctx):
    assert isinstance(obj, dict) and set(obj.keys()) == {"classification", "scope"}, f"{ctx}: bad policy keys"
    assert obj["classification"] in {"synthetic", "public", "private"}, f"{ctx}: bad policy class"
    if obj["classification"] == "private":
        check_scope(obj["scope"], f"{ctx}.scope")
    elif obj["scope"] is not None:
        check_scope(obj["scope"], f"{ctx}.scope")

def check_state(obj, expected_kind=None, ctx="state"):
    keys = {"schema", "scope", "model_id", "bundle_sha256", "classification", "source_id", "kind", "values"}
    assert isinstance(obj, dict) and set(obj.keys()) == keys, f"{ctx}: bad keys {set(obj.keys())}"
    assert obj["schema"] == "hanzo.jin.state.v1"
    check_scope(obj["scope"], f"{ctx}.scope")
    assert SHA256.match(obj["bundle_sha256"])
    assert obj["classification"] in {"development", "qualified"}
    assert obj["kind"] in {"observed", "predicted"}
    if expected_kind:
        assert obj["kind"] == expected_kind
    vals = obj["values"]
    assert isinstance(vals, list) and 1 <= len(vals) <= 4096
    assert all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in vals)

def check_ranking(obj):
    keys = {"schema", "scope", "model_id", "bundle_sha256", "classification", "score_semantics", "horizon", "candidates"}
    assert set(obj.keys()) == keys
    assert obj["schema"] == "hanzo.jin.ranking.v1"
    check_scope(obj["scope"], "ranking.scope")
    assert SHA256.match(obj["bundle_sha256"])
    assert obj["score_semantics"] == "latent_rmse_uncalibrated"
    assert obj["horizon"] == 1
    assert 1 <= len(obj["candidates"]) <= 64
    for c in obj["candidates"]:
        assert set(c.keys()) == {"id", "distance_to_goal", "predicted_state"}
        assert c["id"] != "__jin_abstain__"
        assert c["distance_to_goal"] >= 0
        check_state(c["predicted_state"], expected_kind="predicted", ctx=f"candidate[{c['id']}]")

def check_enso(obj):
    keys = {
        "schema", "scope", "model_id", "bundle_sha256", "classification",
        "data_policy", "feature_schema", "features", "calibration_status", "route_override",
    }
    assert set(obj.keys()) == keys
    assert obj["schema"] == "hanzo.jin.enso_advice.v1"
    check_scope(obj["scope"], "enso.scope")
    check_data_policy(obj["data_policy"], "enso.data_policy")
    assert obj["feature_schema"] == "hanzo.jin.latent.v1"
    assert obj["calibration_status"] == "uncalibrated"
    assert obj["route_override"] is False

def check_kai(obj):
    assert set(obj.keys()) == {"model", "state", "questions"}
    assert set(obj["state"].keys()) == {"context", "scope", "jin"}
    check_scope(obj["state"]["scope"], "kai.state.scope")
    jin = obj["state"]["jin"]
    assert set(jin.keys()) == {
        "bundle_sha256", "classification", "data_policy",
        "score_semantics", "candidate_predictions", "execution_verified",
    }
    assert SHA256.match(jin["bundle_sha256"])
    check_data_policy(jin["data_policy"], "kai.jin.data_policy")
    assert jin["score_semantics"] == "latent_rmse_uncalibrated"
    assert jin["execution_verified"] is False
    assert len(jin["candidate_predictions"]) >= 1
    for pred in jin["candidate_predictions"]:
        assert set(pred.keys()) == {"candidate_id", "predicted_latent_distance", "evidence_kind"}
        assert pred["evidence_kind"] == "prediction"
        assert pred["candidate_id"] != "__jin_abstain__"
    q = obj["questions"]["candidate"]
    assert q["type"] == "choice"
    assert "__jin_abstain__" in q["criteria"]
    assert len(json.dumps(obj).encode("utf-8")) <= 16384

def check_zen(obj):
    keys = {
        "schema", "scope", "bundle_sha256", "classification", "data_policy",
        "evidence_kind", "score_semantics", "execution_verified", "candidates",
    }
    assert set(obj.keys()) == keys
    assert obj["schema"] == "hanzo.jin.zen_evidence.v1"
    check_scope(obj["scope"], "zen.scope")
    check_data_policy(obj["data_policy"], "zen.data_policy")
    assert obj["evidence_kind"] == "unverified_prediction"
    assert obj["score_semantics"] == "latent_rmse_uncalibrated"
    assert obj["execution_verified"] is False
    assert len(json.dumps(obj).encode("utf-8")) <= 16384

out = subprocess.check_output([sys.executable, "examples/python/jin_workflow.py"], text=True)
bundle = json.loads(out)
check_state(bundle["state"], expected_kind="observed")
check_ranking(bundle["ranking"])
check_enso(bundle["enso_advice"])
check_kai(bundle["kai_request"])
check_zen(bundle["zen_evidence"])
PY

echo "=== 4. Shell / curl example ==="
run_check "curl script syntax (bash -n)" bash -n examples/curl/jin_kai_decision.sh
run_check "curl --dry-run emits valid Kai Jin JSON" bash -c '
  payload=$(bash examples/curl/jin_kai_decision.sh --dry-run)
  python3 -c "
import json, sys
doc = json.loads(sys.argv[1])
assert doc[\"model\"] == \"kai\"
assert doc[\"state\"][\"jin\"][\"score_semantics\"] == \"latent_rmse_uncalibrated\"
assert doc[\"state\"][\"jin\"][\"execution_verified\"] is False
assert \"__jin_abstain__\" in doc[\"questions\"][\"candidate\"][\"criteria\"]
assert len(sys.argv[1].encode(\"utf-8\")) <= 16384
" "$payload"
'

echo "=== 5. TypeScript SDK & example ==="
if command -v tsc >/dev/null 2>&1; then
  run_check "typescript tsc --noEmit (SDK)" tsc --noEmit -p sdk/typescript/tsconfig.json
else
  echo "[skip] tsc not installed"
fi

if command -v node >/dev/null 2>&1; then
  NODE_MAJOR=$(node -p 'Number(process.versions.node.split(".")[0])')
  if [ "$NODE_MAJOR" -ge 22 ]; then
    run_check "typescript SDK unit tests (node --test)" node --test sdk/typescript/test/sdk.test.ts
    run_check "typescript example offline run" bash -c '
      out=$(node examples/typescript/jin_workflow.ts)
      python3 -c "
import json, sys
b = json.loads(sys.argv[1])
assert b[\"enso_advice\"][\"route_override\"] is False
assert b[\"kai_request\"][\"state\"][\"jin\"][\"execution_verified\"] is False
assert \"__jin_abstain__\" in b[\"kai_request\"][\"questions\"][\"candidate\"][\"criteria\"]
assert b[\"zen_evidence\"][\"evidence_kind\"] == \"unverified_prediction\"
" "$out"
    '
  else
    echo "[skip] Node.js $NODE_MAJOR (< 22) does not support native TypeScript execution"
  fi
else
  echo "[skip] node not installed"
fi

echo "=== 6. Go example ==="
if command -v go >/dev/null 2>&1; then
  run_check "go vet" go -C examples/go vet ./...
  run_check "go test" go -C examples/go test -v ./...
  run_check "go offline run" bash -c '
    out=$(go -C examples/go run .)
    python3 -c "
import json, sys
b = json.loads(sys.argv[1])
assert b[\"enso_advice\"][\"route_override\"] is False
assert b[\"kai_request\"][\"state\"][\"jin\"][\"execution_verified\"] is False
assert \"__jin_abstain__\" in b[\"kai_request\"][\"questions\"][\"candidate\"][\"criteria\"]
assert b[\"zen_evidence\"][\"evidence_kind\"] == \"unverified_prediction\"
" "$out"
  '
else
  echo "[skip] go not installed"
fi

echo "=== 7. Rust example ==="
if command -v cargo >/dev/null 2>&1; then
  run_check "cargo check" cargo check --manifest-path examples/rust/Cargo.toml --all-targets
  run_check "cargo test" cargo test --manifest-path examples/rust/Cargo.toml
  run_check "cargo offline run" bash -c '
    out=$(cargo run -q --manifest-path examples/rust/Cargo.toml)
    python3 -c "
import json, sys
b = json.loads(sys.argv[1])
assert b[\"enso_advice\"][\"route_override\"] is False
assert b[\"kai_request\"][\"state\"][\"jin\"][\"execution_verified\"] is False
assert \"__jin_abstain__\" in b[\"kai_request\"][\"questions\"][\"candidate\"][\"criteria\"]
assert b[\"zen_evidence\"][\"evidence_kind\"] == \"unverified_prediction\"
" "$out"
  '
else
  echo "[skip] cargo not installed"
fi

printf '\nSummary: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
