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
    "schemas/jin-state.v1.schema.json",
    "schemas/jin-ranking.v1.schema.json",
    "schemas/jin-enso-advice.v1.schema.json",
    "schemas/jin-kai-decision-request.v1.schema.json",
    "schemas/jin-zen-evidence.v1.schema.json",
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
