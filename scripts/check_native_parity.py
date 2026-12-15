#!/usr/bin/env python3
"""Check an exported fitted head in fresh native processes, without a server.

Every process consumes the exact SHA-pinned bundle. This is an interoperability
and fail-closed check on a development fixture, not model/task qualification.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(bundle: Path, case_path: Path, binary: Path) -> dict:
    case = json.loads(case_path.read_text())
    if case.get("schema") != "hanzo.jin.parity_fixture.v1":
        raise ValueError("unsupported parity fixture")
    bundle_sha = digest(bundle)
    if bundle_sha != case["bundle_sha256"]:
        raise ValueError("fixture does not bind the supplied artifact")
    tolerance = case["absolute_tolerance"]
    if not isinstance(tolerance, (float, int)) or isinstance(tolerance, bool) or not 0 < tolerance <= 1e-5:
        raise ValueError("fixture tolerance is invalid or too loose")
    scope = case["scope"]
    common = [str(binary.resolve()), "--bundle", str(bundle.resolve()), "--bundle-sha256", bundle_sha,
              "--org", scope["org_id"], "--project", scope["project_id"]]
    checks = []

    def run(command: str, payload: dict, *, development: bool = True, extra: tuple[str, ...] = (), error: str | None = None):
        args = [common[0], command, *common[1:], *( ["--allow-development"] if development else []), *extra]
        result = subprocess.run(args, input=json.dumps(payload, allow_nan=False), text=True,
                                capture_output=True, timeout=10, check=False)
        output = json.loads(result.stdout)
        if error is not None:
            if result.returncode != 2 or output.get("error", {}).get("code") != error:
                raise AssertionError(f"{command}: expected {error}, got {output}")
        elif result.returncode != 0 or "error" in output:
            raise AssertionError(f"{command} failed: {output}")
        return output

    def difference(actual: list, expected: list) -> float:
        if len(actual) != len(expected) or not actual or any(not math.isfinite(x) for x in [*actual, *expected]):
            raise AssertionError("invalid native/reference vector")
        error = max(abs(a - b) for a, b in zip(actual, expected))
        if error > tolerance:
            raise AssertionError(f"native/reference error {error} exceeds {tolerance}")
        return error

    request = {"scope": scope, "observation_id": "native-parity-observation", "modality": case["modality"],
               "feature_space": case["feature_space"], "features": case["features"]}
    state = run("project", request)
    projection_error = difference(state["values"], case["expected_projection"])
    checks.append("fresh_process_python_rust_projection")
    action = {"id": "advance", "schema": case["action_schema"], "features": case["action"]}
    predicted = run("predict", {"state": state, "action": action})
    prediction_error = difference(predicted["values"], case["expected_prediction"])
    if predicted["kind"] != "predicted" or state["kind"] != "observed":
        raise AssertionError("prediction provenance was lost")
    checks.append("fresh_process_python_rust_dynamics")
    run("project", request, development=False, error="unqualified_artifact")
    checks.append("development_artifact_denied_by_default")
    altered = copy.deepcopy(request)
    altered["scope"]["project_id"] = "other-project"
    run("project", altered, error="scope_mismatch")
    checks.append("cross_project_request_denied")
    altered = copy.deepcopy(request)
    altered["feature_space"]["encoder_sha256"] = "a" * 64
    if altered["feature_space"]["encoder_sha256"] == request["feature_space"]["encoder_sha256"]:
        altered["feature_space"]["encoder_sha256"] = "b" * 64
    run("project", altered, error="feature_space_mismatch")
    checks.append("wrong_encoder_denied")
    stay = {"id": "stay", "schema": case["action_schema"], "features": [0.0] * len(case["action"])}
    ranking = run("rank", {"state": state, "goal": predicted, "candidates": [action, stay]},
                  extra=("--allowed-candidates", "advance,stay"))
    if ranking["score_semantics"] != "latent_rmse_uncalibrated" or ranking["horizon"] != 1:
        raise AssertionError("ranking changed its declared semantics")
    if ranking["candidates"][0]["id"] != "advance":
        raise AssertionError("candidate that generated the goal did not rank first")
    checks.append("bounded_native_candidate_ranking")
    advice = run("enso", state)
    if advice["route_override"] or advice["calibration_status"] != "uncalibrated":
        raise AssertionError("Enso payload claimed routing authority")
    checks.append("enso_advice_contract")
    kai = run("kai", {"ranking": ranking, "descriptions": {"advance": "Apply the supplied fixture action", "stay": "Apply zero fixture action"},
                      "context": "Synthetic integration check only; no external task is authorized."})
    if kai["model"] != "kai" or kai["questions"]["candidate"]["type"] != "choice" or kai["state"]["jin"]["execution_verified"]:
        raise AssertionError("Kai payload changed semantics")
    checks.append("kai_typed_question_contract")
    evidence = run("zen", ranking)
    if evidence["execution_verified"] or evidence["evidence_kind"] != "unverified_prediction":
        raise AssertionError("Zen payload claimed verified evidence")
    checks.append("zen_prediction_evidence_contract")
    return {"schema": "hanzo.jin.native_parity_receipt.v1", "classification": "development_interoperability_only",
            "status": "passed", "bundle_sha256": bundle_sha, "fixture_sha256": digest(case_path),
            "binary_sha256": digest(binary), "projection_max_abs_error": projection_error,
            "prediction_max_abs_error": prediction_error, "absolute_tolerance": tolerance, "checks": checks,
            "live_consumers_contacted": False, "qualification": "not_qualified"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = check(args.bundle, args.case, args.binary)
    except (AssertionError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        result = {"schema": "hanzo.jin.native_parity_receipt.v1", "classification": "development_interoperability_only",
                  "status": "failed", "reason": str(exc), "qualification": "not_qualified"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
