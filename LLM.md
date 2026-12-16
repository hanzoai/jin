# Hanzo Jin (Public OSS SDK, Schemas & Examples)

Public repository for Hanzo Jin wire contracts, zero-dependency client SDKs, and runnable examples targeting `https://api.hanzo.ai`.

- **Repo:** `https://github.com/hanzoai/jin` (PUBLIC)
- **Model Card:** `MODEL_CARD.md`
- **Test Gate:** `bash test.sh` (offline; runs in CI via `hanzo.yml` and `.github/workflows/ci.yml`)

## Public vs Private Boundary

This repository is strictly public OSS:
- **Allowed:** `schemas/` (JSON Schema Draft 2020-12 wire contracts), `sdk/` (Python & TypeScript public client/contract helpers), `examples/` (`curl`, `python`, `typescript`, `go`, `rust`), `MODEL_CARD.md`, `README.md`, `test.sh`, `hanzo.yml`, `.github/workflows/ci.yml`, and preserved historical [`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1), `config/`, `images/`, `papers/`.
- **Forbidden:** Proprietary training/fitting code, native Rust runtime internals, model weights/bundles, internal hostnames, private LAN IPs, or secrets.

## Wire Contracts (`schemas/`)

| Schema File | Contract ID | Key Invariants |
|---|---|---|
| `schemas/jin-state.v1.schema.json` | `hanzo.jin.state.v1` | `1..=4096` finite values, 64-hex `bundle_sha256`, `observed`/`predicted`, tenant `scope` |
| `schemas/jin-ranking.v1.schema.json` | `hanzo.jin.ranking.v1` | `horizon: 1`, `score_semantics: "latent_rmse_uncalibrated"`, `1..=64` candidates, non-`__jin_abstain__` IDs |
| `schemas/jin-enso-advice.v1.schema.json` | `hanzo.jin.enso_advice.v1` | `feature_schema: "hanzo.jin.latent.v1"`, `calibration_status: "uncalibrated"`, `route_override: false` |
| `schemas/jin-kai-decision-request.v1.schema.json` | `/v1/decisions` | Mandatory `__jin_abstain__` criterion, `execution_verified: false`, `<= 16 KiB` |
| `schemas/jin-zen-evidence.v1.schema.json` | `hanzo.jin.zen_evidence.v1` | `evidence_kind: "unverified_prediction"`, `execution_verified: false`, `<= 16 KiB`, never a system prompt |

## Validation

```bash
bash test.sh
```

## Rules

- Keep SDKs zero-dependency and strictly aligned with `schemas/`.
- Never commit symlinked assistant files (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `QWEN.md`).
- Never claim unverified benchmarks or relax any safety/abstention invariant.
