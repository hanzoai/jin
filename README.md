# Hanzo Jin — Public Wire Schemas, SDK & Examples

[![Open in Hanzo](https://hanzo.app/badges/open-in-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/jin&ref=main&action=open) [![Edit with Hanzo](https://hanzo.app/badges/edit-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/jin&ref=main&action=edit)

Jin is Hanzo AI's bounded predictive latent architecture. It maps observations into a coordinate-bound latent space, predicts one-step transitions under candidate actions, and hands strict, uncalibrated evidence to **Enso** (routing), **Kai** (typed decisions), and **Zen** (synthesis) via `https://api.hanzo.ai`.

This public repository contains the open-source **JSON Schemas**, zero-dependency **Python and TypeScript SDK helpers**, runnable **examples** (`curl`, Python, TypeScript, Go, Rust), and the [Model Card](MODEL_CARD.md). Jin's training code, runtime internals, and weights are proprietary and live outside this repository.

---

## Architecture at a Glance

```text
Observed State ──▶ Jin (one-step latent prediction)
                      ├──▶ Enso: hanzo.jin.enso_advice.v1 (uncalibrated, route_override: false)
                      ├──▶ Kai:  POST https://api.hanzo.ai/v1/decisions (__jin_abstain__, execution_verified: false)
                      └──▶ Zen:  POST https://api.hanzo.ai/v1/chat/completions (untrusted <= 16 KiB reference JSON)
```

Core invariants enforced by every schema and SDK helper:

- **Uncalibrated scores:** `score_semantics: "latent_rmse_uncalibrated"` — diagnostic latent RMSE, never a probability or reachability proof.
- **No silent overrides:** `route_override: false` and `calibration_status: "uncalibrated"` on Enso advice.
- **Mandatory abstention:** Kai requests always include `"__jin_abstain__"` and `execution_verified: false`.
- **Bounded untrusted evidence:** Zen evidence is strictly `<= 16 KiB`, marked `evidence_kind: "unverified_prediction"`, and never injected as a system prompt.
- **Strict scope binding:** Every state, ranking, and evidence envelope carries `{ org_id, project_id }` and `data_policy`.

---

## Repository Layout

| Path | Contents |
|---|---|
| [`schemas/`](./schemas/) | JSON Schema (Draft 2020-12) definitions for all five public Jin wire contracts |
| [`sdk/python/`](./sdk/python/) | Zero-dependency Python (`>=3.9`) contract types, validators, and `api.hanzo.ai` client |
| [`sdk/typescript/`](./sdk/typescript/) | Zero-dependency TypeScript contract types, validators, and `api.hanzo.ai` `fetch` client |
| [`examples/curl/`](./examples/curl/jin_kai_decision.sh) | `curl` request to `POST https://api.hanzo.ai/v1/decisions` (`--dry-run` supported) |
| [`examples/python/`](./examples/python/jin_workflow.py) | Offline contract workflow + optional `--live` Kai & Zen calls |
| [`examples/typescript/`](./examples/typescript/jin_workflow.ts) | Typed TypeScript workflow + optional `--live` Kai & Zen calls |
| [`examples/go/`](./examples/go/main.go) | Stdlib-only Go wire types, unit tests, and optional `--live` Kai call |
| [`examples/rust/`](./examples/rust/src/main.rs) | Strict `serde` Rust wire types, unit tests, and optional `--live` Kai call |
| [`MODEL_CARD.md`](./MODEL_CARD.md) | Architectural role, safety boundaries, and wire contract reference |
| [`jepa/`](./jepa/) & [`papers/`](./papers/) | Preserved historical I-JEPA / Saccade-JEPA research experiments and papers |

---

## Authentication

All live examples call `https://api.hanzo.ai` with a Bearer token (all examples run offline validation by default without a key):

```bash
# Option 1: Hanzo CLI
curl -fsSL https://hanzo.sh | sh
hanzo auth login
export HANZO_API_KEY="$(hanzo auth token)"

# Option 2: Web Console (https://platform.hanzo.ai/keys)
export HANZO_API_KEY="sk_live_..."
```

---

## Quickstart

### Validate everything offline

```bash
./test.sh
```

`test.sh` validates all five JSON Schemas, runs unit tests and offline workflows across Python, TypeScript, Go, Rust, and `curl`, and checks every generated payload against the schemas—no API key or network access required.

### Python

```python
from hanzo_jin_sdk import (
    DataPolicy, HanzoJinClient, LatentState, RankedCandidate, Ranking, Scope,
    build_kai_decision_request, build_zen_evidence,
)

scope = Scope(org_id="hanzo-demo", project_id="routing-eval")
policy = DataPolicy(classification="public", scope=None)
# Build a schema-conforming Kai request from a Jin ranking:
kai_request = build_kai_decision_request(
    ranking=ranking,
    descriptions={
        "retry_with_backoff": "Retry idempotent request with exponential backoff",
        "failover_region": "Route traffic to secondary region after health verification",
    },
    context="Primary inference pool p99 latency reached 1800ms.",
    data_policy=policy,
    authenticated_scope=scope,
)

# Optional live call to https://api.hanzo.ai/v1/decisions (requires HANZO_API_KEY):
decision = HanzoJinClient().decide_with_kai(kai_request)
```

Run the full workflow:

```bash
python3 examples/python/jin_workflow.py          # offline contract validation
HANZO_API_KEY=... python3 examples/python/jin_workflow.py --live
```

### TypeScript

```bash
node examples/typescript/jin_workflow.ts         # offline contract validation
HANZO_API_KEY=... node examples/typescript/jin_workflow.ts --live
```

### cURL

```bash
./examples/curl/jin_kai_decision.sh --dry-run    # print schema-conforming payload
HANZO_API_KEY=... ./examples/curl/jin_kai_decision.sh
```

### Go & Rust

```bash
# Go (stdlib only)
go -C examples/go run .
HANZO_API_KEY=... go -C examples/go run . --live

# Rust
cargo run --manifest-path examples/rust/Cargo.toml
HANZO_API_KEY=... cargo run --manifest-path examples/rust/Cargo.toml -- --live
```

---

## Historical Research Archive

Earlier I-JEPA and Saccade-JEPA self-supervised visual learning experiments and research proposals are preserved verbatim under [`jepa/`](./jepa/), [`config/`](./config/), [`images/`](./images/), and [`papers/`](./papers/).

---

## Support & License

- **License:** [MIT](LICENSE) for public schemas, SDK helpers, and examples; see [MODEL_CARD.md](MODEL_CARD.md) for model/runtime terms.
- **Docs:** [docs.hanzo.ai](https://docs.hanzo.ai) · **Status:** [status.hanzo.ai](https://status.hanzo.ai) · **Contact:** [dev@hanzo.ai](mailto:dev@hanzo.ai)
