# Hanzo Jin 2 (`jin-2`) — Public Wire Schemas, SDK, Model Card & White Paper

[![Open in Hanzo](https://hanzo.app/badges/open-in-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/jin&ref=main&action=open) [![Edit with Hanzo](https://hanzo.app/badges/edit-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/jin&ref=main&action=edit)

> **Model Card:** [`MODEL_CARD.md`](./MODEL_CARD.md) · **White Paper (PDF):** [`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf) ([LaTeX](./papers/hanzo-jin-whitepaper.tex)) · **Hanzo Research Papers:** [papers.hanzo.ai](https://papers.hanzo.ai)

**Jin 2** (`jin-2`) is Hanzo AI's modern multi-view predictive latent world-model and bounded one-step dynamics architecture, evolving directly from **Jin 1** (2023–2025 I-JEPA and Saccade-JEPA visual SSL experiments preserved in [[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/)). Jin 2 projects frozen, versioned multi-view observations into a coordinate-bound latent space, predicts one-step action-conditioned transitions ($\hat{z}_{t+1} = z_t + W_s z_t + W_a a_t + b$), and passes strictly typed, uncalibrated evidence to **Enso 1** (adaptive routing), **Kai 2** (typed decisions with abstention), and **Zen 7** (open-weight generation, [`huggingface.co/zenlm`](https://huggingface.co/zenlm)) via `https://api.hanzo.ai`.

This public repository contains the open-source **JSON Schemas** (`hanzo.jin.*.v1`), zero-dependency **Python and TypeScript SDK helpers**, runnable **examples** (`curl`, Python, TypeScript, Go, Rust), the **[Jin 2 Model Card](MODEL_CARD.md)**, and the **[Jin 2 White Paper](papers/hanzo-jin-whitepaper.pdf)**. Jin 2's training/fitting code, native Rust runtime internals, and fitted weights are proprietary and live outside this repository.

---

## Hanzo's Five-Pillar Intelligence Stack

```text
Observed State ──▶ Jin 2 (predictive latent state & bounded one-step JEPA dynamics)
                      ├──▶ Enso 1:  hanzo.jin.enso_advice.v1 (uncalibrated, route_override: false)
                      ├──▶ Kai 2:   POST https://api.hanzo.ai/v1/decisions (__jin_abstain__, execution_verified: false)
                      ├──▶ Zen 7:   POST https://api.hanzo.ai/v1/chat/completions (untrusted <= 16 KiB reference JSON)
                      └──▶ Sekai 1: sparse local belief graphs & simulation-only active inference [proposed]
```

- **Lineage (`Jin 1 → Jin 2`):** **Jin 1** (2023–2025, [[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/)): I-JEPA and Saccade-JEPA visual self-supervised learning experiments → **Jin 2** (Dec 2026): modern multi-view predictive latent world model synthesizing 2026 JEPA advances—Platonic cross-view alignment, VICReg vs. SIGReg-inspired sliced-Gaussian regularization, V-JEPA 2.1 dense encoders (`[proposed]`), and transition-feasibility discipline from Short Hops, Long Plans and Preplay—alongside distinct models **Enso 1**, **Zen 7** ([`huggingface.co/zenlm`](https://huggingface.co/zenlm)), **Kai 2**, and **Sekai 1** (with `Jin 2 ↔ Sekai 1` explicitly `[proposed]`).
- **Core invariants (`[in the code]`):**
  - **Uncalibrated scores:** `score_semantics: "latent_rmse_uncalibrated"` — diagnostic latent RMSE, never a probability or reachability proof.
  - **No silent overrides:** `route_override: false` and `calibration_status: "uncalibrated"` on Enso 1 advice.
  - **Mandatory abstention:** Kai requests always include `"__jin_abstain__"` and `execution_verified: false`.
  - **Bounded untrusted evidence:** Zen evidence is strictly `<= 16 KiB`, marked `evidence_kind: "unverified_prediction"`, and never injected as a system prompt.
  - **Strict scope binding:** Every state, ranking, and evidence envelope carries `{ org_id, project_id }` and `data_policy`, failing closed on `scope_mismatch`.

---

## Measured Highlights (`[measured]`)

Full methodology, ablation tables, closed-form baselines, and sanitized artifact digests are published in [`MODEL_CARD.md`](./MODEL_CARD.md) and [`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf).

| Evaluation Suite | Headline Measured Result |
|---|---|
| **Synthetic dev benchmark** (`288` params, `108` test) | Default var/cov: `R@1 = 100%`, `dyn/persistence = 0.003705`, min eff rank `6.698 / 8`, Python↔Rust max diff `1.19e-7` |
| **Real Hanzo trajectories** (`1,754` transitions, `156` sessions, zero-overlap split, `38,496` params, `17.0s` CPU) | Default var/cov: `R@1 = 3.01%` (10× chance), `R@5 = 16.11%`, `dyn/persistence = 0.2457`, `dyn/shuffled = 0.3590`, min eff rank `3.92`, Python↔Rust parity `9/9` (`<= 8.34e-7`); sliced-Gaussian collapsed to rank `1.18` |
| **Live consumer acceptance** (`20` unseen transitions, `17` unseen sessions, 4-way real distractors, `25%` chance) | Native Rust `jin rank`: **70.0% Top-1 / 90.0% Top-2** · Live **Zen 7**: **85.0% → 95.0% (+10.0 pp, 0 losses)** · Live **Kai 2**: **90.0% → 90.0%** (1 conservative `__jin_abstain__`) · **Enso 1**: 20/20 valid + `scope_mismatch` fail-closed |

---

## Repository Layout

| Path | Contents |
|---|---|
| [`MODEL_CARD.md`](./MODEL_CARD.md) | Jin 2 architectural role, `[measured]` synthetic & real trajectory results, safety boundaries, and wire contract reference |
| [`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf) | Standalone Jin 2 technical white paper ([LaTeX source](./papers/hanzo-jin-whitepaper.tex)) |
| [`schemas/`](./schemas/) | JSON Schema (Draft 2020-12) definitions for all five public `hanzo.jin.*.v1` wire contracts |
| [`sdk/python/`](./sdk/python/) | Zero-dependency Python (`>=3.9`) contract types, validators, and `api.hanzo.ai` client |
| [`sdk/typescript/`](./sdk/typescript/) | Zero-dependency TypeScript contract types, validators, and `api.hanzo.ai` `fetch` client |
| [`examples/curl/`](./examples/curl/jin_kai_decision.sh) | `curl` request to `POST https://api.hanzo.ai/v1/decisions` (`--dry-run` supported) |
| [`examples/python/`](./examples/python/jin_workflow.py) | Offline contract workflow + optional `--live` Kai & Zen calls |
| [`examples/typescript/`](./examples/typescript/jin_workflow.ts) | Typed TypeScript workflow + optional `--live` Kai & Zen calls |
| [`examples/go/`](./examples/go/main.go) | Stdlib-only Go wire types, unit tests, and optional `--live` Kai call |
| [`examples/rust/`](./examples/rust/src/main.rs) | Strict `serde` Rust wire types, unit tests, and optional `--live` Kai call |
| [[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/) & [`papers/`](./papers/) | Preserved **Jin 1** (2023–2025) I-JEPA / Saccade-JEPA research experiments and historical papers |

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
# Build a schema-conforming Kai request from a Jin 2 ranking:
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

## Historical Research Archive (Jin 1)

Earlier **Jin 1** (2023–2025) I-JEPA and Saccade-JEPA self-supervised visual learning experiments and research proposals are preserved verbatim under [[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/), [`config/`](./config/), [`images/`](./images/), and [`papers/`](./papers/).

---

## Support & License

- **License:** [MIT](LICENSE) for public schemas, SDK helpers, and examples; see [MODEL_CARD.md](MODEL_CARD.md) for Jin 2 model/runtime terms.
- **White Paper:** [`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf) · **Research Archive:** [papers.hanzo.ai](https://papers.hanzo.ai) · **Zen Open Weights:** [huggingface.co/zenlm](https://huggingface.co/zenlm)
- **Docs:** [docs.hanzo.ai](https://docs.hanzo.ai) · **Status:** [status.hanzo.ai](https://status.hanzo.ai) · **Contact:** [dev@hanzo.ai](mailto:dev@hanzo.ai)
