---
license: proprietary
library_name: hanzo
tags:
  - jepa
  - world-model
  - latent-prediction
  - structured-contracts
  - api-only
---

# Jin: Bounded Predictive Latent Architecture — Model Card

> **API & Contracts Public · Core Implementation & Weights Proprietary**  
> Jin's wire contracts ([`schemas/`](./schemas/)), zero-dependency client helpers ([`sdk/`](./sdk/)), and runnable examples ([`examples/`](./examples/)) are open source in this repository. Jin's training/fitting code, native runtime internals, and model weights are proprietary and not distributed here.

---

## 1. Role in the Hanzo Architecture

Hanzo separates generation, routing, typed judgment, and latent dynamics into four orthogonal components:

| Component | Role | Wire Surface |
|---|---|---|
| **Jin** | Bounded one-step predictive latent dynamics | `hanzo.jin.*` wire contracts (`schemas/`) |
| **Enso** | Adaptive inference routing | Consumes `hanzo.jin.enso_advice.v1` as uncalibrated auxiliary features (`route_override: false`) |
| **Kai** | Calibrated typed decisions (no prose) | `POST https://api.hanzo.ai/v1/decisions` with mandatory `__jin_abstain__` option |
| **Zen** | Generative reasoning and synthesis | `POST https://api.hanzo.ai/v1/chat/completions` with `hanzo.jin.zen_evidence.v1` as untrusted reference data |

Jin projects observed features into a coordinate-bound latent space and predicts one-step transitions under candidate actions. Every latent vector carries its `model_id`, artifact `bundle_sha256`, `classification` (`development` or `qualified`), tenant `scope` (`org_id`, `project_id`), and `kind` (`observed` or `predicted`).

---

## 2. Explicit Epistemic & Safety Boundaries

Jin is designed to fail closed and never overstate what a latent prediction means:

- **Uncalibrated distances (`score_semantics: "latent_rmse_uncalibrated"`):** Candidate rankings report one-step (`horizon: 1`) latent-space RMSE to a target state. Distances are diagnostic predictions—never calibrated probabilities, reachability proofs, or value guarantees.
- **No route overrides (`route_override: false`, `calibration_status: "uncalibrated"`):** `hanzo.jin.enso_advice.v1` provides latent features to a separately fitted Enso consumer; it never overrides routing directly.
- **Mandatory abstention (`__jin_abstain__`):** Jin-derived Kai requests always include `"__jin_abstain__"` in `questions.candidate.criteria` and explicitly reject candidates attempting to claim that reserved label.
- **No execution authority (`execution_verified: false`):** Neither Jin rankings nor Kai choices authorize or verify execution. Existing permission gates and execution checks remain outside Jin.
- **Untrusted evidence envelope for Zen (`<= 16 KiB`):** `hanzo.jin.zen_evidence.v1` is strictly size-bounded (up to 16,384 bytes, never silently truncated) and marked `evidence_kind: "unverified_prediction"`. It is attached as untrusted reference data inside a tool/retrieval envelope and is never injected as a system prompt.
- **Tenant & data-policy binding:** Artifacts carry an explicit `data_policy` (`synthetic`, `public`, or `private`). Private artifacts require an exact match between `data_policy.scope` and the authenticated caller `scope`.

---

## 3. Public Wire Contracts

All five wire contracts are defined in JSON Schema (Draft 2020-12):

| Schema | Identifier | Purpose |
|---|---|---|
| [`schemas/jin-state.v1.schema.json`](./schemas/jin-state.v1.schema.json) | `hanzo.jin.state.v1` | Observed or predicted latent state vector (`1..=4096` dims) |
| [`schemas/jin-ranking.v1.schema.json`](./schemas/jin-ranking.v1.schema.json) | `hanzo.jin.ranking.v1` | Bounded one-step (`horizon: 1`) candidate ranking (`1..=64` candidates) |
| [`schemas/jin-enso-advice.v1.schema.json`](./schemas/jin-enso-advice.v1.schema.json) | `hanzo.jin.enso_advice.v1` | Uncalibrated latent features for Enso (`route_override: false`) |
| [`schemas/jin-kai-decision-request.v1.schema.json`](./schemas/jin-kai-decision-request.v1.schema.json) | `/v1/decisions` | Typed Kai choice request with `__jin_abstain__` and `execution_verified: false` |
| [`schemas/jin-zen-evidence.v1.schema.json`](./schemas/jin-zen-evidence.v1.schema.json) | `hanzo.jin.zen_evidence.v1` | Bounded (`<= 16 KiB`) untrusted prediction payload for Zen |

---

## 4. Limitations & Intended Use

- **Intended use:** Producing structured, scope-bound one-step latent predictions and passing them cleanly into Enso, Kai, and Zen without leaking tenant scope or misrepresenting latent distance as probability.
- **Out of scope:** Multi-step autonomous planning without verification, direct action authorization, security policy enforcement, or treating latent RMSE as calibrated confidence.
- **Benchmarks:** Qualification benchmarks are tied to specific private artifact bundles and their independent evaluation receipts; no aggregate numbers are claimed here without a published receipt.

---

## 5. Links

- **API Endpoint:** `https://api.hanzo.ai`
- **Kai Decision Cookbook:** [github.com/hanzoai/kai](https://github.com/hanzoai/kai)
- **Documentation:** [docs.hanzo.ai](https://docs.hanzo.ai)
- **Support:** [dev@hanzo.ai](mailto:dev@hanzo.ai)
