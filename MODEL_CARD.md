---
license: proprietary
library_name: hanzo
tags:
  - jin-2
  - jepa
  - world-model
  - latent-prediction
  - structured-contracts
  - api-only
---

# Jin 2 (`jin-2`): Predictive Latent State & Bounded One-Step Dynamics — Model Card

> **White Paper:** [`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf) ([LaTeX source](./papers/hanzo-jin-whitepaper.tex)) · **Hanzo Research Archive:** [papers.hanzo.ai](https://papers.hanzo.ai)  
> **Public OSS vs. Proprietary Runtime Boundary:** Jin 2's wire contracts ([`schemas/`](./schemas/)), zero-dependency Python & TypeScript client SDKs ([`sdk/`](./sdk/)), runnable examples ([`examples/`](./examples/)), historical **Jin 1** (2023–2025) visual JEPA research code ([[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/)), and white paper ([`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf)) are open source in this repository. Jin 2's private training/fitting pipelines, native Rust runtime internals, and fitted model weights are proprietary and are not distributed here.

---

## Epistemic Tagging Convention

Every claim in this model card and the accompanying [Jin 2 white paper](./papers/hanzo-jin-whitepaper.pdf) carries an explicit epistemic status:

- **`[measured]`** — Empirically recorded in pinned offline or live evaluation receipts (exact aggregates reported below).
- **`[in the code]`** — Enforced by the open-source wire schemas/SDKs in this repository or verified by parity checks against the proprietary native runtime.
- **`[reported]`** — Summarized from external peer-reviewed or preprint JEPA literature.
- **`[proposed]`** — Architectural roadmap not yet measured or qualified.

---

## 1. Role in Hanzo's Five-Pillar Intelligence Stack

Hanzo separates adaptive routing, open-weight generation, calibrated typed judgment, predictive latent dynamics, and belief-graph active inference into five orthogonal pillars:

| Pillar | Role | Status & Jin 2 Wire Surface |
|---|---|---|
| **Enso 1** | Adaptive inference routing | `[in the code]` Consumes `hanzo.jin.enso_advice.v1` as uncalibrated auxiliary features (`route_override: false`, `calibration_status: "uncalibrated"`) |
| **Zen 7** ([`huggingface.co/zenlm`](https://huggingface.co/zenlm)) | Open-weight generative reasoning & synthesis | `[measured]` Consumes `hanzo.jin.zen_evidence.v1` (`<= 16 KiB`) as untrusted reference data via `POST https://api.hanzo.ai/v1/chat/completions` |
| **Kai 2** | Calibrated typed decisions (no prose) with abstention | `[measured]` Consumes Jin 2 rankings via `POST https://api.hanzo.ai/v1/decisions` with mandatory `__jin_abstain__` and `execution_verified: false` |
| **Jin 2** (`jin-2`) | Predictive latent state & bounded one-step JEPA dynamics | `[measured]` Produces `hanzo.jin.state.v1` and `hanzo.jin.ranking.v1` from frozen, versioned feature spaces |
| **Sekai 1** (`sekai-1`) | Sparse local belief graphs & simulation-only active inference | `[measured]` / `[in the code]` Development short-hops active inference over Jin 2 dynamics (`hanzo.sekai.plan.v1`, `execution_verified: false`, `route_override: false`); live production qualification remains `[proposed]` |

`[in the code]` Jin 2 projects frozen multi-view observations $x_t^{(m)}$ into a shared coordinate-bound latent space via affine projections $z_t^{(m)} = P_m x_t^{(m)} + c_m \in \mathbb{R}^d$ and predicts one-step action-conditioned transitions via residual linear dynamics:

$$\hat{z}_{t+1} = z_t + W_s z_t + W_a a_t + b$$

Every emitted latent vector carries its `model_id`, artifact `bundle_sha256`, `classification` (`development` or `qualified`), tenant `scope` (`org_id`, `project_id`), and `kind` (`observed` or `predicted`).

---

## 2. Lineage: Jin 1 (2023–2025) → Jin 2 (Dec 2026) & Modern JEPA Synthesis

Jin 2 builds directly on **Jin 1** (Hanzo's preserved 2023–2025 visual JEPA experiments in [[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/)) and synthesizes the 2026 JEPA literature:

- **Jin 1 — I-JEPA & Saccade-JEPA (2023–2025)** `[in the code]` / `[reported]` — Historical visual masked-latent and foveated saccade SSL experiments preserved in [[`hanzo-archive/jin-v1`](https://github.com/hanzo-archive/jin-v1)](./jepa/) established Hanzo's commitment to predicting abstract latent targets rather than reconstructing raw pixels or tokens.
- **Jin 2 — Multi-View Predictive Latent World Model (Dec 2026)** `[measured]` / `[in the code]` — Generalizes Jin 1 from single-modality visual patches to multi-view agent states and action-conditioned one-step dynamics over frozen, versioned feature spaces.
- **Platonic Representations with JEPAs (2026, `arXiv:2610.39302`)** `[reported]` — Motivates pairing independent views of the **same state** into a shared latent space while keeping same-state cross-view alignment strictly separate from `(state, action, next_state)` dynamics.
- **VICReg (2021, `arXiv:2105.04906`) vs. SIGReg-inspired Sliced-Gaussian Regularization (`LeJEPA` 2025 `arXiv:2511.08544`, `EB-JEPA` 2026 `arXiv:2602.03604`)** `[reported]` / `[measured]` — Jin 2 adopts VICReg-style variance/covariance regularization as its default anti-collapse objective and benchmarks a clean-room sliced-Gaussian ablation on both synthetic and real trajectories (where sliced-Gaussian collapses to effective rank `1.18`, validating variance/covariance as default).
- **V-JEPA 2.1 (2026, `arXiv:2603.14482`)** `[reported]` / `[proposed]` — Dense and intermediate-layer visual encoders are candidate frozen visual feature extractors for future multimodal Jin 2+ extensions; not loaded in Jin 2's current text/structured evaluation.
- **Short Hops, Long Plans (2026, `arXiv:2612.11606`) & Preplay (2026, `arXiv:2612.21260`)** `[reported]` / `[measured]` / `[proposed]` — Reinforce that latent proximity is **not** a feasibility proof or execution guarantee. Jin 2 bounds online serving to one-step (`horizon: 1`) candidate ranking and now benchmarks an offline `ShortHopsGraph` planner (Section 4.5 `[measured]`) that eliminates invalid transitions (`0.0%`) and abstains `100.0%` on unreachable negative controls; live sparse belief graphs and simulation-only active inference belong to the `[proposed]` **Jin 2 ↔ Sekai 1** integration layer.
- **LeWM (`arXiv:2603.19312`) & SADL (`arXiv:2611.21596`)** `[reported]` / `[measured]` — Action-conditioned pixel-level JEPA world modeling (LeWM) and hidden-variance / excitation diagnostics with causal temporal BatchNorm (SADL PR #8). Section 4.6 documents an independent **external research evaluation** (separate from Jin 2's deployed model) covering causal-BN leakage elimination, released PushT checkpoint planning, and a bounded 5-seed hidden-variance diagnostic.

---

## 3. Explicit Epistemic & Safety Boundaries (`[in the code]`)

Jin 2 fails closed by design and never overstates what a latent prediction means:

- **Uncalibrated distances (`score_semantics: "latent_rmse_uncalibrated"`):** Candidate rankings report one-step (`horizon: 1`) latent-space RMSE to a target state. Distances are diagnostic predictions—never calibrated probabilities, reachability proofs, or value guarantees.
- **No route overrides (`route_override: false`, `calibration_status: "uncalibrated"`):** `hanzo.jin.enso_advice.v1` provides auxiliary latent features to a separately fitted Enso 1 consumer; it never overrides routing directly.
- **Mandatory abstention (`__jin_abstain__`):** Jin-derived Kai requests always include `"__jin_abstain__"` in `questions.candidate.criteria` and reject candidates attempting to claim that reserved label.
- **No execution authority (`execution_verified: false`):** Neither Jin 2 rankings nor Kai choices authorize or verify action execution. Existing permission gates and execution checks remain outside Jin 2.
- **Untrusted evidence envelope for Zen (`<= 16 KiB`):** `hanzo.jin.zen_evidence.v1` is strictly bounded to `<= 16,384` bytes (never silently truncated), marked `evidence_kind: "unverified_prediction"`, attached as untrusted reference data in a tool/retrieval envelope, and never injected as a system prompt.
- **Tenant, scope, and qualification binding:** Artifacts pin exact SHA-256 digests and carry `data_policy` (`synthetic`, `public`, or `private`). Private artifacts require an exact match between `data_policy.scope` and authenticated caller `scope` (fail-closed on `scope_mismatch`). Development artifacts (`classification: "development"`) are denied by default unless explicitly permitted for offline/eval runs.

---

## 4. Measured Benchmarks & Evaluation Results (`[measured]`)

All results below are strictly sanitized aggregate statistics from pinned development evaluation receipts. No raw private text, credentials, or internal infrastructure details are included. All evaluated artifacts carry `classification: "development"` and `qualification: "not_qualified"` pending independent production calibration and shadow-routing gates.

### 4.1 Synthetic Linear-World Development Benchmark (`[measured]`)

- **Setup:** `288` trainable head parameters; `512` synthetic linear multi-view examples split by provenance into `304` train / `100` dev / `108` held-out test (`76 / 25 / 27` disjoint provenance groups); `latent_dim = 8`; `400` AdamW updates on CPU; zero foundation weights modified.

| Held-out Diagnostic (108 test candidates) | Default Variance/Covariance | Sliced-Gaussian Ablation |
|---|---:|---:|
| Bundle SHA-256 (prefix) | `33f327981c6f930f` | `bcdaf4c4659db13e` |
| Cross-view Recall@1 | **100.0%** | 100.0% |
| Dynamics MSE / Persistence MSE | **0.003705** | 0.001730 |
| Dynamics MSE / Zero-action MSE | **0.003704** | 0.001730 |
| Dynamics MSE / Shuffled-action MSE | **0.001936** | 0.000947 |
| Min per-modality effective rank (out of 8) | **6.698** | 4.255 |
| Python ↔ Rust max abs diff (proj / pred) | **`1.19e-7` / `1.04e-7`** | `1.79e-7` / `1.79e-7` |

*Takeaway:* Establishes exact fitting, artifact export, and Python↔Rust numerical parity in a controlled linear world. Even on synthetic data, sliced-Gaussian loses substantial effective rank (`4.255` vs `6.698`).

### 4.2 Real Hanzo Trajectory Evaluation (`[measured]`)

- **Corpus & Zero-Leakage Split:** `1,754` real agent tool-execution transitions across `156` provenance-grouped sessions (`93` train / `31` dev / `32` test sessions → `1,068 / 354 / 332` transitions; dataset SHA-256 `609c7ee032dacb29...`). Verified `0` session overlap, `0` source-digest overlap, and `0` state-digest overlap across all split pairs.
- **Frozen Encoder & Head:** Frozen `BAAI/bge-small-en-v1.5` pinned at revision `5c38ec7c` (`feature_dim = 384`, `action_dim = 400`, `latent_dim = 32`); `38,496` trainable head parameters; `600` optimizer steps on CPU (`17.0s` wall time for default variance/covariance; `16.4s` for sliced-Gaussian).

| Held-out Test Metric (332 unseen transitions, 32 sessions) | Jin 2 Default (`variance_covariance`) | Jin 2 Ablation (`sliced_gaussian`) |
|---|---:|---:|
| Model ID / Bundle SHA-256 (prefix) | `jin-real-varcov-v1` / `d46626775812f592` | `jin-real-sliced-v1` / `94e35b09fa3d9b49` |
| Symmetric Cross-View R@1 (chance = `0.30%`) | **3.01%** (10× chance) | 2.56% |
| Symmetric Cross-View R@5 (chance = `1.51%`) | **16.11%** (10.7× chance) | 11.45% |
| Dynamics MSE / Persistence MSE (`↓` better) | **0.2457** | 0.1067 *(collapsed basis)* |
| Dynamics MSE / Zero-Action MSE (`↓` better) | **0.4302** | 0.3552 *(collapsed basis)* |
| Dynamics MSE / Shuffled-Action MSE (`↓` better) | **0.3590** | 0.2909 *(collapsed basis)* |
| Min per-modality effective rank (struct / text) | **3.92** (`3.918` / `3.997`) | **1.18** (`1.175` / `1.194`) *(collapsed)* |
| Python ↔ Rust native parity checks | **9 / 9 passed** | 9 / 9 passed |
| Python ↔ Rust max abs diff (proj / pred) | **`7.15e-7` / `8.34e-7`** | `8.34e-7` / `6.41e-7` |

**Comparison against Closed-Form Static Alignment Baselines (`[measured]`):**

| Method (evaluated on same 332 held-out transitions) | Sym R@1 | Sym R@5 | Action-Conditioned Dynamics? |
|---|---:|---:|---|
| Raw frozen `BAAI/bge-small-en-v1.5` (unaligned) | 1.81% | 7.53% | No |
| Jin 2 Default (`variance_covariance`, `latent_dim = 32`) | 3.01% | 16.11% | **Yes** (`dyn/persist = 0.2457`, `dyn/shuf = 0.3590`) |
| Closed-form `OrthogonalAlignment` (train-only, PCA-32) | 4.67% | 21.23% | No (static cross-view only) |
| Closed-form `OrthogonalAlignment` (train-only, full rank-384) | **7.23%** | **22.59%** | No (static cross-view only) |

*Key scientific findings (`[measured]`):*
1. **Regularizer selection validated:** Sliced-Gaussian regularization collapses real trajectory representations to near-rank-1 (`min eff rank = 1.18`), whereas default variance/covariance preserves `min eff rank = 3.92` (`latent_std_min = 0.494`) and higher retrieval accuracy (`R@1 = 3.01%`, `R@5 = 16.11%`).
2. **Honest trade-off vs. static alignment:** Closed-form `OrthogonalAlignment` outperforms joint JEPA training on purely static cross-view retrieval (`4.67%` at PCA-32, `7.23%` at rank-384 vs. `3.01%`). Jin 2's unique capability is learning **action-conditioned transition dynamics** that beat persistence by 75.4% (`0.2457`), zero-action by 57.0% (`0.4302`), and shuffled-action by 64.1% (`0.3590`) in the learned latent basis.

### 4.3 Live Consumer Acceptance (`[measured]`)

- **Protocol:** `20` held-out unseen transitions sampled across `17` unseen test sessions; 4-way real-distractor candidate ranking (`25.0%` random chance); strictly sanitized structural telemetry only (zero raw private prompt text sent to consumers or stored in receipts).

| Consumer / Surface | Control / Baseline | With Jin 2 (`jin-real-varcov-v1`) | Paired Outcome / Contract Verification |
|---|---:|---:|---|
| **Native Rust `jin rank` (standalone)** | 25.0% chance | **Top-1: 14/20 (70.0%)** · **Top-2: 18/20 (90.0%)** | Offline SHA-pinned native Rust binary (`61b0e62b...`) |
| **Live Zen 7** (`temperature=0`, paired) | 17/20 (85.0%) | **19/20 (95.0%, +10.0 pp)** | **2 wins / 0 losses / 18 ties**; **0 regressions** on all 6 cases where Jin 2 Top-1 was wrong |
| **Live Kai 2** (`/v1/decisions`, paired) | 18/20 (90.0%) | **18/20 (90.0%, ±0.0 pp)** | 2 wins / 2 losses / 16 ties; **1 conservative `__jin_abstain__`** exercised |
| **Enso 1 Advice Contract** | — | **20/20 valid `hanzo.jin.enso_advice.v1`** | `route_override: false`, `calibration_status: "uncalibrated"`, negative `scope_mismatch` fail-closed verified |

### 4.4 Multi-Seed Fixed-Reference Probe, Joint INTACT, and Nonlinear Gated Ablations (`[measured]`)

- **Protocol:** `5` model seeds (`17, 23, 31, 42, 59`) on the exact zero-leakage Hanzo corpus (`1,068` train / `354` dev / `332` test transitions across `156` sessions; frozen `BAAI/bge-small-en-v1.5` @ `5c38ec7c`; `d = 32`, `600` steps, ARM64 CPU, `724.9 s` total wall time). Stage 0 frozen inputs are non-collapsed on held-out test (`eff_rank`: `70.85` text, `17.22` structured, `10.04` action; raw BGE persistence cosine `0.739` text / `0.955` structured). A train-only ridge probe (`alpha = 10.0`) maps predicted latents back to frozen BGE space to catch checkpoint-basis illusions.

| 5-Seed Held-Out Test Metric (`mean ± std`) | `linear` (`38,496` params) | `linear_intact` (`69,696` params) | `nonlinear_gated` (`69,312` params) | `nonlinear_gated_intact` (`100,512` params) |
|---|---:|---:|---:|---:|
| Stage 1 text effective rank (`↑`) | **4.19 ± 0.21** | 2.79 ± 0.43 | 3.82 ± 0.19 | 2.63 ± 0.12 |
| Stage 2 text effective rank | 2.94 ± 0.16 | 5.11 ± 2.14 | 2.89 ± 0.25 | 4.97 ± 2.11 |
| Dynamics / Persistence MSE (`↓`, in-basis) | 0.2525 ± 0.0080 | 0.1496 ± 0.0104 *(basis illusion)* | 0.2654 ± 0.0080 | 0.1431 ± 0.0233 *(basis illusion)* |
| **Fixed-BGE Pred Cosine (`↑`)** | **0.8602 ± 0.0037** | 0.8392 ± 0.0093 | 0.8574 ± 0.0016 | 0.8420 ± 0.0069 |
| **4-Way Action Top-1 (text / multiview)** | **83.1% / 86.4%** | 78.8% / 85.5% | 79.8% / 82.4% | 76.3% / 83.3% |
| 332-Way Next-State R@1 (fixed-BGE / learned) | 1.57% / 2.83% | 2.05% / 4.58% | **2.35% / 3.86%** | 2.53% / 3.80% |
| Counterfactual Δ Std (`cf_std`, seeds state-dep.) | 0.0000 (`0/5`) | 0.0000 (`0/5`) | **0.2375 ± 0.0193 (`5/5`)** | 0.0800 ± 0.0146 (`5/5`) |
| Inverse Tool Top-1 (16-way / 15-named) | **84.0% / 85.9%** *(post-hoc)* | 77.8% / 79.8% *(joint)* | **84.5% / 86.4%** *(post-hoc)* | 78.5% / 80.6% *(joint)* |
| Causal Leakage Max Diff (all 5 seeds) | **0.0** (pass) | **0.0** (pass) | **0.0** (pass) | **0.0** (pass) |

*Scope boundaries & findings (`[measured]`):*
1. **Fixed-reference probe catches a latent-metric illusion in joint INTACT:** Adding a joint inverse-action head (`inverse_weight = 0.5`) lowers in-basis `dyn/pers` (`0.1496` vs `0.2525`) and inflates Stage 2 rank (`5.11` vs `2.94`), yet **degrades** fixed-BGE cosine (`0.839` vs `0.860`), Stage 1 text rank (`2.79` vs `4.19`), 4-way text ranking (`78.8%` vs `83.1%`), and 16-way inverse tool Top-1 (`77.8%` joint vs `84.0–84.5%` post-hoc probe on frozen JEPA latents).
2. **State-dependent counterfactuals vs. small-N ranking trade-off:** `nonlinear_gated` genuinely breaks linear counterfactual invariance (`cf_std = 0.2375` vs `0.0000`, `max_abs_dev = 2.0478`, `5/5` seeds) and lifts 332-way retrieval slightly (`2.35%` vs `1.57%` fixed-BGE R@1; `3.86%` vs `2.83%` learned R@1), but slightly trails `linear` on 4-way ranking (`79.8%` vs `83.1%` text; `82.4%` vs `86.4%` multiview) at `N = 1,068`. `linear` remains Jin 2's default head at current corpus scale.

### 4.5 Offline `ShortHopsGraph` Multi-Step Planning & Negative Controls (`[measured]`)

- **Protocol:** Train-only transition graph built from `93` train sessions / `1,068` transitions (`48` clusters, `658` directed edges in `41.6 ms` for `linear`; `679` edges in `45.2 ms` for `nonlinear_gated`; `58` observed tool bigrams across `14` tools), evaluated across `5` seeds against `direct_1step_greedy` and `open_loop_rollout` on session-ordered chains (`H = 2, 3, 4`: `n = 300, 269, 239`), exact-state chains (`n = 23, 14, 9`), and four negative-control suites.

| Suite / Horizon (`linear`, 5-seed mean) | Greedy Top-1 / Invalid | Open-Loop Top-1 / Invalid | `ShortHopsGraph` Selective Top-1 (`when_answered`) | `ShortHopsGraph` Overall Top-1 / Abstain / Invalid |
|---|---:|---:|---:|---:|
| Session-ordered `H = 2` (`n = 300`) | 44.2% / 6.9% | 44.5% / 6.3% | **49.9%** (`+5.4–5.7 pp`) | 38.9% / 22.1% / **0.0%** |
| Session-ordered `H = 3` (`n = 269`) | 39.9% / 8.8% | 41.1% / 8.6% | **47.2%** (`+6.1–7.3 pp`) | 37.0% / 21.7% / **0.0%** |
| Session-ordered `H = 4` (`n = 239`) | 38.4% / 8.1% | 40.6% / 7.3% | **44.3%** (`+3.7–5.9 pp`) | 34.5% / 22.3% / **0.0%** |
| Misleading neighbors (`n = 281`) | 85.4% / 14.6% | — | **100.0%** (`226.2/281` ans.) | 80.5% / 19.5% / **0.0%** |
| Unreachable controls (`50` OOD / `19` prec. / `50` prev-tool) | 0.0% abst. (100% inv. prec.) | — | — | **100.0% abstention** on all 3 controls |

*Scope boundaries & findings (`[measured]`):* Across both `linear` and `nonlinear_gated` (where greedy/open-loop incur `6.3–9.0%` invalid transitions on chains and `17.2%` on misleading neighbors), `ShortHopsGraph` **eliminates invalid transitions (`0.0%`)**, achieves **`100.0%` abstention on all 3 unreachable negative controls** and **`100.0%` Top-1 when answered on misleading neighbors**, and boosts selective precision by **`+4–7 pp` across `H = 2..4`** (`0.33–0.37 ms/query` for `linear`, terminal waypoint fixed-BGE cosine `0.888–0.890`). **Explicit trade-off:** `~22%` abstention lowers unconditional overall Top-1 below greedy and open-loop baselines.

### 4.6 External Research Evaluation: LeWM + SADL (`[measured]` / `[reported]`)

> **Separation from Jin 2's Deployed Model:** The three sub-studies below are an independent external research evaluation of upstream MIT-licensed visual world models — `lucas-maes/le-wm` (`8edfeb33`, `arXiv:2603.19312`), `zju3dv/SADL` (`dc19e236`, `arXiv:2611.21596`, PR #8), and the released `quentinll/lewm-pusht` checkpoint (`22b330c2`, `18.03M` params) — executed on Apple M1 Max unified memory / MPS (`PyTorch 2.14.1`, `transformers 4.57.6`, `stable-worldmodel 0.1.1`). They do **not** evaluate Jin 2's deployed Rust model.

1. **Sub-Study 1 — SADL PR #8 `--temporal-causal-bn` Leakage Verification (`[measured]`):** Default pooled BatchNorm leaks future frames into present `t=0` latents during training (`T=4`: `max_abs_diff = 1.061`, `grad_wrt_future = 0.359`; `T=8`: `0.694` / `0.202`; `5×3` sliding `pred_proj`: `1.043` / `0.120`; end-to-end `le-wm`: `0.894` projector / `0.475` `pred_proj`). Enabling `--temporal-causal-bn` eliminates **100%** of future-frame leakage (`1.061 → 0.0` `max_abs_diff`, `0.359 → 0.0` gradient; exact `0.0` across all train/eval tests).
2. **Sub-Study 2 — Released Upstream Checkpoint Evaluation: `quentinll/lewm-pusht` (`[measured]`):** Strict `state_dict` load verified (`18,034,478` params); evaluated **released upstream weights** (NOT the 80-step models from Sub-Study 3) via `CEMSolver` (`300 × 30`, `horizon=5`) on custom 10-episode online reachable `swm/PushT-v1` suites with **25-step reachable goals and a 50-step execution budget** (not directly comparable to 300-episode offline expert splits in LeWM/SADL papers `[reported]`):
   - **SmoothPush expert-scale (10 ep):** **`6/10` (`60.0%`)** success (mean final L2 `177.66`; amortized planning time **`70.53 ms/env step`**; mean recorded replan-call duration **`17.63 s`**, range `13.03–22.23 s`) vs **`0/10` (`0.0%`)** random (L2 `473.67`).
   - **WeakPolicy larger-action OOD (10 ep):** **`3/10` (`30.0%`)** success (mean final L2 `306.29`; amortized planning time **`94.94 ms/env step`**; mean recorded replan-call duration **`23.74 s`**, range `20.22–27.25 s`) vs **`1/10` (`10.0%`)** random (L2 `527.00`).
3. **Sub-Study 3 — Bounded 5-Seed Hidden-Variance Diagnostic (`[measured]` — explicitly NOT a full 100-epoch / full-dataset PushT reproduction):** Full `18.0M`-param ViT-Tiny/14 + projector + ARPredictor trained for `5` epochs (`80` optimizer steps/run, `batch_size = 32`, `sigreg_weight = 0.36` matching the explicit `λ·B` prefactor `0.36 × 32 = 0.09 × 128 = 11.52`, not full recipe equivalence) on `512` real `swm/PushT-v1` pixel windows (`112×112`, `T = 4`, `frameskip = 5`, seeds `0..4`, `400.2 s` total on MPS):

| Variant (5 seeds, 80 steps, 512 PushT windows) | Enc. Centered Energy | Enc. / Proj. Var Mean | Enc. Eff. Rank (`<15`) | Hidden-Var Criterion (`meanVar(H)<1e-3` & `meanVar(Z)>=1e-2`) | Mean Wall Time |
|---|---:|---:|---:|---:|---:|
| `lewm_baseline_bn` (pooled BN) | **0.0016%** | `1.6e-5` / `0.0378` (`~2,300×`) | 5.08 (`5/5`) | **5 / 5 (100%)** | 24.21 s |
| `lewm_sadl_causal_off` (SADL, causal BN OFF) | **33.51%** | `0.335` / `0.384` | 3.79 (`5/5`) | **0 / 5 (0%)** | 26.62 s (`+9.97%` vs base) |
| `lewm_sadl_causal_on` (SADL + PR #8 causal BN ON) | **38.78%** | `0.388` / `0.401` | 3.71 (`5/5`) | **0 / 5 (0%)** | **27.66 s** (`+3.89%` in SADL; `+14.25%` vs base) |

*Scope & takeaway (`[measured]`):* In `lewm_baseline_bn`, all `5/5` runs met the hidden-variance criterion (`meanVar(H) < 1e-3` and `meanVar(Z) >= 1e-2`, with `0.0016%` centered encoder energy while projector variance was roughly `2,300×` encoder variance: `0.0378` vs `1.6e-5`). SADL removed the hidden-variance criterion completely (`0/5`, raising centered encoder energy to `33.51%` causal OFF / `38.78%` causal ON), **while encoder effective rank remained low (`5.08 / 3.79 / 3.71`, all `5/5 < 15`)** — indicating recovery from a low-amplitude mean-dominated representation rather than broad spectral capacity recovery or downstream control improvement from those 80-step models. Enabling PR #8 `--temporal-causal-bn` removed 100% of training-time temporal leakage at `+3.89%` wall time within SADL (`26.62 s → 27.66 s`; `+14.25%` relative to the `24.21 s` baseline).

### 4.7 Open-Dataset Jin 2 Scaling (`SWE-bench/SWE-smith-trajectories`, MIT) (`[measured]`)

- **Receipt:** [`receipts/2026-12-15-open-science-jin-ablation.json`](./receipts/2026-12-15-open-science-jin-ablation.json) (`classification: "development_open_dataset_training_and_reproduction"`, `qualification: "not_qualified"`).
- **Open Corpus & License Hygiene:** `18,000` causal agent transitions across `1,012` sessions and `118` repositories from **`SWE-bench/SWE-smith-trajectories`** (**MIT**, shard `data/tool-00000-of-00008.parquet`; dataset SHA-256 `5f6719cfd8f4ff56...`), encoded with frozen **`BAAI/bge-small-en-v1.5`** (**MIT**, `text = 384d`, `structured = 384d`, `action = 400d`). Strict zero-overlap provenance split (`10,706` train / `3,642` dev / `3,652` test; `0` shared sessions across all split pairs), `3` seeds (`17, 23, 42`), `1,200` optimizer steps, verified causal temporal leakage bound `<= 1.55e-6` (`0.0` structural split leakage).

| Variant (`3`-seed mean, `3,652` held-out 4-way cases, `25%` chance) | Params | 4-Way Top-1 (`↑`) | 4-Way Top-2 (`↑`) | `dyn/zero` (`↓`) | Latent Rank (`↑`) | Enso-16d Rank (`↑`) | Py↔Rs Max Diff (`↓`) | CPU Step (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_linear_d32` | 38,496 | 43.45% | 71.82% | 0.9617 | 13.62 / 32 (42.6%) | — | `1.79e-7` | 0.032 |
| `opt_linear_lin_dyn_d32_enso16` | 38,496 | 46.86% | 75.47% | 0.8096 | 19.24 / 32 (60.1%) | 13.93 / 16 | `2.38e-7` | 0.303 |
| `opt_resmlp_d16_native` | 21,200 | 49.80% | **78.38%** | 0.8803 | 14.76 / 16 (92.3%) | 14.56 / 16 | `2.68e-7` | 0.047 |
| **`opt_resmlp_lin_dyn_d32_enso16`** | **47,008** | **50.72%** (`+3.86 pp` vs lin) | **78.01%** | 0.9287 | 28.78 / 32 (89.9%) | 15.04 / 16 | `4.10e-7` | **0.063** |
| **`opt_resmlp_mlp_dyn_d32_enso16`** *(nonlinear dyn)* | **76,864** | **50.03%** (`+3.17 pp` vs lin) | 77.26% | **0.5176** | **29.00 / 32 (90.6%)** | **15.28 / 16** | `4.77e-7` | 0.162 |

*Key scaling finding (`[measured]`):* Whereas linear heads led at small corpus scale (`N = 1,068`, Section 4.4), scaling `10×` to `10,706` MIT open-dataset training transitions triggers a clean **ResMLP scaling crossover**: `opt_resmlp_lin_dyn_d32_enso16` reaches **`50.72%` Top-1 / `78.01%` Top-2** (`+3.86 pp` over optimized linear), and the nonlinear interaction dynamics head (`opt_resmlp_mlp_dyn_d32_enso16`) reaches **`50.03%` Top-1** with the strongest zero-action separation (**`dyn/zero = 0.5176`**), highest latent rank (**`29.00 / 32`**, `90.6%`), predicted-state rank `29.15 / 32`, and Enso-16d rank **`15.28 / 16`**, all within **`<= 4.77e-7`** Python↔Rust parity across 10/10 fresh-process checks.

### 4.8 Batch B Visual World-Model Reproduction (ROCm GPU) & Jin 1 vs Jin 2 vs LeWM Head-to-Head (`[measured]`)

- **External Open-License Reproduction (ROCm `gfx1151`, `PyTorch 2.12 ROCm 7.13`, MIT `lucas-maes/le-wm` `@ 8edfeb33` + MIT `quentinll/lewm-pusht` + MIT `zju3dv/SADL` `@ dc19e236` on MIT `swm/PushT-v1`):**
  - **Released Checkpoint CEM Planning (`quentinll/lewm-pusht`, `18.03M` params, `12` episodes, `horizon=4`, `128` samples):** reduces mean final goal distance by **`-46.26%`** (`240.48 px → 129.23 px`), achieving **`25.0%`** `<25 px` block success (`83.3%` episodes improved) vs Random **`0.0%`** (`262.25 px`, `-9.05%`).
  - **`SADL PR #8` `--temporal-causal-bn` Causality Proof:** default pooled BatchNorm leaks future frames into `t=0` (`max_abs_diff = 1.8319`, `grad_norm = 14.1606`); enabling `--temporal-causal-bn` reduces future-to-present leakage to exact **`0.0`** (`max_abs_diff = 0.0`, `grad_norm = 0.0`).
  - **Matched 80-Step GPU Collapse Diagnostic (`batch_size = 16`, `temporal_causal_bn = True`):** adding `SADL` `CanonicalCapacityMatching` prevents early encoder collapse — **`56×` higher encoder std** (`0.1511` vs SIGReg-only `0.0027`), **`17.5×` better `scale_rmse`** (`1.618` vs `28.297`), `rank(H) = 2.12` vs `1.52`, and `rank(Z) = 2.54` vs `1.24`. *(Development collapse diagnostic, not a full-epoch PushT control reproduction.)*

**Head-to-Head Model Family Comparison (`[measured]`):**

| Model Family | Modality / Action-Cond. | Params | Latent Dim / Eff. Rank | Single-Step Latency | Headline Measured Result |
|---|---|---:|---:|---:|---|
| **Jin 1** (`jepa/jepa.py` `ViTJepa`, PyTorch ROCm) | PushT RGB `112×112`, no | 4.15M | 192 / 25.92 (13.5%) | `1.148 ms` (ROCm) | Held-out masked MSE `0.4147`, state probe `R² = -0.0146` |
| **Jin 1 Native Rust** (`hanzoai/ml#138` `ijepa.rs`, MIT/Apache-2.0) | RGB `224×224` ViT-B/14, no | ViT-B/14 | 768 / — | **`9.18 ms`** (Metal F16 step) | **`185.5×`** Metal F32 vs CPU encoder speedup (`15.22 ms` vs `2822.97 ms`); HF parity `max_abs = 7.15e-7` |
| **Jin 2** (`opt_resmlp_lin_dyn_d32_enso16`, 18k MIT SWE-smith) | Frozen BGE text+struct, **yes** (`400d`) | **47,008** | 32 / **28.78 (89.9%)** | **`0.063 ms`** (CPU) | **`50.72%` Top-1 / `78.01%` Top-2**, Enso-16d rank `15.04/16`, Py↔Rs `<= 4.10e-7` |
| **Jin 2** (`opt_resmlp_mlp_dyn_d32_enso16`, nonlinear dyn) | Frozen BGE text+struct, **yes** (`400d`) | **76,864** | 32 / **29.00 (90.6%)** | **`0.162 ms`** (CPU) | **`50.03%` Top-1**, `dyn/zero = 0.5176`, Enso-16d rank **`15.28/16`**, Py↔Rs `<= 4.77e-7` |
| **LeWM Released** (`quentinll/lewm-pusht`, MIT) | PushT RGB `224×224`, **yes** (`10d`) | 18.03M | 192 / 25.44 (13.3%) | `3.976 ms` (ROCm) | CEM goal distance **`-46.26%`** (`240.5 → 129.2 px`), `25.0%` `<25 px` vs Random `0.0%` |
| **LeWM + SADL** (80-step causal-BN diagnostic, MIT) | PushT RGB `224×224`, **yes** (`10d`) | 18.03M | 192 / 2.54 (1.3%) | `3.976 ms` (ROCm) | **`56×` higher encoder std** (`0.151` vs `0.0027`), **`17.5×` better `scale_rmse`** (`1.618` vs `28.297`) |

### 4.9 Public Stack Convergence: Kai 2 Calibration, INTACT Proposals, Engine Semantic Memory & Sekai 1 Short Hops (`[measured]`)

All results below are `[measured]` development receipts (`qualification: "not_qualified"` pending independent production qualification):

- **Kai 2 Held-Out Calibration & INTACT Discrete Action Proposal Head (`hanzo.jin.action_proposal.v1`):** Temperature scaling and margin/probability abstention thresholds fit strictly on a disjoint held-out dev split reduce **`NLL -77.5%`** and **`ECE -68.0%`** while keeping raw latent distances explicitly tagged `latent_rmse_uncalibrated`, discrete action proposals tagged `latent_action_logit_uncalibrated` with `execution_verified: false`, and mandatory `__jin_abstain__`.
- **Engine Semantic Memory Retrieval (`hanzoai/engine#307/#308/#309`, frozen base weights):** On a zero-overlap held-out memory benchmark (`n = 20` queries, `20` authorized bank entries), replacing lexical matching with Jin-projected semantic encoding (`hanzo.jin.encoder_projection.v1`, Arm A2) lifts **`R@1` from `0.600 → 0.900`** (`R@3 0.750 → 0.950`, `MRR@3 0.675 → 0.925`), eliminates action/state polarity confusion (**`Confusion@3: 0.300 → 0.000`**), preserves `ExactSym@1 = 1.000`, and emits bounded (`<= 16 KiB`) untrusted `hanzo.jin.zen_evidence.v1` envelopes.
- **Sekai 1 Active Inference Short Hops (`hanzo.sekai.plan.v1`):** Composing Jin 2 dynamics with sparse local belief-graph active inference solves **`4/4`** `5–10` hop development pipelines with **`0.0%` invalid transitions** vs **`0/4`** for the greedy 1-step baseline, strictly preserving `score_semantics: "latent_rmse_uncalibrated"`, `execution_verified: false`, and `route_override: false`.

---

## 5. Public Wire Contracts (`[in the code]`)

All seven public wire contracts are defined in JSON Schema (Draft 2020-12) under the MIT license using stable `v1` wire identifiers:

| Schema | Identifier | Purpose |
|---|---|---|
| [`schemas/jin-state.v1.schema.json`](./schemas/jin-state.v1.schema.json) | `hanzo.jin.state.v1` | Observed or predicted latent state vector (`1..=4096` dims) |
| [`schemas/jin-ranking.v1.schema.json`](./schemas/jin-ranking.v1.schema.json) | `hanzo.jin.ranking.v1` | Bounded one-step (`horizon: 1`) candidate ranking (`1..=64` candidates) |
| [`schemas/jin-enso-advice.v1.schema.json`](./schemas/jin-enso-advice.v1.schema.json) | `hanzo.jin.enso_advice.v1` | Uncalibrated latent features for Enso 1 (`route_override: false`) |
| [`schemas/jin-kai-decision-request.v1.schema.json`](./schemas/jin-kai-decision-request.v1.schema.json) | `/v1/decisions` | Typed Kai choice request with `__jin_abstain__` and `execution_verified: false` |
| [`schemas/jin-zen-evidence.v1.schema.json`](./schemas/jin-zen-evidence.v1.schema.json) | `hanzo.jin.zen_evidence.v1` | Bounded (`<= 16 KiB`) untrusted prediction payload for Zen |
| [`schemas/hanzo.jin.action_proposal.v1.schema.json`](./schemas/hanzo.jin.action_proposal.v1.schema.json) | `hanzo.jin.action_proposal.v1` | INTACT-inspired discrete typed tool-action proposal envelope (`execution_verified: false`) |
| [`schemas/hanzo.sekai.plan.v1.schema.json`](./schemas/hanzo.sekai.plan.v1.schema.json) | `hanzo.sekai.plan.v1` | Sekai 1 Active Inference Short-Hops plan envelope (`model_id: "sekai-1"`, `dynamics_model_id: "jin-2"`, `execution_verified: false`, `route_override: false`) |

---

## 6. Limitations, Qualification Status & Roadmap

- **Intended use:** Producing structured, scope-bound one-step latent predictions and passing them cleanly into Enso 1, Kai 2, and Zen 7 without leaking tenant scope or misrepresenting latent RMSE as probability.
- **Current limitations (`[in the code]` / `[measured]`):**
  - Default one-step residual dynamics are linear and additive (`z_t + W_s z_t + W_a a_t + b`); while `nonlinear_gated` (`[measured]`) breaks counterfactual invariance (`cf_std = 0.2375`), it slightly trails `linear` on 4-way ranking (`79.8%` vs `83.1%`) at small corpus scale (`N = 1,068`). On the larger `18,000`-transition MIT `SWE-bench/SWE-smith-trajectories` benchmark (Section 4.7), residual MLP heads overtake linear (`50.72%` vs `46.86%` Top-1) and nonlinear interaction dynamics reaches `50.03%` Top-1 with `dyn/zero = 0.5176` and `29.00/32` rank.
  - Latent distances are uncalibrated RMSE values in a checkpoint-specific basis; fixed-reference probes are required to detect basis illusions (as shown by joint INTACT).
  - Offline `ShortHopsGraph` planning eliminates invalid transitions (`0.0%`) at a `~22%` abstention cost lowering unconditional Top-1; Sekai 1 Active Inference Short Hops (`hanzo.sekai.plan.v1`) solves `4/4` `5–10` hop development pipelines (`0.0%` invalid vs `0/4` greedy), while live multi-step execution remains outside Jin 2 and `not_qualified`.
  - All currently evaluated bundles remain `classification: "development"` (`qualification: "not_qualified"`).
- **Roadmap (`[proposed]`):**
  - Versioned latent projection/retraining adapter for **Enso 1** shadow-to-live counterfactual holdout gating.
  - Scaling `nonlinear_gated` predictors to larger trajectory corpora (`N >> 1,068`) and integrating frozen dense visual encoders (e.g., V-JEPA 2.1 / SADL-stabilized causal-BN backbones) evaluated strictly against the Jin 2 linear baseline with fixed-reference probes.
  - **Jin 2 ↔ Sekai 1** live integration composing Jin 2 one-step latent predictions and `ShortHopsGraph` feasibility gating into sparse local belief graphs for simulation-only active inference.

---

## 7. Links

- **Jin 2 White Paper (PDF):** [`papers/hanzo-jin-whitepaper.pdf`](./papers/hanzo-jin-whitepaper.pdf)
- **Hanzo Research Papers:** [papers.hanzo.ai](https://papers.hanzo.ai)
- **Zen Open-Weight Models:** [huggingface.co/zenlm](https://huggingface.co/zenlm)
- **Canonical API Endpoint:** `https://api.hanzo.ai`
- **Kai Decision Cookbook:** [github.com/hanzoai/kai](https://github.com/hanzoai/kai)
- **Documentation:** [docs.hanzo.ai](https://docs.hanzo.ai)
- **Research Contact:** [research@hanzo.ai](mailto:research@hanzo.ai) · **Developer Support:** [dev@hanzo.ai](mailto:dev@hanzo.ai)
