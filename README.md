# Jin

**A small predictive latent component for Enso, Kai, and Zen.** Jin learns
multimodal state representations and action-conditioned predictions from frozen,
versioned feature caches. Python fits the heads; Rust loads exact artifacts and
produces typed advice without Python, a GPU, network access, or action execution.

Development resumed on December 15, 2026. The original image JEPA experiments in
`jepa/` remain historical research. The earlier proposed diffusion/MoE framework
was never implemented; this update does not claim otherwise. See the historical
[archive record](ARCHIVED.md) and [original README](https://github.com/hanzoai/jin/blob/1526602aef0225c4a8c9a7eb8ebb06435a849a5d/README.md).

## What is implemented

| Component | Current behavior |
|---|---|
| Frozen-feature model | Affine projection for each of 2–16 modalities into a shared latent space |
| Predictive dynamics | One residual step, `z_next = z + W_state z + W_action action + bias` |
| Learning | Same-state view agreement, separate future-state prediction, variance/covariance regularization; optional sliced-Gaussian ablation |
| Mathematical baseline | Closed-form orthogonal cross-space alignment, with train-only correspondences |
| Data discipline | Encoder/preprocessing hashes; provenance-group splits; current/future state overlap checks; private project binding |
| Native runtime | SHA-pinned JSON artifact admission, projection, prediction, bounded candidate ranking |
| Consumer adapters | Enso feature advice, actual Kai typed-question request shape, bounded unverified evidence for Zen |
| Qualification | Default rejection of development bundles; a qualified label also requires an independently approved receipt digest |
| Reproducibility | CPU fitting smoke, recorded controls, Python/native parity, native Factory qualification recipe |

There is **no pretrained language/vision Jin checkpoint**, live routing change,
foundation-weight edit, RL run, long-horizon planner, or general model-quality
claim in this update. The fitted smoke head has 288 parameters and synthetic
linear observations. Its purpose is to prove the implementation and artifact
handoff before fitting on authorized real trajectories.

## How this uses current JEPA research

Research reviewed through December 15, 2026:

- [Platonic representations with JEPAs](https://arxiv.org/abs/2610.39302)
  motivates pairing separate observations of the **same state**. Our dataset
  keeps those pairs separate from `(state, action, next_state)` dynamics. The
  paper's cross-modal alignment results do not imply general LLM superiority.
- [VICReg](https://arxiv.org/abs/2105.04906) supplies the established
  variance/covariance baseline. [LeJEPA](https://arxiv.org/abs/2511.08544) and
  [EB-JEPA](https://arxiv.org/abs/2602.03604) motivate the optional clean-room
  sliced-Gaussian characteristic-function regularizer. This finite approximation
  is labeled SIGReg-inspired, not an exact reproduction or an isotropy proof.
- [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) adds dense and intermediate-layer
  supervision for image/video features. Its encoder family is a candidate frozen
  feature source; this repository does not load it or reproduce its training.
- [Short Hops, Long Plans](https://arxiv.org/abs/2612.11606) and
  [Preplay](https://arxiv.org/abs/2612.21260) reinforce the distinction between
  latent proximity and executable transitions. Jin ranks only bounded one-step
  candidates; future graph planning needs observed transitions, feasibility
  verification, task evaluation, and separate execution authorization.

The current dynamics are **linear and additive**. They cannot express arbitrary
state-dependent action effects. Frozen-feature heads are the inexpensive first
experiment; deeper predictors and dense visual features should earn their cost
against the existing baseline.

## Run locally

Rust requires a current stable toolchain. The qualification recipe pins Rust
1.100.1 and Python 3.12.16. For Linux CPU-only fitting:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
.venv/bin/python -m pip install -e '.[test]'
cargo test --workspace --locked
cargo build --locked -p hanzo-jin-cli
.venv/bin/python -m pytest -q
.venv/bin/python -m hanzo_jin.smoke --output runs/first-smoke --steps 400 --seed 17
.venv/bin/python scripts/check_native_parity.py --bundle runs/first-smoke/bundle.json --case runs/first-smoke/parity_case.json --binary target/debug/jin --output runs/first-smoke/native-parity.json
```

On macOS use the platform Torch wheel (`torch==2.9.1`, without `+cpu` or the
Linux CPU index). The small fitting pipeline explicitly runs on CPU. Setup may
fetch public dependencies; training and inference do not fetch model weights.
Run directories must be new or empty, so previous receipts are not overwritten.

The ablation is reproducible with
`--regularizer sliced_gaussian --output runs/gaussian-smoke`.

### Fit authorized cached features

```bash
.venv/bin/python -m hanzo_jin.train --dataset /path/to/authorized-feature-dataset.json --output runs/feature-fit --latent-dim 32 --steps 400 --cpu-threads 1
```

The generic trainer fits only the heads, writes measured receipts, and exports a
development bundle. It does not copy the raw feature dataset into its output.
The caller must authorize data access and choose a suitable action encoding.

Dataset schema `hanzo.jin.dataset.v1` requires:

- `classification`: `synthetic`, `public`, or `private`.
- `action_schema` and `feature_spaces` with exact encoder and preprocessing
  SHA-256s, a versioned feature schema, and dimensions.
- Episodes with unique `episode_id`, `provenance_group`, `scope`,
  `source_sha256`, `state_sha256`, and same-state modality `views`.
- Each `transition` has an action vector, `next_state_sha256`, and `next_views`.

The same source or current/future state cannot cross provenance groups. Whole
groups stay in one split. A private dataset is restricted to one organization
and project; that scope is persisted in its native bundle and enforced during
inference. A schema validator cannot establish consent, verify that views depict
the same state, or detect every semantic duplicate. The data producer and host
remain responsible for those checks. `synthetic_dataset()` in
[smoke.py](src/hanzo_jin/smoke.py) is a complete runnable schema example.

## Native integration contract

Rust consumers use `hanzo-jin-core`. `jin` is an offline stdin/stdout runner:

```bash
target/debug/jin project --bundle runs/first-smoke/bundle.json --bundle-sha256 ACTUAL_64_HEX_DIGEST --org synthetic --project jin-smoke --allow-development < observation.json
```

The host supplies trusted artifact pins and authenticated scope **separately**
from request JSON. `--org` and `--project` are host context, not an authentication
system. Loading a private artifact under a different project is denied even if
the request and latent-state labels are changed to match that other project.

Commands: `inspect`, `project`, `predict`, `rank`, `enso`, `kai`, `zen`.
`rank` additionally requires the host's `--allowed-candidates ID,ID`. It admits
at most 64 candidates. Distance is labeled `latent_rmse_uncalibrated`; no
probability, reachability, permission, or success claim is implied.

| Consumer | Implemented payload | Required consumer work before enabling |
|---|---|---|
| **Enso** | `hanzo.jin.enso_advice.v1`, latent features, `route_override: false`, `calibration_status: uncalibrated` | Wire a matching versioned feature provider into routing; fit/calibrate a consumer on real outcomes; shadow-test cost, latency and success against current routing |
| **Kai** | `/v1/decisions` body with `model: kai`, `state`, typed `questions`, candidate descriptions and an abstention label | Supply verified task context and policy-filtered candidates; validate the returned choice; retain separate action authorization |
| **Zen** | `hanzo.jin.zen_evidence.v1`, bounded JSON marked `unverified_prediction` | Attach as untrusted tool/retrieval evidence with source context; verify any resulting factual or execution claim |

These helpers construct payloads; they **do not call the live consumers**. The
current Enso hash-feature path is not automatically compatible with Jin vectors.
Kai must receive interpretable candidate descriptions, not arbitrary latent
numbers disguised as decisions. Zen remains responsible for generation.

No endpoints, cloud routes, local-only settings, provider credentials, tools,
robotics controls, or business workflows are modified by the runtime. For private
data, a host must enforce local-only and egress policy as well as artifact scope.
Hashes detect changed bytes; they are not signatures or proof of who produced
the data. Even a `qualified` artifact is admitted only when a trusted operator
has separately approved the exact qualification receipt.

## Measured development evidence

The committed [development fixtures](examples/development/README.md) record two
actual 400-update CPU runs on 512 synthetic samples, split by provenance into
304 training / 100 development / 108 test examples. The trainable head contains
288 parameters. No pretrained encoder was loaded and no foundation weights were
modified.

| Same-checkpoint held-out diagnostic | Default variance/covariance | Sliced-Gaussian ablation |
|---|---:|---:|
| Cross-view recall @1 / 108 candidates | 100% | 100% |
| Prediction MSE / persistence MSE | 0.003705 | 0.001730 |
| True-action / zero-action MSE | 0.000710 / 0.191777 | 0.000195 / 0.112588 |
| Shuffled-action MSE | 0.366946 | 0.205719 |
| Minimum per-modality effective rank / 8 | 6.698 | 4.255 |
| Maximum observed Python/native absolute error | 1.20e-7 | 1.79e-7 |

These numbers establish fitting and export mechanics in a deliberately simple
linear world. They are not real image/text retrieval, routing, decision, language,
or production benchmarks. MSE before/after training uses different latent bases
and scales; use the same-checkpoint controls above. The Gaussian ablation retains
less effective rank, so the variance/covariance baseline remains the default.

## Qualification and next integration steps

Native Factory uses [hanzo.yml](hanzo.yml) and
[.hanzo/workflows/cicd.yml](.hanzo/workflows/cicd.yml); GitHub runs the same recipe
as a distribution mirror. The recipe provisions Rust/Python, checks an installed
wheel, runs nonempty Rust/Python suites, fits a CPU smoke head, and verifies the
export in fresh native processes. It defines no release or deployment job.

The remaining model gates are concrete:

1. Pin licensed frozen text and visual encoders, exact preprocessing, and an
   authorized same-state/transition corpus. Reuse existing encoders before
   introducing new model residency or changing Zen's release artifacts.
2. Fit and evaluate on disjoint real provenance groups. Compare original frozen
   features, closed-form alignment, and fitted heads; retain collapse, shuffled
   views/actions, persistence, and out-of-domain controls.
3. Shadow Enso with a versioned feature provider and fit its calibration. Measure
   actual task success, abstention, cost, p50/p95 latency, and private-data isolation.
4. Replay Kai decisions and Zen tool tasks end to end. Predictions may guide
   proposals; permission and execution receipts remain independently checked.
5. Run native Metal/CUDA/ROCm host acceptance where used, approve a pinned
   qualification receipt, then enable through Hanzo CD with rollback.

V-JEPA 2.1 feature extraction, nonlinear dynamics, intermediate-layer prediction,
sparse trajectory graphs, inverse dynamics, and Preplay-style feasibility are
future ablations. None is claimed implemented by the one-step baseline.

## License and history

MIT; preserve [LICENSE](LICENSE) and original attribution. New code is independent
of the noncommercial LeJEPA reference implementation. No external checkpoints or
datasets are bundled. Each future encoder/checkpoint requires its own license,
source revision, and preprocessing manifest.
