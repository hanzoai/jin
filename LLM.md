# Jin contributor context

## Current scope — December 15, 2026

`hanzoai/jin` resumed at the user's explicit request. It now contains a small,
frozen-feature JEPA-inspired fitting pipeline and an offline native Rust runtime
ready for consumer integration work. The old diffusion-transformer MoE framework
was aspirational and never implemented. Do not describe it as existing.

- `src/hanzo_jin/`: strict data/split contract, cross-space orthogonal baseline,
  affine multimodal heads, residual action dynamics, regularizers, bounded CPU
  fitting, exact-byte development export, measured smoke receipts.
- `crates/jin-core/`: immutable native artifact admission, projection/prediction,
  one-step candidate ranking, Enso/Kai/Zen payload helpers.
- `crates/jin-cli/`: offline JSON stdin/stdout runner; no HTTP server.
- `scripts/check_native_parity.py`: real subprocess parity and rejection checks.
- `scripts/ci.sh`, `hanzo.yml`, `.hanzo/workflows/`: native Factory qualification.
- `examples/development/`: explicitly synthetic development bundles and receipts.
- `jepa/`, `papers/`, `config/`: preserved legacy research; not imported by the
  new package and not qualified for production.

Package names: Python `hanzo-jin` / import `hanzo_jin`; Rust `hanzo-jin-core` /
import `hanzo_jin_core`; native executable `jin`.

## Scientific invariants

Same-state observations are alignment pairs. Future states are separate
action-conditioned prediction targets. Never train action effects away by treating
them as equivalent views. Cached inputs are detached; only the small heads train.
Default variance/covariance and optional SIGReg-inspired sliced-Gaussian losses
are clean-room implementations, not exact LeJEPA/V-JEPA reproductions.

The dynamics are linear additive. Synthetic runs intentionally fit that family
and prove mechanics only. Raw latent MSE across changing checkpoints is not a
matched quality comparison. Evaluate within-checkpoint persistence, zero-action
and shuffled-action controls, retrieval, and **per-modality centered** variance
and effective rank. Pooled modality offsets can otherwise hide collapse.

Reviewed research: Platonic JEPA 2610.39302, V-JEPA 2.1 2603.14482,
LeJEPA 2511.08544, EB-JEPA 2602.03604, Short Hops 2612.11606,
Preplay 2612.21260. The December planning work motivates bounded predictions and
future graph/feasibility experiments; latent distance is not reachability.
References and implementation distinctions are in README.md.

## Privacy and authority

- Private feature datasets and bundles are bound to one org/project. The host
  authorizes source access; self-declared metadata is not authentication.
- Group all sources, forks, current and future state identities together across
  data splits. Structural hashes do not prove semantic independence.
- Host-authorized scope, artifact digests, allowed candidate IDs and qualification
  receipts must be supplied separately from untrusted inference requests.
- Native metadata is not signed evidence an encoder executed. A qualified label
  alone never grants production admission. Exporters always emit development.
- Enso gets uncalibrated feature advice, Kai gets interpretable typed questions,
  Zen gets bounded unverified evidence. No helper authorizes or executes actions.
- Current Enso hash features require actual integration and calibration; do not
  claim the payload helper already changes live routing.
- Honor local-only and tenant isolation in the embedding host; never publish
  private traces, feature rows, tokens, or paths in fixtures/receipts.

## Verification

Run Rust tests/clippy, Python tests, then a fresh CPU smoke plus native parity.
`bash scripts/ci.sh` is the complete pinned Linux CPU Factory recipe. Its Python
socket guard prevents accidental Python egress, not arbitrary OS network access.
Public dependency setup needs network; runtime fitting does not download models.

Training receipts pin sources, data and split bytes; native receipts pin bundle,
fixture and executable. Elapsed times vary by host and are not performance claims.
An accepted PR is not a trained foundation model, native CI qualification, deployment,
or task-quality improvement. Keep those evidence states separate.

## Rules

- ALWAYS update LLM.md with significant discoveries.
- NEVER commit symlinked files (CLAUDE.md, etc.).
- NEVER create random summary files; update this file or a specific API/test doc.
- Native Factory is authoritative; GitHub is the distribution mirror.
- No production activation until exact artifacts pass independently approved gates.
