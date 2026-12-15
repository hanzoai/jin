# Synthetic development fixtures

These are actual small fitted heads and raw development receipts from the
December 15, 2026 implementation run. They are committed to make the native
handoff independently replayable, **not as a pretrained Jin model release**.
The modality labels `text` and `image` denote noisy synthetic linear views;
no text, image, pretrained encoder, private trajectory, or external service was
used. Both runs performed 400 AdamW updates on 288 head parameters, on one CPU
thread. Foundation-model optimizer steps and RL steps are zero.

| Run | Exact bundle SHA-256 |
|---|---|
| Variance/covariance default | `33f327981c6f930f75aac37aca4501986cc54401558e128a19c4b015d0db68c3` |
| Sliced-Gaussian ablation | `bcdaf4c4659db13eff0c759196089295f8fabaaa3c9a7b309610525caba77628` |

[manifest.json](manifest.json) hashes every included file. Each bundle additionally
pins the exact training-receipt bytes and canonical data/split digests. The training
receipt includes hashes of the source files used. The native receipt pins the
local executable that was tested; a locally rebuilt executable can have a different
hash. A hash identifies bytes, not an independent endorsement or signature.

Replay the exported default head in fresh native processes:

```bash
cargo build --locked -p hanzo-jin-cli
python3 scripts/check_native_parity.py --bundle examples/development/variance-covariance/bundle.json --case examples/development/variance-covariance/parity_case.json --binary target/debug/jin --output runs/replayed-native-parity.json
```

The check exercises actual projection, dynamics, ranking, typed consumer payloads,
and rejection of unqualified artifacts, wrong project scope, and wrong encoders.
It makes no network calls. Neither live Enso/Kai/Zen nor a GPU was tested here.
Private artifact scope is also covered by the native unit and CLI process tests.

Reproduce fitting with `python -m hanzo_jin.smoke --output runs/new-default` or
add `--regularizer sliced_gaussian`. The generator rebuilds the full synthetic
dataset; it is not copied into this directory. Whole provenance groups remain in
one of 304 training / 100 development / 108 test samples. Current and future
state digests are checked for cross-group overlap.

Elapsed times and training-receipt hashes vary across runs because time is
measured. That also changes bundle hashes, since bundles bind their receipts.
The source/seed/config and actual numerical diagnostics are recorded; no
cross-machine bitwise reproducibility is promised.

The optional Gaussian run has lower effective rank than the default. Neither
its smaller MSE nor both runs' perfect retrieval on this simple fixture implies
real-world superiority. Before/after raw MSE spans changing latent coordinates;
the evaluation receipts therefore include same-checkpoint persistence,
zero-action, and shuffled-action controls and per-modality collapse diagnostics.
All artifacts remain `development`, with no qualification receipt approved.
