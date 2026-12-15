#!/usr/bin/env bash
# Native Factory gate. Setup may fetch public dependencies; evaluation is offline.
set -euo pipefail
umask 077

JIN_CI_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$JIN_CI_ROOT"
readonly JIN_CI_ROOT
readonly JIN_RUST_TOOLCHAIN=1.100.1
readonly JIN_PYTHON_VERSION=3.12.16
readonly JIN_UV_PIN=0.13.15
readonly JIN_CI_STATE="$JIN_CI_ROOT/.ci-state"
readonly JIN_CI_ARTIFACTS="$JIN_CI_ROOT/ci-artifacts"
mkdir -p "$JIN_CI_STATE" "$JIN_CI_ARTIFACTS"

# Never install toolchains, caches or model state into a runner owner's home.
export CARGO_HOME="$JIN_CI_STATE/cargo"
export RUSTUP_HOME="$JIN_CI_STATE/rustup"
export CARGO_TARGET_DIR="$JIN_CI_STATE/target"
export RUSTUP_TOOLCHAIN="$JIN_RUST_TOOLCHAIN"
export CARGO_BUILD_JOBS=2
export RUSTC_WRAPPER=
export PIP_CACHE_DIR="$JIN_CI_STATE/pip-cache"
export UV_CACHE_DIR="$JIN_CI_STATE/uv-cache"
export UV_PYTHON_INSTALL_DIR="$JIN_CI_STATE/python"
export XDG_CACHE_HOME="$JIN_CI_STATE/cache"
export TORCH_HOME="$JIN_CI_STATE/cache/torch"
export HF_HOME="$JIN_CI_STATE/cache/huggingface"
export TMPDIR="$JIN_CI_STATE/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$JIN_CI_STATE/bin"
export PATH="$CARGO_HOME/bin:$JIN_CI_STATE/bin:$PATH"

fail() { printf '::error::%s\n' "$*" >&2; exit 1; }
group() { printf '\n::group::%s\n' "$1"; }
endgroup() { printf '::endgroup::\n'; }

group 'Public dependency setup (CPU only)'
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] ||
  fail 'This qualification recipe targets the linux-amd64 Factory runner.'
command -v cc >/dev/null 2>&1 || fail 'The runner needs a C linker (cc).'
command -v curl >/dev/null 2>&1 || fail 'The runner needs curl for Rust setup.'

# Rust-less Factory containers used to pass only repository-file checks. Bootstrap
# explicitly, pin the compiler, and provision rustfmt/clippy as well as cargo.
if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
  curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs \
    -o "$JIN_CI_STATE/rustup-init.sh"
  sh "$JIN_CI_STATE/rustup-init.sh" -y --no-modify-path \
    --profile minimal --default-toolchain none
fi
rustup toolchain install "$JIN_RUST_TOOLCHAIN" --profile minimal \
  --component rustfmt --component clippy
cargo fetch --locked

# The official versioned installer supports unmanaged CI installations: no shell
# profile/environment modifications, with self-updates disabled.
# https://docs.astral.sh/uv/getting-started/installation/
# https://docs.astral.sh/uv/reference/installer/#unmanaged-installations
JIN_UV="$(command -v uv || true)"
JIN_UV_VERSION=
if [[ -n "$JIN_UV" ]]; then
  read -r JIN_UV_PROGRAM JIN_UV_VERSION JIN_UV_BUILD < <("$JIN_UV" --version) || true
fi
if [[ "$JIN_UV_VERSION" != "$JIN_UV_PIN" ]]; then
  curl --proto '=https' --tlsv1.2 -fsSL \
    "https://astral.sh/uv/$JIN_UV_PIN/install.sh" \
    -o "$JIN_CI_STATE/uv-install.sh"
  UV_UNMANAGED_INSTALL="$JIN_CI_STATE/bin" UV_NO_MODIFY_PATH=1 \
    sh "$JIN_CI_STATE/uv-install.sh"
  JIN_UV="$JIN_CI_STATE/bin/uv"
fi
readonly JIN_UV
read -r JIN_UV_PROGRAM JIN_UV_VERSION JIN_UV_BUILD < <("$JIN_UV" --version)
[[ "$JIN_UV_PROGRAM" == uv && "$JIN_UV_VERSION" == "$JIN_UV_PIN" ]] ||
  fail "Expected uv $JIN_UV_PIN after setup."
if [[ ! -x "$JIN_CI_STATE/venv/bin/python" ]]; then
  "$JIN_UV" --no-config venv --python "$JIN_PYTHON_VERSION" --seed "$JIN_CI_STATE/venv"
fi
readonly JIN_PYTHON="$JIN_CI_STATE/venv/bin/python"
"$JIN_PYTHON" -c 'import sys; assert sys.version_info[:3] == (3, 12, 16), sys.version'
"$JIN_PYTHON" -m pip install --disable-pip-version-check \
  --index-url https://pypi.org/simple \
  pip==25.3 setuptools==80.9.0 wheel==0.45.1 build==1.3.0 \
  numpy==2.3.5 pytest==8.4.2
# The CPU index and +cpu wheel prevent a multi-gigabyte CUDA dependency install.
"$JIN_PYTHON" -m pip install --disable-pip-version-check \
  --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
"$JIN_PYTHON" -m pip check
"$JIN_PYTHON" -m pip freeze --all > "$JIN_CI_ARTIFACTS/python-environment.txt"
{
  git rev-parse HEAD
  rustc --version
  cargo --version
  "$JIN_UV" --version
  "$JIN_PYTHON" --version
} > "$JIN_CI_ARTIFACTS/toolchain.txt"
endgroup

# Runtime checks cannot fetch missing dependencies or model weights. The Python
# socket guard also rejects accidental telemetry/API traffic, not just HF fetches.
export CARGO_NET_OFFLINE=true
export PIP_NO_INDEX=1 UV_OFFLINE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p "$JIN_CI_STATE/netguard"
cat > "$JIN_CI_STATE/netguard/sitecustomize.py" <<'PY'
import socket


class OfflineSocket(socket.socket):
    def __new__(cls, family=socket.AF_INET, *args, **kwargs):
        if family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("Jin CI evaluation cannot open an Internet socket")
        return super().__new__(cls, family, *args, **kwargs)


def deny_network(*args, **kwargs):
    raise RuntimeError("Jin CI evaluation cannot resolve or connect to a network")


socket.socket = OfflineSocket
socket.create_connection = deny_network
socket.getaddrinfo = deny_network
PY
export PYTHONPATH="$JIN_CI_STATE/netguard"
"$JIN_PYTHON" - <<'PY'
import socket
import torch

assert torch.__version__ == "2.9.1+cpu", torch.__version__
assert torch.version.cuda is None and not torch.cuda.is_available()
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
except RuntimeError:
    pass
else:
    raise AssertionError("CI network guard did not load")
PY

group 'Rust format, lint, tests and native CLI'
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --all-targets --locked --offline 2>&1 |
  tee "$JIN_CI_ARTIFACTS/rust-tests.log"
grep -Eq 'test result: ok\. [1-9][0-9]* passed' "$JIN_CI_ARTIFACTS/rust-tests.log" ||
  fail 'Rust qualification ran zero passing tests.'
cargo build --locked --offline -p hanzo-jin-cli
endgroup

group 'Python installed package and nonempty test suite'
"$JIN_PYTHON" -m build --wheel --no-isolation --outdir "$JIN_CI_STATE/wheels" .
mapfile -t JIN_WHEELS < <(printf '%s\n' "$JIN_CI_STATE/wheels"/hanzo_jin-*.whl)
[[ "${#JIN_WHEELS[@]}" == 1 && -f "${JIN_WHEELS[0]}" ]] ||
  fail 'Expected exactly one Jin wheel.'
"$JIN_PYTHON" -m pip install --no-index --no-deps --force-reinstall "${JIN_WHEELS[0]}"
"$JIN_PYTHON" -c 'import hanzo_jin; from pathlib import Path; import sys; assert Path(hanzo_jin.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), hanzo_jin.__file__'
# Override the source-tree path so tests exercise the installed wheel.
"$JIN_PYTHON" -m pytest -q -o pythonpath= --junitxml="$JIN_CI_ARTIFACTS/pytest.xml" tests
endgroup

group 'Deterministic CPU fitting smoke and native artifact parity'
"$JIN_PYTHON" -m hanzo_jin.smoke \
  --output "$JIN_CI_ARTIFACTS/cpu-smoke" --steps 400 --seed 17
"$JIN_PYTHON" scripts/check_native_parity.py \
  --bundle "$JIN_CI_ARTIFACTS/cpu-smoke/bundle.json" \
  --case "$JIN_CI_ARTIFACTS/cpu-smoke/parity_case.json" \
  --binary "$CARGO_TARGET_DIR/debug/jin" \
  --output "$JIN_CI_ARTIFACTS/native-parity.json"
endgroup
printf 'Jin qualification passed. Receipts: %s\n' "$JIN_CI_ARTIFACTS"
