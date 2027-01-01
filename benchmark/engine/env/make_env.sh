#!/usr/bin/env bash
# Make the engine environment in a new folder. It changes nothing outside that folder.
#   bash benchmark/engine/env/make_env.sh FOLDER SAGE_COMMIT
# SAGE_COMMIT is a full SageAttention commit that contains 591d810e, which starts
# every kernel on the caller's stream. Older ones are refused.
# CUDA_HOME names a CUDA 13 toolkit with nvcc (default /usr/local/cuda).
# It holds the lock of the measurements, so neither runs beside the other. The
# compiler runs in a scope of its own that ends at BUILD_GIB or after BUILD_S seconds.
set -euo pipefail

TORCH_INDEX="https://download.pytorch.org/whl/cu132"
SAGE_SOURCE="https://github.com/thu-ml/SageAttention"
SAGE_STREAM_FIX="591d810e"
BUILD_GIB=24  # nvcc runs several compilers at once; the most they may take
SPARE_GIB=12  # must stay free beside them
BUILD_S=3600

die() { printf 'make_env: %s\n' "$*" >&2; exit 2; }

[ "$#" -eq 2 ] || die "usage: make_env.sh FOLDER SAGE_COMMIT"
folder="$1"
commit="$2"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || die "SAGE_COMMIT must be a full commit of 40 characters"
[ ! -e "$folder" ] || die "$folder already exists; choose a new folder"
[ -d "$(dirname "$folder")" ] || die "the folder above $folder does not exist"
command -v uv > /dev/null || die "uv is not installed"
command -v git > /dev/null || die "git is not installed"
command -v systemd-run > /dev/null || die "systemd-run is not installed, and without it the build has no memory limit"
[ -x "$CUDA_HOME/bin/nvcc" ] || die "no nvcc under $CUDA_HOME; set CUDA_HOME"

# The same file as lock_path in guard.py.
run_folder="/run/user/$(id -u)"
[ -d "$run_folder" ] || run_folder="$HOME/.cache"
lock="${ENGINE_LOCK:-$run_folder/dgx-monarch-engine.lock}"
mkdir -p -- "$(dirname "$lock")"
exec 9> "$lock"
flock -n 9 || die "another run holds the lock $lock"

available=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$available" -ge "$((BUILD_GIB + SPARE_GIB))" ] \
  || die "$available GiB of memory are available; building may take $BUILD_GIB and $SPARE_GIB must stay free"

finished=""
build=""
cleanup() {
  if [ -n "$build" ]; then rm -rf -- "$build"; fi
  if [ -z "$finished" ]; then rm -rf -- "$folder"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

mkdir -- "$folder"
folder="$(cd "$folder" && pwd)"
build="$(mktemp -d)"

# The commit is checked first: it is quick, and everything after it takes minutes.
git clone --quiet --no-checkout "$SAGE_SOURCE" "$build/sage"
git -C "$build/sage" merge-base --is-ancestor "$SAGE_STREAM_FIX" "$commit" \
  || die "commit $commit does not exist or does not contain $SAGE_STREAM_FIX"
git -C "$build/sage" checkout --quiet --detach "$commit"
# torch 2.15 headers need C++20 and SageAttention still asks for C++17. Only the two compiler flags change.
sed -i 's/-std=c++17/-std=c++20/g' "$build/sage/setup.py"
if grep -q 'std=c++17' "$build/sage/setup.py"; then die "could not set C++20 in SageAttention's setup.py"; fi

uv venv --quiet --python 3.12 --allow-existing "$folder"
python="$folder/bin/python"
# Two indexes, and every package above has an exact version, so the best match is the only match.
uv pip install --quiet --python "$python" --index-strategy unsafe-best-match \
  --extra-index-url "$TORCH_INDEX" -r "$here/requirements.txt"

systemd-run --user --scope --quiet -p "MemoryMax=${BUILD_GIB}G" -p MemorySwapMax=0 -p "RuntimeMaxSec=$BUILD_S" \
  env TORCH_CUDA_ARCH_LIST="12.1" MAX_JOBS=4 EXT_PARALLEL=2 \
  uv pip install --quiet --python "$python" --no-build-isolation --no-deps "$build/sage"

# Loads the libraries, and hides the GPU so that a running clip is not disturbed.
CUDA_VISIBLE_DEVICES="" "$python" - << 'PY'
import importlib.metadata as metadata

import numpy
import sageattention
import torch
import triton

assert torch.version.cuda == "13.2", torch.version.cuda
for name in ("torch", "triton", "numpy", "torchmonarch", "sageattention"):
    print(f"{name:<14}{metadata.version(name)}")
PY

uv pip freeze --quiet --python "$python" > "$folder/installed.txt"
printf '%s\n' "$commit" > "$folder/sageattention-commit.txt"
finished=1
printf 'made %s\n' "$folder"
printf 'compare %s/installed.txt on both Sparks before measuring\n' "$folder"
