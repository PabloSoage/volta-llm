#!/usr/bin/env bash
# Build llama.cpp for Volta (sm_70) with the volta-llm patch series applied.
#
#   scripts/build.sh [SRC_DIR]
#
# Environment:
#   CUDA_HOME   CUDA toolkit to use (default /usr/local/cuda-12.9; CUDA 13 dropped sm_70)
#   HOST_CXX    host compiler for nvcc (default g++-14)
#   NCCL        ON/OFF, needed for -sm tensor across GPUs (default ON)
#   JOBS        parallel build jobs (default: nproc)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${1:-$ROOT/llama.cpp}
UPSTREAM_COMMIT=59b716523f1ba73be12a9f0f51eb4c072b7fa523   # pinned llama.cpp commit the patches apply to
UPSTREAM=$UPSTREAM_COMMIT
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
HOST_CXX=${HOST_CXX:-g++-14}
HOST_CC=${HOST_CXX/g++/gcc}
NCCL=${NCCL:-ON}
JOBS=${JOBS:-$(nproc)}

if [ ! -d "$SRC/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp "$SRC"
fi
cd "$SRC"
git fetch -q origin
git checkout -q -B volta-llm "$UPSTREAM"
git -c user.name=volta-llm -c user.email=volta-llm@localhost am -q "$ROOT"/patches/*.patch

export PATH="$CUDA_HOME/bin:$PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_CUDA_HOST_COMPILER="$(command -v "$HOST_CXX")" \
    -DCMAKE_C_COMPILER="$HOST_CC" -DCMAKE_CXX_COMPILER="$HOST_CXX" \
    -DGGML_NATIVE=ON -DGGML_CUDA_FA_QUANTS=all -DLLAMA_CURL=OFF \
    -DGGML_CUDA_NCCL="$NCCL"
cmake --build build -j "$JOBS" --target llama-server llama-bench llama-cli test-backend-ops
echo "binaries: $SRC/build/bin"
