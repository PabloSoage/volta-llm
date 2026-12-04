#!/usr/bin/env bash
# Build portable release binaries in a CUDA 12.9 / Ubuntu 22.04 container (glibc 2.35).
#
#   scripts/release.sh VERSION
#
# Output: dist/volta-llm-VERSION-linux-x64-cuda12.9-sm70.tar.xz with llama-server, llama-bench,
# llama-cli, test-backend-ops, the ggml backends (CPU variants are loaded at runtime) and the CUDA
# runtime, cuBLAS and NCCL libraries, so only an NVIDIA driver (>= 575) is needed on the host.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VERSION=${1:?usage: release.sh VERSION}
IMAGE=${IMAGE:-nvidia/cuda:12.9.1-devel-ubuntu22.04}
NAME=volta-llm-$VERSION-linux-x64-cuda12.9-sm70
JOBS=${JOBS:-$(nproc)}
mkdir -p "$ROOT/dist"

docker run --rm -v "$ROOT":/volta-llm -e NAME="$NAME" -e JOBS="$JOBS" -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" "$IMAGE" bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --allow-change-held-packages git cmake g++ libnccl2 libnccl-dev xz-utils patchelf > /dev/null
    git clone -q https://github.com/ggml-org/llama.cpp /src
    cd /src
    git checkout -q "$(grep -oP "(?<=^UPSTREAM_COMMIT=)[0-9a-f]+" /volta-llm/scripts/build.sh)"
    git -c user.name=volta-llm -c user.email=volta-llm@localhost am -q /volta-llm/patches/*.patch
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_NCCL=ON -DGGML_CUDA_FA_QUANTS=all \
        -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON \
        -DCMAKE_INSTALL_RPATH="\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON > /dev/null
    cmake --build build -j "$JOBS" --target llama-server llama-bench llama-cli test-backend-ops > /dev/null
    out=/tmp/$NAME; mkdir -p "$out"
    cp build/bin/llama-server build/bin/llama-bench build/bin/llama-cli build/bin/test-backend-ops "$out"/
    cp -P build/bin/*.so* "$out"/
    # CUDA runtime, cuBLAS and NCCL, so the host needs only the driver
    for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do cp -L /usr/local/cuda/lib64/$lib "$out"/; done
    cp -L "$(ldconfig -p | grep -m1 "libnccl.so.2 " | awk "{print \$NF}")" "$out"/libnccl.so.2
    for f in "$out"/*; do patchelf --set-rpath "\$ORIGIN" "$f" 2>/dev/null || true; done
    cp /volta-llm/README.md /volta-llm/LICENSE "$out"/
    tar -C /tmp -cJf /volta-llm/dist/$NAME.tar.xz "$NAME"
    chown "$HOST_UID:$HOST_GID" /volta-llm/dist/$NAME.tar.xz
'
sha256sum "$ROOT/dist/$NAME.tar.xz" | tee "$ROOT/dist/$NAME.tar.xz.sha256"
