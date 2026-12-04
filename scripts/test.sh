#!/usr/bin/env bash
# Correctness gate: FLASH_ATTN_EXT against the CPU backend, including the GLM-5.3 DSA shapes
# (DKQ=DV=512, 64 heads over 1 KV head, top-k 2048 of 64K/128K keys, 1..512 queries).
set -euo pipefail
BIN=${1:-$(cd "$(dirname "$0")/.." && pwd)/llama.cpp/build/bin}
"$BIN/test-backend-ops" -o FLASH_ATTN_EXT -b CUDA0 -p 'nr23=\[64,1\]' | tee /tmp/volta-llm-test.log | grep -E "OK|FAIL" | tail -12
grep -q "backends passed" /tmp/volta-llm-test.log && ! grep -q FAIL /tmp/volta-llm-test.log
