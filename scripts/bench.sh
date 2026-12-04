#!/usr/bin/env bash
# llama-bench at 0 / 128K / 254K tokens of context, inside a memory-capped scope.
#
#   scripts/bench.sh MODEL.gguf OUT.log [llama-bench placement args...]
#
# Examples:
#   scripts/bench.sh model.gguf out.log -sm layer -fitt 1024 -fitc 262144 -ub 2048
#   scripts/bench.sh model.gguf fn.log -sm tensor -ngl 99 -ncmoe 28 -ot per_layer_token_embd=CPU -ub 2048
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/llama.cpp/build/bin}
MEM_MAX=${MEM_MAX:-84G}
model=$1; out=$2; shift 2
systemd-run --user --scope -q -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 \
    "$BIN/llama-bench" -m "$model" -lm dio -fa 1 -b 2048 -p 2048 -n 64 -d 0,131072,253952 -r 1 -t 26 "$@" > "$out" 2>&1
grep -E "^\| [a-z]" "$out" | grep -v "model" | awk -F'|' '{print $(NF-2) "->" $(NF-1)}'
