#!/usr/bin/env bash
# Launch llama-server with the measured best settings for a model on 4x V100-16GB with ~90 GiB of RAM.
#
#   scripts/serve.sh glm|flash-next|flash-next-tensor|qwen27b MODEL.gguf [extra llama-server args]
#
# Every run is wrapped in a memory-capped scope: pinned host buffers cannot be swapped, and an
# overcommitted load livelocks the machine instead of failing (see README, "Running").
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/llama.cpp/build/bin}
MEM_MAX=${MEM_MAX:-84G}
PORT=${PORT:-8080}
recipe=$1; model=$2; shift 2

common=(-m "$model" -c 262144 -np 1 -lm dio -fa on --jinja --reasoning-budget 6000 --host 0.0.0.0 --port "$PORT")
case "$recipe" in
    glm)
        # GLM-5.3-Flash (320B-A18B, IQ3_XXS 112 GiB): layer split + auto fit, Volta sparse attention.
        args=(-sm layer -fitt 1024 -fitc 262144 -ub 1024 -b 2048 -t 26 --temp 0.6 --top-p 0.95) ;;
    flash-next)
        # Qwen3.8-Flash-Next (177B-A3B, Q4_K_XL 104 GiB): layer split + auto fit, big ubatch for expert uploads.
        args=(-sm layer -fitt 1024 -fitc 262144 -ub 4096 -b 4096 -t 26 --temp 0.6 --top-p 0.95 --top-k 20) ;;
    flash-next-tensor)
        # Same model, all 4 GPUs at once: tensor split, host experts uploaded split across the GPUs.
        # Best for short/medium contexts; see README for where layer mode wins.
        args=(-sm tensor -fit off -ngl 99 -ncmoe 28 -ot per_layer_token_embd=CPU -ub 2048 -b 2048 -t 26 --temp 0.6 --top-p 0.95 --top-k 20) ;;
    qwen27b)
        # Dense 27B Q8_0 fits in VRAM: tensor split over NVLink.
        args=(-sm tensor -fit off -ngl 99 -ub 2048 -b 2048 -t 26 --temp 0.6 --top-p 0.95 --top-k 20) ;;
    *)
        echo "unknown recipe: $recipe" >&2; exit 2 ;;
esac

exec systemd-run --user --scope -q -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 \
    "$BIN/llama-server" "${common[@]}" "${args[@]}" "$@"
