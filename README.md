# volta-llm

Patches and recipes to run large local LLMs (256K context) on **NVIDIA Volta**: 4× Tesla V100-SXM2-16GB with NVLink, 2× Xeon Platinum 8171M and ~90 GiB of DDR4.

It is a small patch series on top of a pinned [llama.cpp](https://github.com/ggml-org/llama.cpp) commit (see `UPSTREAM`). It targets two gaps that hit Volta hardest:

1. **Sparse attention on Volta.** Upstream gates the CUDA sparse flash-attention gather (used by DSA-style indexer attention, e.g. GLM-5.3-Flash) to Turing+. On Volta those models fell back to dense attention with a mask over the whole KV cache, so prefill collapsed at long context.
2. **Tensor split with experts in system RAM.** `-sm tensor` (all GPUs working on every layer, NCCL over NVLink) only paid off when the whole model fit in VRAM. With MoE experts left in RAM, the meta backend:
   - had no op offload, so the experts ran on the CPU;
   - had no events;
   - rejected the offset uploads that llama.cpp uses to copy only the experts in use.

All numbers below were measured on the hardware above with `llama-bench` (`-p 2048 -n 64`, `-d` = tokens already in context) unless stated otherwise.

## Patches

| # | Patch | What it does |
|---|---|---|
| 0001 | `cuda: sparse flash attention on Volta` | Enables the sparse gather for DKQ=DV=512 on Volta. The Volta MMA kernel needs ≥ 32 columns, so 4×8 and 8×8 tiles are instantiated. Decode (1–4 queries) is routed to the 4×8 sparse MMA kernel instead of the dense vec/tile kernels. The mask compaction kernel gets a 4-query group variant. Also adds GLM-shaped `test-backend-ops` cases. |
| 0002 | `meta: offload_op, events, async set/get with offsets` | The tensor-split meta device gains `offload_op` (forwarded to the GPUs) and events (one per GPU). Async set/get now accept offsets and non-contiguous views for whole-tensor (mirrored) copies. It also includes an optional NVLink broadcast of mirrored uploads (`GGML_META_BCAST_MIN`), which is off by default: it measured slower, see below. |
| 0003 | `meta: split host-expert copies like resident experts` | When the scheduler copies host experts for a large batch, the copy now gets the same split as experts resident in VRAM, instead of being mirrored. Each GPU uploads and computes only its slice: 1× PCIe traffic, 4-way MoE compute and ¼ of the VRAM. Chunked uploads keep llama.cpp's 512-byte NaN-padding copy. |

Runtime switches: `GGML_META_NO_OFFLOAD=1`, `GGML_META_NO_EVENTS=1`, `GGML_META_MIRROR_COPIES=1` and `GGML_META_BCAST_MIN=<bytes>`.

## Results

### GLM-5.3-Flash UD-IQ3_XXS (320B-A18B, 112 GiB), `-sm layer` with auto fit

| Build | pp @0 | tg @0 | pp @128K | tg @128K | pp @254K | tg @254K |
|---|---|---|---|---|---|---|
| upstream | 217 | 10.1 | 60 | 7.7 | 36 | 6.7 |
| + 0001, prefill only | 211 | 10.7 | 156 | 8.2 | 135 | 7.0 |
| **+ 0001** | 211 | **11.1** | **156** | **9.7** | **135** | **9.0** |

### Qwen3.8-Flash-Next UD-Q4_K_XL (177B-A3B, 104 GiB): tensor split with host experts

| Configuration | pp @0 | tg @0 | pp @128K | tg @128K |
|---|---|---|---|---|
| layer + fit, ub 2048/4096 (baseline) | 420 / 499 | 18.0 | 297 | 18.0 |
| tensor, upstream (`-ncmoe 21`, ub 1024) | 177 | 16.3 | — | — |
| tensor + 0002, NVLink broadcast on (`-ncmoe 28`) | 127 | 17.1 | 102 | 15.3 |
| tensor + 0002, four direct uploads (`-ncmoe 24`) | 246 | — | — | — |
| **tensor + 0003** (`-ncmoe 21`) | **583** | 17.9 | OOM | — |
| **tensor + 0003** (`-ncmoe 28`) | 484 | 16.5 | 286 | 13.2 |

Tensor split now beats layer split for prefill at short context, ×3.3 over upstream tensor split. At long context, layer split still has the better decode.

The NVLink broadcast (upload to GPU 0 once, then peer-copy to the others) lost to four direct uploads. The peer copies are serialised on GPU 0's stream, with a cross-stream event per expert range.

### Dense model that fits in VRAM: Qwen3.8-27B Q8_0

| Split | pp @0 | tg @0 | pp @254K | tg @254K |
|---|---|---|---|---|
| layer | 1958 | 25.6 | 246 | 8.5 |
| tensor (NCCL over NVLink) | 3194 | 57.0 | 674 | 32.3 |

Patches 0002 and 0003 do not change this model: 3148 / 57.1 with events and 3069 / 57.3 without (`-r 2`).

### Reverse-engineering sanity probe (`scripts/rtest.py`)

The probe gives the model x86-64 assembly of a bitwise CRC-32. It must return equivalent C, name the algorithm and its constant (`0xEDB88320`), and compute `f("123456789") = 0xCBF43926`.

| Model | Result | Time | Tokens |
|---|---|---|---|
| GLM-5.3-Flash IQ3_XXS (0001, layer) | pass | 140 s | 1382 @ 10.5 t/s |
| Qwen3.8 MaxQ-64GB abliterated ([llama-modchip](https://github.com/synchopate/llama-modchip), tensor) | pass | 127 s | 6249 @ 49.6 t/s |
| DeepSeek-V4-Flash UD-IQ3_S | pass | 212 s | 1747 @ 8.5 t/s |
| Qwen3.8-Flash-Next UD-Q4_K_XL | pass | 358 s | 4536 @ 12.9 t/s |

## Usage

```bash
scripts/build.sh                 # clones llama.cpp at UPSTREAM, applies patches/, builds for sm_70 with NCCL
scripts/test.sh                  # FLASH_ATTN_EXT vs CPU, including the GLM DSA shapes
scripts/serve.sh glm /path/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00003.gguf
scripts/bench.sh model.gguf out.log -sm tensor -ngl 99 -ncmoe 28 -ot per_layer_token_embd=CPU -ub 2048
```

Requirements:
- **CUDA 12.x:** CUDA 13 dropped sm_70. Tested with 12.9 and g++-14.
- **NCCL:** needed for `-sm tensor`.
- **systemd user scopes:** used for the memory cap.

## Notes for Volta

- **No int8 MMA.** Volta tensor cores are FP16 only (HMMA m8n8k4), so quantized MoE matmuls (MMQ) run on dp4a. Dense layers go through cuBLAS FP16 on tensor cores.
- **FlashAttention-2/3 do not support sm_70.** llama.cpp's own MMA flash-attention kernels do, and 0001 builds on them.
- **No FP64 tricks.** Using the FP64 units for packed FP16 is not possible. Decode is bound by memory bandwidth (900 GB/s HBM2), not by FLOPs.
- **Pinned memory cannot be swapped.** Pinned host buffers holding more weights than RAM can hold livelocked the test machine twice. Every recipe here runs under `systemd-run --scope -p MemoryMax=… -p MemorySwapMax=0`.
- **One uplink for all four GPUs.** On the Gigabyte T181-G20 the 4 GPUs share a single PCIe Gen3 x16 uplink to CPU0 through a PLX PEX8796. That link is the ceiling for host-expert uploads.

## License

MIT, same as llama.cpp, whose code the patches modify.
