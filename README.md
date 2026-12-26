# volta-llm

Patches for [llama.cpp](https://github.com/ggml-org/llama.cpp) that make big modern LLMs run well on **NVIDIA Volta** (Tesla V100), at **256K context**, on a multi-GPU box with NVLink and the MoE experts in system RAM.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/glm-context-dark.svg">
  <img alt="GLM-5.3-Flash on 4× V100: prefill at 254K context goes from 36 to 135 tokens/s (×3.8), decode from 6.7 to 9.0 tokens/s" src="docs/charts/glm-context-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/moe-tensor-split-dark.svg">
  <img alt="Qwen3.8-Flash-Next with experts in RAM: tensor split prefill goes from 177 (upstream) to 583 tokens/s, above upstream layer split at 499" src="docs/charts/moe-tensor-split-light.svg">
</picture>

## What it fixes

Volta still has a lot to offer: 900 GB/s HBM2, FP16 tensor cores and NVLink. Two gaps in upstream llama.cpp waste it.

1. **Sparse attention runs dense on Volta.** Models with a sparse-attention indexer (DSA-style, such as GLM-5.3-Flash) pick 2048 keys per query. Upstream only uses the sparse flash-attention gather on Turing and newer. On Volta it falls back to dense attention over the whole KV cache with a mask, so speed collapses as the context grows.
2. **Tensor split cannot use host experts well.** `-sm tensor` makes all GPUs work on every layer over NCCL/NVLink. But when MoE experts stay in system RAM:
   - the multi-GPU meta backend never offloads them, so they run on the CPU;
   - it has no events;
   - it rejects the partial uploads that llama.cpp uses to copy only the experts in use.

## Patches

| # | What it does |
|---|---|
| 0001 | **Sparse flash attention on Volta.** Builds the sparse gather for 512-wide heads on the Volta MMA kernel: 4×8 and 8×8 tiles, since Volta needs ≥ 32 columns. Routes decode (1–4 queries) through the sparse 4×8 kernel, and adds a 4-query group to the mask compaction kernel. The same 4×8 tile covers 256-wide heads with 8 Q heads per K head (Qwen4-35B-A3B): there it is only used from 8× the selected rows (64K cells at top-k 2048), because the dense kernels are faster below that. Adds GLM- and Qwen4-shaped `test-backend-ops` cases. |
| 0002 | **Meta backend: offload, events, partial uploads.** The tensor-split device forwards `offload_op` to its GPUs and gets one event per GPU. Async set/get accept offsets and non-contiguous views on replicated tensors. An optional NVLink broadcast of replicated uploads (`GGML_META_BCAST_MIN`) is kept for experiments; it is off by default because it measured slower than direct uploads. A matmul is not offloaded when its input comes from a matmul that stays on the CPU (weights repacked for the CPU, e.g. with `--no-host`), and the expert-copy callback uploads the union of the experts every GPU's router picked, which can differ on GPUs of different architectures. |
| 0003 | **Split host-expert copies.** When the scheduler uploads host experts for a large batch, the copy is split across the GPUs exactly like experts resident in VRAM, instead of replicated. Each GPU moves and multiplies only its slice, so PCIe traffic is 1× and the MoE compute runs 4-way in parallel. |
| 0004 | **MMQ on Volta tensor cores.** Volta has no int8 MMA, so upstream runs quantized matmuls (all MoE layers, and dense layers below 64 tokens) on dp4a. The q8_0, q8_0_16, q8_1 and q4_K dot products now convert the int8 tiles to fp16 exactly (byte_perm trick, sums stay below 2^24) and use HMMA `m8n8k4`. MoE matmuls on q4_K/q8_0 are 8–16% faster; whole-model prefill on GLM gains 3%, because uploads of host experts dominate there. `GGML_CUDA_MMQ_NO_VOLTA_MMA` builds the old path. |
| 0005 | **Weight prefetch for host experts.** With `GGML_SCHED_WEIGHT_PREFETCH_MB=N`, the scheduler opens a second stream per GPU with a slot of up to N MiB. While one split computes, it uploads the host weights of the next split into that slot, then copies them device-to-device into place. Batches below `GGML_SCHED_WEIGHT_PREFETCH_MIN_TOKENS` (default 512) keep the normal path, which uploads only the experts in use. Off by default. GLM prefill with 900 MiB: +12 %, greedy output unchanged. |
| 0006 | **AVX-512 CPU kernels for the expert types.** Adds AVX-512BW dot products for iq3_xxs, iq3_s, iq2_s and iq4_xs: grid gathers, sign bits applied as byte masks, 64 weights per step. Per core: iq3_s 2.26×, iq3_xxs 2.19×, iq2_s 1.43×, iq4_xs 1.08×, with results identical to AVX2. GLM token generation with 26 threads: 11.3 → 11.9 t/s (+5 %). Most of the time is spent outside these kernels. q4_K and q5_1 stay on AVX2: the 512-bit q4_K was slower, and q5_1 gained only 1.14× per core. |

Runtime switches for A/B testing: `GGML_META_NO_OFFLOAD=1`, `GGML_META_NO_EVENTS=1`, `GGML_META_MIRROR_COPIES=1`.

## Results

**Test machine:**
- GPUs: 4× V100-SXM2-16GB with NVLink, all behind one PCIe Gen3 x16 switch.
- CPUs and RAM: 2× Xeon (Skylake-SP), ~90 GiB DDR4.
- Software: CUDA 12.9.

**Method:** `llama-bench -p 2048 -n 64`, tokens/s. `@N` is the context already filled.

**GLM-5.3-Flash** (320B-A18B MoE), UD-IQ3_XXS (112 GiB), layer split with automatic fit:

| | pp @0 | tg @0 | pp @128K | tg @128K | pp @254K | tg @254K |
|---|---|---|---|---|---|---|
| upstream | 217 | 10.1 | 60 | 7.7 | 36 | 6.7 |
| volta-llm | 211 | 11.1 | 156 | 9.7 | 135 | 9.0 |

**Qwen3.8-Flash-Next** (177B-A3B MoE), UD-Q4_K_XL (104 GiB), experts in RAM:

| | pp @0 | tg @0 | pp @128K | tg @128K |
|---|---|---|---|---|
| upstream, layer split (ub 4096) | 499 | 18.0 | 297 | 18.0 |
| upstream, tensor split (`-ncmoe 21`) | 177 | 16.3 | — | — |
| volta-llm, tensor split (`-ncmoe 21`) | **583** | 17.9 | out of VRAM | — |
| volta-llm, tensor split (`-ncmoe 28`) | 484 | 16.5 | 286 | 13.2 |

Tensor split is now the fastest way to ingest a prompt with this model. For very long contexts, layer split still decodes faster and needs less VRAM per GPU, so both recipes are provided.

**Qwen4-35B-A3B attention shape** (256-wide heads, 8 Q heads per K head, 2048 selected keys), one V100. Kernel time per decode step in µs, dense → sparse:

| KV cells | f16, 1 query | f16, 3 queries | q8_0, 1 query | q8_0, 3 queries |
|---|---|---|---|---|
| 64K | 328 → 217 | 388 → 238 | 348 → 256 | 918 → 311 |
| 128K | 639 → 329 | 739 → 359 | 688 → 372 | 1799 → 432 |

These are `test-backend-ops perf` times measured on a newer llama.cpp base (`e80a04c`), not end-to-end tokens/s. The pinned base may differ, mostly for q8_0.

**Dense models that fit in VRAM** (Qwen3.8-27B Q8_0) are unaffected: tensor split gives 3148 pp / 57.1 tg, against 3194 / 57.0 upstream. For reference, layer split on the same model gives 1958 / 25.6.

## Getting it

**Binaries:** see [Releases](../../releases). The bundle is built on Ubuntu 22.04 (glibc ≥ 2.35) for sm_70 with NCCL, and ships the CUDA runtime, cuBLAS and NCCL. The host only needs an NVIDIA driver ≥ 575. CPU backends for all x86-64 levels are loaded at runtime.

```bash
tar xf volta-llm-*-linux-x64-cuda12.9-sm70.tar.xz
cd volta-llm-*/ && ./test-backend-ops -o FLASH_ATTN_EXT -b CUDA0   # optional self-test
```

**From source** (CUDA 12.x, since CUDA 13 dropped sm_70; g++ ≤ 14 as the nvcc host compiler; NCCL for tensor split):

```bash
scripts/build.sh      # clones llama.cpp at the pinned commit, applies patches/, builds for sm_70
scripts/test.sh       # FLASH_ATTN_EXT vs CPU, including the GLM and Qwen4 sparse-attention shapes
```

## Running

`scripts/serve.sh` holds the measured settings:

```bash
scripts/serve.sh glm               GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00003.gguf
scripts/serve.sh flash-next        Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf   # layer split, long context
scripts/serve.sh flash-next-tensor Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf   # tensor split, fastest prefill
scripts/serve.sh qwen27b           Qwen3.8-27B-Q8_0.gguf
scripts/bench.sh model.gguf out.log -sm tensor -ngl 99 -ncmoe 28 -ot per_layer_token_embd=CPU -ub 2048
```

**Run large models under a memory cap.** llama.cpp pins the host-side weights for fast uploads, and pinned memory cannot be swapped. A load that overcommits RAM can livelock the machine instead of failing cleanly. Both scripts therefore run inside `systemd-run --scope -p MemoryMax=… -p MemorySwapMax=0` (set `MEM_MAX`, default `84G`).

## Notes on Volta

- **No int8 tensor cores.** The tensor cores are FP16 only (HMMA m8n8k4). Quantized MoE matmuls (MMQ) use dp4a, while dense layers use cuBLAS FP16 on the tensor cores.
- **No FlashAttention-2/3.** They do not support sm_70. llama.cpp's own MMA flash-attention kernels do, and patch 0001 builds on them.
- **No FP64 shortcut.** The FP64 units cannot do packed FP16. Decode is bound by memory bandwidth anyway, not by FLOPs.
- **Threads.** With experts in RAM, token generation is CPU-bound: on GLM, the expert dot products take about half of the CPU time, and the rest is threads waiting on each other and on the GPUs. It peaks at one thread per physical core of one socket (26 on 2× 26-core Skylake-SP): 11.9 t/s. With 52 threads it drops to 10.1, and with all 104 hyperthreads to 9.3. `--numa distribute` changes nothing measurable.
- **One shared uplink.** In this class of 4-GPU NVLink nodes, all GPUs usually share one PCIe x16 uplink to the CPU. That uplink is the ceiling for host-expert uploads, and it is why the ubatch size matters.

## Support

This is made in spare time and given away. If it is useful to you, you can
[buy me a coffee on Ko-fi](https://ko-fi.com/pablosoage) or
[sponsor me on GitHub](https://github.com/sponsors/PabloSoage). Nothing is locked behind it.

[![Ko-fi](https://img.shields.io/badge/Ko--fi-FF6433?style=for-the-badge&logo=kofi&logoColor=white)](https://ko-fi.com/pablosoage)
[![GitHub Sponsors](https://img.shields.io/badge/GitHub_Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/PabloSoage)

## License

MIT, like llama.cpp, whose code the patches modify. The release bundle includes NVIDIA CUDA runtime and cuBLAS libraries (redistributed under the CUDA EULA) and NCCL (BSD-3-Clause).
