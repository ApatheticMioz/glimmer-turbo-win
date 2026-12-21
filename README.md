# glimmer-turbo-win

Native Windows 11 (`sm_86`) build of [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) for Muse Glimmer 1.5 30B INT4 on a single 24 GB RTX 3090, with 1M-token unified context, high-concurrency sparse attention, `IMMA.16832.S8` Q4_U kernels, decoupled DFlash-2 speculative concurrency, CPU-offloaded vision, and portable non-AVX-512 CPU binaries.

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Upstream `glimmer-turbo` is a Linux-targeted patch against a pinned `llama.cpp` commit (`e922afc6`) adding Q4_U INT4 tensor-core kernels, DFlash-2 draft-tree speculation, and Muse Glimmer 1.5 support. This repository builds that stack natively on Windows 11 with MSVC 19.44 and CUDA 13.1 (`sm_86`), layers six incremental patches in `patches/`, ships a prebuilt Windows zip (portable AVX2 `ggml-cpu.dll` verified with zero AVX-512 instructions), and provides PowerShell setup/launch scripts, machine-checked kernel proofs, and sanitized benchmark JSONs.

```
OpenAI client   ->  http://127.0.0.1:18020/v1   (llama-server, default 1M -np 8 -kvu)
legacy client   ->  http://127.0.0.1:18020      (optional Anthropic compatibility proxy)
                ->  http://127.0.0.1:18030/v1   (llama-server)

llama-server loads the Meta INT4 Q4_K target, the DFlash-2 drafter, and the INT4
vision projector. Vision runs on the CPU by default (--no-mmproj-offload).
```

## What v0.4.1 Ships

- **Compact-mask host-KV and KV-type safety guards (`v0.4.1` hotfix over `v0.4.0`, credit `@NevermindNilas` / upstream `fa64e65`):** `llama_kv_cache::can_use_compact_mask()` now falls back cleanly to the dense F16 mask when any layer's K/V cache is in host memory (partial `-ngl` offload or `-nkvo`) or uses a KV cache type other than `q8_0`/`q4_1` (e.g. `-ctk f16 -ctv f16`), instead of tripping the compact-mask abort in `fattn.cu`. Only `llama.dll` changed; `ggml-cuda.dll` and `ggml-cpu.dll` are byte-identical to `v0.4.0`.
- **True 1M (`1,048,576`) unified-pool default (`-Mode 1m`):** `-c 1048576 -np 8 -kvu`, hybrid global `q4_1/q4_1` + SWA `q8_0/q8_0` KV cache, `SPEC_TREE_N=16`, `--spec-draft-n-parallel 4`, `--spec-busy-max 2`, CPU-offloaded vision, and Meta's recommended sampling (`temp=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`).
- **Sparse per-sequence decode attention (`smallops_attn_q8blk_s1_maskfree`):** 1 warp/CTA with a 3-pass cell-compaction prep (`0.11 ms/step`) and zero `__syncthreads` in the loop (`REG:168, STACK:0`). Under `-kvu` at `N=64`, Nsight Systems measures attention kernel time dropping from `15.99 ms` to **`2.08 ms/step` (`-87.0%`)**.
- **`IMMA.16832.S8` on existing `Q4_U` weights (`u4_mul_mat_s8`):** 4-warp cooperative `cp.async` shared-memory activation tiling (`STACK:0` across all variants, SwiGLU `mb=4` `REG:124` running all 312 blocks in one wave on 82 SMs), active at `ncol >= 64` for `+3.0–10.2%` prefill (`+10.2%` @ 32K, `+7.2%` @ 131K, `+3.0%` @ 505K) and `+16–27%` at `N=64/128` vs P=3 with zero extra weight VRAM.
- **In-graph top-k up to `N=256` (`topk.max_rows: 32 -> 256`):** eliminates `51.7 MB/step` (`N=64`) and `103.4 MB/step` (`N=128`) FP32 logits D2H transfers and serial CPU sorts (`786×` D2H reduction to `65.8 KB` / `131.6 KB`).
- **Decoupled speculative concurrency:** `--spec-draft-n-parallel` decouples draft KV allocation from target `-np` (saving `2.8 GiB` at 1M `N=32` and `5.9 GiB` (`6,048 MiB`) at 262K `N=64`), `--spec-busy-max 2` keeps DFlash active at `N=1..2` (`+82.7%` at `N=2`) and auto-skips at `N >= 3` where drafting hurts, and auto-gated `GLIMMER_MASKFREE_SKIP` preserves `≤0.26%` TTFT overhead at `-np 8 -kvu` vs `-np 1`. The `spec_busy_max` A/B, `-np 8 -kvu` zero-regression, and fixed-vs-`-kvu` N=8 measurements were taken on the `v0.4.2 P=3` build (`GLIMMER_U4_S8=0`).
- **Portable non-AVX-512 CPU build & Windows fixes (thanks to `@GeneralEtho`, PR #2 / Issue #1):** built with `-DGGML_NATIVE=OFF` (AVX2/FMA/F16C, `dumpbin /disasm ggml-cpu.dll`: `0` `zmm` / `0` `k0..k7` across 253,074 lines), PowerShell 5.1 safe `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` (restored on exit), multi-GPU `-Gpu` targeting, and `-Lora` / `-LoraScale` drive-letter handling.
- **Native `no_think` & unified Muse parser:** `enable_thinking=false` works directly on `/v1/chat/completions` without the proxy, with `current_date` pinned at launch to keep prefix caches warm across midnight.

## Measured Performance (RTX 3090 24 GB, 262.5 W, Windows 11 Native)

All speed and VRAM numbers below were measured on one native Windows 11 machine: RTX 3090 24 GB (`sm_86`, driver 616.92, CUDA 13.1, MSVC 19.44), Ryzen 7 7700, 31.1 GiB usable RAM, custom MSI Afterburner profile capped at **262.50 W** (`75%` power limit, undervolt curve, `+250 MHz` memory), with CPU-offloaded vision loaded (`--no-mmproj-offload --image-max-tokens 4096`). Main v0.4.4 benchmark tables ran on the identical-CUDA-source native build (`ggml-cuda.dll` `8a6b1053…`) before rebuilding with `-DGGML_NATIVE=OFF` portable AVX2 (`ggml-cuda.dll` `868c9ec7…`, `ggml-cpu.dll` `8c455df7…`); the shipped portable build was re-verified on 32K single-stream (`1,628.8` prefill / `324.8` cached decode), `N=64` `262K -kvu` (`1,126.4` overlap), and the full 520K 5-turn agentic loop.

### Single-Stream Long Context (32K to 960K)

| Workload / Depth | Mode | Prefill | Decode | Draft Accept | Min Free VRAM | Evidence |
|---|---|---:|---:|---:|---:|---|
| 32K cold / cached (128 out, greedy) | `1m` (`q4_1` / SWA `q8_0`) | **1,616.2 tok/s** (`1,628.8` portable smoke) | **307.7 / 345.1 tok/s** (`324.8` portable smoke) | 53.8% (8.53 tok/step) | 3,082–3,352 MiB | `results/v044_rtx3090_prefill_decode_summary.json` |
| 32K cold / cached (128 out, greedy) | `512k` (`q8_0` all) | **1,591.8 tok/s** | **324.4 / 366.0 tok/s** | 58.5% (9.14 tok/step) | 4,018 MiB | `results/v044_rtx3090_prefill_decode_summary.json` |
| 131K cold / cached (128 out, greedy) | `1m` (`q4_1` / SWA `q8_0`) | **1,262.3 tok/s** | **205.2 / 204.7 tok/s** | 35.7% (6.10 tok/step) | 3,150 MiB | `results/v044_rtx3090_prefill_decode_summary.json` |
| 131K cold / cached (128 out, greedy) | `512k` (`q8_0` all) | **1,264.0 tok/s** | **214.3 / 216.6 tok/s** | 39.0% (6.40 tok/step) | 3,655 MiB | `results/v044_rtx3090_prefill_decode_summary.json` |
| 505K cold / cached (128 out, greedy) | `1m` (`q4_1` / SWA `q8_0`) | **702.8 tok/s** | **116.5 / 120.8 tok/s** (`148.4` P3 trajectory) | 33.7% (5.82 tok/step) | 3,016 MiB | `results/v044_rtx3090_prefill_decode_summary.json` |
| 520K 5-turn agentic coding (Meta `T=1.0`) | `1m` (`-np 8 -kvu`) | **691.9 tok/s** (T0); **99.90–99.93%** cache hit (T1–T4, `1.21–1.39 s` TTFT) | **178.5 tok/s** (T0); **145.2–194.7 tok/s** (T1–T4, `2.07–2.98 s` wall/turn) | 45.3–61.0% (7.18–9.63 tok/step) | 1,273–1,540 MiB | `results/v044_rtx3090_520k_agentic_summary.json` |
| 524K / 786K / 960K 8-needle synthesis (`T=1.0`) | `1m` (`-np 8 -kvu`) | **632.2 / 514.0 / 449.4 tok/s** | **116.9 / 79.2 / 74.9 tok/s** | 36.4% / 29.9% / 31.6% | 2,443 / 2,281 / 278 MiB | `results/v044_rtx3090_1m_needle_summary.json` |

Reference baseline on the same 262.5 W card: stock `Q4_K + MMQ` (`LLAMA_Q4U=0`, no draft) ran **1,230.2 tok/s** 32K prefill and **36.6 tok/s** single-stream decode (`results/v044_rtx3090_prefill_decode_summary.json`).

### Batched Concurrency (`N = 1..128`, 262.5 W Windows 11, Vision Loaded)

Pure batched decode (`128`-token prompt, `256` output tokens/stream, Meta `T=1.0`, median of 2 repeats, unified `-kvu` pool):

| Pool / Profile | `N` | Overlap Decode | Window Decode | TPOT p50 | Prefill | Min Free VRAM | Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `batch64` (`262K -np 64 -kvu`, `q4_1` / SWA `q8_0`, DFlash `busy_max=2`) | 1 | **226.2 tok/s** | 226.2 tok/s | 4.46 ms | 1,043 tok/s | 3,687 MiB | 258.7 W |
| `batch64` | 8 | **416.1 tok/s** | 416.1 tok/s | 19.30 ms | 1,621 tok/s | 3,500 MiB | 263.9 W |
| `batch64` | 16 | **735.3 tok/s** | 729.5 tok/s | 21.84 ms | 1,667 tok/s | 3,644 MiB | 262.6 W |
| `batch64` | 32 | **1,059.2 tok/s** | 943.2 tok/s | 30.62 ms | 1,646 tok/s | 3,638 MiB | 263.0 W |
| `batch64` | 64 | **1,108.9 tok/s** (`1,126.4` portable smoke) | 744.6 tok/s | 64.54 ms | 1,606 tok/s | 3,392 MiB | 262.8 W |
| `batch128` (`524K -np 128 -kvu`, `q4_1` all, no draft) | 32 | **1,065.9 tok/s** | 946.3 tok/s | 30.43 ms | 1,589 tok/s | 4,388 MiB | 264.7 W |
| `batch128` | 64 | **1,066.5 tok/s** | 725.6 tok/s | 66.85 ms | 1,618 tok/s | 4,149 MiB | 262.8 W |
| `batch128` | 128 | **1,243.4 tok/s** | 680.8 tok/s | 138.76 ms | 1,475 tok/s | 4,095 MiB | 262.2 W |
| `1m` (`1M -np 32 -kvu`, `q4_1` / SWA `q8_0`, 2K prompt, DFlash `busy_max=2`) | 1 / 8 / 16 / 32 | **185.8 / 376.9 / 628.1 / 850.7 tok/s** | 185.8 / 196.9 / 168.0 / 140.8 | 5.41–125.8 ms | 1,383–1,640 tok/s | 1,498–1,954 MiB | 263.0 W |

- **Single-stream `-np 8 -kvu` zero regression:** TTFT delta vs `-np 1` is `+0.26%` at 32K and `-0.13%` at 131K (`results/v044_rtx3090_concurrency_summary.json`, measured on the `v0.4.2 P=3` build).
- **Empirical `--spec-busy-max` crossover (`1M -np 8 -kvu`, 4K prompt):** `busy_max=2` boosts `N=2` overlap by **`+82.7%`** (`189.95` vs `103.99 tok/s`), while drafting at `N=4` loses `-22.1%` (`151.85` vs `194.96 tok/s`, measured on the `v0.4.2 P=3` build).
- **Asymmetric 1M shared pool (`-np 8 -kvu`):** 1× `555,068`-token stream + 7× `4K` concurrent workers (`587,794` total tokens) completed **8/8 HTTP 200** with `2,658 MiB` min free VRAM (a fixed `-np 8` pool caps every slot at 131K and cannot accept a 512K request). On homogeneous `N=8 × 8K`, `-kvu` also beat fixed pooling by **`+57.6%`** overlap decode (`327.18` vs `207.65 tok/s`, per-stream `16.45` vs `12.52 tok/s` / `+31.4%`; `262K` pool, `v0.4.2 P=3` build).
- **Wave stability:** 65-request wave stress (`N=8 -> N=1 -> N=8`) returned **65/65 HTTP 200**, `0` asserts, `0` `ctx_dft pos_max=-1` warnings, and immediately re-engaged DFlash at `198.8 tok/s` (`23.3%` accept) on the `N=1` wave.

## Quality & Long-Context Validation

Hardware provenance is kept strictly separate between quality references run on a Linux A100 40 GB (for exact unquantized `f16/f16` KV capacity) and native Windows 11 RTX 3090 runs.

1. **Exact full-vocab (202,048) KLD vs unquantized `f16/f16` KV** *(Colab A100 40 GB Linux, fixed mixed-domain corpus, `results/colab_f16_kld_summary.json`)*:
   - `GLIMMER_Q8_ATTN=1` (`Q8_blk`) is statistically indistinguishable from 2-plane QK at 32K–524K (`ΔKLD ≤ +0.00032 nats`, `|z| ≤ 0.5`).
   - Hybrid `1m` (`q4_1/q4_1` global + `q8_0/q8_0` SWA) tracks `q8_0/q8_0` closely across all four depths: `0.00256` nats @ 32K (`98.48%` top-1), `0.00245` @ 131K (`98.63%`), `0.00927` vs `0.00828` @ 262K (`97.70%` vs `97.66%`), `0.02560` vs `0.02868` @ 524K (`93.93%` vs `94.13%`). Cross-depth values reflect different tail scoring windows (`16,380` / `2,047` / `2,047` / `511` tokens per depth) as well as depth.
   - Dropping SWA from `q8_0` to `q4_1` is the one consistent multi-depth hit (`+0.0048` to `+0.0065` nats), which is why `1m` keeps SWA at `q8_0` and reserves SWA `q4_1` for `batch128`.
2. **Paired single-binary GPQA-Diamond 100 A/B** *(Colab A100 40 GB Linux, `reasoning_effort=high`, Meta `T=1.0`, 16K base + 32K retry, strict visible-content grading, `results/colab_gpqa100_ab_summary.json`)*:
   - `q8_0/q8_0` global + `q8_0` SWA: **91/100 (91.0%)** strict, **91/99 (91.9%)** completed (1 final truncation).
   - `q4_1/q4_1` global + `q8_0` SWA (`1m` mode): **92/100 (92.0%)** strict, **92/98 (93.9%)** completed (2 final truncations).
   - Paired exact McNemar `p = 1.000` (90 both pass, 7 both fail, 3 discordant).
3. **Native RTX 3090 524K / 786K / 960K 8-needle synthesis** *(Windows 11, `-np 8 -kvu`, `reasoning_effort=low`, Meta `T=1.0`, `results/v044_rtx3090_1m_needle_summary.json`)*:
   - **24/24 needles (100%)** retrieved with exact 8-character codes, exact depths (`3%–94%`), exact checksums, exact integer sums, and exact sorted code lists across `524,503`, `786,662`, and `960,230` tokens (`finish_reason="stop"`, 0 crashes). Under `reasoning_effort=low` without a code tool, mental 8-way 17-bit bitwise XOR missed on all three runs (`xor_ok: false`).
4. **Native RTX 3090 520K 5-turn agentic coding loop** *(Windows 11, `-np 8 -kvu`, 103-file repo, `520,000` exact tokens, Meta `T=1.0`, `results/v044_rtx3090_520k_agentic_summary.json`)*:
   - Located and patched both buried bugs in parallel on Turn 0, self-corrected `run_tests` args on Turn 2, passed **6/6 strict-JSON tool calls** with zero hallucinated paths, and passed **9/9 independent `unittest` checks** (`strict_pass: false` solely because the harness expected a post-`submit_answer` prose `stop` turn).
5. **Isolated Agentic Head-to-Head vs Qwen4-35B-A3B (Seppia v0.7.0)** *(Windows 11 RTX 3090 262.5 W, `reasoning_effort=high`, [benchmarks/h2h-agentic/README.md](benchmarks/h2h-agentic/README.md))*:
   - Hidden suites: Muse Glimmer **49/49** in 412 s / 42 turns / 0 tool errors vs Qwen4 **46/49** in 445 s / 65 turns / 5 tool errors (blind code audit `7.2` vs `5.7`). Extra torture: `16 pass / 2 fail / 1 timeout` vs `16 pass / 3 fail`.

## Rejected Experiments (Measured, Reverted Byte-Exact)

Every rejected kernel and serving experiment is logged with exact `cuobjdump`/`nsys` data in `results/v044_rejected_experiments_summary.json` and [RESULTS.md](RESULTS.md):

- **`GLIMMER_W16_DBUF=1` (2-stage W16 `q4_1` double-buffering):** spilled `STACK:24`, regressed 505K prefill `-4.7%` and decode `-2.6%` (off by default).
- **`--backend-sampling` (`-bs`):** full 202K vocab GPU argsort/softmax added `~15–16 ms/step`, losing `-10.0%` at `N=32` (`872.1` vs `969.2 tok/s`). Replaced by `topk.max_rows=256` (`0.20 ms/step`, `0.199 ms` in JSON).
- **`CAUSAL_CLAMP` in W16 prefill:** with `LLAMA_ARG_BATCH=1536`, `n_kv` already contains only past+current ubatch tokens (`~0.15%` triangular tail at 505K), while the tail scan added `STACK:8` and lost `-1.8%` at 131K. Reverted byte-exact.
- **`u4_mul_mat_s8_sliced` (`BK=64` 2D weight-staged GEMM):** 4 barriers/unit + `BM=32` L2 activation amplification added `+8.92 ms/step` at `N=64` (`-11.6%` @ `N=64`, `-17.7%` @ `N=128`, `-19%..-22%` prefill). Reverted byte-exact.
- **`GLIMMER_U4_S8` at `N=32`:** `P=3` outperforms `S8` at `M=32` (`946.0` vs `624.5 tok/s`, `-34.0%`; and `1,064.1` vs `606.9` on `S8=64` vs `S8=1`), so `S8` activates at `ncol >= 64`.
- **Earlier v0.2/v0.3 rejections:** `HOIST_Q` (`-11.4%`), occupancy-2/W16 128-reg decode, INT8-PV, resident-Q, and `LLAMA_Q4U=0` stock `Q4_K+MMQ`.

## Install

### Prebuilt Binaries (v0.4.1)

Download `glimmer-turbo-win-cu131-sm86.zip` from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest):

- **Asset:** `glimmer-turbo-win-cu131-sm86.zip` (local build `glimmer-turbo-win-cu131-sm86-v0.4.1.zip`), **64,603,895 B**, SHA-256 `f68bd10e75595b3e9aec6d10545f1ede6d0e9972ee191e5395328f01920298e3`
- **Key binaries inside `llama.cpp\build\bin\` (11 files, no NVIDIA runtime DLLs):**
  - `ggml-cuda.dll`: `71,075,840 B`, SHA-256 `868c9ec76a30a137cfbbcdcfeb1859f90e1a3b14b207137a9c8cd0623bd2c848`
  - `ggml-cpu.dll` (portable AVX2, `0` AVX-512 `zmm`): `1,147,392 B`, SHA-256 `8c455df7ae083a194b2d86b183b93f5f109a27cd6120e3ef16b879d6eaf1f349`
  - `llama.dll` (updated in v0.4.1): `3,876,864 B`, SHA-256 `377f5146410b57d560846125f7572b24d6abd1c304bf175284e2c11735a12958`
  - `llama-server.exe`: `11,264 B`, SHA-256 `86730b0d6c0121047b4e2a5381b2e61df1090f3a30747d7d5c6403ecb9b76897`
  - `llama-common.dll`: `9,859,584 B`, SHA-256 `0b960374af37d6e68342fa53358eb5b51604242885bca263748c7ff64f6b2854`
  - Full 11-file manifest in `README-release.txt` inside the zip and `results/MANIFEST.json`.

Unzip in the repository root (creates `llama.cpp\build\bin\`), then download the Meta GGUF files and start:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

CUDA Toolkit 12.8+ (built with 13.1) is required for `cublas64_*`, `cublasLt64_*`, and `cudart64_*`; `start.ps1` copies them beside `llama-server.exe` if missing.

### Build from Source

Requires Windows 11 x64, an RTX 3090 24 GB (`sm_86`), CUDA Toolkit 12.8+, Visual Studio 2022 Build Tools (Desktop C++ workload), Git for Windows (`git`, `curl.exe`, `tar.exe`), Python 3.10+, and ~23 GB free disk space.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`build.ps1` fetches pinned `llama.cpp` (`e922afc6eaafefa3aafe1ef5a806643171b46841`), verifies all 6 patch SHA-256s and patched CUDA source hashes, configures portable non-AVX-512 CPU flags (`-DGGML_NATIVE=OFF -DGGML_AVX512=OFF ...`), and compiles `llama-server`, `ggml-cuda`, and `llama-perplexity`.

### Starting the Server

```powershell
# Default: true 1M unified pool (-np 8 -kvu, global q4_1 / SWA q8_0, port 18020)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1

# 512K single-stream q8_0/q8_0 KV (max single-stream speed + 3.6-4.0 GiB VRAM headroom)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 512k

# High-concurrency 64-slot unified 262K pool (1,059-1,126 tok/s batched + 226 tok/s N=1 DFlash)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch64

# Extreme 128-slot unified 524K pool (1,243 tok/s @ N=128, no draft, >4 GiB VRAM free)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch128

# 1M with global q8_0 K / q4_1 V + SWA q8_0
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 1m-q8k

# Optional Anthropic compatibility proxy (18020 -> 18030)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020
```

`start.ps1` exposes `-Mode` (`1m` default, `512k`, `batch64`, `batch128`, `1m-q8k`), `-Ctx`, `-Np`, `-DraftNp`, `-SpecBusyMax`, `-Kvu`, `-Port` (default `18020`), `-GpuVision`, `-MinFreeMiB` (default `1024`), `-ModelsDir`, `-BuildDir`, `-SkipGuard`, `-CurrentDate`, `-Gpu`, and `-Lora` / `-LoraScale`. It pins `current_date` via `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` (safe under PowerShell 5.1 and restored on exit) so prefix caches survive midnight. The server binds `127.0.0.1` only with no API key and serves model alias `muse-glimmer-1.5-30b`.

### Using local Muse Glimmer GGUF files

After building or unpacking the server, use `-ModelPath` to launch an existing
Muse Glimmer 1.5 30B GGUF in place, without running the model downloader.
Start with a short text-only session:

```powershell
$dir = 'D:\Local Models\Muse Glimmer'
$target = Join-Path $dir 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
.\scripts\start.ps1 -ModelPath $target -Mode 512k -Ctx 8192 -Np 1
```

Stop the server before trying another configuration. Add either or both
of these parameters to the same command for compatible companion files:

- `-MmprojPath "$dir\mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"` enables vision (CPU by default).
- `-DraftPath "$dir\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"` enables DFlash, except in `batch128`.

Without `-ModelPath`, the original Meta filenames and mode defaults under
`-ModelsDir` still apply. Custom files are user-supplied. Verify their hashes
before use. The launcher checks paths and rejects empty files and partial
download extensions. Other quantizations may miss the Q4_U fast path, so
measure memory and throughput before increasing context.

### Multi-GPU Selection

`-Gpu 1` (index or GPU UUID) sets `CUDA_VISIBLE_DEVICES`, sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` for numeric indices so CUDA and `nvidia-smi` match, and directs the free-VRAM guard to that card (tested by `@GeneralEtho` with an RTX 3090 alongside an RTX 4080).

### LoRA Adapters (Community Measurement)

`-Lora path\adapter.gguf -LoraScale 1.1` loads a LoRA adapter at a set scale. Because `llama-server`'s `--lora-scaled FILE:SCALE` splits at the first colon (breaking Windows drive letters), `start.ps1` launches from the adapter directory with a bare filename.

Community measurements reported by `@GeneralEtho` (Issue #1 / PR #2; AtomicChat rank-1 refusal-direction adapter at scale 1.1, 131K context, 512k-mode flags, RTX 3090 at 250 W, Windows 11, 4 code + 4 creative prompts — not maintainer-reproduced):

| Target | Code & explanations | Creative writing |
|---|---:|---:|
| Meta INT4, no adapter | 193–244 tok/s | 96–103 tok/s |
| Meta INT4 + rank-1 adapter (1.1) | 204–225 tok/s (one 109 outlier) | 99–122 tok/s |
| Baked Q4_K_M (no Q4_U) | 109–132 tok/s | 54–98 tok/s |

Re-quantized GGUFs lose uniform Q4_K blocks and fall off the Q4_U kernels; keeping the Meta INT4 target with a rank-1 adapter preserves Q4_U speed.

### Compatibility Proxy

For clients sending Anthropic-style fields (`system`, `input_schema`, `tool_use`, `tool_result`) or `no_think` top-20 logprob calls via `/completion`, pass `-ProxyPort` to run `proxy/anthropic_compat_proxy.py` with `config/glimmer-compat.jinja`. Standard OpenAI clients (including native `enable_thinking=false`) can connect directly to `llama-server`.

## Troubleshooting

- **Free VRAM guard trips:** close GPU apps, pass `-MinFreeMiB`, or pick a smaller pool (`-Mode 512k` / `-Ctx 262144`).
- **Missing CUDA runtime DLLs:** install CUDA Toolkit 12.8+ or pass `-CudaHome` to `build.ps1`.
- **Exception `0xc000001d` in `ggml-cpu.dll` on older zips:** caused by AVX-512 instructions on non-AVX-512 CPUs (e.g., Intel 12th–14th gen, Zen 3). Fixed in v0.4.0 (`-DGGML_NATIVE=OFF`, verified `0` `zmm` instructions).
- **First image request takes ~12 s:** vision projector runs on CPU by default (`--no-mmproj-offload`); `-GpuVision` speeds up vision at the cost of ~1.7 GiB VRAM.
- **Cold 512K–960K prefill takes 12–35 minutes:** quadratic attention dominates cold long prefill (`449–703 tok/s`); prefix caching brings subsequent turns at 522K down to `1.2–1.4 s` TTFT.

## Limits

- Tested only on native Windows 11, one RTX 3090 24 GB (`sm_86`), CUDA 13.1, and MSVC 19.44. Linux, Ada/Blackwell, and multi-GPU tensor-parallel setups are untested here.
- Speeds were measured under a 262.50 W custom Afterburner profile (`+250 MHz` memory, undervolt); stock 350 W comparisons are in [RESULTS.md](RESULTS.md).
- Exact F16-KV KLD and paired GPQA-100 runs executed on a Colab A100 40 GB Linux VM because 1M unquantized `f16/f16` KV does not fit in 24 GB VRAM; they establish quantization fidelity, not Windows 3090 speed.
- 1M context with `q8_0/q8_0` global KV does not fit in 24 GB VRAM (`1m` uses global `q4_1/q4_1` + SWA `q8_0/q8_0`; `1m-q8k` uses global `q8_0/q4_1` + SWA `q8_0/q8_0`).
- Neither `llama-server` nor the optional proxy has authentication; keep both bound to `127.0.0.1`. `bench/eval_suite.py` executes generated HumanEval code without a sandbox.

## Files

- `patches/`: six incremental patches verified to apply cleanly with `git apply --check --whitespace=error-all`:
  - `glimmer-turbo.patch` (`8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`)
  - `glimmer-w8-attn.patch` (`01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead`)
  - `glimmer-v030-longctx.patch` (`c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`)
  - `glimmer-nothink-parser.patch` (`512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0`)
  - `glimmer-v040-1m-concurrency-sm86.patch` (`e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33`, 193,501 B)
  - `glimmer-v041-compact-mask-guards.patch` (`14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d`)
- `proofs/verify_kernel_proofs.py`: CPU-only NumPy proofs covering Q4_1/Q8_blk bounds, exhaustive `16^4` `Q4_U -> s8` sign extension, `IMMA.16832.S8` 82-SM wave fill, `(seq_id << 23) | pos` packing, `topk` `786×` D2H reduction, and exact 24 GB VRAM capacity for `N=1..128`.
- `scripts/`: `setup.ps1`, `build.ps1`, `download_models.ps1`, `start.ps1`, and parallel model downloader.
- `results/`: 104 sanitized JSON files + `MANIFEST.json` (SHA-256 verified for every result, patch, and v0.4.0 binary).
- `RESULTS.md`: full benchmark tables, hardware profile comparisons, quality evaluations, and rejected-experiment records.
- `tests/`: Python unit/integrity suite run in CI (`python -m unittest discover -s tests -v`).

## License

Original code in this repository is MIT. Upstream `glimmer-turbo` and `llama.cpp` are MIT; the Meta-derived chat template is Apache-2.0. See `NOTICE.md` and `CITATION.cff`. Model weights are fetched separately from `meta-models/Muse-Glimmer-1.5-30B-GGUF` revision `916bf4e6737f6e99751310a7d4c569f21da516aa` with exact SHA-256 verification. Not affiliated with Meta or `llama.cpp`.
