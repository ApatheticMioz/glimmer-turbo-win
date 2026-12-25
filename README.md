# glimmer-turbo-win

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![Platform](https://img.shields.io/badge/Windows%2011-CUDA%2013.1%20sm__86-76B900)](scripts/build.ps1)
[![Linux](https://img.shields.io/badge/Linux-experimental%20scripts-555555)](scripts/build.sh)
[![Context](https://img.shields.io/badge/context-1M%20unified%20KV-blue)](RESULTS.md)
[![CPU](https://img.shields.io/badge/CPU-portable%20AVX2%20(0%20AVX--512)-brightgreen)](scripts/build.ps1)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

High-throughput native Windows 11 (`sm_86`) inference engine for **Muse Glimmer 1.5 30B INT4** (+ DFlash-2 2.8B drafter + ViT-G/14 1.8B vision) on a single **24 GB RTX 3090**. Built on [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) and pinned `llama.cpp` (`e922afc6`) with 7 audited patches, portable AVX2 CPU binaries (`0` AVX-512 `zmm` instructions), machine-checked kernel proofs, and verified end-to-end benchmarks at Meta's recommended sampling (`T=1.0, top_p=0.95, top_k=64, min_p=0.0`). Experimental Linux build and launch scripts are included in `scripts/`.

> [!IMPORTANT]
> **Successor Engine Available: [Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge) (`v0.2.0`)**
>
> This repository (`v0.7.1`) remains available as the `llama.cpp`-based Windows/Linux build (including `--lora-scaled` adapter support, SRPF scheduling, zero-fallback vision guards, and verified `2M` `ISTA GSQ-RCO IQ3_XXS` unified KV pool support). Active development of the next-generation engine has moved to **[Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge)**, a standalone single-binary **Rust + `sm_86` CUDA/PTX** engine covering Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` `ISTA GSQ-RCO IQ3_XXS` with WHT-256 INT8 Tensor Core prefill), and Profile 3 (`Unbound + Spellbreak F16 LoRA`).
>
> **Running local coding agents?** Pair either engine with **[Castor](https://github.com/usecastor/castor)** ([usecastor.dev](https://usecastor.dev)), an open-source MCP local execution harness that delegates codebase reading, edits, and test runs to the local GPU while keeping cloud models focused on planning and review.

---

## Highlights (`v0.7.1`)

- **SRPF Prompt Scheduler (`patches/glimmer-v070-srpf-sched.patch`, SHA-256 `ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2`):** Orders pending prompt admission by shortest remaining prompt tokens with anti-starvation aging.
- **Zero-Fallback Vision Guards (`patches/glimmer-v070-zero-fallback.patch`, SHA-256 `f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908`):** Removes silent CPU vision fallback (`enable_cpu_fallback`) and fails explicitly on invalid offload combinations or OOM.
- **Canonical 3-Profile Alignment (`scripts/start.ps1`, `scripts/start.sh`):** Profile 1 (`1m`), Profile 2 (`2m` `ISTA GSQ-RCO IQ3_XXS`, `1,214,114` active prompt tokens `8/8` recalled on `350 W`), and Profile 3 (`-Lora` `Unbound + Spellbreak F16 LoRA`).

### Prior Release Highlights (`v0.6.0`)

- **W8A8 Tensor-Core Prefill (`glimmer-prefill-w8a8.cu`):** paired 48-register WHT-256 `Q4_U -> INT8` dequantization + fused `SwiGLU -> WHT-256 -> down_proj` (zero F32 intermediate, `-287 MiB` scratch) + SWA `q8_0` prefill — **`1,947 tok/s`** @ 32K (`+20.5%` vs `v0.4.1`, `+58%` vs stock `llama.cpp`), **`1,487 tok/s`** @ 131K, **`775 tok/s`** @ 524K, **`538 tok/s`** @ 875K under a **262.5 W** power cap.
- **Lossless Long-Context & Burst Decode:** **Mask-Free Tree Attention** (`GLIMMER_TREE_MASK_FREE=1`, bit-exact `+6.3%`), **HiDraft** (`arXiv:2612.14420`) lossless distant-page DFlash-2 KV, **Zero-Entropy Speculation (`ZE`)** with fast top-N grammar expansion (`199–475 tok/s` live structured tool-calling), and **`SuffixDrafterV5` + `M=32` burst verify** — **`1,056.7 tok/s`** code-edit burst, **`358.5 tok/s`** @ 32K, **`211.9 tok/s`** @ 131K, **`85.6 tok/s`** @ 524K, **`64.1 tok/s`** @ 875K (`5.8×` vs ExLlamaV3 `11.0 tok/s` @ 904K).
- **Multi-Agent Concurrency & Swarm:** fixed DFlash-2 prompt sharing + **Cascade S1** parity fix + dynamic **`K(B)`** speculation + `u4` `ncol >= 33` threshold + **Sarathi chunked prefill** (`--prefill-batch-size 512`) — **`312–324 tok/s`** (`N=4`), **`407.5 tok/s`** (`N=8`), **`729.1 tok/s`** (`N=16`), **`1,069 tok/s`** (`N=32`), **`1,139.6 tok/s`** (`N=64`); 16K shared-prefix **Swarm `N=8`** **`15.10 s` wall** (`7/8` workers prefill `14` tokens vs `16,157` full prompt); asymmetric heavy+7-worker TPOT **`30.9 ms`** (`50×` faster than `v0.4.1`'s `1,546 ms`).
- **Fast Vision & Warm Restore Inside 1M VRAM:** `--mmproj-vram-swap` GPU ViT encoding (**`4.70 s`** total wall vs `11.88 s` CPU, `6/6` exact, zero `#26873` VRAM leak) + **208.8 ms** warm 32K pinned-RAM KV restore (`~80×` vs cold).
- **Win11 Desktop-Friendly Footprint:** defaults to `2 + 2 GiB` pinned host RAM (`19.55 / 31.1 GB` total system RAM), `-t 4 --poll 0` (`3%` idle / `19%` `N=8` CPU), and **`1,627 MiB`** free VRAM on full `1M -np 8 -kvu`.
- **Verified Lossless Quality (`T=1.0`, reasoning ON):** **GPQA-Diamond `92/100` (`92.0%`)**, **HumanEval `40/40` (`100%`)**, **GSM8K `39/40` (`97.5%`)**, **5/5** strict-JSON tool calls, **4/4** exact NIAH through **874,869 tokens**.

---

## Performance (`RTX 3090 24 GB`, `262.5 W`, Windows 11 Native)

All `v0.6.0` numbers measured on one native Windows 11 box (`RTX 3090 24 GB`, `sm_86`, `262.50 W` undervolt / `+250 MHz` mem, Ryzen 7 7700, 31.1 GiB RAM) at Meta's recommended sampling (`T=1.0, top_p=0.95, top_k=64, min_p=0.0`, reasoning ON, `results/v060_rtx3090_full_summary.json`).

### Single-Stream, Long Context & Vision (`1M -np 8 -kvu`, Vision Loaded)

| Workload | `v0.6.0` (Recommended `T=1.0`) | `v0.4.1` Shipped | External Baselines (RTX 3090) |
|---|---:|---:|---|
| **Code / Edit Burst (`M=32`)** | **1,056.7 tok/s** server decode (`0.89 s` wall / `578 tok/s` e2e) | ~308–345 tok/s | `36.6 tok/s` stock `llama.cpp` Q4_K+MMQ |
| **32K Cold Prefill / Decode** | **1,947.0 / 358.5 tok/s** (`niah=100%`)† | 1,616.2 / 307.7 tok/s | `1,230.2 / 36.6` stock `llama.cpp` |
| **32K Warm TTFT (In-Slot / RAM Restore)** | **138.2 ms** (`32,809` cached) / **208.8 ms** (`32,810` cached)† | 17–26 s cold | `~80×` faster than cold |
| **131K Cold Prefill / Decode** | **1,487.0 / 211.9 tok/s** (`niah=100%`) | 1,262.3 / 205.2 tok/s | `50.5 tok/s` decode ExLlamaV3 sm86/Tree-16 |
| **524K Cold Prefill / Decode** | **775.0 / 85.6 tok/s** (`1,068 MiB` free) | 632.2–702.8 / 116.5 tok/s* | `34.7 tok/s` decode ExLlamaV3 sm86/Tree-16 |
| **875K Near-1M Prefill / Decode** | **537.7 / 64.1 tok/s** (`699 MiB` free) | 449.4 / 74.9 @ 960K* | `424.7 / 11.0 tok/s` ExLlamaV3 @ 904K (`5.8×` decode) |
| **Live Grammar Tool-Calling (5 turns)** | **5/5 valid · 198.7–475.2 tok/s** | 225–247 tok/s | Zero `"x"` placeholders (`#35393`) |
| **Vision Encode (`--mmproj-vram-swap`)** | **4.70 s wall · 6/6 exact · 0 leak** | 11.88 s wall (CPU) | `-1,064 MiB` post-image VRAM delta |

*\*`v0.4.1` 505K–960K decode used greedy / `reasoning_effort=low` structured 8-needle JSON with higher repetitive acceptance; `v0.6.0` uses open-ended `T=1.0` `xhigh` reasoning. †32K `1,947.0 / 358.5`, `208.8 ms`, `N=8` `407.5`, and `5/5` tool-calls (`4K` cap) reflect the shipped Win11 defaults (`2+2 GiB` pinned, `-t 4 --poll 0`); the initial `8+4 GiB` `-t 8` pass (`1,831.8 / 250.6`, `248.4 ms`, `388.5`) is also retained in `results/v060_rtx3090_full_summary.json`.*

### Concurrency & Multi-Agent Workloads (`T=1.0`, Unified `-kvu` Pool)

| Regime | `v0.6.0` Pure Decode (Wall Agg) | `v0.4.1` Shipped | Stock `llama.cpp` MMQ |
|---|---:|---:|---:|
| **`1m` (`-np 8`) `N=2 / 4 / 8`** | **220.3 / 323.6 / 407.5 tok/s** (`211 / 267 / 354` wall) | 190 / 195 / 327 tok/s | — |
| **Swarm `N=8` (16K Shared Prefix)** | **15.10 s wall** (`7/8` workers prefill `14` tok) | ~78 s unshared (`~5.2×` wall) | — |
| **Asymmetric `1×131K + 7×4K`** | **32.3 tok/s med · 30.9 ms TPOT** | 0.65 tok/s · 1,546 ms TPOT | **`50×` lower worker TPOT** |
| **`-np 16` (`524K`) `N=8 / 16`** | **406.9 / 729.1 tok/s** (`348 / 532` wall) | — | — |
| **`batch64` (`262K`) `N=32 / 64`** | **1,069.0 / 1,139.6 tok/s** (`800 / 747` wall) | 1,059.2 / 1,108.9 tok/s | 617.0 / 692.7 tok/s |
| **`batch128` (`524K`) `N=128`** | *(supported via `-Mode batch128`)* | 1,243.4 tok/s | — |

### Quality Gate (`v0.6.0` Portable Binary, `T=1.0`, `top_p=0.95`, `top_k=64`, Reasoning ON)

| Benchmark | `v0.6.0` (RTX 3090 Native Win11) | `v0.4.1` / Colab A100 Reference |
|---|---:|---:|
| **GPQA-Diamond (`N=100`, 32K cap)** | **92 / 100 (`92.0%`)** (`3` trunc, `94.8%` completed) | `83/100` (`v0.4.1` 16K cap) · `92/100` (Colab A100 `q4_1`) · `91/100` (`q8_0`) |
| **HumanEval (`N=40`, 16K cap)** | **40 / 40 (`100.0%`)** (`0` trunc) | `40/40` (`100%`) |
| **GSM8K (`N=40`)** | **39 / 40 (`97.5%`)** (`0` trunc) | `39/40` (`97.5%`) |
| **NIAH (`32K / 131K / 524K / 875K`)** | **4 / 4 (`100%`)** exact verbatim | `24/24` (`v0.4.1` 8-needle @ 524K–960K) |
| **5-Turn Tool-Calls / Vision** | **5 / 5** strict JSON · **6 / 6** shapes/colors | `6/6` tool calls (`v0.4.1` 520K) |

---

## Quick Start

### Option 1: Prebuilt Windows Binaries (`v0.7.1`, Portable AVX2)

Download `glimmer-turbo-win-cu131-sm86.zip` from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest) (`65,563,885 B`, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`), extract into the repo root, and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

Requires CUDA Toolkit 12.8+ (13.1 tested); `start.ps1` copies `cublas64_*`, `cublasLt64_*`, and `cudart64_*` beside `llama-server.exe` if missing.

### Option 2 — Build from Source

Requires Windows 11 x64, RTX 3090 24 GB (`sm_86`), CUDA Toolkit 12.8+, Visual Studio 2022 Build Tools (Desktop C++), Git for Windows, Python 3.10+, and ~23 GB free disk space:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

`scripts\build.ps1` fetches pinned `llama.cpp` (`e922afc6`), verifies all 7 patch SHA-256s and patched CUDA hashes, and compiles with `-DGGML_NATIVE=OFF -DGGML_AVX512=OFF` (`dumpbin /disasm ggml-cpu.dll`: **`0` `zmm` instructions**).

### Option 3 - Linux (experimental)

Linux build, model-download, and launch scripts are provided alongside the Windows scripts. The v0.6.0 patch chain includes Linux fallbacks for the Windows-specific code paths; the Linux scripts apply the same 7 patches and verify that the resulting CUDA source files are byte-identical to the Windows build. Linux CI checks script syntax, patch application, and key CUDA source hashes. A full Linux CUDA compile and GPU run has not yet been verified, so Linux support is currently experimental.

Requires Linux x86_64, an NVIDIA RTX 30-series or newer card (RTX 3090 expected), a recent NVIDIA driver, CUDA Toolkit 12.8+ (13.1 used for the Windows build), `git`, `cmake`, a C++ compiler, `curl`, `tar`, and about 23 GB free disk space.

```bash
scripts/build.sh              # fetch pinned llama.cpp, verify + apply 7 patches, compile
scripts/download_models.sh    # target + DFlash-2 drafter + vision projector (~19 GB)
scripts/start.sh              # default 1m mode, OpenAI API on http://127.0.0.1:18020/v1
```

Linux launcher examples:

```bash
scripts/start.sh 512k                       # 512K single-stream q8_0 KV
scripts/start.sh 2m --model path/iq3_xxs.gguf --draft path/dflash.gguf --mmproj path/mmproj.gguf
scripts/start.sh batch64                    # 262K, 64 slots
scripts/start.sh --gpu 1 --port 18020       # select GPU and port
scripts/start.sh --lora path/adapter.gguf --lora-scale 1.0
scripts/start.sh --cpu-vision               # keep vision on CPU
scripts/start.sh --proxy-port 18021         # add OpenAI/Anthropic compatibility proxy
```

`scripts/build.sh --help` and `scripts/start.sh --help` list all options. Build logs are written to `llama.cpp/build/build.log`. If CUDA is installed under `/opt/cuda`, pass `--cuda-home /opt/cuda`; if `nvcc` is in a custom location, pass `--nvcc /path/to/nvcc`.

Related Linux implementations:

- [ApatheticMioz/glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge): successor standalone Rust + `sm_86` CUDA engine (1M unified context, OpenAI + Anthropic APIs, cross-platform Windows + Linux `build.rs` / `gguf.rs`, Linux GPU runtime not yet verified).
- [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo): upstream Linux baseline.
- [skyline624/glimmer](https://github.com/skyline624/glimmer): independent Linux-first C#/.NET 10 engine with a 262,144-token context window. No license file is currently present; read/run only, do not copy code.

### Launch Presets (`scripts\start.ps1`)

Canonical 3-profile alignment (same model variants as the Glimmer Forge profiles):

| Profile | Target model / adapter | Mode / flags |
|---|---|---|
| Profile 1 (quality 1M) | Unsloth `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | `-Mode 1m` |
| Profile 2 (2M unified) | ISTA `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | `-Mode 2m` (`-ot token_embd.weight=CPU`, SWA `q4_1`, reduced pinned host/cache, `--image-max-tokens 1024`) |
| Profile 3 (abliterated) | `Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf` + optional Spellbreak F16 LoRA | `-Mode 1m -Lora path\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf` |

```powershell
# Default: 1M unified pool (-np 8 -kvu, W8A8 prefill, HiDraft 2 GiB, Mask-Free Tree, VRAM-swap vision)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1

# 2M unified pool (-c 2097152 -np 8 -kvu, -ot "token_embd.weight=CPU" for 2M quants like ISTA GSQ-RCO IQ3_XXS)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 2m -ModelPath path\iq3_xxs.gguf -DraftPath path\dflash.gguf -MmprojPath path\mmproj.gguf

# 512K single-stream q8_0/q8_0 KV
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 512k

# High-concurrency 64-slot / 128-slot pools
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch64
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch128

# Multi-GPU selection, LoRA, CPU vision, or optional Anthropic compatibility proxy
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gpu 1 -Lora path\adapter.gguf -LoraScale 1.1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -CpuVision
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020
```

---

## Verified Release Checksums (`v0.7.1`)

- **Archive:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.7.1.zip`, `65,563,885 B`, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`)
- **Key binaries:**
  - `ggml-cuda.dll`: `72,109,568 B`, SHA-256 `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c`
  - `ggml-cpu.dll`: `1,147,392 B`, SHA-256 `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5`
  - `llama.dll`: `3,909,120 B`, SHA-256 `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96`
  - `llama-common.dll`: `9,988,096 B`, SHA-256 `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c`
  - `mtmd.dll`: `4,340,224 B`, SHA-256 `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96`

### Prior Release Checksums (`v0.7.0`)

- **Archive:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.7.0.zip`, `65,563,885 B`, SHA-256 `c19393844c831b91cd32700ede6e01ae8eb1c1e1b3c2d363b491c84e07b859fb`)

### Prior Release Checksums (`v0.6.0`)

- **Archive:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.6.0.zip`, `65,548,932 B`, SHA-256 `ac22208c349a69af46cbfa8cb525ab917ec404c1f534a50793b15415c03f5707`)
- **Key binaries (`llama.cpp\build\bin\`, 11 files, full manifest in `results/MANIFEST.json`):**
  - `ggml-cuda.dll`: `72,097,280 B`, SHA-256 `fd7d493bcbf0428c1ae5b46a83b55a9262cf0f22709f03ba8e21f8e2e9adb1f2`
  - `ggml-cpu.dll` (`0` AVX-512 `zmm`): `1,147,392 B`, SHA-256 `4efd674ba62c64dcfc44d454eef94e23b5b9f0d665b793dc1de8a1ef716d8cbf`
  - `llama.dll`: `3,905,536 B`, SHA-256 `f062c26b51e6b344045c0a8e8a3d5ddc40a7268418fba0576817e9443979ace0`
  - `llama-common.dll`: `9,987,584 B`, SHA-256 `c11c9c016a1afa2c6a7bbf133d55b068eeb60d0c81b50534a27a1f46b1bf9432`
  - `llama-server-impl.dll`: `7,802,880 B`, SHA-256 `86ec0a28ff46946bba8ffbe56a049441cae19a821993d498f733c362d31a4bf2`
  - `llama-server.exe`: `11,264 B`, SHA-256 `0b7d13faf865d301638adeded89c133996f592ba30f0758ea24bfaec6d0c09c8`

## Repository Map & Patch Chain

- **`patches/`** — 7 incremental LF-only patches verified with `git apply --check --whitespace=error-all`:
  1. `glimmer-turbo.patch` (`8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`)
  2. `glimmer-w8-attn.patch` (`01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead`)
  3. `glimmer-v030-longctx.patch` (`c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`)
  4. `glimmer-nothink-parser.patch` (`512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0`)
  5. `glimmer-v040-1m-concurrency-sm86.patch` (`e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33`)
  6. `glimmer-v041-compact-mask-guards.patch` (`14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d`)
  7. `glimmer-v060-w8a8-hidraft-maskfree-swarm.patch` (`5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd`, 66 files, `648,951 B`)
- **`proofs/`** — CPU-only mathematical proofs (`verify_kernel_proofs.py`, `verify_cascade_lse.py`, `verify_q4u_wht256.py`, `verify_u4_p2_p1.py`, `verify_ze_suffix.py`) run in CI.
- **`results/` & [RESULTS.md](RESULTS.md)** — 105 sanitized benchmark JSONs, `MANIFEST.json`, full v0.4.x–v0.6.0 data, and rejected experiments.
- **`scripts/` & `tests/`** - PowerShell setup/build/launch scripts, experimental Linux `build.sh` / `download_models.sh` / `start.sh`, `build_glimmer_pmi.py`, and CI integrity suite (`python -m unittest discover -s tests -v`).

## Limits & Security

- Tested on native Windows 11, one RTX 3090 24 GB (`sm_86`, 262.5 W undervolt), CUDA 13.1, MSVC 19.44. Stock 350 W prefill comparisons and Colab A100 F16-KV KLD references are separated in [RESULTS.md](RESULTS.md). Linux build/launch scripts are provided but not yet compile/run-verified on Linux.
- `1m` mode uses hybrid `q4_1` global / `q8_0` SWA KV (`q8_0` global at 1M exceeds 24 GB VRAM).
- Both `llama-server` and the optional proxy bind `127.0.0.1` with no authentication. `bench/eval_suite.py` runs HumanEval code unsandboxed.

## License

Original code is MIT. Upstream `glimmer-turbo` and `llama.cpp` are MIT; the Meta-derived chat template is Apache-2.0. See [NOTICE.md](NOTICE.md) and [CITATION.cff](CITATION.cff). Not affiliated with Meta or `llama.cpp`.
