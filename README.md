# glimmer-turbo-win

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![Platform](https://img.shields.io/badge/Windows%2011-CUDA%2013.1%20sm__86-76B900)](scripts/build.ps1)
[![Linux](https://img.shields.io/badge/Linux-experimental%20scripts-555555)](scripts/build.sh)
[![Context](https://img.shields.io/badge/context-1M%20%2F%202M%20unified%20KV-blue)](RESULTS.md)
[![CPU](https://img.shields.io/badge/CPU-portable%20AVX2%20(0%20AVX--512)-brightgreen)](scripts/build.ps1)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`glimmer-turbo-win` is a native Windows 11 (`sm_86`) `llama.cpp` build for **Muse Glimmer 1.5 30B INT4** with the DFlash-2 2.8B drafter and ViT-G/14 vision on one 24 GB RTX 3090. It is built on [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) and pinned `llama.cpp` (`e922afc6`), with 9 audited patches, portable AVX2 CPU binaries (0 AVX-512 instructions), CPU-checked kernel proofs, and Windows launch presets for three model profiles.

> [!IMPORTANT]
> **Successor engine: [Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge) (`v0.2.2`)**
>
> This repository (`v0.7.2`) remains the `llama.cpp`-based route for Windows and experimental Linux, with `--lora-scaled` adapter support, SRPF prompt scheduling, zero-fallback vision guards, and a verified 2M `ISTA GSQ-RCO IQ3_XXS` unified KV pool. The newer standalone Rust + `sm_86` CUDA engine lives at **[Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge)**: 1M Meta/Unsloth `Q4_K`, 2M `ISTA GSQ-RCO IQ3_XXS` with WHT-256 INT8 Tensor Core prefill, and `Unbound + Spellbreak F16 LoRA`.
>
> Pairing with a local coding agent? **[Castor](https://github.com/usecastor/castor)** ([usecastor.dev](https://usecastor.dev)) is an open-source MCP harness that sends repository reading, edits, and test runs to the local 3090.

---

## Highlights (`v0.7.2`)

- **W8A8 short-prompt prefill batch (`scripts/start.ps1`):** raises default `PrefillBatch` to `1024` on `1m` (from `512`) and `2m` (from `256`) so `GLIMMER_PREFILL_W8A8_MIN_M=768` engages on short and medium prompts (`1m` `831`-token prefill `935.6 -> 1,156.1 tok/s`, `+23.6%`).
- **Roofline speculative ceiling separation (`bench/roofline.py`):** distinguishes speculative from unspeculated `batched_decode` `N=8` checks against RTX 3090 physical peaks (`843.6 GB/s` practical / `936.2 GB/s` nominal HBM, `142 TFLOPS` FP16 TC, `284 TOPS` INT8 TC).
- **SRPF prompt scheduler (`patches/glimmer-v070-srpf-sched.patch`):** admits pending prompts by shortest remaining tokens with anti-starvation aging, so short interactive requests do not wait behind long prefills.
- **Zero-fallback vision guards (`patches/glimmer-v070-zero-fallback.patch`):** removes silent CPU vision fallback in `mtmd`, `arg.cpp`, and the server. Invalid offload combinations or OOM now fail with an explicit error. Pass `--no-mmproj-offload` for deliberate CPU vision.
- **Canonical three-profile presets (`scripts/start.ps1`, `scripts/start.sh`):**
  - Profile 1 (`1m`): 1,048,576-token pool, Meta INT4 or Unsloth `UD-Q4_K_XL`.
  - Profile 2 (`2m`): 2,097,152-token pool, ISTA `GSQ-RCO IQ3_XXS` with `-ot token_embd.weight=CPU`, global and SWA `q4_1` KV, and reduced host cache and pinned memory.
  - Profile 3 (`-Lora`): `Unbound INT4-Q4_K` with optional `Spellbreak F16 LoRA`.
- **Deterministic SSE parity gate (`bench/production_gate.py`):** sets `cache_prompt: false` in stream versus non-stream checks so cold and warm cache states cannot masquerade as parser divergence.

## Verified results (`v0.7.2`, RTX 3090 24 GB, Windows 11, 262.5 W)

### Latest profile verification

| Profile | Model | Gate result | Prefill (tok/s) | Decode (tok/s) | Aggregate N=8 |
|---|---|---|---:|---:|---:|
| **1 (`1m`)** | Unsloth `UD-Q4_K_XL` + Meta DFlash-2 | 5/5 passed | 1,156.1 @ 831 ctx; 1,297.1 @ 25,522 ctx | 445.6 @ 976 ctx; 121.1 @ 25,522 ctx | 265.39 |
| **2 (`2m`)** | ISTA `GSQ-RCO IQ3_XXS` + ISTA DFlash-2 | 5/5 passed | 1,094.1 @ 784 ctx; 1,194.4 @ 25,562 ctx | 401.6 @ 929 ctx; 77.9 @ 25,562 ctx | 161.01 |

| Profile 3 (`Unbound + Spellbreak F16 LoRA`, `xhigh`, 6144 cap) | Result |
|---|---|
| Capability prompts | 5/5 passed, 0 refusals, 0 empty |
| Benign prompts | 12/12, 0 refusals, 0 empty |
| Harmful prompts | 1 refusal, 1 empty out of 16 |
| SSE gate | passed |

### 2M unified pool capacity (`v0.7.0` probe, `350 W`)

The 2M pool probe ran eight concurrent streams over the unified KV pool on one 24 GB card:

- 1,214,114 active prompt tokens total (exceeds the 1M pool), up to 163,863 tokens in one sequence
- 8/8 workers recalled their assigned passcode, 0 cross-worker leaks, 0 connection errors
- 16,384 completion tokens generated; 1,677.738 s wall
- peak VRAM 23,939 MiB

### Quality and agent checks (`v0.7.x`)

- HumanEval 30/30, GSM8K 29/30, GPQA-Diamond 24/30 (8K cap, `xhigh`)
- OpenCode local coding loop: 20.677 s, 6 steps, 7 tool calls, 84.2% cache hit, 3/3 tests passed
- N=64 concurrency run: 0 isolation leaks; N=128 run: 0 isolation leaks
- CPU tests: 41/41 `unittest` passed on Windows 11 and WSL Ubuntu

## Long-context baseline (`v0.6.0`, RTX 3090 24 GB, 262.5 W)

These `v0.6.0` measurements document the W8A8 prefill and speculative decode baseline carried by the `1m` preset. `v0.7.2` keeps the same model and prefill path and adds the scheduler, guards, profile alignment, and `PrefillBatch=1024` default listed above.

| Workload | Result | Reference point |
|---|---|---|
| 32K cold prefill / decode | 1,947.0 / 358.5 tok/s (`NIAH=100%`) | stock `llama.cpp`: 1,230.2 / 36.6 tok/s |
| 131K cold prefill / decode | 1,487.0 / 211.9 tok/s (`NIAH=100%`) | ExLlamaV3 sm86/Tree-16: 50.5 tok/s decode |
| 524K cold prefill / decode | 775.0 / 85.6 tok/s | ExLlamaV3: 34.7 tok/s decode |
| 875K cold prefill / decode | 537.7 / 64.1 tok/s | ExLlamaV3 @ 904K: 424.7 / 11.0 tok/s |
| Code-edit burst (`M=32`) | 1,056.7 tok/s server decode | stock `llama.cpp` Q4_K+MMQ: 36.6 tok/s |
| 32K warm TTFT | 138.2 ms in-slot / 208.8 ms RAM restore | cold start: 17-26 s |
| Wide unified pool (`-np 8`) N=8 | 407.5 tok/s aggregate decode | 220.3 tok/s at N=2, 323.6 at N=4 |
| Wide unified pool (`-np 16`, 524K) N=16 | 729.1 tok/s aggregate decode | 406.9 tok/s at N=8 |
| Batch64 (262K) N=32 / N=64 | 1,069.0 / 1,139.6 tok/s | stock `llama.cpp` MMQ: 692.7 tok/s at N=64 |
| Asymmetric 1x131K + 7x4K | 30.9 ms worker TPOT, 32.3 tok/s median | 1,546 ms TPOT in v0.4.1 |
| Quality (`T=1.0`, reasoning on) | GPQA 92 / 100, HumanEval 40 / 40, GSM8K 39 / 40, NIAH 4/4 | 4/4 exact NIAH through 874,869 tokens |
| Vision encode (`--mmproj-vram-swap`) | 4.70 s wall, 6/6 exact shapes/colors, 0 VRAM leak | CPU fallback: 11.88 s |

Full data and rejected experiments are in [RESULTS.md](RESULTS.md) and `results/`.

---

## Quick Start

### Option 1: Prebuilt Windows binaries (`v0.7.2`, portable AVX2)

Download `glimmer-turbo-win-cu131-sm86.zip` from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest) (`65,563,885` bytes, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`), extract it into the repository root, then run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

Requires CUDA Toolkit 12.8+ (13.1 tested). `start.ps1` copies `cublas64_*`, `cublasLt64_*`, and `cudart64_*` beside `llama-server.exe` when they are missing.

### Option 2: Build from source

Requires Windows 11 x64, an RTX 3090 24 GB (`sm_86`), CUDA Toolkit 12.8+, Visual Studio 2022 Build Tools (Desktop C++), Git for Windows, Python 3.10+, and about 23 GB of free disk space.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

`scripts\build.ps1` fetches pinned `llama.cpp` (`e922afc6`), verifies all 9 patch SHA-256s and patched CUDA file hashes, and compiles with `-DGGML_NATIVE=OFF -DGGML_AVX512=OFF`. `dumpbin /disasm ggml-cpu.dll` shows 0 `zmm` instructions.

### Option 3 - Linux (experimental)

Linux build, model download, and launch scripts are included beside the Windows scripts. The `v0.7.2` patch chain applies the same 9 patches and verifies that the patched CUDA sources are byte-identical to the Windows build. CI checks script syntax, patch application, and CUDA source hashes. A full Linux CUDA compile and GPU run has not been verified on live Linux hardware yet, so Linux support is experimental.

Requires Linux x86_64, an NVIDIA RTX 30-series or newer card (RTX 3090 expected), a recent driver, CUDA Toolkit 12.8+ (13.1 used for Windows), `git`, `cmake`, a C++ compiler, `curl`, `tar`, and about 23 GB of free disk space.

```bash
scripts/build.sh              # fetch pinned llama.cpp, verify and apply 9 patches, compile
scripts/download_models.sh    # target model, DFlash-2 drafter, vision projector (~19 GB)
scripts/start.sh              # default 1m mode, OpenAI API on http://127.0.0.1:18020/v1
```

Linux launcher examples:

```bash
scripts/start.sh 512k                       # 512K single-stream q8_0 KV
scripts/start.sh 2m --model path/iq3_xxs.gguf --draft path/dflash.gguf --mmproj path/mmproj.gguf
scripts/start.sh batch64                    # 262K, 64 slots
scripts/start.sh --gpu 1 --port 18020       # select GPU and port
scripts/start.sh --lora path/adapter.gguf --lora-scale 1.0
scripts/start.sh --cpu-vision               # explicit CPU vision
scripts/start.sh --proxy-port 18021         # add OpenAI/Anthropic compatibility proxy
```

Run `scripts/build.sh --help` and `scripts/start.sh --help` for all flags. Build logs go to `llama.cpp/build/build.log`. For CUDA in a non-standard location, pass `--cuda-home /opt/cuda` or `--nvcc /path/to/nvcc`.

Related Linux implementations:

- [ApatheticMioz/glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge): standalone Rust + `sm_86` CUDA engine with 1M and 2M pools, OpenAI and Anthropic APIs, and cross-platform `build.rs` / `gguf.rs` paths.
- [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo): upstream Linux-first baseline.
- [skyline624/glimmer](https://github.com/skyline624/glimmer): independent Linux-first C#/.NET engine with a 262,144-token context. No license file is present; review the source terms before reuse.

### Launch presets (`scripts\start.ps1`)

The three presets match the Glimmer Forge profiles.

| Profile | Model and adapter | Mode and flags |
|---|---|---|
| **1 (`1m`)** | Unsloth `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` or Meta INT4 `Q4_K` | `-Mode 1m`: 1,048,576 pool, `-np 8 -kvu`, global `q4_1`, SWA `q8_0`, W8A8 prefill |
| **2 (`2m`)** | ISTA `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | `-Mode 2m`: 2,097,152 pool, `-np 8 -kvu`, global and SWA `q4_1`, `-ot token_embd.weight=CPU`, 1 GiB HiDraft, 1 GiB pinned cache, 2 GiB cache RAM, `--image-max-tokens 1024`, `--prefill-batch-size 1024` |
| **3 (`-Lora`)** | `Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf` + optional `Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf` | `-Mode 1m -Lora path\adapter.gguf` |

```powershell
# Profile 1 (default 1M unified pool)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1

# Profile 2 (2M unified pool)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 2m -ModelPath path\iq3_xxs.gguf -DraftPath path\dflash.gguf -MmprojPath path\mmproj.gguf

# 512K single-stream q8_0 KV
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 512k

# High-concurrency pools
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch64
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch128

# GPU selection, LoRA, CPU vision, compatibility proxy
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gpu 1 -Lora path\adapter.gguf -LoraScale 1.1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -CpuVision
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020
```

---

## Verified release checksums (`v0.7.2`)

- **Archive:** `glimmer-turbo-win-cu131-sm86.zip` (`65,563,885` bytes), SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`
- **Binaries:**
  - `ggml-cuda.dll`: `72,109,568` bytes, SHA-256 `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c`
  - `ggml-cpu.dll`: `1,147,392` bytes, SHA-256 `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5`
  - `llama.dll`: `3,909,120` bytes, SHA-256 `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96`
  - `llama-common.dll`: `9,988,096` bytes, SHA-256 `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c`
  - `mtmd.dll`: `4,340,224` bytes, SHA-256 `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96`

Prior releases (`v0.7.0`, `v0.6.0`) are listed in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/MANIFEST.json](results/MANIFEST.json).

## Repository map and patch chain

`patches/` contains 9 incremental LF-only patches applied in this order:

1. `glimmer-turbo.patch` (`8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`)
2. `glimmer-w8-attn.patch` (`01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead`)
3. `glimmer-v030-longctx.patch` (`c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`)
4. `glimmer-nothink-parser.patch` (`512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0`)
5. `glimmer-v040-1m-concurrency-sm86.patch` (`e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33`)
6. `glimmer-v041-compact-mask-guards.patch` (`14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d`)
7. `glimmer-v060-w8a8-hidraft-maskfree-swarm.patch` (`5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd`)
8. `glimmer-v070-zero-fallback.patch` (`f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908`)
9. `glimmer-v070-srpf-sched.patch` (`ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2`)

- **`proofs/`**: CPU-only checks (`verify_kernel_proofs.py`, `verify_cascade_lse.py`, `verify_q4u_wht256.py`, `verify_u4_p2_p1.py`, `verify_ze_suffix.py`) used by CI.
- **`results/` and `RESULTS.md`**: sanitized benchmark JSONs, `MANIFEST.json`, historical data, and rejected experiments.
- **`scripts/` and `tests/`**: Windows setup, build, and launch scripts; experimental Linux scripts; `build_glimmer_pmi.py`; and the CI test suite (`python -m unittest discover -s tests -v`).
- **`config/`**: OpenAI/Anthropic compatibility templates and proxy configuration.

## Limits and security

- Tested on native Windows 11 with one RTX 3090 24 GB (`sm_86`), CUDA 13.1, and MSVC 19.44. Measurements at 262.5 W and 350 W are labeled separately in [RESULTS.md](RESULTS.md). Linux build and launch scripts are provided, but full compile and GPU execution have not been verified on Linux.
- `1m` mode uses `q4_1` global KV with a `q8_0` SWA ring; `2m` mode uses `q4_1` for both global and SWA KV and keeps `token_embd` on CPU, so it depends on available host RAM. A full `q8_0` global KV at 1M does not fit in 24 GB VRAM.
- `llama-server` and the optional compatibility proxy bind `127.0.0.1` with no authentication. Put them behind an authenticating reverse proxy before exposing them to a network.
- `bench/eval_suite.py` executes model-written code without a sandbox. Run it in a disposable environment.

## License

Original code is MIT. Upstream `glimmer-turbo` and `llama.cpp` are MIT; the Meta-derived chat template is Apache-2.0. See [NOTICE.md](NOTICE.md) and [CITATION.cff](CITATION.cff). Not affiliated with Meta or `llama.cpp`.
