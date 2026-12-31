<div align="center">

# glimmer-turbo-win

**Windows 11 (`sm_86`) `llama.cpp` distribution for Muse Glimmer 1.5 30B with DFlash-2, ViT-G/14 vision, and 1M/2M unified KV pools.**

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![CUDA](https://img.shields.io/badge/Windows%2011-CUDA%2013.1%20sm__86-76B900)](scripts/build.ps1)
[![CPU](https://img.shields.io/badge/CPU-portable%20AVX2%20(0%20AVX--512)-brightgreen)](scripts/build.ps1)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<p>
  <a href="#presets"><b>Presets</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#option-3---linux-experimental"><b>Linux</b></a> ·
  <a href="#patch-chain"><b>Patches</b></a> ·
  <a href="#checksums"><b>Checksums</b></a> ·
  <a href="#limits-and-security"><b>Limits</b></a> ·
  <a href="#contributors"><b>Contributors</b></a>
</p>

</div>

`glimmer-turbo-win` packages pinned `llama.cpp` (`e922afc6`) plus **18 SHA-256-verified patches**, portable AVX2 CPU binaries (`0` AVX-512 `zmm` instructions), CPU-checked kernel proofs, and launch presets matching **[Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge)**. It builds on [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) and targets a single **24 GB RTX 3090 (`sm_86`)**.

> [!IMPORTANT]
> **Primary engine: [Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge)**
>
> Glimmer Forge is the primary RTX 3090 engine: higher throughput, `100 MiB` flat P1 WDDM shared memory, and native OpenAI/Anthropic serving without `llama.cpp` or Python. Stay on `glimmer-turbo-win` (`v0.8.3`) if you want a `llama.cpp`-based `llama-server` workflow, experimental Linux scripts, or `batch64`/`batch128` presets.
>
> For local coding agents, **[Castor](https://github.com/usecastor/castor)** ([usecastor.dev](https://usecastor.dev)) is an open-source MCP client that connects repository reads, edits, and test runs to port 18020.

---

## Presets

All three canonical profiles match Glimmer Forge. Existing environment variables always override launcher defaults.

| Mode | Model / Adapter | Unified KV pool | Key defaults |
|---|---|---|---|
| **`1m`** (default) | Meta INT4 `Q4_K` or Unsloth `UD-Q4_K_XL` | `1,048,576` tokens | `-np 8 -kvu`, global `q4_1`, SWA `q8_0`, `--prefill-batch-size 1024`, W8A8 prefill |
| **`2m`** | ISTA `GSQ-RCO IQ3_XXS` + ISTA `Q4_K` DFlash-2 | `2,097,152` tokens | `-np 8 -kvu`, global & SWA `q4_1`, `-ot token_embd.weight=CPU`, 1 GiB HiDraft, `--image-max-tokens 1024`, `--prefill-batch-size 1024` |
| **`1m -Lora`** | `Unbound INT4-Q4_K` + optional `Spellbreak F16 LoRA` | `1,048,576` tokens | `-Lora <path> -LoraScale 1.0` |
| **`512k`** | Meta INT4 `Q4_K` | `524,288` tokens | `-np 1`, global & SWA `q8_0`, `SPEC_TREE_N=32` |
| **`batch64`** | Meta INT4 `Q4_K` | `262,144` tokens | `-np 64 -kvu`, `draft-n-parallel 4`, `spec-busy-max 2` |
| **`batch128`** | Meta INT4 `Q4_K` | `524,288` tokens | `-np 128 -kvu`, no draft, `GLIMMER_HIDRAFT_HOST_MB=0` |

```powershell
# Profile 1 (default 1M unified pool)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1

# Profile 2 (2M unified pool)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 2m `
  -ModelPath path\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  -DraftPath path\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  -MmprojPath path\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf

# Profile 3 (abliterated + F16 LoRA adapter)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 1m `
  -ModelPath path\Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf `
  -Lora path\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf -LoraScale 1.0

# Optional flags: GPU selection, explicit CPU vision, compatibility proxy
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 512k
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch64
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode batch128
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gpu 1 -Port 18030 -ProxyPort 18020
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -CpuVision
```

---

## Benchmarks

All Windows figures below were measured on one **RTX 3090 24 GB (`sm_86`), `262.5 W` cap, CUDA 13.1, Meta recommended sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`)** unless explicitly marked `350 W`. Reference RTX 3090 ceilings: **`843.6 GB/s` practical / `936.2 GB/s` nominal HBM**, **`142 TFLOPS` FP16 TC**, **`284 TOPS` INT8 TC**.

### Profile gates (`v0.7.x` baseline; `production_gate.py`, `262.5 W`)

| Profile | Model | Gate | Prefill (short / ~25.5K) | Decode (short / ~25.5K) | `N=8` aggregate | Free VRAM |
|---|---|---|---:|---:|---:|---:|
| **1 (`1m`)** | Unsloth `UD-Q4_K_XL` + Meta DFlash-2 | **5/5** | `1,156.1` (`+23.6%` vs `v0.7.1`) / `1,297.1 tok/s` | `445.6` / `121.1 tok/s` | `265.39 tok/s` | `513 MiB` |
| **2 (`2m`)** | ISTA `GSQ-RCO IQ3_XXS` + ISTA DFlash-2 | **5/5** | `1,094.1` / `1,194.4 tok/s` | `401.6` / `77.9 tok/s` | `161.01 tok/s` | `842 MiB` |

The gate table figures above are from the `v0.7.x` baseline. `v0.8.0` introduced the 15-patch chain (live GPU smoke-verified at `-np 2 --kv-unified` with `[ADAPT-DFLASH] startup=ENABLED` and `0` CUDA errors), `v0.8.1` was a packaging/OpenSSL hotfix, and `v0.8.2` fixed `spec-adapt` (`started=0` reset and bounded EMA baseline) and `dflash-sched-fix` (`src_dev == nullptr || META` guard before device dereference), added PE delay-load import directory (index 13) verification in [`scripts/verify_release_assets.py`](scripts/verify_release_assets.py), added `llama.cpp` tarball caching and doc path filters to [`.github/workflows/tests.yml`](.github/workflows/tests.yml), and documented public `GLIMMER_*` / `SPEC_TREE_*` env vars in [`scripts/CONTEXT.md`](scripts/CONTEXT.md). `v0.8.3` adds patches #16 (`glimmer-w8a8-direct-pack.patch`, opt-in) and #17 (`glimmer-sfx-long-prompt.patch`, default 32768).

- **Profile 3 (`Unbound + Spellbreak F16 LoRA`, `v0.7.1` unchanged binaries, `xhigh`, `6144` cap):** `5/5` capability, `12/12` benign (`0` refusals / `0` empty), `1` refusal / `1` empty out of `16` harmful, `sse` passed.
- **2M pool capacity probe (`v0.7.0`, `350 W`):** `1,214,114` active prompt tokens across `8/8` concurrent streams (up to `163,863` tokens in one sequence), `16,384` completion tokens in `1,677.738 s`, `8/8` recalled, `0` leaks, `23,939 MiB` peak VRAM.
- **Quality & agent checks (`v0.7.x`):** HumanEval `30/30`, GSM8K `29/30`, GPQA-Diamond `24/30` (`8K` cap, `xhigh`); OpenCode loop `20.677 s` (`6` steps, `7` tools, `84.2%` cache hit, `3/3` tests); `N=64` and `N=128` `0` isolation leaks.

### Long-context baseline (`v0.6.0`, `1m` Meta INT4, `262.5 W`)

The current binaries carry the same W8A8 prefill and speculative decode kernels documented in [RESULTS.md](RESULTS.md) and [`results/`](results/):

| Workload | Result | Reference point |
|---|---|---|
| 32K cold prefill / decode | `1,947.0` / `358.5 tok/s` (`NIAH=100%`) | stock `llama.cpp`: `1,230.2` / `36.6 tok/s` |
| 131K cold prefill / decode | `1,487.0` / `211.9 tok/s` (`NIAH=100%`) | ExLlamaV3 sm86/Tree-16: `50.5 tok/s` decode |
| 524K cold prefill / decode | `775.0` / `85.6 tok/s` | ExLlamaV3: `34.7 tok/s` decode |
| 875K cold prefill / decode | `537.7` / `64.1 tok/s` | ExLlamaV3 @ 904K: `424.7` / `11.0 tok/s` |
| Code-edit burst (`M=32`) | `1,056.7 tok/s` server decode | stock `llama.cpp` Q4_K+MMQ: `36.6 tok/s` |
| 32K warm TTFT | `138.2 ms` in-slot / `208.8 ms` RAM restore | cold start: `17-26 s` |
| Wide unified pool (`-np 8`) `N=8` | `407.5 tok/s` aggregate decode | `220.3 tok/s` at `N=2`, `323.6` at `N=4` |
| Wide unified pool (`-np 16`, 524K) `N=16` | `729.1 tok/s` aggregate decode | `406.9 tok/s` at `N=8` |
| `batch64` (262K) `N=32` / `N=64` | `1,069.0` / `1,139.6 tok/s` | stock `llama.cpp` MMQ: `692.7 tok/s` at `N=64` |
| Asymmetric `1x131K + 7x4K` | `30.9 ms` worker TPOT, `32.3 tok/s` median | `1,546 ms` TPOT in `v0.4.1` |
| Quality (`T=1.0`, reasoning on) | GPQA `92 / 100`, HumanEval `40 / 40`, GSM8K `39 / 40` | `4/4` exact NIAH through `874,869` tokens |
| Vision (`--mmproj-vram-swap`) | `4.70 s` wall, `6/6` exact, `0` VRAM leak | CPU fallback: `11.88 s` |

---

## Quickstart

### Option 1: Prebuilt Windows binaries (`v0.8.3`, CI-attested, portable AVX2)

Tagged releases are built from source on GitHub Actions (`windows-2022`, CUDA 13.1, `sm_86`) and carry build-provenance attestations (`SHA256SUMS.txt` + `actions/attest-build-provenance@v4`). Each release is split like [Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge):

- `glimmer-turbo-win-v0.8.3-cu131-sm86.zip` (~65.5 MB): `llama-server.exe`, `llama-perplexity.exe`, all `llama.cpp`/`ggml` DLLs, and docs.
- `cuda131-runtime-dlls-win-x64.zip` (~404 MB, optional): `cublas64_13.dll`, `cublasLt64_13.dll`, and `cudart64_13.dll` for machines without CUDA Toolkit 13.1 installed (same runtime pack layout as Glimmer Forge).

Download both archives from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest), verify provenance with `gh attestation verify <archive.zip> --repo ApatheticMioz/glimmer-turbo-win`, extract them into `llama.cpp\build\bin` (create the folder if needed) so `llama-server.exe` sits beside the DLLs, and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

Requires a CUDA 13.1-capable NVIDIA driver. The prebuilt binaries are built with `-DLLAMA_OPENSSL=OFF`, so no separate OpenSSL DLLs are needed. `start.ps1` copies `cublas64_*`, `cublasLt64_*`, and `cudart64_*` beside `llama-server.exe` from an installed CUDA Toolkit when the optional runtime pack was not extracted.

### Option 2: Build from source (Windows 11)

Requires CUDA Toolkit 12.8+, Visual Studio 2022 Build Tools (Desktop C++), Git for Windows, Python 3.10+, and ~23 GB free disk space.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

`scripts\build.ps1` fetches pinned `llama.cpp` (`e922afc6`), verifies all 18 patch SHA-256s and patched CUDA file hashes, and builds with `-DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DLLAMA_OPENSSL=OFF` (`0` `zmm` instructions confirmed by `dumpbin /disasm ggml-cpu.dll`).

### Option 3 - Linux (experimental)

The Linux scripts apply the identical 18-patch chain and verify byte-identical CUDA sources against Windows. CI validates syntax, patch application, and CUDA hashes; a full Linux CUDA compile and live GPU run have not been verified yet.

```bash
scripts/build.sh              # fetch pinned llama.cpp, verify & apply 18 patches, compile
scripts/download_models.sh    # target, DFlash-2 drafter, vision projector (~19 GB)
scripts/start.sh              # default 1m mode on http://127.0.0.1:18020/v1
```

Pass `--cuda-home /opt/cuda` or `--nvcc /path/to/nvcc` for non-standard CUDA paths. Run [`scripts/build.sh`](scripts/build.sh) `--help` and [`scripts/start.sh`](scripts/start.sh) `--help` for all flags.

Related Linux engines: [Glimmer Forge](https://github.com/ApatheticMioz/glimmer-forge), [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo), and [skyline624/glimmer](https://github.com/skyline624/glimmer) (no license file present; review terms before reuse).

---

## Patch Chain

[`patches/`](patches/) contains 18 incremental LF-only patches applied in order:

1. [`glimmer-turbo.patch`](patches/glimmer-turbo.patch) (`8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`)
2. [`glimmer-w8-attn.patch`](patches/glimmer-w8-attn.patch) (`01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead`)
3. [`glimmer-v030-longctx.patch`](patches/glimmer-v030-longctx.patch) (`c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`)
4. [`glimmer-nothink-parser.patch`](patches/glimmer-nothink-parser.patch) (`512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0`)
5. [`glimmer-v040-1m-concurrency-sm86.patch`](patches/glimmer-v040-1m-concurrency-sm86.patch) (`e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33`)
6. [`glimmer-v041-compact-mask-guards.patch`](patches/glimmer-v041-compact-mask-guards.patch) (`14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d`)
7. [`glimmer-v060-w8a8-hidraft-maskfree-swarm.patch`](patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch) (`5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd`)
8. [`glimmer-v070-zero-fallback.patch`](patches/glimmer-v070-zero-fallback.patch) (`f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908`): removes silent CPU vision fallback (`--no-mmproj-offload` for explicit CPU vision)
9. [`glimmer-v070-srpf-sched.patch`](patches/glimmer-v070-srpf-sched.patch) (`ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2`): SRPF shortest-remaining prompt admission with anti-starvation aging
10. [`glimmer-v073-swa-donor-guard.patch`](patches/glimmer-v073-swa-donor-guard.patch) (`acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67`): guards SWA donor prefix copies when target or draft cells were evicted (adapted from [PR #10](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/10) by [@liljom](https://github.com/liljom))
11. [`glimmer-cache-prefix.patch`](patches/glimmer-cache-prefix.patch) (`250755280aec70b16ac79e429a9ae4e35bc6f56b9241b85e1b1008eaa34c98b8`): longer-prefix ranking in RAM and disk cache lookups with candidate retention margin ([PR #11](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/11) by [@sypher01](https://github.com/sypher01))
12. [`glimmer-v080-kv-rows-f16.patch`](patches/glimmer-v080-kv-rows-f16.patch) (`f660c28443f39f9e7a9f03990159b64fe6599e1f6d465ee802ae13fd7121306e`): per-row F16 KV dequantization for `q4_1`/`q5_0`/`q5_1`/`bf16` (upstream `llama.cpp` [PR #35113](https://github.com/ggml-org/llama.cpp/pull/35113))
13. [`glimmer-v080-mmq-requant-q8.patch`](patches/glimmer-v080-mmq-requant-q8.patch) (`654c03ee51548fc397654e18229d50828dd17bb86e5a385a3086c773a53fabb1`): MMQ re-quant `q2_k`/`q3_k`/`iq2_xs`/`iq2_s` to `q8_0` on load (upstream `llama.cpp` PRs [#35103](https://github.com/ggml-org/llama.cpp/pull/35103), [#35144](https://github.com/ggml-org/llama.cpp/pull/35144), [#35243](https://github.com/ggml-org/llama.cpp/pull/35243), [#35307](https://github.com/ggml-org/llama.cpp/pull/35307))
14. [`glimmer-v080-dflash-sched-fix.patch`](patches/glimmer-v080-dflash-sched-fix.patch) (`d2ffc124f6836a97d019d0208b44c91e1e6223fad18f88ff5e6df999d5515b9c`): target-device DFlash feature gather (upstream [PR #35642](https://github.com/ggml-org/llama.cpp/pull/35642)) and `sched_slot_swap` synchronization fix (adapted from upstream [PR #35740](https://github.com/ggml-org/llama.cpp/pull/35740))
15. [`glimmer-v080-spec-adapt.patch`](patches/glimmer-v080-spec-adapt.patch) (`44952365410023d62b983b0fea309816d41d19e3ef7129eca9a85438fe3847fa`): unified `GLIMMER_SPEC_ADAPT_*` controller combining wall-clock DFlash-2 calibration ladder ([PR #12](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/12) by [@sypher01](https://github.com/sypher01), now compatible with `GLIMMER_HIDRAFT=1`) and uniform-K batch rule ([PR #13](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/13) by [@lucasezer](https://github.com/lucasezer))
16. [`glimmer-w8a8-direct-pack.patch`](patches/glimmer-w8a8-direct-pack.patch) (`7b5ebf4006e649613041bd805d6edbd982071231a0aff796e8bf17a069d4da3b`): optional register-only INT8 packing in the W8A8 prefill dequant (`GLIMMER_W8A8_DIRECT_PACK=1`, off by default; [PR #16](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/16) by [@lucasezer](https://github.com/lucasezer))
17. [`glimmer-sfx-long-prompt.patch`](patches/glimmer-sfx-long-prompt.patch) (`eeb5c75d78980d2ee3d08bd3348720bd4a7649bb630ea13a3d6740cdb3eb557b`): configurable prompt limits for the V5 suffix drafter (`GLIMMER_SPEC_SFX_MAX`, `GLIMMER_SPEC_SFX_WIDE_MAX` clamped `<= SFX_MAX`; both default to 32768; [PR #15](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/15) by [@lucasezer](https://github.com/lucasezer))
18. [`glimmer-tp-dflash2.patch`](patches/glimmer-tp-dflash2.patch) (`8f5b77522eee95bcffa8dff17719875db8e8bc76fa1c66fd77702769e297dbe0`): backport [llama.cpp #35579](https://github.com/ggml-org/llama.cpp/pull/35579) plus Turbo Meta dependency views, mirrored tree masks, optional CUDA registry guard and an 8 MiB Windows server stack reserve.

**Experimental text-only TP (not a default).** Use a clean build directory. Replace `--split-mode layer` with `--split-mode tensor`, keep `--tensor-split 47,53` and pin only the DFlash2 draft with `--spec-draft-device CUDA0 --spec-draft-n-max 7`. Set `GGML_CUDA_AR_BF16_THRESHOLD=0`, `DRAFTOPT=-3`, `GLIMMER_HIDRAFT=0`, `GLIMMER_MASK_FREE=0`, `GLIMMER_TREE_MASK_FREE=0`, `GLIMMER_CASCADE_ATTN=0`. Set `$env:GLIMMER_SPEC_ADAPT_DFLASH='1'` (adaptive) or `$env:GLIMMER_SPEC_ADAPT_DFLASH='0'` (fixed) in PowerShell before starting `llama-server` with `-md $draft --spec-type draft-dflash2`. Restart to change mode. This is an environment setting, not a new server flag. Test with `test-backend-sched -v` and `test-llama-archs -a muse-glimmer`. On two RTX 3090s, faster decode did not consistently offset slower prompt processing. Check both latency and quality; numerical identity is not guaranteed.

| Directory | Contents |
|---|---|
| [`scripts/`](scripts/) | Windows & experimental Linux setup, build, launch, and `build_glimmer_pmi.py` |
| [`bench/`](bench/) | `production_gate.py` (deterministic `cache_prompt: false` SSE parity), `roofline.py` (`roofline/2.0`), eval suites |
| [`proofs/`](proofs/) | CPU-only kernel proofs (`verify_kernel_proofs.py`, `verify_cascade_lse.py`, `verify_q4u_wht256.py`, `verify_u4_p2_p1.py`, `verify_ze_suffix.py`) |
| [`results/`](results/) | Sanitized JSON evidence, [`MANIFEST.json`](results/MANIFEST.json), historical logs, rejected experiments |
| [`tests/`](tests/) | Repo validation suite (`python -m unittest discover -s tests -v`, `47/47` passing) |
| [`config/`](config/) & [`proxy/`](proxy/) | Chat compatibility templates and optional OpenAI/Anthropic proxy |

---

## Checksums

CI-attested `v0.8.3` split release assets (built from `ca6bce7` by GitHub Actions release run [`52408968149`](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/runs/52408968149), published on the [v0.8.3 release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/tag/v0.8.3)):

| Asset | Bytes | SHA-256 |
|---|---:|---|
| `glimmer-turbo-win-v0.8.3-cu131-sm86.zip` | `65,494,745` | `ca37a412dd337d2f89ce5bd48168e40a50212f90f2cc42e328647978d9b18460` |
| `cuda131-runtime-dlls-win-x64.zip` (optional) | `403,887,915` | `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33` |
| `SHA256SUMS.txt` | `207` | `5d1aca39682d98a50199e524d6cb523443b97cfc6ec562b31f2c14ec0e1a0e15` |

`cuda131-runtime-dlls-win-x64.zip` is byte-identical to `v0.8.1`, `v0.8.2`, and the Glimmer Forge CUDA 13.1 runtime pack.

Historical `v0.7.3` reference binary digests (retained for evidence lineage in [`results/MANIFEST.json`](results/MANIFEST.json)):

| File | Bytes | SHA-256 |
|---|---:|---|
| `ggml-cuda.dll` | `72,109,568` | `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c` |
| `ggml-cpu.dll` | `1,147,392` | `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5` |
| `llama.dll` | `3,909,120` | `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96` |
| `llama-common.dll` | `9,988,096` | `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c` |
| `llama-server-impl.dll` | `7,809,536` | `bb15a6f309e051d4722bd32aa1167eeef00196a7c174d8f619198e4003b9d3a2` |
| `mtmd.dll` | `4,340,224` | `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96` |

Release history is in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/MANIFEST.json](results/MANIFEST.json).

## Limits and Security

- Verified on Windows 11 with one RTX 3090 24 GB (`sm_86`), CUDA 13.1, and MSVC 19.44. Linux GPU execution is unverified.
- `1m` uses `q4_1` global KV with `q8_0` SWA; `2m` uses `q4_1` for both and keeps `token_embd` in host RAM. Full `q8_0` global KV at 1M does not fit in 24 GB VRAM.
- `llama-server` and the optional proxy bind `127.0.0.1` without authentication. Place behind an authenticating reverse proxy before exposing beyond localhost.
- Prebuilt binaries set `-DLLAMA_OPENSSL=OFF` to avoid undeclared OpenSSL runtime DLLs; local serving and the Python HTTPS model download scripts (stdlib TLS) are unaffected, but built-in `llama.cpp` TLS/HTTPS features (`--hf-repo`, `--model-url`, HTTPS `image_url` fetching, and `--ssl-*` listener flags) are disabled.
- [`bench/eval_suite.py`](bench/eval_suite.py) executes model-generated code without a sandbox; run it only in a disposable environment.

## Contributors

Patches, portability fixes, bug reports, and issue feedback from the community:

| Contributor | Role | Contributions |
|---|---|---|
| [@GeneralEtho](https://github.com/GeneralEtho) | Contributor & reporter | Portable non-AVX-512 CPU build, PowerShell 5.1 fixes, multi-GPU guard, `-Gpu` & `-Lora` support ([#1](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/1), [#2](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/2)) |
| [@sypher01](https://github.com/sypher01) | Core contributor | Longer-prefix RAM/disk cache lookup ranking ([#11](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/11)) and wall-clock adaptive DFlash-2 ladder ([#12](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/12)) |
| [@lucasezer](https://github.com/lucasezer) | Contributor & reporter | Uniform-K adaptive draft batch rule ([#13](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/13)), optional direct INT8 W8A8 packing ([#16](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/16)), configurable suffix-drafter prompt limits ([#15](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/15)), and missing OpenSSL DLL report leading to `-DLLAMA_OPENSSL=OFF` & PE import verification ([#14](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/14)) |
| [@liljom](https://github.com/liljom) | Contributor | SWA donor prefix copy guard on evicted slots ([#10](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/10)) |
| [@Systemcr](https://github.com/Systemcr) | Contributor | Release checksum link pinning and local GGUF launch presets ([#3](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/3), [#4](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/4)) |
| [@tomByrer](https://github.com/tomByrer) | Issue reporter | Linux support request and display VRAM reservation check ([#6](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/6)) |
| [@JericoFX](https://github.com/JericoFX) | Issue reporter | VRAM-limit configuration feedback ([#9](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/9)) |
| [@jagerius](https://github.com/jagerius) | Issue reporter | Abliterated/uncensored model workflow request leading to Profile 3 ([#8](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/8)) |

## License

Original code is MIT. Upstream `glimmer-turbo` and `llama.cpp` are MIT; the Meta-derived chat template is Apache-2.0. See [NOTICE.md](NOTICE.md) and [CITATION.cff](CITATION.cff). Not affiliated with Meta or `llama.cpp`.
