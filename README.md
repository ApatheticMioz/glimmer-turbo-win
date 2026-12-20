# glimmer-turbo-win

**Run Muse Glimmer 1.5 30B INT4 at 524,288-token context on one 24 GB RTX 3090 — natively on Windows 11, no WSL.**
Prebuilt CUDA 13.1 binaries, one-command setup, a bit-identical long-context attention optimization, a legacy compatibility proxy, and reproducible raw benchmarks.

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Windows 11 x64](https://img.shields.io/badge/Windows%2011-x64-0078D4)
![RTX 3090 sm_86](https://img.shields.io/badge/RTX%203090-24%20GB%20%C2%B7%20sm__86-76B900)
![CUDA 13.1](https://img.shields.io/badge/CUDA-13.1%20tested-76B900)

This repository packages and extends [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT) for **native Windows 11** — no WSL and no Linux VM. Upstream pins a llama.cpp commit and adds INT4 Q4U kernels, DFlash-2 adaptive tree speculation, and Muse Glimmer 1.5 support; this repo adds the Windows build, setup/launch scripts, a mixed OpenAI/Anthropic compatibility proxy, a bit-identical long-context attention patch (open upstream PR), and audited benchmark evidence.

**New here?** [Download the prebuilt release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest), extract it, and run two commands — jump to [Quick start](#quick-start).

## Why this repo

- **Runs on one RTX 3090 without WSL.** Pinned llama.cpp `e922afc6` + upstream patch + `patches/glimmer-w8-attn.patch`, built with MSVC 19.44 and CUDA 13.1 for `sm_86`.
- **524,288-token context that fits in 24 GB.** `q8_0` K/V cache, CPU-offloaded INT4 vision projector, ~20.8–21.1 GiB VRAM at 512K (~3.1–3.4 GiB free with the Windows desktop).
- **Fast decode near the bandwidth roof.** The Q4U kernels use native INT4 tensor-core MMA (`IMMA.16864.S4.S4` / `.S4.U4`); `u4_mul_mat` streams 15.458 GB/step at 783 GB/s = **92.8% of practical HBM bandwidth** on this card.
- **Bit-identical long-context win.** The W8 attention dispatch gives -2.6% to -3.9% step time at ~119K and **56.92 ms/step vs 60.79 ms/step** on the paired 505,540-token run (sequential, 8 steps), with identical full-message SHA-256 at 648, 31,410, 119,388 and 505,540 tokens. Open upstream PR: [NevermindNilas/glimmer-turbo#3](https://github.com/NevermindNilas/glimmer-turbo/pull/3).
- **Evidence, not marketing.** Every headline number links to a raw JSON in `results/` with hashes in `MANIFEST.json`; failed and rejected experiments are documented in [RESULTS.md](RESULTS.md).

## Architecture

```mermaid
flowchart LR
    C1["OpenAI-compatible client"] -->|":8080 /v1"| S["llama-server<br/>glimmer-turbo + W8 patch"]
    C2["Legacy mixed-shape client"] -->|":18020"| P["Compatibility proxy<br/>(optional)"]
    P -->|":18030"| S
    S --> T["Muse Glimmer 1.5 30B INT4<br/>Q4_K target · 512K q8_0 KV"]
    S --> D["DFlash-2 INT4 drafter<br/>adaptive lossless tree"]
    S --> V["INT4 vision projector<br/>CPU-offloaded by default"]
```

Default launch flags: `-ngl 999 -fa on -np 1 -c 524288 -ctk q8_0 -ctv q8_0`, `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, `LLAMA_ARG_BATCH=1536`, `--spec-draft-n-max 15`, `--no-mmproj-offload`, sampling **T=1.0 / top_p=0.95 / top_k=64 / min_p=0**.

## Results (RTX 3090 24 GB, Ryzen 7 7700, 31.1 GiB RAM, Windows 11)

Measurements use the custom **262.5 W** MSI Afterburner profile unless noted (the one paired stock-350 W observation is in [RESULTS.md](RESULTS.md)). Short decode is wall-derived (`completion_tokens / wall_s`); long-context numbers are llama.cpp server timings. Production sampling throughout.

### Speed

| Workload | Result |
|---|---|
| Short decode, 512-token explanation prompt | **142–175 wall tok/s** (147–178 server), initial → final |
| Coherent prompt ~33K / ~125K / **513K** (baseline v0.1.0) | decode **386 / 260 / 73.2** tok/s · prefill **1,240 / 962 / 587.5** tok/s |
| 512,997-token needle, 64 output tokens | prompt prefill 587.5 tok/s, 874.9 s wall, secret surfaced verbatim in the reasoning trace (not in final content; 64-token cap) |
| Shared KV pool (`-np 2 -kvu`), 290,971-token + 181-token pair | long prefill 825.6 tok/s, long decode 88.1 tok/s (server); short request 14.95 s wall |
| Vision (CPU-offloaded INT4 mmproj) | 6/6 semantic checks, 11.9 s wall; GPU mmproj is faster (1.13 s) but leaves too little VRAM at 512K for normal use |
| Capacity | **524,288 ctx validated** (~20.8–21.1 GiB VRAM). 768K fit probe: loads and answers a 16-token prompt at 23,324 MiB peak / 999 MiB free; not the default. 1M `q8_0` does not fit 24 GB. |

### Quality (strict visible-content grading, production sampling)

| Benchmark | Strict result | Completed answers | Protocol / notes |
|---|---:|---:|---|
| **GPQA-Diamond, N=100** | **83/100 = 83.0%** (Wilson 95% CI 74.5–89.1%) | **83/88 = 94.3%** (87.4–97.6%) | base 8192 tokens; uniform 16384 retry on `finish=length`, still-length counted fail. 12/100 still length at 16K, 5/100 wrong with explicit answers (no grader errors). |
| — first 20 subset | 18/20 = 90.0% | 18/18 | pre-W8 DLL, 262.5 W custom profile |
| — extra 80 subset | 65/80 = 81.25% | 65/70 = 92.9% | release W8 DLL, 350 W stock profile; 10 length, 5 wrong |
| **GSM8K, N=40** | **39/40 = 97.5%** | — | low effort; 0 truncations |
| **HumanEval, N=40** | **40/40 = 100%** | — | low effort; live unit tests after fixing a harness extraction bug |

> **Correction (2026-12-20):** Earlier revisions quoted the first-20 GPQA result as 90.0% and referenced a "vendor 90.91%". The extended result is **83/100 strict (83.0%) / 83/88 completed (94.3%)**. There is **no official Meta GPQA-Diamond score for Muse Glimmer 1.5**, and 90.91% belongs to a different model. GPQA is not part of Meta's published 1.5 evaluation suite.

Why the strict score is below completed accuracy: the chat template defaults to `reasoning_effort=xhigh` ("Reasoning strength: 512"), and the QA harness never overrides it, so 30/100 base attempts and 12/100 final attempts hit the token cap. A partial follow-up at a 65,536-token budget (5 of 12 still-length cases) rescued 2, got 2 wrong, and left 1 still length — a full resolution rerun remains open. The N=100 sample also mixes provenance (first 20 pre-W8/custom 262.5 W; extra 80 release DLL/stock 350 W; W8 is inactive on short prompts). Full breakdown: [RESULTS.md](RESULTS.md).

### v0.2.x — long-context W8 attention (bit-identical)

`patches/glimmer-w8-attn.patch` dispatches `smallops_attn<8>` when `n_rows % 8 == 0 && n_batches >= 120 && ref_groups * n_batches >= 480`, keeping the original W=4 chunk boundaries and per-row arithmetic. Short contexts (<~7.7K) and SWA layers stay on W=4.

- **Parity:** full `choices[0].message` canonical SHA-256 and draft counts identical at 648 (`022d303a…`), 31,410 (`6701ce72…`), 119,388 (`24e7cab4…`) and 505,540 prompt tokens (`609b0496…`).
- **~119K prompt, 256 out:** step **33,886.2 → 32,581.0 µs (-3.85%)**, decode **359.41 → 373.95 tok/s (+4.05%)**; retained rerun step **33,280.0 → 32,417.3 µs (-2.59%)**, decode **343.03 vs 333.82 (+2.76%)**.
- **505,540-token paired parity run (64 predicted / 56 accepted = 8 steps):** predicted time **486.341 → 455.365 ms**, i.e. **60.79 → 56.92 ms/step (-6.37%)**. Sequential old→new runs with fresh processes, so the timing includes order/clock effects; parity is exact.
- **Unpaired 520,463-token W8 needle run:** 10 steps → **51.20 ms/step** (different prompt/acceptance; do not mix with the paired number).
- **Nsight at ~32K:** global long-attention kernel 14.774 → 14.095 ms (-4.6%); prefill attention 3121.5 → 3049.8 ms (-2.30%).

### What to expect

- **Short work is fast; cold 512K prompts take commitment.** Plan ~10–15 minutes of prefill for a fresh ~500K-token prompt (~587 tok/s baseline); cached follow-ups and agent loops are where this setup shines.
- **W8 is a surgical win, not a rewrite.** ~2.6–6.4% step-time improvement on long runs with exact outputs; short contexts and SWA layers are unchanged.
- **Quality is strong on completed answers, truncated at the default effort.** GPQA N=100 is 83.0% strict / 94.3% completed because the template defaults to `xhigh`. If you control the request, set `reasoning_effort` explicitly (e.g. `high`) for shorter answers.
- **T=1.0 trajectories vary.** Single runs move ±5–10% with acceptance; compare step timings or multi-run averages, not one sample.
- **Model tradeoff:** Qwen4-35B-A3B is 1.7–2.7× faster short and 5.9–7.1× faster at cold prefill on this rig; Glimmer is faster at 32K/126K depth decode and has the higher independent index (external AA v5.1: 31 vs 24).

## Quick start

### Option A — prebuilt release (recommended)

Download `glimmer-turbo-win-cu131-sm86.zip` from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest) (v0.2.2; asset SHA-256 `7757ebea629498a3ff85b49c67dd8ab272b7b208a9345c36b420435ad4e7b24b`, 63,708,402 B). Extract it into this repo's root (it creates `llama.cpp\build\bin\`), then:

```powershell
# Downloads and SHA-256 verifies the official Meta GGUF files (~19.2 GB) and optional proxy deps
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild

# Start OpenAI-compatible server on http://127.0.0.1:8080/v1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080
```

The prebuilt zip contains the exact W8 binaries measured here (`ggml-cuda.dll` SHA-256 `ecd92e74…a1977`); no NVIDIA CUDA runtime DLLs are redistributed — install CUDA Toolkit 12.8+ (13.1 tested) and `start.ps1` copies them beside the binary if needed.

### Option B — build from source

**Requirements:** Windows 11 x64 (tested; Windows 10 untested), NVIDIA GPU with 24 GB VRAM (tested: RTX 3090 `sm_86`), CUDA Toolkit 12.8+ (13.1 tested), Visual Studio 2022 Build Tools with Desktop C++ workload (MSVC 19.44 tested), Git for Windows (`git`, `curl.exe`, `tar.exe`), Python 3.10+ for the downloader/proxy. Allow ~23 GB free disk (~19.2 GB weights + ~2 GB build).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`setup.ps1` runs `build.ps1` (downloads the pinned llama.cpp tarball, verifies patch and CUDA-source SHA-256s, applies both patches, builds), `download_models.ps1` (parallel ranged download + SHA-256 of the three official GGUF files), and optionally installs `proxy\requirements.txt` into `.venv-proxy`.

### Launch options

```powershell
# OpenAI-compatible server (default ctx 524288, q8_0 KV, CPU vision, production sampling)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080

# Optional mixed OpenAI/Anthropic compatibility proxy on 18020 -> upstream 18030
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020

# Shared KV pool for two concurrent requests
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080 -Np 2 -Kvu
```

Useful `start.ps1` switches: `-Ctx 524288`, `-Np 1`, `-Kvu`, `-GpuVision`, `-MinFreeMiB 20480`, `-ModelDir`, `-BuildDir`, `-SkipGuard`. `-Np 2 -Kvu` shares one KV pool across slots, but the adaptive tree fast path is single-request; with `-Np 2` single-stream decode drops to ~99–111 wall tok/s (plain DFlash-2 drafting).

The server exposes the legacy alias `qwen4-35b-a3b` alongside `muse-glimmer-1.5-30b`. It has no API key and binds localhost only — do not expose it.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `only N MiB free VRAM; need >= 20480 MiB` | Close GPU apps, or lower context: `scripts\start.ps1 -Ctx 262144`. |
| `CUDA runtime DLLs ... missing` | Install CUDA Toolkit 12.8+ (13.1 tested); `start.ps1` copies `cublas64_*`, `cublasLt64_*`, `cudart64_*` beside the binary if found. `build.ps1` accepts `-CudaHome <path>`. |
| `port N is already in use` | Pick another `-Port` / `-ProxyPort`. |
| Model download failed / hash mismatch | Re-run `scripts\download_models.ps1`; it verifies size and SHA-256 before use. |
| First image takes ~12 s | Expected with CPU-offloaded vision (`--no-mmproj-offload`); GPU mmproj is faster but risks OOM/headroom at 512K. |
| First 512K prompt is slow | Expected: cold prefill is compute-bound (~10–15 min at ~587 tok/s baseline). Reuse the slot cache or lower `-Ctx`. |
| Proxy `no_think` returns non-streaming JSON | Expected: that direct-answer path uses `/completion` once to preserve top-20 logprobs. Normal chat and streaming are passed through. |

## Compatibility proxy

Some legacy clients mix request shapes: a top-level `system` string, Anthropic-style tools (`name`/`description`/`input_schema`), Anthropic `tool_use`/`tool_result` content blocks, and `reasoning_effort: "none"` / `enable_thinking: false` one-token logprob requests. Run with `-ProxyPort` to translate those shapes for llama-server; `config/glimmer-compat.jinja` adds a `no_think` direct-answer branch. The proxy routes no-think requests through `/apply-template` + `/completion` to preserve top-20 token logprobs.

Five captured legacy request fixtures (non-stream, stream, tool calls, `include_usage`, logprob classifier) replayed 5/5 HTTP 200 locally; private fixture payloads are not redistributed. Sanitized outcomes are in [RESULTS.md](RESULTS.md) and `results/legacy_fixture_replay.json`.

## What's in the repo

| Path | Purpose |
|---|---|
| `patches/glimmer-turbo.patch` | Upstream patch (SHA-256 `8c469cf8…db43`) against llama.cpp `e922afc6` |
| `patches/glimmer-w8-attn.patch` | Bit-identical W8 long-context attention patch (`01fa09db…9ead`; open upstream PR #3) |
| `scripts/setup.ps1`, `build.ps1`, `download_models.ps1`, `start.ps1` | One-command build, model download/verify, launch |
| `config/glimmer-compat.jinja`, `proxy/anthropic_compat_proxy.py` | Chat template + mixed-protocol compatibility proxy |
| `bench/` | Production-sampling probes: long-context prefill/decode, needle, concurrency, agentic loop, quality suite, roofline. See [bench/README.md](bench/README.md) |
| `results/` | Sanitized raw JSON evidence + `MANIFEST.json` (file sizes/SHA-256) |
| `tests/` | Proxy normalization tests + manifest/patch/build-static tests |
| `RESULTS.md` | Full measurements, negative results, profiling, caveats, corrections |

Run tests with `.\.venv-proxy\Scripts\python.exe -m unittest discover -s tests -v` (or `python -m unittest ...` after installing `proxy\requirements.txt`). CI runs the same 8 Python tests on `windows-latest`; CI does **not** compile CUDA or run GPU tests.

## Scope, caveats and what is not claimed

- **Tested only** on native Windows 11, one RTX 3090 24 GB `sm_86`, CUDA 13.1, MSVC 19.44. Linux/other GPUs are untested here.
- **Profiles:** baseline measurements use a custom 262.5 W / undervolt / +250 MHz memory-offset Afterburner bundle. A single sequential paired stock-350 W observation is in [RESULTS.md](RESULTS.md) (confounded bundle: +8.4% cold prefill, -3.4% to -3.8% decode); this repo does not assert which MSI profile is currently loaded on the test machine.
- **Quality:** GPQA N=100 is mixed-provenance (see table); 12% still hit the 16K cap under default `xhigh` reasoning. No official Meta GPQA-Diamond 1.5 score exists; do not cite 90.91%. The other local model comparisons (Qwen4 18/20, ExLlamaV3 19/20, Cascade-3 12/20 GPQA) are N=20 only and not a ranking.
- **Speculative/tree defaults:** upstream adaptive N=32 tree is kept. A 5-seed x 6-turn 170K agentic comparison of default vs forced N=8 was directional only (123.53 vs 116.45 tok/s, 3/5 seed wins, paired t≈0.79, trajectories diverge at T=1.0). Multi-seed `--spec-draft-n-max` and intermediate-tree validation remains open.
- **>512K context:** 768K only has a fit/short-response probe; full-prompt parity/needle/quality above 512K is unvalidated. 1M `q8_0` KV does not fit.
- **Other engine/config levers:** tested Q4U prefetch, cache operators, pipelining, column-split, norm fusion, shape-specific schedules and ubatch/config sweeps were all neutral or slower; see [RESULTS.md](RESULTS.md). Untested research directions (occupancy-2 or W=16 attention, mask-free attention, Q4_1 global KV, W4A8) are not shipped.
- **Upstream maturity:** glimmer-turbo is a young single-maintainer community patch; this packaging has audits, hashes and 512K tests, but long-term stability is unproven. Keep fallbacks.
- **Local vs external speed tradeoff:** on the same rig, Qwen4-35B-A3B (Seppia v0.7.0) was 1.7–2.7× faster on short effort-high prompts and 5.9×/7.1× faster cold prefill at ~33K/~130K, while glimmer-turbo was 1.38×/1.15× faster at 32K/126K depth decode (server). External claims (not locally reproduced): Artificial Analysis v5.1 index 31 vs 24; Meta's launch table lists 66.2K vs 205.1K output tokens/task.
- **Safety:** `bench/eval_suite.py` executes model-generated Python unsandboxed for HumanEval — run in an isolated environment. Never expose the server/proxy to untrusted networks; see [SECURITY.md](SECURITY.md).

## Verification and provenance

- Pinned llama.cpp commit `e922afc6eaafefa3aafe1ef5a806643171b46841` (tarball SHA-256 `f49fc1fd…ea89`); upstream patch `8c469cf8…db43`; W8 patch `01fa09db…9ead`.
- Model files (official Meta, not redistributed): target `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` 15,686,273,440 B; drafter `dflash-…-INT4-Q4_K.gguf` 1,883,980,192 B; vision `mmproj-…-INT4.gguf` 1,664,293,760 B — SHA-256 verified by `scripts/download_models.ps1` against revision `916bf4e6737f6e99751310a7d4c569f21da516aa`.
- Provenance, licenses and attribution: [NOTICE.md](NOTICE.md), [CITATION.cff](CITATION.cff). Original code MIT; upstream llama.cpp/glimmer-turbo MIT; Meta template Apache-2.0.
