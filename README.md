# glimmer-turbo-win

Native Windows 11 build of [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) for Muse Glimmer 1.5 30B INT4 on a single 24 GB RTX 3090. v0.3.0 adds hybrid global/SWA KV cache types, single-plane Q8_blk attention, mask-free attention, a Windows mmap WorkingSet fix and a verified true 1M-token context mode. v0.3.1 rebuilds `llama-common.dll` for the native no-think parser fix and pins the template date at server launch; the GPU binary is unchanged.

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Upstream glimmer-turbo is a patch against a pinned llama.cpp commit. It adds INT4 Q4U kernels, DFlash-2 draft-tree speculation and Muse Glimmer 1.5 support, and its install script targets Linux; the README lists Windows and WSL as untested. This repo builds the same patch natively with MSVC 19.44 and CUDA 13.1 for `sm_86`, packages a prebuilt zip, and writes PowerShell scripts for downloading the model files and starting the server. It also contains a small proxy for clients that send Anthropic-style fields, incremental long-context patches in `patches/`, and the sanitized raw JSON behind the numbers below.

Present state: native `enable_thinking=false` / `no_think` now works directly on `/v1/chat/completions` without the compatibility proxy. `patches/glimmer-nothink-parser.patch` aligns the Muse parser's `generation_prompt` with the template's `<|start|>assistant to=user<|message|>` no-think prefix, and `config/glimmer-compat.jinja` preserves an explicit `enable_thinking=false` instead of resetting it to `true`. The v0.3.1 zip includes this patch.

The default tested configuration is 524,288 tokens of context with a q8_0 K/V cache, `-np 1`, CPU-offloaded vision, `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, `LLAMA_ARG_BATCH=1536`, `--spec-draft-n-max 15`, and Meta's sampling settings: temperature 1.0, top_p 0.95, top_k 64, min_p 0. v0.3.0 also provides `-Mode 1m` (1,048,576 ctx, global q4_1/q4_1 KV + SWA q8_0/q8_0 KV, `SPEC_TREE_N=16`) and `-Mode 1m-q8k` (global q8_0/q4_1 KV + SWA q8_0/q8_0 KV). Mask-free attention (`GLIMMER_MASK_FREE=1`) is on by default in the binary. For single-plane `Q8_blk` attention (`GLIMMER_Q8_ATTN`), the binary defaults to `auto` (on for `q4_1` K only, 2-plane for `q8_0` K), while `scripts\start.ps1` exports `GLIMMER_Q8_ATTN=1` by default unless overridden (`auto` or `0` restores the 2-plane path on `q8_0` K).

```
OpenAI client   ->  http://127.0.0.1:8080/v1   (llama-server)
legacy client   ->  http://127.0.0.1:18020     (compatibility proxy)
                ->  http://127.0.0.1:18030/v1 (llama-server)

llama-server loads the Meta INT4 Q4_K target, the DFlash-2 drafter and the INT4
vision projector. The projector runs on the CPU by default.
```

## Benchmarks

- Agentic head-to-head benchmark (v2 isolated): Muse Glimmer 1.5 30B INT4 on glimmer-turbo v0.3.1 against Qwen4-35B-A3B on Seppia v0.7.0, single RTX 3090 24 GB at 262.5 W, agent harness, `reasoning_effort=high`, isolated non-git temp dir with one candidate on disk at a time, author-recommended sampling per model.
  Hidden suites: Muse Glimmer passed 49/49 in 412 s and 42 turns with 0 tool errors; Qwen4 passed 46/49 in 445 s and 65 turns with 5 tool errors. Blind code audit scored 7.2 vs 5.7.
  Extra torture: 16 pass / 2 fail / 1 timeout for Muse Glimmer vs 16 pass / 3 fail for Qwen4. Starter code, hidden and torture suites, sanitized results and the v1 note (Task 1 v1 had a sibling-dir peek, fixed before v2) are in [benchmarks/h2h-agentic/README.md](benchmarks/h2h-agentic/README.md).

All numbers are from one machine: RTX 3090 24 GB, Ryzen 7 7700, 31.1 GiB usable RAM, Windows 11. Unless marked otherwise they used a custom MSI Afterburner profile with a 75% power limit (262.5 W), an undervolt curve, +250 MHz on memory and a fan curve; the live card power cap was observed at 262.50 W. A paired stock 350 W comparison is in [RESULTS.md](RESULTS.md), and the profile changes several settings at once. Short-prompt speeds are `completion_tokens / wall_s`; long-context speeds come from llama-server's own timings.

### v0.3.0 long-context results (2026-12-20)

| Run | Config | Prefill | Decode / step | Memory | Result |
|---|---|---:|---|---|---|
| 505,540-token Q8/Q8, seed 2026 | 512K, mask-free + Q8_blk | **686.4 tok/s** (+20.6% vs 569.3 baseline) | **223.5 tok/s**; step **54.40 ms** (-10.7% vs 60.94) | idle 20,284 MiB GPU / 4,039 MiB free, WS 3,089 MiB | identical 256-token output text (`75e002f8...a05`); draft 234/315 vs 230/367 |
| 506,072-token Q4_1/Q4_1 + SWA Q8_0 | 512K, mask-free + Q8_blk | **657.2 tok/s** | step **52.88 ms** (p50 51.70) | idle 18,796 MiB GPU / 5,527 MiB free, WS 3,089 MiB | verbatim needle recall in reasoning trace (`finish=length`); 3-turn cached tool-call loop passed |
| 856,289-token Q4_1/Q4_1 + SWA Q8_0 | **1M** (`-c 1048576`), `SPEC_TREE_N=16` | **468.5 tok/s** | **58.0 tok/s**; step **72.16 ms** (p50 69.88) | idle **3,538 MiB free** (load-only check **3,401 MiB free** / 20,922 used), active min 2,372 MiB free; WS 3,144 MiB | verbatim needle recall in reasoning trace (256-token cap ended inside the reasoning trace) |
| 1M Q8_0/Q4_1 + SWA Q8_0 | 1M load/VRAM check | - | - | idle **2,005 MiB free** (22,318 used), WS 3,144 MiB | loads cleanly; full 856K prefill was not repeated on this combo |
| 512K `-np 2` | Q4_1/Q4_1 + SWA Q8_0, 2 x 262,144 slots | 688.6-689.6 tok/s each | 82.9-85.9 tok/s each | idle 19,281 MiB used / 5,042 free | two concurrent 1.4K prompts + 64-token replies passed (2.75 s / 2.73 s wall) |

At 505,540 tokens (`q8_0/q8_0`), the decode tok/s jump partly reflects higher draft acceptance on that run (234/315 = 74.3% vs 230/367 = 62.7%), so the clean kernel speedup is the per-step time: **54.40 vs 60.94 ms (-10.7% mean; p50 51.06 vs 57.89 ms, -11.8%)**, along with the direct +20.6% prefill gain. Releasing Windows GGUF `mmap` views after GPU upload cut `llama-server` WorkingSet from **16,468.5 MiB** down to **3,071.5-3,177.5 MiB** at 120K, and v0.3.0 stayed around 2.7-3.3 GiB from 32K through 1M. Mask-free attention freed another **510.2 MiB RAM / 754 MiB VRAM at 512K** and **1,021.7 MiB RAM / 1,598 MiB VRAM at 1M** (and automatically falls back to dense masks when `-np 2` is used without unified KV).

For parity, `GLIMMER_MASK_FREE=1` vs `0` and `GLIMMER_Q8_ATTN=0` vs the v0.2.0 baseline are bit-identical at 648 and 32K tokens (matching both output hashes and draft counts). `GLIMMER_Q8_ATTN=1` uses approximate per-block-32 INT8 query quantization: it matched the exact output text at 648, 32K, and 505,540 tokens, though draft proposals shifted slightly at 505K (`234/315` vs `230/367`). On a quick 10-question GPQA spot check (rows 0-9, **base 8,192 max-token budget only with no 16K retry**), both `q4_1/q4_1` and `q8_0/q8_0` v0.3.0 configs scored **9/10** vs **8/10** for the pre-v0.3 baseline at the same 8,192 base budget (under the full 16K-retry protocol, the baseline scored **10/10** on rows 0-9; a full N=100 rerun on v0.3.0 is still pending). I also probed Unsloth's `UD-Q4_K_XL` GGUF (731 tensors, 0 `Q4_U` tensors): it loads cleanly in 15.6 s, but because its dynamic quantization scales are non-uniform it cannot use the `Q4_U` kernels and decoded at 36.5 tok/s without drafting.

Rejected kernel follow-ups (128-register occupancy-2/W16 **decode**, INT8-PV, and resident-Q) are documented with raw measurements in `results/glimmer_w16_occ2_rejected.json` and [RESULTS.md](RESULTS.md). Note that v0.3.0 does ship a separate `Q8_blk` W16 **prefill** kernel (`GLIMMER_Q8_W16`, active when `GLIMMER_Q8_ATTN` is enabled and `n_rows >= 64`, `n_rows % 16 == 0`, `n_batches >= 120`; 128 regs, 24-40 B stack, while the W4/W8 decode kernels have 0 stack and 0 local memory). `proofs/verify_kernel_proofs.py` machine-checks the integer-overflow and `Q4_1` dot-product bounds (`python proofs/verify_kernel_proofs.py`, CPU-only, NumPy).

### v0.1.0 baseline (before the W8 and v0.3.0 patches; short prompts are unaffected by W8)

| Workload | Decode | Prefill |
|---|---:|---:|
| Explanation prompt, 512 output tokens | 142-175 tok/s wall (147-178 server) | - |
| Coherent prompt, ~33K tokens | 386 tok/s | 1,240 tok/s |
| Coherent prompt, ~125K tokens | 260 tok/s | 962 tok/s |
| Cold needle, 512,997 tokens, 64 output tokens | 73.2 tok/s | 587.5 tok/s (874.9 s wall) |

The 512K needle run found the secret `NEEDLE-7741-0-530000` word for word in the reasoning trace, but the 64-token budget ended before any visible answer. Treat that as retrieval inside the trace, not a finished answer.

With `-np 2 -kvu` and the shared 524,288-token pool, a 290,971-token request and an 181-token request ran together. The long request prefilled at 825.6 tok/s and decoded at 88.1 tok/s (server timings); the short request finished in 14.95 s wall time while sharing the GPU. A single stream with `-np 2` drops to about 99-111 tok/s wall because the fast draft tree only runs with one slot.

Vision with the CPU-offloaded INT4 projector passed 6 of 6 checks in 11.9 s total. Moving the projector to the GPU passed the same checks in 1.13 s, but left too little VRAM at 512K, so it is not the default.

The older 768K fit test (`-c 786432` on the pre-v0.3 build) loaded at 23,206 MiB used and 1,370 MiB free and answered a short prompt with 999 MiB free at peak. v0.3.0 supersedes that probe with a verified 1M load and 856K-token needle retrieval; the default remains 524,288 for maximum headroom and speed. A 1M context with q8_0/q8_0 KV does not fit in 24 GB.

### Quality

The table uses the strict protocol in `bench/eval_suite.py`: grade only an explicit answer in visible `content`, allow 8,192 tokens by default, retry every `finish=length` answer once at 16,384 tokens, and count anything still truncated as wrong. Sampling is T=1.0 / top_p 0.95 / top_k 64 / min_p 0.

| Test | Strict result | Answers that finished |
|---|---:|---:|
| GPQA-Diamond, 100 questions | 83/100 (83.0%, Wilson 95% CI 74.5-89.1%) | 83/88 (94.3%, 87.4-97.6%) |
| GSM8K, first 40 | 39/40 (97.5%) | 39/39 |
| HumanEval, first 40 | 40/40 (100%) | 40/40 |

Of the 100 GPQA questions, 67 passed at the base 8,192 budget and 30 hit the cap. Retrying those 30 at 16,384 turned 18 into finished answers (16 right, 2 wrong), while 12 still hit the cap; the remaining 3 were wrong finished answers at base. Five finished answers in total were wrong, and all five ended with an explicit `Answer: X` in their final response (stored under `retry.content` for two retried cases) that the grader read correctly. Some golds are arguable, especially question 72, but the strict count was left alone.

The chat template defaults to `reasoning_effort=xhigh` (it writes "Reasoning strength: 512." into the system prompt), and the QA harness never passed an effort value. That is why so many reasoning traces are 5K-16K tokens long. A partial retry at a 65,536-token budget on five of the twelve truncated cases got two right, two wrong, and one still ran to the cap; the rest were not rerun. Sanitized breakdown: `results/glimmer_gpqa_extra80_summary.json`.

An earlier version of this README quoted the first-20 subset as the headline and mentioned a vendor GPQA percentage that belongs to a different model. Both were wrong. The full set is 83/100 strict (83/88 of finished answers). There is no official Meta GPQA-Diamond result for Muse Glimmer 1.5, and GPQA is not in Meta's evaluation list. The first 20 questions ran on the pre-W8 DLL under the 262.5 W profile; the other 80 ran on the release W8 DLL under the 350 W stock profile. The W8 dispatch does not trigger on short prompts, but a rerun of all 100 on one binary and profile is still on my list.

The GSM8K and HumanEval rows are N=40. The comparison numbers for Qwen4, ExLlamaV3 and Cascade-3 in [RESULTS.md](RESULTS.md) come from the first 20 GPQA questions only, so I would not rank models on them.

### W8 attention patch (v0.2.0, included in v0.3.0)

`patches/glimmer-w8-attn.patch` changes one dispatch in `ggml/src/ggml-cuda/smallops.cu`. When `n_rows % 8 == 0`, `n_batches >= 120` and `ref_groups * n_batches >= 480`, `smallops_attn` uses 8 query rows per block instead of 4. The chunk boundaries and the per-row arithmetic stay the same. Short contexts below roughly 7.7K tokens and the sliding-window layers still use the 4-row kernel because 8-row blocks would leave half the SMs idle there.

Because the per-row order does not change, outputs match the old binary exactly. `results/w8_parity_full.json` keeps both full `choices[0].message` payloads at 648, 31,410 and 119,388 prompt tokens; the canonical JSON hashes are identical and the draft counts match. `results/w8_512k_parity.json` has the same check at 505,540 tokens (`609b0496...`, drafts 56/105, 8 decode steps from 64 predicted tokens minus 56 accepted drafts).

The speed effect on the 119,388-token prompt with 256 output tokens was a step time of 33,280.0 -> 32,417.3 us (-2.59%) and decode 333.82 -> 343.03 tok/s (+2.76%). An earlier LPROF run gave 33,886.2 -> 32,581.0 us and 359.41 -> 373.95 tok/s. Opposite-order pairs at about 31,409 tokens moved by -0.36% and -1.95% in step time. In the Nsight trace at 32K the long-attention kernel went from 14.774 to 14.095 ms, and the attention total during prefill from 3121.5 to 3049.8 ms.

At 505,540 tokens the paired run predicts 64 tokens and accepted 56 drafts with 8 decode steps (each step emits one bonus token plus accepted drafts). Predicted time was 486.341 ms old and 455.365 ms new, or **60.79 vs 56.92 ms per step (-6.37%)**. I ran old first and new second in fresh processes, so part of that difference may be clocks; the outputs and draft counts matched exactly. The unpaired 520,463-token needle run is a different prompt with different acceptance: 54 accepted drafts, 10 steps, 51.20 ms per step. Its token/s went up mostly because acceptance rose from 21.3% to 40.0%, so do not read it as the same measurement as the paired run.

The patch is open as [NevermindNilas/glimmer-turbo#3](https://github.com/NevermindNilas/glimmer-turbo/pull/3). Note that W=8 is platform-sensitive: when upstream tested PR #3 on a Linux RTX 3090 (CUDA 13.5, 365 W, 10,126 MHz memory), output text was identical but steps were slightly slower (29.90/30.02 -> 30.15/30.62 ms at 32K; 33.87/33.85 -> 34.94/36.67 ms at 110K), likely because halving `n_groups` can underfill the 3090's 82 SMs (e.g. 80 blocks at 32K, 1 block/SM at 255 regs). Upstream PR #3 is therefore moving behind an off-by-default opt-in env var. Rejected experiments are listed in [RESULTS.md](RESULTS.md), including Q4U schedule changes, prefetch and cache hints, a double-buffered pipeline, column splitting, norm fusion, occupancy-2/W16 decode attention, INT8-PV, resident-Q and several knob sweeps.

## Install

### Prebuilt binaries

Grab `glimmer-turbo-win-cu131-sm86.zip` from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest). v0.3.1 keeps the v0.3.0 GPU binary and rebuilds `llama-common.dll` for the native no-think parser alignment patch: asset SHA-256 `7f4f86617cc8c6dbd5b02d9d3049e3e6c132ae8c05dac1a4bb874fdc0613248c`, 64,243,228 B (the local build file is `glimmer-turbo-win-cu131-sm86-v0.3.1.zip`). Unzip it in the repo root; it creates `llama.cpp\build\bin\`. The nine binaries include `ggml-cuda.dll` SHA-256 `f57e4a6407dbfb0b82bf5fa9695227849319d98f7698e3debec617d6ac059a71` and `llama-common.dll` SHA-256 `de62e6634bba2e94618032fc95d3b28ac267be24695cafaaff14e51f35aad125`; per-file hashes are in the zip's `README-release.txt`. No NVIDIA runtime DLLs are in the zip. Then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080
```

The first command downloads the three Meta GGUF files (about 19.2 GB) and checks their SHA-256, plus the optional Python proxy dependencies. The server wants CUDA Toolkit 12.8 or newer installed (I used 13.1) for `cublas64_*`, `cublasLt64_*` and `cudart64_*`; `start.ps1` copies them beside the executable if they are missing.

### Build from source

You need Windows 11 x64, an NVIDIA GPU with 24 GB of VRAM (only the RTX 3090 `sm_86` was tested), CUDA Toolkit 12.8 or newer, Visual Studio 2022 Build Tools with the Desktop C++ workload, Git for Windows (`git`, `curl.exe` and `tar.exe`) and about 23 GB of free disk space. Python 3.10 or newer is needed for the parallel model downloader and the proxy.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`setup.ps1` calls `build.ps1`, which downloads the pinned llama.cpp tarball (`e922afc6eaafefa3aafe1ef5a806643171b46841`), checks the SHA-256 of all four patches and the patched CUDA source files, applies `patches\glimmer-turbo.patch`, `patches\glimmer-w8-attn.patch`, `patches\glimmer-v030-longctx.patch` and `patches\glimmer-nothink-parser.patch`, and builds `llama-server`. It then runs `download_models.ps1` and installs `proxy\requirements.txt` into `.venv-proxy`. If the download stops, run `download_models.ps1` again.

### Starting the server

```powershell
# OpenAI-compatible server on 127.0.0.1:8080 (default 512K, q8_0/q8_0 KV)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080

# Add the compatibility proxy: 18020 -> 18030
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020

# True 1M context: global q4_1/q4_1 + SWA q8_0/q8_0 (~3.4 GiB free VRAM)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 1m -Port 8080

# 1M with global q8_0 K / q4_1 V (~2.0 GiB free VRAM)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 1m-q8k -Port 8080

# Two slots sharing one KV pool
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080 -Np 2 -Kvu
```

`start.ps1` takes `-Mode` (`512k` default, `1m`, `1m-q8k`), `-Ctx` (default depends on mode: 524288 or 1048576), `-Np`, `-Kvu`, `-GpuVision`, `-MinFreeMiB` (default 20480), `-ModelDir`, `-BuildDir`, `-SkipGuard`, `-CurrentDate` (defaults to the launch date), `-Gpu` and `-Lora` / `-LoraScale` (see below). It sets `GLIMMER_Q8_ATTN=1`, `GLIMMER_MASK_FREE=1`, `SPEC_TREE_N=32` (512k) or `16` (1m modes) unless overridden by environment variables, and passes `-ctk/-ctv/-ctks/-ctvs` for the chosen hybrid KV types. With `-Np 2 -Kvu` the tree path falls back to plain DFlash-2 drafting; prompt sharing between slots is off for sliding-window models without `--swa-full`, which is the llama.cpp behaviour. The server exposes `muse-glimmer-1.5-30b` as its model name. There is no API key and the server binds localhost only.

The template puts `Current date: <date>.` in the system prompt. That is inside the cached prefix, so if the date changes at midnight llama-server re-prefills the whole prompt. `start.ps1` pins `current_date` once at launch with `--chat-template-kwargs`, which keeps the cache alive across midnight; the date stays at the launch day until the server restarts. Pass `-CurrentDate 2026-12-20` to reproduce the prompt hashes in [RESULTS.md](RESULTS.md), or send `chat_template_kwargs: {"current_date": "..."}` on a raw API request (requests can override the pinned value).

### More than one GPU

`-Gpu 1` runs on nvidia-smi card 1 (an index or a GPU UUID). It sets `CUDA_VISIBLE_DEVICES`, sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` for an index so CUDA and nvidia-smi count the cards the same way, and points the free-VRAM guard at that card. Setting `CUDA_VISIBLE_DEVICES` yourself does the same. Without either, the guard reads card 0. Tested with an RTX 3090 on a chipset x4 slot next to an RTX 4080 as card 0.

### LoRA adapters

`-Lora path\adapter.gguf -LoraScale 1.1` loads an adapter at a set strength. llama-server's `--lora-scaled FILE:SCALE` splits at the first colon, so a path with a drive letter fails; `start.ps1` runs llama-server from the adapter's folder and passes only the file name. Plain `--lora` after the other arguments works with a full path but always uses strength 1.0.

A rank-1 adapter keeps the Q4U speed: the fused U4 kernels apply it in the same pass. Measured with AtomicChat's rank-1 refusal-direction adapter (`Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` from `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`) at strength 1.1, 131,072 context, otherwise 512k-mode settings, RTX 3090 at 250 W, Windows 11, 4 code and explanation prompts of 1,200 to 2,500 tokens and 4 creative-writing runs:

| Target | code and explanations | creative writing |
|---|---|---|
| Meta INT4, no adapter | 193 to 244 tok/s | 96 to 103 tok/s |
| Meta INT4 + rank-1 adapter at 1.1 | 204 to 225 tok/s (one run 109) | 99 to 122 tok/s |
| AtomicChat's baked Q4_K_M (no Q4U, Unsloth Q4_K_M drafter) | 109 to 132 tok/s | 54 to 98 tok/s |

A re-quantized file loses Q4U (its Q4_K blocks are not uniform), so on this build an adapter on the INT4 target is the faster route. AtomicChat measured the adapter on the standard GGUFs, not this INT4 target; in a three-prompt spot check it stopped the refusals on adult fiction, but a request for a real drug synthesis still got a deliberately vague answer.

### Compatibility proxy

Some older clients send a top-level `system` string, Anthropic-style tools (`name`, `description`, `input_schema`), `tool_use` and `tool_result` blocks, or `reasoning_effort: "none"` and `enable_thinking: false` for one-token logprob calls. Passing `-ProxyPort` starts `proxy/anthropic_compat_proxy.py`, which rewrites those fields into the OpenAI shape. The template `config/glimmer-compat.jinja` adds a `no_think` branch for direct answers; for that branch the proxy calls `/apply-template` and then `/completion`, so it can return the top-20 token logprobs. That branch always returns one JSON response even if the client asked for streaming. Other routes, including normal streaming, are passed through.

I kept five captured request bodies from a local legacy client and replayed them through the proxy: non-streaming, streaming, tool calls, `include_usage` and a one-token classifier. All five returned HTTP 200. The payloads are private so only the sanitized outcomes are in `results/legacy_fixture_replay.json` and [RESULTS.md](RESULTS.md).

## Problems

- `only N MiB free VRAM; need >= 20480 MiB`: close what else is using the GPU, or lower the context with `scripts\start.ps1 -Ctx 262144`.
- Missing CUDA runtime DLLs: install the CUDA Toolkit or pass `-CudaHome` to `build.ps1`. `start.ps1` looks for the Toolkit in the usual places and copies the three DLLs beside `llama-server.exe`.
- `port N is already in use`: choose another `-Port` or `-ProxyPort`.
- A model file fails its hash check: rerun `scripts\download_models.ps1`; it checks the exact size and SHA-256 against the pinned revision before moving on.
- The first request with an image takes about 12 s: the vision projector runs on the CPU by default. `-GpuVision` is faster but tight at 512K.
- A fresh 512K prompt takes 10-15 minutes: cold prefill at this length is compute-bound and ran at about 657-686 tok/s with v0.3.0. Reusing the slot cache or lowering `-Ctx` is much cheaper.
- `scripts/start.ps1` refuses to start when free VRAM is below `-MinFreeMiB` or one of the ports is busy.
- `llama-server.exe` exits at once with no output, and the Windows Application log shows exception 0xc000001d in `ggml-cpu.dll`: the CPU backend was built for AVX-512 and this CPU has none (Intel 12th to 14th gen desktop chips, for example). `build.ps1` now builds with `-DGGML_NATIVE=OFF`; for an older zip, rebuild only the `ggml-cpu` target with that flag and replace the DLL.
- `parse error ... last read: '{c'` on `--chat-template-kwargs`: an older `start.ps1` under Windows PowerShell 5.1. It now passes the JSON through `LLAMA_ARG_CHAT_TEMPLATE_KWARGS`.

## Limits

- Only native Windows 11, one RTX 3090 24 GB (`sm_86`), CUDA 13.1 and MSVC 19.44 were tested. Linux, Ada/Blackwell and multi-GPU setups have not been run here. Note also that v0.3.0 was built from upstream commit `3e5dfe88` (`8c469cf8...`), before upstream `b4a44bee` added `ggml_cuda_pdl_sync()` waits for RTX 50-class Blackwell GPUs (that path is compiled out on `sm_86`, so 3090 runs are unaffected, but Blackwell users should wait for the synced patch).
- The 262.5 W baseline and 350 W stock test changed power limit, voltage curve, memory clock and fan together. The paired run in [RESULTS.md](RESULTS.md) is one observation, not a clean test of any single setting. The live card power cap was observed at 262.50 W during the v0.3.0 audit.
- 1M is verified with global q4_1/q4_1 + SWA q8_0/q8_0 (856,289-token needle verbatim true, 3,401 MiB free idle, 3.1 GiB Windows WorkingSet). The q8_0/q4_1 1M combo is load/VRAM-verified only (2,005 MiB free) and was not given a full 856K prefill; 1M q8_0/q8_0 does not fit in 24 GB.
- Mask-free attention is inactive for `-np 2` non-unified servers and falls back safely to dense masks. `-np 2 -c 524288` yields two 262,144-token slots, not two 512K slots.
- The GPQA N=100 number mixes two profiles and DLLs as described above, and the 12 remaining truncations are counted wrong. The v0.3.0 GPQA rows 0-9 check (9/10) is a spot check, not a full rerun. The other models' GPQA results are N=20 only.
- The upstream adaptive tree is kept. On a 170K-token agentic prompt, five seeds times six cached turns gave 123.53 tok/s for the default tree and 116.45 for a forced 8-node tree; the default won 3 of 5 seeds, paired t was about 0.79, and trajectories differ at T=1.0. I have not run multi-seed tests of `--spec-draft-n-max` or the intermediate tree sizes. SPEC_TREE_N=16 is used in the 1M modes to avoid the 16-to-32 verify-row compute jump.
- Occupancy-2/W16 128-reg attention variants were rejected (no decisive bit-exact win; restored byte-exact); INT8-PV and resident-Q were killed by numerical/SASS evidence and are not shipped. Kept features in v0.3.0 are the W8 dispatch, hybrid global/SWA KV types, single-plane Q8_blk attention, mask-free attention, the mmap WorkingSet fix and the O(1) draft-tree history check.
- glimmer-turbo and this repo are new (upstream was created December 19, 2026). The tests and 512K/1M runs are real, but long-term stability is unknown and the upstream launchers should stay available.
- On the same machine, Qwen4-35B-A3B on Seppia v0.7.0 was 1.7-2.7x faster on short effort-high prompts and 5.9x/7.1x faster at cold prefill for ~33K/~130K tokens. glimmer-turbo was 1.38x/1.15x faster at depth decode for 32K/126K. External figures (Artificial Analysis v5.1 index 31 vs 24; Meta's launch table lists 66.2K vs 205.1K output tokens per task) were not reproduced here.
- `bench/eval_suite.py` runs generated Python for HumanEval without a sandbox. Do that in a throwaway environment. Do not expose the server or proxy to an untrusted network; neither has authentication.

## Files

- `patches/glimmer-turbo.patch`: upstream patch (SHA-256 `8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`) against llama.cpp `e922afc6`.
- `patches/glimmer-w8-attn.patch`: the W8 attention change (SHA-256 `01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead`).
- `patches/glimmer-v030-longctx.patch`: incremental v0.3.0 long-context bundle over the W8 state (SHA-256 `c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`, 105,292 B, 24 files).
- `patches/glimmer-nothink-parser.patch`: incremental 2-file Muse parser alignment for native `no_think` / `enable_thinking=false` serving (SHA-256 `512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0`, 1,536 B).
- `scripts/`: `setup.ps1`, `build.ps1`, `download_models.ps1`, `start.ps1` and the parallel downloader.
- `config/glimmer-compat.jinja`, `proxy/anthropic_compat_proxy.py`: template and compatibility proxy.
- `bench/`: the probes I used for long context, needle, concurrency, agentic loops, the quality tests and the roofline script. See [bench/README.md](bench/README.md).
- `proofs/verify_kernel_proofs.py`: CPU-only machine-checked proofs for shift-accumulate `mma_s8`, Q4_1 asymmetric dot identity, quantizer/unpack parity, and sm_86 VRAM/roofline capacity; run `python proofs/verify_kernel_proofs.py`.
- `results/`: sanitized JSON files and `MANIFEST.json` with every file's size and SHA-256 (97 evidence JSONs plus the manifest, plus the four patch hashes and the v0.3.1 release zip hash/bytes).
- `RESULTS.md`: full tables, the profile comparison, negative experiments, open gaps and corrections.
- `tests/`: proxy tests plus checks that every JSON parses, every manifest/patch/release hash matches, the v0.3.0 evidence and GPQA/paired-step arithmetic agree, and the docs stay sanitized. CI runs these Python tests on `windows-latest`; it does not build CUDA or run a GPU test.

Run the tests with `python -m unittest discover -s tests -v` after installing `proxy\requirements.txt` (or use `.venv-proxy\Scripts\python.exe`).

## License

The original code here is MIT. Upstream glimmer-turbo and llama.cpp are MIT; the Meta-derived chat template is Apache-2.0. See `NOTICE.md`, `CITATION.cff` and the license files. Model weights are not included; `download_models.ps1` fetches them from `meta-models/Muse-Glimmer-1.5-30B-GGUF` revision `916bf4e6737f6e99751310a7d4c569f21da516aa` and verifies the target (15,686,273,440 B), drafter (1,883,980,192 B) and vision projector (1,664,293,760 B). This project is not affiliated with Meta or with llama.cpp.
