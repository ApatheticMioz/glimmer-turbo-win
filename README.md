# glimmer-turbo-win

Native Windows 11 build of [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) for Muse Glimmer 1.5 30B INT4 on a single 24 GB RTX 3090.

[![CI](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/ApatheticMioz/glimmer-turbo-win?label=release)](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Upstream glimmer-turbo is a patch against a pinned llama.cpp commit. It adds INT4 Q4U kernels, DFlash-2 draft-tree speculation and Muse Glimmer 1.5 support, and its install script targets Linux; the README lists Windows and WSL as untested. This repo builds the same patch natively with MSVC 19.44 and CUDA 13.1 for `sm_86`, packages a prebuilt zip, and writes PowerShell scripts for downloading the model files and starting the server. It also contains a small proxy for clients that send Anthropic-style fields, a long-context attention change in `patches/glimmer-w8-attn.patch`, and the raw JSON behind the numbers below.

The tested configuration is 524,288 tokens of context with a q8_0 K/V cache, `-np 1`, CPU-offloaded vision, `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, `LLAMA_ARG_BATCH=1536`, `--spec-draft-n-max 15`, and Meta's sampling settings: temperature 1.0, top_p 0.95, top_k 64, min_p 0.

```
OpenAI client   ->  http://127.0.0.1:8080/v1   (llama-server)
legacy client   ->  http://127.0.0.1:18020     (compatibility proxy)
                ->  http://127.0.0.1:18030/v1 (llama-server)

llama-server loads the Meta INT4 Q4_K target, the DFlash-2 drafter and the INT4
vision projector. The projector runs on the CPU by default.
```

## Benchmarks

All numbers are from one machine: RTX 3090 24 GB, Ryzen 7 7700, 31.1 GiB usable RAM, Windows 11. Unless marked otherwise they used a custom MSI Afterburner profile with a 75% power limit (262.5 W), an undervolt curve, +250 MHz on memory and a fan curve. I later ran one paired stock 350 W test; it is in [RESULTS.md](RESULTS.md), and the profile changes several settings at once. Short-prompt speeds are `completion_tokens / wall_s`; long-context speeds come from llama-server's own timings.

The throughput table below is the v0.1.0 baseline (before the W8 patch; short prompts are unaffected by it).

| Workload | Decode | Prefill |
|---|---:|---:|
| Explanation prompt, 512 output tokens | 142-175 tok/s wall (147-178 server) | - |
| Coherent prompt, ~33K tokens | 386 tok/s | 1,240 tok/s |
| Coherent prompt, ~125K tokens | 260 tok/s | 962 tok/s |
| Cold needle, 512,997 tokens, 64 output tokens | 73.2 tok/s | 587.5 tok/s (874.9 s wall) |

The 512K needle run found the secret `NEEDLE-7741-0-530000` word for word in the reasoning trace, but the 64-token budget ended before any visible answer. Treat that as retrieval inside the trace, not a finished answer.

With `-np 2 -kvu` and the shared 524,288-token pool, a 290,971-token request and an 181-token request ran together. The long request prefilled at 825.6 tok/s and decoded at 88.1 tok/s (server timings); the short request finished in 14.95 s wall time while sharing the GPU. A single stream with `-np 2` drops to about 99-111 tok/s wall because the fast draft tree only runs with one slot.

Vision with the CPU-offloaded INT4 projector passed 6 of 6 checks in 11.9 s total. Moving the projector to the GPU passed the same checks in 1.13 s, but left too little VRAM at 512K, so it is not the default.

For 768K I did a fit test only: `-c 786432` loaded in 17.69 s, sat at 23,206 MiB used and 1,370 MiB free, and answered a short prompt with 999 MiB free at peak. I have not checked full-prompt parity or needle retrieval above 512K, so the default stays at 524,288. A 1M context with q8_0 KV does not fit in 24 GB.

### Quality

The table uses the strict protocol in `bench/eval_suite.py`: grade only an explicit answer in visible `content`, allow 8,192 tokens by default, retry every `finish=length` answer once at 16,384 tokens, and count anything still truncated as wrong. Sampling is T=1.0 / top_p 0.95 / top_k 64 / min_p 0.

| Test | Strict result | Answers that finished |
|---|---:|---:|
| GPQA-Diamond, 100 questions | 83/100 (83.0%, Wilson 95% CI 74.5-89.1%) | 83/88 (94.3%, 87.4-97.6%) |
| GSM8K, first 40 | 39/40 (97.5%) | 39/39 |
| HumanEval, first 40 | 40/40 (100%) | 40/40 |

Of the 100 GPQA questions, 30 hit the base 8,192-token cap. Retrying at 16,384 turned 18 of those into finished answers (16 right, 2 wrong), while 12 still hit the cap. Five finished answers were wrong, and all five ended with an explicit `Answer: X` that the grader read correctly. Some of those golds are arguable, especially question 72, but I left the strict count alone.

The chat template defaults to `reasoning_effort=xhigh` (it writes "Reasoning strength: 512." into the system prompt), and my QA harness never passed an effort value. That is why so many reasoning traces are 5K-16K tokens long. A partial retry at a 65,536-token budget on five of the twelve truncated cases got two right, two wrong, and one still ran to the cap; the rest were not rerun.

An earlier version of this README quoted 18/20 = 90.0% from the first 20 questions and mentioned a "vendor 90.91%". Both were wrong. The full set is 83/100 strict (83/88 of finished answers). There is no official Meta GPQA-Diamond result for Muse Glimmer 1.5, and 90.91% belongs to a different model. The first 20 questions ran on the pre-W8 DLL under the 262.5 W profile; the other 80 ran on the release DLL under the 350 W stock profile. The W8 dispatch does not trigger on short prompts, but a rerun of all 100 on one binary and profile is still on my list.

The GSM8K and HumanEval rows are N=40. The comparison numbers for Qwen4, ExLlamaV3 and Cascade-3 in [RESULTS.md](RESULTS.md) come from the first 20 GPQA questions only, so I would not rank models on them.

### W8 attention patch

`patches/glimmer-w8-attn.patch` changes one dispatch in `ggml/src/ggml-cuda/smallops.cu`. When `n_rows % 8 == 0`, `n_batches >= 120` and `ref_groups * n_batches >= 480`, `smallops_attn` uses 8 query rows per block instead of 4. The chunk boundaries and the per-row arithmetic stay the same. Short contexts below roughly 7.7K tokens and the sliding-window layers still use the 4-row kernel because 8-row blocks would leave half the SMs idle there.

Because the per-row order does not change, outputs match the old binary exactly. `results/w8_parity_full.json` keeps both full `choices[0].message` payloads at 648, 31,410 and 119,388 prompt tokens; the canonical JSON hashes are identical and the draft counts match. `results/w8_512k_parity.json` has the same check at 505,540 tokens (`609b0496…`, drafts 56/105).

The speed effect on the 119,388-token prompt with 256 output tokens was a step time of 33,280.0 -> 32,417.3 us (-2.59%) and decode 333.82 -> 343.03 tok/s (+2.76%). An earlier LPROF run gave 33,886.2 -> 32,581.0 us and 359.41 -> 373.95 tok/s. Opposite-order pairs at about 31,409 tokens moved by -0.36% and -1.95% in step time. In the Nsight trace at 32K the long-attention kernel went from 14.774 to 14.095 ms, and the attention total during prefill from 3121.5 to 3049.8 ms.

At 505,540 tokens the paired run predicts 64 tokens and accepts 56 drafts, which is 8 decode steps. Predicted time was 486.341 ms old and 455.365 ms new, or 60.79 vs 56.92 ms per step (-6.37%). I ran old first and new second in fresh processes, so part of that difference may be clocks; the outputs and draft counts matched exactly. The unpaired 520,463-token needle run is a different prompt with different acceptance: 54 accepted drafts, 10 steps, 51.20 ms per step. Its token/s went up mostly because acceptance rose from 21.3% to 40.0%, so do not read it as the same measurement as the paired run.

The patch is open as [NevermindNilas/glimmer-turbo#3](https://github.com/NevermindNilas/glimmer-turbo/pull/3). Rejected experiments are listed in [RESULTS.md](RESULTS.md), including Q4U schedule changes, prefetch and cache hints, a double-buffered pipeline, column splitting, norm fusion and several knob sweeps.

## Install

### Prebuilt binaries

Grab `glimmer-turbo-win-cu131-sm86.zip` from the [latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest). v0.2.2 uses the same binaries as v0.2.0 and v0.2.1 (asset SHA-256 `7757ebea629498a3ff85b49c67dd8ab272b7b208a9345c36b420435ad4e7b24b`, 63,708,402 B). Unzip it in the repo root; it creates `llama.cpp\build\bin\`. Then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -SkipBuild
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080
```

The first command downloads the three Meta GGUF files (about 19.2 GB) and checks their SHA-256, plus the optional Python proxy dependencies. The server wants CUDA Toolkit 12.8 or newer installed (I used 13.1) for `cublas64_*`, `cublasLt64_*` and `cudart64_*`; `start.ps1` copies them beside the executable if they are missing. No NVIDIA runtime DLLs are in the zip.

### Build from source

You need Windows 11 x64, an NVIDIA GPU with 24 GB of VRAM (only the RTX 3090 `sm_86` was tested), CUDA Toolkit 12.8 or newer, Visual Studio 2022 Build Tools with the Desktop C++ workload, Git for Windows (`git`, `curl.exe` and `tar.exe`) and about 23 GB of free disk space. Python 3.10 or newer is needed for the parallel model downloader and the proxy.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`setup.ps1` calls `build.ps1`, which downloads the pinned llama.cpp tarball (`e922afc6eaafefa3aafe1ef5a806643171b46841`), checks the hashes of both patches and the four CUDA files they touch, applies the patches and builds `llama-server`. It then runs `download_models.ps1` and installs `proxy\requirements.txt` into `.venv-proxy`. If the download stops, run `download_models.ps1` again.

### Starting the server

```powershell
# OpenAI-compatible server on 127.0.0.1:8080
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080

# Add the compatibility proxy: 18020 -> 18030
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020

# Two slots sharing one KV pool
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080 -Np 2 -Kvu
```

`start.ps1` takes `-Ctx` (default 524288), `-Np`, `-Kvu`, `-GpuVision`, `-MinFreeMiB` (default 20480), `-ModelDir`, `-BuildDir` and `-SkipGuard`. With `-Np 2 -Kvu` the tree path falls back to plain DFlash-2 drafting; prompt sharing between slots is off for sliding-window models without `--swa-full`, which is the llama.cpp behaviour. The model can be requested as `muse-glimmer-1.5-30b` or the old alias `qwen4-35b-a3b`. There is no API key and the server binds localhost only.

### Compatibility proxy

Some older clients send a top-level `system` string, Anthropic-style tools (`name`, `description`, `input_schema`), `tool_use` and `tool_result` blocks, or `reasoning_effort: "none"` and `enable_thinking: false` for one-token logprob calls. Passing `-ProxyPort` starts `proxy/anthropic_compat_proxy.py`, which rewrites those fields into the OpenAI shape. The template `config/glimmer-compat.jinja` adds a `no_think` branch for direct answers; for that branch the proxy calls `/apply-template` and then `/completion`, so it can return the top-20 token logprobs. That branch always returns one JSON response even if the client asked for streaming. Other routes, including normal streaming, are passed through.

I kept five captured request bodies from a local legacy client and replayed them through the proxy: non-streaming, streaming, tool calls, `include_usage` and a one-token classifier. All five returned HTTP 200. The payloads are private so only the sanitized outcomes are in `results/legacy_fixture_replay.json` and [RESULTS.md](RESULTS.md).

## Problems

- `only N MiB free VRAM; need >= 20480 MiB`: close what else is using the GPU, or lower the context with `scripts\start.ps1 -Ctx 262144`.
- Missing CUDA runtime DLLs: install the CUDA Toolkit or pass `-CudaHome` to `build.ps1`. `start.ps1` looks for the Toolkit in the usual places and copies the three DLLs beside `llama-server.exe`.
- `port N is already in use`: choose another `-Port` or `-ProxyPort`.
- A model file fails its hash check: rerun `scripts\download_models.ps1`; it checks the exact size and SHA-256 against the pinned revision before moving on.
- The first request with an image takes about 12 s: the vision projector runs on the CPU by default. `-GpuVision` is faster but tight at 512K.
- A fresh 512K prompt takes 10-15 minutes: cold prefill at this length is compute-bound and ran at about 587 tok/s on the baseline. Reusing the slot cache or lowering `-Ctx` is much cheaper.
- `scripts/start.ps1` refuses to start when free VRAM is below `-MinFreeMiB` or one of the ports is busy.

## Limits

- Only native Windows 11, one RTX 3090 24 GB (`sm_86`), CUDA 13.1 and MSVC 19.44 were tested. Linux, Ada/Blackwell and multi-GPU setups have not been run here.
- The 262.5 W baseline and 350 W stock test changed power limit, voltage curve, memory clock and fan together. The paired run in [RESULTS.md](RESULTS.md) is one observation, not a clean test of any single setting. The docs do not claim which Afterburner profile is currently loaded.
- Above 512K I only have the 768K fit test. Full-prompt parity, needle retrieval and quality above 512K have not been checked. 1M q8_0 does not fit.
- The GPQA N=100 number mixes two profiles and DLLs as described above, and the 12 remaining truncations are counted wrong. The other models' GPQA results are N=20 only.
- The upstream adaptive tree is kept. On a 170K-token agentic prompt, five seeds times six cached turns gave 123.53 tok/s for the default tree and 116.45 for a forced 8-node tree; the default won 3 of 5 seeds, paired t was about 0.79, and trajectories differ at T=1.0. I have not run multi-seed tests of `--spec-draft-n-max` or the intermediate tree sizes.
- Only the W8 dispatch has been kept in the build. The other kernel ideas tried so far are documented with their numbers in [RESULTS.md](RESULTS.md); occupancy-2 or W=16 attention, mask-free attention, Q4_1 global KV and W4A8 are untested prototypes, not part of this repo.
- glimmer-turbo and this repo are new (upstream was created December 19, 2026). The tests and 512K runs are real, but long-term stability is unknown and the upstream launchers should stay available.
- On the same machine, Qwen4-35B-A3B on Seppia v0.7.0 was 1.7-2.7x faster on short effort-high prompts and 5.9x/7.1x faster at cold prefill for ~33K/~130K tokens. glimmer-turbo was 1.38x/1.15x faster at depth decode for 32K/126K. External figures (Artificial Analysis v5.1 index 31 vs 24; Meta's launch table lists 66.2K vs 205.1K output tokens per task) were not reproduced here.
- `bench/eval_suite.py` runs generated Python for HumanEval without a sandbox. Do that in a throwaway environment. Do not expose the server or proxy to an untrusted network; neither has authentication.

## Files

- `patches/glimmer-turbo.patch`: upstream patch (SHA-256 `8c469cf8…db43`) against llama.cpp `e922afc6`.
- `patches/glimmer-w8-attn.patch`: the W8 attention change (SHA-256 `01fa09db…9ead`).
- `scripts/`: `setup.ps1`, `build.ps1`, `download_models.ps1`, `start.ps1` and the parallel downloader.
- `config/glimmer-compat.jinja`, `proxy/anthropic_compat_proxy.py`: template and compatibility proxy.
- `bench/`: the probes I used for long context, needle, concurrency, agentic loops, the quality tests and the roofline script. See [bench/README.md](bench/README.md).
- `results/`: sanitized JSON files and `MANIFEST.json` with every file's size and SHA-256 (99 files).
- `RESULTS.md`: full tables, the profile comparison, negative experiments, open gaps and corrections.
- `tests/`: proxy tests plus checks that every JSON parses and every manifest hash matches. CI runs these eight Python tests on `windows-latest`; it does not build CUDA or run a GPU test.

Run the tests with `python -m unittest discover -s tests -v` after installing `proxy\requirements.txt` (or use `.venv-proxy\Scripts\python.exe`).

## License

The original code here is MIT. Upstream glimmer-turbo and llama.cpp are MIT; the Meta-derived chat template is Apache-2.0. See `NOTICE.md`, `CITATION.cff` and the license files. Model weights are not included; `download_models.ps1` fetches them from `meta-models/Muse-Glimmer-1.5-30B-GGUF` revision `916bf4e6737f6e99751310a7d4c569f21da516aa` and verifies the target (15,686,273,440 B), drafter (1,883,980,192 B) and vision projector (1,664,293,760 B). This project is not affiliated with Meta or with llama.cpp.
