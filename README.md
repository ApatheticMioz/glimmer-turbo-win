# glimmer-turbo-win

**Native Windows 11 build, launchers, mixed-protocol compatibility proxy, and benchmarks for
[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo)** - Muse Glimmer 1.5 30B
INT4 chat on a single 24 GB RTX 3090 without WSL or Linux ports.

Upstream `glimmer-turbo` is MIT-licensed and Linux-only/untested on Windows. This repo pins its exact
llama.cpp commit (`e922afc6`) and patch, builds it with MSVC 19.44 + CUDA 13.1 on Windows 11, supplies
PowerShell setup/launch scripts, and adds an optional proxy for legacy clients that mix OpenAI and
Anthropic request shapes. The official Meta INT4 GGUF files are downloaded at setup time with SHA-256
verification (not redistributed).

## Measured results (RTX 3090 24 GB, Ryzen 7 7700, 32 GB RAM, Windows 11)

Baseline runs used a custom MSI Afterburner profile: 75% power limit (**262.5 W**), undervolt/V-F
curve, +250 MHz memory offset and fan curve; a paired stock 350 W profile comparison is in `RESULTS.md`.

Tested configuration: **ctx 524,288**, `q8_0` K/V, `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`,
`LLAMA_ARG_BATCH=1536`, `--spec-draft-n-max 15`, author-recommended sampling
**temperature 1.0 / top_p 0.95 / top_k 64 / min_p 0** (template default reasoning effort xhigh unless
noted). Baseline runs kept the GPU at a **262.5 W** custom profile (75% power limit, undervolt/V-F
curve, +250 MHz memory offset, fan curve); a paired **stock 350 W** profile run is reported in
`RESULTS.md` (+8.4% cold prefill, -3.4% to -3.8% decode, 326 W vs 247 W). Community references at
365-420 W and memory OC are not directly comparable. Idle GPU memory: **20,836-21,096 MiB used
(~20.4-20.6 GiB), ~3.4 GiB free** including the Windows desktop; no OOM across 512K-context runs.

Metric convention: short-prompt decode ranges are **wall-derived** (`completion_tokens / wall_s`)
unless marked *(server)*; long-context decode/prefill are llama.cpp server timings
(`predicted_per_second` / `prompt_per_second`). See `RESULTS.md` and `results/` for all raw numbers.

The throughput table below is the **v0.1.0 baseline** (before the accepted bit-identical W8 patch); updated W8, real agentic and profile-pair numbers are in `RESULTS.md`.

| Workload (production sampling) | Decode | Prefill / notes |
|---|---:|---|
| Explanation prompt, 512 tokens, 3 runs warm | **142-152 wall (147-155 server)** initial; **145-175 wall (156-178 server)** final `min_p=0` | - |
| Code prompt, low / high / xhigh effort (400 tok) | **198-199 / 140-150 / 154** wall tok/s | - |
| Prose prompt, low / high / xhigh effort (400 tok) | **122-126 / 110-121 / 125-139** wall tok/s | - |
| Math prompt, low / high / xhigh effort (400 tok) | **156-167 / 190-214 / 189-206** wall tok/s | - |
| Coherent document, ~32K prompt | **386** tok/s (server) | 1,240 tok/s (server) |
| Coherent document, ~126K prompt | **260** tok/s (server) | 962 tok/s (server) |
| Cold needle, **512,997-token prompt** (secret at 50% depth) | **73.2** tok/s (server) | **587.5** tok/s (server), 874.9 s wall; secret surfaced verbatim in reasoning trace, output hit max_tokens=64 (content empty) |
| Shared pool (`-Np 2 -Kvu`): 290,971-token prompt + short request | **88.1** tok/s (server) long; short wall 14.95 s | **825.6** tok/s (server) long prefill |
| Vision (CPU-offloaded INT4 `mmproj`) | 6/6 semantic checks | 11.9 s wall total (image encode on CPU) |
| Vision (GPU `mmproj`, optional) | 6/6 semantic checks | 1.13 s wall, but too little VRAM headroom at 512K (not recommended) |

Quality (real harnesses, strict visible-content grading, production sampling):
- **GPQA-Diamond: 18/20 = 90.0% strict** (xhigh; base max_tokens 8192: 15/20 with 5 truncated;
  uniform 16384-token retries resolved 3 of the 5 truncated cases, two still truncated and counted
  fail; all 18 completed answers were correct; vendor reference 90.91% on 198).
- **GSM8K: 39/40 = 97.5%** (low effort; 0 truncations; vendor claim 98-100%).
- **HumanEval: 40/40 = 100%** (low effort, live tests after fixing a harness extraction bug; vendor
  greedy/low claim 97.5%).
- Tool call + tool-result round-trip test passed. Five captured legacy mixed-client fixtures replayed
  5/5 HTTP 200 locally: `raw_001` returned content `AD` with 20 top-logprobs (`AD -0.008`,
  `OVER -6.543`); streaming and tool-call streams passed. Private fixture payloads are not
  redistributed; sanitized outcomes are in `results/legacy_fixture_replay.json` and the replay tool is
  `bench/legacy_compat_replay.py --fixtures DIR`.
- 512,997-token needle: the secret appeared verbatim in the reasoning trace, but the 64-token budget
  was exhausted before final content (reported as reasoning-trace retrieval, not final-answer recall).

See `RESULTS.md` and `results/` for raw JSON evidence.

**v0.2.0 accepted long-context optimization (bit-identical):** `patches/glimmer-w8-attn.patch`
(SHA-256 `01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead`) dispatches
`smallops_attn<8>` when the context is long enough to fill the original 160-block schedule
(`n_rows % 8 == 0`, `n_batches >= 120`, `ref_groups*n_batches >= 480`), halving duplicated K/V cache
loads, copies and shared-tile unpack per output row while keeping the original W=4 chunk boundaries
and per-row arithmetic (bit-identical outputs; short and SWA regimes keep W=4). On the same
~119,387-token prompt / 256 output tokens, LPROF server step time fell **33,886 -> 32,581 us
(-3.85%)**, server decode rose **359.41 -> 373.95 tok/s (+4.05%)**; on ~31,409-token prompts / 512
output tokens, opposite-order paired runs improved **decode TPS +0.36% / +2.01%** (step time -0.36% / -1.95%). Retained full-message parity
(`results/w8_parity_full.json`; full old/new `choices[0].message` payloads stored) shows identical
canonical message JSON SHA-256 and draft counts at 648-token/512-out (`022d303a...`), 31,410-token/512-out
(`6701ce72...`) and 119,388-token/256-out (`24e7cab4...`); the latter rerun measured step
**33,280.0 -> 32,417.3 us (-2.59%)** and decode **333.82 -> 343.03 tok/s (+2.76%)**. Nsight at ~32K:
global long-attention kernel 14.774 -> 14.095 ms (-4.6%), prefill attention -2.30%. Full evidence
`results/w8_attn_attempt.json`, `results/w8_attn_nsys.json`, `results/w8_parity_full.json`,
`results/w8_512k_parity.json`. 512K W8 rebenchmark (`results/w8_512k_needle.json`, unpaired 520,463-token prompt/64 out): wall
837.58 s, prefill **622.37 tok/s** (old ref 587.33), decode **123.04 tok/s** at 40.0% acceptance
(54/135, mean len 7.00) vs old 73.24 at 21.3% (48/225, len 4.20); estimated per-step ~56.0 vs
~56.5 ms despite +1.5% longer prompt, so decode TPS rise is mostly acceptance and no large 512K
per-step gain is claimed; needle was not surfaced in the first 64 reasoning tokens.

**Tradeoffs vs Qwen4-35B-A3B** (also measured
locally on the same rig; raw JSONs in `results/comparison_*`): Qwen4 is **1.7-2.7x faster on
identical short effort-high prompts** (400-token wall time) and **5.9x at ~33K / 7.1x at ~126-130K
cold prefill**, while Glimmer has the higher external
[Artificial Analysis v5.1 index](https://artificialanalysis.ai/articles/meta-muse-glimmer-1-5) (31 vs
24), emits ~68% fewer output tokens per task on the
[Meta/AA v5.0.2 table](https://research.meta.ai/blog/muse-glimmer-1-5) (66.2K vs 205.1K), and
glimmer-turbo is 1.38x/1.15x faster at 32K/126K depth decode (server timing). Both stacks scored
strict GPQA 18/20, GSM8K 39/40, HumanEval 40/40 locally. External/vendor benchmark figures are
self-reported or third-party and not locally reproduced.

Enable `-Np 2 -Kvu` if you need a shared KV pool with concurrent requests (the adaptive-tree fast
path is single-request; `-Np 2` falls back to plain DFlash-2 drafting and is ~20% slower for single
streams). One RTX 3090 / 24 GB card is the tested target hardware. Vision on CPU is slower but leaves
~3.4 GiB VRAM free. The server has no API key and binds localhost only - do not expose it.

## Requirements

- Windows 10/11 x64, an NVIDIA GPU with **>= 24 GB VRAM** (upstream targets SM80+; only RTX 3090
  `sm_86` + CUDA 13.1 was built and tested here).
- **CUDA Toolkit 12.8+** (tested 13.1) - default install path is detected.
- **Visual Studio 2022 Build Tools** with the *Desktop development with C++* workload (MSVC 19.44 tested).
- `git`, `curl.exe`, `tar.exe` (Git for Windows + stock Windows 11 tools). Python 3.10+ is optional
  for the parallel model downloader and the compatibility proxy.
- ~23 GB free disk for models (~19.2 GB weights) + ~2 GB for build artifacts.

## Quick start

**Prebuilt binary (optional):** download `glimmer-turbo-win-cu131-sm86.zip` from the
[latest release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/latest) (v0.2.1, SHA-256
`7757ebea629498a3ff85b49c67dd8ab272b7b208a9345c36b420435ad4e7b24b`; contains the exact v0.2.x W8
binaries used for the W8 parity/timing, real-agentic, profile and 768K measurements below and in
`RESULTS.md`, with the accepted long-context W=8 attention patch applied; per-file hashes in
`README-release.txt`. Earlier v0.1.0 baseline throughput/quality/comparison tables in `RESULTS.md`
were recorded on the pre-W8 v0.1.0 DLL; later post-release evidence/documentation commits are on
`main` and do not change the binary asset), extract it into this repo's root
(creates `llama.cpp\build\bin\`), then skip `build.ps1` (`scripts/setup.ps1 -SkipBuild`). You still
need the CUDA Toolkit installed; `start.ps1` copies its runtime DLLs beside the binary.

```powershell
# 1. Build llama.cpp with the pinned glimmer-turbo patch + download/verify Meta INT4 files (~19.2 GB)
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

# 2. Start OpenAI-compatible server on http://127.0.0.1:8080/v1
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080

# 3. Optional: mixed OpenAI/Anthropic compatibility proxy on 18020 -> upstream 18030
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020
```

`setup.ps1` options: `-SkipBuild`, `-SkipModels`, `-SkipProxyDeps`, `-Jobs N`, `-Arch 86`,
`-CudaHome <path>`, `-Threads N`. `start.ps1` options: `-Ctx 524288`, `-Np 1`, `-Kvu`, `-GpuVision`,
`-Port`, `-ProxyPort`, `-MinFreeMiB 20480`, `-ModelDir`, `-BuildDir`, `-SkipGuard`.
`start.ps1` uses `.venv-proxy\Scripts\python.exe` when present. Unit tests for the proxy:
`.\.venv-proxy\Scripts\python.exe -m unittest discover -s tests -v`.

### Mixed OpenAI/Anthropic compatibility endpoint

The upstream server speaks OpenAI chat completions natively. Some legacy clients send mixed request
shapes: a top-level `system` string, Anthropic-style tools (`name`/`description`/`input_schema`),
Anthropic `tool_use`/`tool_result` content blocks, and a `reasoning_effort: "none"` /
`enable_thinking: false` one-token logprob classifier request. The optional proxy on port 18020
(upstream 18030) translates those shapes; `config/glimmer-compat.jinja` adds a `no_think` direct-answer
generation prefill, and the proxy routes such requests through `/apply-template` + `/completion` to
preserve top-20 token logprobs (llama.cpp's chat parser otherwise expects a model-emitted header).

The server exposes the alias `qwen4-35b-a3b` alongside `muse-glimmer-1.5-30b` as a legacy drop-in
model name. Five captured legacy request fixtures (non-stream/stream, tool calls, `include_usage`,
logprob classifier) were replayed 5/5 HTTP 200 through the proxy; sanitized outcomes are in
`RESULTS.md` and `results/legacy_fixture_replay.json` (the private fixture payloads are not shipped).

### Concurrency / shared KV pool

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080 -Np 2 -Kvu
```

`-Np 1` (default) gives maximum single-stream speed and owns the full 524,288-token KV pool.
With `-Np 2 -Kvu` llama.cpp's unified KV cache is shared across slots: a 290,971-token request and
a short request ran concurrently (shared VRAM stayed ~21.2 GiB), long decode 88.1 tok/s (server),
short request completed in ~15 s wall (degraded while the long prefill occupied the GPU); long
prefill 825.6 tok/s (server). Prompt sharing across slots is disabled for sliding-window hybrid
models without `--swa-full`, matching upstream llama.cpp. The glimmer-turbo fast tree path is
single-request; `-Np 2` uses standard DFlash-2 drafting (~113-125 tok/s single stream wall).

## Manual build / files

- `patches/glimmer-turbo.patch` - upstream patch (SHA-256 `8c469cf8...db43`), applied to llama.cpp
  commit `e922afc6eaafefa3aafe1ef5a806643171b46841` (tarball SHA-256 `f49fc1fd...ea89`);
  `scripts/build.ps1` then verifies and applies `patches/glimmer-w8-attn.patch` (SHA-256
  `01fa09db...9ead`, accepted long-context W=8 attention optimization).
- `scripts/build.ps1` - extracts pinned source, applies patch, builds `llama-server` with CUDA/Ninja,
  copies CUDA runtime DLLs beside the executable. Output: `llama.cpp\build\bin\llama-server.exe`.
- `scripts/download_models.ps1` + `scripts/fetch_file.py` - parallel ranged download + SHA-256 check of
  `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`,
  `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` from `meta-models/Muse-Glimmer-1.5-30B-GGUF` revision
  `916bf4e6737f6e99751310a7d4c569f21da516aa`.
- `config/glimmer-compat.jinja` - Muse Glimmer template plus `no_think` direct-answer branch
  (Apache-2.0, see `LICENSE.apache-2.0`).
- `proxy/anthropic_compat_proxy.py` - FastAPI/aiohttp compatibility proxy.
- `LICENSE` - MIT for this repo's original code; `LICENSE.llama.cpp` and
  `LICENSE.upstream-glimmer-turbo` for upstream components; `LICENSE.apache-2.0` for the
  Meta-derived Muse Glimmer chat template (`config/glimmer-compat.jinja`, provenance in `NOTICE.md`).
- `CITATION.cff` / `SECURITY.md` - citation metadata and security/exposure guidance.
- `scripts/build.ps1` verifies the SHA-256 of both patches and the four pinned patched CUDA files
  (`smallops.cu`, `smallops-fattn.cuh`, `u4.cu`, `u4-kernels.cuh`) before compiling.
- `bench/` - production-sampling benchmarks: `serve_bench.py` (long-context prefill/decode, needle,
  asymmetric concurrency), `agentic_loop.py` (cached multi-turn tool loop with optional user-supplied
  transcript), `eval_suite.py` (GPQA/GSM8K/HumanEval; **executes model-generated Python unsandboxed
  - run only in an isolated environment**), `effort_bench.py`, `vision_probe.py`, `tool_probe.py`,
  `legacy_compat_replay.py`, `roofline.py`.

**Real agentic-serving workload note (2026-12-20):** local workstation telemetry (25,447
dispatch rows) shows median prompts ~33K-153K tokens, 97-99% prompt-cache hits, short tool-driven
completions (median ~76-489 tokens; `bash` ~86% of tool calls, then `read_file`/`edit_file`/
`write_file`), and ~12% edit/write turns. On a 170,344-token real session-transcript prompt plus a
10-tool schema, an adaptive default tree (`SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, mostly
16 verified rows) faced a forced 8-node tree with `--spec-draft-n-max 15` held fixed for both, over
5 seeds x 6 cached agentic turns: mean decode **123.5 tok/s** (4.85 tokens/step, 39.26 ms/step) vs
**116.5 tok/s** (3.76 tokens/step, 32.29 ms/step). This is **directional, not statistically
significant**: default wins 3/5 seeds, mean paired diff +7.1 tok/s, SD 20.2, paired t≈0.79, because
T=1.0 trajectories diverge across tree shapes. `--spec-draft-n-max 15` was retained from the
upstream launcher plus single-run pilots (the single-run 170K sweep gave 151.8 tok/s for 15 vs
120-133 for 6-10, but is trajectory-sensitive); multi-seed n-max/intermediate-tree validation is
still listed as an open gap. Evidence: `results/agentic_multiturn_seeds_tree.json`,
`results/agentic_tree_context_sweep.json`, `results/agentic_multiturn_draft_sweep.json`.
Baseline measurements used a custom MSI Afterburner profile (75% power limit = **262.5 W**, custom
undervolt/V-F curve, **+250 MHz memory offset** = 9751 vs stock 9501 MHz under load, fan curve). A
single sequential paired stock-profile run (350 W, zero offsets; same trajectory) is in
`RESULTS.md`: stock gave +8.4% on cold 35.7K prefill (1393 vs 1285 tok/s) but -3.4%/-3.8% on
cold/cached decode (143.5 vs 148.6; 224.7 vs 233.6 tok/s) at 326 W vs 247 W. Four factors changed
together (power limit, V/F curve, memory offset, fan), so this is a profile-bundle observation, not
proof that the memory offset alone caused the decode delta; interleaved repeats and a 350 W+memory-
offset composite are untested. For cache-heavy turns the custom bundle is faster/cooler in this
pair; for cold-session prefill stock wins.

## Scope, parity and known limitations (updated 2026-12-20)

- **Platform scope:** tested only on native Windows 11, RTX 3090 24 GB (sm_86), CUDA 13.1, MSVC 19.44;
  no Linux/WSL parity, Blackwell/Ada or newer GPU claims. Benchmarks span a paired MSI Afterburner
  stock 350 W run and a custom 262.5 W power-limited/undervolted/+250 MHz memory-offset profile
  (`RESULTS.md`); GPU profile changes absolute speeds.
- **Context ceiling:** 524,288 tokens is the validated default with q8_0 KV (~3.45 GiB) +
  CPU-offloaded vision (~20.8-21.1 GiB used depending on desktop/profile, ~3.1-3.4 GiB free).
  A `-c 786432` (768K) fit probe (`results/ctx_probe_768k.json`) loaded in 17.7 s with 23,206 MiB
  used / 1,370 MiB free at idle and completed a 16-token response at 23,324 MiB / 999 MiB free; it
  is not the default because >512K full-prompt validation and safe headroom with the Windows
  desktop/vision use are lacking. 1M q8_0 KV does not fit 24 GB. Separate
  SWA/global KV types or q4_1 global KV could reduce VRAM/traffic but change numerics and require a
  new accuracy audit (llama.cpp PR #35154).
- **W8 attention:** the accepted `patches/glimmer-w8-attn.patch` changes only query-row grouping in
  `smallops_attn`; retained full-message parity is in `results/w8_parity_full.json` (648, 31,410 and
  119,388 prompt-token cases). 512K paired full-message parity is retained in
  `results/w8_512k_parity.json` (same 505,540-token prompt, identical message SHA-256 and draft counts
  56/105; sequential old->new run showed prefill 522.71->592.22 tok/s and decode 129.54->138.35 tok/s,
  with order/clock caveat).
- **Q4U residual:** small-grid Q4U kernels remain ~15% below the swiglu kernel bandwidth (block-count
  imbalance/overhead); tested safe schedule, prefetch, cache-operator, pipeline, column-split, and
  fusion attempts are documented with negative results in `RESULTS.md`.
- **DFlash-2 / speculative:** upstream reports long-context DFlash-2 acceptance sensitivity on this
  model (llama.cpp issue #35260); separate logit-scaling findings in ExLlamaV3 PR #803 were checked by
  the native glimmer-turbo path (the retained 119K/512K acceptance runs are recorded). Alternate tree
  selectors/confidence heads remain research, not deployed.
- **Related community work (external, not locally reproduced):** `danbunnell/muse-glimmer-1.5-rtx3090`
  (ExLlamaV3/Linux, different 4.0bpw EXL3 quantization, claims 512K/1M and different speeds),
  `bgeneto/muse-glimmer-3090` (Linux/WSL2 Docker concurrency), `lifeidle/muse-glimmer-1.5-30b-benchmarks`
  (cross-hardware matrix; secondary, some 2-GPU rows mislabelled), `lulakien/muse-glimmer-1.5-30b-rtx3090`
  (vLLM/Linux, 196K max on one 3090, 1M only on two GPUs), Qwen4-35B-A3B Seppia v0.8.1 Windows builds
  (BUSL-1.1; vendor self-reported v0.8.1 claims include 512K seal2 decode ~329 tok/s at 224K depth,
  prefill ~7,362 tok/s, and 262K int8 decode ~386 tok/s; not locally reproduced), and llama.cpp PRs
  #35154/#35113 (separate SWA/global
  KV types), #31802 (draft fused-q8 KV FA, not the smallops path), #35191/#35283 (Glimmer parser/tool
  fixes), issue #35260 (stock WSL2 DFlash-2 long-context acceptance cliff), issue #35250 (Muse Glimmer
  broken tool-call parse with upstream parser; our pinned template/proxy passed local tool loops). Quantization, platform,
  context, sampling, power/OC and task mix differ; compare raw configs, not headline tok/s. No other
  native-Windows single-3090 >500K Glimmer package with reproducible raw logs was found. Our unique
  claims are native Windows build/release, verified hashes, bit-identical W8 patch with retained
  parity, strict visible-content quality suite, mixed-protocol compatibility proxy, and honest
  negative evidence.

## Resource tracking (RAM / SSD / VRAM)

- **GPU VRAM:** 512K canonical idle/load ~20,836-21,134 MiB used of 24,576 MiB (desktop variation
  and profile-dependent clocks), ~3.1-3.4 GiB free; concurrency `-Np 2 -Kvu` snapshot 21,182 MiB
  used / 3,141 MiB free (`results/snapshot_concurrency.json`); 768K fit probe 23,206 MiB idle /
  23,324 MiB after short response (`results/ctx_probe_768k.json`).
- **System RAM:** 31.1 GiB visible; live concurrency snapshots showed only **1.87 GiB free**
  (`results/snapshot_concurrency.json`) and **1.56 GiB free** with the proxy/serve loaded
  (`results/snapshot_proxy_live.json`). `llama-server` working set was 19,321-19,759 MiB plus
  Python proxy ~60 MiB. Full RAM tracking was not instrumented for every benchmark.
- **SSD:** model weights ~19.2 GB + build artifacts ~2 GB; D: free was 355.39 GiB at both snapshots
  and ~353.8 GiB after all 2026-12-20 sweeps/testing. Transient slot-cache file for the 170,344-token
  slot was 1,551,217,656 B (~1.44 GiB) and was deleted after tests; other per-context slot files
  (0.6-0.99 GB each) were also deleted. No persistent large benchmark artifacts or pagefile-delta
  measurements were retained. Do not increase context/vision GPU offload without accounting for the
  ~3.1-3.4 GiB free VRAM and ~1.6-1.9 GiB free RAM observed under concurrency.

## Security / provenance

- The pinned upstream patch was audited (changes only llama.cpp C++/CUDA/common parser files; no
  network/exec/download code). Official Meta GGUF SHA-256 digests are verified on download against
  both pinned hashes and the upstream `versions.env` values.
- Model weights are Apache-2.0 / Meta usage policy; llama.cpp and glimmer-turbo are MIT. See
  `NOTICE.md` and license files. No weights or NVIDIA CUDA DLLs are redistributed in this repository.

## Hardware / roofline notes

At 262.5 W with the custom +250 MHz memory offset (9751 MHz), dense EXL3 plain-decode HBM floor is
**18.99 ms/token** (`17.78 GB / 936.2 GB/s` ->
52.65 tok/s theoretical no-speculation bound; the 936.2 GB/s figure uses the custom profile's
9751 MHz memory clock; stock 350 W measured 9501 MHz -> nominal 912.1 GB/s and 52.65 becomes 51.2;
the 843.6 GB/s "practical" input is borrowed from upstream llama.cpp testing, not locally measured).
A stock speculating ExLlama baseline measured **53-62
wall tok/s (56-64 server)**; the full sm86/Tree-16 build measured **66-128 wall tok/s** on 400-token
effort prompts (79-82 wall on the 512-token explain bench). glimmer-turbo packs Meta INT4 Q4_K's
repeated per-256-block scales into 133 bytes (from 144) and uses INT4 tensor-core kernels. Exact GGUF
packed tensors (file padding excluded): target **14.530 GB** + draft **1.760 GB** = 16.290 GB stored.
Actual per-step traffic is **>=15.683 GB** (u4 15.458 GB incl. partial output-head selector re-read
of 12/26 units + draft k/v re-read; BF16 conv/selector_hidden 0.225 GB; token_embd is `GET_ROWS`-only;
predecessor/successor 0.207 GB are row-indexed only) -> nominal 936.2 GB/s floor 16.75 ms, practical
843.6 GB/s floor 18.59 ms. Built-in LPROF + Nsight Systems profiling (`results/profiling.json`) gave
mean GPU busy **22.970 ms/step** = listed CUDA-graph chunks 22.9095 (target 19.983, draft 2.710,
inject 0.217) + **0.0608 ms non-graph top-k kernels**, on one 384-token request (95 steps, context
170->554; GPU time rises ~21.8->23.3 ms as attention grows). u4_mul_mat **19.742 ms** reads 15.458 GB
-> **783 GB/s = 92.8% of practical 843.6 GB/s / 83.6% nominal**; fused ffn gate+up 844 GB/s and output
head 833 GB/s are at practical peak, while small-grid ffn_down+wo (719) and QKV+gate (721) leave
~1.4 ms; BF16 0.346 ms / 0.225 GB = 651 GB/s; other non-weight GPU kernels 2.883 ms (attention/QKV/
combine ~1.007, norms 0.544, quantize 0.345, fused norm+add+quantize 0.363, draft ~0.70, top-k 0.061).
LPROF wall step **23.358 ms** includes ~0.388 ms host gap. Realistic floor under unchanged kernels =
practical-weight 18.590 + non-weight GPU 2.883 + host 0.388 = **21.860 ms** (unrounded 21.8605) (~187 tok/s at 4.09 emitted
tokens/step), so measured is **+1.50 ms (+6.4%)**. Tested safe levers all matched or lost to defaults
(not proof of global optimality): U4_PREFETCH 0-8192 KiB, CUDA_GRAPH_CHUNK_SIZE 0-4096, 8 alternative
non-swiglu Q4U block/warp/clamp configs (exploratory, non-interleaved, temporary dispatch reverted),
`LLAMA_ARG_UBATCH` 512-2048 (512 best 32K prefill 1479.7 vs 1399.6 tok/s), U4_BITS=16 (~3% slower).
Later knob sweep (`results/knob_sweep.json`) also tested `SMALLOPS_TOPK=0` (+0.22% noise),
`U4_FUSION=0` (+10.15%), `DRAFTOPT=0` (+5.20%), `SMALLOPS=0` (+5.07%), `LOOPOPT=0` (+0.84%), and
`LLAMA_Q4U=0` (+54.39%) - all slower or neutral; defaults retained. `SPEC_TREE_MODEL` has no
alternate tree-model artifact, and bit subsets of fusion flags remain untested. Closing the ~6.4%
residual needs new small-grid Q4U scheduling or small-op fusion, not tested configuration. A follow-up **shape-specific Q4U schedule** (`nt=1,nw=3,nv=2` for
non-swiglu `nu=16` wo and `nu=78` ffn_down) cut the isolated wo+ffn kernel group by **0.18-0.24 ms
(2.6-3.7%)** in archived nsys sweeps but was **+0.72% slower end-to-end** over 8
alternating sustained server runs (24106→24279 us/step; 2048-token probe +0.75%, n=2 clock sampling,
causality unproven), so it was rejected and source/DLL restored byte-exact to upstream/release.
Acceptance knobs `SPEC_TREE_FIT=0` / `SPEC_TREE_SFX=0` lowered acceptance 20.8%→18.6%/19.5%; TPS means
were also lower (173.6→159.5/163.9) but n=6 is noisy (directional only); `p_min`/`n_min` are unused by
the tree builder path. `bench/roofline.py` reproduces the math;
`results/profiling.json` holds the full breakdown, and `results/u4_sched_attempt.json` the rejected
kernel/schedule experiments. A follow-up **small-kernel norm fusion** (fusing residual
`norm+add+norm+quantize` for the Q4U path) cut kernels/step 758→659 (-13.1%) and non-weight GPU 2.883→2.670 ms (-0.213 ms),
but total GPU busy only 22.970→22.876 ms and 16 balanced sustained server runs were wall-neutral
(23962.5→23946.1 µs, -0.068%, TPS 170.6→168.8) with logit differences up to 0.0065; rejected and
source/DLL restored byte-exact (`results/norm_fusion_attempt.json`). A warmup-balanced recheck
confirmed norm fusion neutral (-0.08%). A follow-up **L2::256B u4 weight-load cache hint** looked
faster in one nsys capture but was **+0.59% slower** in warmed 8-run sustained A/B (24195→24339 µs);
rejected and source/DLL restored (`results/l2prefetch_attempt.json`).

Tuning pilots (single-run T=1.0, ~+/-10% variance): adaptive N=32 `grow 0.01/0.5/0.8` beat fixed
16/24/32 and early-stop variants overall; `LLAMA_ARG_BATCH` 1536-4096 gave identical 32K prefill
(~1,453-1,463 tok/s); `--spec-draft-n-max` 4/6/8/10/12/15 was **inconclusive** (no setting won all
four workloads; n=6 beat 15 on 3/4, n=10's 255 tok/s code outlier had 34% acceptance), so 15 is kept
for parity with the upstream launcher (the binary's own `--help` default is 3). Other patch env
knobs are default-on fusions or upstream-tuned; no remaining config lever was found. Tests:
run with `.venv-proxy\Scripts\python.exe -m unittest discover -s tests -v` or install
`proxy/requirements.txt`; in a bare environment without `aiohttp`, `test_compat` import fails while
`tests/test_repo.py` (4 tests) still runs.
