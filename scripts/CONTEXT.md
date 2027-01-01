# scripts/ contract

Build, model-download, and launch entry points, plus the hygiene checker.
Commands below use relative paths from the repository root.

## Windows

- `scripts/setup.ps1` — one-command setup: `build.ps1` then
  `download_models.ps1`; `-SkipBuild` uses prebuilt release binaries.
- `scripts/build.ps1` - fetches pinned `llama.cpp`
  (`e922afc6eaafefa3aafe1ef5a806643171b46841`), verifies the tarball and
  all 18 patch SHA-256s, applies [../patches/CONTEXT.md](../patches/CONTEXT.md),
  and builds with `-DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DLLAMA_OPENSSL=OFF`
  (uses `ccache` via CMake compiler launchers when it is on `PATH`).
- `scripts/verify_release_assets.py` - stdlib PE import checker used by the
  release workflow to ensure split slim/runtime archives carry every non-system
  DLL dependency before publishing.
- `scripts/download_models.ps1` — fetches and SHA-256-verifies the target
  model, DFlash-2 drafter, and INT4 vision projector.
- `scripts/start.ps1` — launches `llama-server` by mode (see below).

## Linux (experimental)

- `scripts/build.sh`, `scripts/download_models.sh`, `scripts/start.sh` —
  same pinned commit, patch order, and file hashes as the Windows scripts.
  Shell scripts are LF-only, start with `#!/usr/bin/env bash`, and use
  `set -euo pipefail`. CI validates syntax and patch application; a full
  Linux CUDA compile is not part of the test suite.

## Launch presets

Modes for both `start` scripts: `1m` (default), `2m`, `512k`, `batch64`,
`batch128`, `1m-q8k`. Existing environment variables override launcher
defaults. Sampling defaults: `temperature 1.0`, `top_p 0.95`,
`top_k 64`, `min_p 0.0`. Profile details live in
[../README.md](../README.md).

## Public environment variables

Values below are taken verbatim from `patches/*.patch` and
`scripts/start.{ps1,sh}`. Launcher presets override binary defaults only
when the caller leaves the variable unset.

| Env var | Binary default | Launcher override (`start.{ps1,sh}`) | Purpose |
|---|---|---|---|
| `GLIMMER_SPEC_DYNAMIC_KB` | `1` (unset/empty enabled) | unset | Dynamic K(B) speculative budget; `0`/`false` disables. |
| `GLIMMER_SPEC_ADAPT_DFLASH` | off (requires `"1"`) | unset | Per-request DFlash-2 cost-vs-paused ladder (`FULL`..`PAUSED`..`PROBE`). |
| `GLIMMER_SPEC_ADAPT_K` | off (`2..4`) | unset | Uniform-K batch rule for multi-slot batches (deferred when `DFLASH` pair owns B=2). |
| `GLIMMER_SPEC_ADAPT_TRACE` | off (requires `"1"`) | unset | Emit speculative adaptation trace logs. |
| `GLIMMER_SPEC_SFX_MAX` | `32768` | unset | Longest prompt, in tokens, that uses the V5 suffix drafter (cached on first read at startup). |
| `GLIMMER_SPEC_SFX_WIDE_MAX` | `32768` | unset | Longest prompt, in tokens, that may draft 31 tokens instead of 15 (clamped `<= GLIMMER_SPEC_SFX_MAX`; cached on first read at startup). |
| `GLIMMER_HIDRAFT` | `auto` (on for eligible DFlash-2 >= 4K) | `1` (draft) / `0` (`batch128`) | Host-backed HiDraft KV staging (`0` disables). |
| `GLIMMER_HIDRAFT_HOST_MB` | `12288` (reserves 6 GiB RAM) | `2048` (`1m`/`512k`/`batch64`/`1m-q8k`), `1024` (`2m`), `0` (`batch128`) | HiDraft pinned host budget in MiB, or `auto`. |
| `GLIMMER_HIDRAFT_REFRESH_TOKS` | `64` | unset | Minimum new tokens before HiDraft re-scores far blocks. |
| `GLIMMER_HIDRAFT_SCORE_LAYER` | auto (non-SWA layer) | unset | Override layer index used for HiDraft block scoring. |
| `GLIMMER_PINNED_CACHE_MB` | `4096` (`<=0` disables) | `2048` (most modes), `1024` (`2m`) | Pinned host prompt-cache budget in MiB. |
| `GLIMMER_Q8_ATTN` | `auto` (on when K is `q4_1`) | `1` | Q8 quantized attention kernel (`0` disables). |
| `GLIMMER_Q8_SWA_PREFILL` | `1` | `1` | Q8 SWA prefill path for `n_rows >= 256`. |
| `GLIMMER_Q8_W16` | `1` | unset | Wide 16-row Q8 attention kernel (`0` disables). |
| `GLIMMER_MASK_FREE` | `1` | `1` | Mask-free causal attention (`0` disables). |
| `GLIMMER_MASKFREE_SKIP` | `auto` | `auto` | Mask-free skip heuristic override. |
| `GLIMMER_TREE_MASK_FREE` | `1` | `1` | Mask-free speculative tree attention (`0` disables). |
| `GLIMMER_TREE_AUTO_SOLO` | `1` | unset | Auto-enable tree verification when only one slot is active. |
| `GLIMMER_U4_S8` | `auto` (`ncol >= 64`) | `1` | S8 U4 attention path (`0` = exact P=3). |
| `GLIMMER_U4_P2` | `0` (S8 lossless default) | `0` | Optional P2 mode (`1`/`2`/`3` opt in). |
| `GLIMMER_S1_ATTN` | `1` | `1` | S1 attention path (`0` disables). |
| `GLIMMER_CASCADE_ATTN` | `1` | `1` | Cascade attention (`0` disables). |
| `GLIMMER_W16_DBUF` | `0` | `0` | Double-buffered W16 attention (`1` enables). |
| `GLIMMER_W16_TARGET82` | `auto` | `1` | W16 target block heuristic override. |
| `GLIMMER_PREFILL_PARTS_MB` | `192` | `96` | Prefill partial-buffer budget in MiB. |
| `GLIMMER_W8A8_DIRECT_PACK` | `0` | unset | Register-only INT8 packing in the W8A8 prefill dequant, full 2,048-token batches only (`1` enables). |
| `GLIMMER_PREFILL_CAP_SOLO` | `0` | unset | Cap prompt batch size even when decoding solo. |
| `GLIMMER_DFLASH_PRUNE_PREFILL` | off (`"1"`/`"true"`/`"on"`/`"yes"`) | unset | Prune DFlash-2 prefill (disabled when HiDraft is active). |
| `GLIMMER_RESTORE_PP` | off (requires `"1"`) | unset | Restore the full prefill allocation plan once before the next long prefill after DFlash tree verification (single-slot, multi-GPU pipeline-parallel only). |
| `GLIMMER_DRAFT_NP` | CLI `--spec-draft-n-parallel` | via flag (`8`/`4`/off) | Env alias for `--spec-draft-n-parallel`. |
| `GLIMMER_SPEC_BUSY_MAX` | CLI `--spec-busy-max` | via flag (`0`/`2`) | Env alias for `--spec-busy-max`. |
| `SPEC_TREE_N` | `0` (linear drafts; max `64`) | `16` (`1m`/`2m`/`batch64`/`1m-q8k`), `32` (`512k`) | Tree rows verified per step. |
| `SPEC_TREE_FIT` | `1` | unset | Use fitted probabilities in draft tree builder. |
| `SPEC_TREE_SFX` | `1` | `1` | Include suffix-match candidate in fitted draft tree. |
| `SPEC_TREE_GROW` | `0,0,0` | `0.01,0.5,0.8` | Three reach-probability thresholds for growing 8→16→24→32 nodes. |
| `SPEC_TREE_MODEL` | unset | unset | Optional path to a custom draft tree model file. |

Note: Shortest-Remaining-Prompt-First (`SRPF`) scheduling with
anti-starvation aging in `patches/glimmer-v070-srpf-sched.patch` is
**always-on** and has no environment-variable disable flag yet.

## Helpers

- `scripts/fetch_file.py` — stdlib-only parallel ranged downloader with
  size and SHA-256 verification.
- `scripts/build_glimmer_pmi.py` — GPMI v1 builder for the fork-aware
  trigram PMI rescoring format; `--self-test` is exercised by the tests.

## Hygiene

- `scripts/check_hygiene.py` — stdlib-only line-budget checker for
  `.py`, `.ps1`, and `.sh` files under `scripts/`, `bench/`, `proofs/`,
  `tests/`, `proxy/`, and `benchmarks/`. About 500 lines is the target,
  over 700 warns, and over 1,000 hard-fails unless waived with a technical
  justification in the nearest `CONTEXT.md`. The waive-list contains only the two frozen hidden grading fixtures in `benchmarks/h2h-agentic/hidden_tests/`.
- Run: `python -I scripts/check_hygiene.py` (exit 1 on unwaived
  hard failures; exit 0 otherwise).
