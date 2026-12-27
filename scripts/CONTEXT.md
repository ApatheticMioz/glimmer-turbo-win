# scripts/ contract

Build, model-download, and launch entry points, plus the hygiene checker.
Commands below use relative paths from the repository root.

## Windows

- `scripts/setup.ps1` — one-command setup: `build.ps1` then
  `download_models.ps1`; `-SkipBuild` uses prebuilt release binaries.
- `scripts/build.ps1` - fetches pinned `llama.cpp`
  (`e922afc6eaafefa3aafe1ef5a806643171b46841`), verifies the tarball and
  all 15 patch SHA-256s, applies [../patches/CONTEXT.md](../patches/CONTEXT.md),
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
