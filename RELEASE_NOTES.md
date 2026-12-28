# glimmer-turbo-win v0.8.2 Release Notes

Maintenance release on pinned `llama.cpp` (`e922afc6`) fixing edge cases in patches #14 and #15, hardening release asset import verification, adding CI tarball caching and path filters, and documenting public environment variables and `-DLLAMA_OPENSSL=OFF` HTTPS behavior.

**Release assets:** slim `glimmer-turbo-win-v0.8.2-cu131-sm86.zip` (`65,481,949 B`, SHA-256 `80b27f2844c84748d82328857b1cf5efbd9e1e5c6f4b373aacad63efeb614caa`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to `v0.8.1` and the Glimmer Forge CUDA 13.1 runtime pack), and `SHA256SUMS.txt` (`207 B`, SHA-256 `82def5e45eddcd4c76d60437c14d9d0adc1b8f7a853d0900f585bba44070ae07`), built from `3f0e1fd2b56925c9e812ef738834f81bda7a9ae5` by GitHub Actions release run [`52393775287`](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/runs/52393775287) with `actions/attest-build-provenance@v4`.

## Highlights

- **Adaptive DFlash Controller Fix (`patches/glimmer-v080-spec-adapt.patch`, patch #15):**
  - Resets `started = 0` when `observe()` returns early on `now <= started || n <= 0`, preventing stale timing windows.
  - Bounds `baseline_us` and `pair_baseline` updates after cooldown with an asymmetric EMA (`0.75 * prev + 0.25 * sample`, taking lower samples directly) instead of overwriting the baseline with a single cooldown sample.
  - Fixes `adaptive-dflash.h` hunk header (`@@ -0,0 +1,253 @@` → `@@ -0,0 +1,254 @@`) so `git apply` preserves the closing `};`.
  - SHA-256: `44952365410023d62b983b0fea309816d41d19e3ef7129eca9a85438fe3847fa`.
- **DFlash Device Guard Ordering (`patches/glimmer-v080-dflash-sched-fix.patch`, patch #14):**
  - Moves the `src_dev == nullptr || ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META` check ahead of device dereference / backend support checks.
  - Synced SHA-256 pins for patches #14 and #15 across `tests/_repo_common.py`, `results/MANIFEST.json`, `scripts/build.ps1`, `scripts/build.sh`, `patches/CONTEXT.md`, and `README.md`.
  - SHA-256: `d2ffc124f6836a97d019d0208b44c91e1e6223fad18f88ff5e6df999d5515b9c`.
- **PE Delay-Load Import Verification (`scripts/verify_release_assets.py`):**
  - Parses PE delay-load import directory (data directory index 13) alongside standard imports so missing delay-loaded DLLs cannot slip into release archives.
- **Docs & Env Reference (`scripts/build.ps1`, `README.md`, `scripts/CONTEXT.md`):**
  - Clarified `-DLLAMA_OPENSSL=OFF` notes: local serving and Python stdlib TLS download scripts are unaffected; built-in `llama.cpp` HTTPS/TLS features (`--hf-repo`, `--model-url`, HTTPS `image_url` fetching, and `--ssl-*` listener flags) are disabled.
  - Documented public `GLIMMER_*` and `SPEC_TREE_*` environment variables and defaults in `scripts/CONTEXT.md`.
- **CI Caching, Path Filters & Verification Ladder (`.github/workflows/tests.yml`, `AGENTS.md`):**
  - Added `actions/cache@v4` caching for the pinned `llama.cpp` tarball on Windows and Linux runners and doc-only path filtering (`*.md`, `results/*`).
  - Adopted the 4-tier verification ladder (Tier 0–3) in `AGENTS.md`.

## Verification

- `python -I scripts/check_hygiene.py`: `hygiene: OK` (`public-docs: OK`, `patch-count: OK`, `release-assets: OK`).
- `python -I tests/test_repo_patches.py`: `8/8` passed.
- `python -I -m unittest discover -s tests -v`: all tests passed (`45/45`).
- GitHub Actions release run [`52393775287`](https://github.com/ApatheticMioz/glimmer-turbo-win/actions/runs/52393775287) (`3f0e1fd`): published `v0.8.2` with build-provenance attestations.

---

# glimmer-turbo-win v0.8.1 Release Notes

Hotfix for [#14](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/14) (thanks `@lucasezer`): the `v0.8.0` prebuilt zip failed to start with `0xc0000135` on machines without OpenSSL 3.x because the GitHub Actions runner had OpenSSL dev files and `llama.cpp`'s default `LLAMA_OPENSSL=ON` linked `libssl-3-x64.dll` and `libcrypto-3-x64.dll`, which were not packaged.

**Release assets:** slim `glimmer-turbo-win-v0.8.1-cu131-sm86.zip` (`65,488,767 B`, SHA-256 `8b08b1d81f23e692f59830eff21d3c540e6f224108086b2a86280b6d23371765`) and optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to the Glimmer Forge CUDA 13.1 runtime pack), with `SHA256SUMS.txt` and build-provenance attestations.

## Highlights

- **Self-Contained Build (`scripts/build.ps1`, `scripts/build.sh`)** configure with `-DLLAMA_OPENSSL=OFF` so prebuilt binaries no longer depend on `libssl-3-x64.dll` / `libcrypto-3-x64.dll`.
- **Split Release Archives (matching Glimmer Forge):**
  - `glimmer-turbo-win-v0.8.1-cu131-sm86.zip`: slim `~66 MB` archive with `llama-server.exe`, `llama-perplexity.exe`, all `llama.cpp`/`ggml` DLLs, and docs.
  - `cuda131-runtime-dlls-win-x64.zip`: reusable optional CUDA 13.1 runtime pack (`cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll`) so releases stay small and users with CUDA 13.1 installed can skip the ~404 MB download.
  - Both archives and `SHA256SUMS.txt` are attested with `actions/attest-build-provenance@v4`.
- **CI Dependency Gate (`scripts/verify_release_assets.py`):** release workflow parses PE imports of every staged `.exe`/`.dll` and fails if any non-system dependency is missing from the staged slim + runtime archives.
- **Unchanged Runtime Code:** same 15-patch chain and model kernels as `v0.8.0`; no patches changed.

## Verification

- `python -I -m unittest discover -s tests -v`: all tests passed (`45/45`).
- `python -I scripts/check_hygiene.py`: `hygiene: OK` (`public-docs: OK`, `patch-count: OK`).
- `scripts/verify_release_assets.py` passes on the split `llama.cpp/build/bin` staging set.

---

# glimmer-turbo-win v0.8.0 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) CI-attested release expanding the audited patch chain from 12 to **15 patches**, porting key upstream CUDA/DFlash fixes, root-causing and fixing the `sched_slot_swap` async CUDA crash, and unifying PR #12 (`@sypher01`) + PR #13 (`@lucasezer`) under `GLIMMER_SPEC_ADAPT_*` with `GLIMMER_HIDRAFT=1` compatibility.

## Highlights

- **Per-Row F16 KV Dequantization (`patches/glimmer-v080-kv-rows-f16.patch`, patch #12):**
  - Ports upstream `llama.cpp` PR #35113 for `q4_1`/`q5_0`/`q5_1`/`bf16` KV rows instead of full-cache conversion per decode token.
- **MMQ `Q8_0` Upcasts (`patches/glimmer-v080-mmq-requant-q8.patch`, patch #13):**
  - Ports upstream `llama.cpp` PRs #35103 (`q2_k`), #35144 (`q3_k`), #35243 (`iq2_xs`), and #35307 (`iq2_s`) re-quantization to `q8_0` on load.
- **DFlash Target Feature Gather & `sched_slot_swap` Root-Cause Fix (`patches/glimmer-v080-dflash-sched-fix.patch`, patch #14):**
  - Ports upstream `llama.cpp` PR #35642 (target-device DFlash feature gather) and adapts PR #35740 to properly synchronize `sched_last_used` before switching child schedulers sharing `ggml_gallocr_buf_pool`, plus syncing all `sched_slots` in `sched_sync_family()` / `sched_release_family()`. Fixes the asymmetric-width `ggml_backend_cuda_buffer_set_tensor` crash without bypassing `sched_slot_swap`.
- **Unified `GLIMMER_SPEC_ADAPT_*` Controller (`patches/glimmer-v080-spec-adapt.patch`, patch #15, thanks `@sypher01` & `@lucasezer`!):**
  - Combines PR #12's wall-clock µs/token calibration ladder (`GLIMMER_SPEC_ADAPT_DFLASH=1`, `FULL -> 7 -> 3 -> 1 -> PAUSED`) with PR #13's uniform-K batch rule (`GLIMMER_SPEC_ADAPT_K=2..4`).
  - Removes PR #12's `GLIMMER_HIDRAFT=0` blocker (paused turns keep draft KV and the HiDraft host page store synchronized) and supports both `--spec-type draft-dflash` (our `start.ps1` default) and `draft-dflash2`.
- **Hygiene Gate Hardening:** added automated `patch-count` consistency check across `AGENTS.md`, `patches/CONTEXT.md`, and `patches/*.patch` (`tests/test_hygiene_patch_count.py`, `44/44` tests).

## Verification (v0.8.0, Windows 11, RTX 3090 24 GB, `262.5 W`)

- Fresh 15-patch apply on clean `e922afc6` tarball (`--whitespace=error-all`), all 11 locked CUDA hashes preserved.
- Portable `sm_86` build (`-DGGML_NATIVE=OFF -DGGML_AVX512=OFF`): `327/327` targets linked, `0` AVX-512 `zmm` instructions in `ggml-cpu.dll`.
- Standalone C++ controller test (`tests/test-adaptive-dflash.cpp`): `adaptive OK`.
- Live RTX 3090 GPU smoke test (`-np 2 --kv-unified --spec-type draft-dflash`, `GLIMMER_SPEC_ADAPT_DFLASH=1`, `GLIMMER_SPEC_ADAPT_K=2`, `GLIMMER_HIDRAFT=1`): `[ADAPT-DFLASH] startup=ENABLED`, `HiDraft host page store active`, concurrent prose (`78.5 tok/s`, `mode=FULL`) + code (`74.7 tok/s`, `mode=REDUCED`) HTTP 200, `0` graph reallocs, `0` CUDA errors.
- `python -I -m unittest discover -s tests -v`: `44/44` passed; `python -I scripts/check_hygiene.py`: `hygiene: OK` (`public-docs: OK`, `patch-count: OK`).

---

# glimmer-turbo-win v0.7.5 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) CI-attested release expanding the audited patch chain from 10 to **12 patches** (integrating contributor PRs #11 and #13) and adding GitHub Actions build-provenance attestation.

## Highlights

- **Longer-Prefix Cache Ranking (`patches/glimmer-cache-prefix.patch`, patch #11, PR #11 by `@sypher01`):**
  - Ranks eligible RAM and disk prompt cache prefixes against the fixed `initial_lcp`/`initial_keep` baseline instead of letting a shorter fully retained live prefix block a much longer cached match.
  - Preserves the 25% retention floor, disk minimum, and adds a candidate-vs-candidate 128-token margin whenever retention drops so a 2-4x larger cache entry cannot beat a clean entry for 1 extra token.
- **Opt-In Adaptive Draft Length for 3-4 Slots (`patches/glimmer-adaptive-k.patch`, patch #12, PR #13 by `@lucasezer`):**
  - Opt-in `GLIMMER_SPEC_ADAPT_K=B` (`2..4`, default off) drops DFlash-2 drafts uniformly from 7 to 3 when `B` generating slots all have low acceptance (replay-safe observation, zero CUDA changes).
- **GitHub Actions CI-Built Attested Releases (`.github/workflows/release.yml`):**
  - Tagged releases build directly on `windows-2022` (CUDA 13.1, `sm_86`, portable AVX2) with `SHA256SUMS.txt` and `actions/attest-build-provenance@v4` (`gh attestation verify`).

## Verification

- `python -I scripts/check_hygiene.py`: `hygiene: OK` / `public-docs: OK`.
- `python -I -m unittest discover -s tests -v`: `41/41` passed.
- Both new patches verified with `git apply --check --whitespace=error-all` on top of the pinned `llama.cpp` (`e922afc6`) 10-patch chain.

---

# glimmer-turbo-win v0.7.4 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) release with the same
verified portable AVX2 binaries and 10-patch chain as `v0.7.3`, plus an
ICM workspace architecture, modularized Python harnesses, and CI hygiene
and split-test gate updates.

## Highlights

- **ICM workspace architecture:** Root `AGENTS.md` as the routing and
  invariants contract, per-folder `CONTEXT.md` contracts for `patches/`,
  `scripts/`, `bench/`, `benchmarks/`, and `proofs/`, and the line-budget
  gate in `scripts/check_hygiene.py`.
- **Modularized Python harnesses:** Monolithic scripts split into
  `bench/`, `proofs/`, `benchmarks/`, and `tests/` modules with thin
  shims preserving the existing entry points.
- **CI hygiene & split-test gates:** `.github/workflows/tests.yml` gains a
  `Hygiene gate` step (`python scripts/check_hygiene.py`) before the unit
  tests, and the `linux-scripts` job now discovers `test_linux_scripts`
  via `-p "test_repo*.py"`.
- **Binaries unchanged:** The 10-patch chain and portable AVX2 Windows
  binaries remain byte-identical to `v0.7.3`:
  `glimmer-turbo-win-cu131-sm86.zip`, `65,564,224` B, SHA-256
  `239d55ed2c4648f27624c3715763d8a093a730de341c348483a43389531c7101`.

## Verification

- `python -I scripts/check_hygiene.py` passes (`hygiene: OK`).
- `python -I -m unittest discover -s tests -v` passes (`41/41`).
- `python -I -m unittest discover -s tests -p "test_repo*.py" -k linux_scripts -v`
  passes (`Ran 1 test ... OK`).

---

# glimmer-turbo-win v0.7.3 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) release integrating the SWA donor-cell guard adapted from [PR #10](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/10) (thanks to `@liljom`), extending it to check both target and draft SWA windows, and updating the documentation to a developer-focused layout.

## Highlights

- **SWA Donor Prefix Guard (`patches/glimmer-v073-swa-donor-guard.patch`, patch #10):**
  - Adds `has_prefix_cells(donor, n_donor)` in `tools/server/server-context.cpp` matching `server_prompt::get_reuse()`, preventing crashes when a new request tries to copy a shared prefix from a busy or generating donor whose sliding window has already evicted the prefix cells.
  - Extends the check to `slot.ctx_dft` when `model_dft != nullptr && slot.can_use_draft_ctx()` and `llama_model_n_swa(model_dft) > 0`.
  - Cleanly rebuilt `llama-server-impl.dll` (`7,809,536` B, SHA-256 `bb15a6f309e051d4722bd32aa1167eeef00196a7c174d8f619198e4003b9d3a2`); all other 10 DLLs/EXEs remain byte-identical to `v0.7.2` (`0` AVX-512 `zmm`).
- **Release Archive (`glimmer-turbo-win-cu131-sm86-v0.7.3.zip`):** `65,564,224` B, SHA-256 `239d55ed2c4648f27624c3715763d8a093a730de341c348483a43389531c7101`.
- **Docs & CI:** Developer-focused `README.md` rewrite; patch #10 added to `scripts/build.ps1`, `scripts/build.sh`, `.github/workflows/tests.yml`, `results/MANIFEST.json`, and `tests/test_repo.py`.

## Verification

- `patches/glimmer-v073-swa-donor-guard.patch` (`2,237` B, SHA-256 `acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67`): verified with `git apply --check --whitespace=error-all` on top of the 9-patch pinned `llama.cpp` (`e922afc6`) tree.
- `llama-server-impl.dll`: rebuilt cleanly with MSVC 19.44 Release.
- CPU test suite: `41/41` `unittest` passed on Windows 11.
