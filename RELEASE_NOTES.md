# glimmer-turbo-win v0.7.5 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) CI-attested release expanding the audited patch chain from 10 to **12 patches** (integrating contributor PRs #11 and #13) and adding GitHub Actions build-provenance attestation.

## Highlights

- **Longer-Prefix Cache Ranking (`patches/glimmer-cache-prefix.patch`, patch #11, PR #11 by `@sypher01`):**
  - Ranks eligible RAM and disk prompt cache prefixes against the fixed `initial_lcp`/`initial_keep` baseline instead of letting a shorter fully retained live prefix block a much longer cached match.
  - Preserves the 25% retention floor, disk minimum, and adds a candidate-vs-candidate 128-token margin whenever retention drops so a 2-4x larger cache entry cannot beat a clean entry for 1 extra token.
- **Opt-In Adaptive Draft Length for 3-4 Slots (`patches/glimmer-adaptive-k.patch`, patch #12, PR #13 by `@lucasezer`):**
  - Opt-in `GLIMMER_SPEC_ADAPT_K=B` (`2..4`, default off) drops DFlash-2 drafts uniformly from 7 to 3 when `B` generating slots all have low acceptance (replay-safe observation, zero CUDA changes).
- **GitHub Actions CI-Built Attested Releases (`.github/workflows/release.yml`):**
  - Tagged releases build directly on `windows-latest` (CUDA 13.1, `sm_86`, portable AVX2) with `SHA256SUMS.txt` and `actions/attest-build-provenance@v2` (`gh attestation verify`).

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
