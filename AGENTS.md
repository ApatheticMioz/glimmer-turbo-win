# glimmer-turbo-win

Windows 11 (`sm_86`) `llama.cpp` distribution for Muse Glimmer 1.5 30B:
pinned `llama.cpp` `e922afc6eaafefa3aafe1ef5a806643171b46841` plus 17 audited
patches, portable AVX2 CPU binaries, CPU kernel proofs, and launch presets
aligned with Glimmer Forge. Release: `v0.8.3`. Target GPU: RTX 3090 24 GB.

## Routing

| Need | File |
|---|---|
| Identity, presets, quickstart, patch chain, checksums | [README.md](README.md) |
| Measured evidence and release history | [RESULTS.md](RESULTS.md) |
| Patch-chain contract and hashes | [patches/CONTEXT.md](patches/CONTEXT.md) |
| Build, download, launch, hygiene checker | [scripts/CONTEXT.md](scripts/CONTEXT.md) |
| Benchmark and gate contracts | [bench/CONTEXT.md](bench/CONTEXT.md) |
| Head-to-head agentic benchmark contract | [benchmarks/CONTEXT.md](benchmarks/CONTEXT.md) |
| CPU kernel-proof contracts | [proofs/CONTEXT.md](proofs/CONTEXT.md) |
| Evidence files and manifest | [results/MANIFEST.json](results/MANIFEST.json) |

## Key invariants

- `patches/` is locked: 17 patches, applied in order, each SHA-256 verified
  before use by both build scripts and by `tests/`.
- `results/MANIFEST.json` lists exactly the JSON files in `results/`, with
  byte counts and SHA-256 values; no extra or missing result files.
- Portable CPU build only: `-DGGML_NATIVE=OFF -DGGML_AVX512=OFF`
  (0 AVX-512 `zmm` instructions in `ggml-cpu.dll`).
- Public files use relative links only and contain no local absolute paths,
  credentials, internal host names, or internal identifiers.
- RTX 3090 reference ceilings: `843.6 GB/s` practical / `936.2 GB/s` nominal
  HBM, `142 TFLOPS` FP16 tensor core, `284 TOPS` INT8 tensor core.
- `llama.cpp/` and `downloads/` are ignored build inputs, not tracked source.

## Modularity rule

- Target: about 500 lines per `.py`, `.ps1`, or `.sh` file.
- Over 700 lines: warn. Over 1,000 lines: hard fail in
  `scripts/check_hygiene.py`, unless waived with a technical justification
  recorded in the nearest `CONTEXT.md` and entered in the checker waive-list.

## Git & PRs

- Make clean, atomic local commits after verified milestones (`unittest` +
  `check_hygiene.py` passing). One logical change per commit.
- Never `git push`, force-push, rewrite published history, or modify `patches/`
  without explicit user approval.
- Merge clean PRs via GitHub; for small PR rebases/hardening with maintainer
  edits on, push directly (no force-push) and use UTF-8 `--body-file` replies;
  otherwise add `Co-authored-by:` and release-note credit.

## Release & Public-Facing Check

- Read back edited public docs (`README.md`, `RELEASE_NOTES.md`, `results/MANIFEST.json`) in full before pushing; keep README prose plain (no promo hype or rhetorical `?` hooks).
- Check `.github/workflows/tests.yml` whenever test/script filenames change.
- A release is incomplete until all 6 surfaces match: `results/MANIFEST.json` + `tests/_repo_common.py`, `README.md` + `RELEASE_NOTES.md`, binary archive attached to GitHub Release, tag + `main` pushed, repo short description updated, and GitHub Actions CI green.

## Verification (Tier 0–3, stop on fail)

- **Tier 0 (<5s):** `python -I scripts/check_hygiene.py` and `python -I -m unittest discover -s tests -p "test_repo_*.py" -v`.
- **Tier 1 (incremental):** targeted `python -I -m unittest discover -s tests -p "test_<changed>.py" -v`.
- **Tier 2 (targeted GPU smoke):** single profile only, when GPU is free and behavior changed.
- **Tier 3 (release gate only):** full `python -I -m unittest discover -s tests -v`, patch-chain verify, and public docs read-back.
