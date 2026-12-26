# glimmer-turbo-win

Windows 11 (`sm_86`) `llama.cpp` distribution for Muse Glimmer 1.5 30B:
pinned `llama.cpp` `e922afc6eaafefa3aafe1ef5a806643171b46841` plus 10 audited
patches, portable AVX2 CPU binaries, CPU kernel proofs, and launch presets
aligned with Glimmer Forge. Release: `v0.7.4`. Target GPU: RTX 3090 24 GB.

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

- `patches/` is locked: 10 patches, applied in order, each SHA-256 verified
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

## Git

- Make clean, atomic local commits after verified milestones (`unittest` +
  `check_hygiene.py` passing). One logical change per commit.
- Never `git push`, force-push, rewrite published history, or modify `patches/`
  without explicit user approval.

## Verification

```bash
python -I -m unittest discover -s tests -v
python -I scripts/check_hygiene.py
```
