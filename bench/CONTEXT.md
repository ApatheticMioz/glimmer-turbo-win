# bench/ contract

Benchmark, gate, and analytical-model entry points. Usage examples for the
probe scripts are in [README.md](README.md). Benchmark output JSON files
belong in `results/` and must be recorded in
[../results/MANIFEST.json](../results/MANIFEST.json).

Every `.py` file under `bench/` (including the subpackages below) is kept
at or under 700 lines; `python -I scripts/check_hygiene.py` reports any
file over that threshold.

## production_gate.py

Thin entry shim over the `bench/_gate/` package. The shim re-exports
every top-level name of the former monolith and preserves the exact CLI
flags, the `production_gate/1.0` JSON schema, and the `main()` exit
codes (0 on all-pass, 2 otherwise).

Unified production acceptance suite against a running `llama-server`.
Gates: `sse`, `prefix`, `kv-parity`, `asymmetric`, `saturation`, `soak`,
`agentic` (select with `--gates`; `all` runs every gate). `--engine`
selects the engine under test. A passing run reports one result per gate.

Package layout (`bench/_gate/`):

- `corpus.py` — real-corpus loader and control-token leak pattern.
- `telemetry.py` — GPU, host-RSS and WDDM memory sampling.
- `payloads.py` — deterministic filler text and synthetic PNG payloads.
- `client.py` — HTTP JSON and SSE posting helpers.
- `sse.py`, `prefix.py`, `kv_parity.py`, `asymmetric.py`,
  `saturation.py`, `soak.py`, `agentic.py` — one module per gate.
- `cli.py` — gate registry (`GATES`), `run_gates` orchestration and
  `main()`; imports the sibling `roofline` shim for model profiles.

## roofline.py

Thin entry shim over the `bench/_roofline/` package. The shim re-exports
every top-level name of the former monolith and preserves the exact CLI
flags and the `roofline/2.0` report schema.

Data-driven analytical roofline and VRAM calculator for the RTX 3090
(`sm_86`). RTX 3090 ceilings are fixed constants in
`bench/_roofline/constants.py`: `843.6 GB/s` practical / `936.2 GB/s`
nominal HBM, `142 TFLOPS` FP16 tensor core, `284 TOPS` INT8 tensor
core, 24 GiB VRAM. These match the reference ceilings in
[../README.md](../README.md) and [../RESULTS.md](../RESULTS.md).
Inputs: `--gguf` for live GGUF inspection, built-in `--model-profile`
profiles, `--kv-ctx` / `--slots` / `--kv-global` / `--kv-swa` for
context-dependent KV traffic, and `--measured-json` for measured
benchmark ingestion. Writes JSON with `--out`.

Package layout (`bench/_roofline/`):

- `constants.py` — ceilings, GGUF type info, model profiles, KV formats.
- `kv.py` — KV-cache byte accounting for global and sliding-window formats.
- `gguf.py` — dynamic GGUF header inspection.
- `vram.py` — VRAM budget and context-traffic computation.
- `measured.py` — measured-benchmark ingestion and roofline analysis.
- `cli.py` — argument parsing and `main()`.

## fast_roi_bench.py

Thin entry shim over the `bench/_fast_roi/` package. The shim re-exports
every top-level name of the former monolith (including the symbols used
by `tests/test_fast_roi_bench.py`) and preserves the exact CLI flags,
the `fast_roi_bench/1.0` JSON schema, and `main()` behavior.

Stdlib-only, CPU-side harness for a local OpenAI-compatible
`llama-server`. It never launches or reconfigures the server and never
changes GPU clocks or power limits. Modes: `quick`, `full`,
`asymmetric`, `vision`, `concurrency`, `smoke-quality`, `856k`.
Use `--out` for the JSON report.

Package layout (`bench/_fast_roi/`):

- `core.py` — version constants, numeric/JSON helpers and logging.
- `hardware.py` — read-only nvidia-smi telemetry and `HwTracker`.
- `client.py` — HTTP client for the OpenAI-compatible server API.
- `prompts.py` — deterministic synthetic prompt and code-edit case
  generation.
- `code_edit.py` — code-edit case evaluation helpers.
- `vision.py` — synthetic chart PNG generation, vision checks and the
  vision probe section.
- `quality.py` — tool-use quality scenarios, evaluation and the
  smoke-quality section.
- `report.py` — `Recorder`, section runner and initial report.
- `suites.py` — short-decode and code-edit sections.
- `long_context.py` — long-prompt calibration, needle cases and the
  856k probe section.
- `concurrency.py` — concurrent batches, concurrency sweep and
  shared-prefix swarm.
- `asymmetric.py` — asymmetric prefill/decode stress section.
- `compare.py` — baseline-versus-candidate Markdown comparison.
- `cli.py` — argument parsing, benchmark orchestration and `main()`.

## eval_suite.py

Reproducible OpenAI-compatible quality suite for GPQA, GSM8K, and
HumanEval. `--datasets` selects the set; `--limit` and `--offset` bound
the run; `--out` writes the JSON report. Candidate Python for HumanEval
runs isolated, with a timeout and process-tree cleanup.

## Other probes

The remaining `bench/*.py` and `bench/*.ps1` files are single-purpose
probes (prefill/decode, concurrency, vision, tool calls, streaming,
agentic loops, system snapshot). They follow the same convention:
`--base-url`, `--model`, `--out`, and production sampling defaults
(`temperature 1.0`, `top_p 0.95`, `top_k 64`, `min_p 0.0`).
