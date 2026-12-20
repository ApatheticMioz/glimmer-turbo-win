# Benchmarks / probes

All Python scripts use only the standard library (except the optional proxy requirements).
`serve_bench.py` builds long coherent prompts from `eval_cache/corpus*.txt` if present (any public-domain
text files), otherwise falls back to synthetic filler.

Examples with the server on port 8080:

```powershell
# Decode speed at production sampling, 512 tokens, 3 runs
python bench/effort_bench.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b --out results/effort.json

# Cold prefill + decode at 1K / 32K / 128K prompt sizes
python bench/serve_bench.py bench --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b `
  --lengths 1024,32768,131072 --max-tokens 128 --temperature 1.0 --top-p 0.95 --top-k 64 --out results/prefill.json

# 500K-context needle retrieval (make sure ctx >= 524288)
python bench/serve_bench.py needle --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b `
  --length 530000 --depths 0.5 --max-tokens 64 --temperature 1.0 --top-p 0.95 --top-k 64 `
  --extra-json '{"reasoning_effort":"low"}' --out results/needle.json

# Agentic cached tool-loop (pass --transcript-file for real session text; synthetic filler otherwise)
python bench/agentic_loop.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b `
  --target-chars 300000 --turns 6 --max-tokens 400 --temperature 1.0 --top-p 0.95 --top-k 64 --out results/agentic.json

# Asymmetric concurrency on the shared KV pool (server started with -Np 2 -Kvu)
python bench/serve_bench.py concurrency --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b `
  --workers 2 --long-prompt 300000 --max-tokens 96 --temperature 1.0 --top-p 0.95 --top-k 64 `
  --extra-json '{"reasoning_effort":"low"}' --out results/conc.json

# Quality (fetches datasets via Hugging Face datasets-server rows API and caches under bench/eval_cache/)
python bench/eval_suite.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b `
  --datasets gpqa --limit 20 --temperature 1.0 --top-p 0.95 --top-k 64 --max-tokens 8192 --out results/gpqa.json
python bench/eval_suite.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b `
  --datasets gsm8k,humaneval --limit 40 --temperature 1.0 --top-p 0.95 --top-k 64 `
  --reasoning-effort low --max-tokens 4096 --out results/gsm_he.json

# Vision / tool / legacy mixed-client fixtures / roofline
python bench/vision_probe.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b --out results/vision.json
python bench/tool_probe.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b --out results/tool.json
python bench/legacy_compat_replay.py --base-url http://127.0.0.1:18020 --fixtures path\to\private_fixtures --out results/legacy_replay.json
python bench/roofline.py
```

Private fixture payloads are not redistributed; `bench/legacy_compat_replay.py` replays any folder of
`.bin` JSON request bodies with the same mixed request shapes as `tests/test_compat.py`. `--fixtures`
defaults to `bench\fixtures` if present.

For GPQA at xhigh, many answers hit the `max_tokens` cap; the results here use a uniform protocol:
base max_tokens 8192, retry every `finish=length` case at 16384, count still-truncated as fail, and
grade only explicit answers in visible assistant content (not reasoning traces). `RESULTS.md` reports
the full N=100 result (83/100 strict; 83/88 completed; first-20 `quality_gpqa20_*` + extra-80
`glimmer_gpqa_extra80_release.json`) and notes the partial larger-budget probe in
`glimmer_gpqa_resolve12_65k.json`. The chat template defaults to `reasoning_effort=xhigh` if the
request does not specify effort, which drives much of the truncation. Short-prompt decode ranges are
wall-derived (`completion_tokens / wall_s`); long-context prefill/decode use server timings.

`serve_bench.py`'s `wall_decode_tps` divides by total wall time including prefill; use the server
timings / `server_decode_tps` field for pure decode rate.
