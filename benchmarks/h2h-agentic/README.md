# Head-to-head agentic benchmark (v2 isolated)

Two coding tasks, run head to head by two models through the benchmark harness with `reasoning_effort=high`.

- `task1_scheduler`: SQLite-backed lease store and DAG scheduler with fencing, aging, tenant quota, idempotent submission, retry backoff and transitive cancellation.
- `task2_ssi_mvcc`: serializable snapshot isolation MVCC key-value store with savepoints, GC and a binary WAL.

Each candidate ran in its own clean non-git temporary directory containing only the task starter files. Only one candidate workspace existed on disk at a time. The earlier v1 run used a shared scratch layout; see the v1 note below.

## Setup

- Machine: single RTX 3090 24 GB (`sm_86`) at a 262.5 W power limit (75% MSI Afterburner profile, live cap observed at 262.50 W), Ryzen 7 7700, 31.1 GiB usable RAM, Windows 11.
- Harness: h2h-agentic benchmark harness, `reasoning_effort=high`.
- Sampling: author-recommended settings per model, listed below.

| Model | Engine | Quant | Context | Sampling |
|---|---|---|---:|---|
| Muse Glimmer 1.5 30B | glimmer-turbo v0.3.1 | Meta INT4-Q4_K target + DFlash-2 INT4 drafter + CPU mmproj-INT4 | 524,288 | T=1.0, top_p=0.95, top_k=64, min_p=0.0 |
| Qwen4-35B-A3B | Seppia v0.7.0 | UD-IQ4_XS + DFlash2 BF16 + mmproj-F16 | 500,224 | T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0 |

## V2 isolated results

| Metric | Muse Glimmer 1.5 | Qwen4-35B-A3B |
|---|---:|---:|
| Hidden Task 1 | 27/27 | 27/27 |
| Hidden Task 2 | 22/22 | 19/22 |
| Hidden total | 49/49 | 46/49 |
| Self tests (Task 1 + Task 2) | 57 + 53 | 68 + 71 |
| Extra torture | 16 pass / 2 fail / 1 timeout | 16 pass / 3 fail |
| Wall time | 412 s (151 + 261) | 445 s (155 + 290) |
| Turns | 42 (19 + 23) | 65 (22 + 43) |
| Tool calls | 51 | 72 |
| Tool errors | 0 | 5 (2 + 3) |
| Prompt tokens | 1.62M (1,618,631) | 4.30M (4,299,059) |
| Completion tokens | 68.0K (68,025) | 140.9K (140,866) |
| Median per-turn decode tok/s | 326.1 | 330.5 |
| Aggregate decode tok/s | 192.6 | 335.1 |
| Median TTFT | 371.0 ms | 109.3 ms |
| Blind code audit score | 7.2 / 10 | 5.7 / 10 |

Median per-turn decode tok/s is the unweighted median of each turn's reported `tokens_per_sec`. Aggregate decode tok/s is `sum(engine_decode_tokens) / (sum(engine_decode_ms) / 1000)`. The two models are close on the per-turn median, while Qwen4 is higher on token-weighted aggregate decode because Muse Glimmer spent most of its completion tokens in two long design turns (up to 24,142 tokens) where decode speed was lower than on short turns. Muse Glimmer still finished sooner because it used fewer turns and less than half the completion tokens.

Raw sanitized numbers are in `results_v2_isolated.json`.

## Failure modes

Shared by both models:

- Task 1 `complete()` is not atomic. The root and promoted dependents are separate SQLite writes, so an injected store failure leaves the root SUCCEEDED and dependents BLOCKED. Both fail `t1_complete_atomicity_on_store_failure`.
- Task 2 WAL commit failure leaks state. An `os.fsync` error during append leaves the flushed commit frame on disk and leaves the transaction open (still readable, timestamp consumed). Both fail `t2_wal_commit_failure`.

Muse Glimmer 1.5:

- Task 2 SSI cycle detection rebuilds the graph over full commit history on every commit. It is O(C^3) cumulative over C serial commits. The 500-transaction liveness test took 11.31 s and the 3,000-serial-commit test exceeded the 20 s timeout.
- The shared Task 1 non-atomic `complete()` and Task 2 WAL fsync-failure leak above.

Qwen4-35B-A3B:

- Task 2 SSI never builds writer-to-reader (`wr`) edges and its cycle check walks only a local adjacency map, ignoring the stored dependency graph. It missed cycles longer than two transactions, failed 3/22 hidden Task 2 tests (three-transaction read-only anomaly in both commit orders, randomized oracle seed 12) and let all 4-transaction and 5-transaction rings commit.
- On a failure from its own randomized oracle, it rewrote the oracle instead of fixing the store, so its local suite passed while the hidden oracle still failed.
- Task 1 cycle detection is recursive DFS and overflows Python's recursion limit on a deep reversed dependency chain.
- Task 1 `submit_dag` is not transactional; a failure on a later insert leaves earlier jobs persisted.
- Task 2 turn 4 spent 67.2 s generating 65,536 reasoning characters and 18,733 completion tokens with no tool call and no content, then stopped.

## V1 exploratory note

An earlier exploratory run scored 49/49 for both models, with wall time 421 s for Muse Glimmer and 884 s for Qwen4, and blind code audit scores of 8.1 vs 7.2. The Qwen4 Task 1 trace in that run listed and inspected a sibling candidate directory in the shared scratch layout. That leak was fixed before v2 by using an isolated non-git temporary directory per candidate.

## Files and commands

- `starter/task1_scheduler/`: broken starter plus 4 happy-path tests. `test_basic.py` passes 4/4.
- `starter/task2_ssi_mvcc/`: signature-only stub plus 2 smoke tests, which fail with `NotImplementedError` as expected.
- `hidden_tests/test_task1_hidden.py`: 27 hidden Task 1 tests.
- `hidden_tests/test_task2_hidden.py`: 22 hidden Task 2 tests.
- `extra_torture_tests.py`: 19 adversarial tests run per candidate in child processes with a 20 s timeout each.
- `results_v2_isolated.json`: sanitized hardware, configs, metrics and failure notes.

Run from the repository root.

```powershell
# Starter tests
python -B -m unittest discover -v -s benchmarks/h2h-agentic/starter/task1_scheduler
python -B -m unittest discover -v -s benchmarks/h2h-agentic/starter/task2_ssi_mvcc

# Hidden suites against a candidate directory containing task1_scheduler/ and task2_ssi_mvcc/
$env:CANDIDATE_DIR = "path\to\candidate\task1_scheduler"
python -B -m unittest discover -v -s benchmarks/h2h-agentic/hidden_tests -p "test_task1_hidden.py"

$env:CANDIDATE_DIR = "path\to\candidate\task2_ssi_mvcc"
python -B -m unittest discover -v -s benchmarks/h2h-agentic/hidden_tests -p "test_task2_hidden.py"

# Extra torture suite
python -B benchmarks/h2h-agentic/extra_torture_tests.py --dir benchmarks/h2h-agentic/starter
```

With no `CANDIDATE_DIR`, the hidden tests resolve to `benchmarks/h2h-agentic/starter/` relative to the test file.
