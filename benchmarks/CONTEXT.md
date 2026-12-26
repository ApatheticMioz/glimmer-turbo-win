# benchmarks/ contract

Head-to-head agentic benchmark. The suite lives in
`h2h-agentic/`; this file is its contract. Run commands from the
repository root.

## Layout

| Path | Contents |
|---|---|
| `h2h-agentic/starter/task1_scheduler/` | Broken Task 1 starter: `models.py`, `store.py` (SQLite lease store), `scheduler.py` (DAG scheduler), `SPEC.md`, and `test_basic.py` (4 happy-path tests, passing 4/4). |
| `h2h-agentic/starter/task2_ssi_mvcc/` | Task 2 starter stub: `mvcc_kv.py` (signature-only `MVCCStore` / `Transaction`, raising `NotImplementedError`), `SPEC.md`, and `test_smoke.py` (2 smoke tests, failing with `NotImplementedError` as expected). |
| `h2h-agentic/hidden_tests/test_task1_hidden.py` | Hidden Task 1 grading suite: 27 tests in one `unittest` class (1,020 lines). Frozen; see "Frozen hidden fixtures" below. |
| `h2h-agentic/hidden_tests/test_task2_hidden.py` | Hidden Task 2 grading suite: 22 tests in one `unittest` class (1,126 lines). Frozen; see "Frozen hidden fixtures" below. |
| `h2h-agentic/extra_torture_tests.py` | Thin entry shim for the 19-test extra torture suite; see "Extra torture suite" below. |
| `h2h-agentic/_torture/` | Implementation modules behind the shim. Every module is at most 650 lines (largest: 432). |
| `h2h-agentic/README.md` | v2 isolated run record: setup, per-model scores, failure modes, and starter / hidden / torture commands. |
| `h2h-agentic/results_v2_isolated.json` | Sanitized hardware, configs, metrics, and failure notes for the v2 isolated run. |

## Tasks

- Task 1 (`task1_scheduler`): SQLite-backed lease store and DAG
  scheduler with fencing, aging, tenant quota, idempotent
  submission, retry backoff, and transitive cancellation.
- Task 2 (`task2_ssi_mvcc`): serializable snapshot isolation (SSI)
  MVCC key-value store with savepoints, garbage collection, and a
  binary write-ahead log (WAL).

Each candidate runs in its own clean temporary directory containing
only the task starter files. A candidate directory passed to the
hidden suites or to the torture suite is a folder containing
`task1_scheduler/` and `task2_ssi_mvcc/`, for example
`h2h-agentic/starter/`.

## Hidden suites

Run with `unittest` discovery, selecting one file at a time:

```powershell
$env:CANDIDATE_DIR = "path\to\candidate\task1_scheduler"
python -B -m unittest discover -v -s benchmarks/h2h-agentic/hidden_tests -p "test_task1_hidden.py"

$env:CANDIDATE_DIR = "path\to\candidate\task2_ssi_mvcc"
python -B -m unittest discover -v -s benchmarks/h2h-agentic/hidden_tests -p "test_task2_hidden.py"
```

Each hidden file resolves the candidate directory from
`CANDIDATE_DIR` (and `TASK1_DIR` / `TASK2_DIR`) when set and falls
back to `h2h-agentic/starter/` relative to the test file. Without
`CANDIDATE_DIR`, the suites run against the starter.

## Extra torture suite

`extra_torture_tests.py` is a thin shim over `_torture/`; it
re-exports every top-level name of the suite (`BASE`,
`_load_candidate`, `expect_raises`, `check`, `make_t1_tests`,
`make_t2_tests`, `PER_TEST_TIMEOUT_S`, `_execute_one`, `main`) and
preserves the exact CLI:

```powershell
python -B benchmarks/h2h-agentic/extra_torture_tests.py --dir benchmarks/h2h-agentic/starter
python -B benchmarks/h2h-agentic/extra_torture_tests.py <candidate_dir> [--one NAME]
```

`<candidate_dir>` is a folder containing `task1_scheduler/` and
`task2_ssi_mvcc/`. The runner loads the candidate's Task 1 modules
(`models`, `store`, `scheduler`) and Task 2 `mvcc_kv.py`, collects
19 tests (`make_t1_tests` then `make_t2_tests`, in the order listed
in `_torture/t1.py` and `_torture/t2.py`), and runs each test in a
child process re-invoking this shim with `--one NAME` under a
20 s per-test timeout (`PER_TEST_TIMEOUT_S`). A child exit of 0
counts as passed, any other exit as failed, and a timeout as
timed out; the run ends with a `SUMMARY[<candidate_dir>]
passed=… failed=… timeout=… total=…` line. `--one NAME` runs a
single test in-process and exits 0 on pass, 1 on failure, and 2
for an unknown name; a missing or extra positional argument also
exits 2 with the usage line.

`_torture/` layout:

- `common.py` — `BASE`, `_load_candidate`, `expect_raises`, `check`.
- `t1_core.py` — contention and DAG-shape tests.
- `t1_persistence.py` — persistence, idempotency, cancellation tests.
- `t1_edges.py` — clock, fence, and completion-edge tests.
- `t2_cycles.py` — SSI cycles, phantoms, and savepoint tests.
- `t2_liveness.py` — liveness, performance, GC, and thread tests.
- `t2_wal.py` — WAL-edge, WAL commit-failure, and closed-transaction tests.
- `t1.py`, `t2.py` — registries returning the themed modules'
  tests in the original suite order.
- `cli.py` — `PER_TEST_TIMEOUT_S`, `_execute_one`, and `main()`.

## Frozen hidden fixtures

`h2h-agentic/hidden_tests/test_task1_hidden.py` (1,020 lines) and
`h2h-agentic/hidden_tests/test_task2_hidden.py` (1,126 lines) are
frozen, immutable evaluation fixtures. They are single-file
`unittest` suites, each with one test class, discovered by file
path and run against a candidate through `CANDIDATE_DIR`. Splitting
either file would change the file identity that grading discovers,
the candidate-resolution fallback relative to the test file, and
the single-file test surface, and would risk changing grading
behaviour. They are therefore waived from the line budget in
`scripts/check_hygiene.py` (`WAIVERS`, the only two entries) and
must not be edited or split. The torture suite and the starter
suites are not waived and stay within budget.

## Verification

```bash
python -I -m py_compile benchmarks/h2h-agentic/extra_torture_tests.py benchmarks/h2h-agentic/_torture/*.py benchmarks/h2h-agentic/hidden_tests/*.py benchmarks/h2h-agentic/starter/task1_scheduler/*.py benchmarks/h2h-agentic/starter/task2_ssi_mvcc/*.py
python -I scripts/check_hygiene.py
python -I -m unittest discover -s tests -v
```
