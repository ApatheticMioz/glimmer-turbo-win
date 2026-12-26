"""Extra adversarial torture suite for the head-to-head agentic benchmark.

Usage:  python extra_torture_tests.py <candidate_dir>
        python extra_torture_tests.py --dir <candidate_dir>

<candidate_dir> is a folder containing task1_scheduler/ and task2_ssi_mvcc/,
for example starter/ or a candidate workspace copy. Loads the candidate's
Task 1 modules (models/store/scheduler) and Task 2 mvcc_kv.py, then runs
adversarial tests beyond the hidden suites.

Thin entry shim over the ``_torture`` package: the shared helpers, the
themed Task 1 / Task 2 test modules, the registries, and the CLI live
there. This shim re-exports every top-level name of the former monolith
and preserves the exact CLI flags, usage text, exit codes, and
per-test child-process behaviour. See ``benchmarks/CONTEXT.md``.
"""

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.cli import PER_TEST_TIMEOUT_S, _execute_one, main
from _torture.common import BASE, _load_candidate, check, expect_raises
from _torture.t1 import make_t1_tests
from _torture.t2 import make_t2_tests

__all__ = [
    "BASE",
    "_load_candidate",
    "expect_raises",
    "check",
    "make_t1_tests",
    "make_t2_tests",
    "PER_TEST_TIMEOUT_S",
    "_execute_one",
    "main",
]

if __name__ == "__main__":
    main()
