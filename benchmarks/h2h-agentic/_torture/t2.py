"""Task 2 torture test registry.

Collects the Task 2 tests from the themed ``_torture`` modules in the
original suite order. The entry point is the sibling
``extra_torture_tests.py`` shim; see ``benchmarks/CONTEXT.md``.
"""

from __future__ import annotations

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.t2_cycles import make_t2_cycles_tests
from _torture.t2_liveness import make_t2_liveness_tests
from _torture.t2_wal import make_t2_wal_tests

_T2_ORDER = (
    "t2_four_five_tx_cycles",
    "t2_phantoms_mixed_delete",
    "t2_savepoint_ssi",
    "t2_liveness_200",
    "t2_perf_10k",
    "t2_wal_edges",
    "t2_wal_commit_failure",
    "t2_gc_interleaved",
    "t2_closed_edges",
    "t2_threads_mvcc",
)


def make_t2_tests(mvcc):
    by_name = {}
    for tests in (
        make_t2_cycles_tests(mvcc),
        make_t2_liveness_tests(mvcc),
        make_t2_wal_tests(mvcc),
    ):
        by_name.update(dict(tests))
    return [(name, by_name[name]) for name in _T2_ORDER]
