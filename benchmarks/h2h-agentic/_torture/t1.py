"""Task 1 torture test registry.

Collects the Task 1 tests from the themed ``_torture`` modules in the
original suite order. The entry point is the sibling
``extra_torture_tests.py`` shim; see ``benchmarks/CONTEXT.md``.
"""

from __future__ import annotations

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.t1_core import make_t1_core_tests
from _torture.t1_edges import make_t1_edges_tests
from _torture.t1_persistence import make_t1_persistence_tests

_T1_ORDER = (
    "t1_contention_16",
    "t1_deep_and_wide_dag",
    "t1_persistence_reopen",
    "t1_idempotency_canonicalization",
    "t1_cancel_edges",
    "t1_clock_fence_edges",
    "t1_explicit_now_and_once_clock",
    "t1_complete_atomicity_on_store_failure",
    "t1_info_probes",
)


def make_t1_tests(models, store_mod, sched_mod):
    by_name = {}
    for tests in (
        make_t1_core_tests(models, store_mod, sched_mod),
        make_t1_persistence_tests(models, store_mod, sched_mod),
        make_t1_edges_tests(models, store_mod, sched_mod),
    ):
        by_name.update(dict(tests))
    return [(name, by_name[name]) for name in _T1_ORDER]
