"""Shared helpers for the extra torture suite.

Candidate loading and the assertion helpers used by every
``_torture`` test module. The entry point is the sibling
``extra_torture_tests.py`` shim; see ``benchmarks/CONTEXT.md``.
"""

from __future__ import annotations

import importlib.util
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_candidate(cand: str):
    root = os.path.abspath(cand)
    if not os.path.isdir(os.path.join(root, "task1_scheduler")) and os.path.basename(root) == "task1_scheduler":
        root = os.path.dirname(root)
    t1_dir = os.path.join(root, "task1_scheduler")
    if not os.path.isfile(os.path.join(t1_dir, "scheduler.py")):
        raise SystemExit(f"candidate directory {root!r} has no task1_scheduler/scheduler.py")
    sys.path.insert(0, t1_dir)
    import models  # noqa: F401
    import store  # noqa: F401
    import scheduler  # noqa: F401
    t2_path = os.path.join(root, "task2_ssi_mvcc", "mvcc_kv.py")
    if not os.path.isfile(t2_path):
        raise SystemExit(f"candidate directory {root!r} has no task2_ssi_mvcc/mvcc_kv.py")
    spec = importlib.util.spec_from_file_location("candidate_mvcc_kv", t2_path)
    mvcc = importlib.util.module_from_spec(spec)
    sys.modules["candidate_mvcc_kv"] = mvcc
    spec.loader.exec_module(mvcc)
    return models, store, scheduler, mvcc


def expect_raises(exc_types, fn, label=""):
    try:
        result = fn()
    except exc_types as exc:
        return exc
    except BaseException as exc:  # noqa: BLE001
        raise AssertionError(
            f"{label}: expected {exc_types}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"{label}: expected {exc_types}, returned {result!r}")


def check(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "assertion failed")
