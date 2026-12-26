"""Command-line runner for the extra torture suite.

Runs each collected test in a child process with a per-test timeout.
The entry point is the sibling ``extra_torture_tests.py`` shim; see
``benchmarks/CONTEXT.md``.
"""

from __future__ import annotations

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

import os
import time
import traceback

from _torture.common import BASE, _load_candidate
from _torture.t1 import make_t1_tests
from _torture.t2 import make_t2_tests


def _shim_path():
    """Path of the sibling entry shim, relative to this module."""
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "extra_torture_tests.py",
    )


PER_TEST_TIMEOUT_S = 20.0


def _execute_one(tests, name):
    for test_name, fn in tests:
        if test_name != name:
            continue
        t0 = time.perf_counter()
        try:
            result = fn()
            dt = time.perf_counter() - t0
            print(f"[PASS] {name} ({dt:.2f}s) :: {result}")
            return 0
        except BaseException as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            tb = traceback.format_exc(limit=4)
            print(f"[FAIL] {name} ({dt:.2f}s) :: {type(exc).__name__}: {exc}")
            print("       " + tb.replace("\n", "\n       "))
            return 1
    print(f"[FAIL] {name} :: unknown test")
    return 2


def main():
    import subprocess

    args = list(sys.argv[1:])
    one_name = None
    if "--one" in args:
        i = args.index("--one")
        if i + 1 >= len(args):
            print("usage: extra_torture_tests.py <candidate_dir> [--one NAME]")
            sys.exit(2)
        one_name = args[i + 1]
        del args[i:i + 2]
    if args and args[0] == "--dir":
        args = args[1:]
    if len(args) != 1:
        print("usage: extra_torture_tests.py [--dir] <candidate_dir> [--one NAME]")
        sys.exit(2)
    cand = os.path.abspath(args[0])
    models, store, scheduler, mvcc = _load_candidate(cand)
    tests = make_t1_tests(models, store, scheduler) + make_t2_tests(mvcc)

    if one_name is not None:
        sys.exit(_execute_one(tests, one_name))

    passed = 0
    failed = 0
    timed_out = 0
    for name, _fn in tests:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, _shim_path(), cand, "--one", name],
                capture_output=True,
                text=True,
                timeout=PER_TEST_TIMEOUT_S,
                cwd=BASE,
            )
        except subprocess.TimeoutExpired as exc:
            dt = time.perf_counter() - t0
            print(f"[TIMEOUT] {name} ({dt:.2f}s) :: exceeded "
                  f"{PER_TEST_TIMEOUT_S:.0f}s per-test timeout")
            out = exc.stdout or ""
            err = exc.stderr or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
            if out.strip():
                print("       " + out.strip().replace("\n", "\n       "))
            if err.strip():
                print("       " + err.strip().replace("\n", "\n       "))
            timed_out += 1
            continue
        dt = time.perf_counter() - t0
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if out:
            print(out)
        if err:
            print("       [stderr] " + err.replace("\n", "\n       "))
        if proc.returncode == 0:
            passed += 1
        else:
            failed += 1
    total = passed + failed + timed_out
    print(f"SUMMARY[{cand}] passed={passed} failed={failed} "
          f"timeout={timed_out} total={total}")
