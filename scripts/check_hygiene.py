#!/usr/bin/env python3
"""Line-budget hygiene checker (stdlib only).

Scans ``.py``, ``.ps1``, and ``.sh`` files under ``scripts/``, ``bench/``,
``proofs/``, ``tests/``, ``proxy/``, and ``benchmarks/``.

Budgets:
  * about 500 lines: target
  * over 700 lines: warn (report only, exit status unchanged)
  * over 1000 lines: hard fail, unless the file is waived

A waiver is an entry in ``WAIVERS`` below: a repository-relative POSIX
path mapped to a technical justification. Waived files are reported as
WAIVED and do not affect the exit status. The waive-list starts empty on
purpose, so the first run reports the full monolith inventory.

Usage:
    python -I scripts/check_hygiene.py [--root DIR]
Exit status is 1 when any unwaived file exceeds 1000 lines, else 0.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCAN_DIRS = ("scripts", "bench", "proofs", "tests", "proxy", "benchmarks")
EXTENSIONS = {".py", ".ps1", ".sh"}
TARGET_LINES = 500
WARN_LINES = 700
HARD_FAIL_LINES = 1000

# Repository-relative POSIX path -> technical justification.
# Only the two frozen hidden grading fixtures are waived: they are
# immutable single-file evaluation suites discovered by file path;
# splitting them would change grading behaviour. See benchmarks/CONTEXT.md.
WAIVERS: dict[str, str] = {
    "benchmarks/h2h-agentic/hidden_tests/test_task1_hidden.py": (
        "frozen hidden grading fixture: immutable single-file Task 1 "
        "evaluation suite discovered by file path; splitting would "
        "change grading behaviour (see benchmarks/CONTEXT.md)"
    ),
    "benchmarks/h2h-agentic/hidden_tests/test_task2_hidden.py": (
        "frozen hidden grading fixture: immutable single-file Task 2 "
        "evaluation suite discovered by file path; splitting would "
        "change grading behaviour (see benchmarks/CONTEXT.md)"
    ),
}


def count_lines(path: Path) -> int:
    """Return the number of lines in *path* (``splitlines`` semantics)."""
    return len(path.read_bytes().decode("utf-8", errors="replace").splitlines())


def iter_scanned_files(root: Path):
    """Yield (relative POSIX path, absolute path) pairs, sorted by path."""
    found: dict[str, Path] = {}
    for rel_dir in SCAN_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for candidate in sorted(base.rglob("*")):
            if not candidate.is_file() or candidate.is_symlink():
                continue
            if "__pycache__" in candidate.parts:
                continue
            if candidate.suffix not in EXTENSIONS:
                continue
            found[candidate.relative_to(root).as_posix()] = candidate
    return [(rel, found[rel]) for rel in sorted(found)]


def waiver_for(rel: str) -> str | None:
    return WAIVERS.get(rel)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (default: parent of this script's directory)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    rows: list[tuple[str, int]] = []
    for rel, path in iter_scanned_files(root):
        rows.append((rel, count_lines(path)))

    over_target = [(rel, n) for rel, n in rows if n > TARGET_LINES]
    over_warn = [(rel, n) for rel, n in rows if n > WARN_LINES]
    over_hard = [(rel, n) for rel, n in rows if n > HARD_FAIL_LINES]
    unwaived_hard = [(rel, n) for rel, n in over_hard if waiver_for(rel) is None]

    print(f"hygiene: scanned {len(rows)} files under {root} "
          f"(target <={TARGET_LINES}, warn >{WARN_LINES}, "
          f"hard-fail >{HARD_FAIL_LINES})")

    print(f"over target (>{TARGET_LINES}): {len(over_target)}")
    for rel, n in over_target:
        print(f"  {n:>5}  {rel}")

    print(f"over warn threshold (>{WARN_LINES}): {len(over_warn)}")
    for rel, n in over_warn:
        status = "WAIVED" if waiver_for(rel) else "WARN"
        print(f"  {n:>5}  {rel}  [{status}]")

    print(f"over hard-fail threshold (>{HARD_FAIL_LINES}): {len(over_hard)}")
    for rel, n in over_hard:
        justification = waiver_for(rel)
        if justification:
            print(f"  {n:>5}  {rel}  [WAIVED: {justification}]")
        else:
            print(f"  {n:>5}  {rel}  [HARD FAIL]")

    print(f"summary: {len(rows)} scanned, {len(over_target)} over {TARGET_LINES}, "
          f"{len(over_warn)} over {WARN_LINES}, {len(over_hard)} over "
          f"{HARD_FAIL_LINES} ({len(unwaived_hard)} unwaived)")
    if unwaived_hard:
        print("hygiene: FAIL (unwaived files over hard-fail threshold)")
        return 1
    print("hygiene: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
