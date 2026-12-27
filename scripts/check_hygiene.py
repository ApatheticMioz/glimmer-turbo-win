#!/usr/bin/env python3
"""Line-budget and public-docs hygiene checker (stdlib only).

Scans ``.py``, ``.ps1``, and ``.sh`` files under ``scripts/``, ``bench/``,
``proofs/``, ``tests/``, ``proxy/``, and ``benchmarks/``.

Also checks public docs (``README.md``, ``RELEASE_NOTES.md``, ``AGENTS.md``,
and every ``**/CONTEXT.md``): every relative markdown link must resolve to
an existing file, and ``README.md`` / ``RELEASE_NOTES.md`` must not contain
orphan markdown table dividers (a divider preceded by a blank line).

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
Exit status is 1 when any unwaived file exceeds 1000 lines or any
public-docs check fails, else 0.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

SCAN_DIRS = ("scripts", "bench", "proofs", "tests", "proxy", "benchmarks")
EXTENSIONS = {".py", ".ps1", ".sh"}
PUBLIC_DOC_FILES = ("README.md", "RELEASE_NOTES.md", "AGENTS.md")
# Only these public docs are subject to the orphan-table-divider check.
DIVIDER_CHECK_FILES = {"README.md", "RELEASE_NOTES.md"}
# Directories never scanned for CONTEXT.md (vendored / version control).
SKIP_CONTEXT_DIRS = {".git", "llama.cpp"}

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
# Chain-table rows in patches/CONTEXT.md: ``| N | `file.patch` | `sha256` |``
PATCH_CHAIN_ROW_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*`([^`]+\.patch)`\s*\|\s*`([0-9a-f]{64})`\s*\|", re.MULTILINE)
# Patch-count statements such as ``12 audited patches`` / ``12 patches``.
PATCH_COUNT_RE = re.compile(r"(?<!\d)(\d+)\s+(?:audited\s+)?patches\b", re.IGNORECASE)
# Two or more ``-`` cells separated by ``|`` (e.g. ``---|---|``).
DIVIDER_RE = re.compile(r"^\s*\|?\s*:?-+\s*(?:\|\s*:?-+\s*)+\|?\s*$")
IGNORED_LINK_PREFIXES = ("http://", "https://", "#", "mailto:")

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


def iter_public_docs(root: Path) -> list[tuple[str, Path]]:
    """Yield (relative POSIX path, absolute path) for public docs, sorted."""
    found: dict[str, Path] = {}
    for name in PUBLIC_DOC_FILES:
        candidate = root / name
        if candidate.is_file():
            found[name] = candidate
    for candidate in sorted(root.rglob("CONTEXT.md")):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        if any(part in SKIP_CONTEXT_DIRS for part in candidate.parts):
            continue
        found[candidate.relative_to(root).as_posix()] = candidate
    return [(rel, found[rel]) for rel in sorted(found)]


def _link_target(raw: str) -> str:
    """Return the bare target of a markdown link destination."""
    raw = raw.strip()
    if raw.startswith("<") and ">" in raw:
        return raw[1:raw.index(">")]
    # Drop an optional title: ``[text](target "title")``.
    return raw.split()[0] if raw.split() else ""


def _ignored_or_anchor(target: str) -> bool:
    return target.lower().startswith(IGNORED_LINK_PREFIXES)


def _strip_fragment(target: str) -> str:
    return target.split("#", 1)[0].split("?", 1)[0]


def check_public_docs(root: Path) -> list[str]:
    """Return public-docs error strings; empty list means all checks pass."""
    errors: list[str] = []
    for rel, path in iter_public_docs(root):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        in_fence = False
        for lineno, line in enumerate(lines, start=1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in LINK_RE.finditer(line):
                target = _link_target(match.group(1))
                if not target or _ignored_or_anchor(target):
                    continue
                file_part = unquote(_strip_fragment(target))
                if not file_part:
                    continue
                resolved = (path.parent / file_part).resolve()
                if not resolved.is_file():
                    errors.append(
                        f"{rel}:{lineno}: broken relative link: {target}")
            if rel in DIVIDER_CHECK_FILES and DIVIDER_RE.match(line):
                previous = lines[lineno - 2] if lineno >= 2 else None
                if previous is not None and not previous.strip():
                    errors.append(
                        f"{rel}:{lineno}: orphan markdown table divider: "
                        f"{line.strip()}")
    return errors


def check_patch_count_consistency(root: Path) -> list[str]:
    """Return patch-count consistency errors; empty list means all agree.

    The count stated in ``AGENTS.md``, the numbered chain table in
    ``patches/CONTEXT.md``, and the ``*.patch`` files on disk must all
    describe the same set of patches.
    """
    errors: list[str] = []
    disk = sorted(p.name for p in (root / "patches").glob("*.patch")) if (root / "patches").is_dir() else []
    agents_path = root / "AGENTS.md"
    if not agents_path.is_file():
        errors.append("AGENTS.md: missing")
    else:
        for match in PATCH_COUNT_RE.finditer(agents_path.read_text(encoding="utf-8", errors="replace")):
            if int(match.group(1)) != len(disk):
                errors.append(f"AGENTS.md: states {match.group(1)} patches, but {len(disk)} *.patch files on disk")
    context_path = root / "patches" / "CONTEXT.md"
    if not context_path.is_file():
        errors.append("patches/CONTEXT.md: missing")
    else:
        rows = PATCH_CHAIN_ROW_RE.findall(context_path.read_text(encoding="utf-8", errors="replace"))
        numbers = [int(n) for n, _name, _sha in rows]
        if numbers != list(range(1, len(rows) + 1)):
            errors.append(f"patches/CONTEXT.md: chain numbers {numbers} are not sequential from 1")
        listed = sorted(name for _n, name, _sha in rows)
        if listed != disk:
            errors.append(f"patches/CONTEXT.md: chain lists {listed}, but {len(disk)} *.patch files on disk: {disk}")
    return errors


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
    public_docs = iter_public_docs(root)
    public_errors = check_public_docs(root)
    print(f"public-docs: checked {len(public_docs)} files "
           f"({', '.join(rel for rel, _ in public_docs) or 'none'})")
    for error in public_errors:
        print(f"  {error}")
    if public_errors:
        print(f"public-docs: FAIL ({len(public_errors)} error(s))")
    else:
        print("public-docs: OK")

    patch_count_errors = check_patch_count_consistency(root)
    print(f"patch-count: checked AGENTS.md, patches/CONTEXT.md, patches/*.patch")
    for error in patch_count_errors:
        print(f"  {error}")
    if patch_count_errors:
        print(f"patch-count: FAIL ({len(patch_count_errors)} error(s))")
    else:
        print("patch-count: OK")
    if unwaived_hard:
        print("hygiene: FAIL (unwaived files over hard-fail threshold)")
        return 1
    if public_errors:
        print("hygiene: FAIL (public-docs errors)")
        return 1
    if patch_count_errors:
        print("hygiene: FAIL (patch-count errors)")
        return 1
    print("hygiene: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
