#!/usr/bin/env python3
"""Line-budget, public-docs, and deterministic anti-drift checker (stdlib only).

Scans ``.py``, ``.ps1``, and ``.sh`` files under ``scripts/``, ``bench/``,
``proofs/``, ``tests/``, ``proxy/``, and ``benchmarks/``.

Checks:
  * Line budgets (target <=500, warn >700, hard-fail >1000 unless waived).
  * Public docs (``README.md``, ``RELEASE_NOTES.md``, ``AGENTS.md``, and every
    ``**/CONTEXT.md``): relative links resolve, no orphan table dividers, no
    split Markdown tables, and ``AGENTS.md <= 70`` lines.
  * Patch count consistency across ``AGENTS.md``, ``patches/CONTEXT.md``, and
    ``patches/*.patch`` on disk.
  * Unified diff hunk-count & LF validation on all ``patches/*.patch``.
  * 7-way patch SHA-256/byte/order parity across disk, ``MANIFEST.json``,
    ``tests/_repo_common.py``, ``scripts/build.ps1``, ``scripts/build.sh``,
    ``patches/CONTEXT.md``, and ``README.md`` (plus ``patches/CONTEXT.md``
    digest in ``MANIFEST.json``).
  * Single-source release version parity across ``MANIFEST.json``,
    ``tests/_repo_common.py``, ``AGENTS.md``, ``README.md``,
    ``RELEASE_NOTES.md``, and ``RESULTS.md``.
  * Release asset filename/size/SHA-256 parity across ``MANIFEST.json`` and
    ``tests/_repo_common.py`` (and asset filename contains ``manifest["release"]``
    unless ``--allow-pending`` is passed).
  * Workflow ``-p "<pattern>"`` check in ``.github/workflows/tests.yml``:
    each pattern must match at least one test file that defines tests.

Usage:
    python -I scripts/check_hygiene.py [--root DIR] [--allow-pending]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

SCAN_DIRS = ("scripts", "bench", "proofs", "tests", "proxy", "benchmarks")
EXTENSIONS = {".py", ".ps1", ".sh"}
PUBLIC_DOC_FILES = ("README.md", "RELEASE_NOTES.md", "AGENTS.md")
SKIP_CONTEXT_DIRS = {".git", "llama.cpp"}
AGENTS_MAX_LINES = 70

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
PATCH_CHAIN_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*`([^`]+\.patch)`\s*\|\s*`([0-9a-f]{64})`\s*\|",
    re.MULTILINE,
)
README_PATCH_ROW_RE = re.compile(
    r"^(\d+)\.\s+(?:\[`([^`]+\.patch)`\]\([^)]+\)|`([^`]+\.patch)`)\s+\(`([0-9a-f]{64})`\)",
    re.MULTILINE,
)
PATCH_COUNT_RE = re.compile(r"(?<!\d)(\d+)\s+(?:audited\s+)?patches\b", re.IGNORECASE)
DIVIDER_RE = re.compile(r"^\s*\|?\s*:?-+\s*(?:\|\s*:?-+\s*)+\|?\s*$")
TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
VER_RE = re.compile(r"v\d+\.\d+\.\d+")
CURRENT_VER_HEADING_RE = re.compile(r"^###\s+Current\s+`?(v\d+\.\d+\.\d+)`?\b", re.IGNORECASE)
PROSE_BANNED_RE = re.compile(
    r"\b(?:real-world|flagship|cutting-edge|seamless|delve|game-changer|revolutionary|supercharge)\b",
    re.IGNORECASE,
)
BARE_ISSUE_RE = re.compile(r"(?<![A-Za-z0-9_&#])#\d+\b")
BARE_USER_RE = re.compile(r"(?<![A-Za-z0-9_.])@[A-Za-z][A-Za-z0-9-]*\b")
HEX_COLOR_RE = re.compile(r"(?<![A-Za-z0-9_])#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?\b")
PATCH_NUM_RE = re.compile(r"\bpatch(?:es)?\s+#\d+(?:\s*(?:,|and)\s*#\d+)*\b", re.IGNORECASE)
GH_REF_DOCS = (
    "README.md",
    "RELEASE_NOTES.md",
    "RESULTS.md",
    "SECURITY.md",
    "NOTICE.md",
    "bench/README.md",
    "benchmarks/h2h-agentic/README.md",
)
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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def count_lines(path: Path) -> int:
    return len(path.read_bytes().decode("utf-8", errors="replace").splitlines())


def iter_scanned_files(root: Path):
    found: dict[str, Path] = {}
    for rel_dir in SCAN_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for candidate in sorted(base.rglob("*")):
            if (not candidate.is_file() or candidate.is_symlink()
                    or "__pycache__" in candidate.parts
                    or candidate.suffix not in EXTENSIONS):
                continue
            found[candidate.relative_to(root).as_posix()] = candidate
    return [(rel, found[rel]) for rel in sorted(found)]


def waiver_for(rel: str) -> str | None:
    return WAIVERS.get(rel)


def iter_public_docs(root: Path) -> list[tuple[str, Path]]:
    found: dict[str, Path] = {}
    for name in PUBLIC_DOC_FILES:
        candidate = root / name
        if candidate.is_file():
            found[name] = candidate
    for candidate in sorted(root.rglob("CONTEXT.md")):
        if (not candidate.is_file() or candidate.is_symlink()
                or any(part in SKIP_CONTEXT_DIRS for part in candidate.parts)):
            continue
        found[candidate.relative_to(root).as_posix()] = candidate
    return [(rel, found[rel]) for rel in sorted(found)]


def _link_target(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("<") and ">" in raw:
        return raw[1:raw.index(">")]
    return raw.split()[0] if raw.split() else ""


def _strip_fragment(target: str) -> str:
    return target.split("#", 1)[0].split("?", 1)[0]


def check_public_docs(root: Path) -> list[str]:
    errors: list[str] = []
    for rel, path in iter_public_docs(root):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if rel == "AGENTS.md" and len(lines) > AGENTS_MAX_LINES:
            errors.append(f"AGENTS.md: {len(lines)} lines exceeds limit {AGENTS_MAX_LINES}")
        in_fence = False
        table_state = "none"  # none | active | split
        exp_cols: int | None = None
        for lineno, line in enumerate(lines, start=1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                table_state = "none"
                exp_cols = None
                continue
            if in_fence:
                continue
            s_strip = line.strip()
            if s_strip.startswith("|") and s_strip.endswith("|"):
                cols = len(re.findall(r"(?<!\\)\|", s_strip)) - 1
                if exp_cols is None:
                    exp_cols = cols
                elif cols != exp_cols:
                    errors.append(
                        f"{rel}:{lineno}: GFM table column count {cols} != {exp_cols} "
                        "(escape literal pipes inside cells as \\|)"
                    )
            else:
                exp_cols = None
            for match in LINK_RE.finditer(line):
                target = _link_target(match.group(1))
                if not target or target.lower().startswith(IGNORED_LINK_PREFIXES):
                    continue
                file_part = unquote(_strip_fragment(target))
                if file_part and not (path.parent / file_part).resolve().exists():
                    errors.append(f"{rel}:{lineno}: broken relative link: {target}")
            if DIVIDER_RE.match(line):
                previous = lines[lineno - 2] if lineno >= 2 else None
                if previous is not None and not previous.strip():
                    errors.append(f"{rel}:{lineno}: orphan markdown table divider: {line.strip()}")
                table_state = "active"
            elif TABLE_ROW_RE.match(line):
                nxt = lines[lineno] if lineno < len(lines) else ""
                if table_state == "split" and not DIVIDER_RE.match(nxt):
                    errors.append(f"{rel}:{lineno}: split markdown table row: {line.strip()}")
                    table_state = "active"
                elif table_state == "none" and DIVIDER_RE.match(nxt):
                    table_state = "active"
            elif line.lstrip().startswith("#") or re.match(r"^\s*---+\s*$", line):
                table_state = "none"
            elif table_state == "active":
                table_state = "split"
    return errors


def check_patch_count_consistency(root: Path) -> list[str]:
    """Verify patch counts agree across AGENTS.md, patches/CONTEXT.md, and disk."""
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


def check_patch_hunks(root: Path) -> list[str]:
    """Validate LF endings and exact unified-diff hunk line counts on all patches."""
    errors: list[str] = []
    pdir = root / "patches"
    if not pdir.is_dir():
        return ["patches/: missing"]
    for patch in sorted(pdir.glob("*.patch")):
        raw = patch.read_bytes()
        if b"\r\n" in raw or b"\r" in raw:
            errors.append(f"patches/{patch.name}: contains CR/CRLF line endings")
        lines = raw.decode("utf-8", errors="replace").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        i, cur_file = 0, "?"
        while i < len(lines):
            line = lines[i]
            if line.startswith("+++ "):
                cur_file = line[4:]
            m = HUNK_RE.match(line)
            if not m:
                i += 1
                continue
            old_exp = int(m.group(2)) if m.group(2) is not None else 1
            new_exp = int(m.group(4)) if m.group(4) is not None else 1
            old_cnt = new_cnt = 0
            start_ln = i + 1
            i += 1
            while i < len(lines):
                l = lines[i]
                if l.startswith(("@@ ", "diff --git ", "--- ", "+++ ")):
                    break
                if l.startswith("\\"):
                    i += 1
                    continue
                if l.startswith(" "):
                    old_cnt += 1
                    new_cnt += 1
                elif l.startswith("-"):
                    old_cnt += 1
                elif l.startswith("+"):
                    new_cnt += 1
                elif l == "":
                    errors.append(f"patches/{patch.name}:{i + 1}: bare empty line inside hunk ({cur_file})")
                    break
                else:
                    break
                i += 1
            if old_cnt != old_exp or new_cnt != new_exp:
                errors.append(
                    f"patches/{patch.name}:{start_ln} ({cur_file}): hunk count mismatch "
                    f"(header -{old_exp},+{new_exp}, actual -{old_cnt},+{new_cnt})"
                )
    return errors


def check_patch_parity(root: Path) -> list[str]:
    """7-way SHA-256/byte/order parity for patches/*.patch and patches/CONTEXT.md."""
    errors: list[str] = []
    pdir = root / "patches"
    ctx_path = pdir / "CONTEXT.md"
    manifest_path = root / "results" / "MANIFEST.json"
    common_path = root / "tests" / "_repo_common.py"
    ps1_path = root / "scripts" / "build.ps1"
    sh_path = root / "scripts" / "build.sh"
    readme_path = root / "README.md"
    for p in (ctx_path, manifest_path, common_path, ps1_path, sh_path, readme_path):
        if not p.is_file():
            errors.append(f"{p.relative_to(root).as_posix()}: missing")
    if errors:
        return errors

    disk_hashes: dict[str, tuple[int, str]] = {}
    for p in sorted(pdir.iterdir()):
        if p.is_file():
            data = p.read_bytes()
            disk_hashes[p.name] = (len(data), _sha256_bytes(data))
    patch_names_disk = sorted(k for k in disk_hashes if k.endswith(".patch"))

    # 1. patches/CONTEXT.md (normative order)
    ctx_rows = PATCH_CHAIN_ROW_RE.findall(ctx_path.read_text(encoding="utf-8"))
    order = [name for _n, name, _sha in ctx_rows]
    for _n, name, sha in ctx_rows:
        if name not in disk_hashes:
            errors.append(f"patches/CONTEXT.md: missing on disk: {name}")
        elif disk_hashes[name][1] != sha:
            errors.append(f"patches/CONTEXT.md: SHA mismatch for {name} ({sha} != {disk_hashes[name][1]})")

    # 2. results/MANIFEST.json (patches + patch_details, including CONTEXT.md)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_patches = manifest.get("patches", {})
    m_details = {d["file"]: d for d in manifest.get("patch_details", [])}
    if set(m_patches.keys()) != set(disk_hashes.keys()):
        errors.append("results/MANIFEST.json: patches keys do not match patches/ directory")
    if set(m_details.keys()) != set(disk_hashes.keys()):
        errors.append("results/MANIFEST.json: patch_details files do not match patches/ directory")
    for name, (nbytes, sha) in disk_hashes.items():
        if m_patches.get(name) != sha:
            errors.append(f"results/MANIFEST.json: patches[{name}] SHA mismatch")
        det = m_details.get(name)
        if det and (det.get("sha256") != sha or det.get("bytes") != nbytes):
            errors.append(f"results/MANIFEST.json: patch_details[{name}] digest/bytes mismatch")

    # 3. tests/_repo_common.py EXPECTED
    common_text = common_path.read_text(encoding="utf-8")
    expected_rows = re.findall(r'"patches/([^"]+\.patch)"\s*:\s*"([0-9a-f]{64})"', common_text)
    if sorted(n for n, _s in expected_rows) != patch_names_disk:
        errors.append("tests/_repo_common.py: EXPECTED patch keys do not match disk")
    for name, sha in expected_rows:
        if name in disk_hashes and disk_hashes[name][1] != sha:
            errors.append(f"tests/_repo_common.py: EXPECTED SHA mismatch for {name}")

    # 4. scripts/build.ps1 (apply order + SHA values)
    ps1_text = ps1_path.read_text(encoding="utf-8")
    ps1_apply_order = re.findall(r"applying\s+([A-Za-z0-9_.-]+\.patch)\.\.\.", ps1_text)
    if ps1_apply_order != order:
        errors.append(f"scripts/build.ps1: apply order mismatch ({ps1_apply_order} != {order})")
    for name in order:
        if name in disk_hashes and disk_hashes[name][1] not in ps1_text:
            errors.append(f"scripts/build.ps1: missing SHA for {name}")

    # 5. scripts/build.sh (PATCH_FILES + PATCH_SHAS exact order & values)
    sh_text = sh_path.read_text(encoding="utf-8")
    mf = re.search(r"PATCH_FILES=\((.*?)\)", sh_text, re.DOTALL)
    ms = re.search(r"PATCH_SHAS=\((.*?)\)", sh_text, re.DOTALL)
    if not mf or not ms:
        errors.append("scripts/build.sh: missing PATCH_FILES or PATCH_SHAS arrays")
    else:
        sh_files = [x.strip() for x in mf.group(1).split() if x.strip()]
        sh_shas = [x.strip() for x in ms.group(1).split() if x.strip()]
        if sh_files != order:
            errors.append(f"scripts/build.sh: PATCH_FILES order mismatch ({sh_files} != {order})")
        if len(sh_shas) != len(sh_files):
            errors.append("scripts/build.sh: PATCH_SHAS length does not match PATCH_FILES")
        else:
            for name, sha in zip(sh_files, sh_shas):
                if name in disk_hashes and disk_hashes[name][1] != sha:
                    errors.append(f"scripts/build.sh: SHA mismatch for {name}")

    # 6. README.md numbered patch list (order + SHA)
    readme_rows = [
        (n, linked or plain, sha)
        for n, linked, plain, sha in README_PATCH_ROW_RE.findall(readme_path.read_text(encoding="utf-8"))
    ]
    readme_nums = [int(n) for n, _name, _sha in readme_rows]
    readme_order = [name for _n, name, _sha in readme_rows]
    if readme_nums != list(range(1, len(readme_rows) + 1)):
        errors.append(f"README.md: patch list numbers {readme_nums} are not sequential from 1")
    if readme_order != order:
        errors.append(f"README.md: patch list order mismatch ({readme_order} != {order})")
    for _n, name, sha in readme_rows:
        if name in disk_hashes and disk_hashes[name][1] != sha:
            errors.append(f"README.md: SHA mismatch for {name}")
    return errors


def check_version_parity(root: Path) -> list[str]:
    """Single-source release version parity across manifest, tests, and top docs."""
    errors: list[str] = []
    manifest_path = root / "results" / "MANIFEST.json"
    if not manifest_path.is_file():
        return ["results/MANIFEST.json: missing"]
    ver = json.loads(manifest_path.read_text(encoding="utf-8")).get("release", "")
    if not VER_RE.fullmatch(ver):
        return [f"results/MANIFEST.json: invalid release string {ver!r}"]

    def _check_match(rel: str, pattern: str, label: str) -> None:
        p = root / rel
        if not p.is_file():
            errors.append(f"{rel}: missing")
            return
        m = re.search(pattern, p.read_text(encoding="utf-8"), re.MULTILINE)
        if not m:
            errors.append(f"{rel}: missing {label}")
        elif m.group(1) != ver:
            errors.append(f"{rel}: {label} is {m.group(1)}, expected {ver}")

    _check_match("tests/_repo_common.py", r'"release"\s*:\s*"(v\d+\.\d+\.\d+)"', "EXPECTED_RELEASE['release']")
    _check_match("AGENTS.md", r"Release:\s*`(v\d+\.\d+\.\d+)`", "Release: line")
    _check_match("README.md", r"Stay on `glimmer-turbo-win` \(`(v\d+\.\d+\.\d+)`\)", "README version")
    _check_match("RELEASE_NOTES.md", r"^# glimmer-turbo-win (v\d+\.\d+\.\d+) Release Notes$", "top heading")
    _check_match("RESULTS.md", r"^# Measured Results .*\((v\d+\.\d+\.\d+)\b", "top heading")
    return errors


def _load_expected_release(common_path: Path) -> tuple[dict | None, str | None]:
    try:
        tree = ast.parse(common_path.read_text(encoding="utf-8"), filename=str(common_path))
    except (OSError, SyntaxError) as exc:
        return None, f"tests/_repo_common.py: failed to parse: {exc}"
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EXPECTED_RELEASE":
                    try:
                        val = ast.literal_eval(node.value)
                    except (ValueError, TypeError) as exc:
                        return None, f"tests/_repo_common.py: EXPECTED_RELEASE is not a literal dict: {exc}"
                    if not isinstance(val, dict):
                        return None, "tests/_repo_common.py: EXPECTED_RELEASE is not a dict"
                    return val, None
    return None, "tests/_repo_common.py: missing EXPECTED_RELEASE"


def check_release_asset_parity(root: Path, allow_pending: bool = False) -> list[str]:
    """Verify binary/runtime release asset filename, size, and SHA-256 parity."""
    errors: list[str] = []
    manifest_path = root / "results" / "MANIFEST.json"
    common_path = root / "tests" / "_repo_common.py"
    if not manifest_path.is_file():
        return ["results/MANIFEST.json: missing"]
    if not common_path.is_file():
        return ["tests/_repo_common.py: missing"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exp, err = _load_expected_release(common_path)
    if err or exp is None:
        return [err or "tests/_repo_common.py: missing EXPECTED_RELEASE"]

    rel_ver = manifest.get("release", "")
    m_file = manifest.get("binary_asset_file")
    m_rel_asset = manifest.get("binaries_release_asset")
    e_asset = exp.get("asset")
    e_local = exp.get("local_file")
    names = [m_file, m_rel_asset, e_asset, e_local]
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != 1:
        errors.append(
            "release asset filename mismatch: "
            f"MANIFEST.binary_asset_file={m_file!r}, "
            f"MANIFEST.binaries_release_asset={m_rel_asset!r}, "
            f"EXPECTED_RELEASE.asset={e_asset!r}, "
            f"EXPECTED_RELEASE.local_file={e_local!r}"
        )

    m_bytes, e_bytes = manifest.get("binary_asset_bytes"), exp.get("bytes")
    if not isinstance(m_bytes, int) or m_bytes != e_bytes:
        errors.append(f"binary asset bytes mismatch: MANIFEST={m_bytes!r} != EXPECTED_RELEASE={e_bytes!r}")

    m_sha, e_sha = manifest.get("binary_asset_sha256"), exp.get("sha256")
    if not isinstance(m_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", m_sha) or m_sha != e_sha:
        errors.append(f"binary asset sha256 mismatch: MANIFEST={m_sha!r} != EXPECTED_RELEASE={e_sha!r}")

    r_names = [manifest.get("runtime_asset_file"), exp.get("runtime_asset"), exp.get("runtime_local_file")]
    if any(r_names):
        if not all(isinstance(n, str) and n for n in r_names) or len(set(r_names)) != 1:
            errors.append(
                "runtime asset filename mismatch: "
                f"MANIFEST.runtime_asset_file={r_names[0]!r}, "
                f"EXPECTED_RELEASE.runtime_asset={r_names[1]!r}, "
                f"EXPECTED_RELEASE.runtime_local_file={r_names[2]!r}"
            )
        mr_bytes, er_bytes = manifest.get("runtime_asset_bytes"), exp.get("runtime_bytes")
        if not isinstance(mr_bytes, int) or mr_bytes != er_bytes:
            errors.append(f"runtime asset bytes mismatch: MANIFEST={mr_bytes!r} != EXPECTED_RELEASE={er_bytes!r}")
        mr_sha, er_sha = manifest.get("runtime_asset_sha256"), exp.get("runtime_sha256")
        if not isinstance(mr_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", mr_sha) or mr_sha != er_sha:
            errors.append(f"runtime asset sha256 mismatch: MANIFEST={mr_sha!r} != EXPECTED_RELEASE={er_sha!r}")

    if not allow_pending and isinstance(rel_ver, str) and rel_ver and isinstance(m_file, str):
        if rel_ver not in m_file:
            errors.append(
                f"results/MANIFEST.json: binary_asset_file {m_file!r} does not contain release {rel_ver!r} "
                "(pass --allow-pending only before CI publishes the tagged archive)"
            )
    return errors


def check_workflow_test_patterns(root: Path) -> list[str]:
    """Ensure every unittest discover `-p` pattern in tests.yml matches test-bearing files."""
    errors: list[str] = []
    wf = root / ".github" / "workflows" / "tests.yml"
    tests_dir = root / "tests"
    if not wf.is_file():
        return [".github/workflows/tests.yml: missing"]
    if not tests_dir.is_dir():
        return ["tests/: missing"]
    text = wf.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for m in re.finditer(r'\bdiscover\b[^\n]*?\s-p\s+(?:"([^"]+)"|\'([^\']+)\'|(\S+))', line):
            pat = m.group(1) or m.group(2) or m.group(3)
            matches = sorted(p for p in tests_dir.glob(pat) if p.is_file())
            if not matches:
                errors.append(f".github/workflows/tests.yml:{lineno}: -p {pat!r} matches 0 files in tests/")
                continue
            has_tests = any(
                re.search(r"^\s*def test_|unittest\.TestCase", p.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
                for p in matches
            )
            if not has_tests:
                names = ", ".join(p.name for p in matches)
                errors.append(
                    f".github/workflows/tests.yml:{lineno}: -p {pat!r} matched [{names}] "
                    "but none define unittest test methods"
                )
    return errors


def check_readme_linked_paths(root: Path) -> list[str]:
    """Ensure tracked repository paths referenced in README.md prose/tables are linked."""
    readme = root / "README.md"
    if not readme.is_file():
        return ["README.md: missing"]
    errors: list[str] = []
    repo_path_re = re.compile(
        r"(?:scripts|patches|bench|benchmarks|proofs|results|tests|config|proxy|\.github)/[A-Za-z0-9_.*-]*|"
        r"\b(?:AGENTS|RELEASE_NOTES|RESULTS|NOTICE|LICENSE|CITATION)\.(?:md|cff)\b"
    )
    in_fence = False
    for lineno, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        stripped = re.sub(r"\[!\[[^\]]*\]\([^)]*(?:\([^)]*\)[^)]*)*\)\]\([^)]*\)", "", line)
        stripped = re.sub(r"\[[^\]]*\]\([^\)]*\)", "", stripped)
        stripped = re.sub(r"<[^>]+>", "", stripped)
        stripped = re.sub(r"`[^`]*\s[^`]*`", "", stripped)
        for m in repo_path_re.finditer(stripped):
            tok = m.group(0).rstrip(".,;:")
            if "*" in tok:
                continue
            if (root / tok.rstrip("/")).exists():
                errors.append(f"README.md:{lineno}: unlinked repo path {tok!r} (use a relative link)")
    return errors


def check_readme_prose(root: Path) -> list[str]:
    """Flag stale '### Current vX.Y.Z' headings, WP:SIGNS words, and callout '?' hooks."""
    readme = root / "README.md"
    manifest_path = root / "results" / "MANIFEST.json"
    if not readme.is_file():
        return ["README.md: missing"]
    expected_ver = ""
    if manifest_path.is_file():
        expected_ver = json.loads(manifest_path.read_text(encoding="utf-8")).get("release", "")
    errors: list[str] = []
    in_fence = False
    before_h2 = True
    for lineno, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if s.startswith("## "):
            before_h2 = False
        m_cur = CURRENT_VER_HEADING_RE.match(s)
        if m_cur and expected_ver and m_cur.group(1) != expected_ver:
            errors.append(
                f"README.md:{lineno}: stale heading version {m_cur.group(1)} != {expected_ver}"
            )
        plain = re.sub(r"`[^`]*`", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line))
        for m_word in PROSE_BANNED_RE.finditer(plain):
            errors.append(f"README.md:{lineno}: promotional phrasing {m_word.group(0)!r}")
        if before_h2 and s.startswith(">") and "?" in plain:
            errors.append(f"README.md:{lineno}: rhetorical '?' hook in top callout blockquote")
    return errors


def _strip_for_gh_ref_scan(line: str) -> str:
    """Strip fences, code spans, markdown links, HTML tags, URLs, hex colors, and patch numbers."""
    stripped = line.lstrip()
    if stripped.startswith("#"):
        line = re.sub(r"^\s*#+\s*", lambda m: " " * len(m.group(0)), line)
    out = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)
    out = re.sub(
        r"\[!\[[^\]]*\]\([^)]*(?:\([^)]*\)[^)]*)*\)\]\([^)]*\)",
        lambda m: " " * len(m.group(0)),
        out,
    )
    out = re.sub(r"\[[^\]]*\]\([^)]*\)", lambda m: " " * len(m.group(0)), out)
    out = re.sub(r"<[^>]+>", lambda m: " " * len(m.group(0)), out)
    out = re.sub(r"https?://\S+", lambda m: " " * len(m.group(0)), out)
    out = HEX_COLOR_RE.sub(lambda m: " " * len(m.group(0)), out)
    # Handle "patches #16 (note) and #17" before stripping simple "patch(es) #N" sequences.
    out = re.sub(
        r"\bpatches\s+#\d+\s*\([^)]*\)\s*(?:,|and)\s*#\d+\b",
        lambda m: " " * len(m.group(0)),
        out,
        flags=re.IGNORECASE,
    )
    out = PATCH_NUM_RE.sub(lambda m: " " * len(m.group(0)), out)
    return out


def find_unlinked_gh_refs(text: str, rel: str) -> list[str]:
    """Return error strings for bare unlinked `#N` or `@username` references."""
    errors: list[str] = []
    in_fence = False
    fence_ch = ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            ch = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_ch = ch
            elif stripped.startswith(fence_ch):
                in_fence = False
            continue
        if in_fence:
            continue
        cleaned = _strip_for_gh_ref_scan(line)
        for m in BARE_ISSUE_RE.finditer(cleaned):
            errors.append(
                f"{rel}:{lineno}: bare unlinked issue/PR reference {m.group(0)!r} "
                "(GitHub does not autolink #N in public docs; link it explicitly)"
            )
        for m in BARE_USER_RE.finditer(cleaned):
            errors.append(
                f"{rel}:{lineno}: bare unlinked @username reference {m.group(0)!r} "
                "(link it to https://github.com/<user>)"
            )
    return errors


def check_unlinked_gh_refs(root: Path) -> list[str]:
    """Reject bare `#N` and `@username` refs across public markdown docs."""
    errors: list[str] = []
    for rel in GH_REF_DOCS:
        p = root / rel
        if p.is_file():
            errors.extend(find_unlinked_gh_refs(p.read_text(encoding="utf-8", errors="replace"), rel))
    return errors


def _report_gate(label: str, detail: str, errors: list[str]) -> None:
    print(f"{label}: {detail}")
    for error in errors:
        print(f"  {error}")
    print(f"{label}: {'FAIL (' + str(len(errors)) + ' error(s))' if errors else 'OK'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (default: parent of this script's directory)",
    )
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="allow binary_asset_file to lag behind manifest['release'] before CI publishes a tag",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    rows = [(rel, count_lines(path)) for rel, path in iter_scanned_files(root)]
    over_target = [(rel, n) for rel, n in rows if n > TARGET_LINES]
    over_warn = [(rel, n) for rel, n in rows if n > WARN_LINES]
    over_hard = [(rel, n) for rel, n in rows if n > HARD_FAIL_LINES]
    unwaived_hard = [(rel, n) for rel, n in over_hard if waiver_for(rel) is None]

    print(f"hygiene: scanned {len(rows)} files under {root} "
          f"(target <={TARGET_LINES}, warn >{WARN_LINES}, hard-fail >{HARD_FAIL_LINES})")
    print(f"over target (>{TARGET_LINES}): {len(over_target)}")
    for rel, n in over_target:
        print(f"  {n:>5}  {rel}")
    print(f"over warn threshold (>{WARN_LINES}): {len(over_warn)}")
    for rel, n in over_warn:
        print(f"  {n:>5}  {rel}  [{'WAIVED' if waiver_for(rel) else 'WARN'}]")
    print(f"over hard-fail threshold (>{HARD_FAIL_LINES}): {len(over_hard)}")
    for rel, n in over_hard:
        j = waiver_for(rel)
        print(f"  {n:>5}  {rel}  [{'WAIVED: ' + j if j else 'HARD FAIL'}]")
    print(f"summary: {len(rows)} scanned, {len(over_target)} over {TARGET_LINES}, "
          f"{len(over_warn)} over {WARN_LINES}, {len(over_hard)} over {HARD_FAIL_LINES} "
          f"({len(unwaived_hard)} unwaived)")

    gates = [
        ("public-docs", f"checked {len(iter_public_docs(root))} files", check_public_docs(root)),
        ("patch-count", "checked AGENTS.md, patches/CONTEXT.md, patches/*.patch", check_patch_count_consistency(root)),
        ("patch-hunks", "checked unified diff hunk counts and LF endings", check_patch_hunks(root)),
        ("patch-parity", "checked 7-way SHA-256/byte/order parity", check_patch_parity(root)),
        ("version-parity", "checked release version across 6 surfaces", check_version_parity(root)),
        ("release-assets", "checked MANIFEST.json and _repo_common.py release asset parity",
         check_release_asset_parity(root, allow_pending=args.allow_pending)),
        ("workflow-tests", "checked .github/workflows/tests.yml -p patterns", check_workflow_test_patterns(root)),
        ("readme-paths", "checked README.md tracked paths are linked", check_readme_linked_paths(root)),
        ("readme-prose", "checked README.md headings, prose tone, and callouts", check_readme_prose(root)),
        ("gh-refs", f"checked {len(GH_REF_DOCS)} public docs for bare #N/@user refs", check_unlinked_gh_refs(root)),
    ]
    failed = []
    if unwaived_hard:
        failed.append("line-budget")
    for label, detail, errs in gates:
        _report_gate(label, detail, errs)
        if errs:
            failed.append(label)
    if failed:
        print(f"hygiene: FAIL ({', '.join(failed)})")
        return 1
    print("hygiene: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
