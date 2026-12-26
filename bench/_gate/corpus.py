"""Real-corpus loader and control-token leak pattern."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

# One level deeper than the former monolith: resolve to bench/ itself.
HERE = Path(__file__).resolve().parent.parent

CONTROL_LEAK_RE = re.compile(r"<atem:|<\|(?:im_start|im_end|endoftext|tool_call)\|?>", re.I)

_REAL_CORPUS_CACHE: list[tuple[str, str]] | None = None

def _load_real_corpus() -> list[tuple[str, str]]:
    global _REAL_CORPUS_CACHE
    if _REAL_CORPUS_CACHE is not None:
        return _REAL_CORPUS_CACHE
    repo_root = HERE.parent.parent
    candidates = [
        repo_root / "engines" / "glimmer-forge" / "src",
        repo_root / "engines" / "glimmer-forge" / "cuda",
        repo_root / "research" / "repos" / "glimmer-turbo-win-clean" / "scripts",
        HERE,
    ]
    out: list[tuple[str, str]] = []
    for d in candidates:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".rs", ".cu", ".cuh", ".py", ".ps1", ".sh"}:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            # Strip control token literals from source excerpts so prose echo isn't flagged
            clean = CONTROL_LEAK_RE.sub("", txt)
            if len(clean) >= 300:
                out.append((p.name, clean))
    if not out:
        raise RuntimeError(f"Zero real repository source files found under {repo_root}")
    _REAL_CORPUS_CACHE = out
    return out
