"""Numeric, JSON and logging helpers shared by every fast_roi module."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import random
import re
import secrets
import socket
import ssl
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCRIPT_VERSION = "1.1.0"

SCHEMA_VERSION = "fast_roi_bench/1.0"

NO_THINK_CHAT_TEMPLATE_KWARGS: dict[str, Any] = {
    "reasoning_effort": "none",
    "no_think": True,
}

# ============================================================================
# Small utilities
# ============================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _finite_num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f

def rnum(v: Any, nd: int = 4) -> float | None:
    f = _finite_num(v)
    return round(f, nd) if f is not None else None

def rint(v: Any) -> int | None:
    f = _finite_num(v)
    return int(round(f)) if f is not None else None

def clean_json(obj: Any) -> Any:
    """Replace non-finite floats so json.dumps always emits valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj

def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    data = json.dumps(clean_json(obj), ensure_ascii=False, indent=2, allow_nan=False)
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()

def percentile(values: list[float], pct: float) -> float | None:
    vals = sorted(float(v) for v in values if _finite_num(v) is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

def mean_or_none(values: list[float]) -> float | None:
    vals = [float(v) for v in values if _finite_num(v) is not None]
    return statistics.fmean(vals) if vals else None

def _log(msg: str) -> None:
    print(msg, flush=True)
