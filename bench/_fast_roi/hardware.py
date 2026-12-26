"""Read-only nvidia-smi hardware telemetry and HwTracker."""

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

from .core import _finite_num, rnum

EXPECTED_POWER_LIMIT_W = 262.5

HW_FIELDS = (
    "power_limit_w",
    "power_draw_w",
    "vram_used_mib",
    "vram_free_mib",
    "sm_clock_mhz",
    "mem_clock_mhz",
    "temp_c",
)

# ============================================================================
# Read-only hardware telemetry (never changes clocks / power limits)
# ============================================================================

def _parse_hw_value(token: str) -> float | None:
    token = token.strip()
    if not token or token.upper().startswith("[N/A") or token.upper() == "N/A":
        return None
    try:
        return float(token)
    except ValueError:
        return None

def read_hw_snapshot(nvidia_smi: str = "nvidia-smi") -> dict[str, Any]:
    ts = time.time()
    cmd = [
        nvidia_smi,
        "--query-gpu=power.limit,power.draw,memory.used,memory.free,"
        "clocks.sm,clocks.mem,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        cp = subprocess.run(
            cmd, capture_output=True, text=True, timeout=8, check=False, **kwargs
        )
    except FileNotFoundError:
        return {"ok": False, "ts": ts, "error": f"{nvidia_smi} not found"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "ts": ts, "error": "nvidia-smi timeout"}
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"ok": False, "ts": ts, "error": f"{type(exc).__name__}: {exc}"}
    line = next((ln.strip() for ln in cp.stdout.splitlines() if ln.strip()), "")
    if cp.returncode != 0 or not line:
        err = (cp.stderr or cp.stdout or "").strip()[:240]
        return {
            "ok": False,
            "ts": ts,
            "error": f"nvidia-smi rc={cp.returncode}: {err}",
        }
    fields = [_parse_hw_value(p) for p in line.split(",")]
    if len(fields) < len(HW_FIELDS):
        return {"ok": False, "ts": ts, "error": f"unexpected nvidia-smi row: {line[:200]}"}
    snap: dict[str, Any] = {"ok": True, "ts": ts}
    for key, val in zip(HW_FIELDS, fields[: len(HW_FIELDS)]):
        snap[key] = rnum(val, 3)
    return snap

def skipped_hw_snapshot() -> dict[str, Any]:
    return {"ok": False, "skipped": True, "ts": time.time(), "error": "telemetry disabled"}

def hw_pair(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"before": before, "after": after, "delta": {}}
    for k in HW_FIELDS:
        b, a = _finite_num(before.get(k)), _finite_num(after.get(k))
        out["delta"][k] = rnum(a - b, 3) if (a is not None and b is not None) else None
    limits = [
        v for v in (_finite_num(before.get("power_limit_w")), _finite_num(after.get("power_limit_w")))
        if v is not None
    ]
    if len(limits) == 2:
        out["power_limit_stable"] = abs(limits[0] - limits[1]) <= 0.05
        out["power_limit_expected_262_5"] = all(
            abs(v - EXPECTED_POWER_LIMIT_W) <= 0.6 for v in limits
        )
    else:
        out["power_limit_stable"] = None
        out["power_limit_expected_262_5"] = None
    return out

class HwTracker:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.snapshot_count = 0
        self.ok_snapshot_count = 0
        self.peak_vram_used_mib: float | None = None
        self.min_vram_free_mib: float | None = None
        self.max_power_draw_w: float | None = None
        self.max_temp_c: float | None = None
        self.power_limit_values: list[float] = []
        self.snapshots_ok: list[str] = []
        self.errors: list[str] = []

    def record(self, snap: dict[str, Any], tag: str) -> None:
        self.snapshot_count += 1
        if not snap.get("ok"):
            if self.enabled and len(self.errors) < 8:
                self.errors.append(f"{tag}: {snap.get('error', 'unknown')}")
            return
        self.ok_snapshot_count += 1
        if len(self.snapshots_ok) < 64:
            self.snapshots_ok.append(tag)
        used = _finite_num(snap.get("vram_used_mib"))
        free = _finite_num(snap.get("vram_free_mib"))
        pwr = _finite_num(snap.get("power_draw_w"))
        temp = _finite_num(snap.get("temp_c"))
        lim = _finite_num(snap.get("power_limit_w"))
        if used is not None:
            self.peak_vram_used_mib = used if self.peak_vram_used_mib is None else max(self.peak_vram_used_mib, used)
        if free is not None:
            self.min_vram_free_mib = free if self.min_vram_free_mib is None else min(self.min_vram_free_mib, free)
        if pwr is not None:
            self.max_power_draw_w = pwr if self.max_power_draw_w is None else max(self.max_power_draw_w, pwr)
        if temp is not None:
            self.max_temp_c = temp if self.max_temp_c is None else max(self.max_temp_c, temp)
        if lim is not None:
            self.power_limit_values.append(lim)

    def summary(self) -> dict[str, Any]:
        limits = sorted(set(round(v, 3) for v in self.power_limit_values))
        limit_ok: bool | None = None
        if limits:
            limit_ok = all(abs(v - EXPECTED_POWER_LIMIT_W) <= 0.6 for v in limits)
        stable: bool | None = None
        if len(limits) >= 1 and self.power_limit_values:
            stable = (max(self.power_limit_values) - min(self.power_limit_values)) <= 0.05
        metrics = {
            "peak_vram_used_mib": rnum(self.peak_vram_used_mib, 2),
            "min_vram_free_mib": rnum(self.min_vram_free_mib, 2),
            "max_power_draw_w": rnum(self.max_power_draw_w, 2),
            "max_temp_c": rnum(self.max_temp_c, 2),
            "power_limit_w": limits[0] if len(limits) == 1 else (rnum(max(limits), 2) if limits else None),
            "power_limit_ok": (1 if limit_ok else 0) if limit_ok is not None else None,
        }
        return {
            "telemetry_enabled": self.enabled,
            "expected_power_limit_w": EXPECTED_POWER_LIMIT_W,
            "snapshot_count": self.snapshot_count,
            "ok_snapshot_count": self.ok_snapshot_count,
            "peak_vram_used_mib": metrics["peak_vram_used_mib"],
            "min_vram_free_mib": metrics["min_vram_free_mib"],
            "max_power_draw_w": metrics["max_power_draw_w"],
            "max_temp_c": metrics["max_temp_c"],
            "power_limit_values_w": limits,
            "power_limit_ok_262_5w": limit_ok,
            "power_limit_stable": stable,
            "errors": self.errors,
            "metrics": metrics,
        }
