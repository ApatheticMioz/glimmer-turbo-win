"""Recorder, section runner and initial report construction."""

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

from .core import SCHEMA_VERSION, SCRIPT_VERSION, _log, now_iso, rnum, write_json_atomic
from .hardware import HwTracker, hw_pair, read_hw_snapshot, skipped_hw_snapshot

# ============================================================================
# Recorder with incremental atomic JSON writes
# ============================================================================

class Recorder:
    def __init__(self, out_path: Path, report: dict[str, Any], telemetry_enabled: bool):
        self.out_path = out_path
        self.report = report
        self.metrics: dict[str, Any] = {}
        self.errors: list[dict[str, Any]] = []
        self.hw = HwTracker(telemetry_enabled)
        self.telemetry_enabled = telemetry_enabled

    def snapshot(self, tag: str) -> dict[str, Any]:
        snap = read_hw_snapshot() if self.telemetry_enabled else skipped_hw_snapshot()
        snap["tag"] = tag
        self.hw.record(snap, tag)
        return snap

    def note_error(self, section: str, message: Any) -> None:
        msg = str(message)[:800]
        self.errors.append({"section": section, "message": msg, "at": now_iso()})

    def merge_metrics(self, prefix: str, values: dict[str, Any]) -> None:
        for key, val in values.items():
            if val is None:
                continue
            if isinstance(val, (bool, int, float, str)):
                self.metrics[f"{prefix}.{key}"] = val

    def save(self) -> None:
        self.report["updated_at"] = now_iso()
        hw_sum = self.hw.summary()
        self.report["hardware"] = hw_sum
        for k, v in hw_sum.get("metrics", {}).items():
            if v is not None:
                self.metrics[f"hw.{k}"] = v
        self.report["metrics"] = dict(sorted(self.metrics.items()))
        self.report["errors"] = list(self.errors)
        write_json_atomic(self.out_path, self.report)

def _ensure_path(root: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    cur = root
    for key in path:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    return cur

def run_section(
    rec: Recorder,
    key_path: tuple[str, ...],
    fn: Callable[[Recorder, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    tag = ".".join(key_path)
    _log(f"[{tag}] start")
    before = rec.snapshot(tag + ":before")
    t0 = time.perf_counter()
    try:
        result = fn(rec, before)
    except Exception as exc:
        tb = traceback.format_exc(limit=8)
        rec.note_error(tag, f"{type(exc).__name__}: {exc}")
        result = {"error": f"{type(exc).__name__}: {exc}", "traceback": tb}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    after = rec.snapshot(tag + ":after")
    if not isinstance(result, dict):
        result = {"value": result}
    result["section_elapsed_ms"] = rnum(elapsed_ms, 2)
    result["hw"] = hw_pair(before, after)
    metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    rec.merge_metrics(tag, metrics)
    if result.get("error") and not any(e.get("section") == tag for e in rec.errors):
        rec.note_error(tag, result["error"])
    parent = _ensure_path(rec.report["sections"], key_path[:-1])
    parent[key_path[-1]] = result
    status = "error" if result.get("error") else "ok"
    _log(f"[{tag}] {status} elapsed={elapsed_ms / 1000.0:.2f}s")
    rec.save()
    return result

def _make_initial_report(args: argparse.Namespace, base_url: str, run_nonce: str) -> dict[str, Any]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "meta": {
            "label": args.label or f"{args.mode}-{ts}",
            "mode": args.mode,
            "model": args.model,
            "url": base_url,
            "run_nonce": run_nonce,
            "seed": args.seed,
            "max_n": args.max_n,
            "timeout_s": args.timeout,
            "telemetry_enabled": not args.no_telemetry,
            "no_think_quality": bool(getattr(args, "no_think_quality", True)),
            "server_pid": args.server_pid,
            "check_vision_ready": bool(getattr(args, "check_vision_ready", False)),
            "started_at": now_iso(),
            "finished_at": None,
            "wall_s": None,
            "argv": list(sys.argv),
        },
        "preflight": {},
        "sections": {},
        "hardware": {},
        "metrics": {},
        "errors": [],
        "status": "running",
        "updated_at": now_iso(),
    }
