"""Soak stability gate."""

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

from .client import post_json, post_sse
from .payloads import make_synthetic_png
from .telemetry import sample_gpu_vram_mib, sample_host_rss_mib, sample_wddm_memory_mib

# ============================================================================
# Gate 6: Memory Leak / Churn Soak
# ============================================================================

def gate_soak(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    iters = max(3, int(args.soak_iters))
    png_b64 = base64.b64encode(make_synthetic_png(128)).decode("ascii")

    vram_cold = sample_gpu_vram_mib()
    rss_cold = sample_host_rss_mib(args.engine_pid)
    wddm_cold = sample_wddm_memory_mib(args.engine_pid)
    samples = []
    errors = 0
    error_details: list[dict[str, Any]] = []

    def _run_soak_step(step_tag: str | int, kind: str) -> None:
        nonlocal errors
        nonce = hashlib.sha256(f"soak-{step_tag}-{time.time()}".encode()).hexdigest()[:8]
        try:
            if kind == "text":
                r = post_sse(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": f"[{nonce}] Write one sentence about soak cycle {step_tag}."}],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                })
                if not r["sse_valid"]:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": r.get("error") or f"sse_valid=false finish={r.get('finish_reason')}"})
            elif kind == "vision":
                r = post_json(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": f"[{nonce}] Identify colors in image."},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64}},
                    ]}],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                    "stream": False,
                })
                if r["http_status"] != 200:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": f"http_status={r['http_status']}"})
                elif not (str(r.get("content") or "").strip() or str(r.get("reasoning") or "").strip()):
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": "empty vision response content"})
                elif r.get("finish_reason") is None:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": "vision response missing finish_reason"})
            else:
                r = post_sse(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": f"[{nonce}] Call ping."}],
                    "tools": [{
                        "type": "function",
                        "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": {}}},
                    }],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                })
                if not r["sse_valid"]:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": r.get("error") or f"sse_valid=false tool_json_valid={r.get('tool_json_valid')} finish={r.get('finish_reason')}"})
        except Exception as exc:
            errors += 1
            error_details.append({"step": step_tag, "kind": kind, "error": f"{type(exc).__name__}: {exc}"})

    # Warm up one full (text, vision, tool) cycle before capturing steady-state baseline
    # so one-time lazy page-faulting of mmproj host weights does not mask or spoof leak slopes.
    for w_idx, w_kind in enumerate(("text", "vision", "tool")):
        _run_soak_step(f"warmup_{w_idx}", w_kind)

    vram_base = sample_gpu_vram_mib()
    rss_base = sample_host_rss_mib(args.engine_pid)
    wddm_base = sample_wddm_memory_mib(args.engine_pid)

    for i in range(iters):
        kind = ("text", "vision", "tool")[i % 3]
        _run_soak_step(i, kind)

        if i % max(1, iters // 5) == 0 or i == iters - 1:
            samples.append({
                "iter": i,
                "vram": sample_gpu_vram_mib(),
                "rss": sample_host_rss_mib(args.engine_pid),
            })

    vram_end = sample_gpu_vram_mib()
    rss_end = sample_host_rss_mib(args.engine_pid)
    wddm_end = sample_wddm_memory_mib(args.engine_pid)
    allow_missing = bool(getattr(args, "allow_missing_telemetry", False))

    vram_delta = None
    warmup_vram_delta = None
    max_sample_vram_delta = None
    warmup_vram_ok = allow_missing
    if vram_cold and vram_base:
        warmup_vram_delta = round(vram_base["vram_used_mib"] - vram_cold["vram_used_mib"], 2)
        warmup_vram_ok = warmup_vram_delta <= args.vram_tol_mib
    elif not allow_missing:
        warmup_vram_ok = False
    if vram_base and vram_end:
        vram_delta = round(vram_end["vram_used_mib"] - vram_base["vram_used_mib"], 2)
        sample_vram_deltas = [
            s["vram"]["vram_used_mib"] - vram_base["vram_used_mib"]
            for s in samples if s.get("vram")
        ]
        max_sample_vram_delta = round(max([vram_delta, *sample_vram_deltas]), 2)
        vram_ok = (vram_delta <= args.vram_tol_mib) and (max_sample_vram_delta <= args.vram_tol_mib)
    else:
        vram_ok = allow_missing
        if not allow_missing:
            errors += 1
            error_details.append({"step": "telemetry", "kind": "vram", "error": "nvidia-smi VRAM telemetry unavailable (zero-fallback)"})

    rss_delta = None
    max_sample_rss_delta = None
    if args.engine_pid is not None and rss_base and rss_end:
        rss_delta = round(rss_end["working_set_mib"] - rss_base["working_set_mib"], 2)
        sample_rss_deltas = [
            s["rss"]["working_set_mib"] - rss_base["working_set_mib"]
            for s in samples if s.get("rss")
        ]
        max_sample_rss_delta = round(max([rss_delta, *sample_rss_deltas]), 2)
        rss_ok = (rss_delta <= args.rss_tol_mib) and (max_sample_rss_delta <= args.rss_tol_mib)
    else:
        rss_ok = allow_missing
        if not allow_missing:
            errors += 1
            err_msg = "engine_pid is required for gate_soak host RSS sampling (zero-fallback)" if args.engine_pid is None else "host RSS telemetry unavailable for engine_pid"
            error_details.append({"step": "telemetry", "kind": "rss", "error": err_msg})

    warmup_rss_delta = None
    if rss_cold and rss_base:
        warmup_rss_delta = round(rss_base["working_set_mib"] - rss_cold["working_set_mib"], 2)

    passed = (errors == 0) and vram_ok and rss_ok and warmup_vram_ok
    return {
        "passed": passed,
        "iterations": iters,
        "errors": errors,
        "error_details": error_details[:20],
        "vram_delta_mib": vram_delta,
        "max_sample_vram_delta_mib": max_sample_vram_delta,
        "warmup_vram_delta_mib": warmup_vram_delta,
        "warmup_vram_ok": warmup_vram_ok,
        "vram_ok": vram_ok,
        "rss_delta_mib": rss_delta,
        "max_sample_rss_delta_mib": max_sample_rss_delta,
        "rss_ok": rss_ok,
        "warmup_rss_delta_mib": warmup_rss_delta,
        "wddm_cold": wddm_cold,
        "wddm_base": wddm_base,
        "wddm_end": wddm_end,
        "samples": samples,
    }
