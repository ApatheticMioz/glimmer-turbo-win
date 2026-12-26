"""Asymmetric prefill/decode gate."""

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

from .client import post_sse
from .payloads import deterministic_filler

# ============================================================================
# Gate 4: Asymmetric Concurrency & Starvation (SRPF / Client SSE Timestamps)
# ============================================================================

def gate_asymmetric(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    nonce = hashlib.sha256(f"asym-{time.time()}".encode()).hexdigest()[:8]
    heavy_prompt = (
        f"[HEAVY-{nonce}] "
        + deterministic_filler(args.heavy_tokens, f"heavy-{nonce}")
        + f"\nWhat is the tag at the very start? Reply with HEAVY-{nonce}."
    )

    heavy_res: dict[str, Any] = {}
    short_workers = max(1, int(args.short_workers))
    short_res: list[dict[str, Any] | None] = [None] * short_workers
    heavy_started = threading.Event()

    def run_heavy() -> None:
        try:
            heavy_started.set()
            heavy_res.update(post_sse(base_url, {
                "model": model,
                "messages": [{"role": "user", "content": heavy_prompt}],
                "max_tokens": 128,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.0,
                "reasoning_effort": "xhigh",
                "seed": 42,
            }))
        except Exception as e:
            heavy_res.update({"sse_valid": False, "error": f"{type(e).__name__}: {e}", "t_end": time.perf_counter()})

    markers = [f"ASYNC-SHORT-{nonce}-{i:03d}" for i in range(short_workers)]

    def run_short(idx: int) -> None:
        heavy_started.wait(timeout=5.0)
        time.sleep(0.05 * (idx + 1))
        m = markers[idx]
        try:
            r = post_sse(base_url, {
                "model": model,
                "messages": [{"role": "user", "content": f"Begin with exact marker {m} and count 1 to 10."}],
                # Short worker: 64 tokens with low effort completes during the heavy prefill
                # window on SRPF; xhigh + 256 tokens decoded for ~80s only after heavy prefill.
                "max_tokens": 64,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.0,
                "reasoning_effort": "low",
                "seed": 100 + idx,
            })
            short_res[idx] = r
        except Exception as e:
            short_res[idx] = {"sse_valid": False, "error": f"{type(e).__name__}: {e}", "content": "", "reasoning": ""}

    th_heavy = threading.Thread(target=run_heavy)
    th_shorts = [threading.Thread(target=run_short, args=(i,)) for i in range(short_workers)]
    th_heavy.start()
    for t in th_shorts:
        t.start()
    for t in th_shorts:
        t.join()
    th_heavy.join()

    heavy_end = float(heavy_res.get("t_end") or 0.0)
    heavy_first_tok = float(heavy_res.get("t_first_tok") or heavy_end or 0.0)
    ttfts = []
    tpots = []
    overlap_completed = 0
    overlap_completed_prefill = 0
    short_started_during_prefill = 0
    isolation_ok = True
    short_summaries = []

    for idx, m in enumerate(markers):
        r = short_res[idx] or {}
        full = (r.get("content") or "") + " " + (r.get("reasoning") or "")
        own_ok = bool(r.get("sse_valid")) and bool(re.search(rf"{re.escape(m)}(?!\d)", full))
        leaked = [other for j, other in enumerate(markers) if j != idx and re.search(rf"{re.escape(other)}(?!\d)", full)]
        if not own_ok or leaked:
            isolation_ok = False
        finished_during_heavy = bool(r.get("t_end") and heavy_end and float(r["t_end"]) <= heavy_end)
        finished_during_prefill = bool(r.get("t_end") and heavy_first_tok and float(r["t_end"]) <= heavy_first_tok)
        started_during_prefill = bool(r.get("t_first_tok") and heavy_first_tok and float(r["t_first_tok"]) < heavy_first_tok)
        if finished_during_heavy:
            overlap_completed += 1
        if finished_during_prefill:
            overlap_completed_prefill += 1
        if started_during_prefill:
            short_started_during_prefill += 1
        if r.get("ttft_ms") is not None:
            ttfts.append(float(r["ttft_ms"]))
        if r.get("tpot_ms") is not None:
            tpots.append(float(r["tpot_ms"]))
        short_summaries.append({
            "worker": idx,
            "sse_valid": r.get("sse_valid"),
            "own_ok": own_ok,
            "leaked": leaked,
            "ttft_ms": r.get("ttft_ms"),
            "tpot_ms": r.get("tpot_ms"),
            "wall_s": r.get("wall_s"),
            "finished_during_heavy": finished_during_heavy,
            "finished_during_heavy_prefill": finished_during_prefill,
        })

    heavy_ok = bool(heavy_res.get("sse_valid"))
    heavy_full = (heavy_res.get("content") or "") + "\n" + (heavy_res.get("reasoning") or "")
    heavy_marker = f"HEAVY-{nonce}"
    heavy_content_ok = bool(heavy_ok) and (heavy_marker in heavy_full)
    req_overlap = max(1, short_workers // 2)
    heavy_ttft_ms = float(heavy_res.get("ttft_ms") or 0.0)
    heavy_wall_s = float(heavy_res.get("wall_s") or 0.0)
    short_ttft_ok = True
    if heavy_ttft_ms >= 50.0:
        # SRPF must schedule short prefills + early tokens before heavy prefill finishes.
        short_ttft_ok = short_started_during_prefill >= req_overlap
        overlap_ok = (overlap_completed_prefill >= req_overlap) and short_ttft_ok
    elif heavy_wall_s >= 0.05:
        overlap_ok = overlap_completed >= req_overlap
    else:
        overlap_ok = True
    passed = heavy_ok and heavy_content_ok and isolation_ok and overlap_ok and short_ttft_ok
    return {
        "passed": passed,
        "heavy": {
            "sse_valid": heavy_ok,
            "heavy_content_ok": heavy_content_ok,
            "wall_s": heavy_res.get("wall_s"),
            "ttft_ms": heavy_res.get("ttft_ms"),
            "usage": heavy_res.get("usage"),
            "error": heavy_res.get("error"),
        },
        "short_workers_count": short_workers,
        "overlap_completed_during_heavy": overlap_completed,
        "overlap_completed_during_heavy_prefill": overlap_completed_prefill,
        "short_started_during_heavy_prefill": short_started_during_prefill,
        "overlap_ok": overlap_ok,
        "short_ttft_during_heavy_prefill_ok": short_ttft_ok,
        "isolation_ok": isolation_ok,
        "client_ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else None,
        "client_ttft_max_ms": round(max(ttfts), 2) if ttfts else None,
        "client_tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else None,
        "short_workers": short_summaries,
    }
