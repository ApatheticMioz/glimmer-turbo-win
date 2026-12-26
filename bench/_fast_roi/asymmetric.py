"""Asymmetric 131K-prefill plus decode-worker stress section."""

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

from .client import _req_failed, chat_completion, summarize_req
from .core import _finite_num, mean_or_none, percentile, rnum
from .prompts import make_prose_benchmark_prompt
from .report import Recorder

def section_asymmetric_stress(rec: Recorder, args: argparse.Namespace, run_nonce: str) -> dict[str, Any]:
    n_workers = 7
    rounds = 3
    heavy_tokens = 131072
    heavy_question = (
        "Summarize the main operational risk in this document in one short paragraph and name "
        "the most important mitigation."
    )
    heavy_prompt = make_prose_benchmark_prompt(
        args.seed, run_nonce, "asym_heavy", "asym-heavy-131k", heavy_tokens,
        question=heavy_question, chars_per_token=4.0,
    )
    worker_prompts: list[str] = []
    for i in range(n_workers):
        q = (
            f"You are decode worker {i}. In two concise sentences, summarize the main tradeoff "
            f"in this document. Worker tag: asym-{i}."
        )
        worker_prompts.append(
            make_prose_benchmark_prompt(
                args.seed, run_nonce, "asym_worker", f"asym-w{i}", 2048,
                question=q, chars_per_token=4.0,
            )
        )

    state: dict[str, Any] = {"t0": None}
    heavy_box: dict[str, Any] = {}
    worker_box: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]

    def heavy_thread() -> None:
        try:
            barrier.wait(timeout=30.0)
            base_t = time.perf_counter()
            state["t0"] = state.get("barrier_release") or base_t
            # release_action below records the synchronized release timestamp.
            start_rel = (time.perf_counter() - state["t0"]) * 1000.0
            req = chat_completion(
                args._base_url,
                args.model,
                [{"role": "user", "content": heavy_prompt}],
                max_tokens=8,
                timeout=args.timeout,
                extra=args.extra,
            )
            end_rel = (time.perf_counter() - state["t0"]) * 1000.0
            heavy_box.update({"req": req, "start_rel_ms": start_rel, "end_rel_ms": end_rel})
        except Exception as exc:
            heavy_box.update({"req": _req_failed(f"thread: {type(exc).__name__}: {exc}", 0.0),
                              "start_rel_ms": 0.0, "end_rel_ms": 0.0})

    def release_action() -> None:
        state["barrier_release"] = time.perf_counter()
        state["t0"] = state["barrier_release"]

    barrier = threading.Barrier(n_workers + 1, action=release_action)

    def worker_thread(idx: int) -> None:
        try:
            barrier.wait(timeout=30.0)
            for rnd in range(rounds):
                start_rel = (time.perf_counter() - state["t0"]) * 1000.0
                req = chat_completion(
                    args._base_url,
                    args.model,
                    [{"role": "user", "content": worker_prompts[idx]}],
                    max_tokens=64,
                    timeout=args.timeout,
                    extra=args.extra,
                )
                end_rel = (time.perf_counter() - state["t0"]) * 1000.0
                worker_box[idx].append({
                    "worker": idx, "round": rnd,
                    "start_rel_ms": rnum(start_rel, 2), "end_rel_ms": rnum(end_rel, 2),
                    "req": req,
                })
        except Exception as exc:
            worker_box[idx].append({
                "worker": idx, "round": -1, "start_rel_ms": None, "end_rel_ms": None,
                "req": _req_failed(f"thread: {type(exc).__name__}: {exc}", 0.0),
            })

    t_batch = time.perf_counter()
    threads = [threading.Thread(target=heavy_thread, name="asym-heavy", daemon=True)]
    threads += [
        threading.Thread(target=worker_thread, args=(i,), name=f"asym-w{i}", daemon=True)
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=args.timeout + 30.0)
    total_wall_s = time.perf_counter() - t_batch
    alive = [t.name for t in threads if t.is_alive()]
    if alive:
        rec.note_error("asymmetric", f"threads still alive after timeout: {alive}")

    heavy_req = heavy_box.get("req") or _req_failed("heavy thread produced no result", 0.0)
    if not heavy_req.get("ok"):
        rec.note_error("asymmetric.heavy", heavy_req.get("error"))
    heavy_end = _finite_num(heavy_box.get("end_rel_ms"))
    heavy_start = _finite_num(heavy_box.get("start_rel_ms")) or 0.0

    all_rounds: list[dict[str, Any]] = []
    for rlist in worker_box:
        for r in rlist:
            req = r["req"]
            if not req.get("ok"):
                rec.note_error("asymmetric.worker", req.get("error"))
            rm = req["metrics"]
            all_rounds.append({
                "worker": r["worker"],
                "round": r["round"],
                "start_rel_ms": r.get("start_rel_ms"),
                "end_rel_ms": r.get("end_rel_ms"),
                "ok": bool(req.get("ok")),
                "error": req.get("error"),
                "tpot_ms": rm.get("step_ms"),
                "decode_tps": rm.get("decode_tps"),
                "wall_ms": rm.get("wall_ms"),
                "predicted_tokens": rm.get("predicted_tokens"),
                "request": summarize_req(req, head_len=100),
            })

    during: list[dict[str, Any]] = []
    if heavy_end is not None:
        during = [
            r for r in all_rounds
            if r["ok"] and r["start_rel_ms"] is not None and r["end_rel_ms"] is not None
            and r["start_rel_ms"] < heavy_end and r["end_rel_ms"] <= heavy_end + 500.0
        ]
    fallback = False
    if not during:
        during = [r for r in all_rounds if r["ok"]]
        fallback = True
    tpots = [r["tpot_ms"] for r in during if r["tpot_ms"] is not None]
    tps = [r["decode_tps"] for r in during if r["decode_tps"] is not None]
    per_worker_avg: list[float] = []
    for w in range(n_workers):
        vals = [r["decode_tps"] for r in during if r["worker"] == w and r["decode_tps"] is not None]
        if vals:
            per_worker_avg.append(float(mean_or_none(vals)))
    worker_tpot_p50 = percentile(tpots, 50)
    worker_tpot_p99 = percentile(tpots, 99)
    worker_tpot_max = max(tpots) if tpots else None
    min_worker_tps = min(tps) if tps else None
    min_worker_avg_tps = min(per_worker_avg) if per_worker_avg else None
    hm = heavy_req["metrics"]
    metrics: dict[str, Any] = {
        "during_heavy_round_count": len(during),
        "total_round_count": len(all_rounds),
        "stats_fallback_all_rounds": 1 if fallback else 0,
        "worker_tpot_p50_ms": rnum(worker_tpot_p50, 4),
        "worker_tpot_p99_ms": rnum(worker_tpot_p99, 4),
        "worker_tpot_max_ms": rnum(worker_tpot_max, 4),
        "min_worker_tps": rnum(min_worker_tps, 3),
        "min_worker_avg_tps": rnum(min_worker_avg_tps, 3),
        "worker_decode_tps_p50": rnum(percentile(tps, 50), 3),
        "worker_decode_tps_max": rnum(max(tps), 3) if tps else None,
        "heavy_prefill_tps": hm.get("prefill_tps"),
        "heavy_prompt_ms": hm.get("prompt_ms"),
        "heavy_wall_ms": hm.get("wall_ms"),
        "heavy_prompt_tokens": hm.get("prompt_tokens"),
        "heavy_decode_tps": hm.get("decode_tps"),
        "heavy_success": 1 if heavy_req.get("ok") else 0,
        "all_rounds_success": 1 if len([r for r in all_rounds if r["ok"]]) == n_workers * rounds else 0,
    }
    return {
        "description": (
            "1 heavy ~131K cold prefill launched simultaneously with 7 active 2K decode workers "
            "running 3 rounds x 64 tokens; worker stats restricted to rounds overlapping the heavy request."
        ),
        "heavy_target_tokens": heavy_tokens,
        "heavy": summarize_req(heavy_req, head_len=200),
        "heavy_start_rel_ms": rnum(heavy_start, 2),
        "heavy_end_rel_ms": rnum(heavy_end, 2),
        "workers": n_workers,
        "rounds_per_worker": rounds,
        "round_max_tokens": 64,
        "total_wall_ms": rnum(total_wall_s * 1000.0, 2),
        "during_heavy_round_count": len(during),
        "total_round_count": len(all_rounds),
        "stats_fallback_all_rounds": fallback,
        "worker_tpot_p50_ms": rnum(worker_tpot_p50, 4),
        "worker_tpot_p99_ms": rnum(worker_tpot_p99, 4),
        "worker_tpot_max_ms": rnum(worker_tpot_max, 4),
        "min_worker_tps": rnum(min_worker_tps, 3),
        "min_worker_avg_tps": rnum(min_worker_avg_tps, 3),
        "worker_tpot_ms_unit": "predicted_ms / predicted_n (server timings)",
        "worker_tps_definition": "server predicted_per_second per 64-token decode round during heavy prefill",
        "worker_rounds": all_rounds,
        "metrics": metrics,
    }
