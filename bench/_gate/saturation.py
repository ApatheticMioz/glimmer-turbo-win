"""Saturation ladder gate."""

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
from .telemetry import sample_gpu_vram_mib, sample_host_rss_mib, sample_wddm_memory_mib

# ============================================================================
# Gate 5: Single-Stream, Prefill & Multi-Stream Saturation + Roofline
# ============================================================================

def gate_saturation(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    vram_before = sample_gpu_vram_mib()
    rss_before = sample_host_rss_mib(args.engine_pid)
    wddm_before = sample_wddm_memory_mib(args.engine_pid)

    decode_ladder = []
    prefill_ladder = []
    for ctx in [int(x) for x in args.ctx_ladder.split(",") if x.strip()]:
        nonce = hashlib.sha256(f"sat-{ctx}-{time.time()}".encode()).hexdigest()[:8]
        p = f"[SAT-{nonce}] " + deterministic_filler(ctx, f"sat-{nonce}") + "\nSummarize in 32 words."
        r = post_sse(base_url, {
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": args.decode_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "min_p": 0.0,
            "reasoning_effort": "xhigh",
            "seed": 42,
        })
        timings = r.get("timings") or {}
        usage = r.get("usage") or {}
        srv_tps = timings.get("predicted_per_second") or r.get("client_decode_tps")
        raw_ptoks = usage.get("prompt_tokens")
        row_ok = bool(r.get("sse_valid")) and (raw_ptoks is not None and int(raw_ptoks) > 0)
        ptoks = int(raw_ptoks) if (raw_ptoks is not None and int(raw_ptoks) > 0) else 0
        eval_prompt_n = int(timings.get("prompt_n") or ptoks) if ptoks > 0 else 0
        p_ms = timings.get("prompt_ms")
        prefill_tps = (eval_prompt_n / (float(p_ms) / 1000.0)) if (eval_prompt_n > 0 and p_ms and float(p_ms) > 0) else None
        pred_n = timings.get("predicted_n")
        pred_ms = timings.get("predicted_ms")
        draft_acc = int(timings.get("draft_n_accepted") or 0)
        step_ms = None
        tok_per_step = 1.0
        if pred_n and pred_ms and float(pred_ms) > 0 and int(pred_n) > 0:
            steps = max(1, int(pred_n) - draft_acc)
            step_ms = round(float(pred_ms) / steps, 3)
            tok_per_step = round(int(pred_n) / steps, 3)
        decode_row: dict[str, Any] = {
            "requested_ctx": ctx,
            "context_tokens": ptoks,
            "sse_valid": row_ok,
            "decode_tps": round(float(srv_tps), 2) if srv_tps else None,
            "client_decode_tps": r.get("client_decode_tps"),
            "prefill_tps": round(prefill_tps, 2) if prefill_tps else None,
            "step_ms": step_ms,
            "tokens_per_step": tok_per_step,
            "ttft_ms": r.get("ttft_ms"),
            "tpot_ms": r.get("tpot_ms"),
        }
        if raw_ptoks is None or int(raw_ptoks) <= 0:
            decode_row["error"] = "missing usage.prompt_tokens"
        decode_ladder.append(decode_row)
        if prefill_tps is not None:
            prefill_ladder.append({
                "context_tokens": eval_prompt_n,
                "prefill_tps": round(prefill_tps, 2),
                "compute_mode": "int8",
            })

    multi_stream = []
    for n in [int(x) for x in args.concurrency_list.split(",") if x.strip()]:
        barrier = threading.Barrier(n)
        res_n: list[dict[str, Any] | None] = [None] * n

        def run_c(idx: int) -> None:
            try:
                barrier.wait(timeout=15.0)
                res_n[idx] = post_sse(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": f"Worker {idx}: write a concise architecture note on GPU memory."}],
                    "max_tokens": 256,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                    "min_p": 0.0,
                    "reasoning_effort": "xhigh",
                    "seed": 42 + idx,
                })
            except Exception as e:
                res_n[idx] = {"sse_valid": False, "error": str(e)}

        t0 = time.perf_counter()
        ths = [threading.Thread(target=run_c, args=(i,)) for i in range(n)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.perf_counter() - t0
        ok_n = all((x or {}).get("sse_valid") for x in res_n)
        usage_ok_n = all(
            isinstance(((x or {}).get("usage") or {}).get("completion_tokens"), (int, float))
            for x in res_n
        )
        tot_tok = sum(int(((x or {}).get("usage") or {}).get("completion_tokens") or 0) for x in res_n)
        agg_tps = (tot_tok / wall) if (wall > 0 and tot_tok > 0) else None
        multi_stream.append({
            "concurrency": n,
            "all_ok": ok_n,
            "usage_ok": usage_ok_n,
            "wall_s": round(wall, 3),
            "total_completion_tokens": tot_tok,
            "aggregate_decode_tps": round(agg_tps, 2) if agg_tps else None,
        })

    vram_after = sample_gpu_vram_mib()
    rss_after = sample_host_rss_mib(args.engine_pid)
    wddm_after = sample_wddm_memory_mib(args.engine_pid)

    profile = roofline.inspect_gguf(Path(args.gguf)) if args.gguf else dict(roofline.MODEL_PROFILES[args.model_profile])
    sat_payload = {"saturation": {"decode_ladder": decode_ladder, "prefill_ladder": prefill_ladder, "multi_stream": multi_stream}}
    roof = roofline.analyze_measurement(
        profile=profile,
        kv_ctx=args.kv_ctx,
        slots=args.slots,
        kv_global=args.kv_global,
        kv_swa=args.kv_swa,
        engine=args.engine,
        measured=sat_payload,
    )

    measured_evals = (roof.get("physical_hardware_floors") or {}).get("measured_evaluations") or []
    physical_bounds_ok = all(bool(ev.get("physical_bound_valid", True)) for ev in measured_evals)
    step_ms_ok = bool(decode_ladder) and all(
        row.get("step_ms") is not None for row in decode_ladder if row.get("sse_valid")
    )
    multi_usage_ok = bool(multi_stream) and all(bool(row.get("usage_ok")) for row in multi_stream)
    roofline_eval_count = len(measured_evals)
    roofline_ok = (roofline_eval_count > 0) and physical_bounds_ok and step_ms_ok and multi_usage_ok
    all_ok = (
        all(x["sse_valid"] for x in decode_ladder)
        and all(x["all_ok"] for x in multi_stream)
    )
    return {
        "passed": all_ok and roofline_ok,
        "physical_bounds_ok": physical_bounds_ok,
        "step_ms_ok": step_ms_ok,
        "multi_stream_usage_ok": multi_usage_ok,
        "roofline_eval_count": roofline_eval_count,
        "roofline_enforced": roofline_ok,
        "decode_ladder": decode_ladder,
        "prefill_ladder": prefill_ladder,
        "multi_stream": multi_stream,
        "telemetry": {
            "vram_before": vram_before,
            "vram_after": vram_after,
            "rss_before": rss_before,
            "rss_after": rss_after,
            "wddm_before": wddm_before,
            "wddm_after": wddm_after,
        },
        "roofline": roof,
    }
