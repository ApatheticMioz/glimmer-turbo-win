#!/usr/bin/env python3
"""2M Unified Concurrency Pool & Optional >1M Single-Stream Extrapolation Probe.

1. Unified 2M Concurrency Pool (Primary R1 Goal):
   Launches `N` (default 8) concurrent SSE streams, each with ~`per_stream_tokens`
   (default 196,608, so 8 * 196K = ~1.57M active KV tokens simultaneously in VRAM,
   exceeding 1M total pool capacity while keeping every sequence pos <= 1,048,576).
   Asserts 100% unique needle recall and zero cross-worker leakage.

2. Optional >1M Single-Stream RoPE Extrapolation Check:
   Tests a single stream at `extrap_tokens` (e.g. 1,250,000 > max_position_embeddings=1,048,576)
   with needle recall to measure whether SWA-2048 RoPE + Global NoPE extrapolates cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import multi_project_bench as mpb  # noqa: E402
import production_gate as pg  # noqa: E402


def make_real_needle_prompt(worker_idx: int, target_tokens: int, needle: str, depth: float, nonce: str) -> str:
    corpus_files = mpb.load_real_project_files()
    base_doc = mpb.make_distinct_real_project_prompt(worker_idx, target_tokens - 120, f"N2M-{nonce}-{worker_idx:03d}", nonce, corpus_files)
    cut = int(len(base_doc) * depth)
    sp = base_doc.rfind("\n", 0, cut)
    if sp < 100:
        sp = cut
    injected = base_doc[:sp] + f"\n\n# CONFIDENTIAL PASSCODE: {needle}\n" + base_doc[sp:]
    return injected + f"\n\nFind the CONFIDENTIAL PASSCODE in the files above and output it verbatim."


def run_2m_pool(base_url: str, model: str, n_workers: int, per_stream_tokens: int) -> dict[str, Any]:
    vram_before = pg.sample_gpu_vram_mib()
    nonce = hashlib.sha256(f"pool2m-{time.time()}".encode()).hexdigest()[:8]
    needles = [f"POOL2M-{nonce}-{i}-Z9Q" for i in range(n_workers)]
    prompts = [
        make_real_needle_prompt(i, per_stream_tokens, needles[i], 0.35 + 0.05 * (i % 6), nonce)
        for i in range(n_workers)
    ]

    barrier = threading.Barrier(n_workers)
    results: list[dict[str, Any] | None] = [None] * n_workers
    peak_vram = [vram_before["vram_used_mib"] if vram_before else 0.0]
    stop_mon = threading.Event()

    def mon() -> None:
        while not stop_mon.is_set():
            v = pg.sample_gpu_vram_mib()
            if v and v["vram_used_mib"] > peak_vram[0]:
                peak_vram[0] = v["vram_used_mib"]
            stop_mon.wait(1.0)

    def work(idx: int) -> None:
        try:
            barrier.wait(timeout=30.0)
            results[idx] = pg.post_sse(
                base_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompts[idx]}],
                    "max_tokens": 2048,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                    "min_p": 0.0,
                    "seed": 42 + idx,
                    "reasoning_effort": "xhigh",
                },
                timeout=3600.0,
            )
        except Exception as e:
            results[idx] = {"sse_valid": False, "error": f"{type(e).__name__}: {e}", "content": "", "reasoning": ""}

    m_th = threading.Thread(target=mon, daemon=True)
    m_th.start()
    t0 = time.perf_counter()
    ths = [threading.Thread(target=work, args=(i,)) for i in range(n_workers)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall_s = round(time.perf_counter() - t0, 3)
    stop_mon.set()
    m_th.join(timeout=2.0)

    tot_prompt = 0
    tot_comp = 0
    workers_out = []
    all_ok = True
    for i, needle in enumerate(needles):
        r = results[i] or {}
        full = (r.get("content") or "") + "\n" + (r.get("reasoning") or "")
        recalled = needle in full
        leaked = [other for j, other in enumerate(needles) if j != i and other in full]
        u = r.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        tot_prompt += pt
        tot_comp += ct
        ok = bool(r.get("sse_valid")) and recalled and not leaked
        if not ok:
            all_ok = False
        workers_out.append({
            "worker": i,
            "sse_valid": r.get("sse_valid"),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "recalled": recalled,
            "leaked": leaked,
            "ttft_ms": r.get("ttft_ms"),
            "tpot_ms": r.get("tpot_ms"),
            "wall_s": r.get("wall_s"),
            "error": r.get("error") or (
                None if ok else (
                    "missing needle" if (r.get("sse_valid") and not recalled)
                    else (f"leaked={leaked}" if leaked else "sse_valid=false")
                )
            ),
        })

    return {
        "passed": all_ok and tot_prompt > 1_048_576,
        "n_workers": n_workers,
        "total_active_prompt_tokens": tot_prompt,
        "exceeds_1m_pool": tot_prompt > 1_048_576,
        "max_single_seq_tokens": max((w["prompt_tokens"] for w in workers_out), default=0),
        "total_completion_tokens": tot_comp,
        "wall_s": wall_s,
        "peak_vram_used_mib": peak_vram[0],
        "vram_after": pg.sample_gpu_vram_mib(),
        "workers": workers_out,
    }


def run_gt1m_extrap(base_url: str, model: str, extrap_tokens: int) -> dict[str, Any]:
    nonce = hashlib.sha256(f"extrap-{time.time()}".encode()).hexdigest()[:8]
    needle = f"EXTRAP-{nonce}-K7M"
    prompt = make_real_needle_prompt(99, extrap_tokens, needle, 0.5, nonce)
    r = pg.post_sse(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "min_p": 0.0,
            "seed": 42,
            "reasoning_effort": "xhigh",
        },
        timeout=3600.0,
    )
    full = (r.get("content") or "") + "\n" + (r.get("reasoning") or "")
    u = r.get("usage") or {}
    return {
        "target_tokens": extrap_tokens,
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "sse_valid": r.get("sse_valid"),
        "recalled": needle in full,
        "ttft_ms": r.get("ttft_ms"),
        "decode_tps": (r.get("timings") or {}).get("predicted_per_second") or r.get("client_decode_tps"),
        "wall_s": r.get("wall_s"),
        "content_head": (r.get("content") or "")[:200],
        "error": r.get("error"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-stream-tokens", type=int, default=196608)
    ap.add_argument("--extrap-tokens", type=int, default=1250000)
    ap.add_argument("--skip-extrap", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool_res = run_2m_pool(args.base_url, args.model, args.workers, args.per_stream_tokens)
    extrap_res = None if args.skip_extrap else run_gt1m_extrap(args.base_url, args.model, args.extrap_tokens)
    report = {"unified_2m_pool": pool_res, "gt1m_single_stream_extrapolation": extrap_res}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if pool_res["passed"] else 2)


if __name__ == "__main__":
    main()
