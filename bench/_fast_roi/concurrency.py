"""Concurrent-batch helpers, concurrency sweep and shared-prefix swarm."""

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
from .core import _log, mean_or_none, percentile, rnum
from .prompts import _unique_header, generate_document, make_prose_benchmark_prompt, rng_for
from .report import Recorder, run_section

def _run_concurrent_batch(
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    timeout: float,
    extra: dict[str, Any] | None,
    *,
    shared_system: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    n = len(prompts)
    barrier = threading.Barrier(n)
    results: list[dict[str, Any] | None] = [None] * n

    def one(idx: int) -> None:
        messages: list[dict[str, Any]]
        if shared_system is not None:
            messages = [
                {"role": "system", "content": shared_system},
                {"role": "user", "content": prompts[idx]},
            ]
        else:
            messages = [{"role": "user", "content": prompts[idx]}]
        try:
            barrier.wait(timeout=120.0)
        except Exception as exc:
            results[idx] = _req_failed(f"barrier: {type(exc).__name__}: {exc}", 0.0)
            return
        req = chat_completion(
            base_url, model, messages, max_tokens, timeout=timeout, extra=extra
        )
        req["worker"] = idx
        results[idx] = req

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n, thread_name_prefix="fbench") as ex:
        futs = [ex.submit(one, i) for i in range(n)]
        for fut in futs:
            try:
                fut.result()
            except Exception as exc:  # pragma: no cover - guarded inside one()
                _log(f"[concurrency] worker exception: {exc}")
    wall_s = time.perf_counter() - t0
    out = [r if r is not None else _req_failed("no result", 0.0) for r in results]
    return out, wall_s

def _summarize_concurrency(
    reqs: list[dict[str, Any]], wall_s: float, n: int, max_tokens: int, prompt_target: int
) -> dict[str, Any]:
    ok_reqs = [r for r in reqs if r.get("ok")]
    ttfts = [r["metrics"]["ttft_ms"] for r in ok_reqs if r["metrics"].get("ttft_ms") is not None]
    tpots = [r["metrics"]["step_ms"] for r in ok_reqs if r["metrics"].get("step_ms") is not None]
    dec_tps = [r["metrics"]["decode_tps"] for r in ok_reqs if r["metrics"].get("decode_tps") is not None]
    draft_pcts = [r["metrics"]["draft_accept_pct"] for r in ok_reqs if r["metrics"].get("draft_accept_pct") is not None]
    total_comp = sum(int(r["metrics"].get("predicted_tokens") or 0) for r in ok_reqs)
    total_prompt = sum(int(r["metrics"].get("prompt_tokens") or 0) for r in ok_reqs)
    wall_ms = wall_s * 1000.0
    agg_dec = (total_comp / wall_s) if wall_s > 0 else None
    agg_prompt = (total_prompt / wall_s) if wall_s > 0 else None
    summary: dict[str, Any] = {
        "n": n,
        "prompt_target_tokens": prompt_target,
        "max_tokens": max_tokens,
        "wall_ms": rnum(wall_ms, 3),
        "wall_s": rnum(wall_s, 5),
        "success_count": len(ok_reqs),
        "error_count": len(reqs) - len(ok_reqs),
        "total_completion_tokens": total_comp,
        "total_prompt_tokens": total_prompt,
        "aggregate_decode_tps": rnum(agg_dec, 3),
        "aggregate_prompt_tps": rnum(agg_prompt, 3),
        "ttft_ms_min": rnum(min(ttfts), 3) if ttfts else None,
        "ttft_ms_p50": rnum(percentile(ttfts, 50), 3),
        "ttft_ms_p99": rnum(percentile(ttfts, 99), 3),
        "ttft_ms_max": rnum(max(ttfts), 3) if ttfts else None,
        "tpot_ms_p50": rnum(percentile(tpots, 50), 4),
        "tpot_ms_p99": rnum(percentile(tpots, 99), 4),
        "tpot_ms_max": rnum(max(tpots), 4) if tpots else None,
        "worker_decode_tps_min": rnum(min(dec_tps), 3) if dec_tps else None,
        "worker_decode_tps_p50": rnum(percentile(dec_tps, 50), 3),
        "draft_accept_pct_mean": rnum(mean_or_none(draft_pcts), 3),
        "per_worker": [],
        "errors": [
            {"worker": r.get("worker"), "error": r.get("error")}
            for r in reqs if not r.get("ok")
        ][:12],
    }
    for i, req in enumerate(reqs):
        s = summarize_req(req, head_len=120)
        s["worker"] = i
        summary["per_worker"].append(s)
    summary["metrics"] = {
        "aggregate_decode_tps": summary["aggregate_decode_tps"],
        "aggregate_prompt_tps": summary["aggregate_prompt_tps"],
        "wall_ms": summary["wall_ms"],
        "success_count": summary["success_count"],
        "error_count": summary["error_count"],
        "total_completion_tokens": total_comp,
        "ttft_p50_ms": summary["ttft_ms_p50"],
        "ttft_p99_ms": summary["ttft_ms_p99"],
        "ttft_max_ms": summary["ttft_ms_max"],
        "tpot_p50_ms": summary["tpot_ms_p50"],
        "tpot_p99_ms": summary["tpot_ms_p99"],
        "tpot_max_ms": summary["tpot_ms_max"],
        "worker_decode_tps_min": summary["worker_decode_tps_min"],
        "worker_decode_tps_p50": summary["worker_decode_tps_p50"],
        "draft_accept_pct_mean": summary["draft_accept_pct_mean"],
    }
    return summary

def run_concurrency_sweep(rec: Recorder, args: argparse.Namespace, run_nonce: str, ns: list[int]) -> None:
    for n in ns:
        def _fn(rec: Recorder, _before: dict[str, Any], n: int = n) -> dict[str, Any]:
            prompts: list[str] = []
            for i in range(n):
                salt = f"conc-n{n}-w{i}"
                q = (
                    f"You are worker {i} in a concurrency benchmark. Summarize the main engineering "
                    f"tradeoff in this document in a concise paragraph. Worker tag: {salt}."
                )
                prompts.append(
                    make_prose_benchmark_prompt(
                        args.seed, run_nonce, "concurrency", salt, 2048, question=q, chars_per_token=4.0
                    )
                )
            reqs, wall_s = _run_concurrent_batch(
                args._base_url, args.model, prompts, 64, args.timeout, args.extra
            )
            summary = _summarize_concurrency(reqs, wall_s, n, 64, 2048)
            for r in reqs:
                if not r.get("ok"):
                    rec.note_error(f"concurrency.n{n}", r.get("error"))
            return summary
        run_section(rec, ("concurrency", f"n{n}"), _fn)

def section_shared_prefix_swarm(rec: Recorder, args: argparse.Namespace, run_nonce: str) -> dict[str, Any]:
    n = 8
    shared_salt = "swarm-shared-16k"
    rng = rng_for(args.seed, "shared_prefix", shared_salt)
    header = _unique_header("shared_repo_prefix", shared_salt, run_nonce, "approx_tokens=16384")
    target_chars = int(16384 * 4.0)
    shared_prefix = generate_document(rng, target_chars, header)
    question_templates = [
        "Using the repository context above, explain in two concise sentences how {a} interacts with {b}. Mention one risk and one mitigation. Ref {tag}.",
        "Based on the repository context, what should an operator check before changing {a}? Give two concrete checks and cite {b}. Ref {tag}.",
        "In the repository context, describe one failure mode involving {a} and how {b} reduces it. Keep it to two sentences. Ref {tag}.",
        "Summarize the main relationship between {a} and {b} from the repository context, and name one verification step. Ref {tag}.",
    ]
    a_opts = ["the admission controller", "the prefix cache", "the speculative decoder", "the checkpoint writer", "the retry coordinator", "the tenant quota manager"]
    b_opts = ["the KV-cache allocator", "the telemetry pipeline", "the batch coalescer", "the health monitor", "the request router", "the artifact loader"]
    prompts: list[str] = []
    for i in range(n):
        tag = hashlib.sha256(f"{run_nonce}:swarm:{i}".encode()).hexdigest()[:8]
        tpl = question_templates[i % len(question_templates)]
        prompts.append(
            tpl.format(a=a_opts[i % len(a_opts)], b=b_opts[(i * 2 + 1) % len(b_opts)], tag=tag)
        )

    def _fn(rec: Recorder, _before: dict[str, Any]) -> dict[str, Any]:
        reqs, wall_s = _run_concurrent_batch(
            args._base_url,
            args.model,
            prompts,
            32,
            args.timeout,
            args.extra,
            shared_system=shared_prefix,
        )
        summary = _summarize_concurrency(reqs, wall_s, n, 32, 16384)
        for r in reqs:
            if not r.get("ok"):
                rec.note_error("shared_prefix_swarm", r.get("error"))
        summary["shared_prefix_target_tokens"] = 16384
        summary["shared_prefix_chars"] = len(shared_prefix)
        summary["shared_prefix_salt"] = shared_salt
        summary["shared_prefix_total_requests"] = n
        summary["description"] = (
            "8 concurrent requests sharing one identical ~16K-token system/repo prefix "
            "with unique short questions (32 output tokens); probe Cascade Attention / prefix sharing."
        )
        summary["metrics"] = {
            "aggregate_decode_tps": summary.get("aggregate_decode_tps"),
            "aggregate_prompt_tps": summary.get("aggregate_prompt_tps"),
            "wall_ms": summary.get("wall_ms"),
            "success_count": summary.get("success_count"),
            "error_count": summary.get("error_count"),
            "ttft_p50_ms": summary.get("ttft_ms_p50"),
            "ttft_p99_ms": summary.get("ttft_ms_p99"),
            "tpot_p50_ms": summary.get("tpot_ms_p50"),
            "tpot_p99_ms": summary.get("tpot_ms_p99"),
            "worker_decode_tps_min": summary.get("worker_decode_tps_min"),
            "shared_prefix_tokens_target": 16384,
            "shared_prefix_chars": len(shared_prefix),
        }
        return summary
    return run_section(rec, ("shared_prefix_swarm",), _fn)

# ============================================================================
# CLI / orchestration
# ============================================================================

def full_sweep_ns(max_n: int) -> list[int]:
    candidates = [1, 2, 4, 8, 16, 32, 64]
    ns = [n for n in candidates if n <= max_n]
    if max_n not in ns:
        ns.append(max_n)
    return sorted(set(ns))
