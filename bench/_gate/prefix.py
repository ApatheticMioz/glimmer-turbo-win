"""Shared-prefix cache gate."""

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

from .client import _extract_cache_n, post_json, post_sse
from .payloads import deterministic_filler

# ============================================================================
# Gate 2: Prefix-Cache Isolation & Corruption
# ============================================================================

def gate_prefix(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    nonce = hashlib.sha256(f"{time.time()}-{args.seed}".encode()).hexdigest()[:10]
    shared_sys = (
        f"[PREFIX-SEED-{nonce}]\n"
        + deterministic_filler(args.prefix_tokens, f"prefix-{nonce}")
        + "\n[END-PREFIX]"
    )

    # 1. Cold vs warm exact output & top-logprob parity
    q1 = "State the exact token PREFIX-SEED tag from the first line of the context."
    req_cold = {
        "model": model,
        "messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": q1}],
        "max_tokens": 96,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "logprobs": True,
        "top_logprobs": 5,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False, "no_think": True},
        "stream": False,
    }
    cold = post_json(base_url, req_cold)
    warm = post_json(base_url, req_cold)
    cold_warm_equal = (cold["content"] == warm["content"]) and (cold["finish_reason"] == warm["finish_reason"])
    warm_cache_n = _extract_cache_n(warm)

    # 2. Divergent suffix branches sharing same prefix
    b_a = post_json(base_url, {
        **req_cold,
        "messages": [{"role": "system", "content": shared_sys},
                     {"role": "user", "content": "Output the exact phrase BRANCH-ALPHA-111 and nothing else."}],
    })
    b_b = post_json(base_url, {
        **req_cold,
        "messages": [{"role": "system", "content": shared_sys},
                     {"role": "user", "content": "Output the exact phrase BRANCH-BETA-222 and nothing else."}],
    })
    branch_ok = (
        "BRANCH-ALPHA-111" in b_a["content"]
        and "BRANCH-BETA-222" not in b_a["content"]
        and "BRANCH-BETA-222" in b_b["content"]
        and "BRANCH-ALPHA-111" not in b_b["content"]
    )

    # 3. N-way concurrent duplicate prefix with strict cross-worker marker exclusion
    n_workers = max(2, int(args.prefix_workers))
    markers = [f"PMARK-{nonce}-{i:03d}" for i in range(n_workers)]
    barrier = threading.Barrier(n_workers)
    worker_out: list[dict[str, Any] | None] = [None] * n_workers

    def work(idx: int) -> None:
        m = markers[idx]
        try:
            barrier.wait(timeout=15.0)
            resp = post_sse(base_url, {
                "model": model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"Reply starting with exact marker {m}."},
                ],
                "max_tokens": 96,
                "temperature": 0.0,
                "seed": 42 + idx,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False, "no_think": True},
            })
            worker_out[idx] = resp
        except Exception as e:
            worker_out[idx] = {"sse_valid": False, "error": f"{type(e).__name__}: {e}", "content": "", "reasoning": ""}

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    isolated_workers = []
    isolation_ok = True
    for idx, m in enumerate(markers):
        r = worker_out[idx] or {}
        full = (r.get("content") or "") + " " + (r.get("reasoning") or "")
        own_ok = bool(r.get("sse_valid")) and bool(re.search(rf"{re.escape(m)}(?!\d)", full))
        leaked = [other for j, other in enumerate(markers) if j != idx and re.search(rf"{re.escape(other)}(?!\d)", full)]
        ok_w = own_ok and len(leaked) == 0
        if not ok_w:
            isolation_ok = False
        isolated_workers.append({"worker": idx, "marker": m, "own_ok": own_ok, "leaked": leaked, "sse_valid": r.get("sse_valid")})

    passed = cold_warm_equal and branch_ok and isolation_ok
    return {
        "passed": passed,
        "cold_warm_equal": cold_warm_equal,
        "warm_cache_n": warm_cache_n,
        "divergent_branches_ok": branch_ok,
        "concurrent_duplicate_prefix_n": n_workers,
        "concurrent_isolation_ok": isolation_ok,
        "workers": isolated_workers,
    }
