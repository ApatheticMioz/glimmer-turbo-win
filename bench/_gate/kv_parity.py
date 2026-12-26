"""KV-parity gate."""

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

from .client import post_json

# ============================================================================
# Gate 3: KV Quant Parity
# ============================================================================

def gate_kv_parity(args: argparse.Namespace) -> dict[str, Any]:
    """Compare greedy token & top-k logprob parity against baseline URL (or cold/warm self-check)."""
    prompts = [
        "Explain the difference between sliding window attention and full global attention in 3 sentences.",
        "Compute the sum of squares from 1 to 12 step by step and end with the integer result.",
        "Write a Python function `is_palindrome(s: str) -> bool` handling case and spaces.",
    ]
    baseline_url = args.baseline_url or (args.base_url if getattr(args, "allow_self_parity", False) else None)
    candidate_url = args.base_url
    if not baseline_url:
        return {
            "passed": False,
            "baseline_url": None,
            "candidate_url": candidate_url,
            "compared_tokens": 0,
            "top1_agreement_rate": 0.0,
            "max_logprob_diff": 0.0,
            "comparisons": [],
            "error": "baseline_url is required for gate_kv_parity (pass --allow-self-parity for self-check only)",
        }
    comparisons = []
    top1_agrees = 0
    total_tokens = 0
    lp_compared = 0
    max_lp_diff = 0.0
    all_greedy_ok = True
    length_mismatch_rows: list[int] = []

    for i, p in enumerate(prompts):
        req = {
            "model": args.model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 64,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "logprobs": True,
            "top_logprobs": 5,
            "stream": False,
        }
        b = post_json(baseline_url, req)
        c = post_json(candidate_url, req)
        b_lps = ((b.get("logprobs") or {}).get("content") or [])
        c_lps = ((c.get("logprobs") or {}).get("content") or [])

        exact_content = (b["content"] == c["content"])
        if not exact_content and baseline_url == candidate_url:
            all_greedy_ok = False
        if abs(len(b_lps) - len(c_lps)) > 2:
            length_mismatch_rows.append(i)

        n_cmp = min(len(b_lps), len(c_lps))
        row_agrees = 0
        for bx, cx in zip(b_lps[:n_cmp], c_lps[:n_cmp]):
            total_tokens += 1
            if bx.get("token") == cx.get("token"):
                top1_agrees += 1
                row_agrees += 1
            if bx.get("logprob") is not None and cx.get("logprob") is not None:
                diff = abs(float(bx["logprob"]) - float(cx["logprob"]))
                if math.isfinite(diff):
                    lp_compared += 1
                    max_lp_diff = max(max_lp_diff, diff)

        comparisons.append({
            "prompt_idx": i,
            "exact_content_match": exact_content,
            "base_tokens": len(b_lps),
            "cand_tokens": len(c_lps),
            "compared_tokens": n_cmp,
            "top1_agrees": row_agrees,
        })

    top1_rate = (top1_agrees / total_tokens) if total_tokens > 0 else 0.0
    error: str | None = None
    if total_tokens == 0:
        error = "logprobs missing from endpoint response (0 tokens compared)"
    elif any(row["compared_tokens"] == 0 for row in comparisons):
        error = "logprobs missing from one or more endpoint responses"
    elif lp_compared == 0:
        error = "logprob float values missing from endpoint response"
    elif length_mismatch_rows:
        error = f"token-count truncation mismatch on prompt(s) {length_mismatch_rows}"

    passed = (
        (total_tokens > 0)
        and (error is None)
        and all_greedy_ok
        and (top1_rate >= args.kv_top1_min)
        and (max_lp_diff <= args.kv_max_lp_diff)
    )
    out: dict[str, Any] = {
        "passed": passed,
        "baseline_url": baseline_url,
        "candidate_url": candidate_url,
        "compared_tokens": total_tokens,
        "top1_agreement_rate": round(top1_rate, 4),
        "max_logprob_diff": round(max_lp_diff, 5),
        "comparisons": comparisons,
    }
    if error is not None:
        out["error"] = error
    return out
