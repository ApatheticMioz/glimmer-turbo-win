"""Short-decode and code-edit benchmark sections."""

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

from .client import chat_completion, merge_request_extra, summarize_req
from .code_edit import evaluate_code_edit
from .core import rnum
from .prompts import build_code_edit_case, make_prose_benchmark_prompt
from .report import Recorder

# ============================================================================
# Benchmark sections
# ============================================================================

def section_short_decode(rec: Recorder, base_url: str, args: argparse.Namespace, run_nonce: str) -> dict[str, Any]:
    salt = "short-512"
    question = (
        "Analyze the operational risks described in this report. Think step by step, then "
        "recommend three concrete mitigations in a concise response."
    )
    prompt = make_prose_benchmark_prompt(
        args.seed, run_nonce, "short_decode", salt, 512, question=question, chars_per_token=4.0
    )
    messages = [{"role": "user", "content": prompt}]
    cold = chat_completion(
        base_url, args.model, messages, 96, timeout=args.timeout, extra=args.extra
    )
    if not cold["ok"]:
        rec.note_error("short_decode.cold", cold.get("error"))
    warm = chat_completion(
        base_url, args.model, messages, 96, timeout=args.timeout, extra=args.extra
    )
    if not warm["ok"]:
        rec.note_error("short_decode.warm_repeat", warm.get("error"))
    cold_m = cold["metrics"]
    warm_m = warm["metrics"]
    retention = None
    if cold_m.get("decode_tps") and warm_m.get("decode_tps"):
        retention = warm_m["decode_tps"] / cold_m["decode_tps"]
    prompt_n = cold_m.get("prompt_tokens") or 0
    warm_cache_ok = bool(warm_m.get("cache_n") is not None and prompt_n and warm_m["cache_n"] >= 0.8 * prompt_n)
    metrics: dict[str, Any] = {
        "cold.decode_tps": cold_m.get("decode_tps"),
        "cold.prefill_tps": cold_m.get("prefill_tps"),
        "cold.step_ms": cold_m.get("step_ms"),
        "cold.draft_accept_pct": cold_m.get("draft_accept_pct"),
        "cold.ttft_ms": cold_m.get("ttft_ms"),
        "cold.prompt_tokens": cold_m.get("prompt_tokens"),
        "cold.cache_n": cold_m.get("cache_n"),
        "warm_repeat.decode_tps": warm_m.get("decode_tps"),
        "warm_repeat.prefill_tps": warm_m.get("prefill_tps"),
        "warm_repeat.draft_accept_pct": warm_m.get("draft_accept_pct"),
        "warm_repeat.cache_n": warm_m.get("cache_n"),
        "warm_repeat.cache_hit_pct": (100.0 * warm_m["cache_n"] / prompt_n) if (prompt_n and warm_m.get("cache_n") is not None) else None,
        "decode_retention": rnum(retention, 4),
        "warm_cache_ok": 1 if warm_cache_ok else 0,
    }
    return {
        "description": "512-token prompt cold decode (96 tokens) + warm exact-repeat check",
        "target_prompt_tokens": 512,
        "max_tokens": 96,
        "salt": salt,
        "cold": summarize_req(cold),
        "warm_repeat": summarize_req(warm),
        "decode_retention": rnum(retention, 4),
        "warm_cache_ok": warm_cache_ok,
        "metrics": metrics,
    }

def section_code_edit(rec: Recorder, base_url: str, args: argparse.Namespace, run_nonce: str) -> dict[str, Any]:
    case = build_code_edit_case(args.seed, run_nonce)
    no_think = bool(getattr(args, "no_think_quality", True))
    edit_extra = merge_request_extra(args.extra, no_think=no_think)
    req = chat_completion(
        base_url,
        args.model,
        [{"role": "user", "content": case["prompt"]}],
        max_tokens=192,
        timeout=args.timeout,
        extra=edit_extra,
    )
    if not req["ok"]:
        rec.note_error("code_edit", req.get("error"))
    parsed = evaluate_code_edit(req, case)
    m = req["metrics"]
    metrics = {
        "prefill_tps": m.get("prefill_tps"),
        "prompt_ms": m.get("prompt_ms"),
        "prompt_tokens": m.get("prompt_tokens"),
        "decode_tps": m.get("decode_tps"),
        "step_ms": m.get("step_ms"),
        "wall_ms": m.get("wall_ms"),
        "ttft_ms": m.get("ttft_ms"),
        "predicted_tokens": m.get("predicted_tokens"),
        "draft_accept_pct": m.get("draft_accept_pct"),
        "json_ok": 1 if parsed["json_ok"] else 0,
        "keys_ok": 1 if parsed["keys_ok"] else 0,
        "semantic_ok": 1 if parsed["semantic_ok"] else 0,
    }
    return {
        "description": "~4K-token Python file code-edit prompt requesting compact JSON corrected line; 192-token burst (no_think)",
        "target_prompt_tokens": 4096,
        "max_tokens": 192,
        "no_think": no_think,
        "case": {
            "filename": case["filename"],
            "function": case["function"],
            "expected_line": case["expected_line"],
            "fix_any": case["fix_any"],
            "prompt_chars": case["prompt_chars"],
        },
        "request": summarize_req(req, head_len=400),
        "parse": parsed,
        "metrics": metrics,
    }
