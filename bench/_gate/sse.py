"""Streaming (SSE) gate."""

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

# ============================================================================
# Gate 1: SSE Streaming Conformance
# ============================================================================

def gate_sse(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    checks: dict[str, Any] = {}

    # 1. Greedy stream:true vs stream:false parity (use reasoning_effort=low, 256 tokens, and
    # cache_prompt=false so both requests take identical cold-prefill paths without warm-cache drift).
    greedy_prompt = "List the first five prime numbers separated by commas. Output only the list."
    base_req = {
        "model": model,
        "messages": [{"role": "user", "content": greedy_prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "reasoning_effort": "low",
        "seed": 42,
        "cache_prompt": False,
    }
    ns_resp = post_json(base_url, {**base_req, "stream": False})
    s_resp = post_sse(base_url, base_req)
    parity_ok = (
        ns_resp["content"].strip() == s_resp["content"].strip()
        and ns_resp["reasoning"].strip() == s_resp["reasoning"].strip()
        and ns_resp["finish_reason"] == s_resp["finish_reason"]
        and bool(s_resp["content"].strip())
        and s_resp["sse_valid"]
    )
    checks["greedy_stream_vs_nonstream_parity"] = {
        "passed": parity_ok,
        "sse_valid": s_resp["sse_valid"],
        "nonstream_content": ns_resp["content"][:200],
        "stream_content": s_resp["content"][:200],
        "finish_reason": s_resp["finish_reason"],
        "usage": s_resp["usage"],
        "leaks": s_resp["control_leaks"],
    }

    # 2. Streaming tool-call deltas (xhigh reasoning strength is 512, so give 2048 max_tokens headroom)
    tool_req = {
        "model": model,
        "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 2048,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "reasoning_effort": "xhigh",
        "seed": 42,
    }
    tool_sse = post_sse(base_url, tool_req)
    tcs = tool_sse["tool_calls"]
    tool_ok = (
        tool_sse["sse_valid"]
        and tool_sse["finish_reason"] != "length"
        and len(tcs) >= 1
        and tcs[0]["function"]["name"] == "get_weather"
        and "tokyo" in tcs[0]["function"]["arguments"].lower()
    )
    checks["streaming_tool_calls"] = {
        "passed": tool_ok,
        "sse_valid": tool_sse["sse_valid"],
        "finish_reason": tool_sse["finish_reason"],
        "tool_calls": tcs,
        "leaks": tool_sse["control_leaks"],
    }

    # 3. stream:true + no_think regression (catches proxy non-SSE JSON bug H-2)
    nt_req = {
        "model": model,
        "messages": [{"role": "user", "content": "What is 19 + 23? Answer with the number only."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 42,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False, "no_think": True},
    }
    nt_sse = post_sse(base_url, nt_req)
    nt_ok = bool(nt_sse.get("sse_valid")) and bool(nt_sse.get("content", "").strip())
    checks["stream_no_think_regression"] = {
        "passed": nt_ok,
        "sse_valid": nt_sse.get("sse_valid"),
        "content_type": nt_sse.get("content_type"),
        "error": nt_sse.get("error"),
        "content": nt_sse.get("content", "")[:200],
    }

    passed = all(c["passed"] for c in checks.values())
    return {"passed": passed, "checks": checks}
