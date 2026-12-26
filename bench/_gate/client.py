"""HTTP JSON and SSE posting helpers for gate probes."""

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

from .corpus import CONTROL_LEAK_RE

# ============================================================================
# HTTP / SSE Client Helpers
# ============================================================================

def post_json(base_url: str, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_submit = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = r.status
        ctype = r.headers.get("Content-Type", "")
        raw = r.read()
    t_end = time.perf_counter()
    obj = json.loads(raw.decode("utf-8", "replace"))
    ch = (obj.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {
        "http_status": status,
        "content_type": ctype,
        "t_submit": t_submit,
        "t_end": t_end,
        "wall_s": round(t_end - t_submit, 4),
        "content": content,
        "reasoning": reasoning,
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "logprobs": ch.get("logprobs"),
        "usage": obj.get("usage") or {},
        "timings": obj.get("timings") or {},
        "raw": obj,
    }

def post_sse(base_url: str, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_submit = time.perf_counter()
    t_first_byte = None
    t_first_tok = None
    chunks = 0
    done_seen = False
    parse_errors: list[str] = []
    schema_errors: list[str] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, str]] = {}
    finish_reason = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    roles_seen: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = r.status
        ctype = r.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype.lower():
            raw_err = r.read(1024).decode("utf-8", "replace")
            return {
                "http_status": status,
                "content_type": ctype,
                "sse_valid": False,
                "error": f"Non-SSE Content-Type {ctype!r}: {raw_err[:200]}",
                "t_submit": t_submit,
                "t_end": time.perf_counter(),
            }
        for raw_line in r:
            if t_first_byte is None:
                t_first_byte = time.perf_counter()
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                schema_errors.append(f"unexpected SSE line: {line[:80]}")
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done_seen = True
                break
            try:
                obj = json.loads(data)
            except Exception as e:
                parse_errors.append(f"json decode error: {e}: {data[:120]}")
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("choices"), list):
                schema_errors.append(f"chunk missing choices list: {data[:120]}")
                continue
            chunks += 1
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta")
                if not isinstance(delta, dict):
                    schema_errors.append(f"choice missing delta dict: {ch}")
                    continue
                if delta.get("role"):
                    roles_seen.append(str(delta["role"]))
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c_txt or r_txt:
                    if t_first_tok is None:
                        t_first_tok = time.perf_counter()
                    if c_txt:
                        content_parts.append(str(c_txt))
                    if r_txt:
                        reasoning_parts.append(str(r_txt))
                for tc in delta.get("tool_calls") or []:
                    if t_first_tok is None:
                        t_first_tok = time.perf_counter()
                    idx = int(tc.get("index", 0))
                    st = tool_acc.setdefault(idx, {"id": "", "type": "function", "name": "", "arguments": ""})
                    if tc.get("id"):
                        st["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    st["name"] += str(fn.get("name") or "")
                    st["arguments"] += str(fn.get("arguments") or "")

    t_end = time.perf_counter()
    wall_s = t_end - t_submit
    ttft_ms = ((t_first_tok or t_end) - t_submit) * 1000.0
    decode_s = (t_end - t_first_tok) if t_first_tok is not None else wall_s
    ct = int(usage.get("completion_tokens") or 0)
    if ct > 1 and decode_s > 0:
        decode_tps = (ct - 1) / decode_s
        tpot_ms = (decode_s * 1000.0) / (ct - 1)
    elif ct > 0 and wall_s > 0:
        decode_tps = ct / wall_s
        tpot_ms = (wall_s * 1000.0) / ct
    else:
        decode_tps = None
        tpot_ms = None

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    assembled_tools = [
        {
            "id": st["id"] or f"call_{idx}",
            "type": st["type"],
            "function": {"name": st["name"], "arguments": st["arguments"]},
        }
        for idx, st in sorted(tool_acc.items())
    ]
    tool_json_valid = True
    for tc in assembled_tools:
        try:
            parsed = json.loads(tc["function"]["arguments"] or "{}")
            if not isinstance(parsed, dict):
                tool_json_valid = False
        except Exception:
            tool_json_valid = False

    leaks = CONTROL_LEAK_RE.findall(content + "\n" + reasoning + "\n" + json.dumps(assembled_tools))
    sse_valid = (
        status == 200
        and "text/event-stream" in ctype.lower()
        and done_seen
        and chunks >= 1
        and not parse_errors
        and not schema_errors
        and finish_reason is not None
        and len(leaks) == 0
        and tool_json_valid
    )
    return {
        "http_status": status,
        "content_type": ctype,
        "sse_valid": sse_valid,
        "done_seen": done_seen,
        "chunks": chunks,
        "roles_seen": roles_seen,
        "parse_errors": parse_errors,
        "schema_errors": schema_errors,
        "control_leaks": leaks,
        "tool_json_valid": tool_json_valid,
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
        "t_submit": t_submit,
        "t_first_byte": t_first_byte,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "wall_s": round(wall_s, 4),
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "client_decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "content": content,
        "reasoning": reasoning,
        "tool_calls": assembled_tools,
    }

def _extract_cache_n(resp: dict[str, Any]) -> int:
    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}
    if isinstance(timings.get("cache_n"), (int, float)):
        return int(timings["cache_n"])
    ptd = usage.get("prompt_tokens_details") or {}
    if isinstance(ptd.get("cached_tokens"), (int, float)):
        return int(ptd["cached_tokens"])
    return 0
