"""HTTP client for the OpenAI-compatible llama-server API."""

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

from .core import NO_THINK_CHAT_TEMPLATE_KWARGS, SCRIPT_VERSION, _finite_num, rint, rnum, sha256_text

# ============================================================================
# HTTP client (http.client avoids proxy env surprises for localhost)
# ============================================================================

def normalize_base_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u.rstrip("/")

def parse_base_url(url: str) -> tuple[str, str, int, str]:
    p = urllib.parse.urlsplit(url)
    scheme = p.scheme.lower()
    if scheme not in ("http", "https") or not p.hostname:
        raise ValueError(f"invalid base URL: {url!r}")
    port = p.port or (443 if scheme == "https" else 80)
    prefix = p.path.rstrip("/")
    return scheme, p.hostname, port, prefix

def _http_request(
    base_url: str,
    method: str,
    path: str,
    payload: Any = None,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    scheme, host, port, prefix = parse_base_url(base_url)
    target = prefix + path
    body: bytes | None = None
    headers = {
        "Accept": "application/json",
        "Connection": "close",
        "User-Agent": f"fast_roi_bench/{SCRIPT_VERSION}",
    }
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn: http.client.HTTPConnection | None = None
    t0 = time.perf_counter()
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=timeout, context=ssl.create_default_context()
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request(method, target, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        wall_s = time.perf_counter() - t0
        return {
            "ok": True,
            "http_status": resp.status,
            "raw": raw,
            "wall_s": wall_s,
            "error": None,
        }
    except (socket.timeout, TimeoutError):
        return {
            "ok": False,
            "http_status": None,
            "raw": b"",
            "wall_s": time.perf_counter() - t0,
            "error": f"timeout after {timeout:.1f}s",
        }
    except Exception as exc:
        return {
            "ok": False,
            "http_status": None,
            "raw": b"",
            "wall_s": time.perf_counter() - t0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

def get_health(base_url: str, timeout: float = 15.0) -> dict[str, Any]:
    res = _http_request(base_url, "GET", "/health", None, timeout=timeout)
    body_text = res["raw"].decode("utf-8", "replace")[:1000] if res.get("raw") else ""
    parsed: Any = None
    if body_text:
        try:
            parsed = json.loads(body_text)
        except Exception:
            parsed = None
    err_text = res.get("error") or ""
    err_l = err_text.lower()
    refused = bool(
        "connectionrefused" in err_l
        or "actively refused" in err_l
        or "winerror 10061" in err_l
        or "[errno 111]" in err_l
    )
    dropped = bool(
        "remotedisconnected" in err_l
        or "connectionreset" in err_l
        or "connectionaborted" in err_l
        or "closed connection" in err_l
        or "incomplete read" in err_l
    )
    return {
        "ok": bool(res["ok"] and res["http_status"] is not None),
        "http_status": res["http_status"],
        "wall_ms": rnum(res["wall_s"] * 1000.0, 2),
        "body": parsed if parsed is not None else body_text,
        "error": res["error"],
        "refused": refused,
        "dropped": dropped,
    }

def _extract_vision_capability(
    obj: dict[str, Any],
) -> tuple[dict[str, Any], bool | None, dict[str, Any]]:
    """Extract modalities.vision and hardware_info from a /props JSON object."""
    hw_raw = obj.get("hardware_info")
    hw = dict(hw_raw) if isinstance(hw_raw, dict) else {}
    modalities: dict[str, Any] = {}
    for cand in (obj.get("modalities"), hw.get("modalities")):
        if isinstance(cand, dict):
            modalities.update(cand)
    raw_vision = modalities.get("vision")
    if not isinstance(raw_vision, bool):
        for cand in (obj.get("vision"), hw.get("vision")):
            if isinstance(cand, bool):
                raw_vision = cand
                break
    vision: bool | None = raw_vision if isinstance(raw_vision, bool) else None
    if vision is not None:
        modalities["vision"] = vision
    hw_modalities = hw.get("modalities") if isinstance(hw.get("modalities"), dict) else {}
    merged_modalities = dict(hw_modalities)
    merged_modalities.update(modalities)
    if vision is not None:
        merged_modalities["vision"] = vision
    hw["modalities"] = merged_modalities
    return modalities, vision, hw

def get_props(base_url: str, timeout: float = 15.0) -> dict[str, Any]:
    """Fast /props probe reporting modalities.vision in hardware_info."""
    res = _http_request(base_url, "GET", "/props", None, timeout=timeout)
    status = res.get("http_status")
    raw = res.get("raw") or b""
    body_text = raw.decode("utf-8", "replace")[:200000] if raw else ""
    parsed: Any = None
    parse_error: str | None = None
    if body_text:
        try:
            parsed = json.loads(body_text)
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
    http_ok = bool(res["ok"] and status is not None and 200 <= status < 300)
    obj = parsed if isinstance(parsed, dict) else {}
    modalities, vision, hardware_info = _extract_vision_capability(obj)
    vision_ready: bool | None = True if vision is True else (False if vision is False else None)
    return {
        "ok": bool(http_ok and isinstance(parsed, dict)),
        "http_status": status,
        "wall_ms": rnum(res["wall_s"] * 1000.0, 2),
        "error": res["error"] or parse_error,
        "modalities": modalities,
        "modalities_vision": vision,
        "vision_ready": vision_ready,
        "hardware_info": hardware_info,
        "raw_keys": sorted(obj.keys())[:60] if obj else [],
        "body_head": body_text[:800] if (not http_ok or not isinstance(parsed, dict)) else "",
    }

def check_server_pid(pid: int | None) -> dict[str, Any] | None:
    """Read-only process liveness check (never sends a terminating signal)."""
    if pid is None:
        return None
    if pid <= 0:
        return {"pid": pid, "alive": False, "error": "invalid PID"}
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            process_query_limited = 0x1000
            still_active = 259
            handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
            if not handle:
                err = ctypes.get_last_error()
                if err in (87, 1168):  # ERROR_INVALID_PARAMETER / ERROR_NOT_FOUND
                    return {"pid": int(pid), "alive": False, "error": f"OpenProcess winerror={err}"}
                return {"pid": int(pid), "alive": None, "error": f"OpenProcess winerror={err}"}
            try:
                code = wintypes.DWORD(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    alive = int(code.value) == still_active
                    return {"pid": int(pid), "alive": alive, "exit_code": int(code.value)}
                return {
                    "pid": int(pid),
                    "alive": None,
                    "error": f"GetExitCodeProcess winerror={ctypes.get_last_error()}",
                }
            finally:
                kernel32.CloseHandle(handle)
        except Exception as exc:
            return {"pid": int(pid), "alive": None, "error": f"{type(exc).__name__}: {exc}"}
    try:
        os.kill(int(pid), 0)
        return {"pid": int(pid), "alive": True}
    except ProcessLookupError:
        return {"pid": int(pid), "alive": False, "error": "process not found"}
    except PermissionError:
        return {"pid": int(pid), "alive": True}
    except Exception as exc:
        return {"pid": int(pid), "alive": None, "error": f"{type(exc).__name__}: {exc}"}

def tokenize_count_best_effort(base_url: str, content: str, timeout: float) -> int | None:
    """Optional llama-server /tokenize probe used only to calibrate long prompts.

    Falls back to None (estimate-based sizing) if the endpoint is absent or errors;
    it is never part of a timed benchmark request.
    """
    payload = {"content": content}
    res = _http_request(
        base_url, "POST", "/tokenize", payload, timeout=min(max(timeout, 10.0), 120.0)
    )
    if not res["ok"] or res["http_status"] != 200:
        return None
    try:
        obj = json.loads(res["raw"].decode("utf-8", "replace"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    toks = obj.get("tokens")
    if isinstance(toks, list):
        return len(toks)
    cnt = rint(obj.get("count"))
    return cnt

def _req_failed(
    error: str,
    wall_s: float,
    http_status: int | None = None,
    raw: bytes = b"",
) -> dict[str, Any]:
    wall_ms = rnum(wall_s * 1000.0, 2) or 0.0
    raw_head = raw[:500].decode("utf-8", "replace") if raw else ""
    metrics = {
        "wall_ms": wall_ms,
        "prefill_tps": None,
        "prompt_ms": None,
        "prompt_tokens": None,
        "cache_n": None,
        "cache_ratio": None,
        "decode_tps": None,
        "predicted_ms": None,
        "predicted_tokens": None,
        "step_ms": None,
        "ttft_ms": None,
        "draft_n": None,
        "draft_n_accepted": None,
        "draft_accept_pct": None,
        "wall_decode_tps": None,
    }
    return {
        "ok": False,
        "error": error,
        "http_status": http_status,
        "wall_s": rnum(wall_s, 4),
        "wall_ms": wall_ms,
        "raw_head": raw_head,
        "content": "",
        "reasoning": "",
        "tool_calls": [],
        "finish_reason": None,
        "usage": {},
        "timings": {},
        "metrics": metrics,
        "timings_present": False,
    }

def parse_chat_response(obj: dict[str, Any], wall_s: float, http_status: int) -> dict[str, Any]:
    choices = obj.get("choices") if isinstance(obj.get("choices"), list) else []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(
            str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in content
        )
    elif content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    timings = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}

    wall_ms = wall_s * 1000.0
    prompt_n = rint(timings.get("prompt_n"))
    if prompt_n is None:
        prompt_n = rint(usage.get("prompt_tokens"))
    predicted_n = rint(timings.get("predicted_n"))
    if predicted_n is None:
        predicted_n = rint(usage.get("completion_tokens"))
    prompt_ms = _finite_num(timings.get("prompt_ms"))
    predicted_ms = _finite_num(timings.get("predicted_ms"))
    prompt_tps = _finite_num(timings.get("prompt_per_second"))
    predicted_tps = _finite_num(timings.get("predicted_per_second"))
    cache_n = rint(timings.get("cache_n")) or 0
    draft_n = rint(timings.get("draft_n"))
    draft_acc = rint(timings.get("draft_n_accepted"))

    if prompt_tps is None and prompt_ms and prompt_ms > 0 and prompt_n is not None:
        prompt_tps = prompt_n / (prompt_ms / 1000.0)
    if predicted_tps is None and predicted_ms and predicted_ms > 0 and predicted_n is not None:
        predicted_tps = predicted_n / (predicted_ms / 1000.0)
    if predicted_ms is None and predicted_n:
        # Last-resort fallback for a non-llama.cpp OpenAI-compatible server.
        predicted_ms = wall_ms
    if predicted_tps is None and predicted_n and predicted_ms and predicted_ms > 0:
        predicted_tps = predicted_n / (predicted_ms / 1000.0)
    if prompt_ms is None and prompt_tps and prompt_tps > 0 and prompt_n is not None:
        prompt_ms = prompt_n / prompt_tps * 1000.0

    step_ms = None
    if predicted_ms is not None and predicted_n and predicted_n > 0:
        step_ms = predicted_ms / predicted_n
    elif predicted_tps and predicted_tps > 0:
        step_ms = 1000.0 / predicted_tps

    ttft_ms = None
    if predicted_ms is not None and wall_ms >= 0:
        ttft_ms = max(0.0, wall_ms - predicted_ms)
    elif prompt_ms is not None:
        ttft_ms = prompt_ms

    draft_pct = None
    if draft_n and draft_n > 0 and draft_acc is not None:
        draft_pct = 100.0 * draft_acc / draft_n
    cache_ratio = None
    if cache_n is not None and prompt_n and prompt_n > 0:
        cache_ratio = 100.0 * cache_n / prompt_n
    wall_decode_tps = None
    if predicted_n and wall_s > 0:
        wall_decode_tps = predicted_n / wall_s

    metrics = {
        "wall_ms": rnum(wall_ms, 3),
        "prefill_tps": rnum(prompt_tps, 3),
        "prompt_ms": rnum(prompt_ms, 3),
        "prompt_tokens": prompt_n,
        "cache_n": cache_n,
        "cache_ratio": rnum(cache_ratio, 3),
        "decode_tps": rnum(predicted_tps, 3),
        "predicted_ms": rnum(predicted_ms, 3),
        "predicted_tokens": predicted_n,
        "step_ms": rnum(step_ms, 4),
        "ttft_ms": rnum(ttft_ms, 3),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_pct": rnum(draft_pct, 3),
        "wall_decode_tps": rnum(wall_decode_tps, 3),
    }
    return {
        "ok": True,
        "error": None,
        "http_status": http_status,
        "wall_s": rnum(wall_s, 4),
        "wall_ms": rnum(wall_ms, 3),
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": first.get("finish_reason"),
        "usage": usage,
        "timings": timings,
        "metrics": metrics,
        "timings_present": bool(timings),
    }

def merge_request_extra(
    extra: dict[str, Any] | None,
    *,
    no_think: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return a new request-extra dict with optional chat_template_kwargs injection."""
    if not extra and not no_think and not chat_template_kwargs:
        return None
    out: dict[str, Any] = dict(extra or {})
    if no_think or chat_template_kwargs:
        existing = out.get("chat_template_kwargs")
        merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
        if no_think:
            merged.update(NO_THINK_CHAT_TEMPLATE_KWARGS)
        if chat_template_kwargs:
            merged.update(chat_template_kwargs)
        out["chat_template_kwargs"] = merged
    return out

def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout: float,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if tool_choice:
        payload["tool_choice"] = tool_choice
    if extra:
        payload.update(extra)
    res = _http_request(base_url, "POST", "/v1/chat/completions", payload, timeout=timeout)
    wall_s = res["wall_s"]
    if not res["ok"]:
        return _req_failed(res["error"], wall_s, res["http_status"], res["raw"])
    status = res["http_status"]
    raw = res["raw"]
    if status is None or status < 200 or status >= 300:
        return _req_failed(f"HTTP {status}: {raw[:400].decode('utf-8', 'replace')}", wall_s, status, raw)
    try:
        obj = json.loads(raw.decode("utf-8", "replace"))
    except Exception as exc:
        return _req_failed(f"invalid JSON response: {exc}", wall_s, status, raw)
    if not isinstance(obj, dict):
        return _req_failed("response JSON is not an object", wall_s, status, raw)
    return parse_chat_response(obj, wall_s, status)

def summarize_req(req: dict[str, Any], head_len: int = 240) -> dict[str, Any]:
    content = req.get("content") or ""
    reasoning = req.get("reasoning") or ""
    return {
        "ok": bool(req.get("ok")),
        "error": req.get("error"),
        "http_status": req.get("http_status"),
        "wall_ms": rnum(req.get("wall_ms"), 3),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "content_head": content[:head_len],
        "reasoning_head": reasoning[:head_len],
        "content_sha256": sha256_text(content) if content else None,
        "text_sha256": sha256_text(content + "\n---\n" + reasoning) if (content or reasoning) else None,
        "finish_reason": req.get("finish_reason"),
        "usage": req.get("usage") or {},
        "timings": req.get("timings") or {},
        "metrics": req.get("metrics") or {},
    }
