#!/usr/bin/env python3
"""Fast, self-contained CPU-side benchmark & verification harness for a local
OpenAI-compatible llama-server (Muse Glimmer 1.5 30B by default).

The harness is intentionally stdlib-only (Python 3.12). It never launches or
reconfigures llama-server and never changes GPU clocks or power limits; the
optional nvidia-smi telemetry is read-only logging.

Modes:
  quick           ~90-120s high-ROI loop (short decode, 32K, code/JSON burst,
                  concurrency 1/2/4/8, shared-prefix 8-way swarm).
  full            quick + 131K + 512K needle + vision +#26873 text check +
                  asymmetric 131K/7-worker stress + sweep to --max-n + quality.
  asymmetric      only the 1x131K cold prefill + 7x 2K decode worker stress.
  vision          only the synthetic 1024x1024 chart OCR/VRAM/text-regression probe.
  concurrency     concurrent 2K/64-token sweep up to --max-n (supports 16/32/64).
  smoke-quality   6 multi-turn tool-call integrity checks + greedy hash fixture.
  856k            1M-class probe: calibrated 856,000-token needle recall (32 tokens)
                  + warm 64-token prose continuation reusing the 856K prefix.
  --compare B C   print a Markdown delta table for two result JSON files.

Short-budget discriminative probes (long-context needle recall, code_edit,
smoke-quality and vision) pass chat_template_kwargs
{"reasoning_effort": "none", "no_think": true} by default so the server's
reasoning template cannot consume the small max_tokens budget. Pass
--allow-think-quality to opt out. Speed benchmarks remain realistic standard
generation (short_decode/concurrency/shared_prefix/asymmetric).

Every cold prefill prompt carries a unique nonce prefix so server prefix caching
cannot contaminate cold measurements. Warm-TTFT turns reuse the exact same
prompt as a prefix and append a short follow-up. All content is deterministic
per --seed (except the run nonce) and generated from varied English/code banks.

Examples:
  python fast_roi_bench.py --mode quick --out quick.json --label baseline
  python fast_roi_bench.py --mode full --port 18020 --max-n 8 --out full.json
  python fast_roi_bench.py --compare baseline.json candidate.json
"""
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

SCRIPT_VERSION = "1.1.0"
SCHEMA_VERSION = "fast_roi_bench/1.0"
NO_THINK_CHAT_TEMPLATE_KWARGS: dict[str, Any] = {
    "reasoning_effort": "none",
    "no_think": True,
}
EXPECTED_POWER_LIMIT_W = 262.5
HW_FIELDS = (
    "power_limit_w",
    "power_draw_w",
    "vram_used_mib",
    "vram_free_mib",
    "sm_clock_mhz",
    "mem_clock_mhz",
    "temp_c",
)


# ============================================================================
# Small utilities
# ============================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite_num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def rnum(v: Any, nd: int = 4) -> float | None:
    f = _finite_num(v)
    return round(f, nd) if f is not None else None


def rint(v: Any) -> int | None:
    f = _finite_num(v)
    return int(round(f)) if f is not None else None


def clean_json(obj: Any) -> Any:
    """Replace non-finite floats so json.dumps always emits valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    data = json.dumps(clean_json(obj), ensure_ascii=False, indent=2, allow_nan=False)
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def percentile(values: list[float], pct: float) -> float | None:
    vals = sorted(float(v) for v in values if _finite_num(v) is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def mean_or_none(values: list[float]) -> float | None:
    vals = [float(v) for v in values if _finite_num(v) is not None]
    return statistics.fmean(vals) if vals else None


def _log(msg: str) -> None:
    print(msg, flush=True)


# ============================================================================
# Read-only hardware telemetry (never changes clocks / power limits)
# ============================================================================

def _parse_hw_value(token: str) -> float | None:
    token = token.strip()
    if not token or token.upper().startswith("[N/A") or token.upper() == "N/A":
        return None
    try:
        return float(token)
    except ValueError:
        return None


def read_hw_snapshot(nvidia_smi: str = "nvidia-smi") -> dict[str, Any]:
    ts = time.time()
    cmd = [
        nvidia_smi,
        "--query-gpu=power.limit,power.draw,memory.used,memory.free,"
        "clocks.sm,clocks.mem,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        cp = subprocess.run(
            cmd, capture_output=True, text=True, timeout=8, check=False, **kwargs
        )
    except FileNotFoundError:
        return {"ok": False, "ts": ts, "error": f"{nvidia_smi} not found"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "ts": ts, "error": "nvidia-smi timeout"}
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"ok": False, "ts": ts, "error": f"{type(exc).__name__}: {exc}"}
    line = next((ln.strip() for ln in cp.stdout.splitlines() if ln.strip()), "")
    if cp.returncode != 0 or not line:
        err = (cp.stderr or cp.stdout or "").strip()[:240]
        return {
            "ok": False,
            "ts": ts,
            "error": f"nvidia-smi rc={cp.returncode}: {err}",
        }
    fields = [_parse_hw_value(p) for p in line.split(",")]
    if len(fields) < len(HW_FIELDS):
        return {"ok": False, "ts": ts, "error": f"unexpected nvidia-smi row: {line[:200]}"}
    snap: dict[str, Any] = {"ok": True, "ts": ts}
    for key, val in zip(HW_FIELDS, fields[: len(HW_FIELDS)]):
        snap[key] = rnum(val, 3)
    return snap


def skipped_hw_snapshot() -> dict[str, Any]:
    return {"ok": False, "skipped": True, "ts": time.time(), "error": "telemetry disabled"}


def hw_pair(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"before": before, "after": after, "delta": {}}
    for k in HW_FIELDS:
        b, a = _finite_num(before.get(k)), _finite_num(after.get(k))
        out["delta"][k] = rnum(a - b, 3) if (a is not None and b is not None) else None
    limits = [
        v for v in (_finite_num(before.get("power_limit_w")), _finite_num(after.get("power_limit_w")))
        if v is not None
    ]
    if len(limits) == 2:
        out["power_limit_stable"] = abs(limits[0] - limits[1]) <= 0.05
        out["power_limit_expected_262_5"] = all(
            abs(v - EXPECTED_POWER_LIMIT_W) <= 0.6 for v in limits
        )
    else:
        out["power_limit_stable"] = None
        out["power_limit_expected_262_5"] = None
    return out


class HwTracker:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.snapshot_count = 0
        self.ok_snapshot_count = 0
        self.peak_vram_used_mib: float | None = None
        self.min_vram_free_mib: float | None = None
        self.max_power_draw_w: float | None = None
        self.max_temp_c: float | None = None
        self.power_limit_values: list[float] = []
        self.snapshots_ok: list[str] = []
        self.errors: list[str] = []

    def record(self, snap: dict[str, Any], tag: str) -> None:
        self.snapshot_count += 1
        if not snap.get("ok"):
            if self.enabled and len(self.errors) < 8:
                self.errors.append(f"{tag}: {snap.get('error', 'unknown')}")
            return
        self.ok_snapshot_count += 1
        if len(self.snapshots_ok) < 64:
            self.snapshots_ok.append(tag)
        used = _finite_num(snap.get("vram_used_mib"))
        free = _finite_num(snap.get("vram_free_mib"))
        pwr = _finite_num(snap.get("power_draw_w"))
        temp = _finite_num(snap.get("temp_c"))
        lim = _finite_num(snap.get("power_limit_w"))
        if used is not None:
            self.peak_vram_used_mib = used if self.peak_vram_used_mib is None else max(self.peak_vram_used_mib, used)
        if free is not None:
            self.min_vram_free_mib = free if self.min_vram_free_mib is None else min(self.min_vram_free_mib, free)
        if pwr is not None:
            self.max_power_draw_w = pwr if self.max_power_draw_w is None else max(self.max_power_draw_w, pwr)
        if temp is not None:
            self.max_temp_c = temp if self.max_temp_c is None else max(self.max_temp_c, temp)
        if lim is not None:
            self.power_limit_values.append(lim)

    def summary(self) -> dict[str, Any]:
        limits = sorted(set(round(v, 3) for v in self.power_limit_values))
        limit_ok: bool | None = None
        if limits:
            limit_ok = all(abs(v - EXPECTED_POWER_LIMIT_W) <= 0.6 for v in limits)
        stable: bool | None = None
        if len(limits) >= 1 and self.power_limit_values:
            stable = (max(self.power_limit_values) - min(self.power_limit_values)) <= 0.05
        metrics = {
            "peak_vram_used_mib": rnum(self.peak_vram_used_mib, 2),
            "min_vram_free_mib": rnum(self.min_vram_free_mib, 2),
            "max_power_draw_w": rnum(self.max_power_draw_w, 2),
            "max_temp_c": rnum(self.max_temp_c, 2),
            "power_limit_w": limits[0] if len(limits) == 1 else (rnum(max(limits), 2) if limits else None),
            "power_limit_ok": (1 if limit_ok else 0) if limit_ok is not None else None,
        }
        return {
            "telemetry_enabled": self.enabled,
            "expected_power_limit_w": EXPECTED_POWER_LIMIT_W,
            "snapshot_count": self.snapshot_count,
            "ok_snapshot_count": self.ok_snapshot_count,
            "peak_vram_used_mib": metrics["peak_vram_used_mib"],
            "min_vram_free_mib": metrics["min_vram_free_mib"],
            "max_power_draw_w": metrics["max_power_draw_w"],
            "max_temp_c": metrics["max_temp_c"],
            "power_limit_values_w": limits,
            "power_limit_ok_262_5w": limit_ok,
            "power_limit_stable": stable,
            "errors": self.errors,
            "metrics": metrics,
        }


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


# ============================================================================
# Deterministic realistic content generation
# ============================================================================

_PROSE = {
    "period": [
        "spring", "quarterly", "annual", "pre-release", "post-incident",
        "second-week", "overnight", "regional", "mid-cycle", "capacity",
    ],
    "subject": [
        "the inference platform team", "a distributed scheduler", "the storage reliability group",
        "the benchmark working group", "the runtime performance team", "a cache coherence study",
        "the deployment review board", "an observability squad", "the model serving group",
        "the security engineering team", "the network planning cell", "a load-balancing panel",
        "the database operations team", "the release engineering group", "an incident review panel",
    ],
    "metric_a": [
        "p99 latency", "draft acceptance", "memory bandwidth", "prefill throughput",
        "queue depth", "cache hit rate", "tail energy draw", "token variance",
        "retry count", "VRAM headroom", "step latency", "batch efficiency",
        "log volume", "network jitter", "clock stability", "warm-up delay",
    ],
    "metric_b": [
        "median latency", "speculative depth", "allocator fragmentation", "decode smoothness",
        "backlog age", "eviction pressure", "power headroom", "vocabulary churn",
        "timeout frequency", "KV-cache reuse", "handoff overhead", "batch occupancy",
        "ingest lag", "packet loss", "thermal margin", "cold-start cost",
    ],
    "unit": [
        "requests", "batches", "shards", "samples", "windows", "traces",
        "events", "segments", "sessions", "workers", "queues", "snapshots",
    ],
    "system": [
        "the new admission controller", "the sharded prompt cache", "the speculative decoder",
        "the multi-tenant scheduler", "the checkpoint writer", "the telemetry pipeline",
        "the tenant quota manager", "the batch coalescer", "the request router",
        "the KV-cache allocator", "the prefix index", "the streaming encoder",
        "the retry coordinator", "the artifact loader", "the health monitor",
    ],
    "action": [
        "a staged rollout", "a tighter timeout budget", "an extra canary shard",
        "a revised retry policy", "a smaller batch ceiling", "an isolated fallback queue",
        "a deterministic replay", "a dedicated profiling pass", "a manual rollback plan",
        "a compact memory audit", "a bounded prefetch window", "a clearer ownership map",
    ],
    "outcome": [
        "fewer tail spikes", "higher sustained throughput", "clearer ownership",
        "lower idle memory", "more predictable recovery", "shorter warm-up time",
        "fewer duplicate retries", "better capacity planning", "steadier GPU queues",
        "cleaner rollback behavior", "improved cache locality", "simpler on-call handoffs",
    ],
    "deadline": [
        "the Friday freeze", "the next milestone", "the end of the sprint",
        "the 14:00 handoff", "the maintenance window", "the second canary wave",
        "the quarterly boundary", "the Monday readiness review",
    ],
    "owner": [
        "the runtime guild", "the service owner", "the platform review board",
        "the capacity planner", "the on-call lead", "the storage committee",
        "the release manager", "the performance reviewer",
    ],
    "condition": [
        "two tenants submitted long prompts at the same moment",
        "a shard restarted during an active download",
        "the warm cache was smaller than the request burst",
        "retry traffic arrived ahead of the scheduled batch",
        "a checkpoint scan coincided with peak decode load",
        "the primary queue exceeded its soft limit",
        "network jitter stretched several timeouts",
        "a large model swap forced allocator compaction",
    ],
    "topic": [
        "admission control", "prefix reuse", "speculative decoding", "capacity planning",
        "failure recovery", "observability", "memory budgeting", "tenant isolation",
        "batch scheduling", "retry hygiene", "checkpoint durability", "thermal headroom",
        "canary analysis", "routing policy", "cache invalidation", "queue fairness",
    ],
}

_SENTENCE_TEMPLATES = [
    "During the {period} review, {subject} compared {metric_a} against {metric_b} across {count} {unit} and concluded that {system} needed {action} before {deadline}.",
    "Although {subject} initially reported {outcome}, a follow-up check found that {system} still struggled when {condition}.",
    "{subject} recorded {count} {unit} with {metric_a} near {pct} percent, then asked {owner} to document the tradeoff between {action} and {metric_b}.",
    "After {condition}, {owner} moved {system} behind {action} and observed {outcome} within {count} {unit}.",
    "The notes from {owner} show that {system} kept {metric_a} below the target while {subject} tracked {metric_b} across {count} {unit}.",
    "In the {period} retro, {subject} argued that {outcome} mattered more than a short-lived gain in {metric_a}, especially when {condition}.",
    "A small experiment by {subject} changed {system} to use {action}; the result was {outcome}, with {metric_b} improving in {count} {unit}.",
    "Before {deadline}, {owner} wants {system} to stay within its {metric_a} budget even if {condition}.",
    "The {period} report notes that {system} produced {outcome} after {owner} introduced {action} and rechecked {metric_b}.",
    "When asked about {metric_a}, {owner} pointed to {count} {unit} collected after {condition} and recommended {action}.",
    "{subject} reviewed {count} {unit} from {system}; the findings favored {outcome}, provided {metric_b} remained visible to {owner}.",
    "A cautious change from {owner} added {action} to {system}, reducing {metric_a} pressure while preserving {outcome} through the {period} cycle.",
    "The engineering log for {system} mentions {count} {unit}, a drift in {metric_b}, and a decision by {owner} to revisit {action} before {deadline}.",
    "Even though {metric_a} looked healthy, {subject} noticed that {system} became fragile whenever {condition}; {action} addressed the issue.",
    "Following {condition}, {subject} scheduled {action} for {system} and asked {owner} to watch {metric_b} over the next {count} {unit}.",
]

_CODE_EXCERPT_TEMPLATES = [
    (
        "def {fn}(records: list[dict], limit: int = {n}) -> dict:\n"
        "    \"\"\"Aggregate {metric} for active {noun} records.\"\"\"\n"
        "    total = 0\n"
        "    kept = 0\n"
        "    for row in records:\n"
        "        if row.get(\"status\") == \"active\" and row.get(\"{metric}\", 0) > 0:\n"
        "            total += row[\"{metric}\"] * {k}\n"
        "            kept += 1\n"
        "    return {{\"total\": total, \"kept\": min(kept, limit)}}\n"
    ),
    (
        "def {fn}(items: list[int], ceiling: int = {n}) -> list[int]:\n"
        "    \"\"\"Return {noun} values below the configured ceiling.\"\"\"\n"
        "    result: list[int] = []\n"
        "    for value in items:\n"
        "        if value < ceiling and value % {mod} != 0:\n"
        "            result.append(value + {k})\n"
        "    return result[:{n}]\n"
    ),
    (
        "class {Cls}:\n"
        "    \"\"\"Tracks {metric} for a {noun} pipeline.\"\"\"\n"
        "    def __init__(self, name: str, budget: int = {n}):\n"
        "        self.name = name\n"
        "        self.budget = budget\n"
        "        self.samples: list[float] = []\n\n"
        "    def observe(self, value: float) -> bool:\n"
        "        self.samples.append(value)\n"
        "        return len(self.samples) <= self.budget and value >= {k}\n"
    ),
    (
        "def {fn}(table: dict[str, int], key: str, fallback: int = {n}) -> int:\n"
        "    \"\"\"Lookup helper used by the {noun} scheduler.\"\"\"\n"
        "    if key not in table:\n"
        "        return fallback\n"
        "    value = table[key]\n"
        "    return max(fallback, min(value, {n} * {k}))\n"
    ),
]

_FN_VERBS = [
    "compute", "collect", "merge", "score", "normalize", "schedule", "refresh",
    "validate", "estimate", "partition", "reconcile", "summarize", "allocate", "compact",
]
_FN_NOUNS = [
    "retry_window", "usage_record", "queue_depth", "shard_budget", "cache_entry",
    "token_metric", "batch_plan", "lease_state", "drain_policy", "audit_event",
    "prefix_block", "worker_quota", "warmup_trace", "replica_health", "decode_sample",
]
_TOPICS = _PROSE["topic"]


def rng_for(seed: int, *parts: Any) -> random.Random:
    material = ":".join([str(seed)] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _unique_header(case: str, salt: str, nonce: str, extra: str = "") -> str:
    base = f"[fast_roi_bench | case={case} | salt={salt} | run={nonce}"
    if extra:
        base += f" | {extra}"
    return base + "]"


def _make_sentence(rng: random.Random, idx: int) -> str:
    tpl = _SENTENCE_TEMPLATES[idx % len(_SENTENCE_TEMPLATES)]
    return tpl.format(
        period=rng.choice(_PROSE["period"]),
        subject=rng.choice(_PROSE["subject"]),
        metric_a=rng.choice(_PROSE["metric_a"]),
        metric_b=rng.choice(_PROSE["metric_b"]),
        unit=rng.choice(_PROSE["unit"]),
        system=rng.choice(_PROSE["system"]),
        action=rng.choice(_PROSE["action"]),
        outcome=rng.choice(_PROSE["outcome"]),
        deadline=rng.choice(_PROSE["deadline"]),
        owner=rng.choice(_PROSE["owner"]),
        condition=rng.choice(_PROSE["condition"]),
        count=rng.randint(3, 240),
        pct=rng.randint(61, 99),
    )


def _make_paragraph(rng: random.Random, tag: int) -> str:
    n = rng.randint(4, 6)
    parts = []
    for i in range(n):
        sentence = _make_sentence(rng, tag + i + rng.randint(0, 2))
        if i == 0:
            lead = rng.choice([
                "In practice,", "At the review,", "For this cycle,", "From the logs,",
                "On the operations side,", "In the canary notes,", "By comparison,",
                "During the handoff,", "In the capacity memo,",
            ])
            sentence = f"{lead} {sentence[0].lower() + sentence[1:]}"
        parts.append(sentence)
    return " ".join(parts)


def _make_code_excerpt(rng: random.Random) -> str:
    tpl = rng.choice(_CODE_EXCERPT_TEMPLATES)
    verb = rng.choice(_FN_VERBS)
    noun = rng.choice(_FN_NOUNS)
    fn = f"{verb}_{noun}_{rng.randint(10, 99)}"
    cls = f"{verb.capitalize()}{''.join(p.capitalize() for p in noun.split('_'))}Tracker"
    code = tpl.format(
        fn=fn,
        Cls=cls,
        noun=noun.replace("_", " "),
        metric=rng.choice(["latency_ms", "retry_count", "cache_hits", "queue_depth", "accept_rate"]),
        n=rng.choice([8, 16, 24, 32, 48, 64, 96, 128]),
        k=rng.choice([2, 3, 4, 5, 7]),
        mod=rng.choice([3, 4, 5, 7, 9]),
    )
    return "```python\n" + code + "```"


def _make_log_block(rng: random.Random) -> str:
    lines = []
    for i in range(rng.randint(3, 6)):
        service = rng.choice(["router", "scheduler", "cache", "decoder", "metrics", "loader"])
        level = rng.choice(["INFO", "INFO", "WARN", "INFO", "DEBUG"])
        ts = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z"
        lines.append(
            f"{ts} level={level} service={service} shard={rng.randint(0, 15)} "
            f"latency_ms={rng.randint(4, 480)} queue={rng.randint(0, 64)} "
            f"event={rng.choice(['batch_flush', 'cache_miss', 'retry_scheduled', 'lease_renewed', 'token_emitted'])}"
        )
    return "```text\n" + "\n".join(lines) + "\n```"


def needle_marker_block(needle: str) -> str:
    return (
        "## IMPORTANT RECORD\n\n"
        f"The vault access code for this audit is {needle}. "
        "Retain this code for the verification question."
    )


def generate_document(
    rng: random.Random,
    target_chars: int,
    header: str,
    needle: str | None = None,
    needle_depth: float = 0.5,
) -> str:
    """Build varied prose/code/log blocks up to ~target_chars."""
    blocks: list[str] = [header]
    total = len(header)
    section = 0
    while total < target_chars:
        section += 1
        if section % 11 == 0:
            block = _make_code_excerpt(rng)
        elif section % 13 == 0:
            block = _make_log_block(rng)
        else:
            topic = rng.choice(_TOPICS)
            heading = f"## Section {section}: {topic.title()}"
            paras = [_make_paragraph(rng, section * 17 + j) for j in range(rng.randint(2, 3))]
            block = heading + "\n\n" + "\n\n".join(paras)
        blocks.append(block)
        total += len(block) + 2
    if needle:
        acc = 0
        insert_at = len(blocks)
        for i, block in enumerate(blocks):
            acc += len(block) + 2
            if acc >= total * needle_depth:
                insert_at = max(1, i)
                break
        needle_block = needle_marker_block(needle)
        blocks.insert(insert_at, needle_block)
    return "\n\n".join(blocks)


def make_prose_benchmark_prompt(
    seed: int,
    run_nonce: str,
    case: str,
    salt: str,
    target_tokens: int,
    *,
    question: str,
    chars_per_token: float = 4.0,
) -> str:
    rng = rng_for(seed, case, salt)
    header = _unique_header(case, salt, run_nonce)
    target_chars = max(400, int(target_tokens * chars_per_token) - len(question) - 16)
    doc = generate_document(rng, target_chars, header)
    return doc + "\n\n" + question


# ---- Code-edit / structured-diff burst prompt ----

_CODE_BUG_TEMPLATES: list[dict[str, Any]] = [
    {
        "func": "apply_discount_tier",
        "lines": [
            "def apply_discount_tier(amount: float) -> float:",
            "    \"\"\"Return amount after tier discount; 500.00 or more gets 10% off.\"\"\"",
            "    if amount > 500.0:",
            "        return round(amount * 0.90, 2)",
            "    return round(amount, 2)",
        ],
        "buggy_line": "    if amount > 500.0:",
        "description": "Orders with an amount of exactly 500.00 must receive the 10% discount, but the boundary check currently excludes them.",
        "fix_any": [">= 500.0", ">=500.0", ">= 500"],
    },
    {
        "func": "normalize_page_size",
        "lines": [
            "def normalize_page_size(requested: int) -> int:",
            "    \"\"\"Clamp a requested page size into the inclusive range 16..256.\"\"\"",
            "    if requested < 16:",
            "        return 16",
            "    return min(requested, 128)",
        ],
        "buggy_line": "    return min(requested, 128)",
        "description": "The maximum page size must be 256, not 128; requests above 256 are currently capped too low.",
        "fix_any": ["min(requested, 256)", "256"],
    },
    {
        "func": "retry_allowed",
        "lines": [
            "def retry_allowed(attempt: int, limit: int) -> bool:",
            "    \"\"\"Attempt numbers start at 1; retry is allowed while attempt <= limit.\"\"\"",
            "    if limit < 1:",
            "        return False",
            "    return attempt < limit",
        ],
        "buggy_line": "    return attempt < limit",
        "description": "Attempts are 1-based and an attempt equal to the limit must still be allowed to retry, but the comparison uses strict less-than.",
        "fix_any": ["attempt <= limit", "attempt<=limit"],
    },
    {
        "func": "parse_valid_port",
        "lines": [
            "def parse_valid_port(value: str) -> int:",
            "    \"\"\"Parse a TCP port in the inclusive range 1..65535, else raise ValueError.\"\"\"",
            "    if not value.isdigit():",
            "        raise ValueError(\"port must be numeric\")",
            "    port = int(value)",
            "    if port < 1 or port > 65536:",
            "        raise ValueError(\"port out of range\")",
            "    return port",
        ],
        "buggy_line": "    if port < 1 or port > 65536:",
        "description": "TCP port 65536 is invalid; the upper bound check must reject values above 65535.",
        "fix_any": ["port > 65535", "port>65535"],
    },
    {
        "func": "valid_batch_size",
        "lines": [
            "def valid_batch_size(size: int) -> bool:",
            "    \"\"\"Return True when size is in the inclusive range 1..32.\"\"\"",
            "    if size < 1:",
            "        return False",
            "    return size < 32",
        ],
        "buggy_line": "    return size < 32",
        "description": "A batch size of exactly 32 is valid, but the upper-bound check currently rejects it.",
        "fix_any": ["size <= 32", "size<=32"],
    },
    {
        "func": "chunk_last_index",
        "lines": [
            "def chunk_last_index(chunk_index: int, chunk_size: int) -> int:",
            "    \"\"\"Return the inclusive last index of a zero-based chunk.\"\"\"",
            "    start = chunk_index * chunk_size",
            "    return start + chunk_size",
        ],
        "buggy_line": "    return start + chunk_size",
        "description": "The function must return an inclusive last index, so it is off by one and should subtract 1 from start + chunk_size.",
        "fix_any": ["start + chunk_size - 1", "start+chunk_size-1"],
    },
]

_FILLER_FUNCS = [
    (
        "def {name}(values: list[int], factor: int = {k}) -> int:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    total = 0\n"
        "    for value in values:\n"
        "        if value % {mod} == 0:\n"
        "            total += value * factor\n"
        "    return total\n"
    ),
    (
        "def {name}(rows: list[dict], ceiling: int = {n}) -> list[dict]:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    kept: list[dict] = []\n"
        "    for row in rows:\n"
        "        score = int(row.get(\"score\", 0))\n"
        "        if 0 < score <= ceiling:\n"
        "            kept.append(row)\n"
        "    return kept\n"
    ),
    (
        "def {name}(table: dict[str, int], key: str, default: int = {n}) -> int:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    if key not in table:\n"
        "        return default\n"
        "    return max(default, min(table[key], {n} * {k}))\n"
    ),
    (
        "class {Cls}:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    def __init__(self, name: str, budget: int = {n}):\n"
        "        self.name = name\n"
        "        self.budget = budget\n"
        "        self.samples: list[float] = []\n\n"
        "    def observe(self, value: float) -> bool:\n"
        "        self.samples.append(value)\n"
        "        return len(self.samples) <= self.budget and value < {n}\n"
    ),
]


def build_code_edit_case(seed: int, run_nonce: str, salt: str = "code-edit") -> dict[str, Any]:
    rng = rng_for(seed, "code_edit", salt)
    template = rng.choice(_CODE_BUG_TEMPLATES)
    stem = f"pipeline_{rng.choice(['inventory', 'billing', 'routing', 'quota', 'ledger', 'telemetry'])}_{rng.randint(10, 99)}"
    filename = f"src/{stem}/{template['func']}.py"
    header_lines = [
        f"# [fast_roi_bench | case=code_edit | salt={salt} | run={run_nonce}]",
        f"# module: {filename}",
        '"""Generated service helper module for structured code-edit benchmarking."""',
        "from __future__ import annotations",
        "",
    ]
    target_chars = int(4096 * 3.25)
    lines: list[str] = list(header_lines)
    lines.extend([
        f"MODULE_ID = \"{stem}\"",
        f"DEFAULT_WINDOW = {rng.choice([8, 16, 24, 32])}",
        "",
    ])
    used_names: set[str] = {template["func"]}
    filler_idx = 0
    target_line_no: int | None = None
    inserted_target = False

    def add_filler() -> None:
        nonlocal filler_idx
        while True:
            verb = rng.choice(_FN_VERBS)
            noun = rng.choice(_FN_NOUNS)
            name = f"{verb}_{noun}_{rng.randint(10, 99)}"
            if name not in used_names:
                break
        used_names.add(name)
        filler_idx += 1
        tpl = _FILLER_FUNCS[filler_idx % len(_FILLER_FUNCS)]
        code = tpl.format(
            name=name,
            Cls=f"{verb.capitalize()}{''.join(p.capitalize() for p in noun.split('_'))}",
            doc=f"Handle {noun.replace('_', ' ')} records for the {stem} service.",
            n=rng.choice([12, 24, 32, 48, 64]),
            k=rng.choice([2, 3, 4, 5]),
            mod=rng.choice([3, 4, 5, 7]),
        )
        lines.extend(code.rstrip("\n").splitlines())
        lines.append("")

    for _ in range(4):
        add_filler()
    lines.extend([
        "# --- target function under review ---",
        *template["lines"],
        "# --- end target function ---",
        "",
    ])
    inserted_target = True
    for idx, line in enumerate(lines):
        if line == template["buggy_line"]:
            target_line_no = idx + 1
            break
    current_chars = len("\n".join(lines))
    safety = 0
    while current_chars < target_chars and safety < 80:
        add_filler()
        safety += 1
        # Keep code around target size without slicing through a function.
        current_chars = len("\n".join(lines))
    module_text = "\n".join(lines).rstrip() + "\n"
    if target_line_no is None:
        raise RuntimeError("failed to locate injected buggy line")
    instruction = (
        "You are reviewing a Python source file. A reviewer filed this bug report:\n"
        f"{template['description']}\n\n"
        f"File: {filename}\n\n"
        "```python\n"
        f"{module_text}"
        "```\n\n"
        "Return ONLY one compact JSON object with exactly these keys: "
        "{\"file\":\"<filename>\",\"function\":\"<function name>\","
        "\"line\":<1-based integer line number of the buggy line>,"
        "\"replacement\":\"<exact corrected Python line without leading indentation or newline>\"}. "
        "No Markdown fences and no prose."
    )
    prompt = _unique_header("code_edit", salt, run_nonce) + "\n" + instruction
    return {
        "prompt": prompt,
        "filename": filename,
        "function": template["func"],
        "expected_line": target_line_no,
        "fix_any": template["fix_any"],
        "module_id": stem,
        "prompt_chars": len(prompt),
    }


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Find and decode the first balanced JSON object in text."""
    if not text:
        return None, "empty text"
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S | re.I)
    if fence:
        s = fence.group(1).strip()
    decoder = json.JSONDecoder()
    # Try the whole trimmed string first.
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, None
    except Exception:
        pass
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(s, i)
            if isinstance(obj, dict):
                return obj, None
        except Exception:
            continue
    return None, "no valid JSON object found"


def evaluate_code_edit(req: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    text = req.get("content") or ""
    source = "content"
    obj, err = extract_json_object(text)
    if obj is None and not text:
        obj, err = extract_json_object(req.get("reasoning") or "")
        source = "reasoning"
    keys_required = {"file", "function", "line", "replacement"}
    keys_ok = bool(isinstance(obj, dict) and keys_required.issubset(obj.keys()))
    file_ok = func_ok = line_ok = fix_ok = False
    if isinstance(obj, dict):
        file_ok = str(obj.get("file", "")).strip() == case["filename"]
        func_ok = str(obj.get("function", "")).strip() == case["function"]
        line_val = obj.get("line")
        if isinstance(line_val, int) and not isinstance(line_val, bool):
            line_ok = line_val == case["expected_line"]
        repl = obj.get("replacement")
        if isinstance(repl, str):
            norm = re.sub(r"\s+", " ", repl.strip())
            fix_ok = any(
                re.sub(r"\s+", " ", f.strip()) in norm for f in case["fix_any"]
            )
    semantic_ok = bool(file_ok and func_ok and line_ok and fix_ok)
    return {
        "json_ok": obj is not None,
        "json_error": err,
        "json_source": source,
        "keys_ok": keys_ok,
        "file_ok": file_ok,
        "function_ok": func_ok,
        "line_ok": line_ok,
        "fix_ok": fix_ok,
        "semantic_ok": semantic_ok,
        "parsed": obj if isinstance(obj, dict) else None,
        "content_head": text[:500],
    }


# ============================================================================
# Vision probe image (1024x1024 RGB PNG, pure stdlib)
# ============================================================================

FONT_5X7: dict[str, list[str]] = {
    " ": ["00000"] * 7,
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}

VISUAL_FACTS: dict[str, Any] = {
    "width": 1024,
    "height": 1024,
    "title_number": "7349",
    "circle_color": "blue",
    "circle_number": "17",
    "bars": [15, 42, 27, 68],
    "bar_sum": 152,
    "code_alpha": "9051",
    "code_beta": "3184",
}

VISION_PROMPT = (
    "Read this synthetic chart carefully. Some text is small but high-contrast. "
    "Reply in EXACTLY this compact format, one line, with no extra prose:\n"
    "TITLE=<title number>; CIRCLE=<circle color> <number in circle>; "
    "BARS=<four bar values left to right, comma-separated>; SUM=<sum of the four bar values>; "
    "ALPHA=<number after CODE ALPHA>; BETA=<number after CODE BETA>"
)


class _Canvas:
    def __init__(self, w: int, h: int, bg: tuple[int, int, int]):
        self.w = w
        self.h = h
        self.px = bytearray(bytes(bg) * (w * h))

    def rect(self, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        x0 = max(0, min(self.w, int(x0)))
        x1 = max(0, min(self.w, int(x1)))
        y0 = max(0, min(self.h, int(y0)))
        y1 = max(0, min(self.h, int(y1)))
        if x1 <= x0 or y1 <= y0:
            return
        row = bytes(rgb) * (x1 - x0)
        stride = self.w * 3
        for y in range(y0, y1):
            i = y * stride + x0 * 3
            self.px[i : i + len(row)] = row

    def frame(self, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int], t: int = 4) -> None:
        self.rect(x0, y0, x1, y0 + t, rgb)
        self.rect(x0, y1 - t, x1, y1, rgb)
        self.rect(x0, y0, x0 + t, y1, rgb)
        self.rect(x1 - t, y0, x1, y1, rgb)

    def circle(self, cx: int, cy: int, r: int, rgb: tuple[int, int, int]) -> None:
        r2 = r * r
        for y in range(cy - r, cy + r + 1):
            dy = y - cy
            if dy * dy > r2:
                continue
            span = int(math.isqrt(r2 - dy * dy))
            self.rect(cx - span, y, cx + span + 1, y + 1, rgb)

    def circle_ring(self, cx: int, cy: int, r_outer: int, r_inner: int, rgb: tuple[int, int, int]) -> None:
        ro2, ri2 = r_outer * r_outer, r_inner * r_inner
        for y in range(cy - r_outer, cy + r_outer + 1):
            dy = y - cy
            if dy * dy > ro2:
                continue
            so = int(math.isqrt(ro2 - dy * dy))
            si = int(math.isqrt(ri2 - dy * dy)) if dy * dy <= ri2 else 0
            if si <= 0:
                self.rect(cx - so, y, cx + so + 1, y + 1, rgb)
            else:
                self.rect(cx - so, y, cx - si, y + 1, rgb)
                self.rect(cx + si + 1, y, cx + so + 1, y + 1, rgb)

    def triangle(self, apex_x: int, apex_y: int, base_y: int, half: int, rgb: tuple[int, int, int]) -> None:
        height = max(1, base_y - apex_y)
        for y in range(apex_y, base_y + 1):
            t = (y - apex_y) / height
            hw = int(t * half)
            self.rect(apex_x - hw, y, apex_x + hw + 1, y + 1, rgb)

    def text_width(self, text: str, scale: int) -> int:
        return max(0, len(text) * 6 * scale - scale)

    def text(self, x: int, y: int, text: str, scale: int, rgb: tuple[int, int, int]) -> None:
        cursor = x
        for ch in text.upper():
            rows = FONT_5X7.get(ch, FONT_5X7[" "])
            for ry, row in enumerate(rows):
                run_start = -1
                for rx in range(6):
                    bit = rx < 5 and row[rx] == "1"
                    if bit and run_start < 0:
                        run_start = rx
                    if (not bit or rx == 5) and run_start >= 0:
                        run_end = rx if not bit else 5
                        self.rect(
                            cursor + run_start * scale,
                            y + ry * scale,
                            cursor + run_end * scale,
                            y + (ry + 1) * scale,
                            rgb,
                        )
                        run_start = -1
            cursor += 6 * scale

    def centered_text(self, cx: int, y: int, text: str, scale: int, rgb: tuple[int, int, int]) -> None:
        x = cx - self.text_width(text, scale) // 2
        self.text(x, y, text, scale, rgb)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def make_vision_png() -> tuple[bytes, dict[str, Any]]:
    """Return (png_bytes, facts). Crisp high-contrast geometric shapes + OCR labels."""
    w = h = 1024
    c = _Canvas(w, h, (247, 247, 240))
    ink = (18, 22, 30)
    white = (255, 255, 255)

    # Header band + large title digits.
    c.rect(20, 20, 1004, 120, ink)
    c.centered_text(512, 44, "VISION TEST 7349", 5, white)
    c.centered_text(512, 92, "SYNTHETIC CHART", 2, (200, 220, 245))

    # Left card.
    c.rect(36, 146, 492, 748, white)
    c.frame(36, 146, 492, 748, ink, 5)
    # Red square with white 42.
    c.rect(70, 180, 230, 340, (218, 36, 36))
    c.frame(70, 180, 230, 340, ink, 5)
    c.centered_text(150, 238, "42", 7, white)
    c.centered_text(150, 358, "RED 42", 4, ink)
    # Blue circle (dark ring + blue fill) with white 17.
    c.circle(365, 260, 82, ink)
    c.circle(365, 260, 74, (28, 82, 220))
    c.centered_text(365, 242, "17", 5, white)
    c.centered_text(365, 358, "BLUE 17", 4, ink)
    # Green triangle with white 9.
    c.triangle(255, 424, 610, 118, ink)
    c.triangle(255, 442, 596, 101, (28, 148, 62))
    c.centered_text(250, 532, "9", 6, white)
    c.centered_text(250, 632, "GREEN 9", 4, ink)
    c.centered_text(264, 694, "SHAPES 3", 3, (70, 78, 92))

    # Right card: bar chart.
    c.rect(516, 146, 988, 748, white)
    c.frame(516, 146, 988, 748, ink, 5)
    c.centered_text(752, 162, "BAR CHART", 4, ink)
    axis_x = 580
    base_y = 690
    scale_y = 5.5
    grid_color = (190, 195, 205)
    for val in (0, 20, 40, 60, 80):
        gy = int(base_y - val * scale_y)
        c.rect(axis_x - 6, gy, 960, gy + 2, grid_color)
        label = str(val)
        c.text(542, gy - 7, label, 2, ink)
    c.rect(axis_x - 3, base_y - int(80 * scale_y) - 6, axis_x, base_y + 3, ink)
    c.rect(axis_x - 3, base_y, 966, base_y + 3, ink)
    bars = [
        ("A", 15, (232, 128, 26)),
        ("B", 42, (36, 96, 212)),
        ("C", 27, (30, 150, 74)),
        ("D", 68, (134, 66, 180)),
    ]
    bar_w = 52
    x_positions = [630, 710, 790, 870]
    for (label, value, color), bx in zip(bars, x_positions):
        bh = int(round(value * scale_y))
        by = base_y - bh
        c.rect(bx, by, bx + bar_w, base_y, color)
        c.frame(bx, by, bx + bar_w, base_y, ink, 3)
        c.centered_text(bx + bar_w // 2, by - 30, str(value), 3, ink)
        c.centered_text(bx + bar_w // 2, base_y + 14, label, 3, ink)

    # Dense bottom OCR labels.
    c.text(48, 772, "CODE ALPHA 9051", 4, ink)
    c.text(48, 838, "CODE BETA 3184", 4, ink)
    c.text(566, 780, "VISION PROBE 1024 X 1024", 3, (40, 48, 62))
    c.text(566, 828, "GEOMETRY AND OCR", 3, (40, 48, 62))
    c.rect(48, 900, 976, 902, (150, 155, 165))
    c.text(48, 922, "HIGH CONTRAST DIGITS", 3, ink)
    c.text(760, 922, "END 7349", 3, ink)

    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)  # PNG filter type 0 (None)
        raw.extend(c.px[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )
    facts = dict(VISUAL_FACTS)
    return png, facts


def vision_checks(text: str) -> dict[str, bool]:
    t = (text or "").lower()
    def has_num(n: int | str) -> bool:
        return re.search(rf"(?<![0-9]){re.escape(str(n))}(?![0-9])", t) is not None
    return {
        "title_7349": has_num(7349),
        "circle_color_blue": "blue" in t,
        "circle_number_17": has_num(17),
        "bars_15_42_27_68": all(has_num(v) for v in (15, 42, 27, 68)),
        "bar_sum_152": has_num(152),
        "code_alpha_9051": has_num(9051),
        "code_beta_3184": has_num(3184),
    }


# ============================================================================
# Quality / tool-call smoke scenarios
# ============================================================================

def _fn_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, separators=(",", ":"))},
    }


def _system_quality() -> str:
    return (
        "You are Muse, a careful repository operations assistant. When current data or an edit is "
        "requested, call the provided tool exactly once with valid JSON arguments. Never answer from "
        "memory, never emit placeholder text such as \"x\", and never wrap tool arguments in prose."
    )


def build_quality_scenarios() -> list[dict[str, Any]]:
    system = _system_quality()
    scenarios: list[dict[str, Any]] = []

    # 1. Weather follow-up.
    weather_tool = _fn_tool(
        "get_weather",
        "Get current weather for a city.",
        {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        ["city", "unit"],
    )
    scenarios.append({
        "id": "weather_followup",
        "tool_name": "get_weather",
        "tools": [weather_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Get the current weather in Paris in Celsius for the travel risk brief."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_w1", "get_weather", {"city": "Paris", "unit": "c"})]},
            {"role": "tool", "tool_call_id": "call_w1", "content": "{\"city\":\"Paris\",\"temperature\":18,\"unit\":\"c\",\"condition\":\"partly cloudy\"}"},
            {"role": "assistant", "content": "Paris is currently 18C and partly cloudy."},
            {"role": "user", "content": "The Tokyo review was moved to Saturday. Fetch the current weather for Tokyo in Fahrenheit so I can compare both cities. Call get_weather now."},
        ],
        "custom": lambda a: str(a.get("city", "")).strip().lower() == "tokyo"
        and str(a.get("unit", "")).strip().lower() in ("f", "fahrenheit"),
        "expect": "get_weather(city=Tokyo, unit=f)",
    })

    # 2. Read-file follow-up.
    read_tool = _fn_tool(
        "read_file",
        "Read an inclusive line range from a repository file.",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path", "start_line", "end_line"],
    )
    scenarios.append({
        "id": "read_file_followup",
        "tool_name": "read_file",
        "tools": [read_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Open src/cache/lru.py lines 1 through 40."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_r1", "read_file", {"path": "src/cache/lru.py", "start_line": 1, "end_line": 40})]},
            {"role": "tool", "tool_call_id": "call_r1", "content": "Lines 1-40 define class LRUCache with __init__, get, put, and _evict; counters are not updated in this range."},
            {"role": "assistant", "content": "The first 40 lines define LRUCache and its eviction helper, but not the counter update."},
            {"role": "user", "content": "Now inspect lines 41 through 90 of the same file to find where eviction counters are updated. Call read_file with the same path."},
        ],
        "custom": lambda a: str(a.get("path", "")).strip().replace("\\", "/").endswith("src/cache/lru.py")
        and a.get("start_line") == 41 and a.get("end_line") == 90,
        "expect": "read_file(path=src/cache/lru.py, start_line=41, end_line=90)",
    })

    # 3. Search refine follow-up.
    search_tool = _fn_tool(
        "search_repo",
        "Search repository text with a query scoped to a path.",
        {
            "query": {"type": "string"},
            "path": {"type": "string"},
            "max_results": {"type": "integer"},
        },
        ["query", "path", "max_results"],
    )
    scenarios.append({
        "id": "search_repo_refine",
        "tool_name": "search_repo",
        "tools": [search_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Search the repository for DraftAcceptCounter."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_s1", "search_repo", {"query": "DraftAcceptCounter", "path": "services", "max_results": 20})]},
            {"role": "tool", "tool_call_id": "call_s1", "content": "3 matches: services/scheduler/counters.py:14, services/scheduler/counters.py:67, docs/metrics.md:102"},
            {"role": "assistant", "content": "There are two implementation matches under services/scheduler and one doc mention."},
            {"role": "user", "content": "Narrow that down: search only under services/scheduler for the exact symbol DraftAcceptCounter, returning at most 12 matches. Call search_repo."},
        ],
        "custom": lambda a: "draftacceptcounter" in str(a.get("query", "")).lower()
        and str(a.get("path", "")).strip().strip("/").replace("\\", "/").rstrip("/").endswith("services/scheduler")
        and a.get("max_results") == 12,
        "expect": "search_repo(query=DraftAcceptCounter, path=services/scheduler, max_results=12)",
    })

    # 4. Calendar creation follow-up.
    cal_tool = _fn_tool(
        "create_calendar_event",
        "Create a calendar event with ISO-8601 start/end timestamps and attendees.",
        {
            "title": {"type": "string"},
            "start_iso": {"type": "string"},
            "end_iso": {"type": "string"},
            "attendees": {"type": "array", "items": {"type": "string"}},
        },
        ["title", "start_iso", "end_iso", "attendees"],
    )
    def cal_custom(a: dict[str, Any]) -> bool:
        title = str(a.get("title", "")).lower()
        start = str(a.get("start_iso", ""))
        end = str(a.get("end_iso", ""))
        att = [str(x).lower() for x in a.get("attendees", [])] if isinstance(a.get("attendees"), list) else []
        return (
            "phase gate review" in title
            and "2026-07-14" in start and "15:30" in start
            and "2026-07-14" in end and "16:15" in end
            and "maya@example.com" in att and "dev@example.com" in att
        )
    scenarios.append({
        "id": "calendar_followup",
        "tool_name": "create_calendar_event",
        "tools": [cal_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Schedule the daily sync on 2026-07-13 from 09:00 to 09:15 UTC and invite maya@example.com."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_c1", "create_calendar_event", {"title": "Daily Sync", "start_iso": "2026-07-13T09:00:00Z", "end_iso": "2026-07-13T09:15:00Z", "attendees": ["maya@example.com"]})]},
            {"role": "tool", "tool_call_id": "call_c1", "content": "{\"event_id\":\"evt_1001\",\"status\":\"created\"}"},
            {"role": "assistant", "content": "Created the Daily Sync for 2026-07-13 at 09:00 UTC."},
            {"role": "user", "content": "Schedule a new event titled 'Phase Gate Review' on 2026-07-14 from 15:30 to 16:15 UTC. Invite maya@example.com and dev@example.com. Call create_calendar_event with exact ISO timestamps."},
        ],
        "custom": cal_custom,
        "expect": "create_calendar_event(Phase Gate Review, 2026-07-14T15:30..16:15, both invitees)",
    })

    # 5. SQL follow-up.
    sql_tool = _fn_tool(
        "run_sql",
        "Run a read-only analytical SQL query with a row cap.",
        {
            "query": {"type": "string"},
            "max_rows": {"type": "integer"},
        },
        ["query", "max_rows"],
    )
    def sql_custom(a: dict[str, Any]) -> bool:
        q = str(a.get("query", "")).lower()
        return (
            "bench_runs" in q and "decode_tps" in q
            and "group by" in q and "order by" in q and "limit" in q
            and "2026-01-01" in q
            and any(tok in q for tok in ("avg(", "average(", "mean("))
            and a.get("max_rows") == 25
        )
    scenarios.append({
        "id": "run_sql_followup",
        "tool_name": "run_sql",
        "tools": [sql_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Count all bench_runs rows per engine."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_q1", "run_sql", {"query": "SELECT engine, COUNT(*) AS runs FROM bench_runs GROUP BY engine", "max_rows": 10})]},
            {"role": "tool", "tool_call_id": "call_q1", "content": "engine=baseline runs=42; engine=candidate runs=39"},
            {"role": "assistant", "content": "Baseline has 42 runs and candidate has 39."},
            {"role": "user", "content": "Run one more query on table bench_runs: for each engine, return the average decode_tps and the row count for runs since 2026-01-01, grouped by engine, ordered by average decode_tps descending, with a LIMIT of 10. Cap the tool's max_rows at 25. Call run_sql."},
        ],
        "custom": sql_custom,
        "expect": "run_sql(avg(decode_tps)+count, since 2026-01-01, group/order/limit 10, max_rows=25)",
    })

    # 6. Patch-file follow-up with two tools available.
    patch_tool = _fn_tool(
        "patch_file",
        "Apply a precise text replacement to a repository file.",
        {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        ["path", "old_text", "new_text"],
    )
    read_tool2 = _fn_tool(
        "read_file",
        "Read an inclusive line range from a repository file.",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path", "start_line", "end_line"],
    )
    def patch_custom(a: dict[str, Any]) -> bool:
        return (
            str(a.get("path", "")).strip().replace("\\", "/").endswith("src/scheduler/backoff.py")
            and "max_retries = 3" in str(a.get("old_text", ""))
            and "max_retries = 5" in str(a.get("new_text", ""))
        )
    scenarios.append({
        "id": "patch_file_followup",
        "tool_name": "patch_file",
        "tools": [read_tool2, patch_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Read src/scheduler/backoff.py lines 1 through 30."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_p1", "read_file", {"path": "src/scheduler/backoff.py", "start_line": 1, "end_line": 30})]},
            {"role": "tool", "tool_call_id": "call_p1", "content": "def retry_delay_ms(attempt):\\n    max_retries = 3\\n    delay = min(2000, 100 * (2 ** attempt))\\n    return delay if attempt < max_retries else -1"},
            {"role": "assistant", "content": "The file defines retry_delay_ms with a retry ceiling of 3."},
            {"role": "user", "content": "Increase the retry ceiling in src/scheduler/backoff.py by replacing the exact line `max_retries = 3` with `max_retries = 5`. Apply the edit with patch_file."},
        ],
        "custom": patch_custom,
        "expect": "patch_file(path=src/scheduler/backoff.py, old=max_retries = 3, new=max_retries = 5)",
    })
    return scenarios


_PLACEHOLDER_X_RE = re.compile(r"^(?:x+|X+|<x+>|\$\{x+\}|placeholder)$", re.I)
_RAW_X_VALUE_RE = re.compile(r":\s*\"x+\"\s*(?=[,}])", re.I)


def _find_placeholder_x(obj: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        if _PLACEHOLDER_X_RE.match(obj.strip()):
            found.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_find_placeholder_x(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_placeholder_x(v, f"{path}[{i}]"))
    return found


def _normalize_tool_calls(raw_calls: list[Any], source: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
        args: Any = None
        json_ok = False
        raw_args_str = ""
        if isinstance(raw_args, dict):
            args = raw_args
            json_ok = True
            raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str):
            raw_args_str = raw_args
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args = parsed
                    json_ok = True
            except Exception:
                json_ok = False
        calls.append({
            "index": idx,
            "source": source,
            "name": name if isinstance(name, str) else ("" if name is None else str(name)),
            "raw_args": raw_args_str,
            "args": args,
            "json_ok": json_ok,
        })
    return calls


def _validate_schema_args(args: Any, tool: dict[str, Any]) -> tuple[bool, list[str]]:
    if not isinstance(args, dict):
        return False, ["arguments_not_object"]
    params = tool.get("function", {}).get("parameters", {})
    props = params.get("properties", {}) if isinstance(params, dict) else {}
    required = params.get("required", []) if isinstance(params, dict) else []
    issues: list[str] = []
    for req in required:
        if req not in args:
            issues.append(f"missing:{req}")
    for key, val in args.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue
        typ = spec.get("type")
        if typ == "string":
            if not isinstance(val, str):
                issues.append(f"type:{key}:string")
            elif key in required and not val.strip():
                issues.append(f"empty:{key}")
        elif typ == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                issues.append(f"type:{key}:integer")
        elif typ == "number":
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                issues.append(f"type:{key}:number")
        elif typ == "array":
            if not isinstance(val, list):
                issues.append(f"type:{key}:array")
            else:
                item_type = spec.get("items", {}).get("type") if isinstance(spec.get("items"), dict) else None
                if item_type == "string" and not all(isinstance(x, str) for x in val):
                    issues.append(f"type:{key}:array[string]")
        elif typ == "boolean":
            if not isinstance(val, bool):
                issues.append(f"type:{key}:boolean")
        if "enum" in spec and val not in spec["enum"]:
            enum_ok = False
            if isinstance(val, str):
                enum_ok = any(isinstance(e, str) and e.lower() == val.lower() for e in spec["enum"])
            if not enum_ok:
                issues.append(f"enum:{key}")
    return len(issues) == 0, issues


def evaluate_tool_response(req: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    source = "message.tool_calls"
    raw_calls = req.get("tool_calls") if isinstance(req.get("tool_calls"), list) else []
    if not raw_calls:
        content = req.get("content") or ""
        obj, _ = extract_json_object(content)
        if isinstance(obj, dict):
            if isinstance(obj.get("tool_calls"), list):
                raw_calls = obj["tool_calls"]
                source = "content_json.tool_calls"
            elif "name" in obj and "arguments" in obj:
                raw_calls = [obj]
                source = "content_json"
    calls = _normalize_tool_calls(raw_calls, source)
    placeholder_paths: list[str] = []
    for c in calls:
        placeholder_paths.extend(_find_placeholder_x(c.get("name", ""), f"call[{c['index']}].name"))
        if c["args"] is not None:
            placeholder_paths.extend(_find_placeholder_x(c["args"], f"call[{c['index']}].arguments"))
        else:
            if _RAW_X_VALUE_RE.search(c.get("raw_args") or ""):
                placeholder_paths.append(f"call[{c['index']}].arguments(raw x-value)")
            if _PLACEHOLDER_X_RE.match((c.get("raw_args") or "").strip()):
                placeholder_paths.append(f"call[{c['index']}].arguments(raw)")
    tool_map = {t["function"]["name"]: t for t in scenario["tools"]}
    expected = scenario["tool_name"]
    best: dict[str, Any] | None = None
    valid_flags: list[bool] = []
    for c in calls:
        args = c["args"]
        schema_ok, schema_issues = (False, ["json_not_parsed"])
        if isinstance(args, dict) and expected in tool_map:
            schema_ok, schema_issues = _validate_schema_args(args, tool_map[expected])
        custom_ok = False
        if isinstance(args, dict):
            try:
                custom_ok = bool(scenario["custom"](args))
            except Exception:
                custom_ok = False
        name_ok = c["name"] == expected
        valid = bool(name_ok and c["json_ok"] and schema_ok and custom_ok)
        valid_flags.append(valid)
        info = {
            "name": c["name"],
            "name_ok": name_ok,
            "json_ok": c["json_ok"],
            "schema_ok": schema_ok,
            "schema_issues": schema_issues,
            "semantic_ok": custom_ok,
            "args": args,
            "valid": valid,
        }
        if best is None or (info["valid"] and not best["valid"]):
            best = info
    any_valid_call = any(valid_flags)
    no_placeholder = len(placeholder_paths) == 0
    return {
        "scenario_id": scenario["id"],
        "expected": scenario["expect"],
        "ok": bool(req.get("ok")),
        "error": req.get("error"),
        "tool_call_present": len(calls) > 0,
        "source": source if calls else None,
        "best_call": best,
        "call_count": len(calls),
        "json_ok": bool(best and best["json_ok"]),
        "schema_ok": bool(best and best["schema_ok"]),
        "semantic_ok": bool(best and best["semantic_ok"]),
        "placeholder_x_paths": placeholder_paths,
        "placeholder_ok": no_placeholder,
        "valid": bool(any_valid_call and no_placeholder),
        "finish_reason": req.get("finish_reason"),
        "content_head": (req.get("content") or "")[:300],
        "reasoning_head": (req.get("reasoning") or "")[:200],
        "metrics": req.get("metrics") or {},
        "wall_ms": rnum(req.get("wall_ms"), 2),
    }


GREEDY_FIXTURE_PROMPT = (
    "Solve this arithmetic problem carefully and show brief reasoning, then end with FINAL=<integer>.\n\n"
    "A warehouse starts with 37 crates. It receives 6 shipments of 14 crates each, then ships out "
    "45 crates, then receives 3 more shipments of 9 crates each, and finally ships out 18 crates. "
    "How many crates remain? End with FINAL=<integer>."
)
GREEDY_FIXTURE_EXPECTED = 85


# ============================================================================
# Recorder with incremental atomic JSON writes
# ============================================================================

class Recorder:
    def __init__(self, out_path: Path, report: dict[str, Any], telemetry_enabled: bool):
        self.out_path = out_path
        self.report = report
        self.metrics: dict[str, Any] = {}
        self.errors: list[dict[str, Any]] = []
        self.hw = HwTracker(telemetry_enabled)
        self.telemetry_enabled = telemetry_enabled

    def snapshot(self, tag: str) -> dict[str, Any]:
        snap = read_hw_snapshot() if self.telemetry_enabled else skipped_hw_snapshot()
        snap["tag"] = tag
        self.hw.record(snap, tag)
        return snap

    def note_error(self, section: str, message: Any) -> None:
        msg = str(message)[:800]
        self.errors.append({"section": section, "message": msg, "at": now_iso()})

    def merge_metrics(self, prefix: str, values: dict[str, Any]) -> None:
        for key, val in values.items():
            if val is None:
                continue
            if isinstance(val, (bool, int, float, str)):
                self.metrics[f"{prefix}.{key}"] = val

    def save(self) -> None:
        self.report["updated_at"] = now_iso()
        hw_sum = self.hw.summary()
        self.report["hardware"] = hw_sum
        for k, v in hw_sum.get("metrics", {}).items():
            if v is not None:
                self.metrics[f"hw.{k}"] = v
        self.report["metrics"] = dict(sorted(self.metrics.items()))
        self.report["errors"] = list(self.errors)
        write_json_atomic(self.out_path, self.report)


def _ensure_path(root: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    cur = root
    for key in path:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    return cur


def run_section(
    rec: Recorder,
    key_path: tuple[str, ...],
    fn: Callable[[Recorder, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    tag = ".".join(key_path)
    _log(f"[{tag}] start")
    before = rec.snapshot(tag + ":before")
    t0 = time.perf_counter()
    try:
        result = fn(rec, before)
    except Exception as exc:
        tb = traceback.format_exc(limit=8)
        rec.note_error(tag, f"{type(exc).__name__}: {exc}")
        result = {"error": f"{type(exc).__name__}: {exc}", "traceback": tb}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    after = rec.snapshot(tag + ":after")
    if not isinstance(result, dict):
        result = {"value": result}
    result["section_elapsed_ms"] = rnum(elapsed_ms, 2)
    result["hw"] = hw_pair(before, after)
    metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    rec.merge_metrics(tag, metrics)
    if result.get("error") and not any(e.get("section") == tag for e in rec.errors):
        rec.note_error(tag, result["error"])
    parent = _ensure_path(rec.report["sections"], key_path[:-1])
    parent[key_path[-1]] = result
    status = "error" if result.get("error") else "ok"
    _log(f"[{tag}] {status} elapsed={elapsed_ms / 1000.0:.2f}s")
    rec.save()
    return result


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


def _strip_needle_marker(doc: str, needle: str | None) -> str:
    if not needle:
        return doc
    marker = needle_marker_block(needle)
    if marker in doc:
        doc = doc.replace("\n\n" + marker, "", 1)
        if marker in doc:
            doc = doc.replace(marker + "\n\n", "", 1)
        if marker in doc:
            doc = doc.replace(marker, "", 1)
    return doc.strip()


def _insert_needle_mid(doc: str, needle: str | None) -> str:
    if not needle:
        return doc
    marker = needle_marker_block(needle)
    if marker in doc:
        return doc
    mid = len(doc) // 2
    cut = doc.rfind("\n\n", 0, mid)
    if cut < 0:
        cut = doc.find("\n\n", mid)
    if cut < 0 or cut > len(doc):
        cut = mid
    return doc[:cut].rstrip() + "\n\n" + marker + "\n\n" + doc[cut:].lstrip()


def _calibrate_long_prompt(
    args: argparse.Namespace,
    prompt: str,
    doc: str,
    question: str,
    target_tokens: int,
    key: str,
    salt: str,
    needle: str | None,
) -> tuple[str, dict[str, Any]]:
    """Iterative best-effort /tokenize calibration (up to 6 probes).

    Proportional scaling grows/shrinks the document body until the prompt token
    count lands inside [0.99 * target_tokens, fit_target_tokens] (or within 256
    tokens below target). The needle marker, if requested, is always placed at
    ~50% document depth in the calibrated prompt.
    """
    # Leave 128 slots for chat-template overhead + short decode tokens when
    # targeting 512K inside a 524288-token context; 856K keeps 128 under 856000.
    fit_target = target_tokens - (128 if target_tokens >= 500000 else 0)
    low_target = int(math.ceil(target_tokens * 0.99))
    info: dict[str, Any] = {
        "method": "estimate",
        "target_tokens": target_tokens,
        "fit_target_tokens": fit_target,
        "tolerance_low_tokens": low_target,
        "tolerance_high_tokens": min(target_tokens, fit_target),
        "initial_count": None,
        "final_count": None,
        "probes": 0,
        "iterations": 0,
        "count_history": [],
        "trimmed": False,
        "extended": False,
        "needle_reinserted": False,
        "converged": False,
    }

    def assemble(body: str) -> str:
        return _insert_needle_mid(body, needle) + "\n\n" + question

    body = _strip_needle_marker(doc, needle)
    original_had_needle = bool(needle and needle in prompt)
    prompt = assemble(body)
    if needle and needle not in prompt:
        info["needle_reinserted"] = True
    elif needle and original_had_needle:
        info["needle_reinserted"] = True

    probes_used = 0

    def probe(text: str) -> int | None:
        nonlocal probes_used
        if probes_used >= 6:
            return None
        probes_used += 1
        info["probes"] = probes_used
        return tokenize_count_best_effort(args._base_url, text, args.timeout)

    def within_ok(cnt: int | None) -> bool:
        if cnt is None or cnt <= 0:
            return False
        if cnt > fit_target:
            return False
        return cnt >= low_target or (target_tokens - cnt) <= 256

    cnt = probe(prompt)
    if cnt is None:
        info["fallback_chars_per_token"] = 3.75 if target_tokens >= 500000 else 4.0
        info["final_chars"] = len(prompt)
        return prompt, info
    info["method"] = "server_tokenize"
    info["initial_count"] = cnt
    info["count_history"].append(cnt)
    extend_rng = rng_for(args.seed, "long", "extend", key, salt)

    # Up to 5 refinement rounds after the initial probe (6 /tokenize calls max).
    for _ in range(5):
        if within_ok(cnt):
            break
        if probes_used >= 6:
            break
        if cnt < fit_target:
            ratio = fit_target / max(1, cnt)
            target_prompt_chars = max(len(prompt) + 256, int(len(prompt) * ratio))
            extra_chars = target_prompt_chars - len(prompt)
            if extra_chars < 256:
                extra_chars = max(256, (fit_target - cnt) * 4 + 64)
            extra = generate_document(extend_rng, extra_chars, "").strip()
            if extra:
                body = body.rstrip() + "\n\n" + extra
                info["extended"] = True
        else:
            ratio = (fit_target / max(1, cnt)) * 0.998
            new_doc_len = max(512, int(len(body) * ratio))
            cut = body.rfind("\n\n", 0, new_doc_len)
            if cut < int(new_doc_len * 0.92):
                cut = new_doc_len
            body = body[:cut].rstrip()
            info["trimmed"] = True
        prompt = assemble(body)
        if needle and needle not in prompt:
            prompt = _insert_needle_mid(body, needle) + "\n\n" + question
            info["needle_reinserted"] = True
        cnt2 = probe(prompt)
        if cnt2 is None:
            cnt = None
            break
        cnt = cnt2
        info["count_history"].append(cnt)

    info["iterations"] = max(0, probes_used - 1)
    info["final_count"] = cnt if cnt is not None and cnt >= 0 else None
    info["final_chars"] = len(prompt)
    if needle and needle not in prompt:
        prompt = assemble(body)
        info["needle_reinserted"] = True
    info["converged"] = bool(within_ok(cnt))
    if needle and prompt.find(needle) >= 0:
        info["needle_position_ratio"] = rnum(prompt.find(needle) / max(1, len(prompt)), 4)
    if info["converged"] is False and cnt is not None:
        info["within_tolerance"] = False
    else:
        info["within_tolerance"] = info["converged"]
    return prompt, info


def _make_long_case(
    args: argparse.Namespace,
    run_nonce: str,
    target_tokens: int,
    key: str,
    max_decode: int,
    with_needle: bool,
) -> dict[str, Any]:
    salt = f"long-{key}"
    needle: str | None = None
    if with_needle:
        token = hashlib.sha256(f"{run_nonce}:{args.seed}:{key}:needle".encode()).hexdigest()[:8].upper()
        needle = f"VAULT-{token}"
        question = (
            "What is the vault access code stated in the IMPORTANT RECORD above? "
            "Reply with only the access code."
        )
    elif target_tokens <= 32768:
        question = (
            "In two concise paragraphs, summarize the main operational risks in this document "
            "and state the single most important mitigation. Reference concrete details."
        )
    else:
        question = (
            "Give a concise technical summary of the main risks and the most important mitigation "
            "described in this document. Cite specific section details."
        )
    rng = rng_for(args.seed, "long", key, salt)
    header = _unique_header(f"long_{key}", salt, run_nonce, f"approx_tokens={target_tokens}")
    # 3.75 cpt initial estimate for 512K keeps an uncalibrated fallback safely inside 524288 ctx.
    initial_cpt = 3.75 if target_tokens >= 500000 else 4.0
    # Extra 8192-char margin covers final block overshoot if /tokenize is unavailable.
    safety_chars = 8192 if target_tokens >= 500000 else 64
    target_chars = max(512, int(target_tokens * initial_cpt) - len(question) - safety_chars)
    # Needle insertion is handled by _calibrate_long_prompt so it stays at 50% depth
    # after proportional extension/trimming.
    doc = generate_document(rng, target_chars, header, needle=None, needle_depth=0.5)
    prompt = doc + "\n\n" + question
    prompt, tokenization = _calibrate_long_prompt(
        args, prompt, doc, question, target_tokens, key, salt, needle
    )
    warm_tag = hashlib.sha256(f"{run_nonce}:{key}:warm".encode()).hexdigest()[:6]
    warm_prompt = (
        prompt
        + f"\n\nFollow-up question (tag {warm_tag}): In one short sentence, what concrete action "
        "should the owner take next?"
    )
    no_think = bool(getattr(args, "no_think_quality", True))
    long_extra = merge_request_extra(args.extra, no_think=no_think)
    cold = chat_completion(
        base_url=args._base_url,
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_decode,
        timeout=args.timeout,
        extra=long_extra,
    )
    if not cold["ok"]:
        return {
            "target_tokens": target_tokens,
            "max_decode_tokens": max_decode,
            "no_think": no_think,
            "salt": salt,
            "error": cold.get("error"),
            "cold": summarize_req(cold),
            "warm": None,
            "tokenization": tokenization,
            "metrics": {"cold.prefill_tps": cold["metrics"].get("prefill_tps")},
        }
    warm = chat_completion(
        base_url=args._base_url,
        model=args.model,
        messages=[{"role": "user", "content": warm_prompt}],
        max_tokens=16,
        timeout=args.timeout,
        extra=long_extra,
    )
    cm, wm = cold["metrics"], warm["metrics"]
    prompt_n = cm.get("prompt_tokens") or 0
    warm_cache_n = wm.get("cache_n")
    cache_hit_ratio = (warm_cache_n / prompt_n) if (warm_cache_n is not None and prompt_n > 0) else None
    cold_cache_clean = bool(
        cm.get("cache_n") is not None and prompt_n > 0
        and cm["cache_n"] <= max(64, int(prompt_n * 0.005))
    )
    needle_info = None
    recall_metric = None
    exact_match_metric = None
    if with_needle and needle:
        content_l = (cold.get("content") or "").lower()
        reasoning_l = (cold.get("reasoning") or "").lower()
        combined = content_l + "\n" + reasoning_l
        recalled = needle.lower() in combined
        exact_match = (cold.get("content") or "").strip().lower() == needle.lower()
        needle_info = {
            "needle": needle,
            "depth_target": 0.5,
            "depth_actual": tokenization.get("needle_position_ratio"),
            "recalled": bool(recalled),
            "exact_match": bool(exact_match),
            "content_recalled": needle.lower() in content_l,
            "reasoning_recalled": needle.lower() in reasoning_l,
            "located_in": "content" if needle.lower() in content_l else ("reasoning" if recalled else None),
        }
        recall_metric = 1 if recalled else 0
        exact_match_metric = 1 if exact_match else 0
    metrics: dict[str, Any] = {
        "cold.prefill_tps": cm.get("prefill_tps"),
        "cold.prompt_ms": cm.get("prompt_ms"),
        "cold.prompt_tokens": cm.get("prompt_tokens"),
        "cold.cache_n": cm.get("cache_n"),
        "cold.ttft_ms": cm.get("ttft_ms"),
        "cold.wall_ms": cm.get("wall_ms"),
        "cold.decode_tps": cm.get("decode_tps"),
        "cold.step_ms": cm.get("step_ms"),
        "cold.predicted_tokens": cm.get("predicted_tokens"),
        "cold.draft_accept_pct": cm.get("draft_accept_pct"),
        "warm.ttft_ms": wm.get("ttft_ms"),
        "warm.prompt_ms": wm.get("prompt_ms"),
        "warm.prompt_tokens": wm.get("prompt_tokens"),
        "warm.cache_n": wm.get("cache_n"),
        "warm.cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm.cache_hit_pct": rnum(cache_hit_ratio * 100.0 if cache_hit_ratio is not None else None, 3),
        "warm.decode_tps": wm.get("decode_tps"),
        "warm.wall_ms": wm.get("wall_ms"),
        "warm.step_ms": wm.get("step_ms"),
        "warm.draft_accept_pct": wm.get("draft_accept_pct"),
        "cold_cache_clean": 1 if cold_cache_clean else 0,
        "no_think_used": 1 if no_think else 0,
    }
    if recall_metric is not None:
        metrics["needle_recalled"] = recall_metric
    if exact_match_metric is not None:
        metrics["needle_exact_match"] = exact_match_metric
    result: dict[str, Any] = {
        "target_tokens": target_tokens,
        "max_decode_tokens": max_decode,
        "no_think": no_think,
        "salt": salt,
        "cold": summarize_req(cold),
        "warm": summarize_req(warm),
        "warm_max_tokens": 16,
        "tokenization": tokenization,
        "cold_cache_clean": cold_cache_clean,
        "warm_cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm_ttft_ms": wm.get("ttft_ms"),
        "metrics": metrics,
    }
    if warm.get("error"):
        result["warm_error"] = warm.get("error")
    if needle_info is not None:
        result["needle"] = needle_info
    return result


def _section_long_case(
    args: argparse.Namespace, run_nonce: str, target_tokens: int, key: str, max_decode: int, with_needle: bool
) -> Callable[[Recorder, dict[str, Any]], dict[str, Any]]:
    def _fn(rec: Recorder, _before: dict[str, Any]) -> dict[str, Any]:
        res = _make_long_case(args, run_nonce, target_tokens, key, max_decode, with_needle)
        if res.get("error"):
            rec.note_error(f"long_{key}", res["error"])
        if res.get("warm_error"):
            rec.note_error(f"long_{key}.warm", res["warm_error"])
        return res
    return _fn


def section_856k_probe(
    rec: Recorder, args: argparse.Namespace, run_nonce: str, before: dict[str, Any]
) -> dict[str, Any]:
    """1M-class 856,000-token needle recall + warm 64-token prose continuation."""
    target_tokens = 856000
    salt = "long-856k"
    no_think = bool(getattr(args, "no_think_quality", True))
    req_extra = merge_request_extra(args.extra, no_think=no_think)
    token = hashlib.sha256(f"{run_nonce}:{args.seed}:856k:needle".encode()).hexdigest()[:8].upper()
    needle = f"VAULT-{token}"
    question = (
        "What is the vault access code stated in the IMPORTANT RECORD above? "
        "Reply with only the access code."
    )
    rng = rng_for(args.seed, "long", "856k", salt)
    header = _unique_header("long_856k", salt, run_nonce, f"approx_tokens={target_tokens}")
    initial_cpt = 3.75
    safety_chars = 8192
    target_chars = max(512, int(target_tokens * initial_cpt) - len(question) - safety_chars)
    doc = generate_document(rng, target_chars, header, needle=None, needle_depth=0.5)
    prompt, tokenization = _calibrate_long_prompt(
        args, doc + "\n\n" + question, doc, question, target_tokens, "856k", salt, needle
    )
    warm_tag = hashlib.sha256(f"{run_nonce}:856k:warm".encode()).hexdigest()[:6]
    warm_prompt = prompt + (
        f"\n\nFollow-up question (tag {warm_tag}): In one short paragraph, explain the main "
        "operational risk described in this document and name one concrete mitigation."
    )
    cold = chat_completion(
        args._base_url,
        args.model,
        [{"role": "user", "content": prompt}],
        max_tokens=32,
        timeout=args.timeout,
        temperature=0.0,
        extra=req_extra,
    )
    cold_hw = rec.snapshot("856k:cold_after")
    if not cold["ok"]:
        return {
            "description": (
                "856K-token 1M-class probe: cold needle recall (32 tokens, no_think) + "
                "warm 64-token prose continuation reusing the 856K prefix."
            ),
            "target_tokens": target_tokens,
            "max_decode_tokens": 32,
            "warm_max_tokens": 64,
            "no_think": no_think,
            "salt": salt,
            "error": cold.get("error"),
            "cold": summarize_req(cold),
            "warm": None,
            "tokenization": tokenization,
            "metrics": {
                "cold.prefill_tps": cold["metrics"].get("prefill_tps"),
                "needle_recalled": 0,
                "needle_exact_match": 0,
            },
        }
    warm = chat_completion(
        args._base_url,
        args.model,
        [{"role": "user", "content": warm_prompt}],
        max_tokens=64,
        timeout=args.timeout,
        temperature=0.0,
        extra=req_extra,
    )
    if not warm["ok"]:
        rec.note_error("long_856k.warm", warm.get("error"))
    cm, wm = cold["metrics"], warm["metrics"]
    prompt_n = cm.get("prompt_tokens") or 0
    warm_cache_n = wm.get("cache_n")
    cache_hit_ratio = (warm_cache_n / prompt_n) if (warm_cache_n is not None and prompt_n > 0) else None
    warm_prompt_n = wm.get("prompt_tokens") or 0
    warm_cache_hit_ratio_warm = (
        warm_cache_n / warm_prompt_n
        if (warm_cache_n is not None and warm_prompt_n > 0)
        else None
    )
    cold_cache_clean = bool(
        cm.get("cache_n") is not None and prompt_n > 0
        and cm["cache_n"] <= max(64, int(prompt_n * 0.005))
    )
    content = cold.get("content") or ""
    reasoning = cold.get("reasoning") or ""
    content_l = content.lower()
    reasoning_l = reasoning.lower()
    recalled = needle.lower() in (content_l + "\n" + reasoning_l)
    exact_match = content.strip().lower() == needle.lower()
    needle_pos = prompt.find(needle)
    needle_info = {
        "needle": needle,
        "depth_target": 0.5,
        "depth_actual": rnum(needle_pos / max(1, len(prompt)), 4) if needle_pos >= 0 else None,
        "recalled": bool(recalled),
        "exact_match": bool(exact_match),
        "content_recalled": needle.lower() in content_l,
        "reasoning_recalled": needle.lower() in reasoning_l,
        "located_in": "content" if needle.lower() in content_l else ("reasoning" if recalled else None),
    }

    def _delta_mib(a: dict[str, Any], b: dict[str, Any], k: str) -> float | None:
        av, bv = _finite_num(a.get(k)), _finite_num(b.get(k))
        return rnum(av - bv, 2) if (av is not None and bv is not None) else None

    metrics: dict[str, Any] = {
        "cold.prefill_tps": cm.get("prefill_tps"),
        "cold.prompt_ms": cm.get("prompt_ms"),
        "cold.prompt_tokens": cm.get("prompt_tokens"),
        "cold.cache_n": cm.get("cache_n"),
        "cold.ttft_ms": cm.get("ttft_ms"),
        "cold.wall_ms": cm.get("wall_ms"),
        "cold.decode_tps": cm.get("decode_tps"),
        "cold.step_ms": cm.get("step_ms"),
        "cold.predicted_tokens": cm.get("predicted_tokens"),
        "cold.draft_accept_pct": cm.get("draft_accept_pct"),
        "cold.vram_used_mib_before": before.get("vram_used_mib"),
        "cold.vram_free_mib_before": before.get("vram_free_mib"),
        "cold.vram_used_mib_after": cold_hw.get("vram_used_mib"),
        "cold.vram_free_mib_after": cold_hw.get("vram_free_mib"),
        "cold.vram_used_delta_mib": _delta_mib(cold_hw, before, "vram_used_mib"),
        "cold.vram_free_delta_mib": _delta_mib(cold_hw, before, "vram_free_mib"),
        "warm.ttft_ms": wm.get("ttft_ms"),
        "warm.prompt_ms": wm.get("prompt_ms"),
        "warm.prompt_tokens": wm.get("prompt_tokens"),
        "warm.cache_n": wm.get("cache_n"),
        "warm.cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm.cache_hit_pct": rnum(cache_hit_ratio * 100.0 if cache_hit_ratio is not None else None, 3),
        "warm.cache_hit_pct_of_warm_prompt": rnum(
            warm_cache_hit_ratio_warm * 100.0 if warm_cache_hit_ratio_warm is not None else None, 3
        ),
        "warm.decode_tps": wm.get("decode_tps"),
        "warm.step_ms": wm.get("step_ms"),
        "warm.draft_accept_pct": wm.get("draft_accept_pct"),
        "warm.predicted_tokens": wm.get("predicted_tokens"),
        "warm.wall_ms": wm.get("wall_ms"),
        "needle_recalled": 1 if recalled else 0,
        "needle_exact_match": 1 if exact_match else 0,
        "cold_cache_clean": 1 if cold_cache_clean else 0,
        "no_think_used": 1 if no_think else 0,
    }
    result: dict[str, Any] = {
        "description": (
            "856K-token 1M-class probe: cold needle recall (32 tokens, no_think) + warm "
            "64-token prose continuation reusing the calibrated 856K prefix."
        ),
        "target_tokens": target_tokens,
        "max_decode_tokens": 32,
        "warm_max_tokens": 64,
        "no_think": no_think,
        "salt": salt,
        "cold": summarize_req(cold),
        "warm": summarize_req(warm),
        "tokenization": tokenization,
        "needle": needle_info,
        "cold_cache_clean": cold_cache_clean,
        "warm_cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm_ttft_ms": wm.get("ttft_ms"),
        "cold_vram": {
            "before": {
                "vram_used_mib": before.get("vram_used_mib"),
                "vram_free_mib": before.get("vram_free_mib"),
            },
            "after_cold": {
                "vram_used_mib": cold_hw.get("vram_used_mib"),
                "vram_free_mib": cold_hw.get("vram_free_mib"),
            },
            "delta_used_mib": _delta_mib(cold_hw, before, "vram_used_mib"),
            "delta_free_mib": _delta_mib(cold_hw, before, "vram_free_mib"),
        },
        "metrics": metrics,
    }
    if warm.get("error"):
        result["warm_error"] = warm.get("error")
    return result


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


def _kp_text(args: argparse.Namespace, run_nonce: str, salt: str, target_tokens: int, question: str) -> str:
    return make_prose_benchmark_prompt(
        args.seed, run_nonce, salt, salt, target_tokens, question=question, chars_per_token=4.0
    )


def section_vision_probe(rec: Recorder, args: argparse.Namespace, run_nonce: str, before: dict[str, Any]) -> dict[str, Any]:
    png, facts = make_vision_png()
    b64 = base64.b64encode(png).decode("ascii")
    no_think = bool(getattr(args, "no_think_quality", True))
    vision_extra = merge_request_extra(args.extra, no_think=no_think)

    pre_question = "Summarize the key operational risk in this document in one concise sentence."
    pre_text = chat_completion(
        args._base_url,
        args.model,
        [{"role": "user", "content": _kp_text(args, run_nonce, "vision-pre-4k", 4096, pre_question)}],
        max_tokens=8,
        timeout=args.timeout,
        extra=args.extra,
    )
    if not pre_text["ok"]:
        rec.note_error("vision.pre_text_4k", pre_text.get("error"))
    pre_image_snap = rec.snapshot("vision:pre_image")
    image_prompt = f"[fast_roi_bench | case=vision | run={run_nonce}] {VISION_PROMPT}"
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": image_prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ],
    }]
    image_req = chat_completion(
        args._base_url,
        args.model,
        messages,
        max_tokens=256,
        timeout=args.timeout,
        extra=vision_extra,
    )
    post_image_snap = rec.snapshot("vision:post_image")
    if not image_req["ok"]:
        rec.note_error("vision.image", image_req.get("error"))
    combined = ((image_req.get("content") or "") + "\n" + (image_req.get("reasoning") or ""))
    checks = vision_checks(combined)
    content_checks = vision_checks(image_req.get("content") or "")
    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)

    post_question = "In one concise sentence, what is the most important mitigation in this document?"
    post_text = chat_completion(
        args._base_url,
        args.model,
        [{"role": "user", "content": _kp_text(args, run_nonce, "vision-post-4k", 4096, post_question)}],
        max_tokens=8,
        timeout=args.timeout,
        extra=args.extra,
    )
    if not post_text["ok"]:
        rec.note_error("vision.post_text_4k", post_text.get("error"))
    post_followup_snap = rec.snapshot("vision:post_followup")

    def delta_mib(a: dict[str, Any], b: dict[str, Any], key: str) -> float | None:
        av, bv = _finite_num(a.get(key)), _finite_num(b.get(key))
        return rnum(av - bv, 2) if (av is not None and bv is not None) else None

    vram_delta = delta_mib(post_image_snap, pre_image_snap, "vram_used_mib")
    vram_free_delta = delta_mib(post_image_snap, pre_image_snap, "vram_free_mib")
    post_followup_vram_delta = delta_mib(post_followup_snap, pre_image_snap, "vram_used_mib")
    pre_tps = pre_text["metrics"].get("prefill_tps")
    post_tps = post_text["metrics"].get("prefill_tps")
    ratio = (post_tps / pre_tps) if (pre_tps and post_tps is not None) else None
    issue_26873_suspect = bool(ratio is not None and ratio < 0.85)
    im = image_req["metrics"]
    metrics: dict[str, Any] = {
        "wall_ms": im.get("wall_ms"),
        "prompt_ms": im.get("prompt_ms"),
        "predicted_ms": im.get("predicted_ms"),
        "prompt_tokens": im.get("prompt_tokens"),
        "predicted_tokens": im.get("predicted_tokens"),
        "decode_tps": im.get("decode_tps"),
        "ttft_ms": im.get("ttft_ms"),
        "vram_post_delta_mib": vram_delta,
        "vram_post_free_delta_mib": vram_free_delta,
        "vram_post_followup_delta_mib": post_followup_vram_delta,
        "text_4k_prefill_tps_pre": pre_tps,
        "text_4k_prefill_tps_post": post_tps,
        "text_4k_ratio": rnum(ratio, 4),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks_passed_pct": rnum(100.0 * checks_passed / checks_total, 2),
        "all_checks_ok": 1 if checks_passed == checks_total else 0,
        "issue_26873_suspect": 1 if issue_26873_suspect else 0,
        "png_bytes": len(png),
        "png_sha256": hashlib.sha256(png).hexdigest()[:16],
        "no_think": no_think,
        "max_tokens": 256,
    }
    return {
        "description": (
            "1024x1024 synthetic high-contrast chart/OCR PNG (stdlib zlib+struct) + 4K text prefill "
            "before/after to detect #26873 prefill regression; image probe max_tokens=256 (no_think)."
        ),
        "max_tokens": 256,
        "no_think": no_think,
        "image": {
            "width": facts["width"],
            "height": facts["height"],
            "png_bytes": len(png),
            "png_sha256": hashlib.sha256(png).hexdigest(),
            "mime": "image/png",
            "visual_facts": facts,
        },
        "pre_text_4k": summarize_req(pre_text),
        "image_request": summarize_req(image_req, head_len=500),
        "checks": checks,
        "content_checks": content_checks,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "all_checks_ok": checks_passed == checks_total,
        "post_text_4k": summarize_req(post_text),
        "pre_image_hw": pre_image_snap,
        "post_image_hw": post_image_snap,
        "post_followup_hw": post_followup_snap,
        "post_image_vram_delta_mib": vram_delta,
        "post_image_vram_free_delta_mib": vram_free_delta,
        "post_followup_vram_delta_mib": post_followup_vram_delta,
        "text_4k_prefill_ratio_post_vs_pre": rnum(ratio, 4),
        "issue_26873_suspect": issue_26873_suspect,
        "issue_26873_rule": "suspect when post-vision 4K text prefill tok/s < 0.85 * pre-vision 4K text prefill tok/s",
        "metrics": metrics,
    }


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


def section_quality_smoke(rec: Recorder, args: argparse.Namespace, run_nonce: str) -> dict[str, Any]:
    scenarios = build_quality_scenarios()
    no_think = bool(getattr(args, "no_think_quality", True))
    quality_extra = merge_request_extra(args.extra, no_think=no_think)
    run_prefix = f"[fast_roi_bench | case=quality | run={run_nonce}]\n"
    results: list[dict[str, Any]] = []
    for sc in scenarios:
        messages: list[dict[str, Any]] = []
        for m in sc["messages"]:
            m2 = dict(m)
            if m2.get("role") == "system":
                m2["content"] = run_prefix + str(m2.get("content", ""))
            messages.append(m2)
        req = chat_completion(
            args._base_url,
            args.model,
            messages,
            max_tokens=192,
            timeout=args.timeout,
            temperature=0.0,
            tools=sc["tools"],
            tool_choice="auto",
            extra=quality_extra,
        )
        ev = evaluate_tool_response(req, sc)
        ev["request"] = summarize_req(req, head_len=300)
        ev["chat_template_kwargs"] = quality_extra.get("chat_template_kwargs") if quality_extra else None
        results.append(ev)
        if not req.get("ok"):
            rec.note_error(f"quality.{sc['id']}", req.get("error"))
        rec.save()

    greedy_runs: list[dict[str, Any]] = []
    for rep in range(2):
        req = chat_completion(
            args._base_url,
            args.model,
            [{"role": "user", "content": GREEDY_FIXTURE_PROMPT}],
            max_tokens=96,
            timeout=args.timeout,
            temperature=0.0,
            extra=quality_extra,
        )
        content = req.get("content") or ""
        reasoning = req.get("reasoning") or ""
        canonical = json.dumps(
            {"content": content.strip(), "reasoning": reasoning.strip()},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        combined = content + "\n" + reasoning
        answer_ok = bool(
            re.search(r"FINAL\s*=\s*85\b", combined, flags=re.I)
            or re.search(r"(?<![0-9])85(?![0-9])", content)
        )
        greedy_runs.append({
            "repeat": rep,
            "ok": bool(req.get("ok")),
            "error": req.get("error"),
            "hash": digest,
            "content_hash": sha256_text(content),
            "reasoning_hash": sha256_text(reasoning),
            "answer_ok": answer_ok,
            "content_head": content[:300],
            "reasoning_head": reasoning[:200],
            "request": summarize_req(req, head_len=200),
        })
        if not req.get("ok"):
            rec.note_error("quality.greedy_fixture", req.get("error"))
    hash_stable = bool(
        len(greedy_runs) == 2
        and greedy_runs[0]["hash"] == greedy_runs[1]["hash"]
        and greedy_runs[0]["ok"] and greedy_runs[1]["ok"]
    )
    greedy_answer_ok = bool(any(r["answer_ok"] for r in greedy_runs))
    n_total = len(results)
    valid_count = sum(1 for r in results if r["valid"])
    json_count = sum(1 for r in results if r["json_ok"] and r["schema_ok"])
    schema_count = sum(1 for r in results if r["schema_ok"])
    placeholder_count = sum(len(r["placeholder_x_paths"]) for r in results)
    all_tools_ok = valid_count == n_total and placeholder_count == 0 and n_total == 6
    metrics: dict[str, Any] = {
        "tool_scenarios_total": n_total,
        "tool_calls_valid_count": valid_count,
        "tool_calls_valid_pct": rnum(100.0 * valid_count / n_total, 2) if n_total else None,
        "tool_json_schema_valid_count": json_count,
        "tool_json_schema_valid_pct": rnum(100.0 * json_count / n_total, 2) if n_total else None,
        "tool_schema_valid_count": schema_count,
        "placeholder_x_count": placeholder_count,
        "all_tools_ok": 1 if all_tools_ok else 0,
        "greedy_repeat_stable": 1 if hash_stable else 0,
        "greedy_answer_ok": 1 if greedy_answer_ok else 0,
        "greedy_hash": greedy_runs[0]["hash"] if greedy_runs else None,
        "greedy_content_hash": greedy_runs[0]["content_hash"] if greedy_runs else None,
    }
    return {
        "description": (
            "6 multi-turn tool-call integrity checks (valid JSON, schema, semantic args, zero 'x' "
            "placeholder corruption; 192 tokens, no_think) + deterministic greedy arithmetic hash "
            "fixture (2 repeats, 96 tokens, no_think)."
        ),
        "no_think": no_think,
        "max_tokens_tools": 192,
        "max_tokens_greedy": 96,
        "max_tokens": 192,
        "scenarios": results,
        "valid_count": valid_count,
        "scenarios_total": n_total,
        "placeholder_x_count": placeholder_count,
        "all_tools_ok": all_tools_ok,
        "greedy_fixture": {
            "prompt": GREEDY_FIXTURE_PROMPT,
            "expected_final": GREEDY_FIXTURE_EXPECTED,
            "max_tokens": 96,
            "temperature": 0.0,
            "no_think": no_think,
            "hash_scope": "sha256(canonical JSON of stripped content + reasoning_content)",
            "runs": greedy_runs,
            "hash": greedy_runs[0]["hash"] if greedy_runs else None,
            "repeat_hash_stable": hash_stable,
            "answer_ok": greedy_answer_ok,
        },
        "metrics": metrics,
    }


# ============================================================================
# Compare utility
# ============================================================================

def _lookup_metric(report: dict[str, Any], key: str) -> Any:
    metrics = report.get("metrics")
    if isinstance(metrics, dict) and key in metrics:
        return metrics[key]
    # Fallback: traverse nested sections/report by dot path.
    cur: Any = report
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _collect_compare_groups(base: dict[str, Any], cand: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []

    def val(r: dict[str, Any], key: str) -> Any:
        v = _lookup_metric(r, key)
        if isinstance(v, bool):
            return 1 if v else 0
        if isinstance(v, (int, float)):
            return float(v) if math.isfinite(float(v)) else None
        return v

    def present(r: dict[str, Any], key: str) -> bool:
        return val(r, key) is not None

    def make_group(name: str) -> dict[str, Any] | None:
        return {"group": name, "rows": []}

    def add_row(g: dict[str, Any] | None, label: str, key: str, kind: str) -> None:
        if g is None:
            return
        if not (present(base, key) or present(cand, key)):
            return
        g["rows"].append({"label": label, "key": key, "kind": kind})

    g = make_group("Hardware / VRAM")
    add_row(g, "Peak VRAM used (MiB)", "hw.peak_vram_used_mib", "mib")
    add_row(g, "Min VRAM free (MiB)", "hw.min_vram_free_mib", "higher")
    add_row(g, "Max power draw (W)", "hw.max_power_draw_w", "info")
    add_row(g, "Max temperature (C)", "hw.max_temp_c", "info")
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Short decode (512 prompt / 96 tokens)")
    for label, key, kind in [
        ("Cold decode tok/s", "short_decode.cold.decode_tps", "higher"),
        ("Cold prefill tok/s", "short_decode.cold.prefill_tps", "higher"),
        ("Cold step ms", "short_decode.cold.step_ms", "lower"),
        ("Cold draft acceptance", "short_decode.cold.draft_accept_pct", "pp"),
        ("Warm repeat decode tok/s", "short_decode.warm_repeat.decode_tps", "higher"),
        ("Decode retention (warm/cold)", "short_decode.decode_retention", "higher"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    for key_suffix, title in [("32k", "32K single-stream"), ("131k", "131K single-stream"), ("512k", "512K single-stream")]:
        g = make_group(title)
        p = f"long_{key_suffix}"
        for label, key, kind in [
            ("Cold prefill tok/s", f"{p}.cold.prefill_tps", "higher"),
            ("Cold prefill ms", f"{p}.cold.prompt_ms", "lower"),
            ("Cold decode tok/s", f"{p}.cold.decode_tps", "higher"),
            ("Decode step ms", f"{p}.cold.step_ms", "lower"),
            ("Draft acceptance", f"{p}.cold.draft_accept_pct", "pp"),
            ("Warm TTFT ms", f"{p}.warm.ttft_ms", "lower"),
            ("Warm cache reuse (%)", f"{p}.warm.cache_hit_pct", "higher"),
        ]:
            add_row(g, label, key, kind)
        if key_suffix == "512k":
            add_row(g, "Needle recall", f"{p}.needle_recalled", "bool")
        if g and g["rows"]:
            groups.append(g)

    g = make_group("856K single-stream (1M-class needle + prose)")
    for label, key, kind in [
        ("Cold prefill tok/s", "long_856k.cold.prefill_tps", "higher"),
        ("Cold prefill ms", "long_856k.cold.prompt_ms", "lower"),
        ("Needle recall", "long_856k.needle_recalled", "bool"),
        ("Needle exact match", "long_856k.needle_exact_match", "bool"),
        ("Warm decode tok/s", "long_856k.warm.decode_tps", "higher"),
        ("Warm decode step ms", "long_856k.warm.step_ms", "lower"),
        ("Warm draft acceptance", "long_856k.warm.draft_accept_pct", "pp"),
        ("Warm TTFT ms", "long_856k.warm.ttft_ms", "lower"),
        ("Warm cache reuse (%)", "long_856k.warm.cache_hit_pct", "higher"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Code edit / structured-diff burst")
    for label, key, kind in [
        ("Cold prefill tok/s", "code_edit.prefill_tps", "higher"),
        ("Decode tok/s", "code_edit.decode_tps", "higher"),
        ("Step ms", "code_edit.step_ms", "lower"),
        ("Draft acceptance", "code_edit.draft_accept_pct", "pp"),
        ("JSON object valid", "code_edit.json_ok", "bool"),
        ("Exact line + fix semantic", "code_edit.semantic_ok", "bool"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    # Concurrency rows for every N present in the baseline JSON, numeric order.
    base_ns: set[int] = set()
    for key in (base.get("metrics") or {}):
        m = re.match(r"^concurrency\.n(\d+)\.", key)
        if m:
            base_ns.add(int(m.group(1)))
    g = make_group("Concurrency sweep (2K prompt / 64 tokens)")
    for n in sorted(base_ns):
        p = f"concurrency.n{n}"
        add_row(g, f"N={n} aggregate decode tok/s", f"{p}.aggregate_decode_tps", "higher")
        add_row(g, f"N={n} TTFT p50 ms", f"{p}.ttft_p50_ms", "lower")
        add_row(g, f"N={n} TTFT p99 ms", f"{p}.ttft_p99_ms", "lower")
        add_row(g, f"N={n} TPOT p50 ms", f"{p}.tpot_p50_ms", "lower")
        add_row(g, f"N={n} TPOT p99 ms", f"{p}.tpot_p99_ms", "lower")
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Shared-prefix swarm (N=8, 16K shared prefix)")
    for label, key, kind in [
        ("Aggregate decode tok/s", "shared_prefix_swarm.aggregate_decode_tps", "higher"),
        ("Aggregate prompt tok/s", "shared_prefix_swarm.aggregate_prompt_tps", "higher"),
        ("TTFT p50 ms", "shared_prefix_swarm.ttft_p50_ms", "lower"),
        ("TTFT p99 ms", "shared_prefix_swarm.ttft_p99_ms", "lower"),
        ("TPOT p99 ms", "shared_prefix_swarm.tpot_p99_ms", "lower"),
        ("Min worker decode tok/s", "shared_prefix_swarm.worker_decode_tps_min", "higher"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Vision probe (#26873 text check)")
    for label, key, kind in [
        ("Image wall ms", "vision.wall_ms", "lower"),
        ("Image prompt_ms", "vision.prompt_ms", "lower"),
        ("Post-image VRAM delta MiB", "vision.vram_post_delta_mib", "mib"),
        ("4K text prefill pre tok/s", "vision.text_4k_prefill_tps_pre", "higher"),
        ("4K text prefill post tok/s", "vision.text_4k_prefill_tps_post", "higher"),
        ("4K text pre/post ratio", "vision.text_4k_ratio", "higher"),
        ("Vision checks passed %", "vision.checks_passed_pct", "higher"),
        ("All vision checks", "vision.all_checks_ok", "bool"),
        ("#26873 suspect", "vision.issue_26873_suspect", "zero"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Asymmetric stress (1x131K + 7x2K decode x3)")
    for label, key, kind in [
        ("Worker TPOT p50 ms", "asymmetric.worker_tpot_p50_ms", "lower"),
        ("Worker TPOT p99 ms", "asymmetric.worker_tpot_p99_ms", "lower"),
        ("Worker TPOT max ms", "asymmetric.worker_tpot_max_ms", "lower"),
        ("Min worker decode tok/s", "asymmetric.min_worker_tps", "higher"),
        ("Heavy prefill tok/s", "asymmetric.heavy_prefill_tps", "higher"),
        ("Heavy wall ms", "asymmetric.heavy_wall_ms", "lower"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Quality & tool-call smoke")
    for label, key, kind in [
        ("Tool calls valid %", "quality.tool_calls_valid_pct", "higher"),
        ("Tool JSON+schema valid %", "quality.tool_json_schema_valid_pct", "higher"),
        ("Placeholder 'x' count", "quality.placeholder_x_count", "zero"),
        ("All tool scenarios ok", "quality.all_tools_ok", "bool"),
        ("Greedy answer ok", "quality.greedy_answer_ok", "bool"),
        ("Greedy repeat stable", "quality.greedy_repeat_stable", "bool"),
        ("Greedy fixture hash", "quality.greedy_hash", "hash"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)
    return groups


def _fmt_compare_val(v: Any, kind: str) -> str:
    if v is None:
        return "n/a"
    if kind in ("bool", "zero") and isinstance(v, (int, float)):
        return str(int(round(v)))
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        f = float(v)
        if abs(f) >= 1000:
            return f"{f:,.1f}"
        if abs(f) >= 100:
            return f"{f:,.2f}"
        return f"{f:.2f}"
    return str(v)


def _evaluate_compare_row(b: Any, c: Any, kind: str) -> dict[str, Any]:
    """Return formatted delta / ratio / flag plus machine status."""
    out: dict[str, Any] = {
        "base_disp": "n/a", "cand_disp": "n/a", "delta_disp": "n/a",
        "pct_disp": "n/a", "ratio_disp": "n/a", "flag": "MISSING", "status": "fail",
    }
    if kind == "info":
        out["base_disp"] = _fmt_compare_val(b, kind)
        out["cand_disp"] = _fmt_compare_val(c, kind)
        out["flag"] = "INFO"
        out["status"] = "info"
        if isinstance(b, (int, float)) and isinstance(c, (int, float)):
            d = float(c) - float(b)
            out["delta_disp"] = f"{d:+.2f}"
            if b != 0:
                out["pct_disp"] = f"{(d / abs(float(b)) * 100):+.1f}%"
                out["ratio_disp"] = f"{(float(c) / float(b)):.2f}x"
        return out

    if kind == "hash":
        out["base_disp"] = str(b)[:16] if b is not None else "n/a"
        out["cand_disp"] = str(c)[:16] if c is not None else "n/a"
        if b is None and c is None:
            out["flag"] = "MISSING"
            out["status"] = "fail"
        elif c is None:
            out["flag"] = "MISSING"
            out["status"] = "fail"
        elif str(b) == str(c):
            out["delta_disp"] = "same"
            out["flag"] = "PASS"
            out["status"] = "pass"
        else:
            out["delta_disp"] = "changed"
            out["flag"] = "FAIL"
            out["status"] = "fail"
        return out

    if b is None:
        if c is None:
            return out
        out["cand_disp"] = _fmt_compare_val(c, kind)
        out["flag"] = "MISSING"
        out["status"] = "fail"
        return out
    out["base_disp"] = _fmt_compare_val(b, kind)
    if c is None:
        out["flag"] = "MISSING"
        out["status"] = "fail"
        return out
    out["cand_disp"] = _fmt_compare_val(c, kind)

    if kind == "bool":
        bi, ci = int(round(float(b))), int(round(float(c)))
        out["delta_disp"] = f"{bi} -> {ci}"
        if ci >= bi:
            out["flag"], out["status"] = "PASS", "pass"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
        return out

    bf, cf = float(b), float(c)
    d = cf - bf
    pct = (d / abs(bf) * 100.0) if bf != 0 else None
    ratio = (cf / bf) if bf != 0 else None
    if pct is not None:
        out["pct_disp"] = f"{pct:+.1f}%"
    if ratio is not None:
        out["ratio_disp"] = f"{ratio:.2f}x"

    if kind == "pp":
        out["delta_disp"] = f"{d:+.2f} pp"
        if d >= -1.0:
            out["flag"], out["status"] = "PASS", "pass"
        elif d >= -3.0:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    elif kind == "mib":
        out["delta_disp"] = f"{d:+.1f} MiB"
        if d <= 128.0:
            out["flag"], out["status"] = "PASS", "pass"
        elif d <= 512.0:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    elif kind == "zero":
        out["delta_disp"] = f"{d:+.0f}"
        if cf == 0:
            out["flag"], out["status"] = "PASS", "pass"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    elif kind == "lower":
        out["delta_disp"] = f"{d:+.2f}" if abs(d) < 100 else f"{d:+,.1f}"
        if bf == 0:
            ok = cf <= 0
            out["flag"], out["status"] = ("PASS", "pass") if ok else ("FAIL", "fail")
        elif ratio is not None and ratio <= 1.02:
            out["flag"], out["status"] = "PASS", "pass"
        elif ratio is not None and ratio <= 1.05:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    else:  # higher is better
        out["delta_disp"] = f"{d:+.2f}" if abs(d) < 100 else f"{d:+,.1f}"
        if bf == 0:
            ok = cf >= 0
            out["flag"], out["status"] = ("PASS", "pass") if ok else ("FAIL", "fail")
        elif ratio is not None and ratio >= 0.98:
            out["flag"], out["status"] = "PASS", "pass"
        elif ratio is not None and ratio >= 0.95:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    return out


def _report_tag(report: dict[str, Any], path: str | Path) -> str:
    meta = report.get("meta") if isinstance(report.get("meta"), dict) else {}
    label = str(meta.get("label") or "").strip()
    mode = str(meta.get("mode") or "unknown")
    name = Path(path).stem
    if label:
        return f"{label} [{mode}]"
    return f"{name} [{mode}]"


def build_compare_markdown(base: dict[str, Any], cand: dict[str, Any], base_name: str, cand_name: str) -> tuple[str, int]:
    groups = _collect_compare_groups(base, cand)
    counts = {"pass": 0, "warn": 0, "fail": 0, "missing": 0, "info": 0}
    lines: list[str] = []
    lines.append(f"# Benchmark Delta: {_report_tag(base, base_name)} -> {_report_tag(cand, cand_name)}")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta | Delta% | Ratio | Flag |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|")
    for g in groups:
        lines.append(f"| **{g['group']}** | | | | | | |")
        for row in g["rows"]:
            b = _lookup_metric(base, row["key"])
            c = _lookup_metric(cand, row["key"])
            if isinstance(b, bool):
                b = 1 if b else 0
            if isinstance(c, bool):
                c = 1 if c else 0
            if isinstance(b, (int, float)) and not math.isfinite(float(b)):
                b = None
            if isinstance(c, (int, float)) and not math.isfinite(float(c)):
                c = None
            ev = _evaluate_compare_row(b, c, row["kind"])
            st = ev["status"]
            if ev["flag"] == "MISSING":
                counts["missing"] += 1
            elif st in counts:
                counts[st] += 1
            elif st == "fail":
                counts["fail"] += 1
            lines.append(
                f"| {row['label']} | {ev['base_disp']} | {ev['cand_disp']} | {ev['delta_disp']} | "
                f"{ev['pct_disp']} | {ev['ratio_disp']} | {ev['flag']} |"
            )
    if not groups:
        lines.append("| _No comparable metrics found_ | | | | | | FAIL |")
        counts["fail"] += 1
    overall_fail = counts["fail"] > 0 or counts["missing"] > 0
    overall = "FAIL" if overall_fail else ("WARN" if counts["warn"] > 0 else "PASS")
    lines.append("")
    lines.append(
        f"**Overall: {overall}** - PASS={counts['pass']} WARN={counts['warn']} "
        f"FAIL={counts['fail']} MISSING={counts['missing']} INFO={counts['info']}"
    )
    lines.append("")
    lines.append(
        "Flags: higher-is-better PASS >=0.98x, WARN 0.95-0.98x, FAIL <0.95x; "
        "lower-is-better PASS <=1.02x, WARN 1.02-1.05x, FAIL >1.05x. "
        "Acceptance uses percentage-point delta: PASS >=-1.0 pp, WARN >=-3.0 pp, FAIL <-3.0 pp. "
        "VRAM rows use MiB delta: PASS <=+128 MiB, WARN <=+512 MiB, FAIL >+512 MiB. "
        "MISSING counts as failure."
    )
    return "\n".join(lines) + "\n", (1 if overall_fail else 0)


def run_compare(args: argparse.Namespace) -> int:
    b_path, c_path = args.compare
    try:
        base = json.loads(Path(b_path).read_text(encoding="utf-8"))
        cand = json.loads(Path(c_path).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"compare error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(base, dict) or not isinstance(cand, dict):
        print("compare error: both JSON files must contain top-level objects", file=sys.stderr)
        return 2
    table, code = build_compare_markdown(base, cand, b_path, c_path)
    print(table, end="")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
    return code


# ============================================================================
# CLI / orchestration
# ============================================================================

def full_sweep_ns(max_n: int) -> list[int]:
    candidates = [1, 2, 4, 8, 16, 32, 64]
    ns = [n for n in candidates if n <= max_n]
    if max_n not in ns:
        ns.append(max_n)
    return sorted(set(ns))


def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Modes: quick | full | asymmetric | vision | concurrency | smoke-quality | 856k.\n"
        "Compare: --compare baseline.json candidate.json prints a Markdown delta table "
        "(exit 0 if no FAIL/MISSING, 1 otherwise).\n"
        "Discriminative short-budget probes pass chat_template_kwargs "
        "{\"reasoning_effort\":\"none\",\"no_think\":true} by default; "
        "--allow-think-quality opts out.\n"
        "The harness only performs read-only nvidia-smi telemetry; it never changes power limits."
    )
    ap = argparse.ArgumentParser(
        description="Fast stdlib-only CPU-side benchmark harness for an OpenAI-compatible llama-server.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode", choices=["quick", "full", "asymmetric", "vision", "concurrency", "smoke-quality", "856k"],
                    default="quick", help="benchmark mode (default: quick)")
    ap.add_argument("--url", default="http://127.0.0.1:18020",
                    help="base URL of llama-server (default: http://127.0.0.1:18020)")
    ap.add_argument("--port", type=int, default=None,
                    help="convenience override: use http://127.0.0.1:<port> instead of --url")
    ap.add_argument("--out", default=None,
                    help="output JSON path (benchmark) or optional Markdown save path (--compare)")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b", help="model name sent in requests")
    ap.add_argument("--label", default="", help="tag stored in JSON meta.label and compare title")
    ap.add_argument("--max-n", type=int, default=8,
                    help="max concurrency for full/concurrency sweeps (default 8; supports 16, 32, 64)")
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="per-request/socket timeout seconds (default 1800)")
    ap.add_argument("--seed", type=int, default=20261222, help="PRNG seed for deterministic prompt generation")
    ap.add_argument("--nonce", default=None,
                    help="run nonce prefix (default: timestamp + random hex; unique cold-cache key)")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), default=None,
                    help="compare two benchmark JSON files and print a Markdown delta table")
    ap.add_argument("--no-telemetry", action="store_true",
                    help="disable nvidia-smi snapshots (CPU-only self-tests only; never for real benchmarks)")
    ap.add_argument("--request-extra-json", default=None,
                    help="extra JSON object merged into every /v1/chat/completions payload")
    ap.add_argument("--server-pid", type=int, default=None,
                    help="optional server PID to verify liveness during preflight (read-only check)")
    ap.add_argument("--check-vision-ready", action="store_true",
                    help="preflight GET /props and fail fast unless modalities.vision is true")
    no_think_group = ap.add_mutually_exclusive_group()
    no_think_group.add_argument(
        "--no-think-quality", dest="no_think_quality", action="store_true", default=True,
        help="inject chat_template_kwargs reasoning_effort=none/no_think=true on short-budget "
             "discriminative probes (default: enabled)",
    )
    no_think_group.add_argument(
        "--allow-think-quality", dest="no_think_quality", action="store_false",
        help="opt out of automatic no_think on quality/needle/code_edit/vision probes",
    )
    return ap


def _make_initial_report(args: argparse.Namespace, base_url: str, run_nonce: str) -> dict[str, Any]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return {
        "schema_version": SCHEMA_VERSION,
        "script_version": SCRIPT_VERSION,
        "meta": {
            "label": args.label or f"{args.mode}-{ts}",
            "mode": args.mode,
            "model": args.model,
            "url": base_url,
            "run_nonce": run_nonce,
            "seed": args.seed,
            "max_n": args.max_n,
            "timeout_s": args.timeout,
            "telemetry_enabled": not args.no_telemetry,
            "no_think_quality": bool(getattr(args, "no_think_quality", True)),
            "server_pid": args.server_pid,
            "check_vision_ready": bool(getattr(args, "check_vision_ready", False)),
            "started_at": now_iso(),
            "finished_at": None,
            "wall_s": None,
            "argv": list(sys.argv),
        },
        "preflight": {},
        "sections": {},
        "hardware": {},
        "metrics": {},
        "errors": [],
        "status": "running",
        "updated_at": now_iso(),
    }


def _run_benchmark(args: argparse.Namespace) -> int:
    base_url = normalize_base_url(f"http://127.0.0.1:{args.port}" if args.port is not None else args.url)
    args._base_url = base_url
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else Path.cwd() / f"fast_roi_bench_{args.mode}_{ts}.json"
    if out_path.exists() and out_path.is_dir():
        print(f"error: --out is a directory: {out_path}", file=sys.stderr)
        return 2
    run_nonce = args.nonce or f"{ts}-{secrets.token_hex(4)}"
    report = _make_initial_report(args, base_url, run_nonce)
    rec = Recorder(out_path, report, telemetry_enabled=not args.no_telemetry)
    run_t0 = time.perf_counter()
    rec.save()

    # Preflight health probe: fast-fail only when no HTTP response is possible.
    health = get_health(base_url, timeout=min(15.0, max(1.0, args.timeout)))
    report["preflight"]["health"] = health
    report["preflight"]["mode"] = args.mode
    pid_check = check_server_pid(args.server_pid)
    if pid_check is not None:
        report["preflight"]["server_pid"] = pid_check
    if health["ok"]:
        props = get_props(base_url, timeout=min(15.0, max(1.0, args.timeout)))
    else:
        props = {
            "ok": False,
            "http_status": None,
            "wall_ms": 0.0,
            "error": "skipped: health unreachable",
            "modalities": {},
            "modalities_vision": None,
            "vision_ready": None,
            "hardware_info": {"modalities": {}},
            "raw_keys": [],
            "body_head": "",
        }
    report["preflight"]["props"] = props
    report["preflight"]["hardware_info"] = props.get("hardware_info") or {"modalities": {}}
    report["preflight"]["vision_ready"] = props.get("vision_ready")
    report["preflight"]["modalities"] = props.get("modalities") or {}
    report["preflight"]["modalities_vision"] = props.get("modalities_vision")
    rec.save()

    preflight_error: str | None = None
    if not health["ok"]:
        parts: list[str] = []
        if health.get("error"):
            parts.append(str(health["error"]))
        if health.get("refused"):
            parts.append("connection refused")
        if health.get("dropped"):
            parts.append("connection dropped before response")
        if pid_check is not None:
            if pid_check.get("alive") is False:
                parts.append(
                    f"server PID {pid_check['pid']} is not running "
                    "(startup crash before listening?)"
                )
            elif pid_check.get("alive") is True:
                parts.append(f"server PID {pid_check['pid']} is alive but not serving HTTP")
            elif pid_check.get("error"):
                parts.append(f"PID check: {pid_check['error']}")
        preflight_error = "health check unreachable: " + "; ".join(parts)
    elif pid_check is not None and pid_check.get("alive") is False:
        preflight_error = (
            f"server PID {pid_check['pid']} is not running "
            "(health response may come from another process)"
        )
    elif args.check_vision_ready and props.get("vision_ready") is not True:
        preflight_error = (
            "vision not ready: /props modalities.vision="
            f"{props.get('modalities_vision')} (HTTP {props.get('http_status')})"
        )
    elif args.mode in ("full", "vision") and props.get("vision_ready") is False:
        preflight_error = (
            "vision not ready: /props reports modalities.vision=false "
            f"(missing mmproj?); refusing to run {args.mode}"
        )
    if preflight_error:
        rec.note_error("preflight", preflight_error)
        report["status"] = "error"
        report["meta"]["finished_at"] = now_iso()
        report["meta"]["wall_s"] = rnum(time.perf_counter() - run_t0, 3)
        rec.save()
        print(f"[preflight] {preflight_error}", flush=True)
        print(f"wrote {out_path}", flush=True)
        return 1
    _log(
        f"[preflight] {base_url} health={health.get('http_status')} "
        f"vision_ready={props.get('vision_ready')} nonce={run_nonce}"
    )

    interrupted = False
    try:
        if args.mode == "quick":
            run_section(rec, ("short_decode",),
                        lambda r, b: section_short_decode(r, base_url, args, run_nonce))
            run_section(rec, ("long_32k",),
                        _section_long_case(args, run_nonce, 32768, "32k", 96, False))
            run_section(rec, ("code_edit",),
                        lambda r, b: section_code_edit(r, base_url, args, run_nonce))
            run_concurrency_sweep(rec, args, run_nonce, [1, 2, 4, 8])
            run_section(rec, ("shared_prefix_swarm",),
                        lambda r, b: section_shared_prefix_swarm(r, args, run_nonce))
        elif args.mode == "full":
            run_section(rec, ("short_decode",),
                        lambda r, b: section_short_decode(r, base_url, args, run_nonce))
            run_section(rec, ("long_32k",),
                        _section_long_case(args, run_nonce, 32768, "32k", 96, False))
            run_section(rec, ("code_edit",),
                        lambda r, b: section_code_edit(r, base_url, args, run_nonce))
            run_concurrency_sweep(
                rec, args, run_nonce, sorted(set([1, 2, 4, 8] + full_sweep_ns(args.max_n)))
            )
            run_section(rec, ("shared_prefix_swarm",),
                        lambda r, b: section_shared_prefix_swarm(r, args, run_nonce))
            run_section(rec, ("long_131k",),
                        _section_long_case(args, run_nonce, 131072, "131k", 64, False))
            run_section(rec, ("long_512k",),
                        _section_long_case(args, run_nonce, 524288, "512k", 48, True))
            run_section(rec, ("vision",),
                        lambda r, b: section_vision_probe(r, args, run_nonce, b))
            run_section(rec, ("asymmetric",),
                        lambda r, b: section_asymmetric_stress(r, args, run_nonce))
            run_section(rec, ("quality",),
                        lambda r, b: section_quality_smoke(r, args, run_nonce))
        elif args.mode == "asymmetric":
            run_section(rec, ("asymmetric",),
                        lambda r, b: section_asymmetric_stress(r, args, run_nonce))
        elif args.mode == "vision":
            run_section(rec, ("vision",),
                        lambda r, b: section_vision_probe(r, args, run_nonce, b))
        elif args.mode == "concurrency":
            run_concurrency_sweep(rec, args, run_nonce, full_sweep_ns(args.max_n))
        elif args.mode == "smoke-quality":
            run_section(rec, ("quality",),
                        lambda r, b: section_quality_smoke(r, args, run_nonce))
        elif args.mode == "856k":
            run_section(rec, ("long_856k",),
                        lambda r, b: section_856k_probe(r, args, run_nonce, b))
        else:  # pragma: no cover
            raise ValueError(f"unknown mode: {args.mode}")
    except KeyboardInterrupt:
        interrupted = True
        rec.note_error("run", "KeyboardInterrupt")
        _log("[run] interrupted; partial JSON saved")
    except Exception as exc:
        rec.note_error("run", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}")
        _log(f"[run] fatal error: {type(exc).__name__}: {exc}")
    finally:
        wall_s = time.perf_counter() - run_t0
        report["meta"]["finished_at"] = now_iso()
        report["meta"]["wall_s"] = rnum(wall_s, 3)
        if interrupted:
            report["status"] = "interrupted"
        elif rec.errors:
            report["status"] = "partial" if report["sections"] else "error"
        else:
            report["status"] = "ok"
        rec.save()
        _log(f"[run] status={report['status']} wall={wall_s:.2f}s errors={len(rec.errors)} out={out_path}")
    if interrupted:
        return 130
    return 0 if report["status"] == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare:
        return run_compare(args)
    if args.max_n < 1:
        ap.error("--max-n must be >= 1")
    if args.timeout <= 0:
        ap.error("--timeout must be > 0")
    args.extra = None
    if args.request_extra_json:
        try:
            extra = json.loads(args.request_extra_json)
        except Exception as exc:
            ap.error(f"--request-extra-json is not valid JSON: {exc}")
        if not isinstance(extra, dict):
            ap.error("--request-extra-json must decode to a JSON object")
        args.extra = extra
    return _run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
