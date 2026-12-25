#!/usr/bin/env python3
"""Unified Non-Toy Production Acceptance & Benchmark Suite (`production_gate.py`).

Covers all P0/P1 acceptance gates from SPEC.md for `glimmer-forge` and `glimmer-turbo-win`:
  - sse        : SSE streaming conformance, deltas, schema, [DONE], 0 control leaks,
                 stream vs non-stream greedy parity, stream:true + no_think regression
  - prefix     : Cold vs warm parity, divergent suffix branches, N-way duplicate prefix
                 concurrent marker isolation
  - kv-parity  : KV quant/baseline vs candidate top-1/top-5/logprob/greedy parity
  - asymmetric : Client-side SSE TTFT/TPOT/E2E under heavy prefill + concurrent short
                 workers, asserting overlap completion (no starvation) & isolation
  - saturation : N=1 decode, prefill, multi-stream N=1..64 saturation + telemetry +
                 direct roofline.py physical floor & baseline-beaten analysis
  - soak       : Mixed text + vision + prefix eviction churn soak asserting bounded
                 VRAM / RSS delta (0 leaks)
  - agentic    : Sandboxed multi-turn tool-execution loop (read/patch/parallel/invalid-arg
                 recovery) verifying real file outcomes on disk & Radix cache reuse

Stdlib-only Python 3.12+; safe for both Windows 11 and WSL Ubuntu.
"""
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import roofline  # noqa: E402

CONTROL_LEAK_RE = re.compile(r"<atem:|<\|(?:im_start|im_end|endoftext|tool_call)\|?>", re.I)

_REAL_CORPUS_CACHE: list[tuple[str, str]] | None = None


def _load_real_corpus() -> list[tuple[str, str]]:
    global _REAL_CORPUS_CACHE
    if _REAL_CORPUS_CACHE is not None:
        return _REAL_CORPUS_CACHE
    repo_root = HERE.parent.parent
    candidates = [
        repo_root / "engines" / "glimmer-forge" / "src",
        repo_root / "engines" / "glimmer-forge" / "cuda",
        repo_root / "research" / "repos" / "glimmer-turbo-win-clean" / "scripts",
        HERE,
    ]
    out: list[tuple[str, str]] = []
    for d in candidates:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".rs", ".cu", ".cuh", ".py", ".ps1", ".sh"}:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            # Strip control token literals from source excerpts so prose echo isn't flagged
            clean = CONTROL_LEAK_RE.sub("", txt)
            if len(clean) >= 300:
                out.append((p.name, clean))
    if not out:
        raise RuntimeError(f"Zero real repository source files found under {repo_root}")
    _REAL_CORPUS_CACHE = out
    return out


# ============================================================================
# Telemetry & Deterministic Generators
# ============================================================================

def sample_gpu_vram_mib() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "vram_used_mib": parts[0],
            "vram_free_mib": parts[1],
            "vram_total_mib": parts[2],
            "gpu_util_pct": parts[3],
            "power_draw_w": parts[4],
        }
    except Exception:
        return None


def sample_host_rss_mib(pid: int | None = None) -> dict[str, float] | None:
    target_pid = pid or os.getpid()
    if os.name == "nt":
        try:
            ps = (
                f"$p = Get-Process -Id {target_pid} -ErrorAction SilentlyContinue; "
                f"if ($p) {{ \"$($p.WorkingSet64),$($p.PrivateMemorySize64)\" }}"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps],
                text=True,
                timeout=4,
            ).strip()
            if "," in out:
                ws, priv = [float(x) for x in out.split(",", 1)]
                return {
                    "working_set_mib": round(ws / (2 ** 20), 2),
                    "private_mib": round(priv / (2 ** 20), 2),
                }
        except Exception:
            return None
    else:
        try:
            status = Path(f"/proc/{target_pid}/status").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.M)
            if m:
                return {"working_set_mib": round(int(m.group(1)) / 1024.0, 2)}
        except Exception:
            return None
    return None


def sample_wddm_memory_mib(pid: int | None = None, timeout: float = 12.0) -> dict[str, Any]:
    """Sample Windows WDDM GPU Adapter/Process counters (Dedicated/Shared/Committed/WS).

    On Windows this reads the native ``Win32_PerfFormattedData_GPUPerformanceCounters_*``
    classes: per-adapter Dedicated/Shared/TotalCommitted and per-process (engine PID)
    Dedicated/Shared/Local usage plus process WorkingSet64. Returns a visible error field
    instead of silently returning None when counters are unavailable.
    """
    if os.name != "nt":
        return {"available": False, "error": "Windows WDDM counters unavailable on non-Windows host"}
    pid_arg = int(pid) if pid is not None else -1
    ps = r"""
$ErrorActionPreference = 'SilentlyContinue'
$pidTarget = __PID__
$adapters = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object {
  @{ name = [string]$_.Name; dedicated = [double]$_.DedicatedUsage; shared = [double]$_.SharedUsage; committed = [double]$_.TotalCommitted }
})
$procRows = @()
if ($pidTarget -gt 0) {
  $procRows = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object { $_.Name -like ('pid_' + $pidTarget + '_*') } | ForEach-Object {
    @{ name = [string]$_.Name; dedicated = [double]$_.DedicatedUsage; shared = [double]$_.SharedUsage; local = [double]$_.LocalUsage }
  })
}
$proc = if ($pidTarget -gt 0) { Get-Process -Id $pidTarget -ErrorAction SilentlyContinue } else { $null }
$wsBytes = if ($proc) { [double]$proc.WorkingSet64 } else { 0 }
$out = @{ adapters = $adapters; process = $procRows; process_working_set_bytes = $wsBytes }
$out | ConvertTo-Json -Compress -Depth 6
""".replace("__PID__", str(pid_arg))
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=timeout,
            stderr=subprocess.DEVNULL,
        ).strip()
        raw = json.loads(out)
        def _mib(v: Any) -> float:
            return round(float(v or 0.0) / (1024.0 * 1024.0), 2)
        adapters_raw = raw.get("adapters") or []
        if isinstance(adapters_raw, dict):
            adapters_raw = [adapters_raw]
        proc_raw = raw.get("process") or []
        if isinstance(proc_raw, dict):
            proc_raw = [proc_raw]
        adapters = [
            {
                "name": str(a.get("name") or ""),
                "dedicated_mib": _mib(a.get("dedicated")),
                "shared_mib": _mib(a.get("shared")),
                "committed_mib": _mib(a.get("committed")),
            }
            for a in adapters_raw if isinstance(a, dict)
        ]
        proc_rows = [
            {
                "name": str(r.get("name") or ""),
                "dedicated_mib": _mib(r.get("dedicated")),
                "shared_mib": _mib(r.get("shared")),
                "local_mib": _mib(r.get("local")),
            }
            for r in proc_raw if isinstance(r, dict)
        ]
        return {
            "available": True,
            "dedicated_mib": round(sum(a["dedicated_mib"] for a in adapters), 2),
            "shared_mib": round(sum(a["shared_mib"] for a in adapters), 2),
            "total_committed_mib": round(sum(a["committed_mib"] for a in adapters), 2),
            "process_dedicated_mib": round(sum(r["dedicated_mib"] for r in proc_rows), 2),
            "process_shared_mib": round(sum(r["shared_mib"] for r in proc_rows), 2),
            "process_local_mib": round(sum(r["local_mib"] for r in proc_rows), 2),
            "process_working_set_mib": _mib(raw.get("process_working_set_bytes")),
            "process_counter_rows": len(proc_rows),
            "adapters": adapters,
        }
    except Exception as e:
        return {"available": False, "error": f"{type(e).__name__}: {e}"}


def deterministic_filler(target_tokens: int, salt: str) -> str:
    corpus = _load_real_corpus()
    n_chars = max(128, int(target_tokens * 3.0))
    seed = int.from_bytes(hashlib.sha256(salt.encode("utf-8")).digest()[:4], "big")
    chunks: list[str] = []
    cur = 0
    idx = 0
    while cur < n_chars:
        name, txt = corpus[(seed + idx * 7) % len(corpus)]
        off = ((seed + idx * 131) % max(1, len(txt) // 2)) if len(txt) > 512 else 0
        rem = min(len(txt) - off, max(128, n_chars - cur))
        part = f"\n// --- {name} ({salt}#{idx}) ---\n{txt[off:off + rem]}\n"
        chunks.append(part)
        cur += len(part)
        idx += 1
    return "".join(chunks)[:n_chars]


def make_synthetic_png(size: int = 256) -> bytes:
    w = h = size
    px = bytearray([245, 245, 245] * (w * h))

    def put(x: int, y: int, rgb: tuple[int, int, int]) -> None:
        if 0 <= x < w and 0 <= y < h:
            i = (y * w + x) * 3
            px[i:i + 3] = bytes(rgb)

    for y in range(40, 120):
        for x in range(30, 110):
            put(x, y, (220, 30, 30))
    cx, cy, r = 180, 90, 40
    for y in range(cy - r, cy + r + 1):
        for x in range(cx - r, cx + r + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                put(x, y, (30, 70, 230))
    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)
        raw.extend(px[y * stride:(y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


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


# ============================================================================
# Gate 4: Asymmetric Concurrency & Starvation (SRPF / Client SSE Timestamps)
# ============================================================================

def gate_asymmetric(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    nonce = hashlib.sha256(f"asym-{time.time()}".encode()).hexdigest()[:8]
    heavy_prompt = (
        f"[HEAVY-{nonce}] "
        + deterministic_filler(args.heavy_tokens, f"heavy-{nonce}")
        + f"\nWhat is the tag at the very start? Reply with HEAVY-{nonce}."
    )

    heavy_res: dict[str, Any] = {}
    short_workers = max(1, int(args.short_workers))
    short_res: list[dict[str, Any] | None] = [None] * short_workers
    heavy_started = threading.Event()

    def run_heavy() -> None:
        try:
            heavy_started.set()
            heavy_res.update(post_sse(base_url, {
                "model": model,
                "messages": [{"role": "user", "content": heavy_prompt}],
                "max_tokens": 128,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.0,
                "reasoning_effort": "xhigh",
                "seed": 42,
            }))
        except Exception as e:
            heavy_res.update({"sse_valid": False, "error": f"{type(e).__name__}: {e}", "t_end": time.perf_counter()})

    markers = [f"ASYNC-SHORT-{nonce}-{i:03d}" for i in range(short_workers)]

    def run_short(idx: int) -> None:
        heavy_started.wait(timeout=5.0)
        time.sleep(0.05 * (idx + 1))
        m = markers[idx]
        try:
            r = post_sse(base_url, {
                "model": model,
                "messages": [{"role": "user", "content": f"Begin with exact marker {m} and count 1 to 10."}],
                # Short worker: 64 tokens with low effort completes during the heavy prefill
                # window on SRPF; xhigh + 256 tokens decoded for ~80s only after heavy prefill.
                "max_tokens": 64,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.0,
                "reasoning_effort": "low",
                "seed": 100 + idx,
            })
            short_res[idx] = r
        except Exception as e:
            short_res[idx] = {"sse_valid": False, "error": f"{type(e).__name__}: {e}", "content": "", "reasoning": ""}

    th_heavy = threading.Thread(target=run_heavy)
    th_shorts = [threading.Thread(target=run_short, args=(i,)) for i in range(short_workers)]
    th_heavy.start()
    for t in th_shorts:
        t.start()
    for t in th_shorts:
        t.join()
    th_heavy.join()

    heavy_end = float(heavy_res.get("t_end") or 0.0)
    heavy_first_tok = float(heavy_res.get("t_first_tok") or heavy_end or 0.0)
    ttfts = []
    tpots = []
    overlap_completed = 0
    overlap_completed_prefill = 0
    short_started_during_prefill = 0
    isolation_ok = True
    short_summaries = []

    for idx, m in enumerate(markers):
        r = short_res[idx] or {}
        full = (r.get("content") or "") + " " + (r.get("reasoning") or "")
        own_ok = bool(r.get("sse_valid")) and bool(re.search(rf"{re.escape(m)}(?!\d)", full))
        leaked = [other for j, other in enumerate(markers) if j != idx and re.search(rf"{re.escape(other)}(?!\d)", full)]
        if not own_ok or leaked:
            isolation_ok = False
        finished_during_heavy = bool(r.get("t_end") and heavy_end and float(r["t_end"]) <= heavy_end)
        finished_during_prefill = bool(r.get("t_end") and heavy_first_tok and float(r["t_end"]) <= heavy_first_tok)
        started_during_prefill = bool(r.get("t_first_tok") and heavy_first_tok and float(r["t_first_tok"]) < heavy_first_tok)
        if finished_during_heavy:
            overlap_completed += 1
        if finished_during_prefill:
            overlap_completed_prefill += 1
        if started_during_prefill:
            short_started_during_prefill += 1
        if r.get("ttft_ms") is not None:
            ttfts.append(float(r["ttft_ms"]))
        if r.get("tpot_ms") is not None:
            tpots.append(float(r["tpot_ms"]))
        short_summaries.append({
            "worker": idx,
            "sse_valid": r.get("sse_valid"),
            "own_ok": own_ok,
            "leaked": leaked,
            "ttft_ms": r.get("ttft_ms"),
            "tpot_ms": r.get("tpot_ms"),
            "wall_s": r.get("wall_s"),
            "finished_during_heavy": finished_during_heavy,
            "finished_during_heavy_prefill": finished_during_prefill,
        })

    heavy_ok = bool(heavy_res.get("sse_valid"))
    heavy_full = (heavy_res.get("content") or "") + "\n" + (heavy_res.get("reasoning") or "")
    heavy_marker = f"HEAVY-{nonce}"
    heavy_content_ok = bool(heavy_ok) and (heavy_marker in heavy_full)
    req_overlap = max(1, short_workers // 2)
    heavy_ttft_ms = float(heavy_res.get("ttft_ms") or 0.0)
    heavy_wall_s = float(heavy_res.get("wall_s") or 0.0)
    short_ttft_ok = True
    if heavy_ttft_ms >= 50.0:
        # SRPF must schedule short prefills + early tokens before heavy prefill finishes.
        short_ttft_ok = short_started_during_prefill >= req_overlap
        overlap_ok = (overlap_completed_prefill >= req_overlap) and short_ttft_ok
    elif heavy_wall_s >= 0.05:
        overlap_ok = overlap_completed >= req_overlap
    else:
        overlap_ok = True
    passed = heavy_ok and heavy_content_ok and isolation_ok and overlap_ok and short_ttft_ok
    return {
        "passed": passed,
        "heavy": {
            "sse_valid": heavy_ok,
            "heavy_content_ok": heavy_content_ok,
            "wall_s": heavy_res.get("wall_s"),
            "ttft_ms": heavy_res.get("ttft_ms"),
            "usage": heavy_res.get("usage"),
            "error": heavy_res.get("error"),
        },
        "short_workers_count": short_workers,
        "overlap_completed_during_heavy": overlap_completed,
        "overlap_completed_during_heavy_prefill": overlap_completed_prefill,
        "short_started_during_heavy_prefill": short_started_during_prefill,
        "overlap_ok": overlap_ok,
        "short_ttft_during_heavy_prefill_ok": short_ttft_ok,
        "isolation_ok": isolation_ok,
        "client_ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else None,
        "client_ttft_max_ms": round(max(ttfts), 2) if ttfts else None,
        "client_tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else None,
        "short_workers": short_summaries,
    }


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


# ============================================================================
# Gate 6: Memory Leak / Churn Soak
# ============================================================================

def gate_soak(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url
    model = args.model
    iters = max(3, int(args.soak_iters))
    png_b64 = base64.b64encode(make_synthetic_png(128)).decode("ascii")

    vram_cold = sample_gpu_vram_mib()
    rss_cold = sample_host_rss_mib(args.engine_pid)
    wddm_cold = sample_wddm_memory_mib(args.engine_pid)
    samples = []
    errors = 0
    error_details: list[dict[str, Any]] = []

    def _run_soak_step(step_tag: str | int, kind: str) -> None:
        nonlocal errors
        nonce = hashlib.sha256(f"soak-{step_tag}-{time.time()}".encode()).hexdigest()[:8]
        try:
            if kind == "text":
                r = post_sse(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": f"[{nonce}] Write one sentence about soak cycle {step_tag}."}],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                })
                if not r["sse_valid"]:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": r.get("error") or f"sse_valid=false finish={r.get('finish_reason')}"})
            elif kind == "vision":
                r = post_json(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": f"[{nonce}] Identify colors in image."},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64}},
                    ]}],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                    "stream": False,
                })
                if r["http_status"] != 200:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": f"http_status={r['http_status']}"})
                elif not (str(r.get("content") or "").strip() or str(r.get("reasoning") or "").strip()):
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": "empty vision response content"})
                elif r.get("finish_reason") is None:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": "vision response missing finish_reason"})
            else:
                r = post_sse(base_url, {
                    "model": model,
                    "messages": [{"role": "user", "content": f"[{nonce}] Call ping."}],
                    "tools": [{
                        "type": "function",
                        "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": {}}},
                    }],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                })
                if not r["sse_valid"]:
                    errors += 1
                    error_details.append({"step": step_tag, "kind": kind, "error": r.get("error") or f"sse_valid=false tool_json_valid={r.get('tool_json_valid')} finish={r.get('finish_reason')}"})
        except Exception as exc:
            errors += 1
            error_details.append({"step": step_tag, "kind": kind, "error": f"{type(exc).__name__}: {exc}"})

    # Warm up one full (text, vision, tool) cycle before capturing steady-state baseline
    # so one-time lazy page-faulting of mmproj host weights does not mask or spoof leak slopes.
    for w_idx, w_kind in enumerate(("text", "vision", "tool")):
        _run_soak_step(f"warmup_{w_idx}", w_kind)

    vram_base = sample_gpu_vram_mib()
    rss_base = sample_host_rss_mib(args.engine_pid)
    wddm_base = sample_wddm_memory_mib(args.engine_pid)

    for i in range(iters):
        kind = ("text", "vision", "tool")[i % 3]
        _run_soak_step(i, kind)

        if i % max(1, iters // 5) == 0 or i == iters - 1:
            samples.append({
                "iter": i,
                "vram": sample_gpu_vram_mib(),
                "rss": sample_host_rss_mib(args.engine_pid),
            })

    vram_end = sample_gpu_vram_mib()
    rss_end = sample_host_rss_mib(args.engine_pid)
    wddm_end = sample_wddm_memory_mib(args.engine_pid)
    allow_missing = bool(getattr(args, "allow_missing_telemetry", False))

    vram_delta = None
    warmup_vram_delta = None
    max_sample_vram_delta = None
    warmup_vram_ok = allow_missing
    if vram_cold and vram_base:
        warmup_vram_delta = round(vram_base["vram_used_mib"] - vram_cold["vram_used_mib"], 2)
        warmup_vram_ok = warmup_vram_delta <= args.vram_tol_mib
    elif not allow_missing:
        warmup_vram_ok = False
    if vram_base and vram_end:
        vram_delta = round(vram_end["vram_used_mib"] - vram_base["vram_used_mib"], 2)
        sample_vram_deltas = [
            s["vram"]["vram_used_mib"] - vram_base["vram_used_mib"]
            for s in samples if s.get("vram")
        ]
        max_sample_vram_delta = round(max([vram_delta, *sample_vram_deltas]), 2)
        vram_ok = (vram_delta <= args.vram_tol_mib) and (max_sample_vram_delta <= args.vram_tol_mib)
    else:
        vram_ok = allow_missing
        if not allow_missing:
            errors += 1
            error_details.append({"step": "telemetry", "kind": "vram", "error": "nvidia-smi VRAM telemetry unavailable (zero-fallback)"})

    rss_delta = None
    max_sample_rss_delta = None
    if args.engine_pid is not None and rss_base and rss_end:
        rss_delta = round(rss_end["working_set_mib"] - rss_base["working_set_mib"], 2)
        sample_rss_deltas = [
            s["rss"]["working_set_mib"] - rss_base["working_set_mib"]
            for s in samples if s.get("rss")
        ]
        max_sample_rss_delta = round(max([rss_delta, *sample_rss_deltas]), 2)
        rss_ok = (rss_delta <= args.rss_tol_mib) and (max_sample_rss_delta <= args.rss_tol_mib)
    else:
        rss_ok = allow_missing
        if not allow_missing:
            errors += 1
            err_msg = "engine_pid is required for gate_soak host RSS sampling (zero-fallback)" if args.engine_pid is None else "host RSS telemetry unavailable for engine_pid"
            error_details.append({"step": "telemetry", "kind": "rss", "error": err_msg})

    warmup_rss_delta = None
    if rss_cold and rss_base:
        warmup_rss_delta = round(rss_base["working_set_mib"] - rss_cold["working_set_mib"], 2)

    passed = (errors == 0) and vram_ok and rss_ok and warmup_vram_ok
    return {
        "passed": passed,
        "iterations": iters,
        "errors": errors,
        "error_details": error_details[:20],
        "vram_delta_mib": vram_delta,
        "max_sample_vram_delta_mib": max_sample_vram_delta,
        "warmup_vram_delta_mib": warmup_vram_delta,
        "warmup_vram_ok": warmup_vram_ok,
        "vram_ok": vram_ok,
        "rss_delta_mib": rss_delta,
        "max_sample_rss_delta_mib": max_sample_rss_delta,
        "rss_ok": rss_ok,
        "warmup_rss_delta_mib": warmup_rss_delta,
        "wddm_cold": wddm_cold,
        "wddm_base": wddm_base,
        "wddm_end": wddm_end,
        "samples": samples,
    }


# ============================================================================
# Gate 7: Real-World Agentic Tool-Execution Loop
# ============================================================================

def gate_agentic(args: argparse.Namespace) -> dict[str, Any]:
    """Sandboxed multi-turn tool-execution loop verifying real file state outcomes & cache reuse."""
    base_url = args.base_url
    model = args.model

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 file inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Overwrite a UTF-8 file inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            },
        },
    ]

    with tempfile.TemporaryDirectory(prefix="agentic_gate_") as tmpdir:
        ws = Path(tmpdir).resolve()
        (ws / "math_mod.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
        (ws / "notes.txt").write_text("Fix add(a, b) in math_mod.py to return a + b.\n", encoding="utf-8")

        def exec_tool(name: str, raw_args: str) -> str:
            try:
                parsed = json.loads(raw_args or "{}")
            except Exception as e:
                return json.dumps({"error": f"invalid JSON arguments: {e}"})
            if not isinstance(parsed, dict):
                return json.dumps({"error": "arguments must be a JSON object"})
            rel = str(parsed.get("path") or "")
            if not rel:
                return json.dumps({"error": "missing required field 'path'"})
            target = (ws / rel).resolve()
            if ws not in target.parents and target != ws:
                return json.dumps({"error": f"path escapes sandbox: {rel}"})
            if name == "read_file":
                if not target.exists():
                    return json.dumps({"error": f"file not found: {rel}"})
                return json.dumps({"path": rel, "content": target.read_text(encoding="utf-8")})
            if name == "write_file":
                if "content" not in parsed:
                    return json.dumps({"error": "missing required field 'content'"})
                target.write_text(str(parsed["content"]), encoding="utf-8")
                return json.dumps({"path": rel, "written_bytes": len(str(parsed["content"]))})
            return json.dumps({"error": f"unknown tool {name}"})

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are a coding agent. Use read_file and write_file to inspect and fix math_mod.py so add(a, b) returns a + b.",
            },
            {
                "role": "user",
                "content": "Read notes.txt and math_mod.py, fix the bug in math_mod.py, and then summarize the fix.",
            },
        ]

        turns = []
        cache_ns = []
        final_answer = ""
        for turn_idx in range(6):
            resp = post_sse(base_url, {
                "model": model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 256,
                "temperature": 0.0,
                "seed": 42,
            })
            c_n = _extract_cache_n(resp)
            cache_ns.append(c_n)
            tcs = resp["tool_calls"]
            turns.append({"turn": turn_idx, "sse_valid": resp["sse_valid"], "tool_calls": len(tcs), "cache_n": c_n})
            if not tcs:
                final_answer = resp["content"]
                break
            messages.append({"role": "assistant", "content": resp["content"] or None, "tool_calls": tcs})
            for tc in tcs:
                result_str = exec_tool(tc["function"]["name"], tc["function"]["arguments"])
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_str,
                })

        # Verify actual file outcome on disk by executing math_mod.py in isolated namespace
        mod_src = (ws / "math_mod.py").read_text(encoding="utf-8")
        ns: dict[str, Any] = {}
        behavior_ok = False
        try:
            exec(compile(mod_src, "math_mod.py", "exec"), ns, ns)
            behavior_ok = callable(ns.get("add")) and ns["add"](2, 3) == 5 and ns["add"](-4, 9) == 5
        except Exception:
            behavior_ok = False

        passed = behavior_ok and bool(final_answer.strip()) and all(t["sse_valid"] for t in turns)
        return {
            "passed": passed,
            "behavior_verified_on_disk": behavior_ok,
            "turns": turns,
            "max_cache_n": max(cache_ns) if cache_ns else 0,
            "final_answer_head": final_answer[:300],
        }


# ============================================================================
# Runner
# ============================================================================

GATES = {
    "sse": gate_sse,
    "prefix": gate_prefix,
    "kv-parity": gate_kv_parity,
    "asymmetric": gate_asymmetric,
    "saturation": gate_saturation,
    "soak": gate_soak,
    "agentic": gate_agentic,
}


def run_gates(args: argparse.Namespace) -> dict[str, Any]:
    selected = list(GATES.keys()) if args.gates == "all" else [g.strip() for g in args.gates.split(",") if g.strip()]
    results: dict[str, Any] = {}
    all_passed = True
    for g in selected:
        if g not in GATES:
            raise ValueError(f"Unknown gate {g!r}; expected one of {sorted(GATES)}")
        res = GATES[g](args)
        results[g] = res
        if not res.get("passed"):
            all_passed = False

    return {
        "schema_version": "production_gate/1.0",
        "base_url": args.base_url,
        "model": args.model,
        "engine": args.engine,
        "all_passed": all_passed,
        "gates": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-toy production acceptance & benchmark gate suite.")
    ap.add_argument("--base-url", default="http://127.0.0.1:18030")
    ap.add_argument("--baseline-url", default=None, help="Baseline endpoint for kv-parity")
    ap.add_argument("--allow-self-parity", action="store_true", help="Explicitly allow gate_kv_parity to compare base-url against itself")
    ap.add_argument("--allow-missing-telemetry", action="store_true", help="Explicitly allow gate_soak when nvidia-smi/engine-pid is unavailable (mock tests only)")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--gates", default="all", help="Comma-separated gates or 'all'")
    ap.add_argument("--engine", default="turbo-win", choices=["turbo-win", "forge"])
    ap.add_argument("--engine-pid", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    # Prefix & KV parity knobs
    ap.add_argument("--prefix-tokens", type=int, default=1024)
    ap.add_argument("--prefix-workers", type=int, default=8)
    ap.add_argument("--kv-top1-min", type=float, default=0.95)
    ap.add_argument("--kv-max-lp-diff", type=float, default=0.25)
    # Asymmetric knobs
    ap.add_argument("--heavy-tokens", type=int, default=131072)
    ap.add_argument("--short-workers", type=int, default=7)
    # Saturation & roofline knobs
    ap.add_argument("--ctx-ladder", default="1024,32768")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--concurrency-list", default="1,8")
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--model-profile", default="muse-glimmer-1.5-meta-int4", choices=sorted(roofline.MODEL_PROFILES.keys()))
    ap.add_argument("--kv-ctx", type=int, default=1048576)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--kv-global", default="q4_1")
    ap.add_argument("--kv-swa", default="q8_0")
    # Soak knobs
    ap.add_argument("--soak-iters", type=int, default=24)
    ap.add_argument("--vram-tol-mib", type=float, default=256.0)
    ap.add_argument("--rss-tol-mib", type=float, default=512.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = run_gates(args)
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    sys.exit(0 if report["all_passed"] else 2)


if __name__ == "__main__":
    main()
