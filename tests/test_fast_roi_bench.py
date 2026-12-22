#!/usr/bin/env python3
"""CPU-only self-tests for fast_roi_bench.py (no GPU, no port 18020, no llama-server)."""
from __future__ import annotations

import argparse
import atexit
import base64
import hashlib
import json
import math
import re
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
SCRIPT = BENCH / "fast_roi_bench.py"
sys.path.insert(0, str(BENCH))
# All temporary JSON/PNG test files live in a TemporaryDirectory outside the
# repository so tests/ stays clean; cleaned up on exit via atexit.
_TMP = tempfile.TemporaryDirectory(prefix="fast_roi_bench_test_")
WORK = Path(_TMP.name)
atexit.register(lambda: shutil.rmtree(WORK, ignore_errors=True))


def _tmp_path(name: str) -> Path:
    return WORK / name
import fast_roi_bench as fb  # noqa: E402


def parse_png(data: bytes) -> dict:
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "bad PNG signature"
    pos = 8
    chunks = {}
    idat = bytearray()
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert crc == (zlib.crc32(tag + payload) & 0xFFFFFFFF), f"bad CRC for {tag!r}"
        chunks.setdefault(tag, []).append(payload)
        if tag == b"IDAT":
            idat.extend(payload)
        pos += 12 + length
    assert pos == len(data), "trailing PNG bytes"
    assert chunks[b"IHDR"][0]
    w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunks[b"IHDR"][0])
    raw = zlib.decompress(bytes(idat))
    assert len(raw) == h * (1 + w * 3), f"unexpected raw size {len(raw)}"
    assert all(raw[y * (1 + w * 3)] == 0 for y in range(h)), "expected filter 0 rows"
    pixels = bytearray()
    stride = 1 + w * 3
    for y in range(h):
        pixels.extend(raw[y * stride + 1 : (y + 1) * stride])
    return {
        "w": w, "h": h, "bit_depth": bit_depth, "color_type": color_type,
        "comp": comp, "filt": filt, "interlace": interlace,
        "raw": raw, "pixels": pixels, "chunks": list(chunks.keys()),
    }


def px(decoded: dict, x: int, y: int) -> tuple[int, int, int]:
    i = (y * decoded["w"] + x) * 3
    p = decoded["pixels"]
    return p[i], p[i + 1], p[i + 2]


def test_png_generator() -> None:
    png1, facts = fb.make_vision_png()
    png2, facts2 = fb.make_vision_png()
    assert png1 == png2, "PNG generator must be deterministic"
    assert facts == facts2
    assert facts["width"] == 1024 and facts["height"] == 1024
    assert facts["bars"] == [15, 42, 27, 68] and facts["bar_sum"] == 152
    dec = parse_png(png1)
    assert (dec["w"], dec["h"]) == (1024, 1024)
    assert dec["bit_depth"] == 8 and dec["color_type"] == 2 and dec["interlace"] == 0
    assert b"IHDR" in dec["chunks"] and b"IDAT" in dec["chunks"] and b"IEND" in dec["chunks"]
    # Sample the rendered geometry and typography.
    assert px(dec, 10, 10) == (247, 247, 240), "background"
    assert px(dec, 40, 40) == (18, 22, 30), "header"
    assert px(dec, 100, 200) == (218, 36, 36), "red square fill"
    assert px(dec, 365, 300) == (28, 82, 220), "blue circle fill"
    assert px(dec, 365, 182) == (18, 22, 30), "blue circle dark ring"
    assert px(dec, 255, 585) == (28, 148, 62), "green triangle fill"
    assert px(dec, 880, 680) == (134, 66, 180), "purple bar fill"
    assert px(dec, 640, 680) == (232, 128, 26), "orange bar fill"
    assert px(dec, 630, 670) == (18, 22, 30), "bar black frame"
    # A non-background pixel count proves dense rendering; dimension > 2000 px expected.
    p = dec["pixels"]
    non_bg = sum(1 for i in range(0, len(p), 3 * 17) if (p[i], p[i + 1], p[i + 2]) != (247, 247, 240))
    assert non_bg > 1500, f"image too sparse: {non_bg}"
    # Verify the OCR helper recognizes a canonical answer and rejects a wrong one.
    good = "TITLE=7349; CIRCLE=blue 17; BARS=15, 42, 27, 68; SUM=152; ALPHA=9051; BETA=3184"
    bad = "TITLE=7349; CIRCLE=red 17; BARS=15, 42, 27, 68; SUM=999; ALPHA=9051; BETA=3184"
    cg, cb = fb.vision_checks(good), fb.vision_checks(bad)
    assert all(cg.values()), cg
    assert not all(cb.values()), cb
    out_png = _tmp_path("unit_vision_probe.png")
    out_png.write_bytes(png1)
    print(f"[test_png_generator] PASS bytes={len(png1)} sha256={hashlib.sha256(png1).hexdigest()[:16]} non_bg_samples={non_bg}")


def test_prompt_generation() -> None:
    # Unique prefixes for cold prompts; realistic, varied text; deterministic content.
    q = "Explain the main risk."
    p1 = fb.make_prose_benchmark_prompt(1234, "nonceA", "short", "salt", 512, question=q)
    p2 = fb.make_prose_benchmark_prompt(1234, "nonceB", "short", "salt", 512, question=q)
    p3 = fb.make_prose_benchmark_prompt(1234, "nonceA", "short", "salt", 512, question=q)
    assert p1 == p3, "same seed/nonce must be deterministic"
    assert p1.splitlines()[0] != p2.splitlines()[0], "cold prefix must be unique per nonce"
    assert p1.startswith("[fast_roi_bench | case=short | salt=salt | run=nonceA]")
    body = p1[len(p1.splitlines()[0]):].lower()
    assert "the " * 20 not in body, "degenerate repeated text"
    assert len(set(re.findall(r"[a-z]{4,}", body))) > 120, "prose vocabulary too narrow"
    # Warm continuation is an exact prefix extension.
    warm = p1 + "\n\nFollow-up question (tag x): What next?"
    assert warm.startswith(p1)
    # 512K-ish prompt generation is fast and carries a unique header + needle.
    t0 = time.perf_counter()
    doc = fb.generate_document(fb.rng_for(7, "long", "512k"), 524288 * 4, "[hdr-512k]", needle="VAULT-ABC12345", needle_depth=0.5)
    gen_s = time.perf_counter() - t0
    assert len(doc) >= 524288 * 4
    assert "VAULT-ABC12345" in doc
    mid = len(doc) // 2
    pos = doc.index("VAULT-ABC12345")
    assert abs(pos - mid) < 0.1 * len(doc), (pos, mid, len(doc))
    # Code-edit case has target bug, line, JSON prompt, and realistic varied code.
    case = fb.build_code_edit_case(20261222, "testnonce")
    assert case["prompt"].startswith("[fast_roi_bench | case=code_edit")
    assert case["expected_line"] > 10
    assert f"File: {case['filename']}" in case["prompt"]
    assert "# --- target function under review ---" in case["prompt"]
    line = case["prompt"].splitlines()[case["prompt"].splitlines().index("# --- target function under review ---") + 2]
    print(f"[test_prompt_generation] PASS 512k_gen={gen_s:.2f}s code_prompt_chars={case['prompt_chars']} target_line={case['expected_line']} sample={line!r}")


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible server (ephemeral localhost port, CPU-only)
# ---------------------------------------------------------------------------

def _extract_text(messages: list[dict]) -> tuple[str, bool]:
    parts: list[str] = []
    has_image = False
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for item in c:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif item.get("type") == "image_url":
                    has_image = True
    return "\n".join(parts), has_image


def _mock_tool_reply(last_user: str) -> tuple[str, dict] | None:
    if "Tokyo" in last_user:
        return "get_weather", {"city": "Tokyo", "unit": "f"}
    if "lines 41" in last_user:
        return "read_file", {"path": "src/cache/lru.py", "start_line": 41, "end_line": 90}
    if "Narrow that down" in last_user:
        return "search_repo", {"query": "DraftAcceptCounter", "path": "services/scheduler", "max_results": 12}
    if "Phase Gate Review" in last_user:
        return "create_calendar_event", {
            "title": "Phase Gate Review",
            "start_iso": "2026-07-14T15:30:00Z",
            "end_iso": "2026-07-14T16:15:00Z",
            "attendees": ["maya@example.com", "dev@example.com"],
        }
    if "Run one more query" in last_user:
        return "run_sql", {
            "query": "SELECT engine, AVG(decode_tps), COUNT(*) FROM bench_runs WHERE created_at >= '2026-01-01' GROUP BY engine ORDER BY AVG(decode_tps) DESC LIMIT 10",
            "max_rows": 25,
        }
    if "max_retries = 3" in last_user:
        return "patch_file", {
            "path": "src/scheduler/backoff.py",
            "old_text": "max_retries = 3",
            "new_text": "max_retries = 5",
        }
    return None


class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.seen: dict[str, int] = {}
        self.requests = 0
        self.image_uploads = 0
        self.image_png_bytes = 0
        self.fail_code_edit = False
        self.vision_ready = True
        self.tokenize_calls = 0
        self.payload_log: list[dict] = []


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: MockState = MockState()

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, status: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def do_GET(self):
        path = self.path.rstrip("/")
        if path == "/health":
            self._send_json(200, {"status": "ok"})
        elif path == "/props":
            vision = bool(self.state.vision_ready)
            self._send_json(200, {
                "modalities": {"vision": vision, "audio": False},
                "hardware_info": {
                    "modalities": {"vision": vision, "audio": False},
                    "build": "mock-llama-server",
                },
                "n_ctx": 1048576,
            })
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        path = self.path.rstrip("/")
        if path == "/tokenize":
            try:
                payload = json.loads(body.decode("utf-8"))
                count = max(1, len(str(payload.get("content", ""))) // 4)
            except Exception:
                count = 1
            with self.state.lock:
                self.state.tokenize_calls += 1
            self._send_json(200, {"count": count})
            return
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})
            return
        messages = payload.get("messages") or []
        full_text, has_image = _extract_text(messages)
        tools = payload.get("tools") or []
        max_tokens = int(payload.get("max_tokens") or 32)
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user, _ = _extract_text([m])
                break
        with self.state.lock:
            self.state.requests += 1
            self.state.payload_log.append({
                "max_tokens": max_tokens,
                "temperature": payload.get("temperature"),
                "has_tools": bool(tools),
                "has_image": has_image,
                "is_greedy": "Solve this arithmetic problem carefully" in full_text,
                "is_code_edit": "Return ONLY one compact JSON object" in full_text,
                "is_vault": "What is the vault access code" in full_text,
                "is_warm": "Follow-up question (tag " in full_text,
                "chat_template_kwargs": payload.get("chat_template_kwargs"),
                "prompt_chars": len(full_text),
            })

        tool_calls = None
        reasoning = ""
        finish = "stop"
        is_heavy = len(full_text) > 350_000 and "one short paragraph" in full_text

        if has_image:
            # Verify the uploaded data URL really contains our PNG.
            png_bytes = 0
            for m in messages:
                c = m.get("content")
                if isinstance(c, list):
                    for item in c:
                        if isinstance(item, dict) and item.get("type") == "image_url":
                            url = str((item.get("image_url") or {}).get("url", ""))
                            if url.startswith("data:image/png;base64,"):
                                raw = base64.b64decode(url.split(",", 1)[1])
                                assert raw[:8] == b"\x89PNG\r\n\x1a\n"
                                png_bytes = len(raw)
            with self.state.lock:
                self.state.image_uploads += 1
                self.state.image_png_bytes = png_bytes
            content = "TITLE=7349; CIRCLE=blue 17; BARS=15, 42, 27, 68; SUM=152; ALPHA=9051; BETA=3184"
            completion_tokens = 45
            extra_prompt_tokens = 1024
        elif tools:
            rep = _mock_tool_reply(last_user)
            if rep is None:
                tool_name = tools[0]["function"]["name"]
                args = {}
            else:
                tool_name, args = rep
            tool_calls = [{
                "id": "call_mock",
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(args, separators=(",", ":"))},
            }]
            content = ""
            completion_tokens = 32
            extra_prompt_tokens = 0
        elif "Solve this arithmetic problem carefully" in full_text:
            content = "FINAL=85"
            reasoning = "37 + 84 = 121; 121 - 45 = 76; 76 + 27 = 103; 103 - 18 = 85."
            completion_tokens = 12
            extra_prompt_tokens = 0
        elif ("Follow-up question (tag " in full_text and max_tokens >= 64
              and "main operational risk described in this document" in full_text):
            content = (
                "The main operational risk is unbounded retry pressure during cache eviction; "
                "a bounded retry budget with an isolated fallback queue is the most important mitigation."
            )
            completion_tokens = min(max_tokens, 64)
            extra_prompt_tokens = 0
        elif "What is the vault access code" in full_text:
            m = re.search(r"The vault access code for this audit is (VAULT-[A-Z0-9]+)\.", full_text)
            content = m.group(1) if m else "MISSING"
            completion_tokens = 5
            extra_prompt_tokens = 0
        elif "Return ONLY one compact JSON object" in full_text:
            if self.state.fail_code_edit:
                self._send_json(500, {"error": "synthetic code_edit failure for partial JSON test"})
                return
            m = re.search(r"File: ([^\n]+)", full_text)
            filename = m.group(1).strip() if m else "mock.py"
            content = json.dumps({
                "file": filename,
                "function": "apply_discount_tier",
                "line": 1,
                "replacement": "if amount >= 500.0:",
            })
            completion_tokens = 30
            extra_prompt_tokens = 0
        else:
            content = (
                "The synthetic report emphasizes staged rollout, bounded retries, and cache locality; "
                "the main mitigation is a canary shard with a clear rollback plan."
            )
            completion_tokens = min(max_tokens, 96)
            extra_prompt_tokens = 0

        total_prompt_tokens = max(8, len(full_text) // 4 + extra_prompt_tokens + 8)
        h = hashlib.sha256(full_text.encode("utf-8", "replace")).hexdigest()
        warm_phrase = "Follow-up question (tag " in full_text
        with self.state.lock:
            seen_before = self.state.seen.get(h, 0)
            self.state.seen[h] = seen_before + 1
        if warm_phrase:
            cache_n = max(1, int(total_prompt_tokens * 0.95))
        elif seen_before > 0 and not tools:
            cache_n = max(0, total_prompt_tokens - 2)
        else:
            cache_n = 0
        prompt_n = max(1, total_prompt_tokens - cache_n)
        prompt_ms = max(2.0, prompt_n / 4000.0 * 1000.0 + (1.5 if cache_n else 0.0))
        prompt_tps = prompt_n / (prompt_ms / 1000.0)
        predicted_ms = max(4.0, completion_tokens * 2.0)
        predicted_tps = completion_tokens / (predicted_ms / 1000.0)
        draft_n = completion_tokens if completion_tokens > 4 else 0
        draft_acc = int(draft_n * 0.75) if draft_n else 0

        # Test-only synthetic heavy prefill delay so asymmetric worker overlap is exercised.
        if is_heavy:
            time.sleep(0.9)
        else:
            time.sleep(min(0.05, predicted_ms / 1000.0))

        msg: dict = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": payload.get("model", "mock"),
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_prompt_tokens + completion_tokens,
            },
            "timings": {
                "prompt_n": prompt_n,
                "prompt_ms": round(prompt_ms, 3),
                "prompt_per_second": round(prompt_tps, 3),
                "predicted_n": completion_tokens,
                "predicted_ms": round(predicted_ms, 3),
                "predicted_per_second": round(predicted_tps, 3),
                "cache_n": cache_n,
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
            },
        }
        self._send_json(200, resp)


def _run_cli(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    env = dict(**__import__("os").environ)
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPT)] + args,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, env=env,
    )


def test_compare_synthetic() -> None:
    base = {
        "meta": {"label": "unit-baseline", "mode": "full"},
        "metrics": {
            "hw.peak_vram_used_mib": 20000.0,
            "hw.min_vram_free_mib": 4000.0,
            "hw.max_power_draw_w": 250.0,
            "hw.max_temp_c": 70.0,
            "short_decode.cold.decode_tps": 40.0,
            "short_decode.cold.prefill_tps": 3000.0,
            "short_decode.cold.step_ms": 25.0,
            "short_decode.cold.draft_accept_pct": 60.0,
            "short_decode.warm_repeat.decode_tps": 40.0,
            "short_decode.decode_retention": 1.0,
            "long_32k.cold.prefill_tps": 3500.0,
            "long_32k.cold.prompt_ms": 9362.0,
            "long_32k.cold.decode_tps": 40.0,
            "long_32k.cold.step_ms": 25.0,
            "long_32k.cold.draft_accept_pct": 60.0,
            "long_32k.warm.ttft_ms": 180.0,
            "long_32k.warm.cache_hit_pct": 97.0,
            "long_512k.needle_recalled": 1,
            "long_512k.cold.prefill_tps": 3000.0,
            "long_856k.cold.prefill_tps": 500.0,
            "long_856k.cold.prompt_ms": 1712000.0,
            "long_856k.needle_recalled": 1,
            "long_856k.needle_exact_match": 1,
            "long_856k.warm.decode_tps": 40.0,
            "long_856k.warm.step_ms": 25.0,
            "long_856k.warm.draft_accept_pct": 50.0,
            "long_856k.warm.ttft_ms": 1200.0,
            "long_856k.warm.cache_hit_pct": 99.9,
            "code_edit.json_ok": 1,
            "code_edit.semantic_ok": 1,
            "code_edit.decode_tps": 50.0,
            "concurrency.n1.aggregate_decode_tps": 38.0,
            "concurrency.n1.ttft_p50_ms": 120.0,
            "concurrency.n1.ttft_p99_ms": 130.0,
            "concurrency.n1.tpot_p50_ms": 26.0,
            "concurrency.n1.tpot_p99_ms": 27.0,
            "shared_prefix_swarm.aggregate_prompt_tps": 1000.0,
            "shared_prefix_swarm.ttft_p99_ms": 800.0,
            "vision.vram_post_delta_mib": 250.0,
            "vision.issue_26873_suspect": 0,
            "asymmetric.min_worker_tps": 12.0,
            "quality.tool_calls_valid_pct": 100.0,
            "quality.tool_json_schema_valid_pct": 100.0,
            "quality.placeholder_x_count": 0,
            "quality.all_tools_ok": 1,
            "quality.greedy_answer_ok": 1,
            "quality.greedy_repeat_stable": 1,
            "quality.greedy_hash": "a" * 64,
        },
    }
    cand = {
        "meta": {"label": "unit-candidate", "mode": "full"},
        "metrics": {
            "hw.peak_vram_used_mib": 20300.0,       # +300 MiB -> WARN
            "hw.min_vram_free_mib": 3700.0,         # lower free -> WARN/FAIL flagged higher-better
            "hw.max_power_draw_w": 255.0,           # INFO
            "hw.max_temp_c": 72.0,                  # INFO
            "short_decode.cold.decode_tps": 44.0,   # +10% -> PASS
            "short_decode.cold.prefill_tps": 2900.0,
            "short_decode.cold.step_ms": 23.0,      # lower -> PASS
            "short_decode.cold.draft_accept_pct": 59.0,  # -1.0 pp -> PASS
            "short_decode.warm_repeat.decode_tps": 43.0,
            "short_decode.decode_retention": 0.977,
            "long_32k.cold.prefill_tps": 3550.0,
            "long_32k.cold.prompt_ms": 9230.0,
            "long_32k.cold.decode_tps": 44.0,
            "long_32k.cold.step_ms": 23.0,
            "long_32k.cold.draft_accept_pct": 57.5,  # -2.5 pp -> WARN
            "long_32k.warm.ttft_ms": 175.0,
            "long_32k.warm.cache_hit_pct": 98.0,
            "long_512k.needle_recalled": 1,
            "long_512k.cold.prefill_tps": 3100.0,
            "long_856k.cold.prefill_tps": 525.0,
            "long_856k.cold.prompt_ms": 1631000.0,
            "long_856k.needle_recalled": 1,
            "long_856k.needle_exact_match": 1,
            "long_856k.warm.decode_tps": 44.0,
            "long_856k.warm.step_ms": 23.0,
            "long_856k.warm.draft_accept_pct": 51.0,
            "long_856k.warm.ttft_ms": 1100.0,
            "long_856k.warm.cache_hit_pct": 99.9,
            "code_edit.json_ok": 1,
            "code_edit.semantic_ok": 1,
            "code_edit.decode_tps": 55.0,
            "concurrency.n1.aggregate_decode_tps": 42.0,
            "concurrency.n1.ttft_p50_ms": 115.0,
            "concurrency.n1.ttft_p99_ms": 125.0,
            "concurrency.n1.tpot_p50_ms": 24.0,
            "concurrency.n1.tpot_p99_ms": 25.0,
            "shared_prefix_swarm.ttft_p99_ms": 1000.0,  # 1.25x -> FAIL
            "vision.vram_post_delta_mib": 100.0,    # -150 MiB -> PASS
            "vision.issue_26873_suspect": 1,        # zero-kinds -> FAIL
            "asymmetric.min_worker_tps": 10.0,      # -16.7% -> FAIL
            "quality.tool_calls_valid_pct": 83.33,  # -16.7% -> FAIL
            "quality.tool_json_schema_valid_pct": 83.33,
            "quality.placeholder_x_count": 1,       # FAIL
            "quality.all_tools_ok": 0,              # FAIL
            "quality.greedy_answer_ok": 1,
            "quality.greedy_repeat_stable": 1,
            "quality.greedy_hash": "b" * 64,        # FAIL
        },
    }
    b_path = _tmp_path("test_compare_baseline.json")
    c_path = _tmp_path("test_compare_candidate.json")
    b_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    c_path.write_text(json.dumps(cand, indent=2), encoding="utf-8")
    cp = _run_cli(["--compare", str(b_path), str(c_path)])
    out = cp.stdout
    assert cp.returncode == 1, f"expected exit 1 for failing candidate, got {cp.returncode}\n{cp.stderr}\n{out}"
    for needle in [
        "| Metric | Baseline | Candidate | Delta | Delta% | Ratio | Flag |",
        "# Benchmark Delta: unit-baseline [full] -> unit-candidate [full]",
        "**Overall: FAIL**",
        "MiB", " pp", "x |", "% |",
        "| PASS |", "| WARN |", "| FAIL |", "| INFO |",
        "+300.0 MiB", "1.10x", "1.25x", "| MISSING |",
        "half",  # no-op guard below
    ]:
        if needle == "half":
            continue
        assert needle in out, f"missing {needle!r} in compare output:\n{out}"
    # Spot-check specific computed rows.
    assert "| Peak VRAM used (MiB) | 20,000.0 | 20,300.0 | +300.0 MiB | +1.5% | 1.01x | WARN |" in out, out
    assert re.search(r"\| Draft acceptance \| 60\.00 \| 57\.50 \| -2\.50 pp \| -4\.2% \| 0\.96x \| WARN \|", out), out
    assert re.search(r"\| \*\*32K single-stream\*\* \|", out)
    assert "| Aggregate prompt tok/s | 1,000.0 | n/a | n/a | n/a | n/a | MISSING |" in out, out
    assert "| Tool calls valid % | 100.00 | 83.33 | -16.67 | -16.7% | 0.83x | FAIL |" in out, out
    assert "| Greedy fixture hash |", out
    assert "| **856K single-stream (1M-class needle + prose)** |" in out, out
    assert "| Cold prefill tok/s | 500.00 | 525.00 | +25.00 | +5.0% | 1.05x | PASS |" in out, out
    assert "| Needle exact match | 1 | 1 | 1 -> 1 | n/a | n/a | PASS |" in out, out
    assert "| Warm decode tok/s | 40.00 | 44.00 | +4.00 | +10.0% | 1.10x | PASS |" in out, out
    # Compare must remain clean when older JSONs have no 856K section at all.
    old_base = {"meta": {"label": "old-b", "mode": "quick"}, "metrics": {
        "short_decode.cold.decode_tps": 40.0,
        "code_edit.json_ok": 1,
    }}
    old_cand = {"meta": {"label": "old-c", "mode": "quick"}, "metrics": {
        "short_decode.cold.decode_tps": 42.0,
        "code_edit.json_ok": 1,
    }}
    ob_path = _tmp_path("test_compare_old_b.json")
    oc_path = _tmp_path("test_compare_old_c.json")
    ob_path.write_text(json.dumps(old_base), encoding="utf-8")
    oc_path.write_text(json.dumps(old_cand), encoding="utf-8")
    cp_old = _run_cli(["--compare", str(ob_path), str(oc_path)])
    assert cp_old.returncode == 0, cp_old.stdout + cp_old.stderr
    assert "856K single-stream" not in cp_old.stdout
    # Passing candidate should exit 0.
    good = json.loads(json.dumps(base))
    good["meta"]["label"] = "unit-candidate-same"
    g_path = _tmp_path("test_compare_same.json")
    g_path.write_text(json.dumps(good), encoding="utf-8")
    cp2 = _run_cli(["--compare", str(b_path), str(g_path)])
    assert cp2.returncode == 0, f"expected exit 0 for identical metrics, got {cp2.returncode}\n{cp2.stdout}\n{cp2.stderr}"
    assert "**Overall: PASS**" in cp2.stdout
    print(f"[test_compare_synthetic] PASS failing_candidate_exit=1 identical_exit=0 rows={cp.stdout.count(chr(10))}")


def test_calibrate_iterative_convergence() -> None:
    MockHandler.state = MockState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        args = argparse.Namespace(
            seed=555, timeout=30.0, _base_url=f"http://127.0.0.1:{port}"
        )
        target = 32768
        low = int(math.ceil(target * 0.99))
        question = "Summarize the main operational risk."
        # Deliberately ~70% short -> requires multiple proportional extension probes.
        doc = fb.generate_document(
            fb.rng_for(555, "cal", "short"), int(target * 4 * 0.70), "[cal-short]"
        )
        p0 = doc + "\n\n" + question
        out, info = fb._calibrate_long_prompt(args, p0, doc, question, target, "32k", "cal", None)
        assert info["method"] == "server_tokenize", info
        assert 2 <= info["probes"] <= 6, info
        assert info["converged"] is True, info
        assert info["final_count"] is not None and low <= info["final_count"] <= target, info
        assert len(out) // 4 == info["final_count"], (len(out), info)
        assert info["extended"] is True, info
        # Overshoot case must converge by trimming.
        doc_over = fb.generate_document(
            fb.rng_for(555, "cal", "over"), int(target * 4 * 1.08), "[cal-over]"
        )
        p_over = doc_over + "\n\n" + question
        out_over, info_over = fb._calibrate_long_prompt(
            args, p_over, doc_over, question, target, "32k", "cal-over", None
        )
        assert info_over["converged"] and info_over["trimmed"], info_over
        assert low <= info_over["final_count"] <= target, info_over
        assert info_over["probes"] <= 6, info_over
        # Needle must survive multi-iteration calibration at ~50% document depth.
        needle = "VAULT-CAL12345"
        doc_n = fb.generate_document(
            fb.rng_for(555, "cal", "needle"), int(target * 4 * 0.66), "[cal-needle]"
        )
        p_n = doc_n + "\n\n" + question
        out_n, info_n = fb._calibrate_long_prompt(
            args, p_n, doc_n, question, target, "32k", "cal-n", needle
        )
        assert info_n["converged"] and info_n["probes"] <= 6, info_n
        assert low <= info_n["final_count"] <= target, info_n
        assert needle in out_n and out_n.count(needle) == 1, info_n
        pos = out_n.find(needle)
        assert abs(pos - len(out_n) / 2) < 0.15 * len(out_n), (pos, len(out_n))
        # Mock tokenizer count must really be <= target and within [0.99*target, target].
        assert len(out_n) // 4 == info_n["final_count"]
        print(
            f"[test_calibrate_iterative_convergence] PASS short_probes={info['probes']} "
            f"count={info['final_count']} over_probes={info_over['probes']} "
            f"needle_probes={info_n['probes']} needle_pos={info_n.get('needle_position_ratio')}"
        )
    finally:
        srv.shutdown()
        srv.server_close()


def test_mock_full_benchmark() -> None:
    MockHandler.state = MockState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    assert port != 18020, "must never bind the live server port"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    out_path = _tmp_path("unit_mock_full.json")
    try:
        cp = _run_cli([
            "--mode", "full",
            "--url", f"http://127.0.0.1:{port}",
            "--out", str(out_path),
            "--label", "mock-full-baseline",
            "--nonce", "unitnoncefull",
            "--no-telemetry",
            "--timeout", "60",
            "--max-n", "4",
        ], timeout=180)
        assert cp.returncode == 0, f"mock full benchmark failed rc={cp.returncode}\nSTDOUT:\n{cp.stdout[-4000:]}\nSTDERR:\n{cp.stderr[-4000:]}"
        assert out_path.exists()
        report = json.loads(out_path.read_text(encoding="utf-8"))
        assert report["status"] == "ok", report.get("errors")
        assert report["errors"] == [], report.get("errors")
        assert report["preflight"]["health"]["ok"] is True
        assert report["preflight"]["props"]["ok"] is True
        assert report["preflight"]["props"]["modalities_vision"] is True
        assert report["preflight"]["hardware_info"]["modalities"]["vision"] is True
        assert report["preflight"]["modalities_vision"] is True
        assert report["preflight"]["vision_ready"] is True
        assert report["meta"]["no_think_quality"] is True
        sec = report["sections"]
        for key in [
            "short_decode", "long_32k", "code_edit", "concurrency", "shared_prefix_swarm",
            "long_131k", "long_512k", "vision", "asymmetric", "quality",
        ]:
            assert key in sec, f"missing section {key}"
        # Hardware telemetry disabled for CPU-only test.
        assert report["hardware"]["telemetry_enabled"] is False
        assert report["hardware"]["snapshot_count"] > 0
        assert "hw.peak_vram_used_mib" not in report["metrics"]
        # Hardware before/after pairs exist for every section.
        for sec_key, result in sec.items():
            if sec_key == "concurrency":
                for k2, sub in result.items():
                    assert "hw" in sub and "before" in sub["hw"] and "after" in sub["hw"], (sec_key, k2)
            else:
                assert "hw" in result, sec_key
        m = report["metrics"]
        # Quick core keys.
        assert "short_decode.cold.decode_tps" in m and m["short_decode.cold.prompt_tokens"] > 400
        assert "short_decode.warm_repeat.decode_tps" in m
        assert "long_32k.cold.prefill_tps" in m and "long_32k.warm.ttft_ms" in m
        assert m["long_32k.cold.prompt_tokens"] > 28000, m.get("long_32k.cold.prompt_tokens")
        assert m["long_32k.warm.cache_hit_pct"] > 80
        assert "code_edit.json_ok" in m and m["code_edit.json_ok"] == 1
        assert m["code_edit.prompt_tokens"] > 3000
        # Quick sweep has N=1,2,4,8 even when max-n=4 (quick part of full).
        for n in (1, 2, 4, 8):
            p = f"concurrency.n{n}"
            for metric in ("aggregate_decode_tps", "ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p99_ms"):
                assert f"{p}.{metric}" in m, f"missing {p}.{metric}"
            assert m[f"{p}.success_count"] == n
        # Aux concurrency keys for N=8 (quick) and N=16 (full sweep would need max-n 16; max-n=4 -> only 1,2,4,8).
        assert "shared_prefix_swarm.aggregate_decode_tps" in m
        assert m["shared_prefix_swarm.success_count"] == 8
        # Long contexts.
        assert m["long_131k.cold.prompt_tokens"] > 120000, m.get("long_131k.cold.prompt_tokens")
        assert m["long_512k.cold.prompt_tokens"] > 500000, m.get("long_512k.cold.prompt_tokens")
        assert m["long_512k.cold.prompt_tokens"] <= 524288 - 48, m.get("long_512k.cold.prompt_tokens")
        assert sec["long_512k"]["tokenization"]["method"] == "server_tokenize"
        assert sec["long_32k"]["tokenization"]["method"] == "server_tokenize"
        for key, target in [("long_32k", 32768), ("long_131k", 131072), ("long_512k", 524288)]:
            tok = sec[key]["tokenization"]
            assert tok["method"] == "server_tokenize", (key, tok)
            assert tok["converged"] is True, (key, tok)
            assert 1 <= tok["probes"] <= 6, (key, tok)
            low = int(math.ceil(target * 0.99))
            assert low <= tok["final_count"] <= target, (key, tok)
            assert sec[key]["no_think"] is True, key
        assert m["long_512k.needle_recalled"] == 1
        assert sec["long_512k"]["needle"]["recalled"] is True
        assert sec["long_512k"]["needle"]["exact_match"] is True
        # Short-budget discriminative probes carry no_think chat_template_kwargs by default.
        NO_THINK = {"reasoning_effort": "none", "no_think": True}
        plog = list(MockHandler.state.payload_log)
        assert plog and plog[0]["max_tokens"] == 96 and plog[0]["chat_template_kwargs"] is None
        code_edits = [p for p in plog if p["is_code_edit"]]
        assert len(code_edits) == 1 and code_edits[0]["max_tokens"] == 192
        assert code_edits[0]["chat_template_kwargs"] == NO_THINK, code_edits[0]
        tool_payloads = [p for p in plog if p["has_tools"]]
        assert len(tool_payloads) == 6, len(tool_payloads)
        assert all(p["max_tokens"] == 192 and p["chat_template_kwargs"] == NO_THINK for p in tool_payloads)
        greedy_payloads = [p for p in plog if p["is_greedy"]]
        assert len(greedy_payloads) == 2, len(greedy_payloads)
        assert all(p["max_tokens"] == 96 and p["chat_template_kwargs"] == NO_THINK for p in greedy_payloads)
        image_payloads = [p for p in plog if p["has_image"]]
        assert len(image_payloads) == 1 and image_payloads[0]["max_tokens"] == 256
        assert image_payloads[0]["chat_template_kwargs"] == NO_THINK, image_payloads[0]
        cold_vault = [p for p in plog if p["is_vault"] and not p["is_warm"]]
        assert any(p["max_tokens"] == 48 and p["chat_template_kwargs"] == NO_THINK for p in cold_vault), cold_vault
        long_cold = [
            p for p in plog
            if not p["is_warm"] and not p["is_vault"] and not p["is_code_edit"]
            and not p["has_tools"] and not p["is_greedy"] and not p["has_image"]
            and p["max_tokens"] in (64, 96) and p["prompt_chars"] > 100000
        ]
        assert len(long_cold) >= 1 and all(p["chat_template_kwargs"] == NO_THINK for p in long_cold), long_cold
        long_warm = [p for p in plog if p["is_warm"]]
        assert len(long_warm) >= 3 and all(p["chat_template_kwargs"] == NO_THINK for p in long_warm), long_warm
        assert sec["code_edit"]["no_think"] is True and sec["code_edit"]["max_tokens"] == 192
        assert sec["vision"]["no_think"] is True and sec["vision"]["max_tokens"] == 256
        assert sec["quality"]["no_think"] is True
        assert sec["quality"]["max_tokens_tools"] == 192 and sec["quality"]["max_tokens_greedy"] == 96
        # Vision.
        assert sec["vision"]["all_checks_ok"] is True, sec["vision"]["checks"]
        assert sec["vision"]["image"]["png_bytes"] > 10000
        assert sec["vision"]["checks"]["title_7349"] and sec["vision"]["checks"]["bar_sum_152"]
        assert m.get("vision.issue_26873_suspect") == 0
        assert m["vision.prompt_ms"] is not None
        assert MockHandler.state.image_uploads == 1
        assert MockHandler.state.image_png_bytes == sec["vision"]["image"]["png_bytes"]
        # Asymmetric overlap: heavy sleep (0.9s) should contain worker rounds.
        asym = sec["asymmetric"]
        assert asym["total_round_count"] == 21, asym["total_round_count"]
        assert asym["during_heavy_round_count"] > 0, asym["during_heavy_round_count"]
        assert m["asymmetric.worker_tpot_p50_ms"] is not None
        assert m["asymmetric.min_worker_tps"] is not None
        assert m["asymmetric.heavy_success"] == 1
        # Quality.
        assert sec["quality"]["all_tools_ok"] is True, [s for s in sec["quality"]["scenarios"] if not s["valid"]]
        assert m["quality.tool_calls_valid_pct"] == 100.0
        assert m["quality.placeholder_x_count"] == 0
        assert sec["quality"]["greedy_fixture"]["repeat_hash_stable"] is True
        assert sec["quality"]["greedy_fixture"]["answer_ok"] is True
        assert len(m["quality.greedy_hash"]) == 64
        # Cold prompts have unique nonce headers; warm context is prefix reuse.
        assert sec["long_32k"]["cold"]["metrics"]["cache_n"] == 0
        assert sec["long_32k"]["cold"]["content_len"] > 0
        # Incremental JSON was finalized cleanly with no tmp file left.
        assert not list(WORK.glob(out_path.name + ".tmp.*"))
        # Compare a copy of the mock full output against itself -> exit 0 and all PASS.
        cp_cmp = _run_cli(["--compare", str(out_path), str(out_path)])
        assert cp_cmp.returncode == 0, cp_cmp.stdout + cp_cmp.stderr
        assert "**Overall: PASS**" in cp_cmp.stdout
        assert "| Peak VRAM used (MiB)" not in cp_cmp.stdout  # telemetry disabled -> no VRAM rows
        print(
            f"[test_mock_full_benchmark] PASS rc=0 status=ok requests={MockHandler.state.requests} "
            f"sections={len(sec)} long512_tokens={m['long_512k.cold.prompt_tokens']} "
            f"asym_overlap={asym['during_heavy_round_count']}/21 compare_self=PASS"
        )
        # Quick mode with one failed section: must still save later sections and exit 1 (partial).
        MockHandler.state.fail_code_edit = True
        partial_out = _tmp_path("unit_mock_quick_partial.json")
        cp_p = _run_cli([
            "--mode", "quick", "--url", f"http://127.0.0.1:{port}", "--out", str(partial_out),
            "--label", "mock-quick-partial", "--no-telemetry", "--timeout", "60", "--nonce", "unitquickpartial",
        ], timeout=90)
        assert cp_p.returncode == 1, f"expected rc=1 for partial error, got {cp_p.returncode}\n{cp_p.stdout[-2000:]}"
        part = json.loads(partial_out.read_text(encoding="utf-8"))
        assert part["status"] == "partial", part["status"]
        psec = part["sections"]
        for key in ("short_decode", "long_32k", "code_edit", "concurrency", "shared_prefix_swarm"):
            assert key in psec, f"missing {key} after partial failure"
        assert psec["code_edit"]["request"]["ok"] is False
        assert psec["code_edit"]["request"]["http_status"] == 500
        assert psec["code_edit"]["metrics"]["json_ok"] == 0
        assert any(e["section"] == "code_edit" for e in part["errors"]), part["errors"]
        # Sections after the failed section still ran and were persisted.
        assert "concurrency.n8.aggregate_decode_tps" in part["metrics"]
        assert "shared_prefix_swarm.aggregate_decode_tps" in part["metrics"]
        MockHandler.state.fail_code_edit = False
        print("[test_mock_quick_partial] PASS rc=1 status=partial later_sections_saved=yes")
        # Unreachable endpoint must fast-fail via health and still write a valid error JSON.
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
        sock.close()
        dead_out = _tmp_path("unit_mock_unreachable.json")
        cp_d = _run_cli([
            "--mode", "quick", "--url", f"http://127.0.0.1:{dead_port}", "--out", str(dead_out),
            "--no-telemetry", "--timeout", "2",
        ], timeout=30)
        assert cp_d.returncode == 1, cp_d.stdout + cp_d.stderr
        dead = json.loads(dead_out.read_text(encoding="utf-8"))
        assert dead["status"] == "error"
        assert dead["preflight"]["health"]["ok"] is False
        assert any(e["section"] == "preflight" for e in dead["errors"])
        print(f"[test_mock_unreachable] PASS dead_port={dead_port} status=error")
        # Exercise the standalone modes briefly too (vision and smoke-quality).
        for mode, outname in [("vision", "unit_mock_vision.json"), ("smoke-quality", "unit_mock_quality.json")]:
            op = _tmp_path(outname)
            cp_m = _run_cli([
                "--mode", mode, "--url", f"http://127.0.0.1:{port}", "--out", str(op),
                "--no-telemetry", "--timeout", "60", "--nonce", f"unit-{mode}",
            ], timeout=90)
            assert cp_m.returncode == 0, f"{mode} failed\n{cp_m.stdout[-2500:]}\n{cp_m.stderr[-2500:]}"
            rep_m = json.loads(op.read_text(encoding="utf-8"))
            assert rep_m["status"] == "ok"
            assert rep_m["meta"]["mode"] == mode
        print("[test_mock_standalone_modes] PASS vision + smoke-quality")
        # --mode 856k: calibrated 856K needle recall + warm 64-token prose decode.
        write_856k_out = _tmp_path("unit_mock_856k.json")
        plog_start = len(MockHandler.state.payload_log)
        cp_856 = _run_cli([
            "--mode", "856k", "--url", f"http://127.0.0.1:{port}", "--out", str(write_856k_out),
            "--label", "mock-856k", "--no-telemetry", "--timeout", "120", "--nonce", "unit856k",
        ], timeout=180)
        assert cp_856.returncode == 0, f"856k failed rc={cp_856.returncode}\n{cp_856.stdout[-2500:]}\n{cp_856.stderr[-2500:]}"
        rep_856 = json.loads(write_856k_out.read_text(encoding="utf-8"))
        assert rep_856["status"] == "ok" and rep_856["meta"]["mode"] == "856k", rep_856.get("errors")
        s856 = rep_856["sections"]["long_856k"]
        tok856 = s856["tokenization"]
        assert tok856["method"] == "server_tokenize" and tok856["converged"] is True, tok856
        assert 1 <= tok856["probes"] <= 6, tok856
        low856 = int(math.ceil(856000 * 0.99))
        assert low856 <= tok856["final_count"] <= 856000, tok856
        assert s856["cold"]["metrics"]["prompt_tokens"] > 850000, s856["cold"]["metrics"]
        assert s856["needle"]["recalled"] is True, s856["needle"]
        assert s856["needle"]["exact_match"] is True, s856["needle"]
        assert s856["no_think"] is True and s856["max_decode_tokens"] == 32
        assert s856["warm_max_tokens"] == 64 and s856["warm"]["metrics"]["predicted_tokens"] == 64
        m856 = rep_856["metrics"]
        assert m856["long_856k.needle_recalled"] == 1 and m856["long_856k.needle_exact_match"] == 1
        assert m856["long_856k.warm.decode_tps"] is not None
        assert m856["long_856k.warm.step_ms"] is not None
        assert m856["long_856k.warm.cache_hit_pct"] > 80, m856.get("long_856k.warm.cache_hit_pct")
        new_payloads = MockHandler.state.payload_log[plog_start:]
        p856_cold = [p for p in new_payloads if p["is_vault"] and not p["is_warm"]]
        p856_warm = [p for p in new_payloads if p["is_vault"] and p["is_warm"]]
        assert len(p856_cold) == 1 and p856_cold[0]["max_tokens"] == 32
        assert p856_cold[0]["chat_template_kwargs"] == NO_THINK, p856_cold[0]
        assert len(p856_warm) == 1 and p856_warm[0]["max_tokens"] == 64
        assert p856_warm[0]["temperature"] == 0.0
        assert p856_warm[0]["chat_template_kwargs"] == NO_THINK, p856_warm[0]
        assert p856_warm[0]["prompt_chars"] > p856_cold[0]["prompt_chars"]
        cp_856_cmp = _run_cli(["--compare", str(write_856k_out), str(write_856k_out)])
        assert cp_856_cmp.returncode == 0, cp_856_cmp.stdout + cp_856_cmp.stderr
        assert "| **856K single-stream (1M-class needle + prose)** |" in cp_856_cmp.stdout
        assert "**Overall: PASS**" in cp_856_cmp.stdout
        print(
            f"[test_mock_856k] PASS tokens={m856['long_856k.cold.prompt_tokens']} "
            f"calibration_probes={tok856['probes']} warm_decode_tps={m856['long_856k.warm.decode_tps']} "
            f"cache_hit={m856['long_856k.warm.cache_hit_pct']}%"
        )
        # --allow-think-quality opt-out removes chat_template_kwargs injection.
        allow_out = _tmp_path("unit_mock_quality_allow_think.json")
        plog_start = len(MockHandler.state.payload_log)
        cp_allow = _run_cli([
            "--mode", "smoke-quality", "--allow-think-quality", "--url", f"http://127.0.0.1:{port}",
            "--out", str(allow_out), "--no-telemetry", "--timeout", "60", "--nonce", "unit-allow-think",
        ], timeout=90)
        assert cp_allow.returncode == 0, cp_allow.stdout[-2000:] + cp_allow.stderr[-2000:]
        rep_allow = json.loads(allow_out.read_text(encoding="utf-8"))
        assert rep_allow["meta"]["no_think_quality"] is False
        assert rep_allow["sections"]["quality"]["no_think"] is False
        allow_payloads = MockHandler.state.payload_log[plog_start:]
        assert len(allow_payloads) == 8
        assert all(p["chat_template_kwargs"] is None for p in allow_payloads), allow_payloads
        assert all(p["max_tokens"] == (192 if p["has_tools"] else 96) for p in allow_payloads)
        print("[test_allow_think_quality] PASS kwargs_absent=yes tools_192_greedy_96")
        # --check-vision-ready must fail fast when /props reports modalities.vision=false.
        MockHandler.state.vision_ready = False
        vis_fail_out = _tmp_path("unit_mock_vision_not_ready.json")
        reqs_before = MockHandler.state.requests
        cp_vf = _run_cli([
            "--mode", "vision", "--check-vision-ready", "--url", f"http://127.0.0.1:{port}",
            "--out", str(vis_fail_out), "--no-telemetry", "--timeout", "10", "--nonce", "unit-vision-fail",
        ], timeout=30)
        assert cp_vf.returncode == 1, cp_vf.stdout + cp_vf.stderr
        rep_vf = json.loads(vis_fail_out.read_text(encoding="utf-8"))
        assert rep_vf["status"] == "error"
        assert rep_vf["preflight"]["props"]["modalities_vision"] is False
        assert rep_vf["preflight"]["hardware_info"]["modalities"]["vision"] is False
        assert rep_vf["preflight"]["vision_ready"] is False
        assert "vision" in rep_vf["preflight"]["props"]["modalities"], rep_vf["preflight"]["props"]
        assert any(e["section"] == "preflight" and "vision" in e["message"].lower() for e in rep_vf["errors"])
        assert "vision" not in rep_vf["sections"], rep_vf["sections"]
        assert MockHandler.state.requests == reqs_before, "must not issue chat completions when vision check fails"
        MockHandler.state.vision_ready = True
        print("[test_check_vision_ready] PASS fast_fail modalities.vision=false requests=0")
        # --server-pid dead process must be reported clearly during preflight.
        pid_fail_out = _tmp_path("unit_mock_pid_not_alive.json")
        reqs_before = MockHandler.state.requests
        cp_pid = _run_cli([
            "--mode", "vision", "--server-pid", "999999999", "--url", f"http://127.0.0.1:{port}",
            "--out", str(pid_fail_out), "--no-telemetry", "--timeout", "10", "--nonce", "unit-pid-fail",
        ], timeout=30)
        assert cp_pid.returncode == 1, cp_pid.stdout + cp_pid.stderr
        rep_pid = json.loads(pid_fail_out.read_text(encoding="utf-8"))
        assert rep_pid["status"] == "error"
        assert rep_pid["preflight"]["server_pid"]["alive"] is False, rep_pid["preflight"]["server_pid"]
        assert any(e["section"] == "preflight" and "PID" in e["message"] for e in rep_pid["errors"])
        assert MockHandler.state.requests == reqs_before
        print("[test_server_pid_check] PASS dead_pid_reported requests=0")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    test_png_generator()
    test_prompt_generation()
    test_calibrate_iterative_convergence()
    test_compare_synthetic()
    test_mock_full_benchmark()
    print("ALL_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
