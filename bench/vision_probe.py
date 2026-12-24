#!/usr/bin/env python3
"""Multimodal probe: sends a generated PNG (red square, blue circle, green triangle) to an
OpenAI-compatible /v1/chat/completions endpoint and checks visible content only (no reasoning cheat).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path


def make_png(path: str | None, size=448) -> bytes:
    w = h = size
    px = bytearray([248, 248, 248] * (w * h))

    def put(x, y, rgb):
        if 0 <= x < w and 0 <= y < h:
            i = (y * w + x) * 3
            px[i:i + 3] = bytes(rgb)

    for y in range(80, 240):
        for x in range(40, 200):
            border = y in (80, 239) or x in (40, 199)
            put(x, y, (20, 20, 20) if border else (230, 30, 30))

    cx, cy, r = 320, 160, 78
    for y in range(cy - r - 2, cy + r + 3):
        for x in range(cx - r - 2, cx + r + 3):
            d = math.hypot(x - cx, y - cy)
            if d <= r:
                put(x, y, (20, 20, 20) if d > r - 3 else (30, 70, 235))

    apex = (224, 285)
    base_y = 405
    half = 90
    for y in range(apex[1], base_y + 1):
        t = (y - apex[1]) / max(1, base_y - apex[1])
        hw = int(t * half)
        for x in range(apex[0] - hw, apex[0] + hw + 1):
            put(x, y, (20, 120, 40))

    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)
        raw.extend(px[y * stride:(y + 1) * stride])

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    if path:
        with open(path, "wb") as f:
            f.write(png)
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8086")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="low")
    args = ap.parse_args()
    img_path = Path(args.out).with_suffix(".png") if args.out else Path("vision_probe.png")
    png = make_png(str(img_path))
    b64 = base64.b64encode(png).decode("ascii")
    prompt = (
        "Look at the image. Answer in one short sentence: what color and shape is the object "
        "on the left, what color and shape is the object on the right, and what color and shape "
        "is the object at the bottom?"
    )
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "stream": False,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        print(f"[vision] ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
    dt = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    # Score visible content ONLY (never reasoning trace)
    text = content.lower()
    checks = {
        "red_square": ("red" in text and "square" in text),
        "blue_circle": ("blue" in text and ("circle" in text or "round" in text)),
        "green_triangle": ("green" in text and "triangle" in text),
    }
    rec = {
        "wall_s": round(dt, 3),
        "usage": resp.get("usage"),
        "content": content,
        "reasoning_head": reasoning[:600],
        "finish": resp["choices"][0].get("finish_reason"),
        "checks": checks,
        "all_ok": all(checks.values()),
    }
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(0 if rec["all_ok"] else 2)


if __name__ == "__main__":
    main()
