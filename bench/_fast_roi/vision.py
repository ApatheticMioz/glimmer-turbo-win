"""Synthetic chart PNG generation, vision checks and vision probe section."""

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
from .core import _finite_num, rnum
from .prompts import make_prose_benchmark_prompt
from .report import Recorder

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
