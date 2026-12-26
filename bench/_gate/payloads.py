"""Deterministic filler text and synthetic PNG payloads."""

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

from .corpus import _load_real_corpus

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
