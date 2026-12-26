"""Code-edit case evaluation helpers."""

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
