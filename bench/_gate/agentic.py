"""Agentic tool-loop gate."""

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

from .client import _extract_cache_n, post_sse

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
