#!/usr/bin/env python3
"""Summarize eval_suite.py JSON outputs into compact rows."""
from __future__ import annotations
import json, sys
from pathlib import Path

for path in sys.argv[1:]:
    p = Path(path)
    d = json.loads(p.read_text(encoding="utf-8"))
    cfg = d.get("config", {})
    for kind, ds in d.get("datasets", {}).items():
        cases = ds.get("cases", [])
        toks = [c.get("usage", {}).get("completion_tokens", 0) or 0 for c in cases]
        walls = [c.get("wall_s", 0) or 0 for c in cases]
        trunc = sum(1 for c in cases if c.get("finish") == "length")
        acc = ds.get("accuracy", 0.0)
        avg_tok = sum(toks) / len(toks) if toks else 0
        print(f"{p.name} | {kind} | {ds.get('passed')}/{ds.get('total')} = {acc*100:.1f}% | "
              f"avg_out={avg_tok:.0f} tok | avg_wall={sum(walls)/len(walls):.1f}s | truncated={trunc}")
