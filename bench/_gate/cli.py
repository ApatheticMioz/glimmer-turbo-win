"""Gate registry, run_gates orchestration and main()."""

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

from .agentic import gate_agentic
from .asymmetric import gate_asymmetric
from .corpus import HERE
from .kv_parity import gate_kv_parity
from .prefix import gate_prefix
from .saturation import gate_saturation
from .soak import gate_soak
from .sse import gate_sse

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import roofline  # noqa: E402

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
