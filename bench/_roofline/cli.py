"""Command-line entry point and main()."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from .constants import DEFAULT_POWER_CAP_W, KV_FORMAT_BITS_PER_VAL, MODEL_PROFILES, RTX3090_BW_NOMINAL_GBS, RTX3090_BW_PRACTICAL_GBS
from .gguf import inspect_gguf
from .measured import analyze_measurement

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Data-driven RTX 3090 roofline & 2M VRAM calculator."
    )
    ap.add_argument("--gguf", default=None, help="Path to GGUF file to inspect dynamically")
    ap.add_argument(
        "--model-profile",
        default="muse-glimmer-1.5-meta-int4",
        choices=sorted(MODEL_PROFILES.keys()),
        help="Built-in model profile when --gguf is omitted",
    )
    ap.add_argument("--kv-ctx", type=int, default=1048576, help="Total KV pool tokens (e.g. 1048576 or 2097152)")
    ap.add_argument("--slots", type=int, default=8, help="Concurrent serving slots (-np)")
    ap.add_argument("--kv-global", default="q4_1", choices=sorted(KV_FORMAT_BITS_PER_VAL.keys()))
    ap.add_argument("--kv-swa", default="q8_0", choices=sorted(KV_FORMAT_BITS_PER_VAL.keys()))
    ap.add_argument("--engine", default="turbo-win", choices=["turbo-win", "llama", "forge"])
    ap.add_argument("--measured-json", default=None, help="Optional measured benchmark JSON to analyze")
    ap.add_argument("--power-w", type=float, default=DEFAULT_POWER_CAP_W)
    ap.add_argument("--bw-nominal", type=float, default=RTX3090_BW_NOMINAL_GBS)
    ap.add_argument("--bw-practical", type=float, default=RTX3090_BW_PRACTICAL_GBS)
    ap.add_argument("--out", default=None, help="Optional path to write JSON output")
    args = ap.parse_args()

    if args.gguf:
        profile = inspect_gguf(Path(args.gguf))
    else:
        profile = dict(MODEL_PROFILES[args.model_profile])
        profile["profile_name"] = args.model_profile

    measured = None
    if args.measured_json:
        measured = json.loads(Path(args.measured_json).read_text(encoding="utf-8"))

    report = analyze_measurement(
        profile=profile,
        kv_ctx=args.kv_ctx,
        slots=args.slots,
        kv_global=args.kv_global,
        kv_swa=args.kv_swa,
        engine=args.engine,
        power_w=args.power_w,
        bw_nominal=args.bw_nominal,
        bw_practical=args.bw_practical,
        measured=measured,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
