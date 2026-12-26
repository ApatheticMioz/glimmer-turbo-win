#!/usr/bin/env python3
"""Data-driven analytical roofline & 2M VRAM calculator for RTX 3090 (sm_86).

Strictly separates:
  1. Physical Hardware Step Floors & Saturation % (<= 100% HBM BW / Tensor Core peak)
  2. Theoretical Baseline Ceilings Beaten (M=1 HBM decode, cold prefill, FP16 dense, single-stream)

Supports live GGUF inspection (--gguf), built-in model profiles (--model-profile),
context-dependent KV/attention traffic (--kv-ctx, --slots, --kv-global, --kv-swa),
and measured benchmark ingestion (--measured-json).
"""

from pathlib import Path
import sys

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from _roofline.cli import main
from _roofline.constants import RTX3090_BW_NOMINAL_GBS, RTX3090_BW_PRACTICAL_GBS, RTX3090_FP16_TC_TFLOPS, RTX3090_INT8_TC_TOPS, RTX3090_VRAM_GIB, DEFAULT_POWER_CAP_W, GGML_TYPE_INFO, MODEL_PROFILES, KV_FORMAT_BITS_PER_VAL
from _roofline.gguf import inspect_gguf
from _roofline.kv import _canon_engine, kv_bytes_per_token, swa_ring_bytes
from _roofline.measured import _extract_measured_records, analyze_measurement
from _roofline.vram import compute_vram_budget, compute_context_traffic_gb

__all__ = ['RTX3090_BW_NOMINAL_GBS', 'RTX3090_BW_PRACTICAL_GBS', 'RTX3090_FP16_TC_TFLOPS', 'RTX3090_INT8_TC_TOPS', 'RTX3090_VRAM_GIB', 'DEFAULT_POWER_CAP_W', 'GGML_TYPE_INFO', 'MODEL_PROFILES', 'KV_FORMAT_BITS_PER_VAL', '_canon_engine', 'kv_bytes_per_token', 'swa_ring_bytes', 'inspect_gguf', 'compute_vram_budget', 'compute_context_traffic_gb', '_extract_measured_records', 'analyze_measurement', 'main']

if __name__ == "__main__":
    main()
