#!/usr/bin/env python3
"""Unified Non-Toy Production Acceptance & Benchmark Suite (`production_gate.py`).

Covers all P0/P1 acceptance gates from SPEC.md for `glimmer-forge` and `glimmer-turbo-win`:
  - sse        : SSE streaming conformance, deltas, schema, [DONE], 0 control leaks,
                 stream vs non-stream greedy parity, stream:true + no_think regression
  - prefix     : Cold vs warm parity, divergent suffix branches, N-way duplicate prefix
                 concurrent marker isolation
  - kv-parity  : KV quant/baseline vs candidate top-1/top-5/logprob/greedy parity
  - asymmetric : Client-side SSE TTFT/TPOT/E2E under heavy prefill + concurrent short
                 workers, asserting overlap completion (no starvation) & isolation
  - saturation : N=1 decode, prefill, multi-stream N=1..64 saturation + telemetry +
                 direct roofline.py physical floor & baseline-beaten analysis
  - soak       : Mixed text + vision + prefix eviction churn soak asserting bounded
                 VRAM / RSS delta (0 leaks)
  - agentic    : Sandboxed multi-turn tool-execution loop (read/patch/parallel/invalid-arg
                 recovery) verifying real file outcomes on disk & Radix cache reuse

Stdlib-only Python 3.12+; safe for both Windows 11 and WSL Ubuntu.
"""

from pathlib import Path
import sys

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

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

import roofline  # noqa: E402

from _gate.agentic import gate_agentic
from _gate.asymmetric import gate_asymmetric
from _gate.cli import GATES, run_gates, main
from _gate.client import post_json, post_sse, _extract_cache_n
from _gate.corpus import HERE, CONTROL_LEAK_RE, _REAL_CORPUS_CACHE, _load_real_corpus
from _gate.kv_parity import gate_kv_parity
from _gate.payloads import deterministic_filler, make_synthetic_png
from _gate.prefix import gate_prefix
from _gate.saturation import gate_saturation
from _gate.soak import gate_soak
from _gate.sse import gate_sse
from _gate.telemetry import sample_gpu_vram_mib, sample_host_rss_mib, sample_wddm_memory_mib

__all__ = ['HERE', 'CONTROL_LEAK_RE', '_REAL_CORPUS_CACHE', '_load_real_corpus', 'sample_gpu_vram_mib', 'sample_host_rss_mib', 'sample_wddm_memory_mib', 'deterministic_filler', 'make_synthetic_png', 'post_json', 'post_sse', '_extract_cache_n', 'gate_sse', 'gate_prefix', 'gate_kv_parity', 'gate_asymmetric', 'gate_saturation', 'gate_soak', 'gate_agentic', 'GATES', 'run_gates', 'main', 'roofline']

if __name__ == "__main__":
    main()
