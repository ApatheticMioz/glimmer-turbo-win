#!/usr/bin/env python3
"""Fast, self-contained CPU-side benchmark & verification harness for a local
OpenAI-compatible llama-server (Muse Glimmer 1.5 30B by default).

The harness is intentionally stdlib-only (Python 3.12). It never launches or
reconfigures llama-server and never changes GPU clocks or power limits; the
optional nvidia-smi telemetry is read-only logging.

Modes:
  quick           ~90-120s high-ROI loop (short decode, 32K, code/JSON burst,
                  concurrency 1/2/4/8, shared-prefix 8-way swarm).
  full            quick + 131K + 512K needle + vision +#26873 text check +
                  asymmetric 131K/7-worker stress + sweep to --max-n + quality.
  asymmetric      only the 1x131K cold prefill + 7x 2K decode worker stress.
  vision          only the synthetic 1024x1024 chart OCR/VRAM/text-regression probe.
  concurrency     concurrent 2K/64-token sweep up to --max-n (supports 16/32/64).
  smoke-quality   6 multi-turn tool-call integrity checks + greedy hash fixture.
  856k            1M-class probe: calibrated 856,000-token needle recall (32 tokens)
                  + warm 64-token prose continuation reusing the 856K prefix.
  --compare B C   print a Markdown delta table for two result JSON files.

Short-budget discriminative probes (long-context needle recall, code_edit,
smoke-quality and vision) pass chat_template_kwargs
{"reasoning_effort": "none", "no_think": true} by default so the server's
reasoning template cannot consume the small max_tokens budget. Pass
--allow-think-quality to opt out. Speed benchmarks remain realistic standard
generation (short_decode/concurrency/shared_prefix/asymmetric).

Every cold prefill prompt carries a unique nonce prefix so server prefix caching
cannot contaminate cold measurements. Warm-TTFT turns reuse the exact same
prompt as a prefix and append a short follow-up. All content is deterministic
per --seed (except the run nonce) and generated from varied English/code banks.

Examples:
  python fast_roi_bench.py --mode quick --out quick.json --label baseline
  python fast_roi_bench.py --mode full --port 18020 --max-n 8 --out full.json
  python fast_roi_bench.py --compare baseline.json candidate.json
"""

from pathlib import Path
import sys

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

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

from _fast_roi.asymmetric import section_asymmetric_stress
from _fast_roi.cli import build_parser, _run_benchmark, main
from _fast_roi.client import normalize_base_url, parse_base_url, _http_request, get_health, _extract_vision_capability, get_props, check_server_pid, tokenize_count_best_effort, _req_failed, parse_chat_response, merge_request_extra, chat_completion, summarize_req
from _fast_roi.code_edit import extract_json_object, evaluate_code_edit
from _fast_roi.compare import _lookup_metric, _collect_compare_groups, _fmt_compare_val, _evaluate_compare_row, _report_tag, build_compare_markdown, run_compare
from _fast_roi.concurrency import _run_concurrent_batch, _summarize_concurrency, run_concurrency_sweep, section_shared_prefix_swarm, full_sweep_ns
from _fast_roi.core import SCRIPT_VERSION, SCHEMA_VERSION, NO_THINK_CHAT_TEMPLATE_KWARGS, now_iso, _finite_num, rnum, rint, clean_json, write_json_atomic, sha256_text, percentile, mean_or_none, _log
from _fast_roi.hardware import EXPECTED_POWER_LIMIT_W, HW_FIELDS, _parse_hw_value, read_hw_snapshot, skipped_hw_snapshot, hw_pair, HwTracker
from _fast_roi.long_context import _strip_needle_marker, _insert_needle_mid, _calibrate_long_prompt, _make_long_case, _section_long_case, section_856k_probe
from _fast_roi.prompts import _PROSE, _SENTENCE_TEMPLATES, _CODE_EXCERPT_TEMPLATES, _FN_VERBS, _FN_NOUNS, _TOPICS, rng_for, _unique_header, _make_sentence, _make_paragraph, _make_code_excerpt, _make_log_block, needle_marker_block, generate_document, make_prose_benchmark_prompt, _CODE_BUG_TEMPLATES, _FILLER_FUNCS, build_code_edit_case
from _fast_roi.quality import _fn_tool, _tool_call, _system_quality, build_quality_scenarios, _PLACEHOLDER_X_RE, _RAW_X_VALUE_RE, _find_placeholder_x, _normalize_tool_calls, _validate_schema_args, evaluate_tool_response, GREEDY_FIXTURE_PROMPT, GREEDY_FIXTURE_EXPECTED, section_quality_smoke
from _fast_roi.report import Recorder, _ensure_path, run_section, _make_initial_report
from _fast_roi.suites import section_short_decode, section_code_edit
from _fast_roi.vision import FONT_5X7, VISUAL_FACTS, VISION_PROMPT, _Canvas, _png_chunk, make_vision_png, vision_checks, _kp_text, section_vision_probe

__all__ = ['SCRIPT_VERSION', 'SCHEMA_VERSION', 'NO_THINK_CHAT_TEMPLATE_KWARGS', 'EXPECTED_POWER_LIMIT_W', 'HW_FIELDS', 'now_iso', '_finite_num', 'rnum', 'rint', 'clean_json', 'write_json_atomic', 'sha256_text', 'percentile', 'mean_or_none', '_log', '_parse_hw_value', 'read_hw_snapshot', 'skipped_hw_snapshot', 'hw_pair', 'HwTracker', 'normalize_base_url', 'parse_base_url', '_http_request', 'get_health', '_extract_vision_capability', 'get_props', 'check_server_pid', 'tokenize_count_best_effort', '_req_failed', 'parse_chat_response', 'merge_request_extra', 'chat_completion', 'summarize_req', '_PROSE', '_SENTENCE_TEMPLATES', '_CODE_EXCERPT_TEMPLATES', '_FN_VERBS', '_FN_NOUNS', '_TOPICS', 'rng_for', '_unique_header', '_make_sentence', '_make_paragraph', '_make_code_excerpt', '_make_log_block', 'needle_marker_block', 'generate_document', 'make_prose_benchmark_prompt', '_CODE_BUG_TEMPLATES', '_FILLER_FUNCS', 'build_code_edit_case', 'extract_json_object', 'evaluate_code_edit', 'FONT_5X7', 'VISUAL_FACTS', 'VISION_PROMPT', '_Canvas', '_png_chunk', 'make_vision_png', 'vision_checks', '_fn_tool', '_tool_call', '_system_quality', 'build_quality_scenarios', '_PLACEHOLDER_X_RE', '_RAW_X_VALUE_RE', '_find_placeholder_x', '_normalize_tool_calls', '_validate_schema_args', 'evaluate_tool_response', 'GREEDY_FIXTURE_PROMPT', 'GREEDY_FIXTURE_EXPECTED', 'Recorder', '_ensure_path', 'run_section', 'section_short_decode', '_strip_needle_marker', '_insert_needle_mid', '_calibrate_long_prompt', '_make_long_case', '_section_long_case', 'section_856k_probe', 'section_code_edit', '_run_concurrent_batch', '_summarize_concurrency', 'run_concurrency_sweep', 'section_shared_prefix_swarm', '_kp_text', 'section_vision_probe', 'section_asymmetric_stress', 'section_quality_smoke', '_lookup_metric', '_collect_compare_groups', '_fmt_compare_val', '_evaluate_compare_row', '_report_tag', 'build_compare_markdown', 'run_compare', 'full_sweep_ns', 'build_parser', '_make_initial_report', '_run_benchmark', 'main']

if __name__ == "__main__":
    sys.exit(main())
