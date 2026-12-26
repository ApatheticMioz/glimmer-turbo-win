"""Argument parsing, benchmark orchestration entry point and main()."""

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

from .asymmetric import section_asymmetric_stress
from .client import check_server_pid, get_health, get_props, normalize_base_url
from .compare import run_compare
from .concurrency import full_sweep_ns, run_concurrency_sweep, section_shared_prefix_swarm
from .core import _log, now_iso, rnum
from .long_context import _section_long_case, section_856k_probe
from .quality import section_quality_smoke
from .report import Recorder, _make_initial_report, run_section
from .suites import section_code_edit, section_short_decode
from .vision import section_vision_probe

def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Modes: quick | full | asymmetric | vision | concurrency | smoke-quality | 856k.\n"
        "Compare: --compare baseline.json candidate.json prints a Markdown delta table "
        "(exit 0 if no FAIL/MISSING, 1 otherwise).\n"
        "Discriminative short-budget probes pass chat_template_kwargs "
        "{\"reasoning_effort\":\"none\",\"no_think\":true} by default; "
        "--allow-think-quality opts out.\n"
        "The harness only performs read-only nvidia-smi telemetry; it never changes power limits."
    )
    ap = argparse.ArgumentParser(
        description="Fast stdlib-only CPU-side benchmark harness for an OpenAI-compatible llama-server.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode", choices=["quick", "full", "asymmetric", "vision", "concurrency", "smoke-quality", "856k"],
                    default="quick", help="benchmark mode (default: quick)")
    ap.add_argument("--url", default="http://127.0.0.1:18020",
                    help="base URL of llama-server (default: http://127.0.0.1:18020)")
    ap.add_argument("--port", type=int, default=None,
                    help="convenience override: use http://127.0.0.1:<port> instead of --url")
    ap.add_argument("--out", default=None,
                    help="output JSON path (benchmark) or optional Markdown save path (--compare)")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b", help="model name sent in requests")
    ap.add_argument("--label", default="", help="tag stored in JSON meta.label and compare title")
    ap.add_argument("--max-n", type=int, default=8,
                    help="max concurrency for full/concurrency sweeps (default 8; supports 16, 32, 64)")
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="per-request/socket timeout seconds (default 1800)")
    ap.add_argument("--seed", type=int, default=20261222, help="PRNG seed for deterministic prompt generation")
    ap.add_argument("--nonce", default=None,
                    help="run nonce prefix (default: timestamp + random hex; unique cold-cache key)")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), default=None,
                    help="compare two benchmark JSON files and print a Markdown delta table")
    ap.add_argument("--no-telemetry", action="store_true",
                    help="disable nvidia-smi snapshots (CPU-only self-tests only; never for real benchmarks)")
    ap.add_argument("--request-extra-json", default=None,
                    help="extra JSON object merged into every /v1/chat/completions payload")
    ap.add_argument("--server-pid", type=int, default=None,
                    help="optional server PID to verify liveness during preflight (read-only check)")
    ap.add_argument("--check-vision-ready", action="store_true",
                    help="preflight GET /props and fail fast unless modalities.vision is true")
    no_think_group = ap.add_mutually_exclusive_group()
    no_think_group.add_argument(
        "--no-think-quality", dest="no_think_quality", action="store_true", default=True,
        help="inject chat_template_kwargs reasoning_effort=none/no_think=true on short-budget "
             "discriminative probes (default: enabled)",
    )
    no_think_group.add_argument(
        "--allow-think-quality", dest="no_think_quality", action="store_false",
        help="opt out of automatic no_think on quality/needle/code_edit/vision probes",
    )
    return ap

def _run_benchmark(args: argparse.Namespace) -> int:
    base_url = normalize_base_url(f"http://127.0.0.1:{args.port}" if args.port is not None else args.url)
    args._base_url = base_url
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else Path.cwd() / f"fast_roi_bench_{args.mode}_{ts}.json"
    if out_path.exists() and out_path.is_dir():
        print(f"error: --out is a directory: {out_path}", file=sys.stderr)
        return 2
    run_nonce = args.nonce or f"{ts}-{secrets.token_hex(4)}"
    report = _make_initial_report(args, base_url, run_nonce)
    rec = Recorder(out_path, report, telemetry_enabled=not args.no_telemetry)
    run_t0 = time.perf_counter()
    rec.save()

    # Preflight health probe: fast-fail only when no HTTP response is possible.
    health = get_health(base_url, timeout=min(15.0, max(1.0, args.timeout)))
    report["preflight"]["health"] = health
    report["preflight"]["mode"] = args.mode
    pid_check = check_server_pid(args.server_pid)
    if pid_check is not None:
        report["preflight"]["server_pid"] = pid_check
    if health["ok"]:
        props = get_props(base_url, timeout=min(15.0, max(1.0, args.timeout)))
    else:
        props = {
            "ok": False,
            "http_status": None,
            "wall_ms": 0.0,
            "error": "skipped: health unreachable",
            "modalities": {},
            "modalities_vision": None,
            "vision_ready": None,
            "hardware_info": {"modalities": {}},
            "raw_keys": [],
            "body_head": "",
        }
    report["preflight"]["props"] = props
    report["preflight"]["hardware_info"] = props.get("hardware_info") or {"modalities": {}}
    report["preflight"]["vision_ready"] = props.get("vision_ready")
    report["preflight"]["modalities"] = props.get("modalities") or {}
    report["preflight"]["modalities_vision"] = props.get("modalities_vision")
    rec.save()

    preflight_error: str | None = None
    if not health["ok"]:
        parts: list[str] = []
        if health.get("error"):
            parts.append(str(health["error"]))
        if health.get("refused"):
            parts.append("connection refused")
        if health.get("dropped"):
            parts.append("connection dropped before response")
        if pid_check is not None:
            if pid_check.get("alive") is False:
                parts.append(
                    f"server PID {pid_check['pid']} is not running "
                    "(startup crash before listening?)"
                )
            elif pid_check.get("alive") is True:
                parts.append(f"server PID {pid_check['pid']} is alive but not serving HTTP")
            elif pid_check.get("error"):
                parts.append(f"PID check: {pid_check['error']}")
        preflight_error = "health check unreachable: " + "; ".join(parts)
    elif pid_check is not None and pid_check.get("alive") is False:
        preflight_error = (
            f"server PID {pid_check['pid']} is not running "
            "(health response may come from another process)"
        )
    elif args.check_vision_ready and props.get("vision_ready") is not True:
        preflight_error = (
            "vision not ready: /props modalities.vision="
            f"{props.get('modalities_vision')} (HTTP {props.get('http_status')})"
        )
    elif args.mode in ("full", "vision") and props.get("vision_ready") is False:
        preflight_error = (
            "vision not ready: /props reports modalities.vision=false "
            f"(missing mmproj?); refusing to run {args.mode}"
        )
    if preflight_error:
        rec.note_error("preflight", preflight_error)
        report["status"] = "error"
        report["meta"]["finished_at"] = now_iso()
        report["meta"]["wall_s"] = rnum(time.perf_counter() - run_t0, 3)
        rec.save()
        print(f"[preflight] {preflight_error}", flush=True)
        print(f"wrote {out_path}", flush=True)
        return 1
    _log(
        f"[preflight] {base_url} health={health.get('http_status')} "
        f"vision_ready={props.get('vision_ready')} nonce={run_nonce}"
    )

    interrupted = False
    try:
        if args.mode == "quick":
            run_section(rec, ("short_decode",),
                        lambda r, b: section_short_decode(r, base_url, args, run_nonce))
            run_section(rec, ("long_32k",),
                        _section_long_case(args, run_nonce, 32768, "32k", 96, False))
            run_section(rec, ("code_edit",),
                        lambda r, b: section_code_edit(r, base_url, args, run_nonce))
            run_concurrency_sweep(rec, args, run_nonce, [1, 2, 4, 8])
            run_section(rec, ("shared_prefix_swarm",),
                        lambda r, b: section_shared_prefix_swarm(r, args, run_nonce))
        elif args.mode == "full":
            run_section(rec, ("short_decode",),
                        lambda r, b: section_short_decode(r, base_url, args, run_nonce))
            run_section(rec, ("long_32k",),
                        _section_long_case(args, run_nonce, 32768, "32k", 96, False))
            run_section(rec, ("code_edit",),
                        lambda r, b: section_code_edit(r, base_url, args, run_nonce))
            run_concurrency_sweep(
                rec, args, run_nonce, sorted(set([1, 2, 4, 8] + full_sweep_ns(args.max_n)))
            )
            run_section(rec, ("shared_prefix_swarm",),
                        lambda r, b: section_shared_prefix_swarm(r, args, run_nonce))
            run_section(rec, ("long_131k",),
                        _section_long_case(args, run_nonce, 131072, "131k", 64, False))
            run_section(rec, ("long_512k",),
                        _section_long_case(args, run_nonce, 524288, "512k", 48, True))
            run_section(rec, ("vision",),
                        lambda r, b: section_vision_probe(r, args, run_nonce, b))
            run_section(rec, ("asymmetric",),
                        lambda r, b: section_asymmetric_stress(r, args, run_nonce))
            run_section(rec, ("quality",),
                        lambda r, b: section_quality_smoke(r, args, run_nonce))
        elif args.mode == "asymmetric":
            run_section(rec, ("asymmetric",),
                        lambda r, b: section_asymmetric_stress(r, args, run_nonce))
        elif args.mode == "vision":
            run_section(rec, ("vision",),
                        lambda r, b: section_vision_probe(r, args, run_nonce, b))
        elif args.mode == "concurrency":
            run_concurrency_sweep(rec, args, run_nonce, full_sweep_ns(args.max_n))
        elif args.mode == "smoke-quality":
            run_section(rec, ("quality",),
                        lambda r, b: section_quality_smoke(r, args, run_nonce))
        elif args.mode == "856k":
            run_section(rec, ("long_856k",),
                        lambda r, b: section_856k_probe(r, args, run_nonce, b))
        else:  # pragma: no cover
            raise ValueError(f"unknown mode: {args.mode}")
    except KeyboardInterrupt:
        interrupted = True
        rec.note_error("run", "KeyboardInterrupt")
        _log("[run] interrupted; partial JSON saved")
    except Exception as exc:
        rec.note_error("run", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}")
        _log(f"[run] fatal error: {type(exc).__name__}: {exc}")
    finally:
        wall_s = time.perf_counter() - run_t0
        report["meta"]["finished_at"] = now_iso()
        report["meta"]["wall_s"] = rnum(wall_s, 3)
        if interrupted:
            report["status"] = "interrupted"
        elif rec.errors:
            report["status"] = "partial" if report["sections"] else "error"
        else:
            report["status"] = "ok"
        rec.save()
        _log(f"[run] status={report['status']} wall={wall_s:.2f}s errors={len(rec.errors)} out={out_path}")
    if interrupted:
        return 130
    return 0 if report["status"] == "ok" else 1

def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare:
        return run_compare(args)
    if args.max_n < 1:
        ap.error("--max-n must be >= 1")
    if args.timeout <= 0:
        ap.error("--timeout must be > 0")
    args.extra = None
    if args.request_extra_json:
        try:
            extra = json.loads(args.request_extra_json)
        except Exception as exc:
            ap.error(f"--request-extra-json is not valid JSON: {exc}")
        if not isinstance(extra, dict):
            ap.error("--request-extra-json must decode to a JSON object")
        args.extra = extra
    return _run_benchmark(args)

if __name__ == "__main__":
    sys.exit(main())
