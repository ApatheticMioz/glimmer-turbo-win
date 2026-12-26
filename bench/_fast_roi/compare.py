"""Baseline-versus-candidate Markdown comparison."""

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

# ============================================================================
# Compare utility
# ============================================================================

def _lookup_metric(report: dict[str, Any], key: str) -> Any:
    metrics = report.get("metrics")
    if isinstance(metrics, dict) and key in metrics:
        return metrics[key]
    # Fallback: traverse nested sections/report by dot path.
    cur: Any = report
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur

def _collect_compare_groups(base: dict[str, Any], cand: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []

    def val(r: dict[str, Any], key: str) -> Any:
        v = _lookup_metric(r, key)
        if isinstance(v, bool):
            return 1 if v else 0
        if isinstance(v, (int, float)):
            return float(v) if math.isfinite(float(v)) else None
        return v

    def present(r: dict[str, Any], key: str) -> bool:
        return val(r, key) is not None

    def make_group(name: str) -> dict[str, Any] | None:
        return {"group": name, "rows": []}

    def add_row(g: dict[str, Any] | None, label: str, key: str, kind: str) -> None:
        if g is None:
            return
        if not (present(base, key) or present(cand, key)):
            return
        g["rows"].append({"label": label, "key": key, "kind": kind})

    g = make_group("Hardware / VRAM")
    add_row(g, "Peak VRAM used (MiB)", "hw.peak_vram_used_mib", "mib")
    add_row(g, "Min VRAM free (MiB)", "hw.min_vram_free_mib", "higher")
    add_row(g, "Max power draw (W)", "hw.max_power_draw_w", "info")
    add_row(g, "Max temperature (C)", "hw.max_temp_c", "info")
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Short decode (512 prompt / 96 tokens)")
    for label, key, kind in [
        ("Cold decode tok/s", "short_decode.cold.decode_tps", "higher"),
        ("Cold prefill tok/s", "short_decode.cold.prefill_tps", "higher"),
        ("Cold step ms", "short_decode.cold.step_ms", "lower"),
        ("Cold draft acceptance", "short_decode.cold.draft_accept_pct", "pp"),
        ("Warm repeat decode tok/s", "short_decode.warm_repeat.decode_tps", "higher"),
        ("Decode retention (warm/cold)", "short_decode.decode_retention", "higher"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    for key_suffix, title in [("32k", "32K single-stream"), ("131k", "131K single-stream"), ("512k", "512K single-stream")]:
        g = make_group(title)
        p = f"long_{key_suffix}"
        for label, key, kind in [
            ("Cold prefill tok/s", f"{p}.cold.prefill_tps", "higher"),
            ("Cold prefill ms", f"{p}.cold.prompt_ms", "lower"),
            ("Cold decode tok/s", f"{p}.cold.decode_tps", "higher"),
            ("Decode step ms", f"{p}.cold.step_ms", "lower"),
            ("Draft acceptance", f"{p}.cold.draft_accept_pct", "pp"),
            ("Warm TTFT ms", f"{p}.warm.ttft_ms", "lower"),
            ("Warm cache reuse (%)", f"{p}.warm.cache_hit_pct", "higher"),
        ]:
            add_row(g, label, key, kind)
        if key_suffix == "512k":
            add_row(g, "Needle recall", f"{p}.needle_recalled", "bool")
        if g and g["rows"]:
            groups.append(g)

    g = make_group("856K single-stream (1M-class needle + prose)")
    for label, key, kind in [
        ("Cold prefill tok/s", "long_856k.cold.prefill_tps", "higher"),
        ("Cold prefill ms", "long_856k.cold.prompt_ms", "lower"),
        ("Needle recall", "long_856k.needle_recalled", "bool"),
        ("Needle exact match", "long_856k.needle_exact_match", "bool"),
        ("Warm decode tok/s", "long_856k.warm.decode_tps", "higher"),
        ("Warm decode step ms", "long_856k.warm.step_ms", "lower"),
        ("Warm draft acceptance", "long_856k.warm.draft_accept_pct", "pp"),
        ("Warm TTFT ms", "long_856k.warm.ttft_ms", "lower"),
        ("Warm cache reuse (%)", "long_856k.warm.cache_hit_pct", "higher"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Code edit / structured-diff burst")
    for label, key, kind in [
        ("Cold prefill tok/s", "code_edit.prefill_tps", "higher"),
        ("Decode tok/s", "code_edit.decode_tps", "higher"),
        ("Step ms", "code_edit.step_ms", "lower"),
        ("Draft acceptance", "code_edit.draft_accept_pct", "pp"),
        ("JSON object valid", "code_edit.json_ok", "bool"),
        ("Exact line + fix semantic", "code_edit.semantic_ok", "bool"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    # Concurrency rows for every N present in the baseline JSON, numeric order.
    base_ns: set[int] = set()
    for key in (base.get("metrics") or {}):
        m = re.match(r"^concurrency\.n(\d+)\.", key)
        if m:
            base_ns.add(int(m.group(1)))
    g = make_group("Concurrency sweep (2K prompt / 64 tokens)")
    for n in sorted(base_ns):
        p = f"concurrency.n{n}"
        add_row(g, f"N={n} aggregate decode tok/s", f"{p}.aggregate_decode_tps", "higher")
        add_row(g, f"N={n} TTFT p50 ms", f"{p}.ttft_p50_ms", "lower")
        add_row(g, f"N={n} TTFT p99 ms", f"{p}.ttft_p99_ms", "lower")
        add_row(g, f"N={n} TPOT p50 ms", f"{p}.tpot_p50_ms", "lower")
        add_row(g, f"N={n} TPOT p99 ms", f"{p}.tpot_p99_ms", "lower")
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Shared-prefix swarm (N=8, 16K shared prefix)")
    for label, key, kind in [
        ("Aggregate decode tok/s", "shared_prefix_swarm.aggregate_decode_tps", "higher"),
        ("Aggregate prompt tok/s", "shared_prefix_swarm.aggregate_prompt_tps", "higher"),
        ("TTFT p50 ms", "shared_prefix_swarm.ttft_p50_ms", "lower"),
        ("TTFT p99 ms", "shared_prefix_swarm.ttft_p99_ms", "lower"),
        ("TPOT p99 ms", "shared_prefix_swarm.tpot_p99_ms", "lower"),
        ("Min worker decode tok/s", "shared_prefix_swarm.worker_decode_tps_min", "higher"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Vision probe (#26873 text check)")
    for label, key, kind in [
        ("Image wall ms", "vision.wall_ms", "lower"),
        ("Image prompt_ms", "vision.prompt_ms", "lower"),
        ("Post-image VRAM delta MiB", "vision.vram_post_delta_mib", "mib"),
        ("4K text prefill pre tok/s", "vision.text_4k_prefill_tps_pre", "higher"),
        ("4K text prefill post tok/s", "vision.text_4k_prefill_tps_post", "higher"),
        ("4K text pre/post ratio", "vision.text_4k_ratio", "higher"),
        ("Vision checks passed %", "vision.checks_passed_pct", "higher"),
        ("All vision checks", "vision.all_checks_ok", "bool"),
        ("#26873 suspect", "vision.issue_26873_suspect", "zero"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Asymmetric stress (1x131K + 7x2K decode x3)")
    for label, key, kind in [
        ("Worker TPOT p50 ms", "asymmetric.worker_tpot_p50_ms", "lower"),
        ("Worker TPOT p99 ms", "asymmetric.worker_tpot_p99_ms", "lower"),
        ("Worker TPOT max ms", "asymmetric.worker_tpot_max_ms", "lower"),
        ("Min worker decode tok/s", "asymmetric.min_worker_tps", "higher"),
        ("Heavy prefill tok/s", "asymmetric.heavy_prefill_tps", "higher"),
        ("Heavy wall ms", "asymmetric.heavy_wall_ms", "lower"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)

    g = make_group("Quality & tool-call smoke")
    for label, key, kind in [
        ("Tool calls valid %", "quality.tool_calls_valid_pct", "higher"),
        ("Tool JSON+schema valid %", "quality.tool_json_schema_valid_pct", "higher"),
        ("Placeholder 'x' count", "quality.placeholder_x_count", "zero"),
        ("All tool scenarios ok", "quality.all_tools_ok", "bool"),
        ("Greedy answer ok", "quality.greedy_answer_ok", "bool"),
        ("Greedy repeat stable", "quality.greedy_repeat_stable", "bool"),
        ("Greedy fixture hash", "quality.greedy_hash", "hash"),
    ]:
        add_row(g, label, key, kind)
    if g and g["rows"]:
        groups.append(g)
    return groups

def _fmt_compare_val(v: Any, kind: str) -> str:
    if v is None:
        return "n/a"
    if kind in ("bool", "zero") and isinstance(v, (int, float)):
        return str(int(round(v)))
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        f = float(v)
        if abs(f) >= 1000:
            return f"{f:,.1f}"
        if abs(f) >= 100:
            return f"{f:,.2f}"
        return f"{f:.2f}"
    return str(v)

def _evaluate_compare_row(b: Any, c: Any, kind: str) -> dict[str, Any]:
    """Return formatted delta / ratio / flag plus machine status."""
    out: dict[str, Any] = {
        "base_disp": "n/a", "cand_disp": "n/a", "delta_disp": "n/a",
        "pct_disp": "n/a", "ratio_disp": "n/a", "flag": "MISSING", "status": "fail",
    }
    if kind == "info":
        out["base_disp"] = _fmt_compare_val(b, kind)
        out["cand_disp"] = _fmt_compare_val(c, kind)
        out["flag"] = "INFO"
        out["status"] = "info"
        if isinstance(b, (int, float)) and isinstance(c, (int, float)):
            d = float(c) - float(b)
            out["delta_disp"] = f"{d:+.2f}"
            if b != 0:
                out["pct_disp"] = f"{(d / abs(float(b)) * 100):+.1f}%"
                out["ratio_disp"] = f"{(float(c) / float(b)):.2f}x"
        return out

    if kind == "hash":
        out["base_disp"] = str(b)[:16] if b is not None else "n/a"
        out["cand_disp"] = str(c)[:16] if c is not None else "n/a"
        if b is None and c is None:
            out["flag"] = "MISSING"
            out["status"] = "fail"
        elif c is None:
            out["flag"] = "MISSING"
            out["status"] = "fail"
        elif str(b) == str(c):
            out["delta_disp"] = "same"
            out["flag"] = "PASS"
            out["status"] = "pass"
        else:
            out["delta_disp"] = "changed"
            out["flag"] = "FAIL"
            out["status"] = "fail"
        return out

    if b is None:
        if c is None:
            return out
        out["cand_disp"] = _fmt_compare_val(c, kind)
        out["flag"] = "MISSING"
        out["status"] = "fail"
        return out
    out["base_disp"] = _fmt_compare_val(b, kind)
    if c is None:
        out["flag"] = "MISSING"
        out["status"] = "fail"
        return out
    out["cand_disp"] = _fmt_compare_val(c, kind)

    if kind == "bool":
        bi, ci = int(round(float(b))), int(round(float(c)))
        out["delta_disp"] = f"{bi} -> {ci}"
        if ci >= bi:
            out["flag"], out["status"] = "PASS", "pass"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
        return out

    bf, cf = float(b), float(c)
    d = cf - bf
    pct = (d / abs(bf) * 100.0) if bf != 0 else None
    ratio = (cf / bf) if bf != 0 else None
    if pct is not None:
        out["pct_disp"] = f"{pct:+.1f}%"
    if ratio is not None:
        out["ratio_disp"] = f"{ratio:.2f}x"

    if kind == "pp":
        out["delta_disp"] = f"{d:+.2f} pp"
        if d >= -1.0:
            out["flag"], out["status"] = "PASS", "pass"
        elif d >= -3.0:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    elif kind == "mib":
        out["delta_disp"] = f"{d:+.1f} MiB"
        if d <= 128.0:
            out["flag"], out["status"] = "PASS", "pass"
        elif d <= 512.0:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    elif kind == "zero":
        out["delta_disp"] = f"{d:+.0f}"
        if cf == 0:
            out["flag"], out["status"] = "PASS", "pass"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    elif kind == "lower":
        out["delta_disp"] = f"{d:+.2f}" if abs(d) < 100 else f"{d:+,.1f}"
        if bf == 0:
            ok = cf <= 0
            out["flag"], out["status"] = ("PASS", "pass") if ok else ("FAIL", "fail")
        elif ratio is not None and ratio <= 1.02:
            out["flag"], out["status"] = "PASS", "pass"
        elif ratio is not None and ratio <= 1.05:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    else:  # higher is better
        out["delta_disp"] = f"{d:+.2f}" if abs(d) < 100 else f"{d:+,.1f}"
        if bf == 0:
            ok = cf >= 0
            out["flag"], out["status"] = ("PASS", "pass") if ok else ("FAIL", "fail")
        elif ratio is not None and ratio >= 0.98:
            out["flag"], out["status"] = "PASS", "pass"
        elif ratio is not None and ratio >= 0.95:
            out["flag"], out["status"] = "WARN", "warn"
        else:
            out["flag"], out["status"] = "FAIL", "fail"
    return out

def _report_tag(report: dict[str, Any], path: str | Path) -> str:
    meta = report.get("meta") if isinstance(report.get("meta"), dict) else {}
    label = str(meta.get("label") or "").strip()
    mode = str(meta.get("mode") or "unknown")
    name = Path(path).stem
    if label:
        return f"{label} [{mode}]"
    return f"{name} [{mode}]"

def build_compare_markdown(base: dict[str, Any], cand: dict[str, Any], base_name: str, cand_name: str) -> tuple[str, int]:
    groups = _collect_compare_groups(base, cand)
    counts = {"pass": 0, "warn": 0, "fail": 0, "missing": 0, "info": 0}
    lines: list[str] = []
    lines.append(f"# Benchmark Delta: {_report_tag(base, base_name)} -> {_report_tag(cand, cand_name)}")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta | Delta% | Ratio | Flag |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|")
    for g in groups:
        lines.append(f"| **{g['group']}** | | | | | | |")
        for row in g["rows"]:
            b = _lookup_metric(base, row["key"])
            c = _lookup_metric(cand, row["key"])
            if isinstance(b, bool):
                b = 1 if b else 0
            if isinstance(c, bool):
                c = 1 if c else 0
            if isinstance(b, (int, float)) and not math.isfinite(float(b)):
                b = None
            if isinstance(c, (int, float)) and not math.isfinite(float(c)):
                c = None
            ev = _evaluate_compare_row(b, c, row["kind"])
            st = ev["status"]
            if ev["flag"] == "MISSING":
                counts["missing"] += 1
            elif st in counts:
                counts[st] += 1
            elif st == "fail":
                counts["fail"] += 1
            lines.append(
                f"| {row['label']} | {ev['base_disp']} | {ev['cand_disp']} | {ev['delta_disp']} | "
                f"{ev['pct_disp']} | {ev['ratio_disp']} | {ev['flag']} |"
            )
    if not groups:
        lines.append("| _No comparable metrics found_ | | | | | | FAIL |")
        counts["fail"] += 1
    overall_fail = counts["fail"] > 0 or counts["missing"] > 0
    overall = "FAIL" if overall_fail else ("WARN" if counts["warn"] > 0 else "PASS")
    lines.append("")
    lines.append(
        f"**Overall: {overall}** - PASS={counts['pass']} WARN={counts['warn']} "
        f"FAIL={counts['fail']} MISSING={counts['missing']} INFO={counts['info']}"
    )
    lines.append("")
    lines.append(
        "Flags: higher-is-better PASS >=0.98x, WARN 0.95-0.98x, FAIL <0.95x; "
        "lower-is-better PASS <=1.02x, WARN 1.02-1.05x, FAIL >1.05x. "
        "Acceptance uses percentage-point delta: PASS >=-1.0 pp, WARN >=-3.0 pp, FAIL <-3.0 pp. "
        "VRAM rows use MiB delta: PASS <=+128 MiB, WARN <=+512 MiB, FAIL >+512 MiB. "
        "MISSING counts as failure."
    )
    return "\n".join(lines) + "\n", (1 if overall_fail else 0)

def run_compare(args: argparse.Namespace) -> int:
    b_path, c_path = args.compare
    try:
        base = json.loads(Path(b_path).read_text(encoding="utf-8"))
        cand = json.loads(Path(c_path).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"compare error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(base, dict) or not isinstance(cand, dict):
        print("compare error: both JSON files must contain top-level objects", file=sys.stderr)
        return 2
    table, code = build_compare_markdown(base, cand, b_path, c_path)
    print(table, end="")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
    return code
