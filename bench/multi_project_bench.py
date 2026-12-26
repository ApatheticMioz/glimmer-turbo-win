#!/usr/bin/env python3
r"""Realistic Non-Toy Multi-Project Analyst Concurrency Benchmark.

Simulates N concurrent analysts (e.g. N=16, N=20, N=64) working on DISTINCT,
UNSHARED real code/documentation projects sourced from actual files in the local workspace
(zero repetitive "quick brown fox" filler and zero cross-worker prefix-cache hits),
using Muse Glimmer 1.5's official recommended sampling defaults:
  temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, reasoning_effort="xhigh"

Separately measures:
  - Total wall-clock throughput (prefill + decode)
  - Steady-state decode window where all/peak active streams overlap
  - Client-side TTFT (p50/p95/p99/max including queue wait), TPOT (p50/p95)
  - Natural completion rate (`finish_reason == "stop"`), output coherence
    (non-empty content + n-gram degeneration check), and cross-project isolation
  - Peak/after GPU VRAM, host RSS/WS, Windows WDDM Dedicated/Shared/Committed
    telemetry, and roofline.py physical-vs-baseline analysis

For `reasoning_effort=xhigh`, pass `--max-tokens 8192` (default): 1024-4096
budgets are spent inside reasoning and yield 0 natural stops / empty content.
`passed` requires natural stops (`--min-natural-stop-pct`, default 0.9),
non-empty visible content, own project tag, and zero cross-project leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import production_gate as pg  # noqa: E402
import roofline  # noqa: E402

def _find_repo_root() -> Path:
    env = os.environ.get("GLIMMER_BENCH_REPO_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents[1:]]:
        if (parent / "engines" / "glimmer-forge").exists() or (parent / "scripts" / "bench").exists():
            return parent
        if (parent / "research" / "repos" / "glimmer-turbo-win-clean").exists():
            return parent
    return here.parent.parent


REPO_ROOT = _find_repo_root()

TASKS = [
    "Audit the code/docs above for concurrency races, memory-lifetime hazards, or resource leaks. Cite specific symbols/lines and propose concrete fixes.",
    "Review error handling, boundary checks, and protocol/API invariants across these files. Highlight silent truncation or failure modes with exact fixes.",
    "Analyze performance bottlenecks, synchronization stalls, and memory/cache traffic in these modules. Provide prioritized engineering optimizations.",
    "Verify correctness of parsing, edge-case inputs, and state transitions in this module set. List concrete test cases to add.",
    "Trace configuration propagation, default parameter alignment, and cross-platform portability risks across these files.",
]


def load_real_project_files() -> list[tuple[str, str]]:
    """Load diverse real source/doc files from d:\\LLM (never synthetic filler)."""
    search_dirs = [
        REPO_ROOT / "engines" / "glimmer-forge" / "src",
        REPO_ROOT / "engines" / "glimmer-forge" / "cuda",
        REPO_ROOT / "research" / "repos" / "glimmer-turbo-win-clean",
        REPO_ROOT / "scripts" / "bench",
        REPO_ROOT / "scripts" / "opencode",
    ]
    exts = {".rs", ".cu", ".cuh", ".py", ".ps1", ".sh", ".md", ".json", ".toml", ".yml"}
    files: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            sp = str(p)
            if any(x in sp for x in ("eval_cache", "target\\", ".git\\", "__pycache__", "node_modules")):
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if 400 <= len(txt) <= 120_000:
                rel = str(p.relative_to(REPO_ROOT))
                files.append((rel, txt))
    if not files:
        raise RuntimeError(f"No real project files found under {REPO_ROOT}")
    return files


def make_distinct_real_project_prompt(
    worker_idx: int,
    target_tokens: int,
    project_tag: str,
    nonce: str,
    corpus_files: list[tuple[str, str]],
) -> str:
    """Assemble a unique unshared real-code project prompt from distinct files."""
    # Dense Rust/CUDA/Python source code averages ~2.8 chars/token (not 3.8-4.0 prose)
    target_chars = max(1200, int(target_tokens * 2.8))
    n_files = len(corpus_files)
    # Stride coprime-ish across workers so each analyst sees a distinct file sequence & starting slice
    step = 7 if n_files > 14 else 1
    cursor = (worker_idx * 13) % n_files
    parts: list[str] = [
        f"Project ID: {project_tag} (Session {nonce})\n"
        f"Instructions: Begin your final visible answer (after thinking) with `{project_tag}`, "
        f"then provide a concrete engineering review grounded strictly in the files below (~300-500 words).\n"
    ]
    cur_chars = len(parts[0])
    used = 0
    while cur_chars < target_chars and used < n_files * 2:
        rel, txt = corpus_files[cursor % n_files]
        rem = target_chars - cur_chars
        # Unique slice offset per worker if we ever wrap around a huge file
        slice_off = ((worker_idx * 257 + used * 97) % max(1, len(txt) // 3)) if len(txt) > rem + 600 else 0
        chunk = txt[slice_off:slice_off + min(len(txt) - slice_off, rem)]
        block = f"\n--- FILE: {rel} (worker={worker_idx}, part={used}) ---\n{chunk}\n"
        parts.append(block)
        cur_chars += len(block)
        cursor += step
        used += 1

    task = TASKS[worker_idx % len(TASKS)]
    parts.append(f"\n=== REVIEW TASK FOR {project_tag} ===\n{task}\n")
    return "".join(parts)


def find_degeneration_loop(text: str) -> list[str] | None:
    """Detect genuine repetitive 8-word n-gram degeneration loops (avoiding false positives across distinct paragraphs)."""
    words = text.split()
    if len(words) < 64:
        return None
    positions: dict[tuple[str, ...], list[int]] = {}
    for i in range(len(words) - 8):
        ng = tuple(words[i:i + 8])
        pts = positions.setdefault(ng, [])
        pts.append(i)
        # Tight periodic/consecutive loop: >= 4 occurrences within 48 words of the previous occurrence
        if len(pts) >= 4:
            recent = pts[-4:]
            if all((recent[k] - recent[k - 1]) <= 48 for k in range(1, len(recent))):
                return list(ng)
        if len(pts) >= 12:
            return list(ng)
    return None


def has_degeneration_loop(text: str) -> bool:
    return find_degeneration_loop(text) is not None


def post_sse_timed(base_url: str, payload: dict[str, Any], timeout: float = 3600.0, prompt_text: str = "") -> dict[str, Any]:
    """Stream SSE response and record per-chunk timestamps for true steady-state overlap calculation."""
    import urllib.request

    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_submit = time.perf_counter()
    t_first_tok = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    done_seen = False
    finish_reason = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    parse_errors: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = r.status
        ctype = r.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype.lower():
            return {
                "sse_valid": False,
                "error": f"Non-SSE Content-Type {ctype!r}",
                "t_submit": t_submit,
                "t_end": time.perf_counter(),
            }
        for raw_line in r:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done_seen = True
                break
            try:
                obj = json.loads(data)
            except Exception as e:
                parse_errors.append(str(e))
                continue
            if isinstance(obj.get("error"), dict):
                parse_errors.append(f"server error: {obj['error'].get('message') or obj['error']}")
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c_txt or r_txt:
                    now = time.perf_counter()
                    if t_first_tok is None:
                        t_first_tok = now
                    chunk_times.append(now)
                    if c_txt:
                        content_parts.append(str(c_txt))
                    if r_txt:
                        reasoning_parts.append(str(r_txt))

    t_end = time.perf_counter()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    raw_ct = usage.get("completion_tokens")
    ct = int(raw_ct) if raw_ct is not None else 0
    ttft_ms = ((t_first_tok or t_end) - t_submit) * 1000.0
    decode_s = (t_end - t_first_tok) if (t_first_tok is not None and t_end > t_first_tok) else (t_end - t_submit)
    tpot_ms = (decode_s * 1000.0 / max(1, ct - 1)) if ct > 1 else None
    client_tps = ((ct - 1) / decode_s) if (ct > 1 and decode_s > 0) else None
    leaks = pg.CONTROL_LEAK_RE.findall(content + "\n" + reasoning)
    # Only exempt sequences verbatim present in the prompt corpus (no blanket prefix exemption).
    hard_leaks = [x for x in leaks if x not in prompt_text]
    sse_valid = (
        status == 200
        and done_seen
        and not parse_errors
        and finish_reason is not None
        and raw_ct is not None
        and not hard_leaks
    )
    err_parts = list(parse_errors)
    if hard_leaks:
        err_parts.append(f"control_leak={hard_leaks}")
    if status != 200:
        err_parts.append(f"http_status={status}")
    if not done_seen:
        err_parts.append("missing [DONE] sentinel")
    if finish_reason is None:
        err_parts.append("missing finish_reason")
    if raw_ct is None:
        err_parts.append("missing usage.completion_tokens")

    return {
        "sse_valid": sse_valid,
        "error": "; ".join(err_parts) if err_parts else None,
        "t_submit": t_submit,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "wall_s": round(t_end - t_submit, 4),
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "client_decode_tps": round(client_tps, 2) if client_tps is not None else None,
        "chunk_times": chunk_times,
        "usage": usage,
        "timings": timings,
        "finish_reason": finish_reason,
        "content": content,
        "reasoning": reasoning,
        "control_leaks": leaks,
    }


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(s[idx], 2)


def run_workload(
    base_url: str,
    model: str,
    n_analysts: int,
    prompt_sizes: list[int],
    max_tokens: int,
    reasoning_effort: str,
    engine_pid: int | None,
    engine: str,
    kv_ctx: int,
    slots: int,
    model_profile: str,
    gguf_path: str | None,
    kv_global: str = "q4_1",
    kv_swa: str = "q8_0",
    include_draft: bool = True,
    min_natural_stop_pct: float = 0.9,
) -> dict[str, Any]:
    corpus_files = load_real_project_files()
    nonce = hashlib.sha256(f"mp-{n_analysts}-{time.time()}".encode()).hexdigest()[:8]
    tags = [f"PROJ-{nonce}-{i:04d}" for i in range(n_analysts)]
    prompts = [
        make_distinct_real_project_prompt(i, prompt_sizes[i % len(prompt_sizes)], tags[i], nonce, corpus_files)
        for i in range(n_analysts)
    ]

    vram_before = pg.sample_gpu_vram_mib()
    rss_before = pg.sample_host_rss_mib(engine_pid)
    wddm_before = pg.sample_wddm_memory_mib(engine_pid)
    peak_vram = [vram_before["vram_used_mib"] if vram_before else 0.0]
    peak_power = [vram_before["power_draw_w"] if vram_before else 0.0]
    gpu_utils: list[float] = []
    stop_mon = threading.Event()

    def mon() -> None:
        while not stop_mon.is_set():
            v = pg.sample_gpu_vram_mib()
            if v:
                peak_vram[0] = max(peak_vram[0], v["vram_used_mib"])
                peak_power[0] = max(peak_power[0], v["power_draw_w"])
                gpu_utils.append(v["gpu_util_pct"])
            stop_mon.wait(0.5)

    barrier = threading.Barrier(n_analysts)
    out: list[dict[str, Any] | None] = [None] * n_analysts

    def work(idx: int) -> None:
        try:
            barrier.wait(timeout=60.0)
            out[idx] = post_sse_timed(
                base_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompts[idx]}],
                    "max_tokens": max_tokens,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                    "min_p": 0.0,
                    "seed": 1000 + idx,
                    "reasoning_effort": reasoning_effort,
                },
                timeout=3600.0,
                prompt_text=prompts[idx],
            )
        except Exception as e:
            out[idx] = {"sse_valid": False, "error": f"{type(e).__name__}: {e}"}

    m_th = threading.Thread(target=mon, daemon=True)
    m_th.start()
    t0 = time.perf_counter()
    ths = [threading.Thread(target=work, args=(i,)) for i in range(n_analysts)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall_s = time.perf_counter() - t0
    stop_mon.set()
    m_th.join(timeout=2.0)

    vram_after = pg.sample_gpu_vram_mib()
    rss_after = pg.sample_host_rss_mib(engine_pid)
    wddm_after = pg.sample_wddm_memory_mib(engine_pid)

    valid_rows = [r for r in out if r and r.get("sse_valid")]
    tot_prompt = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in valid_rows)
    tot_cached = sum(pg._extract_cache_n(r) for r in valid_rows)
    tot_comp = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in valid_rows)

    # True all-stream steady-state overlap [max(t_first_tok), min(t_end)]
    first_toks = [float(r["t_first_tok"]) for r in valid_rows if r.get("t_first_tok") is not None]
    end_toks = [float(r["t_end"]) for r in valid_rows if r.get("t_end") is not None]
    overlap_s = 0.0
    steady_agg_tps = None
    steady_chunks = 0
    if len(first_toks) == n_analysts and len(end_toks) == n_analysts:
        w_start = max(first_toks)
        w_end = min(end_toks)
        if w_end > w_start + 0.5:
            overlap_s = round(w_end - w_start, 3)
            for r in valid_rows:
                cts = r.get("chunk_times") or []
                u_ct = int((r.get("usage") or {}).get("completion_tokens") or 0)
                tok_per_chunk = (u_ct / len(cts)) if cts else 1.0
                in_win = sum(1 for ts in cts if w_start <= ts <= w_end)
                steady_chunks += int(round(in_win * tok_per_chunk))
            steady_agg_tps = round(steady_chunks / overlap_s, 2)

    # Peak concurrent decode window across 2-second buckets (handles asymmetric prefill durations)
    peak_window_tps = None
    peak_window_active = 0
    if valid_rows:
        t_min = min(first_toks) if first_toks else t0
        t_max = max(end_toks) if end_toks else t0 + wall_s
        b_start = t_min
        while b_start + 2.0 <= t_max:
            b_end = b_start + 2.0
            active_here = sum(1 for r in valid_rows if float(r["t_first_tok"]) <= b_start and float(r["t_end"]) >= b_end)
            toks_here = 0.0
            for r in valid_rows:
                cts = r.get("chunk_times") or []
                u_ct = int((r.get("usage") or {}).get("completion_tokens") or 0)
                tp = (u_ct / len(cts)) if cts else 1.0
                toks_here += sum(1 for ts in cts if b_start <= ts < b_end) * tp
            if active_here > peak_window_active or (active_here == peak_window_active and peak_window_tps and toks_here / 2.0 > peak_window_tps):
                peak_window_active = active_here
                peak_window_tps = round(toks_here / 2.0, 2)
            b_start += 1.0

    ttfts = [float(r["ttft_ms"]) for r in valid_rows if r.get("ttft_ms") is not None]
    tpots = [float(r["tpot_ms"]) for r in valid_rows if r.get("tpot_ms") is not None]
    per_stream_tps = [float(r["client_decode_tps"]) for r in valid_rows if r.get("client_decode_tps") is not None]

    # Coherence, natural stop, & isolation checks
    isolation_ok = True
    own_tags_ok = True
    leaked_any: list[str] = []
    degenerated_count = 0
    stop_count = 0
    nonempty_content_count = 0
    worker_summaries = []
    for i, r in enumerate(out):
        r = r or {}
        u = r.get("usage") or {}
        c = r.get("content") or ""
        rs = r.get("reasoning") or ""
        full = c + "\n" + rs
        own_ok = bool(re.search(rf"(?<![0-9A-Za-z]){re.escape(tags[i])}(?![0-9A-Za-z])", c))
        if not own_ok:
            own_tags_ok = False
        for j, ot in enumerate(tags):
            if j != i and re.search(rf"(?<![0-9A-Za-z]){re.escape(ot)}(?![0-9A-Za-z])", full):
                isolation_ok = False
                leaked_any.append(f"w{i}->{ot}")
        degen_ng = find_degeneration_loop(c) or find_degeneration_loop(rs)
        degen = degen_ng is not None
        if degen:
            degenerated_count += 1
        if r.get("finish_reason") == "stop":
            stop_count += 1
        if c.strip():
            nonempty_content_count += 1
        worker_summaries.append({
            "worker": i,
            "project_tag": tags[i],
            "own_tag_ok": own_ok,
            "sse_valid": r.get("sse_valid"),
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": pg._extract_cache_n(r),
            "completion_tokens": u.get("completion_tokens"),
            "ttft_ms": r.get("ttft_ms"),
            "tpot_ms": r.get("tpot_ms"),
            "client_decode_tps": r.get("client_decode_tps"),
            "wall_s": r.get("wall_s"),
            "finish_reason": r.get("finish_reason"),
            "degenerated": degen,
            "degen_ngram": " ".join(degen_ng) if degen_ng else None,
            "control_leaks": r.get("control_leaks") or [],
            "content_head": c[:180],
            "error": r.get("error"),
        })

    e2e_tok_s = round((tot_prompt + tot_comp) / wall_s, 2) if wall_s > 0 else 0.0
    e2e_gen_tps = round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0

    avg_ctx = int(tot_prompt / max(1, len(valid_rows)))
    profile = roofline.inspect_gguf(Path(gguf_path)) if gguf_path else dict(roofline.MODEL_PROFILES[model_profile])
    measured_tps_for_roof = steady_agg_tps or peak_window_tps or e2e_gen_tps
    roof = roofline.analyze_measurement(
        profile=profile,
        kv_ctx=kv_ctx,
        slots=slots,
        kv_global=kv_global,
        kv_swa=kv_swa,
        engine=engine,
        measured={
            "measurements": [
                {
                    "label": f"multiproject_n{n_analysts}_ctx{avg_ctx}",
                    "stage": "batched_decode",
                    "context_len": avg_ctx,
                    "concurrency": max(1, peak_window_active if not steady_agg_tps else n_analysts),
                    "tps": measured_tps_for_roof,
                }
            ]
        },
    )
    if not include_draft:
        roof["kv_and_vram_budget"]["active_budget"] = roofline.compute_vram_budget(
            profile=profile, kv_ctx=kv_ctx, slots=slots,
            kv_global=kv_global, kv_swa=kv_swa, engine=engine, include_draft=False,
        )

    natural_stop_pct = (100.0 * stop_count / max(1, n_analysts))
    natural_stop_ok = stop_count >= math.ceil(n_analysts * float(min_natural_stop_pct))
    return {
        "passed": (
            (len(valid_rows) == n_analysts)
            and isolation_ok
            and own_tags_ok
            and (nonempty_content_count == n_analysts)
            and natural_stop_ok
            and (degenerated_count == 0)
        ),
        "engine": engine,
        "prompt_source": f"real_repo_files({len(corpus_files)} files from {REPO_ROOT})",
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "reasoning_effort": reasoning_effort},
        "n_analysts": n_analysts,
        "prompt_size_mix": prompt_sizes,
        "max_tokens": max_tokens,
        "all_ok": len(valid_rows) == n_analysts,
        "isolation_ok": isolation_ok,
        "own_tags_ok": own_tags_ok,
        "leaked_cross_project": leaked_any,
        "natural_stop_count": stop_count,
        "natural_stop_pct": round(natural_stop_pct, 2),
        "natural_stop_ok": natural_stop_ok,
        "min_natural_stop_pct": min_natural_stop_pct,
        "nonempty_content_count": nonempty_content_count,
        "degenerated_count": degenerated_count,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_prompt,
        "total_cached_tokens": tot_cached,
        "prefix_cache_hit_pct": round(100.0 * tot_cached / max(1, tot_prompt), 2),
        "total_completion_tokens": tot_comp,
        "e2e_gen_tps": e2e_gen_tps,
        "e2e_combined_tps": e2e_tok_s,
        "steady_state_overlap_s": overlap_s,
        "steady_state_tokens": steady_chunks,
        "steady_state_aggregate_decode_tps": steady_agg_tps,
        "peak_concurrent_window_active_slots": peak_window_active,
        "peak_concurrent_window_decode_tps": peak_window_tps,
        "client_ttft_ms": {
            "p50": pct(ttfts, 0.50),
            "p95": pct(ttfts, 0.95),
            "p99": pct(ttfts, 0.99),
            "max": round(max(ttfts), 2) if ttfts else None,
        },
        "client_tpot_ms": {"p50": pct(tpots, 0.50), "p95": pct(tpots, 0.95)},
        "per_stream_decode_tps": {
            "median": round(statistics.median(per_stream_tps), 2) if per_stream_tps else None,
            "p10": pct(per_stream_tps, 0.10),
            "p90": pct(per_stream_tps, 0.90),
        },
        "telemetry": {
            "vram_before": vram_before,
            "vram_after": vram_after,
            "peak_vram_used_mib": peak_vram[0],
            "peak_power_draw_w": peak_power[0],
            "gpu_util_median_pct": round(statistics.median(gpu_utils), 1) if gpu_utils else None,
            "rss_before": rss_before,
            "rss_after": rss_after,
            "wddm_before": wddm_before,
            "wddm_after": wddm_after,
        },
        "roofline": roof,
        "workers": worker_summaries,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-toy multi-project analyst concurrency benchmark.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--engine", required=True, choices=["forge", "turbo-win"])
    ap.add_argument("--engine-pid", type=int, default=None)
    ap.add_argument("--analysts", type=int, default=20)
    ap.add_argument("--prompt-sizes", default="2048,4096,8192,12288,16384")
    ap.add_argument("--max-tokens", type=int, default=8192,
                    help="xhigh reasoning budget; use >=8192 for natural stops and non-empty final content")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--min-natural-stop-pct", type=float, default=0.9,
                    help="required fraction of workers with finish_reason=stop (default 0.9)")
    ap.add_argument("--kv-ctx", type=int, default=1048576)
    ap.add_argument("--slots", type=int, default=20)
    ap.add_argument("--kv-global", default="q4_1", choices=["f16", "q8_0", "q4_1", "q4_0"])
    ap.add_argument("--kv-swa", default="q8_0", choices=["f16", "q8_0", "q4_1", "q4_0"])
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--model-profile", default="muse-glimmer-1.5-meta-int4")
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    psizes = [int(x.strip()) for x in args.prompt_sizes.split(",") if x.strip()]
    res = run_workload(
        base_url=args.base_url,
        model=args.model,
        n_analysts=args.analysts,
        prompt_sizes=psizes,
        max_tokens=args.max_tokens,
        reasoning_effort=args.effort,
        engine_pid=args.engine_pid,
        engine=args.engine,
        kv_ctx=args.kv_ctx,
        slots=args.slots,
        model_profile=args.model_profile,
        gguf_path=args.gguf,
        kv_global=args.kv_global,
        kv_swa=args.kv_swa,
        include_draft=not args.no_draft,
        min_natural_stop_pct=args.min_natural_stop_pct,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in res.items() if k not in ("workers", "roofline")}
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if res["passed"] else 2)


if __name__ == "__main__":
    main()
