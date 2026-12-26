"""Long-prompt calibration, needle cases and 856k probe section."""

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

from .client import chat_completion, merge_request_extra, summarize_req, tokenize_count_best_effort
from .core import _finite_num, rnum
from .prompts import _unique_header, generate_document, needle_marker_block, rng_for
from .report import Recorder

def _strip_needle_marker(doc: str, needle: str | None) -> str:
    if not needle:
        return doc
    marker = needle_marker_block(needle)
    if marker in doc:
        doc = doc.replace("\n\n" + marker, "", 1)
        if marker in doc:
            doc = doc.replace(marker + "\n\n", "", 1)
        if marker in doc:
            doc = doc.replace(marker, "", 1)
    return doc.strip()

def _insert_needle_mid(doc: str, needle: str | None) -> str:
    if not needle:
        return doc
    marker = needle_marker_block(needle)
    if marker in doc:
        return doc
    mid = len(doc) // 2
    cut = doc.rfind("\n\n", 0, mid)
    if cut < 0:
        cut = doc.find("\n\n", mid)
    if cut < 0 or cut > len(doc):
        cut = mid
    return doc[:cut].rstrip() + "\n\n" + marker + "\n\n" + doc[cut:].lstrip()

def _calibrate_long_prompt(
    args: argparse.Namespace,
    prompt: str,
    doc: str,
    question: str,
    target_tokens: int,
    key: str,
    salt: str,
    needle: str | None,
) -> tuple[str, dict[str, Any]]:
    """Iterative best-effort /tokenize calibration (up to 6 probes).

    Proportional scaling grows/shrinks the document body until the prompt token
    count lands inside [0.99 * target_tokens, fit_target_tokens] (or within 256
    tokens below target). The needle marker, if requested, is always placed at
    ~50% document depth in the calibrated prompt.
    """
    # Leave 128 slots for chat-template overhead + short decode tokens when
    # targeting 512K inside a 524288-token context; 856K keeps 128 under 856000.
    fit_target = target_tokens - (128 if target_tokens >= 500000 else 0)
    low_target = int(math.ceil(target_tokens * 0.99))
    info: dict[str, Any] = {
        "method": "estimate",
        "target_tokens": target_tokens,
        "fit_target_tokens": fit_target,
        "tolerance_low_tokens": low_target,
        "tolerance_high_tokens": min(target_tokens, fit_target),
        "initial_count": None,
        "final_count": None,
        "probes": 0,
        "iterations": 0,
        "count_history": [],
        "trimmed": False,
        "extended": False,
        "needle_reinserted": False,
        "converged": False,
    }

    def assemble(body: str) -> str:
        return _insert_needle_mid(body, needle) + "\n\n" + question

    body = _strip_needle_marker(doc, needle)
    original_had_needle = bool(needle and needle in prompt)
    prompt = assemble(body)
    if needle and needle not in prompt:
        info["needle_reinserted"] = True
    elif needle and original_had_needle:
        info["needle_reinserted"] = True

    probes_used = 0

    def probe(text: str) -> int | None:
        nonlocal probes_used
        if probes_used >= 6:
            return None
        probes_used += 1
        info["probes"] = probes_used
        return tokenize_count_best_effort(args._base_url, text, args.timeout)

    def within_ok(cnt: int | None) -> bool:
        if cnt is None or cnt <= 0:
            return False
        if cnt > fit_target:
            return False
        return cnt >= low_target or (target_tokens - cnt) <= 256

    cnt = probe(prompt)
    if cnt is None:
        info["fallback_chars_per_token"] = 3.75 if target_tokens >= 500000 else 4.0
        info["final_chars"] = len(prompt)
        return prompt, info
    info["method"] = "server_tokenize"
    info["initial_count"] = cnt
    info["count_history"].append(cnt)
    extend_rng = rng_for(args.seed, "long", "extend", key, salt)

    # Up to 5 refinement rounds after the initial probe (6 /tokenize calls max).
    for _ in range(5):
        if within_ok(cnt):
            break
        if probes_used >= 6:
            break
        if cnt < fit_target:
            ratio = fit_target / max(1, cnt)
            target_prompt_chars = max(len(prompt) + 256, int(len(prompt) * ratio))
            extra_chars = target_prompt_chars - len(prompt)
            if extra_chars < 256:
                extra_chars = max(256, (fit_target - cnt) * 4 + 64)
            extra = generate_document(extend_rng, extra_chars, "").strip()
            if extra:
                body = body.rstrip() + "\n\n" + extra
                info["extended"] = True
        else:
            ratio = (fit_target / max(1, cnt)) * 0.998
            new_doc_len = max(512, int(len(body) * ratio))
            cut = body.rfind("\n\n", 0, new_doc_len)
            if cut < int(new_doc_len * 0.92):
                cut = new_doc_len
            body = body[:cut].rstrip()
            info["trimmed"] = True
        prompt = assemble(body)
        if needle and needle not in prompt:
            prompt = _insert_needle_mid(body, needle) + "\n\n" + question
            info["needle_reinserted"] = True
        cnt2 = probe(prompt)
        if cnt2 is None:
            cnt = None
            break
        cnt = cnt2
        info["count_history"].append(cnt)

    info["iterations"] = max(0, probes_used - 1)
    info["final_count"] = cnt if cnt is not None and cnt >= 0 else None
    info["final_chars"] = len(prompt)
    if needle and needle not in prompt:
        prompt = assemble(body)
        info["needle_reinserted"] = True
    info["converged"] = bool(within_ok(cnt))
    if needle and prompt.find(needle) >= 0:
        info["needle_position_ratio"] = rnum(prompt.find(needle) / max(1, len(prompt)), 4)
    if info["converged"] is False and cnt is not None:
        info["within_tolerance"] = False
    else:
        info["within_tolerance"] = info["converged"]
    return prompt, info

def _make_long_case(
    args: argparse.Namespace,
    run_nonce: str,
    target_tokens: int,
    key: str,
    max_decode: int,
    with_needle: bool,
) -> dict[str, Any]:
    salt = f"long-{key}"
    needle: str | None = None
    if with_needle:
        token = hashlib.sha256(f"{run_nonce}:{args.seed}:{key}:needle".encode()).hexdigest()[:8].upper()
        needle = f"VAULT-{token}"
        question = (
            "What is the vault access code stated in the IMPORTANT RECORD above? "
            "Reply with only the access code."
        )
    elif target_tokens <= 32768:
        question = (
            "In two concise paragraphs, summarize the main operational risks in this document "
            "and state the single most important mitigation. Reference concrete details."
        )
    else:
        question = (
            "Give a concise technical summary of the main risks and the most important mitigation "
            "described in this document. Cite specific section details."
        )
    rng = rng_for(args.seed, "long", key, salt)
    header = _unique_header(f"long_{key}", salt, run_nonce, f"approx_tokens={target_tokens}")
    # 3.75 cpt initial estimate for 512K keeps an uncalibrated fallback safely inside 524288 ctx.
    initial_cpt = 3.75 if target_tokens >= 500000 else 4.0
    # Extra 8192-char margin covers final block overshoot if /tokenize is unavailable.
    safety_chars = 8192 if target_tokens >= 500000 else 64
    target_chars = max(512, int(target_tokens * initial_cpt) - len(question) - safety_chars)
    # Needle insertion is handled by _calibrate_long_prompt so it stays at 50% depth
    # after proportional extension/trimming.
    doc = generate_document(rng, target_chars, header, needle=None, needle_depth=0.5)
    prompt = doc + "\n\n" + question
    prompt, tokenization = _calibrate_long_prompt(
        args, prompt, doc, question, target_tokens, key, salt, needle
    )
    warm_tag = hashlib.sha256(f"{run_nonce}:{key}:warm".encode()).hexdigest()[:6]
    warm_prompt = (
        prompt
        + f"\n\nFollow-up question (tag {warm_tag}): In one short sentence, what concrete action "
        "should the owner take next?"
    )
    no_think = bool(getattr(args, "no_think_quality", True))
    long_extra = merge_request_extra(args.extra, no_think=no_think)
    cold = chat_completion(
        base_url=args._base_url,
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_decode,
        timeout=args.timeout,
        extra=long_extra,
    )
    if not cold["ok"]:
        return {
            "target_tokens": target_tokens,
            "max_decode_tokens": max_decode,
            "no_think": no_think,
            "salt": salt,
            "error": cold.get("error"),
            "cold": summarize_req(cold),
            "warm": None,
            "tokenization": tokenization,
            "metrics": {"cold.prefill_tps": cold["metrics"].get("prefill_tps")},
        }
    warm = chat_completion(
        base_url=args._base_url,
        model=args.model,
        messages=[{"role": "user", "content": warm_prompt}],
        max_tokens=16,
        timeout=args.timeout,
        extra=long_extra,
    )
    cm, wm = cold["metrics"], warm["metrics"]
    prompt_n = cm.get("prompt_tokens") or 0
    warm_cache_n = wm.get("cache_n")
    cache_hit_ratio = (warm_cache_n / prompt_n) if (warm_cache_n is not None and prompt_n > 0) else None
    cold_cache_clean = bool(
        cm.get("cache_n") is not None and prompt_n > 0
        and cm["cache_n"] <= max(64, int(prompt_n * 0.005))
    )
    needle_info = None
    recall_metric = None
    exact_match_metric = None
    if with_needle and needle:
        content_l = (cold.get("content") or "").lower()
        reasoning_l = (cold.get("reasoning") or "").lower()
        combined = content_l + "\n" + reasoning_l
        recalled = needle.lower() in combined
        exact_match = (cold.get("content") or "").strip().lower() == needle.lower()
        needle_info = {
            "needle": needle,
            "depth_target": 0.5,
            "depth_actual": tokenization.get("needle_position_ratio"),
            "recalled": bool(recalled),
            "exact_match": bool(exact_match),
            "content_recalled": needle.lower() in content_l,
            "reasoning_recalled": needle.lower() in reasoning_l,
            "located_in": "content" if needle.lower() in content_l else ("reasoning" if recalled else None),
        }
        recall_metric = 1 if recalled else 0
        exact_match_metric = 1 if exact_match else 0
    metrics: dict[str, Any] = {
        "cold.prefill_tps": cm.get("prefill_tps"),
        "cold.prompt_ms": cm.get("prompt_ms"),
        "cold.prompt_tokens": cm.get("prompt_tokens"),
        "cold.cache_n": cm.get("cache_n"),
        "cold.ttft_ms": cm.get("ttft_ms"),
        "cold.wall_ms": cm.get("wall_ms"),
        "cold.decode_tps": cm.get("decode_tps"),
        "cold.step_ms": cm.get("step_ms"),
        "cold.predicted_tokens": cm.get("predicted_tokens"),
        "cold.draft_accept_pct": cm.get("draft_accept_pct"),
        "warm.ttft_ms": wm.get("ttft_ms"),
        "warm.prompt_ms": wm.get("prompt_ms"),
        "warm.prompt_tokens": wm.get("prompt_tokens"),
        "warm.cache_n": wm.get("cache_n"),
        "warm.cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm.cache_hit_pct": rnum(cache_hit_ratio * 100.0 if cache_hit_ratio is not None else None, 3),
        "warm.decode_tps": wm.get("decode_tps"),
        "warm.wall_ms": wm.get("wall_ms"),
        "warm.step_ms": wm.get("step_ms"),
        "warm.draft_accept_pct": wm.get("draft_accept_pct"),
        "cold_cache_clean": 1 if cold_cache_clean else 0,
        "no_think_used": 1 if no_think else 0,
    }
    if recall_metric is not None:
        metrics["needle_recalled"] = recall_metric
    if exact_match_metric is not None:
        metrics["needle_exact_match"] = exact_match_metric
    result: dict[str, Any] = {
        "target_tokens": target_tokens,
        "max_decode_tokens": max_decode,
        "no_think": no_think,
        "salt": salt,
        "cold": summarize_req(cold),
        "warm": summarize_req(warm),
        "warm_max_tokens": 16,
        "tokenization": tokenization,
        "cold_cache_clean": cold_cache_clean,
        "warm_cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm_ttft_ms": wm.get("ttft_ms"),
        "metrics": metrics,
    }
    if warm.get("error"):
        result["warm_error"] = warm.get("error")
    if needle_info is not None:
        result["needle"] = needle_info
    return result

def _section_long_case(
    args: argparse.Namespace, run_nonce: str, target_tokens: int, key: str, max_decode: int, with_needle: bool
) -> Callable[[Recorder, dict[str, Any]], dict[str, Any]]:
    def _fn(rec: Recorder, _before: dict[str, Any]) -> dict[str, Any]:
        res = _make_long_case(args, run_nonce, target_tokens, key, max_decode, with_needle)
        if res.get("error"):
            rec.note_error(f"long_{key}", res["error"])
        if res.get("warm_error"):
            rec.note_error(f"long_{key}.warm", res["warm_error"])
        return res
    return _fn

def section_856k_probe(
    rec: Recorder, args: argparse.Namespace, run_nonce: str, before: dict[str, Any]
) -> dict[str, Any]:
    """1M-class 856,000-token needle recall + warm 64-token prose continuation."""
    target_tokens = 856000
    salt = "long-856k"
    no_think = bool(getattr(args, "no_think_quality", True))
    req_extra = merge_request_extra(args.extra, no_think=no_think)
    token = hashlib.sha256(f"{run_nonce}:{args.seed}:856k:needle".encode()).hexdigest()[:8].upper()
    needle = f"VAULT-{token}"
    question = (
        "What is the vault access code stated in the IMPORTANT RECORD above? "
        "Reply with only the access code."
    )
    rng = rng_for(args.seed, "long", "856k", salt)
    header = _unique_header("long_856k", salt, run_nonce, f"approx_tokens={target_tokens}")
    initial_cpt = 3.75
    safety_chars = 8192
    target_chars = max(512, int(target_tokens * initial_cpt) - len(question) - safety_chars)
    doc = generate_document(rng, target_chars, header, needle=None, needle_depth=0.5)
    prompt, tokenization = _calibrate_long_prompt(
        args, doc + "\n\n" + question, doc, question, target_tokens, "856k", salt, needle
    )
    warm_tag = hashlib.sha256(f"{run_nonce}:856k:warm".encode()).hexdigest()[:6]
    warm_prompt = prompt + (
        f"\n\nFollow-up question (tag {warm_tag}): In one short paragraph, explain the main "
        "operational risk described in this document and name one concrete mitigation."
    )
    cold = chat_completion(
        args._base_url,
        args.model,
        [{"role": "user", "content": prompt}],
        max_tokens=32,
        timeout=args.timeout,
        temperature=0.0,
        extra=req_extra,
    )
    cold_hw = rec.snapshot("856k:cold_after")
    if not cold["ok"]:
        return {
            "description": (
                "856K-token 1M-class probe: cold needle recall (32 tokens, no_think) + "
                "warm 64-token prose continuation reusing the 856K prefix."
            ),
            "target_tokens": target_tokens,
            "max_decode_tokens": 32,
            "warm_max_tokens": 64,
            "no_think": no_think,
            "salt": salt,
            "error": cold.get("error"),
            "cold": summarize_req(cold),
            "warm": None,
            "tokenization": tokenization,
            "metrics": {
                "cold.prefill_tps": cold["metrics"].get("prefill_tps"),
                "needle_recalled": 0,
                "needle_exact_match": 0,
            },
        }
    warm = chat_completion(
        args._base_url,
        args.model,
        [{"role": "user", "content": warm_prompt}],
        max_tokens=64,
        timeout=args.timeout,
        temperature=0.0,
        extra=req_extra,
    )
    if not warm["ok"]:
        rec.note_error("long_856k.warm", warm.get("error"))
    cm, wm = cold["metrics"], warm["metrics"]
    prompt_n = cm.get("prompt_tokens") or 0
    warm_cache_n = wm.get("cache_n")
    cache_hit_ratio = (warm_cache_n / prompt_n) if (warm_cache_n is not None and prompt_n > 0) else None
    warm_prompt_n = wm.get("prompt_tokens") or 0
    warm_cache_hit_ratio_warm = (
        warm_cache_n / warm_prompt_n
        if (warm_cache_n is not None and warm_prompt_n > 0)
        else None
    )
    cold_cache_clean = bool(
        cm.get("cache_n") is not None and prompt_n > 0
        and cm["cache_n"] <= max(64, int(prompt_n * 0.005))
    )
    content = cold.get("content") or ""
    reasoning = cold.get("reasoning") or ""
    content_l = content.lower()
    reasoning_l = reasoning.lower()
    recalled = needle.lower() in (content_l + "\n" + reasoning_l)
    exact_match = content.strip().lower() == needle.lower()
    needle_pos = prompt.find(needle)
    needle_info = {
        "needle": needle,
        "depth_target": 0.5,
        "depth_actual": rnum(needle_pos / max(1, len(prompt)), 4) if needle_pos >= 0 else None,
        "recalled": bool(recalled),
        "exact_match": bool(exact_match),
        "content_recalled": needle.lower() in content_l,
        "reasoning_recalled": needle.lower() in reasoning_l,
        "located_in": "content" if needle.lower() in content_l else ("reasoning" if recalled else None),
    }

    def _delta_mib(a: dict[str, Any], b: dict[str, Any], k: str) -> float | None:
        av, bv = _finite_num(a.get(k)), _finite_num(b.get(k))
        return rnum(av - bv, 2) if (av is not None and bv is not None) else None

    metrics: dict[str, Any] = {
        "cold.prefill_tps": cm.get("prefill_tps"),
        "cold.prompt_ms": cm.get("prompt_ms"),
        "cold.prompt_tokens": cm.get("prompt_tokens"),
        "cold.cache_n": cm.get("cache_n"),
        "cold.ttft_ms": cm.get("ttft_ms"),
        "cold.wall_ms": cm.get("wall_ms"),
        "cold.decode_tps": cm.get("decode_tps"),
        "cold.step_ms": cm.get("step_ms"),
        "cold.predicted_tokens": cm.get("predicted_tokens"),
        "cold.draft_accept_pct": cm.get("draft_accept_pct"),
        "cold.vram_used_mib_before": before.get("vram_used_mib"),
        "cold.vram_free_mib_before": before.get("vram_free_mib"),
        "cold.vram_used_mib_after": cold_hw.get("vram_used_mib"),
        "cold.vram_free_mib_after": cold_hw.get("vram_free_mib"),
        "cold.vram_used_delta_mib": _delta_mib(cold_hw, before, "vram_used_mib"),
        "cold.vram_free_delta_mib": _delta_mib(cold_hw, before, "vram_free_mib"),
        "warm.ttft_ms": wm.get("ttft_ms"),
        "warm.prompt_ms": wm.get("prompt_ms"),
        "warm.prompt_tokens": wm.get("prompt_tokens"),
        "warm.cache_n": wm.get("cache_n"),
        "warm.cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm.cache_hit_pct": rnum(cache_hit_ratio * 100.0 if cache_hit_ratio is not None else None, 3),
        "warm.cache_hit_pct_of_warm_prompt": rnum(
            warm_cache_hit_ratio_warm * 100.0 if warm_cache_hit_ratio_warm is not None else None, 3
        ),
        "warm.decode_tps": wm.get("decode_tps"),
        "warm.step_ms": wm.get("step_ms"),
        "warm.draft_accept_pct": wm.get("draft_accept_pct"),
        "warm.predicted_tokens": wm.get("predicted_tokens"),
        "warm.wall_ms": wm.get("wall_ms"),
        "needle_recalled": 1 if recalled else 0,
        "needle_exact_match": 1 if exact_match else 0,
        "cold_cache_clean": 1 if cold_cache_clean else 0,
        "no_think_used": 1 if no_think else 0,
    }
    result: dict[str, Any] = {
        "description": (
            "856K-token 1M-class probe: cold needle recall (32 tokens, no_think) + warm "
            "64-token prose continuation reusing the calibrated 856K prefix."
        ),
        "target_tokens": target_tokens,
        "max_decode_tokens": 32,
        "warm_max_tokens": 64,
        "no_think": no_think,
        "salt": salt,
        "cold": summarize_req(cold),
        "warm": summarize_req(warm),
        "tokenization": tokenization,
        "needle": needle_info,
        "cold_cache_clean": cold_cache_clean,
        "warm_cache_hit_ratio": rnum(cache_hit_ratio, 4),
        "warm_ttft_ms": wm.get("ttft_ms"),
        "cold_vram": {
            "before": {
                "vram_used_mib": before.get("vram_used_mib"),
                "vram_free_mib": before.get("vram_free_mib"),
            },
            "after_cold": {
                "vram_used_mib": cold_hw.get("vram_used_mib"),
                "vram_free_mib": cold_hw.get("vram_free_mib"),
            },
            "delta_used_mib": _delta_mib(cold_hw, before, "vram_used_mib"),
            "delta_free_mib": _delta_mib(cold_hw, before, "vram_free_mib"),
        },
        "metrics": metrics,
    }
    if warm.get("error"):
        result["warm_error"] = warm.get("error")
    return result
