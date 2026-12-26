"""Deterministic synthetic prompt and code-edit case generation."""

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
# Deterministic realistic content generation
# ============================================================================

_PROSE = {
    "period": [
        "spring", "quarterly", "annual", "pre-release", "post-incident",
        "second-week", "overnight", "regional", "mid-cycle", "capacity",
    ],
    "subject": [
        "the inference platform team", "a distributed scheduler", "the storage reliability group",
        "the benchmark working group", "the runtime performance team", "a cache coherence study",
        "the deployment review board", "an observability squad", "the model serving group",
        "the security engineering team", "the network planning cell", "a load-balancing panel",
        "the database operations team", "the release engineering group", "an incident review panel",
    ],
    "metric_a": [
        "p99 latency", "draft acceptance", "memory bandwidth", "prefill throughput",
        "queue depth", "cache hit rate", "tail energy draw", "token variance",
        "retry count", "VRAM headroom", "step latency", "batch efficiency",
        "log volume", "network jitter", "clock stability", "warm-up delay",
    ],
    "metric_b": [
        "median latency", "speculative depth", "allocator fragmentation", "decode smoothness",
        "backlog age", "eviction pressure", "power headroom", "vocabulary churn",
        "timeout frequency", "KV-cache reuse", "handoff overhead", "batch occupancy",
        "ingest lag", "packet loss", "thermal margin", "cold-start cost",
    ],
    "unit": [
        "requests", "batches", "shards", "samples", "windows", "traces",
        "events", "segments", "sessions", "workers", "queues", "snapshots",
    ],
    "system": [
        "the new admission controller", "the sharded prompt cache", "the speculative decoder",
        "the multi-tenant scheduler", "the checkpoint writer", "the telemetry pipeline",
        "the tenant quota manager", "the batch coalescer", "the request router",
        "the KV-cache allocator", "the prefix index", "the streaming encoder",
        "the retry coordinator", "the artifact loader", "the health monitor",
    ],
    "action": [
        "a staged rollout", "a tighter timeout budget", "an extra canary shard",
        "a revised retry policy", "a smaller batch ceiling", "an isolated fallback queue",
        "a deterministic replay", "a dedicated profiling pass", "a manual rollback plan",
        "a compact memory audit", "a bounded prefetch window", "a clearer ownership map",
    ],
    "outcome": [
        "fewer tail spikes", "higher sustained throughput", "clearer ownership",
        "lower idle memory", "more predictable recovery", "shorter warm-up time",
        "fewer duplicate retries", "better capacity planning", "steadier GPU queues",
        "cleaner rollback behavior", "improved cache locality", "simpler on-call handoffs",
    ],
    "deadline": [
        "the Friday freeze", "the next milestone", "the end of the sprint",
        "the 14:00 handoff", "the maintenance window", "the second canary wave",
        "the quarterly boundary", "the Monday readiness review",
    ],
    "owner": [
        "the runtime guild", "the service owner", "the platform review board",
        "the capacity planner", "the on-call lead", "the storage committee",
        "the release manager", "the performance reviewer",
    ],
    "condition": [
        "two tenants submitted long prompts at the same moment",
        "a shard restarted during an active download",
        "the warm cache was smaller than the request burst",
        "retry traffic arrived ahead of the scheduled batch",
        "a checkpoint scan coincided with peak decode load",
        "the primary queue exceeded its soft limit",
        "network jitter stretched several timeouts",
        "a large model swap forced allocator compaction",
    ],
    "topic": [
        "admission control", "prefix reuse", "speculative decoding", "capacity planning",
        "failure recovery", "observability", "memory budgeting", "tenant isolation",
        "batch scheduling", "retry hygiene", "checkpoint durability", "thermal headroom",
        "canary analysis", "routing policy", "cache invalidation", "queue fairness",
    ],
}

_SENTENCE_TEMPLATES = [
    "During the {period} review, {subject} compared {metric_a} against {metric_b} across {count} {unit} and concluded that {system} needed {action} before {deadline}.",
    "Although {subject} initially reported {outcome}, a follow-up check found that {system} still struggled when {condition}.",
    "{subject} recorded {count} {unit} with {metric_a} near {pct} percent, then asked {owner} to document the tradeoff between {action} and {metric_b}.",
    "After {condition}, {owner} moved {system} behind {action} and observed {outcome} within {count} {unit}.",
    "The notes from {owner} show that {system} kept {metric_a} below the target while {subject} tracked {metric_b} across {count} {unit}.",
    "In the {period} retro, {subject} argued that {outcome} mattered more than a short-lived gain in {metric_a}, especially when {condition}.",
    "A small experiment by {subject} changed {system} to use {action}; the result was {outcome}, with {metric_b} improving in {count} {unit}.",
    "Before {deadline}, {owner} wants {system} to stay within its {metric_a} budget even if {condition}.",
    "The {period} report notes that {system} produced {outcome} after {owner} introduced {action} and rechecked {metric_b}.",
    "When asked about {metric_a}, {owner} pointed to {count} {unit} collected after {condition} and recommended {action}.",
    "{subject} reviewed {count} {unit} from {system}; the findings favored {outcome}, provided {metric_b} remained visible to {owner}.",
    "A cautious change from {owner} added {action} to {system}, reducing {metric_a} pressure while preserving {outcome} through the {period} cycle.",
    "The engineering log for {system} mentions {count} {unit}, a drift in {metric_b}, and a decision by {owner} to revisit {action} before {deadline}.",
    "Even though {metric_a} looked healthy, {subject} noticed that {system} became fragile whenever {condition}; {action} addressed the issue.",
    "Following {condition}, {subject} scheduled {action} for {system} and asked {owner} to watch {metric_b} over the next {count} {unit}.",
]

_CODE_EXCERPT_TEMPLATES = [
    (
        "def {fn}(records: list[dict], limit: int = {n}) -> dict:\n"
        "    \"\"\"Aggregate {metric} for active {noun} records.\"\"\"\n"
        "    total = 0\n"
        "    kept = 0\n"
        "    for row in records:\n"
        "        if row.get(\"status\") == \"active\" and row.get(\"{metric}\", 0) > 0:\n"
        "            total += row[\"{metric}\"] * {k}\n"
        "            kept += 1\n"
        "    return {{\"total\": total, \"kept\": min(kept, limit)}}\n"
    ),
    (
        "def {fn}(items: list[int], ceiling: int = {n}) -> list[int]:\n"
        "    \"\"\"Return {noun} values below the configured ceiling.\"\"\"\n"
        "    result: list[int] = []\n"
        "    for value in items:\n"
        "        if value < ceiling and value % {mod} != 0:\n"
        "            result.append(value + {k})\n"
        "    return result[:{n}]\n"
    ),
    (
        "class {Cls}:\n"
        "    \"\"\"Tracks {metric} for a {noun} pipeline.\"\"\"\n"
        "    def __init__(self, name: str, budget: int = {n}):\n"
        "        self.name = name\n"
        "        self.budget = budget\n"
        "        self.samples: list[float] = []\n\n"
        "    def observe(self, value: float) -> bool:\n"
        "        self.samples.append(value)\n"
        "        return len(self.samples) <= self.budget and value >= {k}\n"
    ),
    (
        "def {fn}(table: dict[str, int], key: str, fallback: int = {n}) -> int:\n"
        "    \"\"\"Lookup helper used by the {noun} scheduler.\"\"\"\n"
        "    if key not in table:\n"
        "        return fallback\n"
        "    value = table[key]\n"
        "    return max(fallback, min(value, {n} * {k}))\n"
    ),
]

_FN_VERBS = [
    "compute", "collect", "merge", "score", "normalize", "schedule", "refresh",
    "validate", "estimate", "partition", "reconcile", "summarize", "allocate", "compact",
]

_FN_NOUNS = [
    "retry_window", "usage_record", "queue_depth", "shard_budget", "cache_entry",
    "token_metric", "batch_plan", "lease_state", "drain_policy", "audit_event",
    "prefix_block", "worker_quota", "warmup_trace", "replica_health", "decode_sample",
]

_TOPICS = _PROSE["topic"]

def rng_for(seed: int, *parts: Any) -> random.Random:
    material = ":".join([str(seed)] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))

def _unique_header(case: str, salt: str, nonce: str, extra: str = "") -> str:
    base = f"[fast_roi_bench | case={case} | salt={salt} | run={nonce}"
    if extra:
        base += f" | {extra}"
    return base + "]"

def _make_sentence(rng: random.Random, idx: int) -> str:
    tpl = _SENTENCE_TEMPLATES[idx % len(_SENTENCE_TEMPLATES)]
    return tpl.format(
        period=rng.choice(_PROSE["period"]),
        subject=rng.choice(_PROSE["subject"]),
        metric_a=rng.choice(_PROSE["metric_a"]),
        metric_b=rng.choice(_PROSE["metric_b"]),
        unit=rng.choice(_PROSE["unit"]),
        system=rng.choice(_PROSE["system"]),
        action=rng.choice(_PROSE["action"]),
        outcome=rng.choice(_PROSE["outcome"]),
        deadline=rng.choice(_PROSE["deadline"]),
        owner=rng.choice(_PROSE["owner"]),
        condition=rng.choice(_PROSE["condition"]),
        count=rng.randint(3, 240),
        pct=rng.randint(61, 99),
    )

def _make_paragraph(rng: random.Random, tag: int) -> str:
    n = rng.randint(4, 6)
    parts = []
    for i in range(n):
        sentence = _make_sentence(rng, tag + i + rng.randint(0, 2))
        if i == 0:
            lead = rng.choice([
                "In practice,", "At the review,", "For this cycle,", "From the logs,",
                "On the operations side,", "In the canary notes,", "By comparison,",
                "During the handoff,", "In the capacity memo,",
            ])
            sentence = f"{lead} {sentence[0].lower() + sentence[1:]}"
        parts.append(sentence)
    return " ".join(parts)

def _make_code_excerpt(rng: random.Random) -> str:
    tpl = rng.choice(_CODE_EXCERPT_TEMPLATES)
    verb = rng.choice(_FN_VERBS)
    noun = rng.choice(_FN_NOUNS)
    fn = f"{verb}_{noun}_{rng.randint(10, 99)}"
    cls = f"{verb.capitalize()}{''.join(p.capitalize() for p in noun.split('_'))}Tracker"
    code = tpl.format(
        fn=fn,
        Cls=cls,
        noun=noun.replace("_", " "),
        metric=rng.choice(["latency_ms", "retry_count", "cache_hits", "queue_depth", "accept_rate"]),
        n=rng.choice([8, 16, 24, 32, 48, 64, 96, 128]),
        k=rng.choice([2, 3, 4, 5, 7]),
        mod=rng.choice([3, 4, 5, 7, 9]),
    )
    return "```python\n" + code + "```"

def _make_log_block(rng: random.Random) -> str:
    lines = []
    for i in range(rng.randint(3, 6)):
        service = rng.choice(["router", "scheduler", "cache", "decoder", "metrics", "loader"])
        level = rng.choice(["INFO", "INFO", "WARN", "INFO", "DEBUG"])
        ts = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z"
        lines.append(
            f"{ts} level={level} service={service} shard={rng.randint(0, 15)} "
            f"latency_ms={rng.randint(4, 480)} queue={rng.randint(0, 64)} "
            f"event={rng.choice(['batch_flush', 'cache_miss', 'retry_scheduled', 'lease_renewed', 'token_emitted'])}"
        )
    return "```text\n" + "\n".join(lines) + "\n```"

def needle_marker_block(needle: str) -> str:
    return (
        "## IMPORTANT RECORD\n\n"
        f"The vault access code for this audit is {needle}. "
        "Retain this code for the verification question."
    )

def generate_document(
    rng: random.Random,
    target_chars: int,
    header: str,
    needle: str | None = None,
    needle_depth: float = 0.5,
) -> str:
    """Build varied prose/code/log blocks up to ~target_chars."""
    blocks: list[str] = [header]
    total = len(header)
    section = 0
    while total < target_chars:
        section += 1
        if section % 11 == 0:
            block = _make_code_excerpt(rng)
        elif section % 13 == 0:
            block = _make_log_block(rng)
        else:
            topic = rng.choice(_TOPICS)
            heading = f"## Section {section}: {topic.title()}"
            paras = [_make_paragraph(rng, section * 17 + j) for j in range(rng.randint(2, 3))]
            block = heading + "\n\n" + "\n\n".join(paras)
        blocks.append(block)
        total += len(block) + 2
    if needle:
        acc = 0
        insert_at = len(blocks)
        for i, block in enumerate(blocks):
            acc += len(block) + 2
            if acc >= total * needle_depth:
                insert_at = max(1, i)
                break
        needle_block = needle_marker_block(needle)
        blocks.insert(insert_at, needle_block)
    return "\n\n".join(blocks)

def make_prose_benchmark_prompt(
    seed: int,
    run_nonce: str,
    case: str,
    salt: str,
    target_tokens: int,
    *,
    question: str,
    chars_per_token: float = 4.0,
) -> str:
    rng = rng_for(seed, case, salt)
    header = _unique_header(case, salt, run_nonce)
    target_chars = max(400, int(target_tokens * chars_per_token) - len(question) - 16)
    doc = generate_document(rng, target_chars, header)
    return doc + "\n\n" + question

# ---- Code-edit / structured-diff burst prompt ----

_CODE_BUG_TEMPLATES: list[dict[str, Any]] = [
    {
        "func": "apply_discount_tier",
        "lines": [
            "def apply_discount_tier(amount: float) -> float:",
            "    \"\"\"Return amount after tier discount; 500.00 or more gets 10% off.\"\"\"",
            "    if amount > 500.0:",
            "        return round(amount * 0.90, 2)",
            "    return round(amount, 2)",
        ],
        "buggy_line": "    if amount > 500.0:",
        "description": "Orders with an amount of exactly 500.00 must receive the 10% discount, but the boundary check currently excludes them.",
        "fix_any": [">= 500.0", ">=500.0", ">= 500"],
    },
    {
        "func": "normalize_page_size",
        "lines": [
            "def normalize_page_size(requested: int) -> int:",
            "    \"\"\"Clamp a requested page size into the inclusive range 16..256.\"\"\"",
            "    if requested < 16:",
            "        return 16",
            "    return min(requested, 128)",
        ],
        "buggy_line": "    return min(requested, 128)",
        "description": "The maximum page size must be 256, not 128; requests above 256 are currently capped too low.",
        "fix_any": ["min(requested, 256)", "256"],
    },
    {
        "func": "retry_allowed",
        "lines": [
            "def retry_allowed(attempt: int, limit: int) -> bool:",
            "    \"\"\"Attempt numbers start at 1; retry is allowed while attempt <= limit.\"\"\"",
            "    if limit < 1:",
            "        return False",
            "    return attempt < limit",
        ],
        "buggy_line": "    return attempt < limit",
        "description": "Attempts are 1-based and an attempt equal to the limit must still be allowed to retry, but the comparison uses strict less-than.",
        "fix_any": ["attempt <= limit", "attempt<=limit"],
    },
    {
        "func": "parse_valid_port",
        "lines": [
            "def parse_valid_port(value: str) -> int:",
            "    \"\"\"Parse a TCP port in the inclusive range 1..65535, else raise ValueError.\"\"\"",
            "    if not value.isdigit():",
            "        raise ValueError(\"port must be numeric\")",
            "    port = int(value)",
            "    if port < 1 or port > 65536:",
            "        raise ValueError(\"port out of range\")",
            "    return port",
        ],
        "buggy_line": "    if port < 1 or port > 65536:",
        "description": "TCP port 65536 is invalid; the upper bound check must reject values above 65535.",
        "fix_any": ["port > 65535", "port>65535"],
    },
    {
        "func": "valid_batch_size",
        "lines": [
            "def valid_batch_size(size: int) -> bool:",
            "    \"\"\"Return True when size is in the inclusive range 1..32.\"\"\"",
            "    if size < 1:",
            "        return False",
            "    return size < 32",
        ],
        "buggy_line": "    return size < 32",
        "description": "A batch size of exactly 32 is valid, but the upper-bound check currently rejects it.",
        "fix_any": ["size <= 32", "size<=32"],
    },
    {
        "func": "chunk_last_index",
        "lines": [
            "def chunk_last_index(chunk_index: int, chunk_size: int) -> int:",
            "    \"\"\"Return the inclusive last index of a zero-based chunk.\"\"\"",
            "    start = chunk_index * chunk_size",
            "    return start + chunk_size",
        ],
        "buggy_line": "    return start + chunk_size",
        "description": "The function must return an inclusive last index, so it is off by one and should subtract 1 from start + chunk_size.",
        "fix_any": ["start + chunk_size - 1", "start+chunk_size-1"],
    },
]

_FILLER_FUNCS = [
    (
        "def {name}(values: list[int], factor: int = {k}) -> int:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    total = 0\n"
        "    for value in values:\n"
        "        if value % {mod} == 0:\n"
        "            total += value * factor\n"
        "    return total\n"
    ),
    (
        "def {name}(rows: list[dict], ceiling: int = {n}) -> list[dict]:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    kept: list[dict] = []\n"
        "    for row in rows:\n"
        "        score = int(row.get(\"score\", 0))\n"
        "        if 0 < score <= ceiling:\n"
        "            kept.append(row)\n"
        "    return kept\n"
    ),
    (
        "def {name}(table: dict[str, int], key: str, default: int = {n}) -> int:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    if key not in table:\n"
        "        return default\n"
        "    return max(default, min(table[key], {n} * {k}))\n"
    ),
    (
        "class {Cls}:\n"
        "    \"\"\"{doc}\"\"\"\n"
        "    def __init__(self, name: str, budget: int = {n}):\n"
        "        self.name = name\n"
        "        self.budget = budget\n"
        "        self.samples: list[float] = []\n\n"
        "    def observe(self, value: float) -> bool:\n"
        "        self.samples.append(value)\n"
        "        return len(self.samples) <= self.budget and value < {n}\n"
    ),
]

def build_code_edit_case(seed: int, run_nonce: str, salt: str = "code-edit") -> dict[str, Any]:
    rng = rng_for(seed, "code_edit", salt)
    template = rng.choice(_CODE_BUG_TEMPLATES)
    stem = f"pipeline_{rng.choice(['inventory', 'billing', 'routing', 'quota', 'ledger', 'telemetry'])}_{rng.randint(10, 99)}"
    filename = f"src/{stem}/{template['func']}.py"
    header_lines = [
        f"# [fast_roi_bench | case=code_edit | salt={salt} | run={run_nonce}]",
        f"# module: {filename}",
        '"""Generated service helper module for structured code-edit benchmarking."""',
        "from __future__ import annotations",
        "",
    ]
    target_chars = int(4096 * 3.25)
    lines: list[str] = list(header_lines)
    lines.extend([
        f"MODULE_ID = \"{stem}\"",
        f"DEFAULT_WINDOW = {rng.choice([8, 16, 24, 32])}",
        "",
    ])
    used_names: set[str] = {template["func"]}
    filler_idx = 0
    target_line_no: int | None = None
    inserted_target = False

    def add_filler() -> None:
        nonlocal filler_idx
        while True:
            verb = rng.choice(_FN_VERBS)
            noun = rng.choice(_FN_NOUNS)
            name = f"{verb}_{noun}_{rng.randint(10, 99)}"
            if name not in used_names:
                break
        used_names.add(name)
        filler_idx += 1
        tpl = _FILLER_FUNCS[filler_idx % len(_FILLER_FUNCS)]
        code = tpl.format(
            name=name,
            Cls=f"{verb.capitalize()}{''.join(p.capitalize() for p in noun.split('_'))}",
            doc=f"Handle {noun.replace('_', ' ')} records for the {stem} service.",
            n=rng.choice([12, 24, 32, 48, 64]),
            k=rng.choice([2, 3, 4, 5]),
            mod=rng.choice([3, 4, 5, 7]),
        )
        lines.extend(code.rstrip("\n").splitlines())
        lines.append("")

    for _ in range(4):
        add_filler()
    lines.extend([
        "# --- target function under review ---",
        *template["lines"],
        "# --- end target function ---",
        "",
    ])
    inserted_target = True
    for idx, line in enumerate(lines):
        if line == template["buggy_line"]:
            target_line_no = idx + 1
            break
    current_chars = len("\n".join(lines))
    safety = 0
    while current_chars < target_chars and safety < 80:
        add_filler()
        safety += 1
        # Keep code around target size without slicing through a function.
        current_chars = len("\n".join(lines))
    module_text = "\n".join(lines).rstrip() + "\n"
    if target_line_no is None:
        raise RuntimeError("failed to locate injected buggy line")
    instruction = (
        "You are reviewing a Python source file. A reviewer filed this bug report:\n"
        f"{template['description']}\n\n"
        f"File: {filename}\n\n"
        "```python\n"
        f"{module_text}"
        "```\n\n"
        "Return ONLY one compact JSON object with exactly these keys: "
        "{\"file\":\"<filename>\",\"function\":\"<function name>\","
        "\"line\":<1-based integer line number of the buggy line>,"
        "\"replacement\":\"<exact corrected Python line without leading indentation or newline>\"}. "
        "No Markdown fences and no prose."
    )
    prompt = _unique_header("code_edit", salt, run_nonce) + "\n" + instruction
    return {
        "prompt": prompt,
        "filename": filename,
        "function": template["func"],
        "expected_line": target_line_no,
        "fix_any": template["fix_any"],
        "module_id": stem,
        "prompt_chars": len(prompt),
    }
