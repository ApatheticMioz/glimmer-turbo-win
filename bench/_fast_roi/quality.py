"""Tool-use quality scenarios, evaluation and smoke-quality section."""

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

from .client import chat_completion, merge_request_extra, summarize_req
from .code_edit import extract_json_object
from .core import rnum, sha256_text
from .report import Recorder

# ============================================================================
# Quality / tool-call smoke scenarios
# ============================================================================

def _fn_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }

def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, separators=(",", ":"))},
    }

def _system_quality() -> str:
    return (
        "You are Muse, a careful repository operations assistant. When current data or an edit is "
        "requested, call the provided tool exactly once with valid JSON arguments. Never answer from "
        "memory, never emit placeholder text such as \"x\", and never wrap tool arguments in prose."
    )

def build_quality_scenarios() -> list[dict[str, Any]]:
    system = _system_quality()
    scenarios: list[dict[str, Any]] = []

    # 1. Weather follow-up.
    weather_tool = _fn_tool(
        "get_weather",
        "Get current weather for a city.",
        {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        ["city", "unit"],
    )
    scenarios.append({
        "id": "weather_followup",
        "tool_name": "get_weather",
        "tools": [weather_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Get the current weather in Paris in Celsius for the travel risk brief."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_w1", "get_weather", {"city": "Paris", "unit": "c"})]},
            {"role": "tool", "tool_call_id": "call_w1", "content": "{\"city\":\"Paris\",\"temperature\":18,\"unit\":\"c\",\"condition\":\"partly cloudy\"}"},
            {"role": "assistant", "content": "Paris is currently 18C and partly cloudy."},
            {"role": "user", "content": "The Tokyo review was moved to Saturday. Fetch the current weather for Tokyo in Fahrenheit so I can compare both cities. Call get_weather now."},
        ],
        "custom": lambda a: str(a.get("city", "")).strip().lower() == "tokyo"
        and str(a.get("unit", "")).strip().lower() in ("f", "fahrenheit"),
        "expect": "get_weather(city=Tokyo, unit=f)",
    })

    # 2. Read-file follow-up.
    read_tool = _fn_tool(
        "read_file",
        "Read an inclusive line range from a repository file.",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path", "start_line", "end_line"],
    )
    scenarios.append({
        "id": "read_file_followup",
        "tool_name": "read_file",
        "tools": [read_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Open src/cache/lru.py lines 1 through 40."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_r1", "read_file", {"path": "src/cache/lru.py", "start_line": 1, "end_line": 40})]},
            {"role": "tool", "tool_call_id": "call_r1", "content": "Lines 1-40 define class LRUCache with __init__, get, put, and _evict; counters are not updated in this range."},
            {"role": "assistant", "content": "The first 40 lines define LRUCache and its eviction helper, but not the counter update."},
            {"role": "user", "content": "Now inspect lines 41 through 90 of the same file to find where eviction counters are updated. Call read_file with the same path."},
        ],
        "custom": lambda a: str(a.get("path", "")).strip().replace("\\", "/").endswith("src/cache/lru.py")
        and a.get("start_line") == 41 and a.get("end_line") == 90,
        "expect": "read_file(path=src/cache/lru.py, start_line=41, end_line=90)",
    })

    # 3. Search refine follow-up.
    search_tool = _fn_tool(
        "search_repo",
        "Search repository text with a query scoped to a path.",
        {
            "query": {"type": "string"},
            "path": {"type": "string"},
            "max_results": {"type": "integer"},
        },
        ["query", "path", "max_results"],
    )
    scenarios.append({
        "id": "search_repo_refine",
        "tool_name": "search_repo",
        "tools": [search_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Search the repository for DraftAcceptCounter."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_s1", "search_repo", {"query": "DraftAcceptCounter", "path": "services", "max_results": 20})]},
            {"role": "tool", "tool_call_id": "call_s1", "content": "3 matches: services/scheduler/counters.py:14, services/scheduler/counters.py:67, docs/metrics.md:102"},
            {"role": "assistant", "content": "There are two implementation matches under services/scheduler and one doc mention."},
            {"role": "user", "content": "Narrow that down: search only under services/scheduler for the exact symbol DraftAcceptCounter, returning at most 12 matches. Call search_repo."},
        ],
        "custom": lambda a: "draftacceptcounter" in str(a.get("query", "")).lower()
        and str(a.get("path", "")).strip().strip("/").replace("\\", "/").rstrip("/").endswith("services/scheduler")
        and a.get("max_results") == 12,
        "expect": "search_repo(query=DraftAcceptCounter, path=services/scheduler, max_results=12)",
    })

    # 4. Calendar creation follow-up.
    cal_tool = _fn_tool(
        "create_calendar_event",
        "Create a calendar event with ISO-8601 start/end timestamps and attendees.",
        {
            "title": {"type": "string"},
            "start_iso": {"type": "string"},
            "end_iso": {"type": "string"},
            "attendees": {"type": "array", "items": {"type": "string"}},
        },
        ["title", "start_iso", "end_iso", "attendees"],
    )
    def cal_custom(a: dict[str, Any]) -> bool:
        title = str(a.get("title", "")).lower()
        start = str(a.get("start_iso", ""))
        end = str(a.get("end_iso", ""))
        att = [str(x).lower() for x in a.get("attendees", [])] if isinstance(a.get("attendees"), list) else []
        return (
            "phase gate review" in title
            and "2026-07-14" in start and "15:30" in start
            and "2026-07-14" in end and "16:15" in end
            and "maya@example.com" in att and "dev@example.com" in att
        )
    scenarios.append({
        "id": "calendar_followup",
        "tool_name": "create_calendar_event",
        "tools": [cal_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Schedule the daily sync on 2026-07-13 from 09:00 to 09:15 UTC and invite maya@example.com."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_c1", "create_calendar_event", {"title": "Daily Sync", "start_iso": "2026-07-13T09:00:00Z", "end_iso": "2026-07-13T09:15:00Z", "attendees": ["maya@example.com"]})]},
            {"role": "tool", "tool_call_id": "call_c1", "content": "{\"event_id\":\"evt_1001\",\"status\":\"created\"}"},
            {"role": "assistant", "content": "Created the Daily Sync for 2026-07-13 at 09:00 UTC."},
            {"role": "user", "content": "Schedule a new event titled 'Phase Gate Review' on 2026-07-14 from 15:30 to 16:15 UTC. Invite maya@example.com and dev@example.com. Call create_calendar_event with exact ISO timestamps."},
        ],
        "custom": cal_custom,
        "expect": "create_calendar_event(Phase Gate Review, 2026-07-14T15:30..16:15, both invitees)",
    })

    # 5. SQL follow-up.
    sql_tool = _fn_tool(
        "run_sql",
        "Run a read-only analytical SQL query with a row cap.",
        {
            "query": {"type": "string"},
            "max_rows": {"type": "integer"},
        },
        ["query", "max_rows"],
    )
    def sql_custom(a: dict[str, Any]) -> bool:
        q = str(a.get("query", "")).lower()
        return (
            "bench_runs" in q and "decode_tps" in q
            and "group by" in q and "order by" in q and "limit" in q
            and "2026-01-01" in q
            and any(tok in q for tok in ("avg(", "average(", "mean("))
            and a.get("max_rows") == 25
        )
    scenarios.append({
        "id": "run_sql_followup",
        "tool_name": "run_sql",
        "tools": [sql_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Count all bench_runs rows per engine."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_q1", "run_sql", {"query": "SELECT engine, COUNT(*) AS runs FROM bench_runs GROUP BY engine", "max_rows": 10})]},
            {"role": "tool", "tool_call_id": "call_q1", "content": "engine=baseline runs=42; engine=candidate runs=39"},
            {"role": "assistant", "content": "Baseline has 42 runs and candidate has 39."},
            {"role": "user", "content": "Run one more query on table bench_runs: for each engine, return the average decode_tps and the row count for runs since 2026-01-01, grouped by engine, ordered by average decode_tps descending, with a LIMIT of 10. Cap the tool's max_rows at 25. Call run_sql."},
        ],
        "custom": sql_custom,
        "expect": "run_sql(avg(decode_tps)+count, since 2026-01-01, group/order/limit 10, max_rows=25)",
    })

    # 6. Patch-file follow-up with two tools available.
    patch_tool = _fn_tool(
        "patch_file",
        "Apply a precise text replacement to a repository file.",
        {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        ["path", "old_text", "new_text"],
    )
    read_tool2 = _fn_tool(
        "read_file",
        "Read an inclusive line range from a repository file.",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path", "start_line", "end_line"],
    )
    def patch_custom(a: dict[str, Any]) -> bool:
        return (
            str(a.get("path", "")).strip().replace("\\", "/").endswith("src/scheduler/backoff.py")
            and "max_retries = 3" in str(a.get("old_text", ""))
            and "max_retries = 5" in str(a.get("new_text", ""))
        )
    scenarios.append({
        "id": "patch_file_followup",
        "tool_name": "patch_file",
        "tools": [read_tool2, patch_tool],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Read src/scheduler/backoff.py lines 1 through 30."},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call("call_p1", "read_file", {"path": "src/scheduler/backoff.py", "start_line": 1, "end_line": 30})]},
            {"role": "tool", "tool_call_id": "call_p1", "content": "def retry_delay_ms(attempt):\\n    max_retries = 3\\n    delay = min(2000, 100 * (2 ** attempt))\\n    return delay if attempt < max_retries else -1"},
            {"role": "assistant", "content": "The file defines retry_delay_ms with a retry ceiling of 3."},
            {"role": "user", "content": "Increase the retry ceiling in src/scheduler/backoff.py by replacing the exact line `max_retries = 3` with `max_retries = 5`. Apply the edit with patch_file."},
        ],
        "custom": patch_custom,
        "expect": "patch_file(path=src/scheduler/backoff.py, old=max_retries = 3, new=max_retries = 5)",
    })
    return scenarios

_PLACEHOLDER_X_RE = re.compile(r"^(?:x+|X+|<x+>|\$\{x+\}|placeholder)$", re.I)

_RAW_X_VALUE_RE = re.compile(r":\s*\"x+\"\s*(?=[,}])", re.I)

def _find_placeholder_x(obj: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        if _PLACEHOLDER_X_RE.match(obj.strip()):
            found.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_find_placeholder_x(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_placeholder_x(v, f"{path}[{i}]"))
    return found

def _normalize_tool_calls(raw_calls: list[Any], source: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
        args: Any = None
        json_ok = False
        raw_args_str = ""
        if isinstance(raw_args, dict):
            args = raw_args
            json_ok = True
            raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str):
            raw_args_str = raw_args
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args = parsed
                    json_ok = True
            except Exception:
                json_ok = False
        calls.append({
            "index": idx,
            "source": source,
            "name": name if isinstance(name, str) else ("" if name is None else str(name)),
            "raw_args": raw_args_str,
            "args": args,
            "json_ok": json_ok,
        })
    return calls

def _validate_schema_args(args: Any, tool: dict[str, Any]) -> tuple[bool, list[str]]:
    if not isinstance(args, dict):
        return False, ["arguments_not_object"]
    params = tool.get("function", {}).get("parameters", {})
    props = params.get("properties", {}) if isinstance(params, dict) else {}
    required = params.get("required", []) if isinstance(params, dict) else []
    issues: list[str] = []
    for req in required:
        if req not in args:
            issues.append(f"missing:{req}")
    for key, val in args.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue
        typ = spec.get("type")
        if typ == "string":
            if not isinstance(val, str):
                issues.append(f"type:{key}:string")
            elif key in required and not val.strip():
                issues.append(f"empty:{key}")
        elif typ == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                issues.append(f"type:{key}:integer")
        elif typ == "number":
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                issues.append(f"type:{key}:number")
        elif typ == "array":
            if not isinstance(val, list):
                issues.append(f"type:{key}:array")
            else:
                item_type = spec.get("items", {}).get("type") if isinstance(spec.get("items"), dict) else None
                if item_type == "string" and not all(isinstance(x, str) for x in val):
                    issues.append(f"type:{key}:array[string]")
        elif typ == "boolean":
            if not isinstance(val, bool):
                issues.append(f"type:{key}:boolean")
        if "enum" in spec and val not in spec["enum"]:
            enum_ok = False
            if isinstance(val, str):
                enum_ok = any(isinstance(e, str) and e.lower() == val.lower() for e in spec["enum"])
            if not enum_ok:
                issues.append(f"enum:{key}")
    return len(issues) == 0, issues

def evaluate_tool_response(req: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    source = "message.tool_calls"
    raw_calls = req.get("tool_calls") if isinstance(req.get("tool_calls"), list) else []
    if not raw_calls:
        content = req.get("content") or ""
        obj, _ = extract_json_object(content)
        if isinstance(obj, dict):
            if isinstance(obj.get("tool_calls"), list):
                raw_calls = obj["tool_calls"]
                source = "content_json.tool_calls"
            elif "name" in obj and "arguments" in obj:
                raw_calls = [obj]
                source = "content_json"
    calls = _normalize_tool_calls(raw_calls, source)
    placeholder_paths: list[str] = []
    for c in calls:
        placeholder_paths.extend(_find_placeholder_x(c.get("name", ""), f"call[{c['index']}].name"))
        if c["args"] is not None:
            placeholder_paths.extend(_find_placeholder_x(c["args"], f"call[{c['index']}].arguments"))
        else:
            if _RAW_X_VALUE_RE.search(c.get("raw_args") or ""):
                placeholder_paths.append(f"call[{c['index']}].arguments(raw x-value)")
            if _PLACEHOLDER_X_RE.match((c.get("raw_args") or "").strip()):
                placeholder_paths.append(f"call[{c['index']}].arguments(raw)")
    tool_map = {t["function"]["name"]: t for t in scenario["tools"]}
    expected = scenario["tool_name"]
    best: dict[str, Any] | None = None
    valid_flags: list[bool] = []
    for c in calls:
        args = c["args"]
        schema_ok, schema_issues = (False, ["json_not_parsed"])
        if isinstance(args, dict) and expected in tool_map:
            schema_ok, schema_issues = _validate_schema_args(args, tool_map[expected])
        custom_ok = False
        if isinstance(args, dict):
            try:
                custom_ok = bool(scenario["custom"](args))
            except Exception:
                custom_ok = False
        name_ok = c["name"] == expected
        valid = bool(name_ok and c["json_ok"] and schema_ok and custom_ok)
        valid_flags.append(valid)
        info = {
            "name": c["name"],
            "name_ok": name_ok,
            "json_ok": c["json_ok"],
            "schema_ok": schema_ok,
            "schema_issues": schema_issues,
            "semantic_ok": custom_ok,
            "args": args,
            "valid": valid,
        }
        if best is None or (info["valid"] and not best["valid"]):
            best = info
    any_valid_call = any(valid_flags)
    no_placeholder = len(placeholder_paths) == 0
    return {
        "scenario_id": scenario["id"],
        "expected": scenario["expect"],
        "ok": bool(req.get("ok")),
        "error": req.get("error"),
        "tool_call_present": len(calls) > 0,
        "source": source if calls else None,
        "best_call": best,
        "call_count": len(calls),
        "json_ok": bool(best and best["json_ok"]),
        "schema_ok": bool(best and best["schema_ok"]),
        "semantic_ok": bool(best and best["semantic_ok"]),
        "placeholder_x_paths": placeholder_paths,
        "placeholder_ok": no_placeholder,
        "valid": bool(any_valid_call and no_placeholder),
        "finish_reason": req.get("finish_reason"),
        "content_head": (req.get("content") or "")[:300],
        "reasoning_head": (req.get("reasoning") or "")[:200],
        "metrics": req.get("metrics") or {},
        "wall_ms": rnum(req.get("wall_ms"), 2),
    }

GREEDY_FIXTURE_PROMPT = (
    "Solve this arithmetic problem carefully and show brief reasoning, then end with FINAL=<integer>.\n\n"
    "A warehouse starts with 37 crates. It receives 6 shipments of 14 crates each, then ships out "
    "45 crates, then receives 3 more shipments of 9 crates each, and finally ships out 18 crates. "
    "How many crates remain? End with FINAL=<integer>."
)

GREEDY_FIXTURE_EXPECTED = 85

def section_quality_smoke(rec: Recorder, args: argparse.Namespace, run_nonce: str) -> dict[str, Any]:
    scenarios = build_quality_scenarios()
    no_think = bool(getattr(args, "no_think_quality", True))
    quality_extra = merge_request_extra(args.extra, no_think=no_think)
    run_prefix = f"[fast_roi_bench | case=quality | run={run_nonce}]\n"
    results: list[dict[str, Any]] = []
    for sc in scenarios:
        messages: list[dict[str, Any]] = []
        for m in sc["messages"]:
            m2 = dict(m)
            if m2.get("role") == "system":
                m2["content"] = run_prefix + str(m2.get("content", ""))
            messages.append(m2)
        req = chat_completion(
            args._base_url,
            args.model,
            messages,
            max_tokens=192,
            timeout=args.timeout,
            temperature=0.0,
            tools=sc["tools"],
            tool_choice="auto",
            extra=quality_extra,
        )
        ev = evaluate_tool_response(req, sc)
        ev["request"] = summarize_req(req, head_len=300)
        ev["chat_template_kwargs"] = quality_extra.get("chat_template_kwargs") if quality_extra else None
        results.append(ev)
        if not req.get("ok"):
            rec.note_error(f"quality.{sc['id']}", req.get("error"))
        rec.save()

    greedy_runs: list[dict[str, Any]] = []
    for rep in range(2):
        req = chat_completion(
            args._base_url,
            args.model,
            [{"role": "user", "content": GREEDY_FIXTURE_PROMPT}],
            max_tokens=96,
            timeout=args.timeout,
            temperature=0.0,
            extra=quality_extra,
        )
        content = req.get("content") or ""
        reasoning = req.get("reasoning") or ""
        canonical = json.dumps(
            {"content": content.strip(), "reasoning": reasoning.strip()},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        combined = content + "\n" + reasoning
        answer_ok = bool(
            re.search(r"FINAL\s*=\s*85\b", combined, flags=re.I)
            or re.search(r"(?<![0-9])85(?![0-9])", content)
        )
        greedy_runs.append({
            "repeat": rep,
            "ok": bool(req.get("ok")),
            "error": req.get("error"),
            "hash": digest,
            "content_hash": sha256_text(content),
            "reasoning_hash": sha256_text(reasoning),
            "answer_ok": answer_ok,
            "content_head": content[:300],
            "reasoning_head": reasoning[:200],
            "request": summarize_req(req, head_len=200),
        })
        if not req.get("ok"):
            rec.note_error("quality.greedy_fixture", req.get("error"))
    hash_stable = bool(
        len(greedy_runs) == 2
        and greedy_runs[0]["hash"] == greedy_runs[1]["hash"]
        and greedy_runs[0]["ok"] and greedy_runs[1]["ok"]
    )
    greedy_answer_ok = bool(any(r["answer_ok"] for r in greedy_runs))
    n_total = len(results)
    valid_count = sum(1 for r in results if r["valid"])
    json_count = sum(1 for r in results if r["json_ok"] and r["schema_ok"])
    schema_count = sum(1 for r in results if r["schema_ok"])
    placeholder_count = sum(len(r["placeholder_x_paths"]) for r in results)
    all_tools_ok = valid_count == n_total and placeholder_count == 0 and n_total == 6
    metrics: dict[str, Any] = {
        "tool_scenarios_total": n_total,
        "tool_calls_valid_count": valid_count,
        "tool_calls_valid_pct": rnum(100.0 * valid_count / n_total, 2) if n_total else None,
        "tool_json_schema_valid_count": json_count,
        "tool_json_schema_valid_pct": rnum(100.0 * json_count / n_total, 2) if n_total else None,
        "tool_schema_valid_count": schema_count,
        "placeholder_x_count": placeholder_count,
        "all_tools_ok": 1 if all_tools_ok else 0,
        "greedy_repeat_stable": 1 if hash_stable else 0,
        "greedy_answer_ok": 1 if greedy_answer_ok else 0,
        "greedy_hash": greedy_runs[0]["hash"] if greedy_runs else None,
        "greedy_content_hash": greedy_runs[0]["content_hash"] if greedy_runs else None,
    }
    return {
        "description": (
            "6 multi-turn tool-call integrity checks (valid JSON, schema, semantic args, zero 'x' "
            "placeholder corruption; 192 tokens, no_think) + deterministic greedy arithmetic hash "
            "fixture (2 repeats, 96 tokens, no_think)."
        ),
        "no_think": no_think,
        "max_tokens_tools": 192,
        "max_tokens_greedy": 96,
        "max_tokens": 192,
        "scenarios": results,
        "valid_count": valid_count,
        "scenarios_total": n_total,
        "placeholder_x_count": placeholder_count,
        "all_tools_ok": all_tools_ok,
        "greedy_fixture": {
            "prompt": GREEDY_FIXTURE_PROMPT,
            "expected_final": GREEDY_FIXTURE_EXPECTED,
            "max_tokens": 96,
            "temperature": 0.0,
            "no_think": no_think,
            "hash_scope": "sha256(canonical JSON of stripped content + reasoning_content)",
            "runs": greedy_runs,
            "hash": greedy_runs[0]["hash"] if greedy_runs else None,
            "repeat_hash_stable": hash_stable,
            "answer_ok": greedy_answer_ok,
        },
        "metrics": metrics,
    }
