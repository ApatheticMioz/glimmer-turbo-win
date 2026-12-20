#!/usr/bin/env python3
"""Agentic tool-loop benchmark for a running llama-server (production sampling).

Builds a long cached prefix from a user-supplied transcript (or a synthetic filler),
then runs cached turns with tool results. Records server timings, tokens/step and
tool-call JSON validity; it stores no prompt/assistant text, only counts and hashes.

Example:
  python bench/agentic_loop.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b \
      --transcript-file path\\to\\transcript.txt --turns 6 --max-tokens 400 --out results/agentic.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command in the workspace",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Apply a patch to a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
                       "required": ["path", "patch"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
]

TOOL_OUTPUTS = [
    "ok: command completed with exit code 0",
    "diff applied; 2 files changed, 14 insertions(+), 3 deletions(-)",
    "tests: 8 passed, 0 failed",
    "read_file: found 42 lines; first line: package main",
    "bash: exit 0\nbuild completed successfully",
]


def synthetic_transcript(target_chars: int) -> str:
    """Deterministic filler resembling a long code/session transcript."""
    chunk = (
        "def handler_{i}(event: dict) -> int:\n"
        "    total = int(event.get('bytes', {s})) * 3\n"
        "    if total < 0:\n"
        "        raise ValueError('negative total')\n"
        "    return total & 0xFFFFFFFF\n\n"
    )
    parts, n = [], 0
    while sum(map(len, parts)) < target_chars:
        parts.append(chunk.format(i=n, s=(n * 13) % 997))
        n += 1
    return "".join(parts)[:target_chars]


def post(url: str, payload: dict, timeout: float) -> tuple[dict, float]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), time.perf_counter() - t0


def valid_tool_json(msg: dict) -> bool:
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return False
    try:
        for tc in tcs:
            args = json.loads(((tc.get("function") or {}).get("arguments") or "{}"))
            if not isinstance(args, dict):
                return False
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--transcript-file", default=None)
    ap.add_argument("--target-chars", type=int, default=300000)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.transcript_file:
        transcript = Path(args.transcript_file).read_text(encoding="utf-8", errors="replace")
    else:
        transcript = synthetic_transcript(args.target_chars)

    system = (
        "You are a coding agent working in a local repository. Use the provided tools to inspect, "
        "edit and test the code. Keep tool arguments valid JSON."
    )
    body = ("Here is a long session transcript for context:\n\n" + transcript +
            "\n\nTask: identify the three highest-risk implementation details in the transcript, "
            "propose tests for them, and use the tools as needed.")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": body}]
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    runs = []

    for turn in range(args.turns):
        payload = {
            "model": args.model, "messages": messages, "tools": TOOLS, "tool_choice": "auto",
            "reasoning_effort": args.reasoning_effort, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
            "min_p": args.min_p, "presence_penalty": 0.0, "seed": args.seed + turn,
            "stream": False, "cache_prompt": True,
        }
        o, wall = post(url, payload, args.timeout)
        t = o.get("timings") or {}
        u = o.get("usage") or {}
        ch = (o.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        tcs = msg.get("tool_calls") or []
        pn = t.get("predicted_n") or 0
        acc = t.get("draft_n_accepted") or 0
        pms = t.get("predicted_ms") or 0
        steps = pn - acc if pn > acc else None
        canon = json.dumps(msg, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        runs.append({
            "turn": turn, "wall_s": round(wall, 3), "usage": u, "timings": t,
            "finish": ch.get("finish_reason"), "tool_calls": len(tcs),
            "tool_valid_json": valid_tool_json(msg),
            "reason_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
            "content_chars": len(msg.get("content") or ""),
            "message_sha256": hashlib.sha256(canon).hexdigest(),
            "derived": {
                "steps_est": steps,
                "mean_tokens_per_step": round(pn / steps, 3) if steps else None,
                "step_ms": round(pms / steps, 2) if steps else None,
            },
        })
        am = {"role": "assistant", "content": msg.get("content") or ""}
        if tcs:
            am["tool_calls"] = tcs
        messages.append(am)
        if tcs:
            for i, tc in enumerate(tcs):
                messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                 "content": TOOL_OUTPUTS[(turn + i) % len(TOOL_OUTPUTS)]})
        else:
            messages.append({"role": "user",
                             "content": f"Continue; step {turn + 2}: inspect the next relevant file and report."})

    tot_n = sum((r["timings"].get("predicted_n") or 0) for r in runs)
    tot_ms = sum((r["timings"].get("predicted_ms") or 0) for r in runs)
    tot_acc = sum((r["timings"].get("draft_n_accepted") or 0) for r in runs)
    steps = tot_n - tot_acc
    out = {
        "method": "Agentic cached tool-loop benchmark; production sampling; server timings; "
                  "transcript supplied by caller or synthetic; no prompt/assistant text retained.",
        "config": {k: getattr(args, k) for k in ("model", "turns", "max_tokens", "seed", "temperature",
                                                   "top_p", "top_k", "min_p", "reasoning_effort")},
        "prompt_tokens_initial": runs[0]["usage"].get("prompt_tokens") if runs else None,
        "runs": runs,
        "aggregate": {
            "predicted_tokens": tot_n, "predicted_ms": round(tot_ms, 1),
            "decode_tps": round(1000.0 * tot_n / tot_ms, 2) if tot_ms else None,
            "mean_tokens_per_step": round(tot_n / steps, 3) if steps else None,
            "mean_step_ms": round(tot_ms / steps, 2) if steps else None,
            "valid_tool_json_turns": sum(1 for r in runs if r["tool_valid_json"]),
        },
    }
    p = Path(args.out)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["aggregate"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
