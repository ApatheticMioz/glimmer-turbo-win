#!/usr/bin/env python3
"""SSE streaming conformance probe: validates Content-Type, chunk JSON schema,
[DONE], finish_reason, usage, zero control-token leaks, and tool-call JSON validity."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request

CONTROL_LEAK_RE = re.compile(r"<atem:|<\|(?:im_start|im_end|endoftext|tool_call)\|?>", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18030")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with a short three-item list of prime numbers, one number per line."}],
        "max_tokens": args.max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.tools:
        payload["messages"] = [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}]
        payload["tools"] = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }]
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    chunks = 0
    text = []
    reasoning = []
    tool_parts = {}
    usage = None
    finish_reason = None
    done = False
    first = None
    parse_errors = []
    content_type = ""

    with urllib.request.urlopen(req, timeout=1800) as r:
        content_type = r.headers.get("Content-Type", "")
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            try:
                obj = json.loads(data)
            except Exception as e:
                parse_errors.append(f"malformed json: {e}: {data[:120]}")
                continue
            if not isinstance(obj, dict) or "choices" not in obj:
                parse_errors.append(f"invalid chunk schema: {data[:120]}")
                continue
            chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                d = ch.get("delta") or {}
                if d.get("content"):
                    if first is None:
                        first = time.perf_counter() - t0
                    text.append(d["content"])
                if d.get("reasoning_content") or d.get("reasoning"):
                    if first is None:
                        first = time.perf_counter() - t0
                    reasoning.append(d.get("reasoning_content") or d.get("reasoning"))
                for tc in d.get("tool_calls") or []:
                    if first is None:
                        first = time.perf_counter() - t0
                    idx = tc.get("index", 0)
                    st = tool_parts.setdefault(idx, {"id": tc.get("id") or "", "name": "", "arguments": ""})
                    if tc.get("id") and not st["id"]:
                        st["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    st["name"] += fn.get("name") or ""
                    st["arguments"] += fn.get("arguments") or ""

    wall = time.perf_counter() - t0
    full_text = "".join(text)
    full_reasoning = "".join(reasoning)
    leaks = CONTROL_LEAK_RE.findall(full_text + "\n" + full_reasoning)

    tools_valid = True
    if args.tools:
        tools_valid = False
        if tool_parts:
            for st in tool_parts.values():
                try:
                    parsed_args = json.loads(st["arguments"] or "{}")
                except Exception:
                    parsed_args = None
                if st["name"] == "get_weather" and isinstance(parsed_args, dict) and parsed_args.get("city"):
                    tools_valid = True

    sse_ctype_ok = "text/event-stream" in content_type.lower()
    ok = (
        sse_ctype_ok
        and done
        and not parse_errors
        and chunks > 1
        and finish_reason is not None
        and len(leaks) == 0
        and (len(full_text) > 0 or (args.tools and tools_valid))
    )
    rec = {
        "model": args.model,
        "stream": True,
        "content_type": content_type,
        "sse_ctype_ok": sse_ctype_ok,
        "done_marker": done,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "parse_errors": parse_errors,
        "control_leaks": leaks,
        "ttft_s": round(first or 0, 3),
        "wall_s": round(wall, 3),
        "usage": usage,
        "text": full_text[:1000],
        "tool_calls": tool_parts,
        "tools_mode": args.tools,
        "tools_valid": tools_valid,
        "ok": ok,
    }
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
