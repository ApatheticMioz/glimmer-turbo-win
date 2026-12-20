#!/usr/bin/env python3
"""Minimal SSE streaming probe: verifies OpenAI-compatible streaming chunks, [DONE], usage, and
optional tool-call streaming on a live endpoint."""
from __future__ import annotations
import argparse, json, sys, time, urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with a short three-item list of prime numbers, one number per line."}],
        "max_tokens": args.max_tokens,
        "temperature": 1.0, "top_p": 0.95, "top_k": 64, "stream": True,
    }
    if args.tools:
        payload["messages"] = [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}]
        payload["tools"] = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    chunks = 0
    text = []
    tool_parts = {}
    usage = None
    done = False
    first = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if first is None:
                first = time.perf_counter() - t0
            chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    text.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    st = tool_parts.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    st["name"] += fn.get("name") or ""
                    st["arguments"] += fn.get("arguments") or ""
    wall = time.perf_counter() - t0
    rec = {"model": args.model, "stream": True, "done_marker": done, "chunks": chunks,
           "ttft_s": round(first or 0, 3), "wall_s": round(wall, 3), "usage": usage,
           "text": "".join(text)[:1000], "tool_calls": tool_parts, "tools_mode": args.tools}
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False, indent=2))
    ok = done and chunks > 1 and (len(text) > 0 or (args.tools and bool(tool_parts)))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
