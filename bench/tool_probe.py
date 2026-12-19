#!/usr/bin/env python3
"""OpenAI-compatible tool-calling probe (forced auto tool_choice -> tool result round trip)."""
from __future__ import annotations
import argparse, json, sys, time, urllib.request


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace")), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18050")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temp", type=float, default=0.0)
    args = ap.parse_args()
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }]
    msgs = [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool."}]
    body = {"model": args.model, "messages": msgs, "tools": tools, "tool_choice": "auto",
            "max_tokens": 512, "temperature": args.temp, "reasoning_effort": args.reasoning_effort,
            "stream": False}
    first, dt1 = post(url, body)
    msg = first["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    call_ok = False
    call_info = None
    if calls:
        fn = calls[0].get("function", {})
        try:
            a = json.loads(fn.get("arguments") or "{}")
        except Exception:
            a = {}
        call_ok = fn.get("name") == "get_weather" and "paris" in str(a.get("city", "")).lower()
        call_info = {"id": calls[0].get("id"), "name": fn.get("name"), "args": a}
    rec = {"stage1_wall_s": round(dt1, 3), "stage1_finish": first["choices"][0].get("finish_reason"),
           "stage1_usage": first.get("usage"), "tool_call_ok": call_ok, "tool_call": call_info,
           "stage1_content_head": (msg.get("content") or "")[:300],
           "stage1_reasoning_head": (msg.get("reasoning_content") or "")[:300]}
    if calls:
        msgs2 = msgs + [{"role": "assistant", "content": None, "tool_calls": calls},
                        {"role": "tool", "tool_call_id": calls[0].get("id", "call_1"),
                         "content": json.dumps({"city": "Paris", "temp_c": 17, "condition": "sunny"})}]
        body2 = {"model": args.model, "messages": msgs2, "tools": tools, "tool_choice": "auto",
                 "max_tokens": 512, "temperature": args.temp, "reasoning_effort": args.reasoning_effort,
                 "stream": False}
        try:
            second, dt2 = post(url, body2)
            m2 = second["choices"][0]["message"]
            c2 = (m2.get("content") or "")
            rec.update({"stage2_wall_s": round(dt2, 3), "stage2_finish": second["choices"][0].get("finish_reason"),
                        "stage2_usage": second.get("usage"), "stage2_content": c2[:500],
                        "roundtrip_ok": ("17" in c2 and "sunny" in c2.lower())})
        except Exception as e:
            rec.update({"stage2_error": f"{type(e).__name__}: {e}", "roundtrip_ok": False})
    ok = bool(call_ok and rec.get("roundtrip_ok"))
    rec["ok"] = ok
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
