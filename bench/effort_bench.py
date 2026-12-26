#!/usr/bin/env python3
"""Measure decode throughput at production sampling for reasoning_effort variants and prompt kinds."""
from __future__ import annotations
import argparse, json, time, urllib.request
from pathlib import Path

PROMPTS = {
    "code": "Write a complete, thread-safe Python LRU cache class with get(key), put(key, value), capacity handling, type hints, and concise docstrings.",
    "prose": "Explain how FlashAttention reduces memory traffic during transformer self-attention, in about 350 words.",
    "math": "A bathtub fills in 6 hours with the hot tap alone and drains in 9 hours with the drain open. Both taps are cold? Solve the classic rate problem: with the drain open, how long to fill using both inputs? Show your work.",
}


def post(url, payload, timeout=1200):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode("utf-8", "replace"))
    return obj, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18030")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--efforts", default="low,high,xhigh")
    ap.add_argument("--kinds", default="code,prose,math")
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    rows = []
    for kind in args.kinds.split(","):
        for effort in args.efforts.split(","):
            for run in range(args.runs):
                body = {"model": args.model, "messages": [{"role": "user", "content": PROMPTS[kind]}],
                        "max_tokens": args.max_tokens, "temperature": args.temp, "top_p": args.top_p,
                        "top_k": args.top_k, "reasoning_effort": effort, "stream": False}
                try:
                    obj, wall = post(url, body)
                    u = obj.get("usage", {})
                    m = obj["choices"][0]["message"]
                    rec = {"kind": kind, "effort": effort, "run": run + 1, "wall_s": round(wall, 2),
                           "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                           "completion_tps": u.get("completion_tokens_per_sec"),
                           "accepted_prediction_tokens": (u.get("completion_tokens_details") or {}).get("accepted_prediction_tokens"),
                           "finish": obj["choices"][0].get("finish_reason"),
                           "content_len": len(m.get("content") or ""), "reasoning_len": len(m.get("reasoning_content") or "")}
                except Exception as e:
                    rec = {"kind": kind, "effort": effort, "run": run + 1, "error": f"{type(e).__name__}: {e}"}
                rows.append(rec)
                print(json.dumps(rec), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
