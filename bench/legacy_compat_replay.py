#!/usr/bin/env python3
"""Replay captured legacy mixed-client request fixtures (JSON request bodies in a folder, e.g. raw_*.bin)
against a live server and report status/tool/logprob/stream compatibility.
Private fixture payloads are not shipped in this repo; pass --fixtures DIR containing your own .bin JSON
request bodies (same request shapes as tests/test_compat.py)."""
from __future__ import annotations
import argparse, json, sys, time, urllib.error, urllib.request
from pathlib import Path


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = r.headers.get("Content-Type", "")
        raw = r.read()
    dt = time.perf_counter() - t0
    return raw, ctype, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18020")
    ap.add_argument("--fixtures", default=r"bench\fixtures")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    rows = []
    for f in sorted(Path(args.fixtures).glob("*.bin")):
        payload = json.loads(f.read_bytes())
        rec = {"file": f.name, "model": payload.get("model"), "stream": bool(payload.get("stream")),
               "has_system": "system" in payload, "tools_kind": None,
               "reasoning_effort": payload.get("reasoning_effort")}
        tools = payload.get("tools")
        if tools:
            rec["tools_kind"] = "openai" if "function" in tools[0] else "anthropic"
        try:
            raw, ctype, dt = post(url, payload)
            rec["http"] = 200
            rec["wall_s"] = round(dt, 2)
            rec["content_type"] = ctype
            text = raw.decode("utf-8", "replace")
            if rec["stream"]:
                done = "[DONE]" in text
                chunks, deltas, tool_delta, usage = 0, [], [], None
                for line in text.splitlines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    chunks += 1
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("content"):
                            deltas.append(d["content"])
                        for tc in d.get("tool_calls") or []:
                            fn = tc.get("function") or {}
                            tool_delta.append(fn.get("name", ""))
                rec.update({"stream_done": done, "chunks": chunks, "usage": usage,
                            "content_head": "".join(deltas)[:500],
                            "tool_names": sorted(set(x for x in tool_delta if x))})
            else:
                obj = json.loads(text)
                ch = (obj.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                lp = ch.get("logprobs")
                lp_items = (lp or {}).get("content") or [] if isinstance(lp, dict) else []
                top_head = []
                if lp_items and isinstance(lp_items[0], dict):
                    for ent in (lp_items[0].get("top_logprobs") or [])[:5]:
                        tok = str(ent.get("token") or "").strip()
                        if tok:
                            top_head.append([tok, round(float(ent.get("logprob", 0.0)), 3)])
                        if len(top_head) >= 2:
                            break
                rec.update({"finish": ch.get("finish_reason"), "usage": obj.get("usage"),
                            "content_head": (msg.get("content") or "")[:500],
                            "reasoning_chars": len(msg.get("reasoning_content") or ""),
                            "tool_calls": [tc.get("function", {}).get("name") for tc in (msg.get("tool_calls") or [])],
                            "has_logprobs": bool(lp),
                            "logprobs_content_len": len(lp_items),
                            "top_logprobs_len": (len((lp_items[0] or {}).get("top_logprobs") or []) if lp_items else None),
                            "top_logprobs_head": top_head})
        except urllib.error.HTTPError as e:
            rec.update({"http": e.code, "error": e.read().decode("utf-8", "replace")[:800]})
        except Exception as e:
            rec.update({"http": None, "error": f"{type(e).__name__}: {e}"})
        rows.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
