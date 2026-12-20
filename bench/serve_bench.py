#!/usr/bin/env python3
"""OpenAI-compatible serving benchmarks: cold long-context prefill/decode, needle
retrieval, and concurrent/asymmetric requests.

Examples:
  python serve_bench.py bench --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b \
      --lengths 1024,32768,131072 --out bench.json
  python serve_bench.py needle --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b \
      --length 400000 --depth 0.5 --out needle.json
  python serve_bench.py concurrency --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b \
      --workers 2 --long-prompt 300000 --out conc.json
"""
from __future__ import annotations
import argparse, json, random, sys, threading, time, urllib.request
from pathlib import Path

WORDS = ("the quick brown fox jumps over a lazy dog while morning light falls across the valley "
         "and a quiet river winds past old stone bridges toward distant blue hills and open fields").split()


_CORPUS = None


def _load_corpus():
    global _CORPUS
    if _CORPUS is None:
        cache_dir = Path(__file__).resolve().parent / "eval_cache"
        files = sorted(cache_dir.glob("corpus*.txt"))
        text = "\n\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in files)
        if not text.strip():
            text = (" ".join(WORDS) + " ") * 20000
        _CORPUS = text
    return _CORPUS


def make_prompt(target_tokens: int, needle: str | None = None, depth: float = 0.5, salt: str = "nonce"):
    # Use coherent public-domain prose (~4 chars/token); exact token count is returned by the server.
    corpus = _load_corpus()
    n_chars = max(400, int(target_tokens * 4.0))
    start = (hash(salt) & 0x7fffffff) % max(1, len(corpus) - n_chars)
    doc = corpus[start:start + n_chars]
    if len(doc) < n_chars:
        doc = (doc + "\n\n" + corpus)[:n_chars]
    if needle:
        pos = int(len(doc) * depth)
        cut = doc.rfind(" ", 0, pos)
        if cut < 1:
            cut = pos
        doc = doc[:cut] + f" The secret passcode is {needle}. " + doc[cut:]
        question = "What is the secret passcode? Reply with only the passcode."
    else:
        question = "In one concise paragraph, summarize the overall theme of this document."
    return f"[document {salt}]\n{doc}\n[end]\n\n{question}"


def chat(base_url: str, model: str, prompt: str, max_tokens: int, temperature: float,
         top_p: float, top_k: int, extra: dict, timeout: float = 7200):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": False,
    }
    payload.update(extra or {})
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    dt = time.perf_counter() - t0
    try:
        obj = json.loads(raw.decode("utf-8", "replace"))
    except Exception:
        return {"error": raw[:500].decode("utf-8", "replace"), "wall_s": round(dt, 3)}
    msg = obj.get("choices", [{}])[0].get("message", {}) or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = obj.get("usage") or {}
    ct = usage.get("completion_tokens")
    tps = (ct / dt) if (ct and dt > 0) else None
    timings = obj.get("timings")
    prompt_ms = timings.get("prompt_ms") if isinstance(timings, dict) else None
    pred_ms = timings.get("predicted_ms") if isinstance(timings, dict) else None
    return {
        "wall_s": round(dt, 3),
        "usage": usage,
        "timings": timings,
        "wall_decode_tps": round(tps, 2) if tps else None,
        "wall_prefill_tps": round(usage.get("prompt_tokens", 0) / (prompt_ms / 1000.0), 1) if (prompt_ms and prompt_ms > 0 and usage.get("prompt_tokens")) else None,
        "server_decode_tps": round(timings.get("predicted_per_second", 0), 2) if isinstance(timings, dict) and timings.get("predicted_per_second") else None,
        "finish": obj.get("choices", [{}])[0].get("finish_reason"),
        "content": content,
        "reasoning_head": reasoning[:400],
        "content_len": len(content),
    }


def mode_bench(args):
    results = []
    extra = json.loads(args.extra_json) if args.extra_json else {}
    for i, L in enumerate([int(x) for x in args.lengths.split(",") if x.strip()]):
        p = make_prompt(L, salt=f"bench{i}")
        rec = chat(args.base_url, args.model, p, args.max_tokens, args.temperature,
                   args.top_p, args.top_k, extra)
        rec["target_tokens"] = L
        rec["prompt_tokens"] = (rec.get("usage") or {}).get("prompt_tokens")
        rec.pop("content", None)
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


def mode_needle(args):
    extra = json.loads(args.extra_json) if args.extra_json else {}
    results = []
    for i, (L, depth) in enumerate(zip([int(x) for x in args.length.split(",")],
                                       [float(x) for x in args.depths.split(",")])):
        needle = f"NEEDLE-{args.seed}-{i}-{int(L)}"
        p = make_prompt(L, needle=needle, depth=depth, salt=f"needle{i}")
        rec = chat(args.base_url, args.model, p, args.max_tokens, args.temperature,
                   args.top_p, args.top_k, extra)
        found = needle.lower() in ((rec.get("content") or "") + " " + (rec.get("reasoning_head") or "")).lower()
        rec.update({"target_tokens": L, "depth": depth, "needle": needle, "recalled": bool(found),
                    "prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens")})
        results.append(rec)
        print(f"needle L~{L} depth={depth} prompt_tokens={rec['prompt_tokens']} recalled={found} "
              f"wall={rec['wall_s']}s prefill_tps={rec.get('wall_prefill_tps')} decode_tps={rec.get('wall_decode_tps')}",
              flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


def mode_concurrency(args):
    extra = json.loads(args.extra_json) if args.extra_json else {}
    prompts = []
    for i in range(args.workers):
        marker = f"MARKER-{args.seed}-{i}"
        eq = getattr(args, "equal_prompt", 0)
        if eq:
            p = make_prompt(eq, salt=f"conc-eq-{args.seed}-{i}")
            p += f"\nBegin your answer with the exact marker {marker}, then give a one-sentence summary."
        elif args.long_prompt and i == 0:
            p = make_prompt(args.long_prompt, needle=f"PASS-{args.seed}-LONG", depth=0.5, salt=f"conc-long-{i}")
            p += f"\nAlso begin your answer with the exact marker {marker}."
        else:
            p = (f"Write a numbered list of {args.max_tokens} short facts about the number {i}. "
                 f"Begin your answer with the exact marker {marker}.")
        prompts.append((i, marker, p))
    out = [None] * len(prompts)

    def work(idx, marker, prompt):
        rec = chat(args.base_url, args.model, prompt, args.max_tokens, args.temperature,
                   args.top_p, args.top_k, extra)
        text = ((rec.get("content") or "") + " " + (rec.get("reasoning_head") or ""))
        rec.update({"worker": idx, "marker": marker, "marker_ok": marker.lower() in text.lower()})
        out[idx] = rec

    t0 = time.perf_counter()
    threads = [threading.Thread(target=work, args=(i, m, p)) for i, m, p in prompts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    total_out = sum(((r or {}).get("usage") or {}).get("completion_tokens", 0) for r in out)
    summary = {"wall_s": round(wall, 3), "total_completion_tokens": total_out,
               "aggregate_decode_tps": round(total_out / wall, 2) if wall > 0 else None,
               "workers": out}
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "workers"}), flush=True)
    for r in out:
        print(json.dumps({k: r[k] for k in ("worker", "marker_ok", "wall_s", "usage", "finish")}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("bench", "needle", "concurrency"):
        sp = sub.add_parser(name)
        sp.add_argument("--base-url", default="http://127.0.0.1:8080")
        sp.add_argument("--model", required=True)
        sp.add_argument("--max-tokens", type=int, default=64)
        sp.add_argument("--temperature", type=float, default=1.0)
        sp.add_argument("--top-p", type=float, default=0.95)
        sp.add_argument("--top-k", type=int, default=64)
        sp.add_argument("--extra-json", default=None)
        sp.add_argument("--out", required=True)
        if name == "bench":
            sp.add_argument("--lengths", default="1024,32768,131072")
        elif name == "needle":
            sp.add_argument("--length", default="131072")
            sp.add_argument("--depths", default="0.5")
            sp.add_argument("--seed", default="7741")
        else:
            sp.add_argument("--workers", type=int, default=2)
            sp.add_argument("--long-prompt", type=int, default=0)
            sp.add_argument("--equal-prompt", type=int, default=0)
            sp.add_argument("--seed", default="913")
    args = ap.parse_args()
    {"bench": mode_bench, "needle": mode_needle, "concurrency": mode_concurrency}[args.mode](args)


if __name__ == "__main__":
    main()
