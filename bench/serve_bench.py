#!/usr/bin/env python3
"""OpenAI-compatible serving benchmarks: cold long-context prefill/decode, needle
retrieval, and concurrent/asymmetric requests with deterministic SHA-256 prompt
slicing, /tokenize calibration, SSE streaming (--stream), full-text needle checks,
and strict cross-worker marker isolation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

_CORPUS: str | None = None


def _load_corpus() -> str:
    global _CORPUS
    if _CORPUS is None:
        cache_dir = Path(__file__).resolve().parent / "eval_cache"
        files = sorted(cache_dir.glob("corpus*.txt"))
        text = "\n\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in files)
        if not text.strip():
            repo_root = Path(__file__).resolve().parents[2]
            local_repo = Path(__file__).resolve().parents[1]
            src_dirs = [
                repo_root / "engines" / "glimmer-forge" / "src",
                repo_root / "engines" / "glimmer-forge" / "cuda",
                repo_root / "research" / "repos" / "glimmer-turbo-win-clean",
                repo_root / "scripts" / "bench",
                local_repo / "scripts",
                local_repo / "proofs",
                local_repo / "tests",
            ]
            chunks: list[str] = []
            for sd in src_dirs:
                if not sd.exists():
                    continue
                for p in sorted(sd.rglob("*")):
                    if p.is_file() and p.suffix.lower() in {".rs", ".cu", ".py", ".md", ".ps1", ".sh"}:
                        sp = str(p)
                        if any(x in sp for x in ("eval_cache", "target\\", ".git\\", "__pycache__")):
                            continue
                        try:
                            t = p.read_text(encoding="utf-8", errors="ignore")
                        except Exception:
                            continue
                        if len(t) >= 200:
                            chunks.append(f"--- {p.name} ---\n{t}")
            text = "\n\n".join(chunks)
        if not text.strip():
            raise RuntimeError("No corpus*.txt or real project files found; synthetic filler fallback removed.")
        _CORPUS = text
    return _CORPUS


def _deterministic_start(salt: str, max_offset: int) -> int:
    if max_offset <= 0:
        return 0
    digest = hashlib.sha256(salt.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val % max_offset


def _tokenize_count(base_url: str, text: str, timeout: float = 30.0) -> int | None:
    url = base_url.rstrip("/") + "/tokenize"
    req = urllib.request.Request(
        url,
        data=json.dumps({"content": text, "add_special": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obj = json.loads(r.read().decode("utf-8", "replace"))
            toks = obj.get("tokens")
            if isinstance(toks, list):
                return len(toks)
            if isinstance(obj.get("count"), int):
                return obj["count"]
    except Exception:
        return None
    return None


def make_prompt(
    target_tokens: int,
    needle: str | None = None,
    depth: float = 0.5,
    salt: str = "nonce",
    base_url: str | None = None,
) -> str:
    corpus = _load_corpus()

    def build_for_chars(n_chars: int) -> str:
        n_chars = max(200, n_chars)
        start = _deterministic_start(salt, max(1, len(corpus) - n_chars))
        doc = corpus[start:start + n_chars]
        while len(doc) < n_chars:
            doc = doc + "\n\n" + corpus
        doc = doc[:n_chars]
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

    est_chars = max(200, int(target_tokens * 4.0))
    prompt = build_for_chars(est_chars)
    if base_url:
        # Calibrate via /tokenize (up to 4 refinement steps)
        for _ in range(4):
            tok_n = _tokenize_count(base_url, prompt)
            if tok_n is None or tok_n <= 0:
                break
            err_ratio = abs(tok_n - target_tokens) / max(1, target_tokens)
            if err_ratio <= 0.03:
                break
            est_chars = max(200, int(est_chars * (target_tokens / tok_n)))
            prompt = build_for_chars(est_chars)
    return prompt


def chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    extra: dict,
    timeout: float = 7200,
    stream: bool = False,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": bool(stream),
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    payload.update(extra or {})

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_submit = time.perf_counter()

    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        dt = time.perf_counter() - t_submit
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
        return {
            "t_submit": t_submit,
            "t_end": t_submit + dt,
            "wall_s": round(dt, 3),
            "usage": usage,
            "timings": timings,
            "wall_decode_tps": round(tps, 2) if tps else None,
            "wall_prefill_tps": round(usage.get("prompt_tokens", 0) / (prompt_ms / 1000.0), 1)
            if (prompt_ms and prompt_ms > 0 and usage.get("prompt_tokens"))
            else None,
            "server_decode_tps": round(timings.get("predicted_per_second", 0), 2)
            if isinstance(timings, dict) and timings.get("predicted_per_second")
            else None,
            "finish": obj.get("choices", [{}])[0].get("finish_reason"),
            "content": content,
            "reasoning": reasoning,
            "reasoning_head": reasoning[:400],
            "content_len": len(content),
        }

    # SSE streaming mode
    t_first_tok = None
    chunks = 0
    done_seen = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    usage = {}
    timings = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            body_preview = r.read(1000).decode("utf-8", "replace")
            return {"error": f"Expected text/event-stream, got {ctype!r}: {body_preview}", "wall_s": round(time.perf_counter() - t_submit, 3)}
        for raw_line in r:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done_seen = True
                break
            try:
                obj = json.loads(data)
            except Exception as exc:
                return {"error": f"Malformed SSE JSON: {exc} ({data[:200]})", "wall_s": round(time.perf_counter() - t_submit, 3)}
            chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                d = ch.get("delta") or {}
                c_txt = d.get("content") or ""
                r_txt = d.get("reasoning_content") or d.get("reasoning") or ""
                if c_txt or r_txt:
                    if t_first_tok is None:
                        t_first_tok = time.perf_counter()
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)
    t_end = time.perf_counter()
    dt = t_end - t_submit
    ttft_s = (t_first_tok - t_submit) if t_first_tok is not None else dt
    decode_s = (t_end - t_first_tok) if t_first_tok is not None else dt
    ct = usage.get("completion_tokens")
    wall_decode_tps = ((ct - 1) / decode_s) if (ct and ct > 1 and decode_s > 0) else ((ct / dt) if ct and dt > 0 else None)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if not done_seen:
        return {"error": "SSE stream ended without [DONE]", "wall_s": round(dt, 3), "chunks": chunks}
    return {
        "t_submit": t_submit,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "wall_s": round(dt, 3),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "chunks": chunks,
        "usage": usage,
        "timings": timings,
        "wall_decode_tps": round(wall_decode_tps, 2) if wall_decode_tps else None,
        "server_decode_tps": round(timings.get("predicted_per_second", 0), 2)
        if isinstance(timings, dict) and timings.get("predicted_per_second")
        else None,
        "finish": finish_reason,
        "content": content,
        "reasoning": reasoning,
        "reasoning_head": reasoning[:400],
        "content_len": len(content),
    }


def mode_bench(args) -> int:
    results = []
    extra = json.loads(args.extra_json) if args.extra_json else {}
    ok_all = True
    for i, L in enumerate([int(x) for x in args.lengths.split(",") if x.strip()]):
        p = make_prompt(L, salt=f"bench{i}", base_url=args.base_url)
        try:
            rec = chat(
                args.base_url, args.model, p, args.max_tokens, args.temperature,
                args.top_p, args.top_k, extra, stream=args.stream,
            )
        except Exception as e:
            rec = {"error": f"{type(e).__name__}: {e}"}
        if rec.get("error"):
            ok_all = False
        rec["target_tokens"] = L
        rec["prompt_tokens"] = (rec.get("usage") or {}).get("prompt_tokens")
        rec.pop("content", None)
        rec.pop("reasoning", None)
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if ok_all else 2


def mode_needle(args) -> int:
    extra = json.loads(args.extra_json) if args.extra_json else {}
    results = []
    ok_all = True
    for i, (L, depth) in enumerate(zip(
        [int(x) for x in args.length.split(",")],
        [float(x) for x in args.depths.split(",")],
    )):
        needle = f"NEEDLE-{args.seed}-{i}-{int(L)}"
        p = make_prompt(L, needle=needle, depth=depth, salt=f"needle{i}", base_url=args.base_url)
        try:
            rec = chat(
                args.base_url, args.model, p, args.max_tokens, args.temperature,
                args.top_p, args.top_k, extra, stream=args.stream,
            )
        except Exception as e:
            rec = {"error": f"{type(e).__name__}: {e}"}
        full_text = ((rec.get("content") or "") + " " + (rec.get("reasoning") or "")).lower()
        found = (not rec.get("error")) and (needle.lower() in full_text)
        if not found:
            ok_all = False
        rec.update({
            "target_tokens": L,
            "depth": depth,
            "needle": needle,
            "recalled": bool(found),
            "prompt_tokens": (rec.get("usage") or {}).get("prompt_tokens"),
        })
        rec.pop("reasoning", None)
        results.append(rec)
        print(
            f"needle L~{L} depth={depth} prompt_tokens={rec['prompt_tokens']} recalled={found} "
            f"wall={rec.get('wall_s')}s prefill_tps={rec.get('wall_prefill_tps')} decode_tps={rec.get('wall_decode_tps')}",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if ok_all else 2


def mode_concurrency(args) -> int:
    extra = json.loads(args.extra_json) if args.extra_json else {}
    prompts = []
    all_markers = []
    for i in range(args.workers):
        marker = f"MARKER-{args.seed}-{i}"
        all_markers.append(marker)
        eq = getattr(args, "equal_prompt", 0)
        if eq:
            p = make_prompt(eq, salt=f"conc-eq-{args.seed}-{i}", base_url=args.base_url)
            p += f"\nBegin your answer with the exact marker {marker}, then give a one-sentence summary."
        elif args.long_prompt and i == 0:
            p = make_prompt(args.long_prompt, needle=f"PASS-{args.seed}-LONG", depth=0.5,
                            salt=f"conc-long-{i}", base_url=args.base_url)
            p += f"\nAlso begin your answer with the exact marker {marker}."
        else:
            p = (
                f"Write a numbered list of {args.max_tokens} short facts about the number {i}. "
                f"Begin your answer with the exact marker {marker}."
            )
        prompts.append((i, marker, p))
    out: list[dict | None] = [None] * len(prompts)
    barrier = threading.Barrier(len(prompts))

    def work(idx: int, marker: str, prompt: str) -> None:
        try:
            barrier.wait(timeout=10.0)
            rec = chat(
                args.base_url, args.model, prompt, args.max_tokens, args.temperature,
                args.top_p, args.top_k, extra, stream=args.stream,
            )
            out[idx] = rec
        except Exception as e:
            out[idx] = {"worker": idx, "marker": marker, "error": f"{type(e).__name__}: {e}", "wall_s": 0.0}

    t0 = time.perf_counter()
    threads = [threading.Thread(target=work, args=(i, m, p)) for i, m, p in prompts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    all_ok = True
    for idx, marker, _ in prompts:
        rec = out[idx] or {"worker": idx, "marker": marker, "error": "missing_result"}
        text = ((rec.get("content") or "") + " " + (rec.get("reasoning") or "")).lower()
        own_ok = (not rec.get("error")) and (marker.lower() in text)
        leaked = [m for j, m in enumerate(all_markers) if j != idx and m.lower() in text]
        isolated_ok = own_ok and (len(leaked) == 0)
        if not isolated_ok:
            all_ok = False
        rec.update({
            "worker": idx,
            "marker": marker,
            "marker_ok": own_ok,
            "leaked_markers": leaked,
            "isolation_ok": isolated_ok,
        })
        rec.pop("reasoning", None)
        out[idx] = rec

    total_out = sum(((r or {}).get("usage") or {}).get("completion_tokens", 0) for r in out)
    summary = {
        "wall_s": round(wall, 3),
        "total_completion_tokens": total_out,
        "aggregate_decode_tps": round(total_out / wall, 2) if wall > 0 else None,
        "all_isolated_ok": all_ok,
        "workers": out,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "workers"}), flush=True)
    for r in out:
        print(json.dumps({k: r.get(k) for k in ("worker", "marker_ok", "isolation_ok", "leaked_markers", "wall_s", "usage", "finish", "error")},
                         ensure_ascii=False), flush=True)
    return 0 if all_ok else 2


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("bench", "needle", "concurrency"):
        sp = sub.add_parser(name)
        sp.add_argument("--base-url", default="http://127.0.0.1:18030")
        sp.add_argument("--model", required=True)
        sp.add_argument("--max-tokens", type=int, default=64)
        sp.add_argument("--temperature", type=float, default=1.0)
        sp.add_argument("--top-p", type=float, default=0.95)
        sp.add_argument("--top-k", type=int, default=64)
        sp.add_argument("--extra-json", default=None)
        sp.add_argument("--stream", action="store_true", help="Use SSE streaming and measure client TTFT")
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
    rc = {"bench": mode_bench, "needle": mode_needle, "concurrency": mode_concurrency}[args.mode](args)
    sys.exit(rc)


if __name__ == "__main__":
    main()
