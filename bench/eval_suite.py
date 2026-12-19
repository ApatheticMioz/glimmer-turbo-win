#!/usr/bin/env python3
"""Small reproducible OpenAI-compatible quality/throughput suite.

WARNING: HumanEval runs model-generated Python unsandboxed in a subprocess; run only in an isolated environment.

Datasets are fetched through the public Hugging Face datasets-server rows API:
  gpqa_diamond : fingertap/GPQA-Diamond (test, 198 multiple-choice questions)
  gsm8k        : openai/gsm8k (main/test, grade-school math)
  humaneval    : openai/openai_humaneval (test, 164 Python coding tasks)

Usage:
  python eval_suite.py --base-url http://127.0.0.1:8086 --model Muse-Glimmer-1.5-30B-TQ_L.gguf \
      --datasets gpqa,gsm8k --limit 40 --reasoning-effort xhigh --out results.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATASETS = {
    "gpqa": ("fingertap/GPQA-Diamond", "default", "test", 198),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test", 164),
}

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "eval_cache"


def http_json(url: str, payload=None, timeout=7200, headers=None):
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def fetch_rows(kind: str, limit: int, offset: int = 0):
    ds, cfg, split, total = DATASETS[kind]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{kind}_{offset}_{limit}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    rows = []
    remaining = min(limit, total - offset)
    pos = offset
    while remaining > 0:
        n = min(100, remaining)
        q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": split, "offset": pos, "length": n})
        for attempt in range(5):
            try:
                r = http_json(f"https://datasets-server.huggingface.co/rows?{q}", timeout=120)
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"[fetch] {kind} retry {attempt+1}: {e}", file=sys.stderr, flush=True)
                time.sleep(2 + attempt * 2)
        batch = [x["row"] for x in r["rows"]]
        rows.extend(batch)
        pos += len(batch)
        remaining -= len(batch)
        if not batch:
            break
    cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def chat(base_url: str, model: str, messages, max_tokens: int, temperature: float,
         top_p: float, top_k: int, extra: dict):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": False,
    }
    payload.update(extra or {})
    t0 = time.perf_counter()
    resp = http_json(base_url.rstrip("/") + "/v1/chat/completions", payload=payload)
    dt = time.perf_counter() - t0
    msg = resp.get("choices", [{}])[0].get("message", {}) or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = resp.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": msg.get("tool_calls"),
        "finish": resp.get("choices", [{}])[0].get("finish_reason"),
        "usage": usage,
        "timings": resp.get("timings"),
        "wall_s": round(dt, 3),
    }


def extract_final_number(text: str):
    if not text:
        return None
    m = re.findall(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if not m:
        m = re.findall(r"(?:final answer|answer)\s*(?:is|:)?\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text, re.I)
    if not m:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        m = nums[-1:] if nums else []
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def grade_gpqa(row, out):
    """Strict grading: only an explicit option in visible assistant content counts.
    Reasoning traces and truncated (finish=length, no answer) outputs are not guessed."""
    gold = str(row.get("answer", "")).strip().upper()
    gold = re.sub(r"[^A-D]", "", gold)[:1]
    content = out.get("content") or ""
    match = None
    patterns = [
        r"(?:final answer|answer|correct option|correct choice)\s*[:\-]?\s*\**\s*\(?([A-D])\)?",
        r"\b([A-D])\)\s*$",
        r"^\s*([A-D])\s*[\.\)]?\s*$",
    ]
    for pat in patterns:
        ms = re.findall(pat, content, re.I | re.M)
        if ms:
            match = ms[-1].upper()
            break
    return (match == gold and gold != ""), match, gold


def extract_code(text: str, prompt: str, entry_point: str = ""):
    """Extract the Python solution from assistant content. Never trims inside fenced code."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    body = None
    for b in reversed(blocks):
        if re.search(r"\bdef\s+", b):
            body = b
            break
    if body is None and blocks:
        body = blocks[-1]
    if body is None:
        m = re.search(r"(?m)^\s*(?:from\s+|import\s+|def\s+|class\s+|@)", text or "")
        body = (text or "")[m.start():] if m else (text or "")
    return body.strip("\n") + "\n"


def _humaneval_candidates(body: str, prompt: str, entry_point: str):
    cands = []
    if prompt and prompt.strip():
        cands.append(prompt.rstrip("\n") + "\n" + body)
    cands.append(body)
    if prompt and entry_point and not re.search(r"^\s*def\s+" + re.escape(entry_point) + r"\s*\(", body, re.M):
        indented = "\n".join(("    " + ln if ln.strip() else ln) for ln in body.splitlines()) + "\n"
        cands.append(prompt.rstrip("\n") + "\n" + indented)
    seen = set()
    out = []
    for c in cands:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def _run_python_script(script: str):
    try:
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10)
        return (p.returncode == 0 and "PASS" in p.stdout), ((p.stderr or p.stdout or "")[-600:] if p.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"runner error: {e}"


def run_humaneval_case(row, out):
    """Execute HumanEval tests with robust prompt+completion assembly (UNSANDBOXED generated code;
    run only in an isolated evaluation environment)."""
    prompt = row.get("prompt", "")
    ep = row.get("entry_point", "")
    test = row.get("test", "")
    body = extract_code(out.get("content") or "", prompt, ep)
    results = []
    for code in _humaneval_candidates(body, prompt, ep):
        script = code + "\n\n" + test + f"\n\ncheck({ep})\nprint('PASS')\n"
        ok, err = _run_python_script(script)
        if ok:
            return True, code, ""
        results.append((ok, code, err))
    # return the candidate with the most informative failure (prefer first compiling candidate)
    import textwrap
    best = results[0]
    for r in results:
        try:
            compile(r[1], "<candidate>", "exec")
            best = r
            break
        except SyntaxError:
            continue
    return best


def make_messages(kind: str, row):
    if kind == "gpqa":
        content = (
            "Answer the following graduate-level multiple-choice science question. "
            "Work through it carefully, then give the final answer as a single option letter "
            "(A, B, C, or D) on the last line in the form 'Answer: X'.\n\n" + row["question"]
        )
        return [{"role": "user", "content": content}]
    if kind == "gsm8k":
        content = (
            "Solve this math word problem carefully. End your final answer with '#### <number>'.\n\n"
            + row["question"]
        )
        return [{"role": "user", "content": content}]
    if kind == "humaneval":
        content = (
            "Complete the following Python function. Return only the full function implementation "
            "inside one ```python code block``` (keep the original signature and imports).\n\n"
            "```python\n" + row["prompt"] + "```"
        )
        return [{"role": "user", "content": content}]
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default="gpqa,gsm8k")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--enable-thinking", default=None, choices=["true", "false"])
    ap.add_argument("--extra-json", default=None, help="JSON object merged into each request body")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    extra = json.loads(args.extra_json) if args.extra_json else {}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort
    if args.enable_thinking is not None:
        extra["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking == "true"}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"config": vars(args), "datasets": {}}
    for kind in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        rows = fetch_rows(kind, args.limit, args.offset)
        summary = {"total": len(rows), "passed": 0, "cases": []}
        for i, row in enumerate(rows):
            t0 = time.perf_counter()
            err = None
            try:
                rec = chat(args.base_url, args.model, make_messages(kind, row), args.max_tokens,
                           args.temperature, args.top_p, args.top_k, extra)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                rec = {"content": "", "reasoning": "", "usage": {}, "wall_s": round(time.perf_counter()-t0, 3),
                       "finish": "error"}
            if err:
                ok, pred, gold, code, exec_err = False, None, None, None, err
            elif kind == "gpqa":
                ok, pred, gold = grade_gpqa(row, rec)
                code, exec_err = None, ""
            elif kind == "gsm8k":
                gold = extract_final_number("#### " + str(row.get("answer", "")).split("####")[-1].strip())
                seen = extract_final_number(rec["content"])
                pred = seen
                ok = (seen is not None and gold is not None and abs(seen - gold) < 1e-6)
                code, exec_err = None, ""
            else:
                ok, code, exec_err = run_humaneval_case(row, rec)
                pred, gold = None, None
            if ok:
                summary["passed"] += 1
            case = {
                "i": i,
                "ok": bool(ok),
                "pred": pred,
                "gold": gold,
                "finish": rec.get("finish"),
                "usage": rec.get("usage"),
                "timings": rec.get("timings"),
                "wall_s": rec.get("wall_s"),
                "content": (rec.get("content") or "")[:4000],
                "reasoning": (rec.get("reasoning") or "")[:1000],
                "error": err or exec_err or None,
            }
            if code is not None:
                case["code"] = code[:6000]
            summary["cases"].append(case)
            acc = summary["passed"] / (i + 1)
            print(f"[{kind}] {i+1}/{len(rows)} ok={ok} acc={acc:.3f} wall={case['wall_s']}s "
                  f"tokens={(rec.get('usage') or {}).get('completion_tokens')} finish={case['finish']}",
                  flush=True)
            if args.sleep > 0:
                time.sleep(args.sleep)
        summary["accuracy"] = summary["passed"] / summary["total"] if summary["total"] else 0.0
        result["datasets"][kind] = summary
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"== {kind}: {summary['passed']}/{summary['total']} = {summary['accuracy']*100:.1f}% ==", flush=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
