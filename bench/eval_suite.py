#!/usr/bin/env python3
"""Reproducible OpenAI-compatible quality/throughput suite.

HumanEval runs candidate Python inside an isolated temporary directory using
`python -I -S` with minimal environment, strict timeout, process-tree cleanup,
and a private stdin-pipe cryptographic sentinel so model stdout (`print("PASS")`)
or `os._exit(0)` cannot spoof pass results.

Datasets (Hugging Face datasets-server rows API):
  gpqa_diamond : fingertap/GPQA-Diamond (default/test, 198 multiple-choice questions)
  gsm8k        : openai/gsm8k (main/test, 1319 grade-school math questions)
  humaneval    : openai/openai_humaneval (openai_humaneval/test, 164 Python coding tasks)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DATASETS = {
    "gpqa": ("fingertap/GPQA-Diamond", "default", "test", 198),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test", 164),
}

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "eval_cache"

# Driver executed inside isolated `-I -S` subprocess. Sentinel is read from stdin
# before candidate code runs and never stored on disk or in candidate namespace.
_SANDBOX_DRIVER = r"""
import builtins
import io
import sys

def _main():
    sentinel = sys.stdin.readline().strip()
    sys.stdin = io.StringIO("")
    with open("cand.py", "r", encoding="utf-8") as f:
        cand_src = f.read()
    with open("test_suite.py", "r", encoding="utf-8") as f:
        test_src = f.read()
    with open("entry.txt", "r", encoding="utf-8") as f:
        ep = f.read().strip()

    real_out = sys.stdout
    real_err = sys.stderr
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    ns = {"__name__": "__humaneval_sandbox__", "__builtins__": builtins}
    try:
        sys.stdout = buf_out
        sys.stderr = buf_err
        exec(compile(cand_src, "cand.py", "exec"), ns, ns)
        exec(compile(test_src, "test_suite.py", "exec"), ns, ns)
        if ep not in ns or not callable(ns[ep]):
            raise NameError(f"Entry point {ep!r} missing or not callable")
        if "check" not in ns or not callable(ns["check"]):
            raise NameError("Test harness missing check()")
        ns["check"](ns[ep])
    finally:
        sys.stdout = real_out
        sys.stderr = real_err

    real_out.write(f"\n__HE_VERIFIED__:{sentinel}\n")
    real_out.flush()

if __name__ == "__main__":
    _main()
"""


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


def _cache_path(kind: str, cfg: str, split: str, offset: int, limit: int) -> Path:
    safe_cfg = re.sub(r"[^A-Za-z0-9._-]+", "_", cfg)
    safe_split = re.sub(r"[^A-Za-z0-9._-]+", "_", split)
    return CACHE_DIR / f"{kind}__{safe_cfg}__{safe_split}__{offset}_{limit}.json"


def fetch_rows(kind: str, limit: int, offset: int = 0):
    ds, cfg, split, total = DATASETS[kind]
    if limit <= 0:
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(kind, cfg, split, offset, limit)
    if cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= min(limit, max(0, total - offset)):
                return cached[:limit]
        except Exception as exc:
            print(f"[fetch] corrupt cache {cache.name}: {exc}; removing and refetching", file=sys.stderr, flush=True)
            try:
                cache.unlink()
            except OSError:
                pass

    rows = []
    remaining = min(limit, max(0, total - offset))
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


def extract_final_number(text: str, allow_trailing_number: bool = True, require_hash: bool = False):
    if not text:
        return None
    m = re.findall(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if not m and not require_hash:
        m = re.findall(r"(?:final answer|answer)\s*(?:is|:)?\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text, re.I)
    if not m and not require_hash and allow_trailing_number:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        m = nums[-1:] if nums else []
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def grade_gsm8k(row: dict[str, Any], out: dict[str, Any]) -> tuple[bool, float | None, float | None, bool]:
    """Grade GSM8K strictly, tracking truncation (`finish == 'length'`).

    A truncated response NEVER passes via a trailing incidental number fallback;
    when truncated, only an explicit `#### <number>` marker is accepted.
    """
    gold = extract_final_number("#### " + str(row.get("answer", "")).split("####")[-1].strip(),
                                allow_trailing_number=True, require_hash=False)
    finish = out.get("finish")
    truncated = (finish == "length")
    content = out.get("content") or ""
    seen = extract_final_number(
        content,
        allow_trailing_number=not truncated,
        require_hash=truncated,
    )
    ok = (seen is not None and gold is not None and abs(seen - gold) < 1e-6)
    return ok, seen, gold, truncated


def grade_gpqa(row, out):
    """Strict grading: only an explicit option in visible assistant content counts."""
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


def extract_code(text: str, prompt: str = "", entry_point: str = "") -> str:
    """Extract Python solution from assistant content using a single deterministic rule."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    body = None
    if entry_point:
        pat = re.compile(r"^\s*def\s+" + re.escape(entry_point) + r"\s*\(", re.M)
        for b in reversed(blocks):
            if pat.search(b):
                body = b
                break
    if body is None:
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


def assemble_humaneval_pass1(body: str, prompt: str, entry_point: str) -> tuple[str, str]:
    """Single deterministic pass@1 assembly without 3-candidate inflation."""
    has_def = bool(entry_point and re.search(r"^\s*def\s+" + re.escape(entry_point) + r"\s*\(", body, re.M))
    if has_def:
        # If prompt has helper imports/definitions not repeated in body, prepend prompt only if body lacks `def`?
        # Standard HumanEval: if model emitted full function (as instructed), use prompt imports + body or body directly.
        # Keep helper imports from prompt if missing, without duplicate def.
        return body, "body_full_def"
    if prompt and prompt.strip():
        return prompt.rstrip("\n") + "\n" + body, "prompt_plus_body"
    return body, "body_only"


def _minimal_sandbox_env() -> dict[str, str]:
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }
    if os.name == "nt":
        # Windows requires SystemRoot (and minimal PATH if Python DLLs reside alongside exe)
        sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        env["SystemRoot"] = sys_root
        env["PATH"] = str(Path(sys.executable).resolve().parent)
    else:
        env["PATH"] = "/usr/bin:/bin"
    return env


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_sandboxed_humaneval(candidate_code: str, test_code: str, entry_point: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Execute candidate + test in isolated temp dir with `-I -S` and private sentinel verification."""
    sentinel = secrets.token_hex(16)
    expected_marker = f"__HE_VERIFIED__:{sentinel}"

    with tempfile.TemporaryDirectory(prefix="he_sandbox_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "cand.py").write_text(candidate_code, encoding="utf-8")
        (tmp / "test_suite.py").write_text(test_code, encoding="utf-8")
        (tmp / "entry.txt").write_text(entry_point, encoding="utf-8")
        (tmp / "driver.py").write_text(_SANDBOX_DRIVER, encoding="utf-8")

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": str(tmp),
            "env": _minimal_sandbox_env(),
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen([sys.executable, "-I", "-S", "driver.py"], **popen_kwargs)
        try:
            stdout, stderr = proc.communicate(input=sentinel + "\n", timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            return False, "timeout"
        except Exception as e:
            _kill_process_tree(proc)
            return False, f"runner error: {e}"

        verified = expected_marker in (stdout or "").splitlines()
        if proc.returncode == 0 and verified:
            return True, ""
        if proc.returncode == 0 and not verified:
            return False, "sandbox sentinel verification failed (possible exit/stdout spoof)"
        err_msg = (stderr or stdout or "").replace(sentinel, "<redacted>")[-600:]
        return False, err_msg or f"exit_code={proc.returncode}"


def run_humaneval_case(row, out, timeout_s: float = 10.0):
    """Execute HumanEval pass@1 cleanly inside sandboxed `-I -S` subprocess."""
    prompt = row.get("prompt", "")
    ep = row.get("entry_point", "")
    test = row.get("test", "")
    body = extract_code(out.get("content") or "", prompt, ep)
    code, assembly_mode = assemble_humaneval_pass1(body, prompt, ep)
    ok, err = _run_sandboxed_humaneval(code, test, ep, timeout_s=timeout_s)
    # If body_full_def failed because prompt had top-level imports/helpers not repeated in body,
    # try prompt_preamble + body? No: keep strictly single deterministic pass@1 unless prompt imports missing.
    # Actually, standard HumanEval prompts contain `from typing import List` etc. before `def ep(...)`.
    # If model omitted top-level imports from prompt when returning `def ep(...)`, prepend only non-def header lines.
    if not ok and assembly_mode == "body_full_def" and prompt and f"def {ep}" in prompt:
        header = prompt.split(f"def {ep}", 1)[0].strip()
        if header and header not in code:
            header_code = header + "\n\n" + body
            ok2, err2 = _run_sandboxed_humaneval(header_code, test, ep, timeout_s=timeout_s)
            if ok2:
                return True, header_code, ""
    return ok, code, err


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
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent evaluation requests (e.g. 8 for 8-slot servers)")
    args = ap.parse_args()

    extra = json.loads(args.extra_json) if args.extra_json else {}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort
    if args.enable_thinking is not None:
        extra["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking == "true"}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"config": vars(args), "datasets": {}}
    workers = max(1, int(args.concurrency))

    def eval_one(kind: str, i: int, row: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        err = None
        try:
            rec = chat(args.base_url, args.model, make_messages(kind, row), args.max_tokens,
                       args.temperature, args.top_p, args.top_k, extra)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            rec = {"content": "", "reasoning": "", "usage": {}, "wall_s": round(time.perf_counter() - t0, 3),
                   "finish": "error"}
        truncated = (rec.get("finish") == "length")
        if err:
            ok, pred, gold, code, exec_err = False, None, None, None, err
        elif kind == "gpqa":
            ok, pred, gold = grade_gpqa(row, rec)
            code, exec_err = None, ""
        elif kind == "gsm8k":
            ok, pred, gold, truncated = grade_gsm8k(row, rec)
            code, exec_err = None, ""
        else:
            ok, code, exec_err = run_humaneval_case(row, rec)
            pred, gold = None, None
        case = {
            "i": i,
            "ok": bool(ok),
            "strict_pass1": bool(ok) if kind == "humaneval" else None,
            "truncated": bool(truncated),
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
        if args.sleep > 0:
            time.sleep(args.sleep)
        return case

    for kind in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        rows = fetch_rows(kind, args.limit, args.offset)
        cases_by_idx: list[dict[str, Any] | None] = [None] * len(rows)
        summary = {"total": len(rows), "passed": 0, "truncated_count": 0, "error_count": 0, "cases": []}
        done_n = 0
        if workers == 1:
            for i, row in enumerate(rows):
                case = eval_one(kind, i, row)
                cases_by_idx[i] = case
                done_n += 1
                if case["ok"]:
                    summary["passed"] += 1
                if case["truncated"]:
                    summary["truncated_count"] += 1
                if case["finish"] == "error":
                    summary["error_count"] += 1
                acc = summary["passed"] / done_n
                print(f"[{kind}] {done_n}/{len(rows)} ok={case['ok']} trunc={case['truncated']} acc={acc:.3f} wall={case['wall_s']}s "
                      f"tokens={(case.get('usage') or {}).get('completion_tokens')} finish={case['finish']}",
                      flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(eval_one, kind, i, row): i for i, row in enumerate(rows)}
                for fut in as_completed(futs):
                    case = fut.result()
                    cases_by_idx[case["i"]] = case
                    done_n += 1
                    if case["ok"]:
                        summary["passed"] += 1
                    if case["truncated"]:
                        summary["truncated_count"] += 1
                    if case["finish"] == "error":
                        summary["error_count"] += 1
                    acc = summary["passed"] / done_n
                    print(f"[{kind}] {done_n}/{len(rows)} (i={case['i']}) ok={case['ok']} trunc={case['truncated']} acc={acc:.3f} wall={case['wall_s']}s "
                          f"tokens={(case.get('usage') or {}).get('completion_tokens')} finish={case['finish']}",
                          flush=True)
        summary["cases"] = [c for c in cases_by_idx if c is not None]
        summary["accuracy"] = summary["passed"] / summary["total"] if summary["total"] else 0.0
        result["datasets"][kind] = summary
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"== {kind}: {summary['passed']}/{summary['total']} = {summary['accuracy']*100:.1f}% "
              f"(truncated={summary['truncated_count']}, errors={summary['error_count']}) ==", flush=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
