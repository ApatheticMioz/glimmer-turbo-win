#!/usr/bin/env python3
"""Real-world agentic `opencode` benchmark runner against a local OpenAI-compatible server.

Creates an isolated temporary Python repository with intentional multi-file bugs,
configures an ephemeral `OPENCODE_CONFIG_CONTENT` pointing at `--base-url` / `--model`,
runs `opencode run --format json`, verifies the generated code passes `pytest`/`unittest`
on disk, and extracts real token/cache/throughput metrics from the OpenCode JSON stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


def setup_buggy_repo(ws: Path) -> None:
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "lru.py").write_text(
        '''"""Simple bounded LRU cache."""
from __future__ import annotations


class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self._data: dict[str, int] = {}
        self._order: list[str] = []

    def get(self, key: str) -> int | None:
        if key not in self._data:
            return None
        # BUG 1: does not refresh recency on get()
        return self._data[key]

    def put(self, key: str, value: int) -> None:
        if key in self._data:
            self._data[key] = value
            # BUG 2: does not move key to MRU on update
            return
        if len(self._data) >= self.capacity:
            # BUG 3: evicts newest (-1) instead of oldest (0)
            victim = self._order.pop(-1)
            del self._data[victim]
        self._data[key] = value
        self._order.append(key)
''',
        encoding="utf-8",
    )
    (ws / "pkg" / "stats.py").write_text(
        '''"""Streaming percentile / summary helpers."""
from __future__ import annotations


def p95(values: list[float]) -> float:
    if not values:
        raise ValueError("empty input")
    s = sorted(values)
    # BUG 4: off-by-one index on small lists can raise or pick wrong rank
    idx = int(0.95 * len(s))
    return float(s[idx])
''',
        encoding="utf-8",
    )
    (ws / "test_pkg.py").write_text(TEST_PKG_SRC, encoding="utf-8")


TEST_PKG_SRC = '''import unittest
from pkg.lru import LRUCache
from pkg.stats import p95


class TestPkg(unittest.TestCase):
    def test_lru_eviction_and_refresh(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)  # refreshes "a", so "b" is LRU
        c.put("c", 3)                    # must evict "b"
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)

    def test_lru_update_refreshes(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)                   # refreshes "a", so "b" is LRU
        c.put("c", 3)                    # must evict "b"
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 10)

    def test_p95_bounds(self):
        self.assertEqual(p95([10.0]), 10.0)
        self.assertEqual(p95([float(i) for i in range(1, 21)]), 19.0)


if __name__ == "__main__":
    unittest.main()
'''


def verify_and_restore_test_pkg(ws: Path, expected_sha: str) -> bool:
    test_path = ws / "test_pkg.py"
    intact = test_path.is_file() and (
        hashlib.sha256(test_path.read_bytes()).hexdigest() == expected_sha
    )
    # Always restore the authoritative test suite before running unittest.
    test_path.write_text(TEST_PKG_SRC, encoding="utf-8")
    return intact


def run_opencode_bench(base_url: str, model: str, engine: str, timeout_s: int = 300) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="oc_bench_") as tmpdir:
        ws = Path(tmpdir)
        setup_buggy_repo(ws)
        test_pkg_sha = hashlib.sha256((ws / "test_pkg.py").read_bytes()).hexdigest()

        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": "local/bench-model",
            "default_agent": "build",
            "providers": {
                "local": {
                    "name": f"Local ({engine})",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {
                        "baseURL": base_url.rstrip("/"),
                        "apiKey": "sk-local",
                        "headerTimeout": 1800000,
                        "chunkTimeout": 300000,
                    },
                    "models": {
                        "bench-model": {
                            "modelID": model,
                            "name": model,
                            "capabilities": {
                                "tools": True,
                                "input": ["text"],
                                "output": ["text"],
                                "reasoning": {"supported": True, "effort": ["low", "medium", "high", "xhigh"]},
                            },
                            "limit": {"context": 1048576, "output": 8192},
                            "compatibility": {
                                "reasoningField": "reasoning_content",
                                "maxTokensField": "max_tokens",
                            },
                        }
                    },
                }
            },
            "agents": {
                "title": {"disabled": True},
                "summary": {"disabled": True},
                "build": {"steps": 25, "model": "local/bench-model#xhigh"},
            },
            "permission": {
                "read": "allow",
                "edit": "allow",
                "glob": "allow",
                "grep": "allow",
                "list": "allow",
                "bash": "allow",
                "question": "deny",
                "webfetch": "deny",
                "websearch": "deny",
            },
            "mcp": {
                "web": {"enabled": False},
                "rea": {"enabled": False},
                "roblox_studio": {"enabled": False},
                "dropbox": {"enabled": False},
            },
        }

        env = dict(os.environ)
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg)

        prompt = (
            "Inspect pkg/lru.py, pkg/stats.py, and test_pkg.py in the current directory. "
            "Run `python -m unittest test_pkg.py -v`, fix all bugs in pkg/lru.py and pkg/stats.py "
            "without modifying test_pkg.py, re-run `python -m unittest test_pkg.py -v` to verify all tests pass, "
            "and summarize the fixes briefly."
        )

        oc_bin = shutil.which("opencode") or "opencode"
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [oc_bin, "run", "--standalone", "--auto", "--model", "local/bench-model", "--format", "json", prompt],
            cwd=str(ws),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        try:
            stdout_txt, stderr_txt = proc.communicate(timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10)
            else:
                proc.kill()
            stdout_txt, stderr_txt = proc.communicate(timeout=5)
            rc = -1
        wall_s = round(time.perf_counter() - t0, 3)

        # Verify test file integrity & unit tests independently on disk
        test_file_intact = verify_and_restore_test_pkg(ws, test_pkg_sha)
        test_proc = subprocess.run(
            ["python", "-m", "unittest", "test_pkg.py", "-v"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=30,
        )
        tests_passed = test_proc.returncode == 0

        events: list[dict[str, Any]] = []
        for line in (stdout_txt or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass

        total_in = 0
        total_out = 0
        total_reasoning = 0
        total_cache_read = 0
        tool_uses = 0
        step_finishes = 0
        texts: list[str] = []
        for ev in events:
            et = ev.get("type")
            part = ev.get("part") or {}
            if et == "tool_use" or (et == "part" and part.get("type") == "tool"):
                tool_uses += 1
            if et == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            if et == "step_finish":
                step_finishes += 1
                tk = part.get("tokens") or {}
                total_in += int(tk.get("input") or 0)
                total_out += int(tk.get("output") or 0)
                total_reasoning += int(tk.get("reasoning") or 0)
                total_cache_read += int((tk.get("cache") or {}).get("read") or 0)

        denom = total_in + total_cache_read
        cache_hit_rate = round(total_cache_read / denom, 4) if denom > 0 else 0.0
        gen_total = total_out + total_reasoning
        eff_tps = round(gen_total / wall_s, 2) if wall_s > 0 and gen_total > 0 else 0.0

        return {
            "engine": engine,
            "base_url": base_url,
            "model": model,
            "exit_code": rc,
            "test_file_intact": test_file_intact,
            "tests_passed_on_disk": tests_passed,
            "passed": (
                rc == 0
                and tests_passed
                and test_file_intact
                and step_finishes >= 1
                and tool_uses >= 1
                and total_out > 0
            ),
            "wall_s": wall_s,
            "steps": step_finishes,
            "tool_uses": tool_uses,
            "tokens": {
                "input": total_in,
                "cache_read": total_cache_read,
                "output": total_out,
                "reasoning": total_reasoning,
                "generated_total": gen_total,
                "cache_hit_rate": cache_hit_rate,
            },
            "effective_e2e_gen_tps": eff_tps,
            "final_text_head": " ".join(texts)[-500:],
            "unittest_tail": (test_proc.stdout + "\n" + test_proc.stderr)[-400:],
            "stderr_tail": (stderr_txt or "")[-400:],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = run_opencode_bench(args.base_url, args.model, args.engine, timeout_s=args.timeout)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
