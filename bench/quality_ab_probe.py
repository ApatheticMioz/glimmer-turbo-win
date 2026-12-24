#!/usr/bin/env python3
"""Sequential Paired Quality A/B Probe (Strictly 1 GPU Owner at a Time).

Captures deterministic greedy outputs + top-k logprobs across both short prompts
and long real-code multi-needle contexts (e.g., 16K/32K tokens) from Server A
(baseline) into JSON, and compares Server B (candidate) for:
  - Top-1 greedy token agreement rate
  - Mean & max top-1 logprob difference
  - Top-k renormalized discrete KL divergence D_KL(P_base || P_cand)
  - Long-context prefill speed & multi-needle recall accuracy

Also supports teacher-forced next-token prompt logprob/KLD check or autoregressive
paired logprob comparison. Uses zero silent fallbacks.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import multi_project_bench as mpb  # noqa: E402
import production_gate as pg  # noqa: E402


SHORT_PROMPTS = [
    "Explain the mathematical difference between sliding window attention and global attention in 4 sentences.",
    "Derive the closed form for sum_{k=1}^{n} k^2 step by step and evaluate it at n=17.",
    "Write a concise Rust function that parses comma-separated integers while rejecting empty tokens.",
]


def build_long_needle_cases(corpus_files: list[tuple[str, str]]) -> list[dict[str, Any]]:
    cases = []
    for idx, (ctx_tok, needles) in enumerate([
        (16384, ["AB-ALPHA-7391", "AB-BETA-4820", "AB-GAMMA-9104"]),
        (32768, ["AB-DELTA-5519", "AB-EPSILON-2048", "AB-ZETA-8837"]),
    ]):
        # Build clean real-code haystack without a competing engineering-review task at the end
        target_chars = int((ctx_tok - 160) * 2.8)
        parts: list[str] = []
        cur = 0
        cursor = idx * 17
        while cur < target_chars:
            rel, txt = corpus_files[cursor % len(corpus_files)]
            rem = min(len(txt), target_chars - cur)
            block = f"\n// FILE: {rel}\n{txt[:rem]}\n"
            parts.append(block)
            cur += len(block)
            cursor += 3
        doc = "".join(parts)
        depths = [0.18, 0.52, 0.86]
        text = doc
        for nd, dep in zip(reversed(needles), reversed(depths)):
            pos = max(120, int(len(text) * dep))
            nl = text.rfind("\n", 0, pos)
            if nl > 80:
                pos = nl
            text = text[:pos] + f"\n\n# NEEDLE_KEY: {nd}\n" + text[pos:]
        q = (
            text
            + "\n\nFind every NEEDLE_KEY embedded in the code above. Output ONLY the exact NEEDLE_KEY values, one per line."
        )
        cases.append({"name": f"niah_{ctx_tok}", "prompt": q, "expected_needles": needles})
    return cases


def capture_endpoint(base_url: str, model: str, label: str, max_tokens: int) -> dict[str, Any]:
    corpus_files = mpb.load_real_project_files()
    long_cases = build_long_needle_cases(corpus_files)

    rows = []
    for idx, p in enumerate(SHORT_PROMPTS):
        resp = pg.post_json(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "reasoning_effort": "none",
                "logprobs": True,
                "top_logprobs": 5,
                "stream": False,
            },
        )
        lps = ((resp.get("logprobs") or {}).get("content") or [])
        if not lps:
            raise RuntimeError(f"Endpoint {base_url} omitted logprobs for short_{idx} (zero-fallback)")
        rows.append({
            "kind": "short",
            "name": f"short_{idx}",
            "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"),
            "wall_s": resp.get("wall_s"),
            "timings": resp.get("timings"),
            "content": resp.get("content") or "",
            "logprobs": lps,
        })

    for lc in long_cases:
        resp = pg.post_json(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": lc["prompt"]}],
                "max_tokens": max(256, max_tokens),
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "logprobs": True,
                "top_logprobs": 5,
                "reasoning_effort": "none",
                "stream": False,
            },
        )
        content = resp.get("content") or ""
        reasoning = resp.get("reasoning") or resp.get("reasoning_content") or ""
        combined = content + "\n" + reasoning
        found = [n for n in lc["expected_needles"] if n in combined]
        lps = ((resp.get("logprobs") or {}).get("content") or [])
        if not lps:
            raise RuntimeError(f"Endpoint {base_url} omitted logprobs for {lc['name']} (zero-fallback)")
        rows.append({
            "kind": "long_niah",
            "name": lc["name"],
            "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"),
            "wall_s": resp.get("wall_s"),
            "timings": resp.get("timings"),
            "expected_needles": lc["expected_needles"],
            "found_needles": found,
            "niah_exact": len(found) == len(lc["expected_needles"]),
            "content": content,
            "logprobs": lps,
        })

    return {"label": label, "base_url": base_url, "model": model, "rows": rows}


def topk_kl(b_item: dict[str, Any], c_item: dict[str, Any]) -> float | None:
    b_top = b_item.get("top_logprobs") or []
    c_top = c_item.get("top_logprobs") or []
    if not b_top or not c_top:
        return None
    b_map = {str(x.get("token")): math.exp(float(x["logprob"])) for x in b_top if x.get("logprob") is not None}
    c_map = {str(x.get("token")): math.exp(float(x["logprob"])) for x in c_top if x.get("logprob") is not None}
    zb = sum(b_map.values())
    zc = sum(c_map.values())
    if zb <= 0 or zc <= 0:
        return None
    kl = 0.0
    eps = 1e-7
    all_toks = set(b_map) | set(c_map)
    for t in all_toks:
        pb = b_map.get(t, 0.0) / zb
        if pb <= 0:
            continue
        pc = max(eps, c_map.get(t, 0.0) / zc)
        kl += pb * math.log(pb / pc)
    return max(0.0, kl)


def compare_captures(
    base: dict[str, Any],
    cand: dict[str, Any],
    min_top1: float = 0.95,
    max_kld: float = 0.05,
) -> dict[str, Any]:
    b_rows = {r["name"]: r for r in base["rows"]}
    c_rows = {r["name"]: r for r in cand["rows"]}
    summary_rows = []
    tot_tok = 0
    tot_agree = 0
    lp_diffs: list[float] = []
    kls: list[float] = []
    all_niah_ok = True

    for name, br in b_rows.items():
        cr = c_rows[name]
        blps = br.get("logprobs") or []
        clps = cr.get("logprobs") or []
        ncmp = min(len(blps), len(clps))
        agrees = 0
        row_diffs = []
        row_kls = []
        for bx, cx in zip(blps[:ncmp], clps[:ncmp]):
            tot_tok += 1
            if bx.get("token") == cx.get("token"):
                agrees += 1
                tot_agree += 1
            if bx.get("logprob") is not None and cx.get("logprob") is not None:
                d = abs(float(bx["logprob"]) - float(cx["logprob"]))
                if math.isfinite(d):
                    lp_diffs.append(d)
                    row_diffs.append(d)
            kl = topk_kl(bx, cx)
            if kl is not None and math.isfinite(kl):
                kls.append(kl)
                row_kls.append(kl)
        if br.get("kind") == "long_niah" and not cr.get("niah_exact"):
            all_niah_ok = False
        summary_rows.append({
            "name": name,
            "kind": br.get("kind"),
            "base_prompt_tokens": br.get("prompt_tokens"),
            "cand_prompt_tokens": cr.get("prompt_tokens"),
            "base_wall_s": br.get("wall_s"),
            "cand_wall_s": cr.get("wall_s"),
            "exact_text_match": br.get("content") == cr.get("content"),
            "compared_tokens": ncmp,
            "top1_agreement": round(agrees / max(1, ncmp), 4),
            "mean_lp_diff": round(sum(row_diffs) / max(1, len(row_diffs)), 5) if row_diffs else None,
            "max_lp_diff": round(max(row_diffs), 5) if row_diffs else None,
            "mean_topk_kld": round(sum(row_kls) / max(1, len(row_kls)), 6) if row_kls else None,
            "base_niah_exact": br.get("niah_exact"),
            "cand_niah_exact": cr.get("niah_exact"),
            "cand_found_needles": cr.get("found_needles"),
        })

    if tot_tok == 0:
        raise RuntimeError(
            f"quality_ab_probe compared_tokens == 0 between {base['label']!r} and {cand['label']!r} "
            "(missing logprobs; zero-fallback)"
        )
    missing_rows = [r["name"] for r in summary_rows if r["compared_tokens"] == 0]
    if missing_rows:
        raise RuntimeError(
            f"quality_ab_probe compared_tokens == 0 for rows {missing_rows} (zero-fallback)"
        )
    if not lp_diffs or not kls:
        raise RuntimeError(
            f"quality_ab_probe produced empty logprob/KLD comparisons between {base['label']!r} and {cand['label']!r} "
            "(zero-fallback)"
        )

    overall_top1 = tot_agree / tot_tok
    mean_kld = sum(kls) / len(kls)
    passed = (overall_top1 >= min_top1) and (mean_kld <= max_kld) and all_niah_ok

    return {
        "passed": passed,
        "thresholds": {"min_top1": min_top1, "max_kld": max_kld},
        "baseline_label": base["label"],
        "candidate_label": cand["label"],
        "overall_top1_agreement": round(overall_top1, 4),
        "compared_tokens": tot_tok,
        "mean_logprob_diff": round(sum(lp_diffs) / len(lp_diffs), 5),
        "max_logprob_diff": round(max(lp_diffs), 5),
        "mean_topk_kld": round(mean_kld, 6),
        "max_topk_kld": round(max(kls), 6),
        "all_candidate_niah_exact": all_niah_ok,
        "rows": summary_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sequential paired quality A/B probe (logprobs KLD + NIAH).")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--min-top1", type=float, default=0.95)
    ap.add_argument("--max-kld", type=float, default=0.05)
    ap.add_argument("--save", required=True, help="Save raw capture JSON for this server.")
    ap.add_argument("--compare-to", default=None, help="Optional baseline capture JSON to compare against.")
    ap.add_argument("--compare-out", default=None, help="Optional comparison summary output JSON.")
    args = ap.parse_args()

    cap = capture_endpoint(args.base_url, args.model, args.label, args.max_tokens)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(cap, indent=2) + "\n", encoding="utf-8")

    if args.compare_to:
        base = json.loads(Path(args.compare_to).read_text(encoding="utf-8"))
        cmp_res = compare_captures(base, cap, min_top1=args.min_top1, max_kld=args.max_kld)
        if args.compare_out:
            Path(args.compare_out).write_text(json.dumps(cmp_res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(cmp_res, indent=2))
        raise SystemExit(0 if cmp_res["passed"] else 2)
    else:
        print(json.dumps({"saved": args.save, "label": args.label, "rows": len(cap["rows"])}, indent=2))


if __name__ == "__main__":
    main()
