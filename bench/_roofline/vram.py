"""VRAM budget and context-traffic computation."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from .constants import RTX3090_VRAM_GIB
from .kv import _canon_engine, kv_bytes_per_token, swa_ring_bytes

def compute_vram_budget(
    profile: dict[str, Any],
    kv_ctx: int,
    slots: int,
    kv_global: str,
    kv_swa: str,
    engine: str,
    include_draft: bool = True,
) -> dict[str, Any]:
    engine = _canon_engine(engine)
    n_global = int(profile["n_global_layers"])
    n_swa = int(profile["n_swa_layers"])
    swa_win = int(profile["swa_window"])
    n_kv_heads = int(profile["n_kv_heads"])
    head_dim = int(profile["head_dim"])

    global_bpt = kv_bytes_per_token(kv_global, n_global, n_kv_heads, head_dim)
    global_kv_bytes = global_bpt * kv_ctx
    global_kv_gib = global_kv_bytes / (2 ** 30)

    swa_info = swa_ring_bytes(kv_swa, slots, n_swa, swa_win, n_kv_heads, head_dim, engine=engine)
    swa_gib = swa_info["total_gib"]

    w_gpu_gib = float(profile["weights_gpu_gib"])
    draft_gib = float(profile.get("draft_gpu_gib", 0.0)) if include_draft else 0.0
    if engine == "forge":
        # Spec §4.2: total(GiB) = W_gpu + 0.30(ctx) + 2.37(DFlash-2 8-slot) + 0.294(Scratch) + SWA + global KV
        ctx_scratch_gib = 0.30 + 0.294
        draft_alloc_gib = 2.37 if include_draft else 0.0
    else:
        # Spec §4.2: total(GiB) = W_gpu + 0.60(ctx/scratch) + 1.755(DFlash) + SWA + global KV
        ctx_scratch_gib = 0.60
        draft_alloc_gib = draft_gib

    total_vram_gib = w_gpu_gib + ctx_scratch_gib + draft_alloc_gib + swa_gib + global_kv_gib
    headroom_gib = RTX3090_VRAM_GIB - total_vram_gib

    return {
        "engine": engine,
        "kv_ctx": kv_ctx,
        "slots": slots,
        "kv_global_fmt": kv_global,
        "kv_swa_fmt": kv_swa,
        "global_bytes_per_tok": round(global_bpt, 2),
        "global_kv_gib": round(global_kv_gib, 6),
        "swa_ring": swa_info,
        "weights_gpu_gib": round(w_gpu_gib, 4),
        "token_embd_cpu_gib": round(float(profile.get("token_embd_cpu_gib", 0.0)), 4),
        "draft_alloc_gib": round(draft_alloc_gib, 4),
        "ctx_and_scratch_gib": round(ctx_scratch_gib, 4),
        "total_vram_gib": round(total_vram_gib, 4),
        "rtx3090_vram_gib": RTX3090_VRAM_GIB,
        "headroom_gib": round(headroom_gib, 4),
        "fits_24gb": headroom_gib >= 0.0,
        "safe_wddm_margin": headroom_gib >= 1.5,
    }

def compute_context_traffic_gb(
    profile: dict[str, Any],
    context_len: int,
    kv_global: str,
    kv_swa: str,
    tokens_per_step: int = 1,
    n_streams: int = 1,
) -> dict[str, float]:
    """Compute per-step weight + attention/KV read & write traffic (GB) at context L.

    `n_streams` models independent concurrent slots in batched decode (each stream reads
    its own KV history while weights are read once per step). Speculative M tokens within
    a single stream keeps `n_streams=1` and varies `tokens_per_step=M`.
    """
    n_global = int(profile["n_global_layers"])
    n_swa = int(profile["n_swa_layers"])
    swa_win = int(profile["swa_window"])
    n_kv_heads = int(profile["n_kv_heads"])
    head_dim = int(profile["head_dim"])
    streams = max(1, int(n_streams))

    w_gb = float(profile["step_weight_read_gb"])
    gbpt = kv_bytes_per_token(kv_global, n_global, n_kv_heads, head_dim)
    sbpt = kv_bytes_per_token(kv_swa, n_swa, n_kv_heads, head_dim) if n_swa > 0 else 0.0

    # Global attention reads full cached context `L` per concurrent stream (shared across batched M tokens in 1 stream)
    global_kv_read_gb = (streams * context_len * gbpt) / 1e9
    # SWA reads up to window size per concurrent stream per step
    swa_kv_read_gb = (streams * min(context_len, swa_win) * sbpt) / 1e9 if swa_win > 0 else 0.0
    # KV writes for newly processed tokens
    kv_write_gb = (tokens_per_step * (gbpt + sbpt)) / 1e9
    total_gb = w_gb + global_kv_read_gb + swa_kv_read_gb + kv_write_gb
    return {
        "context_len": context_len,
        "tokens_per_step": tokens_per_step,
        "n_streams": streams,
        "weight_traffic_gb": round(w_gb, 5),
        "global_kv_read_gb": round(global_kv_read_gb, 5),
        "swa_kv_read_gb": round(swa_kv_read_gb, 5),
        "kv_write_gb": round(kv_write_gb, 5),
        "total_step_traffic_gb": round(total_gb, 5),
    }
