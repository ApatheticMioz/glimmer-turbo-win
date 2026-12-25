#!/usr/bin/env python3
"""Data-driven analytical roofline & 2M VRAM calculator for RTX 3090 (sm_86).

Strictly separates:
  1. Physical Hardware Step Floors & Saturation % (<= 100% HBM BW / Tensor Core peak)
  2. Theoretical Baseline Ceilings Beaten (M=1 HBM decode, cold prefill, FP16 dense, single-stream)

Supports live GGUF inspection (--gguf), built-in model profiles (--model-profile),
context-dependent KV/attention traffic (--kv-ctx, --slots, --kv-global, --kv-swa),
and measured benchmark ingestion (--measured-json).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

# RTX 3090 (sm_86) Hardware Constants
RTX3090_BW_NOMINAL_GBS = 936.2      # 19.5 Gbps * 384-bit / 8
RTX3090_BW_PRACTICAL_GBS = 843.6    # Empirically achievable GDDR6X streaming ceiling
RTX3090_FP16_TC_TFLOPS = 142.0      # Dense FP16 Tensor Core peak (non-sparse)
RTX3090_INT8_TC_TOPS = 284.0        # Dense INT8 Tensor Core peak (non-sparse)
RTX3090_VRAM_GIB = 24.0
DEFAULT_POWER_CAP_W = 262.5

# GGML tensor type block sizes: (block_elements, block_bytes, label)
GGML_TYPE_INFO: dict[int, tuple[int, int, str]] = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    2: (32, 18, "Q4_0"),     # 4.5 bpv
    3: (32, 20, "Q4_1"),     # 5.0 bpv (d:2 + m:2 + 16 data bytes)
    6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"),
    8: (32, 34, "Q8_0"),     # 8.5 bpv (d:2 + 32 data bytes)
    9: (32, 36, "Q8_1"),
    10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    15: (256, 292, "Q8_K"),
    16: (256, 66, "IQ2_XXS"),
    17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"),
    24: (1, 1, "I8"),
    25: (1, 2, "I16"),
    26: (1, 4, "I32"),
    27: (1, 8, "I64"),
    28: (1, 8, "F64"),
    29: (256, 56, "IQ1_M"),
    30: (1, 2, "BF16"),
    34: (256, 54, "TQ1_0"),
    35: (256, 66, "TQ2_0"),
    39: (32, 17, "MXFP4"),
    42: (256, 98, "Q2_0_RCO"),
}

# Built-in verified model profiles (aligned with SPEC.md §3.2 & §4)
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "muse-glimmer-1.5-meta-int4": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,          # excl token_embd for matmul GFLOP/tok (53.02 GFLOP/tok)
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.609,         # 15,686,273,440 B
        "weights_gpu_gb": 14.529897,        # packed Q4U/Q4TC + F32 (14.27 GiB eff on turbo-win)
        "weights_gpu_gib": 14.27,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.6827,     # target + draft + partial head + BF16 conv/score
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-ud-q4kxl": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.609,         # 15,686,273,120 B (418/418 uniform Q4_K)
        "weights_gpu_gb": 14.529897,
        "weights_gpu_gib": 14.27,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.6827,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-unbound-int4": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.609,
        "weights_gpu_gb": 14.529897,
        "weights_gpu_gib": 14.27,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.6827,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-spellbreak-lora": {
        # Profile 3: Unbound INT4-Q4_K base + Spellbreak F16 LoRA adapter (~117.6 MB)
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.718,          # 15,686,273,440 B base + 117,600,192 B F16 LoRA
        "weights_gpu_gb": 14.647,
        "weights_gpu_gib": 14.381,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.80,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-ista-iq3xxs": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 11.760,         # 12,627,774,976 B (9.26 GiB GPU + 2.51 GiB CPU BF16 emb)
        "weights_gpu_gb": 9.943,
        "weights_gpu_gib": 9.26,
        "token_embd_cpu_gib": 2.51,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 11.40,       # 9.94 GB GPU target + draft + conv/score
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-ista-iq2s": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 11.00,
        "weights_gpu_gb": 9.116,
        "weights_gpu_gib": 8.49,
        "token_embd_cpu_gib": 2.51,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 10.55,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "qwen4-35b-a3b-moe": {
        "architecture": "moe",
        "total_params_b": 35.0,
        "active_params_b": 3.0,             # Sparse MoE: ~3B active params per token!
        "gflop_per_tok_total": 6.0,         # 2 * active_params_b, NEVER 2 * total_params_b
        "gflop_per_tok_active": 6.0,
        "weights_file_gib": 18.0,
        "weights_gpu_gb": 19.3,
        "weights_gpu_gib": 18.0,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 0.0,
        "draft_gpu_gib": 0.0,
        "step_weight_read_gb": 3.0,         # active expert weights read per token
        "n_global_layers": 40,
        "n_swa_layers": 0,
        "swa_window": 0,
        "n_kv_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 262144,
    },
}

KV_FORMAT_BITS_PER_VAL: dict[str, float] = {
    "f16": 16.0,    # 16 bits/value
    "q8_0": 8.5,    # 8 bits + 16-bit scale per 32 = 8.5 bits/value
    "q4_1": 5.0,    # 4 bits + 16-bit scale d + 16-bit min m per 32 = 5.0 bits/value
    "q4_0": 4.5,    # 4 bits + 16-bit scale d per 32 = 4.5 bits/value (legacy reference only)
}


def _canon_engine(engine: str) -> str:
    """Canonical engine name; 'llama' is accepted as an alias for 'turbo-win'."""
    return "forge" if str(engine).strip().lower() == "forge" else "turbo-win"


def kv_bytes_per_token(
    fmt: str,
    n_layers: int,
    n_kv_heads: int = 2,
    head_dim: int = 128,
) -> float:
    """Exact KV cache bytes per token for K and V across `n_layers`.

    Examples for Muse Glimmer 1.5 (13 global layers, 2 KV heads, head_dim 128):
      values_per_token = 13 * 2 * 128 * 2 = 6,656
      q4_1 (5.0 b/val) = 4,160 B/tok -> 4.0625 GiB @ 1M, 8.125 GiB @ 2M
      q8_0 (8.5 b/val) = 7,072 B/tok -> 6.90625 GiB @ 1M, 13.8125 GiB @ 2M
    """
    if fmt not in KV_FORMAT_BITS_PER_VAL:
        raise ValueError(f"Unsupported KV format {fmt!r}; expected one of {sorted(KV_FORMAT_BITS_PER_VAL)}")
    vals = n_layers * n_kv_heads * head_dim * 2
    return vals * (KV_FORMAT_BITS_PER_VAL[fmt] / 8.0)


def swa_ring_bytes(
    fmt: str,
    slots: int,
    n_swa_layers: int = 39,
    swa_window: int = 2048,
    n_kv_heads: int = 2,
    head_dim: int = 128,
    engine: str = "turbo-win",
) -> dict[str, float]:
    """Compute SWA ring VRAM footprint scaling per slot and across `slots`.

    - Forge (`max_slots` x 33 pages x 39 layers x 34,816 B): 42.732 MiB/slot (0.33385 GiB @ 8 slots).
    - `glimmer-turbo-win` (`-np 8`, 17,408 cells x 21,216 B): 352.22 MiB (0.34396 GiB @ 8 slots),
      scaling linearly per slot (~44.03 MiB/slot at multi-slot or ~62.2 MiB for -np 1).
    """
    if n_swa_layers <= 0 or swa_window <= 0:
        return {"bytes_per_tok": 0.0, "per_slot_mib": 0.0, "total_mib": 0.0, "total_gib": 0.0}
    engine = _canon_engine(engine)
    bpt = kv_bytes_per_token(fmt, n_swa_layers, n_kv_heads, head_dim)
    logical_slot_bytes = swa_window * bpt
    if engine == "forge" and fmt == "q8_0" and n_swa_layers == 39 and n_kv_heads == 2 and head_dim == 128:
        # 33 pages * 39 layers * 34,816 B per slot
        alloc_slot_bytes = 33 * 39 * 34816
        total_bytes = slots * alloc_slot_bytes
    elif engine == "turbo-win" and fmt == "q8_0" and n_swa_layers == 39 and n_kv_heads == 2 and head_dim == 128:
        # -np 8 uses 17,408 cells * 21,216 B = 352.22 MiB; -np 1 uses ~2,931 cells = 62.2 MiB
        if slots <= 1:
            total_bytes = 62.2 * (2 ** 20)
        else:
            total_bytes = (slots / 8.0) * 17408.0 * bpt
        alloc_slot_bytes = total_bytes / max(1, slots)
    else:
        alloc_slot_bytes = logical_slot_bytes * 1.0625
        total_bytes = slots * alloc_slot_bytes
    return {
        "bytes_per_tok": bpt,
        "logical_per_slot_mib": round(logical_slot_bytes / (2 ** 20), 3),
        "per_slot_mib": round(alloc_slot_bytes / (2 ** 20), 3),
        "total_mib": round(total_bytes / (2 ** 20), 3),
        "total_gib": round(total_bytes / (2 ** 30), 6),
    }


def inspect_gguf(gguf_path: Path) -> dict[str, Any]:
    """Read GGUF header, metadata KV, and tensor descriptors to compute exact tensor bytes & params."""
    def rd(f, n: int) -> bytes:
        b = f.read(n)
        if len(b) != n:
            raise EOFError("Unexpected EOF reading GGUF")
        return b

    def u32(f) -> int:
        return struct.unpack("<I", rd(f, 4))[0]

    def u64(f) -> int:
        return struct.unpack("<Q", rd(f, 8))[0]

    def read_str(f) -> str:
        n = u64(f)
        return rd(f, n).decode("utf-8", "replace")

    SCALAR_FMTS = {
        0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
        4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
        10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
    }

    def read_val(f, t: int, keep: bool = False) -> Any:
        if t in SCALAR_FMTS:
            fmt, sz = SCALAR_FMTS[t]
            raw = rd(f, sz)
            return struct.unpack("<" + fmt, raw)[0] if keep else None
        if t == 8:
            n = u64(f)
            if keep and n <= 4096:
                return rd(f, n).decode("utf-8", "replace")
            f.seek(n, 1)
            return None
        if t == 9:
            et = u32(f)
            n = u64(f)
            if et in SCALAR_FMTS:
                _, sz = SCALAR_FMTS[et]
                if keep and n <= 128:
                    fmt = SCALAR_FMTS[et][0]
                    return [struct.unpack("<" + fmt, rd(f, sz))[0] for _ in range(n)]
                f.seek(sz * n, 1)
                return None
            if et == 8:
                vals = []
                for _ in range(n):
                    s = read_val(f, 8, keep=keep and len(vals) < 32)
                    if keep and len(vals) < 32:
                        vals.append(s)
                return vals if keep else None
            raise ValueError(f"Unsupported GGUF array element type {et}")
        raise ValueError(f"Unsupported GGUF KV type {t}")

    KEEP_SUFFIXES = (
        "general.architecture",
        ".block_count",
        ".context_length",
        ".attention.head_count_kv",
        ".attention.key_length",
        ".attention.sliding_window",
        ".expert_count",
        ".expert_used_count",
        ".embedding_length",
        ".feed_forward_length",
        ".vocab_size",
    )

    with open(gguf_path, "rb") as f:
        magic = rd(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        ver = u32(f)
        n_tensors = u64(f)
        n_kv = u64(f)
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_str(f)
            vtype = u32(f)
            keep = any(key == s or key.endswith(s) for s in KEEP_SUFFIXES)
            val = read_val(f, vtype, keep=keep)
            if keep and val is not None:
                meta[key] = val

        total_elements = 0
        non_embd_elements = 0
        total_tensor_bytes = 0
        cpu_embd_bytes = 0
        type_hist: dict[str, int] = {}

        for _ in range(n_tensors):
            name = read_str(f)
            nd = u32(f)
            dims = [u64(f) for _ in range(nd)]
            ttype = u32(f)
            _off = u64(f)
            elems = 1
            for d in dims:
                elems *= d
            blk_elems, blk_bytes, tname = GGML_TYPE_INFO.get(ttype, (1, 2, f"TYPE_{ttype}"))
            nbytes = (elems // blk_elems) * blk_bytes if elems % blk_elems == 0 else int(math.ceil(elems * blk_bytes / blk_elems))
            total_elements += elems
            total_tensor_bytes += nbytes
            if "token_embd" in name:
                cpu_embd_bytes += nbytes
            else:
                non_embd_elements += elems
            type_hist[tname] = type_hist.get(tname, 0) + 1

    arch = str(meta.get("general.architecture", "")).strip()
    expert_count = 0
    expert_used = 0
    n_layers: int | None = None
    n_kv_heads: int | None = None
    head_dim: int | None = None
    swa_window = 0
    ctx_len: int | None = None
    for k, v in meta.items():
        if k.endswith(".expert_count") and isinstance(v, int):
            expert_count = v
        elif k.endswith(".expert_used_count") and isinstance(v, int):
            expert_used = v
        elif k.endswith(".block_count") and isinstance(v, int):
            n_layers = v
        elif k.endswith(".attention.head_count_kv"):
            if isinstance(v, list) and v:
                n_kv_heads = int(v[0])
            elif isinstance(v, int):
                n_kv_heads = v
        elif k.endswith(".attention.key_length") and isinstance(v, int):
            head_dim = v
        elif k.endswith(".attention.sliding_window") and isinstance(v, int):
            swa_window = v
        elif k.endswith(".context_length") and isinstance(v, int):
            ctx_len = v

    missing = [
        name for name, val in (
            ("general.architecture", arch or None),
            ("block_count", n_layers),
            ("attention.head_count_kv", n_kv_heads),
            ("attention.key_length", head_dim),
            ("context_length", ctx_len),
        )
        if not val or (isinstance(val, int) and val <= 0)
    ]
    if missing:
        raise ValueError(
            f"GGUF missing required architecture metadata ({', '.join(missing)}) in {gguf_path}"
        )
    assert n_layers is not None and n_kv_heads is not None and head_dim is not None and ctx_len is not None

    is_moe = expert_count > 1 and expert_used > 0
    if is_moe:
        # Approximate active params as shared non-expert + (expert_used / expert_count) * expert fraction
        active_b = (non_embd_elements / 1e9) * min(1.0, (expert_used / max(1, expert_count)) + 0.08)
        gflop_active = 2.0 * active_b
    else:
        active_b = non_embd_elements / 1e9
        gflop_active = 2.0 * active_b

    # Muse Glimmer style hybrid detection (39 SWA + 13 global = 52 layers)
    if swa_window > 0 and n_layers == 52:
        n_global = 13
        n_swa = 39
    elif swa_window > 0:
        n_global = max(1, n_layers // 4)
        n_swa = n_layers - n_global
    else:
        n_global = n_layers
        n_swa = 0

    file_size = gguf_path.stat().st_size
    gpu_bytes = total_tensor_bytes
    embd_cpu_gib = 0.0
    if cpu_embd_bytes > 1.2 * (2 ** 30):
        # Large BF16/F32 embeddings (e.g., ISTA 2.51 GiB) stay in CPU RAM when -ot token_embd.weight=CPU
        embd_cpu_gib = cpu_embd_bytes / (2 ** 30)
        gpu_bytes = total_tensor_bytes - cpu_embd_bytes

    return {
        "source": str(gguf_path),
        "gguf_version": ver,
        "architecture": "moe" if is_moe else "dense",
        "arch_name": arch,
        "total_params_b": round(total_elements / 1e9, 6),
        "active_params_b": round(active_b, 6),
        "gflop_per_tok_total": round(2.0 * (total_elements / 1e9), 3),
        "gflop_per_tok_active": round(gflop_active, 3),
        "weights_file_gib": round(file_size / (2 ** 30), 4),
        "weights_gpu_gb": round(gpu_bytes / 1e9, 6),
        "weights_gpu_gib": round(gpu_bytes / (2 ** 30), 4),
        "token_embd_cpu_gib": round(embd_cpu_gib, 4),
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": round((gpu_bytes / 1e9) + 1.15, 4),
        "n_global_layers": n_global,
        "n_swa_layers": n_swa,
        "swa_window": swa_window if swa_window > 0 else (2048 if n_swa > 0 else 0),
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": ctx_len,
        "tensor_type_histogram": type_hist,
    }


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


def _extract_measured_records(measured: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize measured benchmarks from production_gate.py, fast_roi_bench.py, or custom JSON."""
    records: list[dict[str, Any]] = []
    if not isinstance(measured, dict):
        return records

    # Custom direct schema {"measurements": [...]}
    if isinstance(measured.get("measurements"), list):
        for m in measured["measurements"]:
            if isinstance(m, dict):
                records.append(m)

    # production_gate.py saturation schema
    sat = (measured.get("gates") or {}).get("saturation") or measured.get("saturation") or {}
    if isinstance(sat, dict):
        for row in sat.get("decode_ladder") or []:
            if isinstance(row, dict) and row.get("decode_tps"):
                records.append({
                    "label": f"decode_ctx_{row.get('context_tokens', 0)}",
                    "stage": "decode",
                    "context_len": int(row.get("context_tokens") or 0),
                    "concurrency": 1,
                    "tps": float(row["decode_tps"]),
                    "step_ms": row.get("step_ms"),
                    "tokens_per_step": row.get("tokens_per_step") or 1.0,
                })
        for row in sat.get("prefill_ladder") or []:
            if isinstance(row, dict) and row.get("prefill_tps"):
                records.append({
                    "label": f"prefill_ctx_{row.get('context_tokens', 0)}",
                    "stage": "prefill",
                    "context_len": int(row.get("context_tokens") or 0),
                    "concurrency": 1,
                    "tps": float(row["prefill_tps"]),
                    "compute_mode": row.get("compute_mode") or "int8",
                })
        for row in sat.get("multi_stream") or []:
            if isinstance(row, dict) and row.get("aggregate_decode_tps"):
                records.append({
                    "label": f"multistream_n{row.get('concurrency', 1)}",
                    "stage": "batched_decode",
                    "context_len": int(row.get("context_tokens") or 2048),
                    "concurrency": int(row.get("concurrency") or 1),
                    "tps": float(row["aggregate_decode_tps"]),
                })

    # fast_roi_bench.py schema
    secs = measured.get("sections") or {}
    if isinstance(secs, dict):
        sd = secs.get("short_decode") or {}
        if isinstance(sd, dict) and sd.get("cold_decode_tps"):
            records.append({
                "label": "fast_roi_short_decode",
                "stage": "decode",
                "context_len": 256,
                "concurrency": 1,
                "tps": float(sd["cold_decode_tps"]),
            })
        if isinstance(sd, dict) and sd.get("warm_prefill_tps"):
            records.append({
                "label": "fast_roi_warm_restore",
                "stage": "warm_restore",
                "context_len": 256,
                "concurrency": 1,
                "tps": float(sd["warm_prefill_tps"]),
            })
        conc = secs.get("concurrency") or {}
        if isinstance(conc, dict):
            for n_key, cdata in (conc.get("levels") or {}).items():
                if isinstance(cdata, dict) and cdata.get("agg_decode_tps"):
                    records.append({
                        "label": f"fast_roi_conc_n{n_key}",
                        "stage": "batched_decode",
                        "context_len": 2048,
                        "concurrency": int(n_key),
                        "tps": float(cdata["agg_decode_tps"]),
                    })
    return records


def analyze_measurement(
    profile: dict[str, Any],
    kv_ctx: int = 1048576,
    slots: int = 8,
    kv_global: str = "q4_1",
    kv_swa: str = "q8_0",
    engine: str = "turbo-win",
    power_w: float = DEFAULT_POWER_CAP_W,
    bw_nominal: float = RTX3090_BW_NOMINAL_GBS,
    bw_practical: float = RTX3090_BW_PRACTICAL_GBS,
    measured: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce full analytical roofline report separating physical hardware floors vs baselines beaten."""
    engine = _canon_engine(engine)
    gflop_active = float(profile["gflop_per_tok_active"])
    gflop_total = float(profile["gflop_per_tok_total"])
    w_gb = float(profile["step_weight_read_gb"])

    # Physical hardware ceilings (never exceeded on a single pass)
    ridge_fp16_flops_per_byte = (RTX3090_FP16_TC_TFLOPS * 1e3) / bw_nominal
    ridge_int8_tops_per_byte = (RTX3090_INT8_TC_TOPS * 1e3) / bw_nominal

    # M=1 unspeculated HBM decode baseline ceiling (single-token per step)
    m1_traffic_0 = compute_context_traffic_gb(profile, 0, kv_global, kv_swa, tokens_per_step=1)
    m1_floor_nominal_ms = (m1_traffic_0["total_step_traffic_gb"] / bw_nominal) * 1000.0
    m1_floor_practical_ms = (m1_traffic_0["total_step_traffic_gb"] / bw_practical) * 1000.0
    m1_hbm_decode_ceiling_nominal_tps = 1000.0 / m1_floor_nominal_ms
    m1_hbm_decode_ceiling_practical_tps = 1000.0 / m1_floor_practical_ms

    # Dense FP16 & INT8 compute ceilings (tok/s) using active GFLOP/tok (MoE-safe!)
    fp16_compute_ceiling_tps = (RTX3090_FP16_TC_TFLOPS * 1000.0) / gflop_active
    int8_compute_ceiling_tps = (RTX3090_INT8_TC_TOPS * 1000.0) / gflop_active

    # Context ladder physical decode floors (M=1 plain vs M=4 effective speculative step)
    context_ladder = []
    for ctx in (0, 32768, 131072, 524288, 1048576, 2097152):
        if ctx > kv_ctx:
            continue
        tr_m1 = compute_context_traffic_gb(profile, ctx, kv_global, kv_swa, tokens_per_step=1)
        floor_nom_ms = (tr_m1["total_step_traffic_gb"] / bw_nominal) * 1000.0
        floor_prac_ms = (tr_m1["total_step_traffic_gb"] / bw_practical) * 1000.0
        context_ladder.append({
            "context_len": ctx,
            "step_traffic_gb": tr_m1["total_step_traffic_gb"],
            "kv_read_gb": round(tr_m1["global_kv_read_gb"] + tr_m1["swa_kv_read_gb"], 5),
            "physical_step_floor_nominal_ms": round(floor_nom_ms, 3),
            "physical_step_floor_practical_ms": round(floor_prac_ms, 3),
            "m1_plain_decode_ceiling_nominal_tps": round(1000.0 / floor_nom_ms, 2),
            "m1_plain_decode_ceiling_practical_tps": round(1000.0 / floor_prac_ms, 2),
        })

    # KV table across common contexts
    kv_table = {
        "kv_global_fmt": kv_global,
        "kv_swa_fmt": kv_swa,
        "q4_1_bytes_per_tok": kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])),
        "q8_0_bytes_per_tok": kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])),
        "f16_bytes_per_tok": kv_bytes_per_token("f16", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])),
        "q4_1_gib_512k": round(kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 524288 / (2 ** 30), 6),
        "q4_1_gib_1m": round(kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 1048576 / (2 ** 30), 6),
        "q4_1_gib_2m": round(kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 2097152 / (2 ** 30), 6),
        "q8_0_gib_512k": round(kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 524288 / (2 ** 30), 6),
        "q8_0_gib_1m": round(kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 1048576 / (2 ** 30), 6),
        "q8_0_gib_2m": round(kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 2097152 / (2 ** 30), 6),
        "swa_q8_0_ring_8slots_forge": swa_ring_bytes("q8_0", 8, int(profile["n_swa_layers"]), int(profile["swa_window"]), int(profile["n_kv_heads"]), int(profile["head_dim"]), engine="forge"),
        "swa_q8_0_ring_8slots_turbo": swa_ring_bytes("q8_0", 8, int(profile["n_swa_layers"]), int(profile["swa_window"]), int(profile["n_kv_heads"]), int(profile["head_dim"]), engine="turbo-win"),
    }

    vram_budget = compute_vram_budget(profile, kv_ctx, slots, kv_global, kv_swa, engine=engine)

    # Evaluate measured records if provided
    records = _extract_measured_records(measured or {})
    physical_evals = []
    baseline_evals = []
    single_stream_baseline_tps = m1_hbm_decode_ceiling_nominal_tps

    for rec in records:
        label = str(rec.get("label", "unknown"))
        stage = str(rec.get("stage", "decode"))
        ctx_l = int(rec.get("context_len") or 0)
        conc = int(rec.get("concurrency") or 1)
        tps = float(rec.get("tps") or 0.0)
        if tps <= 0.0:
            continue

        tr = compute_context_traffic_gb(
            profile,
            ctx_l,
            kv_global,
            kv_swa,
            tokens_per_step=max(1, conc),
            n_streams=max(1, conc) if stage == "batched_decode" else 1,
        )
        step_floor_nom_ms = (tr["total_step_traffic_gb"] / bw_nominal) * 1000.0
        step_floor_prac_ms = (tr["total_step_traffic_gb"] / bw_practical) * 1000.0

        if stage == "decode":
            step_ms = rec.get("step_ms")
            tok_per_step = float(rec.get("tokens_per_step") or 1.0)
            if step_ms and float(step_ms) > 0:
                meas_step_ms = float(step_ms)
                achieved_bw_gbs = tr["total_step_traffic_gb"] / (meas_step_ms / 1000.0)
                bw_pct_nom = 100.0 * achieved_bw_gbs / bw_nominal
                bw_pct_prac = 100.0 * achieved_bw_gbs / bw_practical
            else:
                # Without explicit step_ms, cannot claim HBM step BW > 100% due to speculative drafting
                meas_step_ms = None
                achieved_bw_gbs = None
                bw_pct_nom = None
                bw_pct_prac = None

            physical_evals.append({
                "label": label,
                "stage": stage,
                "context_len": ctx_l,
                "physical_step_floor_nominal_ms": round(step_floor_nom_ms, 3),
                "physical_step_floor_practical_ms": round(step_floor_prac_ms, 3),
                "measured_step_ms": round(meas_step_ms, 3) if meas_step_ms is not None else None,
                "achieved_bw_gbs": round(achieved_bw_gbs, 2) if achieved_bw_gbs is not None else None,
                "hbm_saturation_nominal_pct": round(min(100.0, bw_pct_nom), 2) if bw_pct_nom is not None else None,
                "hbm_saturation_practical_pct": round(min(100.0, bw_pct_prac), 2) if bw_pct_prac is not None else None,
                "physical_bound_valid": (bw_pct_nom <= 100.0) if bw_pct_nom is not None else True,
            })

            ctx_m1_ceiling = 1000.0 / step_floor_nom_ms
            baseline_evals.append({
                "label": label,
                "baseline_name": "m1_unspeculated_hbm_decode_ceiling",
                "baseline_ceiling_tps": round(ctx_m1_ceiling, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / ctx_m1_ceiling, 3),
                "beats_baseline": tps > ctx_m1_ceiling,
                "effective_tokens_per_step": tok_per_step,
            })

        elif stage == "prefill":
            achieved_tflops = (tps * gflop_active) / 1000.0
            cmode = str(rec.get("compute_mode") or "int8")
            peak = RTX3090_INT8_TC_TOPS if cmode == "int8" else RTX3090_FP16_TC_TFLOPS
            sat_pct = 100.0 * achieved_tflops / peak
            physical_evals.append({
                "label": label,
                "stage": stage,
                "context_len": ctx_l,
                "achieved_tflops_active": round(achieved_tflops, 2),
                "hardware_peak_label": f"{cmode}_tc",
                "hardware_peak_tflops": peak,
                "compute_saturation_pct": round(min(100.0, sat_pct), 2),
                "physical_bound_valid": sat_pct <= 100.0,
            })
            baseline_evals.append({
                "label": label,
                "baseline_name": "fp16_dense_compute_ceiling",
                "baseline_ceiling_tps": round(fp16_compute_ceiling_tps, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / fp16_compute_ceiling_tps, 3),
                "beats_baseline": tps > fp16_compute_ceiling_tps,
            })

        elif stage == "warm_restore":
            # Cold prefill baseline ceiling vs warm CoW radix restore
            cold_prefill_ceiling = fp16_compute_ceiling_tps
            baseline_evals.append({
                "label": label,
                "baseline_name": "cold_prefill_fp16_ceiling",
                "baseline_ceiling_tps": round(cold_prefill_ceiling, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / cold_prefill_ceiling, 2),
                "beats_baseline": tps > cold_prefill_ceiling,
            })

        elif stage == "batched_decode":
            # Batch N amortizes weights across N concurrent sequences. The plain ceiling below
            # assumes each stream emits exactly one token per model step; batched speculative
            # decode (e.g. ZE trees in Forge / llama.cpp) can emit >1 token per stream per step,
            # so exceeding this plain ceiling WITHOUT step_ms is not a physical violation.
            batch_step_floor_ms = (tr["total_step_traffic_gb"] / bw_nominal) * 1000.0
            batch_hbm_ceiling_tps = (conc * 1000.0) / batch_step_floor_ms
            rec_step_ms = rec.get("step_ms")
            if rec_step_ms is not None and float(rec_step_ms) > 0:
                meas_step_ms = float(rec_step_ms)
                achieved_bw_gbs = tr["total_step_traffic_gb"] / (meas_step_ms / 1000.0)
                bw_pct_nom = 100.0 * achieved_bw_gbs / bw_nominal
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "measured_step_ms": round(meas_step_ms, 3),
                    "achieved_bw_gbs": round(achieved_bw_gbs, 2),
                    "hbm_saturation_nominal_pct": round(bw_pct_nom, 2),
                    "physical_bound_valid": bw_pct_nom <= 100.0,
                })
            elif conc == 1 and tps > batch_hbm_ceiling_tps:
                # Speculative N=1 emits multiple tokens per step (cannot compute step BW without step_ms)
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "m1_unspeculated_hbm_ceiling_tps": round(batch_hbm_ceiling_tps, 2),
                    "measured_aggregate_tps": round(tps, 2),
                    "hbm_saturation_nominal_pct": None,
                    "physical_bound_valid": True,
                    "note": "Speculative decode at N=1 emits multiple tokens per step; step_ms required for HBM %.",
                })
            elif tps > batch_hbm_ceiling_tps:
                # Batched speculation at N>1: physically valid until proven otherwise with step_ms.
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "batched_hbm_ceiling_nominal_tps": round(batch_hbm_ceiling_tps, 2),
                    "measured_aggregate_tps": round(tps, 2),
                    "hbm_saturation_nominal_pct": None,
                    "physical_bound_valid": True,
                    "note": "Batched speculative decode emits >1 token/stream/step; aggregate output can exceed the plain one-token-per-stream ceiling. step_ms required for HBM saturation %.",
                })
            else:
                sat_pct = 100.0 * tps / batch_hbm_ceiling_tps
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "batched_hbm_ceiling_nominal_tps": round(batch_hbm_ceiling_tps, 2),
                    "measured_aggregate_tps": round(tps, 2),
                    "hbm_saturation_nominal_pct": round(min(100.0, sat_pct), 2),
                    "physical_bound_valid": sat_pct <= 100.0,
                })
            baseline_evals.append({
                "label": label,
                "baseline_name": "single_stream_m1_hbm_decode_ceiling",
                "baseline_ceiling_tps": round(single_stream_baseline_tps, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / single_stream_baseline_tps, 3),
                "beats_baseline": tps > single_stream_baseline_tps,
            })

    return {
        "schema_version": "roofline/2.0",
        "hardware": {
            "device": "NVIDIA GeForce RTX 3090 (sm_86)",
            "vram_gib": RTX3090_VRAM_GIB,
            "bw_nominal_gbs": bw_nominal,
            "bw_practical_gbs": bw_practical,
            "fp16_tc_tflops": RTX3090_FP16_TC_TFLOPS,
            "int8_tc_tops": RTX3090_INT8_TC_TOPS,
            "power_cap_w": power_w,
            "ridge_fp16_flop_per_byte": round(ridge_fp16_flops_per_byte, 2),
            "ridge_int8_op_per_byte": round(ridge_int8_tops_per_byte, 2),
        },
        "model": {
            "architecture": profile["architecture"],
            "total_params_b": profile["total_params_b"],
            "active_params_b": profile["active_params_b"],
            "gflop_per_tok_total": gflop_total,
            "gflop_per_tok_active": gflop_active,
            "weights_gpu_gb": profile["weights_gpu_gb"],
            "weights_gpu_gib": profile["weights_gpu_gib"],
            "step_weight_read_gb": w_gb,
            "n_global_layers": profile["n_global_layers"],
            "n_swa_layers": profile["n_swa_layers"],
            "swa_window": profile["swa_window"],
            "n_kv_heads": profile["n_kv_heads"],
            "head_dim": profile["head_dim"],
            "max_position_embeddings": profile["max_position_embeddings"],
        },
        "kv_and_vram_budget": {
            "kv_table": kv_table,
            "active_budget": vram_budget,
        },
        "physical_hardware_floors": {
            "description": "Physical step floors & achieved % of RTX 3090 HBM BW / Tensor Core peaks (must remain <= 100%).",
            "m1_zero_ctx_step_floor_nominal_ms": round(m1_floor_nominal_ms, 3),
            "m1_zero_ctx_step_floor_practical_ms": round(m1_floor_practical_ms, 3),
            "context_ladder": context_ladder,
            "measured_evaluations": physical_evals,
        },
        "theoretical_baselines_beaten": {
            "description": "Comparison against plain baseline theoretical ceilings (M=1 unspeculated HBM decode, cold prefill, FP16 dense compute, single-stream decode).",
            "baseline_ceilings": {
                "m1_unspeculated_hbm_decode_nominal_tps": round(m1_hbm_decode_ceiling_nominal_tps, 2),
                "m1_unspeculated_hbm_decode_practical_tps": round(m1_hbm_decode_ceiling_practical_tps, 2),
                "fp16_dense_compute_tps": round(fp16_compute_ceiling_tps, 2),
                "int8_compute_tps": round(int8_compute_ceiling_tps, 2),
            },
            "measured_comparisons": baseline_evals,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Data-driven RTX 3090 roofline & 2M VRAM calculator."
    )
    ap.add_argument("--gguf", default=None, help="Path to GGUF file to inspect dynamically")
    ap.add_argument(
        "--model-profile",
        default="muse-glimmer-1.5-meta-int4",
        choices=sorted(MODEL_PROFILES.keys()),
        help="Built-in model profile when --gguf is omitted",
    )
    ap.add_argument("--kv-ctx", type=int, default=1048576, help="Total KV pool tokens (e.g. 1048576 or 2097152)")
    ap.add_argument("--slots", type=int, default=8, help="Concurrent serving slots (-np)")
    ap.add_argument("--kv-global", default="q4_1", choices=sorted(KV_FORMAT_BITS_PER_VAL.keys()))
    ap.add_argument("--kv-swa", default="q8_0", choices=sorted(KV_FORMAT_BITS_PER_VAL.keys()))
    ap.add_argument("--engine", default="turbo-win", choices=["turbo-win", "llama", "forge"])
    ap.add_argument("--measured-json", default=None, help="Optional measured benchmark JSON to analyze")
    ap.add_argument("--power-w", type=float, default=DEFAULT_POWER_CAP_W)
    ap.add_argument("--bw-nominal", type=float, default=RTX3090_BW_NOMINAL_GBS)
    ap.add_argument("--bw-practical", type=float, default=RTX3090_BW_PRACTICAL_GBS)
    ap.add_argument("--out", default=None, help="Optional path to write JSON output")
    args = ap.parse_args()

    if args.gguf:
        profile = inspect_gguf(Path(args.gguf))
    else:
        profile = dict(MODEL_PROFILES[args.model_profile])
        profile["profile_name"] = args.model_profile

    measured = None
    if args.measured_json:
        measured = json.loads(Path(args.measured_json).read_text(encoding="utf-8"))

    report = analyze_measurement(
        profile=profile,
        kv_ctx=args.kv_ctx,
        slots=args.slots,
        kv_global=args.kv_global,
        kv_swa=args.kv_swa,
        engine=args.engine,
        power_w=args.power_w,
        bw_nominal=args.bw_nominal,
        bw_practical=args.bw_practical,
        measured=measured,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
