"""Dynamic GGUF header inspection."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from .constants import GGML_TYPE_INFO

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
