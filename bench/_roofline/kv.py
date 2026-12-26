"""KV-cache byte accounting for global and sliding-window formats."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from .constants import KV_FORMAT_BITS_PER_VAL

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
