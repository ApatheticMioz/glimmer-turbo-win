#!/usr/bin/env python3
"""Exactness proof for Shared-Prefix Cascade S1 online LSE merge.

Simulates B=8 sequences sharing a 4096-token q4_1 KV prefix plus unique
512-token q4_1 suffixes.  Each partial chunk stores:
    meta = (max_log2_logit, sum(exp2(logit - max)))
    parts = sum(exp2(logit - max) * V)
and chunks are merged with the exact base-2 online LSE math in so_combine.
"""

import numpy as np

B = 8
N_SHARED = 4096
N_PRIVATE = 512
N_KV = N_SHARED + N_PRIVATE
D = 128
SCALE = np.float32(1.0 / np.sqrt(D))
LOG2E = np.float32(1.4426950408889634)
# Matches smallops_attn_q8blk_s1_maskfree launch sizing for B=8, n_kv=4608:
# n_batches = 4608/64 = 72, n_half = 2*n_batches = 144,
# so_s1_chunks = min(144, 656/(2*8)) = 41 shared chunks + 41 private chunks.
N_SH_CHUNKS = 41
N_PR_CHUNKS = 41


def q4_1_quantize_dequantize(x: np.ndarray) -> np.ndarray:
    """Blockwise q4_1 (32 values/block): v = d * q + m, d/m stored as f16."""
    x = x.astype(np.float32)
    flat = x.reshape(-1, 32)
    mn = flat.min(axis=1)
    mx = flat.max(axis=1)
    d = ((mx - mn) / 15.0).astype(np.float16).astype(np.float32)
    m = mn.astype(np.float16).astype(np.float32)
    safe_d = np.where(d == 0.0, np.float32(1.0), d)
    q = np.rint((flat - m[:, None]) / safe_d[:, None])
    q = np.clip(q, 0.0, 15.0)
    out = (d[:, None] * q + m[:, None]).astype(np.float32)
    return out.reshape(x.shape)


def partial_base2(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple:
    """One S1 shared/private chunk partial, base-2 units, float32 math."""
    logits = (q @ k.T) * SCALE * LOG2E
    mx = np.max(logits, axis=-1)
    w = np.exp2(logits - mx[:, None])
    s = np.sum(w, axis=-1, dtype=np.float32)
    acc = (w @ v).astype(np.float32)
    return mx.astype(np.float32), s.astype(np.float32), acc


def merge_so_combine(partials: list, n_rows: int, d: int) -> np.ndarray:
    """Exact so_combine loop order: mx starts -FLT_MAX, sum/r start 0."""
    mx = np.full(n_rows, -np.finfo(np.float32).max, dtype=np.float32)
    sm = np.zeros(n_rows, dtype=np.float32)
    r = np.zeros((n_rows, d), dtype=np.float32)
    for mx_p, s_p, acc_p in partials:
        if np.all(s_p == 0.0):
            continue
        m1 = np.maximum(mx, mx_p)
        s0 = np.exp2(mx - m1)
        s1 = np.exp2(mx_p - m1)
        mx = m1
        sm = s0 * sm + s1 * s_p
        r = s0[:, None] * r + s1[:, None] * acc_p
    norm = np.where(sm != 0.0, sm, np.float32(1.0))
    return (r / norm[:, None]).astype(np.float32)


def full_reference(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Independent float64 attention reference with base-2 softmax."""
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    logits = (q64 @ k64.T) * (float(SCALE) * float(LOG2E))
    logits -= logits.max(axis=-1, keepdims=True)
    w = np.exp2(logits)
    return (w @ v64 / w.sum(axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(20261222)

    # One physical shared q4_1 KV prefix, read once across all B warps.
    k_shared_raw = rng.standard_normal((N_SHARED, D)).astype(np.float32)
    v_shared_raw = rng.standard_normal((N_SHARED, D)).astype(np.float32)
    k_shared = q4_1_quantize_dequantize(k_shared_raw)
    v_shared = q4_1_quantize_dequantize(v_shared_raw)

    # Per-sequence unique q4_1 KV suffixes.
    k_priv = np.zeros((B, N_PRIVATE, D), dtype=np.float32)
    v_priv = np.zeros((B, N_PRIVATE, D), dtype=np.float32)
    for b in range(B):
        k_priv[b] = q4_1_quantize_dequantize(rng.standard_normal((N_PRIVATE, D)).astype(np.float32))
        v_priv[b] = q4_1_quantize_dequantize(rng.standard_normal((N_PRIVATE, D)).astype(np.float32))

    # One decode query row per active sequence (n_rows == B).
    q = rng.standard_normal((B, D)).astype(np.float32)

    # Simulate cascade S1: shared chunks 0..N_SH_CHUNKS-1, private chunks
    # N_SH_CHUNKS..N_SH_CHUNKS+N_PR_CHUNKS-1 in the same parts/meta buffers.
    parts = []
    for chunk in range(N_SH_CHUNKS):
        # Exact equal split used by S1: m/n_chunks with first r chunks +1.
        m = N_SHARED
        base, extra = divmod(m, N_SH_CHUNKS)
        start = chunk * base + min(chunk, extra)
        end = start + base + (1 if chunk < extra else 0)
        kk = k_shared[start:end]
        vv = v_shared[start:end]
        # Shared prefix is visible to every active sequence; q is B x D.
        logits = (q @ kk.T) * SCALE * LOG2E
        mx = np.max(logits, axis=-1)
        w = np.exp2(logits - mx[:, None])
        s = np.sum(w, axis=-1, dtype=np.float32)
        acc = (w @ vv).astype(np.float32)
        parts.append((mx.astype(np.float32), s, acc))

    # Private S1 grid is (N_PR_CHUNKS, B, 2): every row writes its own suffix
    # chunk into the same global chunk slot N_SH_CHUNKS + chunk.
    for chunk in range(N_PR_CHUNKS):
        m = N_PRIVATE
        base, extra = divmod(m, N_PR_CHUNKS)
        start = chunk * base + min(chunk, extra)
        end = start + base + (1 if chunk < extra else 0)
        mx_rows = np.empty(B, dtype=np.float32)
        s_rows = np.empty(B, dtype=np.float32)
        acc_rows = np.empty((B, D), dtype=np.float32)
        for b in range(B):
            kk = k_priv[b, start:end]
            vv = v_priv[b, start:end]
            logits = (q[b] @ kk.T) * SCALE * LOG2E
            mx = np.max(logits)
            w = np.exp2(logits - mx)
            mx_rows[b] = mx
            s_rows[b] = np.sum(w, dtype=np.float32)
            acc_rows[b] = (w @ vv).astype(np.float32)
        parts.append((mx_rows, s_rows, acc_rows))

    merged = merge_so_combine(parts, B, D)

    ref = np.zeros((B, D), dtype=np.float32)
    for b in range(B):
        k_full = np.concatenate([k_shared, k_priv[b]], axis=0)
        v_full = np.concatenate([v_shared, v_priv[b]], axis=0)
        ref[b] = full_reference(q[b:b+1], k_full, v_full)[0]

    diff = np.abs(merged - ref)
    max_abs = float(diff.max())
    per_seq = diff.max(axis=1)
    print(f"B={B} D={D} shared={N_SHARED} private={N_PRIVATE} q4_1 KV")
    print(f"chunks: shared={N_SH_CHUNKS} private={N_PR_CHUNKS} total_parts={len(parts)}")
    print(f"max_abs_diff={max_abs:.9e}")
    print("per_seq_max_abs_diff=" + ", ".join(f"{x:.9e}" for x in per_seq))
    assert max_abs < 1e-5, f"LSE merge error {max_abs} exceeds 1e-5"
    print("PASS: cascade shared+private base-2 LSE merge matches independent full attention < 1e-5")


if __name__ == "__main__":
    main()
