#!/usr/bin/env python3
"""
CPU-only, read-only accuracy & packing proof for Q4_U activation quantization paths:
  Path A: P=2 (8-bit activations, 2 nibble planes) on m16n8k64.s4, group sizes 256/128/64
  Path B: P=1 (4-bit activations, 1 nibble plane) on m16n8k64.s4, group sizes 256/128/64/32
  Baselines: P=3 per-256 (12-bit current fallback) and S8 per-32 (current prefill winner)

The script:
  1. Verifies exact nibble-plane decomposition identities used by the MMA kernels.
  2. Generates Q4_U-like dequantised weights (d, dmin, m per 256-value unit per row).
  3. Tests realistic LLM activation distributions (Gaussian, Student-t4, fixed
     channel outliers at 8x and 20x, random 15x spikes, post-SwiGLU product).
  4. Reports relative L2, per-token median/max relative L2, mean cosine distance,
     SQNR (dB), and ratios versus S8 per-32.
  5. Tests a clipped 4-bit variant (P1_64_clip) and SwiGLU gate/up error.

No GPU, no files in the repository touched.
Run: python verify_u4_p2_p1.py
"""

import numpy as np

np.seterr(over="ignore", invalid="ignore")


# ---------------------------------------------------------------------------
# 0. Exact packing / MMA decomposition identities
# ---------------------------------------------------------------------------
def s4(v):
    """Sign-extend 4-bit two's complement values."""
    v = np.asarray(v, dtype=np.int32) & 0xF
    return np.where(v >= 8, v - 16, v)


def test_decomposition():
    # Weight stored nibble s4 in [-8, 7]; activation q in [-127, 127] (int8 twos complement)
    # Plane split: high nibble signed s4, low nibble unsigned u4.
    q = np.arange(-127, 128, dtype=np.int32)
    hi = s4((q >> 4) & 0xF)
    lo = q & 0xF
    rec8 = (hi << 4) + lo
    assert np.array_equal(rec8, q), "P=2 two-nibble decomposition failed"

    # P=3: 12-bit signed [-2047, 2047], top nibble signed s4, lower two unsigned.
    q12 = np.arange(-2047, 2048, dtype=np.int32)
    p2 = s4((q12 >> 8) & 0xF)
    p1 = (q12 >> 4) & 0xF
    p0 = q12 & 0xF
    rec12 = (p2 << 8) + (p1 << 4) + p0
    assert np.array_equal(rec12, q12), "P=3 three-nibble decomposition failed"

    # Check exactness of m16n8k64.s4 accumulation for worst-case 64-element K tile:
    # s4 weights [-8,7] x s4 activations [-8,7] (range [-7,7] here), K=64.
    rng = np.random.default_rng(0)
    w = rng.integers(-8, 8, size=(64, 64), dtype=np.int32)
    a = rng.integers(-7, 8, size=(64, 256), dtype=np.int32)
    max_prod = np.abs(w).max() * np.abs(a).max() * 64
    max_s32 = max_prod * 256
    assert max_s32 < (1 << 31)
    # int32 MMA accumulation exact (Python ints)
    acc = w.T @ a
    assert np.abs(acc).max() <= max_s32

    # Check bias correction identity on random Q4_U weight block:
    # w = d*s4; x_deq = s*q -> sum w*x = d*s*(s4.q) + (8d-dmin*m)*(s*sum q)
    rng = np.random.default_rng(1)
    W = rng.integers(-8, 8, size=(256, 256), dtype=np.int32)  # s4 nibbles
    x = rng.integers(-7, 8, size=(256,), dtype=np.int32)      # q values
    d = np.float32(0.0123)
    dmin = np.float32(0.0071)
    mem = 17
    bias = np.float32(8.0) * d - dmin * np.float32(mem)
    lhs = ((d * W.astype(np.float32) + bias).astype(np.float64) @ x.astype(np.float64))
    rhs = d.astype(np.float64) * (W.astype(np.float64) @ x.astype(np.float64)) \
        + bias.astype(np.float64) * x.astype(np.float64).sum()
    rel = np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs)
    assert rel < 1e-5, rel
    print("[FRAGMENT] P=2 two-nibble decomposition exact for q in [-127,127]: OK")
    print("[FRAGMENT] P=3 three-nibble decomposition exact for q in [-2047,2047]: OK")
    print("[FRAGMENT] s4 x s4 K=64 MMA worst-case |acc| = %d << int32 max: OK" % max_prod)
    print("[FRAGMENT] Q4_U bias correction identity rel err = %.2e: OK" % rel)


# ---------------------------------------------------------------------------
# 1. Q4_U-like weight generator
# ---------------------------------------------------------------------------
def make_q4u_weights(N, K, rng):
    """Return W_ref [N,K] float32 for Q4_U weights with random d,dmin,m per 256."""
    assert K % 256 == 0
    nu = K // 256
    q = rng.integers(0, 16, size=(N, K), dtype=np.uint8).astype(np.float32)
    d = rng.uniform(0.004, 0.030, size=(N, nu)).astype(np.float16).astype(np.float32)
    dmin = rng.uniform(-0.06, 0.06, size=(N, nu)).astype(np.float16).astype(np.float32)
    m = rng.integers(0, 64, size=(N, nu)).astype(np.uint8).astype(np.float32)
    d_rep = np.repeat(d, 256, axis=1)
    dm_rep = np.repeat(dmin, 256, axis=1)
    m_rep = np.repeat(m, 256, axis=1)
    # exact Q4_U dequant: d*q_orig - dmin*m
    W = (d_rep * q - dm_rep * m_rep).astype(np.float32)
    return W


# ---------------------------------------------------------------------------
# 2. Activation scenarios (M tokens x K)
# ---------------------------------------------------------------------------
def rms_norm_rows(X):
    rms = np.sqrt(np.mean(X.astype(np.float64) ** 2, axis=1, keepdims=True))
    rms = np.where(rms > 0, rms, 1.0)
    return (X / rms).astype(np.float32)


def make_activation(name, M, K, rng):
    if name == "gauss":
        X = rng.standard_normal((M, K)).astype(np.float32)
    elif name == "t4":
        X = rng.standard_t(4, size=(M, K)).astype(np.float32)
    elif name == "chan8":
        # 0.78% fixed channels scaled 8x raw (~1 per 128 channels)
        X = rng.standard_normal((M, K)).astype(np.float32)
        idx = np.arange(0, K, 128)
        X[:, idx] *= 8.0
    elif name == "chan20":
        # 0.24% fixed channels scaled 20x raw (massive-activation pattern)
        X = rng.standard_normal((M, K)).astype(np.float32)
        idx = np.arange(3, K, 416)
        X[:, idx] *= 20.0
    elif name == "spike15":
        # 0.5% random entries scaled 15x (non-channel spikes, e.g. post-SwiGLU)
        X = rng.standard_normal((M, K)).astype(np.float32)
        mask = rng.random((M, K)) < 0.005
        X = np.where(mask, X * 15.0, X)
    elif name == "glu_mix":
        # Post-SwiGLU product: channel-scaled gate/up, heavy-tailed channel products
        scales = np.exp(0.8 * rng.standard_normal(K)).clip(0.2, 8.0).astype(np.float32)
        # add a few extreme channels
        scales[np.arange(0, K, 208)] *= 10.0
        a = rng.standard_normal((M, K)).astype(np.float32) * scales[None, :]
        b = rng.standard_normal((M, K)).astype(np.float32) * scales[None, :]
        silu_a = a / (1.0 + np.exp(-a))
        X = silu_a * b
    else:
        raise ValueError(name)
    return rms_norm_rows(X)


# ---------------------------------------------------------------------------
# 3. Per-group symmetric activation quantization
# ---------------------------------------------------------------------------
def quant_dequant(X, group, qmax, clip_sigma=None):
    """Symmetric absmax per-group quant-dequant.

    X: [M, K] float32, group divides K.
    qmax: 7 (4-bit), 127 (8-bit), 2047 (12-bit).
    clip_sigma: optional float; if set, cap effective amax at clip_sigma * group RMS.
    """
    M, K = X.shape
    assert K % group == 0
    Xg = X.reshape(M, K // group, group).astype(np.float32)
    amax = np.max(np.abs(Xg), axis=2)
    if clip_sigma is not None:
        grms = np.sqrt(np.mean(Xg.astype(np.float64) ** 2, axis=2)).astype(np.float32)
        amax = np.minimum(amax, np.float32(clip_sigma) * grms)
    scale = np.where(amax > 0, amax / np.float32(qmax), np.float32(0.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(qmax) / amax, np.float32(0.0)).astype(np.float32)
    q = np.rint(Xg * inv[:, :, None]).astype(np.int32)
    q = np.clip(q, -qmax, qmax)
    Xd = (q.astype(np.float32) * scale[:, :, None]).reshape(M, K)
    return Xd


# ---------------------------------------------------------------------------
# 4. Metrics
# ---------------------------------------------------------------------------
def metrics(Y, Yref):
    diff = Y.astype(np.float64) - Yref.astype(np.float64)
    rel = np.linalg.norm(diff) / np.linalg.norm(Yref)
    tok_err = np.linalg.norm(diff, axis=1) / np.linalg.norm(Yref, axis=1)
    cos = []
    for t in range(Y.shape[0]):
        a = Y[t].astype(np.float64)
        b = Yref[t].astype(np.float64)
        den = np.linalg.norm(a) * np.linalg.norm(b)
        cos.append(1.0 - float(np.dot(a, b) / den) if den > 0 else 0.0)
    sqnr = 20.0 * np.log10(1.0 / max(rel, 1e-30))
    return rel, float(np.median(tok_err)), float(tok_err.max()), float(np.mean(cos)), sqnr


SCHEMES = [
    # label,          group, qmax, clip_sigma
    ("P3_256 (12b)",  256,  2047, None),
    ("S8_32  (8b)",    32,   127, None),
    ("P2_256 (8b)",   256,   127, None),
    ("P2_128 (8b)",   128,   127, None),
    ("P2_64  (8b)",    64,   127, None),
    ("P1_256 (4b)",   256,     7, None),
    ("P1_128 (4b)",   128,     7, None),
    ("P1_64  (4b)",    64,     7, None),
    ("P1_32  (4b)",    32,     7, None),
    ("P1_64_clip2.5",  64,     7, 2.5),
]


def run_main_table(K=6656, M=32, N=256, seed=20261222):
    scenarios = ["gauss", "t4", "chan8", "chan20", "spike15", "glu_mix"]
    print("\n=== Accuracy: Q4_U dequantised weights, M=%d tokens, N=%d rows, K=%d ===" % (M, N, K))
    print("    rows normalized to RMS=1; rel L2 = ||Y_q-Y_ref||_F / ||Y_ref||_F\n")
    summary = {}
    for si, name in enumerate(scenarios):
        rng = np.random.default_rng(seed + 17 * si)
        W = make_q4u_weights(N, K, rng)
        X = make_activation(name, M, K, rng)
        Yref = X.astype(np.float64) @ W.astype(np.float64).T
        summary[name] = {}
        print("--- scenario: %s ---" % name)
        print("%-16s %8s %8s %8s %8s %8s %8s" % (
            "scheme", "relL2%", "medTok%", "maxTok%", "cos_d", "SQNRdB", "xS8"))
        base = None
        for label, group, qmax, clip in SCHEMES:
            Xd = quant_dequant(X, group, qmax, clip)
            Y = (Xd @ W.T).astype(np.float64)
            rel, med, mx, cos, sqnr = metrics(Y, Yref)
            if label.startswith("S8_32"):
                base = rel
            if base is None:
                xratio = float("nan")
            else:
                xratio = rel / base
            summary[name][label] = (rel, med, mx, cos, sqnr)
            print("%-16s %8.4f %8.4f %8.4f %8.2e %8.2f %8.2f" % (
                label, rel * 100, med * 100, mx * 100, cos, sqnr, xratio))
        print()
    return summary


# ---------------------------------------------------------------------------
# 5. K=19968 (down-projection input width) spot check
# ---------------------------------------------------------------------------
def run_k19968_check():
    K, M, N = 19968, 16, 128
    print("=== K=19968 (Muse down-projection K=78*256) spot check, M=%d N=%d ===" % (M, N))
    for si, name in enumerate(["gauss", "chan20"]):
        rng = np.random.default_rng(9000 + si)
        W = make_q4u_weights(N, K, rng)
        X = make_activation(name, M, K, rng)
        Yref = X.astype(np.float64) @ W.astype(np.float64).T
        print("--- scenario: %s ---" % name)
        for label, group, qmax, clip in SCHEMES:
            if label not in ("P3_256 (12b)", "S8_32  (8b)", "P2_256 (8b)",
                             "P2_64  (8b)", "P1_64  (4b)", "P1_32  (4b)"):
                continue
            Xd = quant_dequant(X, group, qmax, clip)
            Y = (Xd @ W.T).astype(np.float64)
            rel, med, mx, cos, sqnr = metrics(Y, Yref)
            print("  %-16s relL2=%7.4f%%  maxTok=%7.4f%%  cos_d=%.2e  SQNR=%.2f dB" % (
                label, rel * 100, mx * 100, cos, sqnr))
    print()


# ---------------------------------------------------------------------------
# 6. SwiGLU gate/up error (both matmuls share activation quantisation)
# ---------------------------------------------------------------------------
def run_swiglu_check(K=6656, N=256, M=32, seed=777):
    print("=== SwiGLU gate/up output error (silu(gate)*up), K=%d N=%d M=%d ===" % (K, N, M))
    for si, name in enumerate(["gauss", "chan20", "glu_mix"]):
        rng = np.random.default_rng(seed + si)
        Wg = make_q4u_weights(N, K, rng)
        Wu = make_q4u_weights(N, K, rng)
        X = make_activation(name, M, K, rng)
        g = (X.astype(np.float64) @ Wg.astype(np.float64).T)
        u = (X.astype(np.float64) @ Wu.astype(np.float64).T)
        ref = g / (1.0 + np.exp(-g)) * u
        print("--- scenario: %s ---" % name)
        for label, group, qmax, clip in SCHEMES:
            if label not in ("P3_256 (12b)", "S8_32  (8b)", "P2_256 (8b)",
                             "P2_64  (8b)", "P1_64  (4b)", "P1_32  (4b)"):
                continue
            Xd = quant_dequant(X, group, qmax, clip)
            gq = (Xd @ Wg.T).astype(np.float64)
            uq = (Xd @ Wu.T).astype(np.float64)
            out = gq / (1.0 + np.exp(-gq)) * uq
            rel = np.linalg.norm(out - ref) / np.linalg.norm(ref)
            tok = np.linalg.norm(out - ref, axis=1) / np.linalg.norm(ref, axis=1)
            print("  %-16s relL2=%7.4f%%  maxTok=%7.4f%%" % (label, rel * 100, tok.max() * 100))
    print()


# ---------------------------------------------------------------------------
# 7. Rough worst-case outlier-token stress (check decimal scale behavior)
# ---------------------------------------------------------------------------
def run_outlier_ratio_check(K=6656, M=8, N=64):
    print("=== Outlier-ratio stress: channel outlier factor 5x..20x (P2_256 vs S8_32) ===")
    print("%-12s %8s %8s %8s %8s" % ("factor", "P3_256%", "S8_32%", "P2_256%", "P1_64%"))
    for factor in [5, 8, 12, 16, 20]:
        rng = np.random.default_rng(555 + factor)
        W = make_q4u_weights(N, K, rng)
        X = rng.standard_normal((M, K)).astype(np.float32)
        # 0.25% fixed channels at this factor
        idx = np.arange(2, K, 400)
        X[:, idx] *= factor
        X = rms_norm_rows(X)
        Yref = X.astype(np.float64) @ W.astype(np.float64).T
        vals = []
        for label, group, qmax, clip in SCHEMES:
            if label in ("P3_256 (12b)", "S8_32  (8b)", "P2_256 (8b)", "P1_64  (4b)"):
                Xd = quant_dequant(X, group, qmax, clip)
                Y = (Xd @ W.T).astype(np.float64)
                rel = np.linalg.norm(Y - Yref) / np.linalg.norm(Yref)
                vals.append(rel * 100)
        print("%-12s %8.4f %8.4f %8.4f %8.4f" % ("%dx" % factor, vals[0], vals[1], vals[2], vals[3]))
    print()


if __name__ == "__main__":
    print("=== u4 P=2 / P=1 W4A4 accuracy & packing proof (NumPy, CPU) ===")
    test_decomposition()
    summary = run_main_table()
    run_k19968_check()
    run_swiglu_check()
    run_outlier_ratio_check()
    print("DONE")
