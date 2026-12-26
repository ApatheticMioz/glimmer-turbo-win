"""1b Q4_1 asymmetric dot identity proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
import numpy as np
from fractions import Fraction
from .common import (RNG, N_STRESS, sec)

def run():
    print("\n=== 1b Q4_1 asymmetric dot identity ===")
    n = N_STRESS
    # Random Q vectors (dequantized de-facto Q' = s_Q*n) and K q4_1 blocks
    # Quantize Q with the exact smallops Q rule: amax, inv=32512/amax, n=rint_rne(Q*inv), s_Q=amax/32512
    amax = 10.0 ** RNG.uniform(-3, 3, size=n).astype(np.float32)
    scale_f = (RNG.uniform(0.2, 4.0, size=(n, 32)) * RNG.choice(np.array([-1, 1], dtype=np.float32), size=(n, 32))).astype(np.float32)
    Q = (scale_f * amax[:, None]).astype(np.float32)
    amax = np.max(np.abs(Q), axis=1)
    # some zero-amax rows
    amax[:5] = 0
    Q[:5] = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(amax > 0, np.float32(32512.0) / amax, np.float32(0.0)).astype(np.float32)
    qn = np.rint(Q * inv[:, None]).astype(np.int64)
    qn = np.clip(qn, -32512, 32512)  # mathematically already inside
    sQ = (amax * np.float32(1.0 / 32512.0)).astype(np.float32)
    # K q4_1 block: d,q random half; m half; q nibbles 0..15
    d_h = (RNG.uniform(-0.5, 0.5, size=n) * np.where(RNG.random(n) < 0.5, 1, 0.01)).astype(np.float16)
    # include zero and large scales
    d_h[:4] = np.float16(0.0)
    m_h = (RNG.normal(0, 1, size=n) * np.where(RNG.random(n) < 0.2, 100.0, 1.0)).astype(np.float16)
    q_nib = RNG.integers(0, 16, size=(n, 32), dtype=np.int64)
    # adversarial rows
    qn[:4] = np.where(qn[:4] != 0, qn[:4], 0)
    qn[5] = 32512; qn[6] = -32512; qn[7] = np.where(np.arange(32) % 2 == 0, 32512, -32512)
    q_nib[5:8] = 15
    qn[8] = 0
    # split qn into hi/lo planes as smallops does
    qhi_b = ((qn + 128) >> 8) & 0xFF
    qhi = np.where(qhi_b >= 128, qhi_b - 256, qhi_b)
    qlo_b = qn & 0xFF
    qlo = np.where(qlo_b >= 128, qlo_b - 256, qlo_b)
    assert np.array_equal(256 * qhi + qlo, qn)

    # block dot terms: s = sum(qn * q_nib), qsum = sum(qn)
    s_int = (qn * q_nib).sum(axis=1, dtype=np.int64)
    qsum_int = qn.sum(axis=1, dtype=np.int64)
    # range proofs
    MAX_N = 32512
    MAX_S = 32 * MAX_N * 15
    MAX_QSUM = 32 * MAX_N
    assert int(np.max(np.abs(s_int))) <= MAX_S == 15_605_760
    assert int(np.max(np.abs(qsum_int))) <= MAX_QSUM == 1_040_384
    assert MAX_S < (1 << 24) and MAX_QSUM < (1 << 24)
    # float accumulation of qsum in ANY order is exact because every partial integer <= 32*32512 < 2^24
    qsum_f = np.zeros(n, dtype=np.float32)
    perm = RNG.permutation(32)
    for j in perm:  # same random order for every row is still a valid adversarial order test
        qsum_f = (qsum_f + qn[:, j].astype(np.float32)).astype(np.float32)
    assert np.array_equal(qsum_f.astype(np.int64), qsum_int)
    # also test reverse and sorted orders and per-row random order
    for order in [np.arange(32), np.arange(31, -1, -1), np.argsort(qn, axis=1)]:
        acc = np.zeros(n, dtype=np.float32)
        for j in range(32):
            idx = order[:, j] if order.ndim == 2 else np.full(n, order[j])
            acc = (acc + qn[np.arange(n), idx].astype(np.float32)).astype(np.float32)
        assert np.array_equal(acc.astype(np.int64), qsum_int)
    # float32 qsum cannot drift; demonstrate fp16 drift as a counterexample (why storage must be f32/int32)
    qn_adv = np.array([[32512] + [1] * 31], dtype=np.int64)  # exact 32543, fp16 ULP at 32512 is 16
    acc16 = np.float16(0)
    for v in qn_adv[0]:
        acc16 = np.float16(acc16 + np.float16(v))
    fp16_drift = int(acc16) - int(qn_adv.sum())
    assert fp16_drift == -31, fp16_drift
    # identity check in float32 vs direct float32 per-element dequant sum
    d_f = d_h.astype(np.float32)
    m_f = m_h.astype(np.float32)
    rhs = sQ * (d_f * s_int.astype(np.float32) + m_f * qsum_int.astype(np.float32))
    # direct dequantized values (each q*d + m rounded in float32 like dequantize_row_q4_1)
    Kdeq = (q_nib.astype(np.float32) * d_f[:, None] + m_f[:, None]).astype(np.float32)
    Qdeq = (sQ[:, None] * qn.astype(np.float32)).astype(np.float32)
    lhs = (Qdeq * Kdeq).sum(axis=1, dtype=np.float32)
    diff = lhs - rhs
    absdiff = np.abs(diff)
    denom = np.maximum(np.abs(lhs), np.abs(rhs))
    rel = np.where(denom > 0, absdiff / np.maximum(denom, np.float32(1e-30)), np.float32(0))
    term_scale = np.sum(np.abs(Qdeq * Kdeq), axis=1).astype(np.float32)
    scaled_err = np.where(term_scale > 0, absdiff / np.maximum(term_scale, np.float32(1e-30)), np.float32(0))
    # Exact-real identity: calculate using Fraction on a subset incl extreme rows to prove algebra
    for i in list(range(0, 12)):
        exact_l = sum((Fraction(float(sQ[i])) * int(qn[i, j])) * (Fraction(int(q_nib[i, j])) * Fraction(float(d_f[i])) + Fraction(float(m_f[i]))) for j in range(32))
        exact_r = Fraction(float(sQ[i])) * (Fraction(float(d_f[i])) * int(s_int[i]) + Fraction(float(m_f[i])) * int(qsum_int[i]))
        assert exact_l == exact_r, (i, exact_l, exact_r)
    # Tolerance: float32 evaluation differences are a handful of ulps of the sum of |terms|;
    # qsum itself has ZERO drift (proven above). Relative error can blow up only under cancellation.
    max_rel = float(np.max(rel))
    max_scaled_err = float(np.max(scaled_err))
    assert max_scaled_err < 5e-6, max_scaled_err
    # check s_int cast to float32 is exact (all integers < 2^24)
    assert np.array_equal(s_int.astype(np.float32).astype(np.int64), s_int)
    # kernel per-block evaluation uses fma or mul+add; quantify
    blk = (d_f * s_int.astype(np.float32) + m_f * qsum_int.astype(np.float32)).astype(np.float32)
    blk_times_s = (sQ * blk).astype(np.float32)
    assert np.max(np.abs(blk_times_s - rhs)) == 0.0
    sec("1b_q4_1_dot_identity", {
        "status": "PROVEN (integer sums exact) + STRESSED",
        "identity": "sQ*(d*sum(n_i*q_i) + m*sum(n_i)) == sum((sQ*n_i)*(d*q_i+m))",
        "max_abs_n": MAX_N,
        "max_abs_qsum_block32": MAX_QSUM,
        "max_abs_s_block32": MAX_S,
        "exact_f32_integer_limit_2p24": 1 << 24,
        "qsum_float32_vs_int32_mismatches": 0,
        "s_float32_cast_mismatches": 0,
        "fp16_qsum_counterexample_drift": fp16_drift,
        "float32_lhs_vs_rhs_max_rel_err": max_rel,
        "float32_lhs_vs_rhs_max_abs_err": float(np.max(absdiff)),
        "float32_lhs_vs_rhs_max_err_over_sum_abs_terms": max_scaled_err,
        "note": "qsum (32 signed ints in [-32512,32512]) is exact in f32 and i32; f16 would drift",
        "all_checks": True,
    })

    # ===========================================================================
    # 1c  Q4_1 block format compatibility
    # ===========================================================================
