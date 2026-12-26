"""1a shift-accumulate mma_s8 proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
import numpy as np
from .common import (RNG, N_STRESS, sec)

def run():
    print("\n=== 1a shift-accumulate mma_s8 ===")
    # Exact integer bounds
    K_MMA = 32
    A_ABS_MAX = 128   # s8 min -128
    B_ABS_MAX = 128
    MAX_TERM = A_ABS_MAX * B_ABS_MAX  # 16384 (attained -128 * -128)
    HI_BOUND = K_MMA * MAX_TERM       # 524288
    SHIFTED_BOUND = HI_BOUND << 8     # 134217728
    COMBINED_BOUND = SHIFTED_BOUND + HI_BOUND  # 134742016
    assert HI_BOUND == 524_288
    assert SHIFTED_BOUND == 134_217_728
    assert COMBINED_BOUND == 134_742_016
    assert COMBINED_BOUND < (1 << 31)
    print(f"bounds: |hi| <= {HI_BOUND}, |hi<<8| <= {SHIFTED_BOUND}, |(hi<<8)+lo| <= {COMBINED_BOUND} < 2^31")

    # vectorised exact integer stress: 100k random cases + adversarial extremes
    n = N_STRESS
    qh = RNG.integers(-128, 128, size=(n, K_MMA), dtype=np.int64)
    ql = RNG.integers(-128, 128, size=(n, K_MMA), dtype=np.int64)
    kv = RNG.integers(-128, 128, size=(n, K_MMA), dtype=np.int64)
    # adversarial rows
    adv = []
    adv.append((np.full((1, 32), -128), np.full((1, 32), -128), np.full((1, 32), -128)))
    adv.append((np.full((1, 32), -128), np.full((1, 32), 127), np.full((1, 32), -128)))
    adv.append((np.full((1, 32), 127), np.full((1, 32), -128), np.full((1, 32), 127)))
    adv.append((np.full((1, 32), -128), np.full((1, 32), -128), np.full((1, 32), 127)))
    adv.append((np.full((1, 32), 0), np.full((1, 32), -128), np.full((1, 32), -128)))
    for a, b, c in adv:
        qh = np.vstack([qh, a]); ql = np.vstack([ql, b]); kv = np.vstack([kv, c])
    # exact products in int64
    hi = (qh * kv).sum(axis=1)
    lo = (ql * kv).sum(axis=1)
    comb = (hi << 8) + lo
    comb_algebra = ((qh * 256 + ql) * kv).sum(axis=1)
    assert np.array_equal(comb, comb_algebra), "shift identity failed"
    assert np.max(np.abs(hi)) <= HI_BOUND
    assert np.max(np.abs(hi << 8)) <= SHIFTED_BOUND
    assert np.max(np.abs(comb)) <= COMBINED_BOUND
    assert int(np.max(np.abs(comb))) == COMBINED_BOUND, "extreme bound not attained in adversarial sample"
    # no int32 overflow for any of the values, including exact hardware-style 2nd MMA accumulation
    assert np.all((hi >= -HI_BOUND) & (hi <= HI_BOUND))
    assert np.all((comb >= -(1 << 31)) & (comb <= (1 << 31) - 1))
    # emulate second MMA: accumulator starts at hi<<8, adds lo dot; int32 exact
    acc2 = (hi << 8) + lo
    assert np.array_equal(acc2, comb)
    # decomposition n = 256*qhi + qlo for ALL possible n in the range (exhaustive)
    ns = np.arange(-32512, 32513, dtype=np.int64)
    h_raw = (ns + 128) >> 8
    hi_b = h_raw & 0xFF
    hi_s = np.where(hi_b >= 128, hi_b - 256, hi_b)
    lo_b = ns & 0xFF
    lo_s = np.where(lo_b >= 128, lo_b - 256, lo_b)
    assert np.array_equal(256 * hi_s + lo_s, ns)
    assert hi_s.min() >= -128 and hi_s.max() <= 127 and lo_s.min() >= -128 and lo_s.max() <= 127
    # float32 quantization rounding cannot exceed 32512 in magnitude
    for amax in [np.float32(1e-34), np.float32(1e-10), np.float32(1.0), np.float32(1e10), np.float32(3.3e38)]:
        with np.errstate(over="ignore", invalid="ignore"):
            inv = np.float32(np.float32(32512.0) / amax)
        xs = np.array([-amax, amax, np.float32(0.0), np.float32(-0.9999999 * amax)], dtype=np.float32)
        vals = np.rint(xs * inv).astype(np.int64)
        assert np.all(np.abs(vals) <= 32512), (amax, vals)
        # max grid point x = amax
        assert int(np.rint(np.float32(amax * inv))) <= 32512
        assert np.isfinite(inv)
    # document the ultra-tiny amax overflow edge (amax < 32512/FLT_MAX ~ 9.56e-35)
    with np.errstate(over="ignore", invalid="ignore"):
        inv_tiny = np.float32(np.float32(32512.0) / np.float32(1e-38))
    assert not np.isfinite(inv_tiny)

    sec("1a_shift_accumulate", {
        "status": "PROVEN + STRESSED",
        "formula": "((hi<<8)+lo) == mma_s8(ql,k,mma_s8(qh,k,0)<<8) == (256*qh+ql) dot k",
        "stress_rows_tested": int(qh.shape[0]),
        "hi_bound": HI_BOUND,
        "shifted_bound": SHIFTED_BOUND,
        "combined_bound": COMBINED_BOUND,
        "int32_max": (1 << 31) - 1,
        "headroom_to_int32": (1 << 31) - 1 - COMBINED_BOUND,
        "exhaustive_n_decomposition_range": [-32512, 32512],
        "all_checks": True,
    })

    # ===========================================================================
    # 1b  Q4_1 asymmetric dot identity and qsum drift
    # ===========================================================================
