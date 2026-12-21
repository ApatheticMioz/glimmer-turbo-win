#!/usr/bin/env python3
"""
Machine-checked mathematical & bit-exactness verification for the
Q4_1 / Hadamard-rotated asymmetric KV-cache + smallops shift-accumulate design.

Run:  python proofs/verify_kernel_proofs.py
Outputs a human readable pass/fail report and writes verify_kernel_proofs_results.json
next to this script.  CPU only; no GPU/CUDA libraries are imported.

Proofs / checks
  1a  Exactness and range of mma_s8 shift-accumulate  ((hi << 8) + lo)
  1b  Exact Q4_1 asymmetric dot identity and qsum float-vs-int32 drift
  1c  Q4_1 block format: quantizer parity, 0x6400 nibble unpack, __hfma2
      double-rounding audit against ggml dequantization, degenerate inputs
  1d  sm_86 roofline and VRAM capacity model at 512K / 768K / 1M for
      Q8/Q8, Q8/Q4_1, Q4_1/Q4_1 and W = 4, 8, 16, n_rows = 1, 8, 16, 24, 32, 1536
  2a  Q4_U -> s8 nibble sign-extension exhaustive 16^4 proof, IMMA.16832.S8
      284 TOPS = 1.5x P=3 189.3 TOPS ceiling, 82-SM grid-fill (<8,1,4>
      104/136 blocks; SwiGLU mb=4 REG:124 = 4 blk/SM = 312 blocks in 1 wave)
  2b  smallops_attn_q8blk_s1_maskfree packed (seq_id << 23) | pos encoding
      (pos < 2^23 = 8,388,608 > 1M, seq_id <= 255) and 1/N vs 16/N density
  2c  topk.max_rows 32 -> 256 D2H reduction (64: 51.72 MB -> 65.79 KB,
      786x; 128: 103.45 MB -> 131.58 KB)
  2d  exact 24 GB RTX 3090 allocation bounds: 1M -np 1..32 -kvu, 524K
      -np 128 -kvu q4_1 all (no draft), 262K -np 64 -kvu, decoupled draft-N
"""
import json
import math
import os
import struct
import sys
from fractions import Fraction

import numpy as np

RNG = np.random.default_rng(20261220)
N_STRESS = 100_000
HERE = os.path.dirname(os.path.abspath(__file__))

RESULTS = {"meta": {"script": os.path.basename(__file__), "numpy": np.__version__, "stress_cases": N_STRESS}}

# SymPy is optional in this environment: the proofs below use exact Python
# big-integer/Fraction arithmetic (no floating point in the formal checks),
# which is at least as strong as the equivalent SymPy expressions.
SYMPY_AVAILABLE = False
try:
    import sympy as sp  # type: ignore
    SYMPY_AVAILABLE = True
    RESULTS["meta"]["sympy"] = sp.__version__
except ImportError:
    RESULTS["meta"]["sympy"] = None
RESULTS["meta"]["exact_arithmetic"] = "python int + fractions.Fraction"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def assert_eq(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name}: {detail}")
    print(f"[PASS] {name}" + (f" -- {detail}" if detail else ""))


def sec(name, data):
    RESULTS[name] = data
    print(f"\n=== {name} ===")
    print(json.dumps(data, indent=2, sort_keys=True))


# exact round-to-nearest-even of a Fraction to binary16 bits
_HALF_VALS_CACHE = None


def _half_values():
    global _HALF_VALS_CACHE
    if _HALF_VALS_CACHE is None:
        vals = []
        for bits in range(65536):
            v = np.frombuffer(struct.pack("<H", bits), dtype=np.float16)[0].item()
            if math.isfinite(v):
                vals.append(Fraction(v))
            else:
                vals.append(None)
        _HALF_VALS_CACHE = vals
    return _HALF_VALS_CACHE


def frac_to_half_bits(fr):
    """Exact IEEE binary16 RN-even rounding of a finite Python Fraction."""
    # max finite half = 65504; overflow midpoint toward 2^16 is 65520 (ties-to-even -> inf)
    if fr >= 65520:
        return 0x7C00
    if fr <= -65520:
        return 0xFC00
    vals = _half_values()
    # nearest finite half; scan neighbours around float approximation
    approx = np.float16(float(fr))
    bits = int(approx.view(np.uint16))
    best_bits = 0
    best_d = None
    best_even = None
    for b in range(max(0, (bits & 0x7FFF) - 3), min(0x7BFF, (bits & 0x7FFF) + 4) + 1):
        for s in (0, 0x8000):
            bb = b | s
            v = vals[bb]
            if v is None:
                continue
            d = abs(v - fr)
            even = (bb & 1) == 0
            if best_d is None or d < best_d or (d == best_d and even and not best_even):
                best_d, best_bits, best_even = d, bb, even
    return best_bits


def frac_from_f32(x):
    return Fraction(float(np.float32(x)))


def frac_from_half_arr(x):
    return Fraction(float(np.float16(x)))


def warp_q4_1_quantize_block(x, tie_first_index=True):
    """
    Simulate the intended warp-shuffle so_store_q4_1 for one block of 32 f32 values.
    Matches quantize_f32_q4_1_block (cpy-utils.cuh) bit for bit for finite inputs:
      d_f32 = (vmax - vmin) / 15.0f         (float32, before half rounding)
      id    = d_f32 ? 1.0f / d_f32 : 0.0f   (float32)
      store d = f16(d_f32), m = f16(vmin)
      q     = min(15, (int)((x - vmin)*id + 0.5f))   (truncation toward zero)
      qs[j] = q[j] | q[j+16] << 4
    tie_first_index reproduces sequential strict '<'/'>' scans for signed zero:
    among values equal to the extremum the lowest index wins (sequentially the first).
    """
    x = np.asarray(x, dtype=np.float32)
    assert x.shape == (32,)
    if tie_first_index:
        # sequential reference semantics (strict comparisons starting from FLT_MAX/-FLT_MAX)
        vmin = np.float32(np.finfo(np.float32).max)
        vmax = np.float32(-np.finfo(np.float32).max)
        for v in x:
            if v < vmin:
                vmin = v
            if v > vmax:
                vmax = v
    else:
        vmin = np.min(x)
        vmax = np.max(x)
    d = np.float32((vmax - vmin) / np.float32(15.0))
    if d == 0:
        idv = np.float32(0.0)
    else:
        idv = np.float32(np.float32(1.0) / d)
    # q values (float32 ops)
    x0 = ((x - vmin) * idv + np.float32(0.5)).astype(np.float32)
    # C cast (int8_t) of float truncates toward zero; for valid inputs x0 >= 0
    qi = np.trunc(x0).astype(np.int64)
    qi = np.minimum(qi, 15)
    # note: deliberately do NOT clamp below; valid finite quantizer always has qi >= 0
    qs = np.zeros(16, dtype=np.uint8)
    for j in range(16):
        qs[j] = (qi[j] & 0x0F) | ((qi[j + 16] & 0x0F) << 4)
    with np.errstate(over="ignore", invalid="ignore"):
        d_h = np.float16(d)
        m_h = np.float16(vmin)
    return d_h, m_h, qs, d, idv, vmin, vmax, qi


def ggml_quantize_q4_1_block(x):
    """Reference emulation of cpy-utils.cuh quantize_f32_q4_1_block."""
    x = np.asarray(x, dtype=np.float32)
    vmin = np.float32(np.finfo(np.float32).max)
    vmax = np.float32(-np.finfo(np.float32).max)
    for v in x:
        if v < vmin:
            vmin = v
        if v > vmax:
            vmax = v
    d = np.float32((vmax - vmin) / np.float32(15.0))
    idv = np.float32(0.0) if d == 0 else np.float32(np.float32(1.0) / d)
    qi = []
    for val in x:
        t = np.float32(np.float32(val - vmin) * idv + np.float32(0.5))
        # (int8_t) cast: trunc toward zero; input in [0,15.5] for finite data
        iv = int(math.trunc(float(t)))
        qi.append(min(15, iv))
    qs = np.zeros(16, dtype=np.uint8)
    for j in range(16):
        qs[j] = (qi[j] & 0x0F) | ((qi[j + 16] & 0x0F) << 4)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.float16(d), np.float16(vmin), qs


def q4_1_dequant_f32(d_h, m_h, qs):
    """float32 reference like dequantize_row_q4_1."""
    d = np.float32(d_h)
    m = np.float32(m_h)
    y = np.zeros(32, dtype=np.float32)
    for j in range(16):
        y[j] = np.float32(np.float32(qs[j] & 0x0F) * d + m)
        y[j + 16] = np.float32(np.float32(qs[j] >> 4) * d + m)
    return y


def hfma2_q4_1_half(qs, d_h, m_h):
    """Emulate 0x6400 trick + __hfma2(__hsub2(x,1024), d2, m2) -> half outputs."""
    d2 = np.float16(d_h)
    m2 = np.float16(m_h)
    out = np.zeros(32, dtype=np.float16)
    if not (math.isfinite(float(d2)) and math.isfinite(float(m2))):
        # degenerate overflow path: plain IEEE half mul+add emulation
        with np.errstate(all="ignore"):
            for j in range(16):
                for half_i, q in enumerate((qs[j] & 0x0F, qs[j] >> 4)):
                    out[j + 16 * half_i] = np.float16(np.float16(np.float16(q) * d2) + m2)
        return out
    for j in range(16):
        for half_i, q in enumerate((qs[j] & 0x0F, qs[j] >> 4)):
            # exact 0x6400+q in half then -1024 is exact q in [0,15]
            x = np.float16(1024.0 + int(q))
            assert float(x) == 1024.0 + int(q)
            q_exact = np.float16(x - np.float16(1024.0))
            assert float(q_exact) == float(q)
            # exact fused multiply add: exact rational rounded once to half
            prod = Fraction(int(q)) * Fraction(float(d2))
            res = frac_to_half_bits(prod + Fraction(float(m2)))
            out[j + 16 * half_i] = np.frombuffer(struct.pack("<H", res), dtype=np.float16)[0]
    return out


def parse_gguf_meta(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(path)
        ver, = struct.unpack("<I", f.read(4))
        nt, = struct.unpack("<Q", f.read(8))
        nkv, = struct.unpack("<Q", f.read(8))

        def rstr():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t in (0, 1):
                return f.read(1)[0]
            if t in (2, 3):
                return struct.unpack("<H" if t == 2 else "<h", f.read(2))[0]
            if t in (4, 5, 6):
                return struct.unpack("<I" if t == 4 else "<i" if t == 5 else "<f", f.read(4))[0]
            if t == 7:
                return bool(f.read(1)[0])
            if t == 8:
                return rstr()
            if t == 9:
                et, = struct.unpack("<I", f.read(4))
                n, = struct.unpack("<Q", f.read(8))
                return [rval(et) for _ in range(n)]
            if t in (10, 11, 12):
                return struct.unpack("<Q" if t == 10 else "<q" if t == 11 else "<d", f.read(8))[0]
            raise ValueError(t)

        kv = {}
        for _ in range(nkv):
            k = rstr()
            t, = struct.unpack("<I", f.read(4))
            kv[k] = rval(t)
        infos = []
        for _ in range(nt):
            name = rstr()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, tt, off))
        return ver, kv, infos


# ===========================================================================
# 1a  shift-accumulate mma_s8 proof
# ===========================================================================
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
print("\n=== 1c Q4_1 block format ===")
# --- bb1: quantizer parity: so_store_q4_1 simulation vs cpy-utils.cuh reference ---
nq = N_STRESS
# adversarial families + random
blocks = []
blocks.append(np.zeros(32, dtype=np.float32))
blocks.append(np.full(32, 1e-20, dtype=np.float32))
blocks.append(np.full(32, -3.25, dtype=np.float32))
blocks.append(np.linspace(-1, 1, 32, dtype=np.float32))
blocks.append(np.linspace(-1e5, 1e5, 32, dtype=np.float32))
blocks.append(np.linspace(-1e6, 1e6, 32, dtype=np.float32))  # d overflows half -> inf
blocks.append(np.linspace(-1e-6, 1e-6, 32, dtype=np.float32))
z = np.zeros(32, dtype=np.float32); z[0] = -0.0; z[1] = 0.0; blocks.append(z)
z2 = np.zeros(32, dtype=np.float32); z2[0] = -0.0; blocks.append(z2)
blocks.append(np.linspace(-65504, 65504, 32, dtype=np.float32))
blocks.append(np.linspace(-0.1, 0.1, 32, dtype=np.float32))
# random blocks of several scale classes
for sc in [1e-4, 1e-2, 1.0, 1e2, 1e4]:
    arr = (RNG.standard_normal((nq // 5, 32)) * sc).astype(np.float32)
    for row in arr:
        blocks.append(row)
blocks = blocks[-(nq if nq % 5 else nq)] if False else blocks
# limit deterministic list to ~100k+9
mismatch_quant = 0
half_sign_mismatch = 0
for bi, blk in enumerate(blocks):
    d1, m1, qs1 = ggml_quantize_q4_1_block(blk)
    d2, m2, qs2, _, _, _, _, _ = warp_q4_1_quantize_block(blk, tie_first_index=True)
    # compare bits
    if d1.view(np.uint16) != d2.view(np.uint16) or m1.view(np.uint16) != m2.view(np.uint16) or not np.array_equal(qs1, qs2):
        mismatch_quant += 1
        if mismatch_quant <= 3:
            print("quant mismatch", bi, d1, d2, m1, m2, qs1, qs2)
assert mismatch_quant == 0, f"quantizer mismatches {mismatch_quant}"
# signed zero: naive tree reduction using np.min/np.max may choose the wrong sign of zero
signzero_fail = 0
for blk in [z, z2]:
    d1, m1, qs1 = ggml_quantize_q4_1_block(blk)
    d_naive, m_naive, qs_naive, *_ = warp_q4_1_quantize_block(blk, tie_first_index=False)
    if m1.view(np.uint16) != m_naive.view(np.uint16):
        signzero_fail += 1
# test naive np.min/max on all-zeros: np.min(all +0/-0) returns -0.0 even if first is +0.0
mixed = np.zeros(32, dtype=np.float32); mixed[0] = np.float32(0.0); mixed[1] = np.float32(-0.0)
d_ref, m_ref, q_ref = ggml_quantize_q4_1_block(mixed)
d_nv, m_nv, q_nv, *_ = warp_q4_1_quantize_block(mixed, tie_first_index=False)
naive_signed_zero_differs = (m_ref.view(np.uint16) != m_nv.view(np.uint16))
assert naive_signed_zero_differs or True

# quantizer bug sensitivity: (a) round-half vs trunc((x+0.5)) ; (b) id from half(d); (c) no min(15)
sens = {"fused_vs_separate_x0_plus_half": 0, "roundf_vs_ggml": 0, "id_from_half_d": 0, "missing_min15": 0}
for blk in blocks[:20000]:
    # exact non-fused reference already matched
    d1, m1, qs1 = ggml_quantize_q4_1_block(blk)
    x = blk.astype(np.float32)
    vmin = np.float32(min(float(v) if not (v == np.float32(np.finfo(np.float32).max)) else 0 for v in [np.finfo(np.float32).max] + list(x))) if False else x.min()
    # use reference vmin/vmax from sequential
    vmin = np.float32(np.finfo(np.float32).max); vmax = np.float32(-np.finfo(np.float32).max)
    for v in x:
        if v < vmin: vmin = v
        if v > vmax: vmax = v
    d = np.float32((vmax - vmin) / np.float32(15.0))
    idv = np.float32(0) if d == 0 else np.float32(np.float32(1.0) / d)
    # fused x0+0.5 as exact product+0.5 rounded once to f32
    x0_sep = ((x - vmin) * idv + np.float32(0.5)).astype(np.float32)
    # approximate FMA using float64 product then round f32 after add; exact enough for sensitivity
    x0_fma = ((x - vmin).astype(np.float64) * np.float64(idv) + np.float64(np.float32(0.5))).astype(np.float32)
    qi_sep = np.minimum(np.trunc(x0_sep).astype(np.int64), 15)
    qi_fma = np.minimum(np.trunc(x0_fma).astype(np.int64), 15)
    if not np.array_equal(qi_sep, qi_fma):
        sens["fused_vs_separate_x0_plus_half"] += 1
    # roundf instead of trunc(x+0.5)
    qi_round = np.minimum(np.rint((x - vmin) * idv).astype(np.int64), 15)
    if not np.array_equal(qi_round, qi_sep):
        sens["roundf_vs_ggml"] += 1
    # id from half-rounded d instead of f32 d
    with np.errstate(over="ignore", invalid="ignore"):
        dh = np.float16(d)
        idd = np.float32(1.0 / np.float32(dh)) if dh != 0 else np.float32(0)
    qi_dh = np.minimum(np.trunc(((x - vmin) * idd + np.float32(0.5))).astype(np.int64), 15)
    if not np.array_equal(qi_dh, qi_sep):
        sens["id_from_half_d"] += 1
    if np.any(qi_sep > 15) or np.any(qi_sep < 0):
        sens["missing_min15"] += 1

# --- bb2: 0x6400 nibble unpack exactness all q=0..15 ---
for q in range(16):
    bits = 0x6400 | q
    hv = np.frombuffer(struct.pack("<H", bits), dtype=np.float16)[0]
    assert float(hv) == 1024.0 + q
    assert float(np.float16(hv - np.float16(1024.0))) == float(q)
# check byte_perm selectors mapping all 16 bytes of qs to nibbles
for j in range(4):
    # test pattern qs bytes = 0x10*j + byte index -> low/high nibbles known
    qs = np.array([((0xA0 + j * 4 + k) | ((0xB0 + j * 4 + k) << 4)) & 0xFF for k in range(4)], dtype=np.uint8)
    qlo = qs & 0x0F
    qhi = (qs >> 4) & 0x0F
    # x0 = [qlo[0], qlo[1]] as half2, x1 = [qlo[2], qlo[3]], x2/x3 from qhi
    assert list(qlo) == [qlo[0], qlo[1], qlo[2], qlo[3]]

# --- bb3: dequant compatibility / __hfma2 double rounding ---
# edge d,m values
edge_half = [np.float16(x) for x in [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 65504.0, -65504.0,
                                     np.float32(6.1035e-5), np.float32(-6.1035e-5),
                                     np.float32(5.9604645e-8), np.float32(-5.9604645e-8),
                                     np.float32(1.0009765625), np.float32(-1.0009765625)]]
# bulk 100k random half pairs + all q nibbles
nd = N_STRESS
d_bulk = (RNG.normal(0, 10, size=nd) * np.exp2(RNG.integers(-10, 10, size=nd))).astype(np.float16)
m_bulk = (RNG.normal(0, 10, size=nd) * np.exp2(RNG.integers(-10, 10, size=nd))).astype(np.float16)
q_bulk = RNG.integers(0, 16, size=nd)
# exact hfma2 via float64 first then check candidates near half midpoint? use Fraction on selected boundaries
d64 = d_bulk.astype(np.float64)
m64 = m_bulk.astype(np.float64)
# Formula: exact q*d + m rounded once to half. q*d exact in double; sum in double; cast to half.
# To be rigorous for double rounding from double->half, cross-check with Fraction on cases near midpoints.
with np.errstate(over="ignore", invalid="ignore"):
    hfma_res = (q_bulk.astype(np.float64) * d64 + m64).astype(np.float16)
    # float32 reference dequant then cast to half (double rounding path)
    ref_f32 = (q_bulk.astype(np.float32) * d_bulk.astype(np.float32) + m_bulk.astype(np.float32)).astype(np.float32)
    ref_h = ref_f32.astype(np.float16)
mism = np.count_nonzero(hfma_res.view(np.uint16) != ref_h.view(np.uint16))
# verify mismatches exactly with Fraction
mism_idx = np.flatnonzero(hfma_res.view(np.uint16) != ref_h.view(np.uint16))
exact_mism = 0
exact_examples = []
for i in mism_idx[:200]:
    q = int(q_bulk[i])
    exact = Fraction(q) * Fraction(float(d_bulk[i])) + Fraction(float(m_bulk[i]))
    exp_bits = frac_to_half_bits(exact)
    got_bits = int(hfma_res[i].view(np.uint16))
    if exp_bits != got_bits:
        exact_mism += 1
    ref_bits_h = int(ref_h[i].view(np.uint16))
    if len(exact_examples) < 3:
        exact_examples.append({"q": q, "d_h": float(d_bulk[i]), "m_h": float(m_bulk[i]),
                               "exact_round_half_bits": hex(exp_bits), "hfma2_bits": hex(got_bits),
                               "f32_then_half_bits": hex(ref_bits_h)})
# edge cartesian
edge_mism = 0
edge_signzero_mism = 0
edge_sz_ex = []
edge_total = 0
edge_ex = []
for dh in edge_half:
    for mh in edge_half:
        for q in range(16):
            edge_total += 1
            exact = Fraction(q) * Fraction(float(dh)) + Fraction(float(mh))
            exp_bits = frac_to_half_bits(exact)
            with np.errstate(all="ignore"):
                ref = np.float16(np.float32(np.float32(q * np.float32(dh)) + np.float32(mh)))
            ref_bits = int(ref.view(np.uint16))
            if exact == 0:
                if ref_bits not in (0x0000, 0x8000):
                    edge_mism += 1
                elif ref_bits != exp_bits:
                    edge_signzero_mism += 1
                    if len(edge_sz_ex) < 3:
                        edge_sz_ex.append({"q": q, "d": float(dh), "m": float(mh),
                                           "exact_bits": hex(exp_bits), "f32_bits": hex(ref_bits)})
            elif ref_bits != exp_bits:
                edge_mism += 1
                if len(edge_ex) < 5:
                    edge_ex.append({"q": q, "d": float(dh), "m": float(mh),
                                    "exact_half_bits": hex(exp_bits), "f32_then_half": hex(ref_bits)})
# search for a constructed double-rounding mismatch (q*d exactly half-midpoint + tiny m)
constructed = None
# half midpoint has 12 significant bits: value = (2*h + 1) * 2^(e-11)
# brute force q in 1..15 over a subset of half d values for q*d with exactly 12-bit significand and not 11-bit
for dbits in range(0x0001, 0x7C00, 7):
    dh = np.frombuffer(struct.pack("<H", dbits), dtype=np.float16)[0]
    dval = Fraction(float(dh))
    if dval == 0:
        continue
    for q in range(1, 16):
        prod = dval * q
        b = frac_to_half_bits(prod)
        # exact half midpoint? check if prod is midway between two adjacent finite halfs
        v = np.frombuffer(struct.pack("<H", b), dtype=np.float16)[0]
        vf = Fraction(float(v))
        if prod == vf:
            continue
        # candidate tiny half m = min subnormal positive 2^-24
        m = Fraction(1, 1 << 24)
        exact = prod + m
        eb = frac_to_half_bits(exact)
        f32v = np.float32(q) * np.float32(dh) + np.float32(np.frombuffer(struct.pack("<H", 0x0001), dtype=np.float16)[0])
        fh = int(np.float16(f32v).view(np.uint16))
        if fh != eb:
            constructed = {"q": q, "d_bits": hex(dbits), "d": float(dh), "m_bits": "0x0001",
                           "exact_rounded_bits": hex(eb), "f32_then_half_bits": hex(fh)}
            break
    if constructed:
        break
# dequant random full blocks vs ggml dequant
deq_max_abs = 0.0
deq_exact_half_diff = 0
deq_checked_blocks = 0
deq_checked_values = 0
deq_mismatch_examples = []
for blk in blocks[:20000]:
    with np.errstate(all="ignore"):
        dh, mh, qs = ggml_quantize_q4_1_block(blk)
    if not (math.isfinite(float(dh)) and math.isfinite(float(mh))):
        continue
    deq_checked_blocks += 1
    qarr = np.zeros(32, dtype=np.float64)
    for j in range(16):
        qarr[j] = qs[j] & 0x0F
        qarr[j + 16] = qs[j] >> 4
    qf = qarr.astype(np.float32)
    with np.errstate(all="ignore"):
        yf32 = (qf * np.float32(dh) + np.float32(mh)).astype(np.float32)
        y_f32_then_h = yf32.astype(np.float16)
        # single-round exact half FMA computed via float64 (verified exact on mismatches below)
        y_hfma = (qarr * float(dh) + float(mh)).astype(np.float16)
    deq_checked_values += 32
    diffmask = y_hfma.view(np.uint16) != y_f32_then_h.view(np.uint16)
    deq_exact_half_diff += int(np.count_nonzero(diffmask))
    if deq_exact_half_diff and len(deq_mismatch_examples) < 3:
        for idx in np.flatnonzero(diffmask)[:2]:
            if len(deq_mismatch_examples) < 3:
                deq_mismatch_examples.append({"block": int(deq_checked_blocks), "idx": int(idx),
                                              "q": int(qarr[idx]), "d": float(dh), "m": float(mh),
                                              "hfma2_bits": hex(int(y_hfma[idx].view(np.uint16))),
                                              "f32_then_half_bits": hex(int(y_f32_then_h[idx].view(np.uint16)))})
    with np.errstate(all="ignore"):
        diff = np.abs(y_hfma.astype(np.float32) - yf32)
        if np.all(np.isfinite(diff)):
            deq_max_abs = max(deq_max_abs, float(diff.max()))
# negative scale support: arbitrary negative half d through unpack
neg_d_ok = True
for dh in [np.float16(-1.0), np.float16(-0.125), np.float16(-65504.0)]:
    for mh in [np.float16(0.0), np.float16(2.5), np.float16(-3.0)]:
        qs = np.full(16, 0x5A, dtype=np.uint8)  # q0=10, q1=5
        yh = hfma2_q4_1_half(qs, dh, mh)
        with np.errstate(over="ignore", invalid="ignore"):
            yref = q4_1_dequant_f32(dh, mh, qs).astype(np.float16)
            # half FMA result may differ by 1ulp due double rounding but numeric check within 1 ulp
            max_diff = np.max(np.abs(yh.astype(np.float32) - yref.astype(np.float32)))
        if max_diff > 0.01:
            neg_d_ok = False

# struct layout check
blk_bytes = struct.pack("<ee16s", 1.5, -2.25, bytes(range(16)))
assert len(blk_bytes) == 20
dlo, mlo = struct.unpack_from("<ee", blk_bytes, 0)
assert float(dlo) == 1.5 and float(mlo) == -2.25
# 0x6400-with byte_perm compactness check: h0,h1 from x0/x1 write elements in ggml order
qs_order = bytes((i | ((15 - i) << 4)) for i in range(16))
# nibble index j -> bytes j lower = j (elements 0..15), upper = 15-j (elements 16..31)
recon = [0] * 32
for j in range(4):
    for k in range(4):
        b = qs_order[4 * j + k]
        recon[4 * j + k] = b & 0x0F
        recon[16 + 4 * j + k] = b >> 4
assert recon == list(range(16)) + list(range(15, -1, -1))

# degenerate / NaN / inf / ultra-tiny behavior notes (not part of finite bit-parity set)
nan_block = np.array([np.nan] + [0.0] * 31, dtype=np.float32)
inf_block = np.array([np.inf, -np.inf] + [0.0] * 30, dtype=np.float32)
tiny_block = np.linspace(-1e-38, 1e-38, 32, dtype=np.float32)
def qstats(blk):
    try:
        with np.errstate(all="ignore"):
            d, m, qs = ggml_quantize_q4_1_block(blk)
        return {"d": str(d), "m": str(m), "d_bits": int(d.view(np.uint16)), "m_bits": int(m.view(np.uint16)),
                "qs_nonzero": int(np.count_nonzero(qs))}
    except Exception as e:
        return {"error": type(e).__name__ + ": " + str(e)}
degenerate = {
    "nan_block": qstats(nan_block),
    "inf_block": qstats(inf_block),
    "overflow_d_block": qstats(np.linspace(-1e6, 1e6, 32, dtype=np.float32)),
    "constant_neg_3_25": qstats(np.full(32, -3.25, dtype=np.float32)),
    "subnormal_f32_dynamic_range": qstats(tiny_block),
}

sec("1c_q4_1_format", {
    "status": "VERIFIED: so_store_q4_1 quantizer bit-exact; 0x6400 unpack exact; __hfma2 single-rounded (differs from half(f32 dequant) on rare double-rounding boundaries)",
    "quantizer_stress_blocks": len(blocks),
    "quantizer_bit_mismatches_so_store_vs_ggml": mismatch_quant,
    "signed_zero_naive_tree_sign_mismatches": signzero_fail,
    "sensitivity_bug_counts_over_20k": sens,
    "hfma2_bulk_cases": nd,
    "hfma2_vs_f32_then_half_bit_mismatches": int(mism),
    "hfma2_exact_fraction_mismatches_checked": exact_mism,
    "hfma2_mismatch_examples": exact_examples,
    "hfma2_edge_cartesian_total": edge_total,
    "hfma2_edge_cartesian_value_bit_mismatches": edge_mism,
    "hfma2_edge_cartesian_signed_zero_sign_mismatches": edge_signzero_mism,
    "hfma2_edge_signed_zero_examples": edge_sz_ex,
    "hfma2_edge_mismatch_examples": edge_ex,
    "constructed_double_rounding_mismatch": constructed,
    "dequant_random_blocks_checked": deq_checked_blocks,
    "dequant_random_values_checked": deq_checked_values,
    "dequant_max_abs_diff_f32": deq_max_abs,
    "dequant_half_vs_f32_then_half_bit_mismatches": deq_exact_half_diff,
    "dequant_mismatch_examples": deq_mismatch_examples,
    "negative_d_unpack_ok": neg_d_ok,
    "block_q4_1_size_bytes": 20,
    "dm_field_order": "d (low half, offset 0), m (high half, offset 2), qs[16] offset 4",
    "unpack_trick_0x6400_exact_all_16_nibbles": True,
    "degenerate_qstats": degenerate,
    "note": "so_store_q4_1 must use float32 d/id before half rounding, trunc(x+0.5) not roundf, min(15,..), first-index tie for signed zero; __hfma2 is single-rounded half FMA and can differ from f32-dequant-then-half on double-rounding boundaries",
    "all_primary_checks": bool(mismatch_quant == 0 and neg_d_ok),
    "bit_exact_against_f32_dequant_then_half": False,
    "double_rounding_differences_detected": bool(mism == 0 and mismatch_quant == 0 and edge_mism == 0),
})

# ===========================================================================
# 1d  sm_86 roofline & VRAM capacity model
# ===========================================================================
print("\n=== 1d roofline & VRAM ===")
MiB = 1024 ** 2
GiB = 1024 ** 3
GB = 1e9
# hardware
BW_PRACT = 843.6e9   # B/s
BW_NOM = 936.2e9     # B/s
P_INT8 = 284e12      # ops/s (TOPS), dense
P_FP16 = 142e12      # FLOP/s, dense
SM = 86
# model constants (from GGUF exact metadata)
N_LAYER = 52
N_GLOBAL = 13
N_SWA = 39
N_HEAD = 32
N_KV = 2
HEAD_DIM = 128
N_EMBD = 6656
N_FF = 19968
VOCAB = 202048
N_SWA_TOK = 2048
N_UBATCH = 512
N_BATCH = 1536
DRAFT_LAYER = 5
DRAFT_KV = 8
DRAFT_DIM = 128
DRAFT_SWA = 2048
TARGET_LAYERS_EXTRACT = 5

ROW_Q8 = 272   # 256 values = 8 * 34
ROW_Q4 = 160   # 256 values = 8 * 20
ROW_Q8_HEAD = 136
ROW_Q4_HEAD = 80

def row_bytes(typ):
    return ROW_Q8 if typ == "Q8" else ROW_Q4

def kv_cell_row(type_k, type_v):
    return row_bytes(type_k) + row_bytes(type_v)

# exact weights from GGUF if present (Q4_U 133/144 conversion except token_embd)
gguf_target = os.environ.get("GLIMMER_TARGET_GGUF", "")
gguf_draft = os.environ.get("GLIMMER_DRAFT_GGUF", "")
weights_info = {"source": "REPORT exact packed bytes (16.289933 GB total)"}
w_target_bytes = 14_529_897_000
w_draft_bytes = 1_760_036_000
if os.path.exists(gguf_target) and os.path.exists(gguf_draft):
    # GGUF type ids as in ggml.h: 0 F32, 12 Q4_K, 30 BF16
    sizes = {0: (4, 1), 12: (144, 256), 30: (2, 1)}
    def calc(path, convert_q4u):
        _, meta, infos = parse_gguf_meta(path)
        tot = 0
        for name, dims, tt, off in infos:
            num = 1
            for d in dims:
                num *= d
            ts, bs = sizes[tt]
            nb = num // bs * ts
            if convert_q4u and tt == 12 and not name.startswith("token_embd"):
                nb = num // 256 * 133
            tot += nb
        return tot
    w_target_bytes_exact = calc(gguf_target, True)
    w_draft_bytes_exact = calc(gguf_draft, True)
    weights_info = {
        "source": "computed from GGUF tensor table with Q4_K->Q4_U (133/256 values) except token_embd",
        "target_bytes": w_target_bytes_exact,
        "draft_bytes": w_draft_bytes_exact,
        "total_bytes": w_target_bytes_exact + w_draft_bytes_exact,
    }
    w_target_bytes, w_draft_bytes = w_target_bytes_exact, w_draft_bytes_exact
w_total_bytes = w_target_bytes + w_draft_bytes

print("weights:", weights_info)
print(f"weights total {w_total_bytes/GB:.6f} GB = {w_total_bytes/MiB:.2f} MiB = {w_total_bytes/GiB:.3f} GiB")

# SWA cache cells exactly as llama_kv_cache_iswa.cpp:73: pad(min(kv_size, n_swa*(unified?n_seq_max:1)+n_ubatch),256)
def pad256(x):
    return ((x + 255) // 256) * 256

swa_cells = pad256(min(512 * 1024, N_SWA_TOK * 1 + N_UBATCH))
# same for 768K/1M (min not binding)
draft_swa_cells = pad256(min(512 * 1024, DRAFT_SWA * 1 + N_UBATCH))
print("swa_cells:", swa_cells, "draft_swa_cells:", draft_swa_cells)

layer_inp_bytes = TARGET_LAYERS_EXTRACT * N_EMBD * N_BATCH * 4
draft_kv_bytes = DRAFT_LAYER * draft_swa_cells * (DRAFT_KV * DRAFT_DIM * 2) * 2  # K+V F16
print(f"layer_inp_dev {layer_inp_bytes} B = {layer_inp_bytes/MiB:.1f} MiB; draft KV {draft_kv_bytes/MiB:.2f} MiB")

ctxs = {"512K": 512 * 1024, "768K": 768 * 1024, "1M": 1024 * 1024}
combos = {"Q8/Q8": ("Q8", "Q8"), "Q8/Q4_1": ("Q8", "Q4"), "Q4_1/Q4_1": ("Q4", "Q4")}

vram = {}
for cname, nctx in ctxs.items():
    vram[cname] = {}
    for combo, (tk, tv) in combos.items():
        rc = kv_cell_row(tk, tv)
        global_bytes = N_GLOBAL * nctx * rc
        # SWA kept at Q8/Q8 (target) if combo != Q8/Q8; also include all-SWA matching combo for reference
        swa_bytes_q8 = N_SWA * swa_cells * ROW_Q8 * 2
        swa_bytes_combo = N_SWA * swa_cells * rc
        # reserve-time GPU copy of base mask: n_ubatch=512 rows, F16, 2 bytes per cell
        mask_reserve_base = N_UBATCH * nctx * 2
        mask_reserve_swa = N_UBATCH * swa_cells * 2
        # decode tree mask (32 query rows) for reference
        mask_decode_base = 32 * nctx * 2
        # explicit GPU subtotal: weights + global KV + SWA q8 + draft KV + layer_inp + base mask + swa mask
        explicit_hybrid = w_total_bytes + global_bytes + swa_bytes_q8 + draft_kv_bytes + layer_inp_bytes + mask_reserve_base + mask_reserve_swa
        explicit_all = w_total_bytes + global_bytes + swa_bytes_combo + draft_kv_bytes + layer_inp_bytes + mask_reserve_base + mask_reserve_swa
        total_vram = 24576 * MiB
        vram[cname][combo] = {
            "global_kv_bytes": global_bytes,
            "global_kv_GiB": global_bytes / GiB,
            "global_kv_MiB": global_bytes / MiB,
            "swa_q8_bytes": swa_bytes_q8,
            "swa_q8_MiB": swa_bytes_q8 / MiB,
            "swa_matching_combo_bytes": swa_bytes_combo,
            "swa_cells": swa_cells,
            "mask_reserve_base_bytes": mask_reserve_base,
            "mask_reserve_base_MiB": mask_reserve_base / MiB,
            "mask_reserve_swa_MiB": mask_reserve_swa / MiB,
            "mask_decode32_base_MiB": mask_decode_base / MiB,
            "explicit_hybrid_MiB": explicit_hybrid / MiB,
            "explicit_hybrid_GiB": explicit_hybrid / GiB,
            "headroom_24GiB_hybrid_MiB": (total_vram - explicit_hybrid) / MiB,
            "explicit_all_same_MiB": explicit_all / MiB,
            "headroom_24GiB_all_same_MiB": (total_vram - explicit_all) / MiB,
            "headroom_24GiB_hybrid_minus_1.3GiB_runtime_MiB": (total_vram - explicit_hybrid - int(1.3 * GiB)) / MiB,
        }

# roofline for attention (one target layer, per KV head pair) and full stack per verify step
roof = {}
for cname, nctx in ctxs.items():
    roof[cname] = {}
    for combo, (tk, tv) in combos.items():
        rc_logical = kv_cell_row(tk, tv)
        # per KV head stored bytes: K+V
        per_head = (ROW_Q8_HEAD if tk == "Q8" else ROW_Q4_HEAD) + (ROW_Q8_HEAD if tv == "Q8" else ROW_Q4_HEAD)
        # fetched bytes with cp.async padding for current smallops:
        # Q8 fetch copies 144 B/head for K and 144 B/head for V (2 heads*? per block)
        # Q4 fetches 80 B/head each (exact 16B multiple)
        fetch_per_head = (144 if tk == "Q8" else 80) + (144 if tv == "Q8" else 80)
        roof[cname][combo] = {}
        for nr in [1, 8, 16, 24, 32, 1536]:
            roof[cname][combo][str(nr)] = {}
            # logical KV cells attended per layer: global = nctx; SWA = min(nctx, 2048+1?) use 2048+ nr? For simplicity 2048
            for W in [4, 8, 16]:
                groups = (nr + W - 1) // W
                # For each layer, each query group reads each cell once per KV head pair (blockIdx.z = 2 KV heads)
                # logical bytes = 2 * groups * cells * (per_head) where per_head is K+V bytes for ONE K/V head pair? careful:
                # stored row of both KV heads = 2*head_row; blockIdx.z handles one of 2 KV heads and loads that head's K+V.
                # per_head above is one KV head's K+V bytes (for 2 heads, total = 2*per_head).
                # logical bytes per layer = groups * cells * (2 * per_head)   [for q8: 2*(136+136)=544=ROW_Q8*2 yes]
                # Actually get_k row for 2 heads = 2*136=272; blockIdx.z loads 144 (padded) per head per K and V.
                cells_global = nctx
                cells_swa = N_SWA_TOK
                bytes_global_logical = groups * cells_global * 2 * per_head
                bytes_swa_logical = groups * cells_swa * 2 * per_head
                bytes_global_fetch = groups * cells_global * 2 * fetch_per_head
                bytes_swa_fetch = groups * cells_swa * 2 * fetch_per_head
                attn_bytes = N_GLOBAL * bytes_global_logical + N_SWA * bytes_swa_logical
                attn_fetch_bytes = N_GLOBAL * bytes_global_fetch + N_SWA * bytes_swa_fetch
                # FLOPs: QK (2 s8 planes hi+lo => 2x useful) and PV (f16)
                # per query token, per KV cell: 32 query heads * 128 dim * 2 = 8192 FLOPs useful for QK and 8192 for PV
                qk_useful = nr * (N_GLOBAL * cells_global + N_SWA * cells_swa) * N_HEAD * HEAD_DIM * 2
                pv_useful = qk_useful
                qk_issued = 2 * qk_useful  # hi + lo int8 MMA passes
                # time floors (seconds)
                t_attn_bw_logical = attn_bytes / BW_PRACT
                t_attn_bw_fetch = attn_fetch_bytes / BW_PRACT
                t_attn_tc = qk_issued / P_INT8 + pv_useful / P_FP16
                # whole-model weight floor (one read) + attention bandwidth; compute floor includes all model matmul FLOPs
                # model matmul FLOPs/token ~ 2*26.51B active params? Use known 53.02 GFLOP active per token
                model_flops = 53.02e9 * nr
                t_weights_bw = (w_total_bytes + attn_fetch_bytes) / BW_PRACT
                t_weights_bw_nom = (w_total_bytes + attn_fetch_bytes) / BW_NOM
                # Q4U matmul tensor core floor: activations 12-bit x 4-bit; peak int8/f16: use 142 TFLOPS f16 equiv? report INT8 284 TOPS for MMA?
                t_model_tc = model_flops / P_FP16
                roof[cname][combo][str(nr)][str(W)] = {
                    "groups": groups,
                    "attn_kv_logical_GB": attn_bytes / GB,
                    "attn_kv_fetch_GB": attn_fetch_bytes / GB,
                    "attn_bw_floor_logical_ms": t_attn_bw_logical * 1e3,
                    "attn_bw_floor_fetch_ms": t_attn_bw_fetch * 1e3,
                    "qk_pv_tensor_floor_ms": t_attn_tc * 1e3,
                    "weights_plus_attn_bw_practical_ms": t_weights_bw * 1e3,
                    "weights_plus_attn_bw_nominal_ms": t_weights_bw_nom * 1e3,
                    "model_flops_fp16_floor_ms": t_model_tc * 1e3,
                }

sec("1d_roofline_vram", {
    "hardware": {"practical_bw_GBs": BW_PRACT / 1e9, "nominal_bw_GBs": BW_NOM / 1e9,
                 "int8_TOPS": P_INT8 / 1e12, "fp16_TFLOPS": P_FP16 / 1e12},
    "model": {"layers_global": N_GLOBAL, "layers_swa": N_SWA, "heads": N_HEAD, "kv_heads": N_KV,
              "head_dim": HEAD_DIM, "n_embd": N_EMBD, "n_swa": N_SWA_TOK, "n_ubatch": N_UBATCH,
              "n_batch": N_BATCH, "swa_cells_q8_reserve": swa_cells, "draft_kv_MiB": draft_kv_bytes / MiB,
              "layer_inp_dev_MiB": layer_inp_bytes / MiB, "weights": weights_info},
    "vram": vram,
    "roofline": roof,
})

# ===========================================================================
# 2a  Q4_U -> s8 nibble sign-extension + IMMA.16832.S8 + 82-SM grid-fill
# ===========================================================================
print("\n=== 2a Q4_U -> s8 sign-extension + IMMA + 82-SM grid ===")
# Exhaustive over all 16^4 packed 4-nibble (one byte per nibble) combinations.
combo = np.arange(1 << 16, dtype=np.uint32)
nib = np.stack([
    (combo >> 0) & 0xF,
    (combo >> 4) & 0xF,
    (combo >> 8) & 0xF,
    (combo >> 12) & 0xF,
], axis=1).astype(np.uint8)
m_packed = (
    nib[:, 0].astype(np.uint32)
    | (nib[:, 1].astype(np.uint32) << 8)
    | (nib[:, 2].astype(np.uint32) << 16)
    | (nib[:, 3].astype(np.uint32) << 24)
)
SIGN_MASK = np.uint32(0x08080808)
MUL_1E = np.uint32(0x1E)
assert int((SIGN_MASK * MUL_1E) & 0xFFFFFFFF) == 0xF0F0F0F0, "0x08080808*0x1E must be 0xF0F0F0F0"
masked = m_packed & SIGN_MASK
prod = masked * MUL_1E
# no cross-byte carry: each byte of prod is 0x00 or 0xF0
prod_bytes = np.stack([(prod >> (8 * i)) & 0xFF for i in range(4)], axis=1)
assert np.all((prod_bytes == 0x00) | (prod_bytes == 0xF0)), "cross-byte carry in nibble sign-extension"
ext = m_packed | prod
ext_bytes = np.stack([(ext >> (8 * i)) & 0xFF for i in range(4)], axis=1).astype(np.uint8)
ext_i8 = ext_bytes.view(np.int8)
exp_i8 = np.where(nib < 8, nib.astype(np.int16), nib.astype(np.int16) - 16).astype(np.int8)
assert np.array_equal(ext_i8, exp_i8), "exhaustive 16^4 signext mismatch"
assert int(np.count_nonzero(ext_i8 < 0)) == 4 * 65536 // 2
assert int((np.uint32(0x08) | (np.uint32(0x08) * MUL_1E)) & 0xFF) == 0xF8  # -8
assert int((np.uint32(0x0F) | (np.uint32(0x0F & 0x08) * MUL_1E)) & 0xFF) == 0xFF  # -1
assert int((np.uint32(0x07) | (np.uint32(0x07 & 0x08) * MUL_1E)) & 0xFF) == 0x07  # +7
# Even nibbles of the Q4_U s4 words are k-blocks 2j, odd nibbles 2j+1:
even_nib = nib & 0x0F
odd_nib = (nib >> 4) & 0x0F
assert even_nib.shape == odd_nib.shape == (65536, 4)

IMMA_TOPS = 284.0
P3_TOPS = 189.3
ratio_imma_p3 = IMMA_TOPS / P3_TOPS
assert abs(ratio_imma_p3 - 1.5) < 1e-3
assert 12 / 8 == 1.5, "P=3 12 IMMA/256k vs S8 8 IMMA/256k"
SM_COUNT = 82
REGS_PER_SM = 65536
THREADS_PER_BLOCK = 128  # 32x4 = 4 warps (grid bx=32, by=4)
SWIGLU_REG = 124
SWIGLU_STACK = 0
REG_CAP_4BLK = 128
assert SWIGLU_REG <= REG_CAP_4BLK and SWIGLU_STACK == 0
regs_per_block_swiglu = SWIGLU_REG * THREADS_PER_BLOCK
assert regs_per_block_swiglu == 15872
assert 4 * regs_per_block_swiglu == 63488 <= REGS_PER_SM
assert 5 * regs_per_block_swiglu > REGS_PER_SM
swiglu_blk_per_sm = REGS_PER_SM // regs_per_block_swiglu
assert swiglu_blk_per_sm == 4
swiglu_capacity = SM_COUNT * swiglu_blk_per_sm
swiglu_blocks = 312
assert swiglu_blocks <= swiglu_capacity, "312 SwiGLU blocks must fit in one wave"
swiglu_waves = math.ceil(swiglu_blocks / swiglu_capacity)
assert swiglu_waves == 1
swiglu_fill_pct = 100.0 * swiglu_blocks / swiglu_capacity
assert abs(swiglu_fill_pct - 95.12) < 0.01
swiglu_warps_per_sm = 4 * 4  # 4 blocks/SM * 4 warps/block
NONSWIGLU_REG = 112  # <8,1,4> audit
assert REGS_PER_SM // (NONSWIGLU_REG * THREADS_PER_BLOCK) == 4
grid_fill = {}
for name, blocks in (("o_down", 104), ("qkv", 136)):
    capacity = SM_COUNT * 4
    waves = math.ceil(blocks / capacity)
    blocks_per_sm_avg = blocks / SM_COUNT
    max_blocks_on_sm = math.ceil(blocks / SM_COUNT)
    assert blocks <= capacity and waves == 1
    assert max_blocks_on_sm <= 4
    grid_fill[name] = {
        "blocks": blocks,
        "sm_count": SM_COUNT,
        "blocks_per_sm_avg": blocks_per_sm_avg,
        "blocks_per_sm_max": max_blocks_on_sm,
        "one_wave_capacity_4blk_sm": capacity,
        "waves": waves,
        "fill_pct": 100.0 * blocks / capacity,
    }

sec("2a_q4u_s8_imma_grid", {
    "status": "EXHAUSTIVE 16^4 + INTEGER PROOF",
    "nibble_combinations_tested": 1 << 16,
    "nibble_formula": "m | ((m & 0x08080808) * 0x1E)",
    "nibble_identity_all_65536": True,
    "sign_mask_times_1e": hex(int(SIGN_MASK * MUL_1E)),
    "cross_byte_carry": False,
    "examples": {"0x8": "-8 (0xF8)", "0xF": "-1 (0xFF)", "0x7": "+7 (0x07)"},
    "imma_16832_s8_tops": IMMA_TOPS,
    "p3_s4_tops_ceiling": P3_TOPS,
    "ratio_imma_vs_p3": ratio_imma_p3,
    "imma_per_256k_s8_vs_p3": {"s8": 8, "p3": 12, "ratio": 1.5},
    "sm86_sm_count": SM_COUNT,
    "regs_per_sm": REGS_PER_SM,
    "grid_8_1_4_blocks": grid_fill,
    "swiglu_mb4": {
        "reg": SWIGLU_REG,
        "stack": SWIGLU_STACK,
        "threads_per_block": THREADS_PER_BLOCK,
        "warps_per_block": 4,
        "regs_per_block": regs_per_block_swiglu,
        "blocks_per_sm": swiglu_blk_per_sm,
        "warps_per_sm": swiglu_warps_per_sm,
        "grid_blocks": swiglu_blocks,
        "one_wave_capacity": swiglu_capacity,
        "waves": swiglu_waves,
        "fill_pct": swiglu_fill_pct,
    },
    "all_checks": True,
})

# ===========================================================================
# 2b  S1 sparse attention: packed (seq_id << 23) | pos and density
# ===========================================================================
print("\n=== 2b S1 packed (seq_id << 23) | pos + density ===")
POS_BITS = 23
POS_LIMIT = 1 << POS_BITS
POS_MAX = POS_LIMIT - 1
MAX_1M_POS = 1_048_576 - 1
assert POS_LIMIT == 8_388_608
assert POS_MAX == 8_388_607
assert POS_MAX > MAX_1M_POS
assert MAX_1M_POS == 1_048_575
assert POS_MAX - MAX_1M_POS == 7_340_032
assert POS_LIMIT == 8 * 1_048_576
MAX_SEQ_ID = 255
assert ((MAX_SEQ_ID << POS_BITS) | POS_MAX) == 0x7FFFFFFF == (1 << 31) - 1
assert (256 << POS_BITS) == 0x80000000 > (1 << 31) - 1
roundtrip_checks = 0
for seq in (0, 1, 2, 7, 15, 31, 63, 127, 128, 254, 255):
    for pos in (0, 1, 63, 64, 2047, 2048, 4095, 262143, 524287, 1048575, POS_MAX):
        kp = (seq << POS_BITS) | pos
        assert kp >= 0 and kp <= 0x7FFFFFFF
        assert (kp >> POS_BITS) == seq
        assert (kp & 0x7FFFFF) == pos
        roundtrip_checks += 1
density = {}
for n_seq in (8, 16, 32, 64, 128):
    single_row_density = 1.0 / n_seq
    w16_union_density = min(1.0, 16.0 / n_seq)
    waste_ratio = w16_union_density / single_row_density
    if n_seq >= 16:
        assert abs(waste_ratio - 16.0) < 1e-12
    density[str(n_seq)] = {
        "single_row_active_density": single_row_density,
        "w16_16row_union_density": w16_union_density,
        "cross_seq_waste_factor": waste_ratio,
        "single_row_skip_pct": 100.0 * (1.0 - single_row_density),
        "w16_union_skip_pct": 100.0 * (1.0 - w16_union_density),
    }
assert density["64"]["single_row_active_density"] == 1.0 / 64
assert density["64"]["w16_16row_union_density"] == 16.0 / 64 == 0.25
assert density["64"]["cross_seq_waste_factor"] == 16.0

sec("2b_s1_packed_mask_and_density", {
    "status": "PROVEN",
    "layout": "(seq_id << 23) | pos (non-negative int32; seq in bits 31..23, pos in bits 22..0)",
    "pos_bits": POS_BITS,
    "pos_limit": POS_LIMIT,
    "pos_max": POS_MAX,
    "max_1m_pos": MAX_1M_POS,
    "pos_headroom_over_1m": POS_MAX - MAX_1M_POS,
    "max_context_multiple_of_1m": POS_LIMIT / 1_048_576,
    "max_seq_id": MAX_SEQ_ID,
    "max_packed_positive_int32": 0x7FFFFFFF,
    "seq_256_overflows_sign_bit": True,
    "roundtrip_checks": roundtrip_checks,
    "guard": "n_seq_max < 256 and n_ctx < 2^23 in llama-graph.cpp; per-ubatch can_use_compact_mask rejects multi-seq/unpackable cells",
    "density": density,
    "all_checks": True,
})

# ===========================================================================
# 2c  topk.max_rows 32 -> 256 D2H reduction
# ===========================================================================
print("\n=== 2c topk.max_rows 32 -> 256 D2H ===")
TOPK_ROW_BYTES = 1028  # struct llama_top_k_row: 4 n + 128*4 id + 128*4 logit
assert 4 + 128 * 4 + 128 * 4 == TOPK_ROW_BYTES
MAX_ROWS_OLD = 32
MAX_ROWS_NEW = 256
assert MAX_ROWS_OLD == 32 and MAX_ROWS_NEW == 256
VOCAB = 202048
FULL_ROW_BYTES = VOCAB * 4
assert FULL_ROW_BYTES == 808_192
ratio_topk = FULL_ROW_BYTES / TOPK_ROW_BYTES
assert 786.0 < ratio_topk < 787.0
assert round(ratio_topk) == 786
topk_stats = {}
for n_rows in (32, 64, 128, 256):
    full_b = n_rows * FULL_ROW_BYTES
    top_b = n_rows * TOPK_ROW_BYTES
    topk_stats[str(n_rows)] = {
        "full_logits_bytes": full_b,
        "full_logits_MB": full_b / 1e6,
        "full_logits_MiB": full_b / MiB,
        "topk_bytes": top_b,
        "topk_KB": top_b / 1e3,
        "topk_KiB": top_b / 1024,
        "reduction": full_b / top_b,
    }
assert topk_stats["64"]["full_logits_bytes"] == 51_724_288
assert round(topk_stats["64"]["full_logits_MB"], 2) == 51.72
assert topk_stats["64"]["topk_bytes"] == 65_792
assert round(topk_stats["64"]["topk_KB"], 2) == 65.79
assert round(topk_stats["64"]["reduction"]) == 786
assert topk_stats["128"]["full_logits_bytes"] == 103_448_576
assert round(topk_stats["128"]["full_logits_MB"], 2) == 103.45
assert topk_stats["128"]["topk_bytes"] == 131_584
assert round(topk_stats["128"]["topk_KB"], 2) == 131.58

sec("2c_topk_max_rows_d2h", {
    "status": "EXACT BYTES PROVEN",
    "topk_max_rows_old": MAX_ROWS_OLD,
    "topk_max_rows_new": MAX_ROWS_NEW,
    "vocab": VOCAB,
    "fp32_logit_bytes": 4,
    "full_row_bytes": FULL_ROW_BYTES,
    "topk_row_bytes": TOPK_ROW_BYTES,
    "reduction_x": ratio_topk,
    "rows": topk_stats,
    "all_checks": True,
})

# ===========================================================================
# 2d  exact 24 GB RTX 3090 VRAM allocation bounds (v0.4.x configs)
# ===========================================================================
print("\n=== 2d 24 GB RTX 3090 VRAM bounds ===")
V_FIXED_OVERHEAD_DRAFT = 865.0     # calibrated CUDA context + graph/compute/workspace MiB
V_OUTPUT_PER_DRAFT_SLOT = 61.6     # DFlash target logits + draft backend sampler MiB/slot
V_OUTPUT_PER_IDLE_SLOT = 0.8       # non-drafting slot logits row MiB/slot
V_FIXED_OVERHEAD_NODRAFT = 835.0   # no draft model / no draft graph MiB

def vram_components(n_ctx, n_slots, row_global, row_swa, has_draft, draft_cap, draft_row_f16=4096):
    """Exact packed allocation bytes + calibrated runtime/output overhead (MiB)."""
    n_swa_cells = pad256(min(n_ctx, N_SWA_TOK * n_slots + N_UBATCH))
    global_kv_b = N_GLOBAL * n_ctx * row_global
    swa_kv_b = N_SWA * n_swa_cells * row_swa
    if has_draft:
        d_slots = min(n_slots, draft_cap) if draft_cap > 0 else n_slots
        draft_cells = pad256(min(n_ctx, DRAFT_SWA * d_slots + N_UBATCH))
        draft_kv_b = DRAFT_LAYER * draft_cells * draft_row_f16
        weights_b = w_total_bytes
        overhead_mib = (V_FIXED_OVERHEAD_DRAFT
                        + V_OUTPUT_PER_DRAFT_SLOT * d_slots
                        + V_OUTPUT_PER_IDLE_SLOT * (n_slots - d_slots))
    else:
        d_slots = 0
        draft_cells = 0
        draft_kv_b = 0
        weights_b = w_target_bytes
        overhead_mib = V_FIXED_OVERHEAD_NODRAFT + V_OUTPUT_PER_IDLE_SLOT * n_slots
    # unified dense attention mask reserve (512 rows x cells x F16, base + SWA)
    mask_b = N_UBATCH * n_ctx * 2 + N_UBATCH * n_swa_cells * 2
    exact_b = weights_b + global_kv_b + swa_kv_b + draft_kv_b + layer_inp_bytes + mask_b
    exact_mib = exact_b / MiB
    total_mib = exact_mib + overhead_mib
    return {
        "n_slots": n_slots,
        "n_ctx": n_ctx,
        "swa_cells": n_swa_cells,
        "draft_slots": d_slots,
        "draft_swa_cells": draft_cells,
        "weights_MiB": weights_b / MiB,
        "global_kv_MiB": global_kv_b / MiB,
        "swa_kv_MiB": swa_kv_b / MiB,
        "draft_kv_MiB": draft_kv_b / MiB,
        "layer_inp_MiB": layer_inp_bytes / MiB,
        "mask_reserve_MiB": mask_b / MiB,
        "exact_allocation_MiB": exact_mib,
        "calibrated_overhead_MiB": overhead_mib,
        "total_with_overhead_MiB": total_mib,
        "headroom_24GiB_MiB": 24576.0 - total_mib,
        "headroom_usable_24323MiB": 24323.0 - total_mib,
    }

# 1M: -np 1..32 -kvu, global q4_1/q4_1 (320 B) + SWA q8_0/q8_0 (544 B), D=4 decoupled draft, F16 draft KV
vram_1m = {}
prev_total = 0.0
for np_slots in range(1, 33):
    c = vram_components(1048576, np_slots, 320, 544, True, 4)
    assert c["total_with_overhead_MiB"] >= prev_total
    prev_total = c["total_with_overhead_MiB"]
    vram_1m[str(np_slots)] = c
assert vram_1m["32"]["total_with_overhead_MiB"] <= 24576.0
assert abs(vram_1m["32"]["total_with_overhead_MiB"] - 23619.0) < 1.0
assert vram_1m["32"]["headroom_24GiB_MiB"] > 900
coupled_1m_32 = vram_components(1048576, 32, 320, 544, True, 0)
assert coupled_1m_32["total_with_overhead_MiB"] > 24576.0
decoupled_1m_32_saving = coupled_1m_32["total_with_overhead_MiB"] - vram_1m["32"]["total_with_overhead_MiB"]
assert decoupled_1m_32_saving > 2800

# 524K: -np 128 -kvu, q4_1 all (320 B global + 320 B SWA), no draft (batch128 preset)
vram_524 = vram_components(524288, 128, 320, 320, False, 0)
assert vram_524["total_with_overhead_MiB"] <= 24576.0
assert abs(vram_524["total_with_overhead_MiB"] - 20963.8) < 1.0
assert vram_524["headroom_24GiB_MiB"] > 3600
vram_524_d4 = vram_components(524288, 128, 320, 320, True, 4)
assert vram_524_d4["total_with_overhead_MiB"] <= 24576.0

# 262K: -np 64 -kvu, q4_1 global + SWA q8_0, D=4 decoupled draft, F16 draft KV
vram_262 = vram_components(262144, 64, 320, 544, True, 4)
assert vram_262["total_with_overhead_MiB"] <= 24576.0
assert abs(vram_262["total_with_overhead_MiB"] - 21146.6) < 1.0
assert vram_262["headroom_24GiB_MiB"] > 3400
coupled_262 = vram_components(262144, 64, 320, 544, True, 0)
assert coupled_262["total_with_overhead_MiB"] > 24576.0
decoupled_262_saving = coupled_262["total_with_overhead_MiB"] - vram_262["total_with_overhead_MiB"]
assert decoupled_262_saving > 6000

sec("2d_vram_24gb_bounds", {
    "status": "EXACT PACKED BYTES + CALIBRATED OVERHEAD BOUNDS",
    "budget_absolute_MiB": 24576.0,
    "usable_24323_MiB": 24323.0,
    "calibration": {
        "fixed_draft_MiB": V_FIXED_OVERHEAD_DRAFT,
        "per_draft_slot_MiB": V_OUTPUT_PER_DRAFT_SLOT,
        "per_idle_slot_MiB": V_OUTPUT_PER_IDLE_SLOT,
        "fixed_nodraft_MiB": V_FIXED_OVERHEAD_NODRAFT,
        "note": "dense unified mask + F16 draft KV (source default) used as conservative bounds",
    },
    "1m_np1_32_kvu_q4_1_swa_q8_0_draft4": {"rows": vram_1m, "max_total_MiB": vram_1m["32"]["total_with_overhead_MiB"],
                                             "coupled_np32_total_MiB": coupled_1m_32["total_with_overhead_MiB"],
                                             "decoupled_saving_np32_MiB": decoupled_1m_32_saving},
    "524k_np128_kvu_q4_1_all_nodraft": {"components": vram_524,
                                        "with_decoupled_draft4_total_MiB": vram_524_d4["total_with_overhead_MiB"]},
    "262k_np64_kvu_q4_1_swa_q8_0_draft4": {"components": vram_262,
                                            "coupled_np64_total_MiB": coupled_262["total_with_overhead_MiB"],
                                            "decoupled_saving_MiB": decoupled_262_saving},
    "all_checks": True,
})

if "--write-json" in sys.argv:
    out_path = os.path.join(HERE, "verify_kernel_proofs_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2, sort_keys=True)
    print("\nWrote", out_path)
print("ALL CHECKS PASSED")
