"""Shared exact-arithmetic helpers for the kernel proofs.

Imported by the ``section_*`` modules and orchestrated by the thin entry
shim ``proofs/verify_kernel_proofs.py``.  ``RNG`` and ``RESULTS`` are
module-level singletons shared by every section, so the sections must run
in the original order (1a, 1b, 1c, 1d, 2a, 2b, 2c, 2d) to reproduce the
original random stream and report.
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
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS = {"meta": {"script": "verify_kernel_proofs.py", "numpy": np.__version__, "stress_cases": N_STRESS}}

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
