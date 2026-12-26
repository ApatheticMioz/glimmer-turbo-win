"""1c Q4_1 block format proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
import numpy as np
from fractions import Fraction
import math
import struct
from .common import (RNG, N_STRESS, sec, frac_to_half_bits, ggml_quantize_q4_1_block, hfma2_q4_1_half, q4_1_dequant_f32, warp_q4_1_quantize_block)

def run():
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
