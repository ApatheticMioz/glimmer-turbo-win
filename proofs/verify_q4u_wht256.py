#!/usr/bin/env python3
"""
Bit-exact CPU/NumPy verification of the GGML_TYPE_Q4_U -> INT8 WHT-256 W8A8 path.

Mirrors, byte-for-byte:
  * src/llama-q4u.h :: q4u_from_q4k          (Q4_K uniform block -> Q4_U packing)
  * ggml-cuda/u4-kernels.cuh                 (Q4_U A-fragment word layout)
  * ninfer-3090 PR #809 fwht256_warp + kRotationSigns[8]
  * glimmer-prefill-w8a8 kernels:
      - dequantise_q4u_to_i8_wht256 (coalesced 16-row tile, smem transpose,
        word/byte/nibble decode, fwht256, per-row absmax, int8 quant)
      - quantise_f32_to_i8_wht256
      - INT8 x INT8 -> INT32 GEMM + float scale epilogue

Run:  python verify_q4u_wht256.py
No GPU, no files in the repository touched.
"""

import numpy as np

FWHT_SCALE = np.float32(0.0625)  # 1/16 = 1/sqrt(256)

# Exact 8 words from ninfer-3090 PR #809 (w4_cublas_prefill.cu)
K_ROTATION_SIGNS = np.array([
    0x59bf832b, 0xd2bdb308, 0x6525a969, 0xa2fdd3fc,
    0xdedfdf38, 0xffb8d123, 0x3dee1c54, 0x6b38fbd8,
], dtype=np.uint32)


# ---------------------------------------------------------------------------
# 1. Q4_K (uniform) -> Q4_U packing, exact copy of q4u_from_q4k
# ---------------------------------------------------------------------------
def pack_q4u(q_orig, d_half, dmin_half, m_u8):
    """Pack uniform Q4_K blocks into GGML_TYPE_Q4_U bytes.

    q_orig   : [N, K] uint8, original Q4_K nibbles 0..15 (not XORed)
    d_half   : [N, nu] float16 row/block scale
    dmin_half: [N, nu] float16 row/block min
    m_u8     : [N, nu] uint8 min multiplier (Q4_K sc[4] & 63)
    Returns bytes of length N * nu * 133  (tiles=N/16, nu=K/256).
    Layout (ggml.h): [all tiles' xq: tiles*nu*128 bytes]
                     [all tiles' xd: size*4 bytes, size=N*nu]
                     [all tiles' xm: size bytes]
    """
    N, K = q_orig.shape
    assert N % 16 == 0 and K % 256 == 0 and q_orig.min() >= 0 and q_orig.max() <= 15
    tiles, nu = N // 16, K // 256
    size = tiles * nu * 16  # N*nu row-blocks (16 rows per tile)
    buf = np.zeros(N * nu * 133, dtype=np.uint8)
    xq = buf[: size * 128].view(np.uint32).reshape(tiles, nu, 512)
    xd = buf[size * 128: size * 132].view(np.uint32).reshape(tiles, nu, 16)
    xm = buf[size * 132: size * 133].reshape(tiles, nu, 16)

    q = q_orig.reshape(tiles, 16, nu, 4, 64).astype(np.uint32)
    for j in range(4):
        # qs[32*j .. 32*j+31]: word t (t=0..3) holds bytes 32j+4t..+3.
        # Byte b holds low nibble value 64j+4t+b, high nibble 64j+32+4t+b.
        for t in range(4):
            qa = np.zeros((tiles, 16, nu), dtype=np.uint32)  # q[t]
            qb = np.zeros((tiles, 16, nu), dtype=np.uint32)  # q[t+4]
            for byte in range(4):
                qa |= (q[:, :, :, j, 4 * t + byte]
                       | (q[:, :, :, j, 32 + 4 * t + byte] << 4)) << np.uint32(8 * byte)
                qb |= (q[:, :, :, j, 16 + 4 * t + byte]
                       | (q[:, :, :, j, 48 + 4 * t + byte] << 4)) << np.uint32(8 * byte)
            qa ^= np.uint32(0x88888888)  # stored nibble = q - 8 (4-bit twos complement)
            qb ^= np.uint32(0x88888888)
            for r in range(16):
                # word = j*128 + (r%8)*16 + t*4 + (r>=8 ? 1 : 0); x[0], x[2]
                base = j * 128 + (r % 8) * 16 + t * 4 + (r // 8)
                xq[:, :, base] = qa[:, r, :]
                xq[:, :, base + 2] = qb[:, r, :]

    d_bits = np.asarray(d_half, dtype=np.float16).view(np.uint16).reshape(tiles, 16, nu)
    dm_bits = np.asarray(dmin_half, dtype=np.float16).view(np.uint16).reshape(tiles, 16, nu)
    xd[:] = (d_bits.astype(np.uint32) | (dm_bits.astype(np.uint32) << 16)).transpose(0, 2, 1)
    xm[:] = np.asarray(m_u8, dtype=np.uint8).reshape(tiles, 16, nu).transpose(0, 2, 1)
    return buf


# ---------------------------------------------------------------------------
# 2. Exact FWHT256_WARP with kRotationSigns (NumPy mirror of the CUDA warp)
# ---------------------------------------------------------------------------
def fwht256_warp_np(v):
    """v: float32 array [..., 32 lanes, 8 e]. Returns same shape, H D / 16."""
    assert v.shape[-2] == 32 and v.shape[-1] == 8
    lanes = np.arange(32, dtype=np.int64)
    words = K_ROTATION_SIGNS[lanes >> 2]
    signs = ((words >> (8 * (lanes & 3))) & 0xFF).astype(np.uint32)
    neg = ((signs[:, None] >> np.arange(8, dtype=np.uint32)[None, :]) & 1).astype(bool)
    v = np.where(neg, -v, v).astype(np.float32)

    # Local butterflies h = 1,2,4 over e (8 values)
    for h in (1, 2, 4):
        for e in range(8):
            if (e & h) == 0:
                a = v[..., e].copy()
                b = v[..., e + h].copy()
                v[..., e] = a + b
                v[..., e + h] = a - b
    # Cross-lane butterflies m = 1,2,4,8,16 via shfl_xor
    for m in (1, 2, 4, 8, 16):
        idx = lanes ^ m
        other = v[..., idx, :]
        cond = ((lanes & m) != 0)[:, None]
        v = np.where(cond, other - v, v + other).astype(np.float32)
    return (v * FWHT_SCALE).astype(np.float32)


def fwht256_apply_blocks(X):
    """X: [rows, K] float32, K % 256 == 0. Apply fwht256_warp per 256-block."""
    rows, K = X.shape
    nu = K // 256
    v = X.reshape(rows, nu, 32, 8)
    return fwht256_warp_np(v).reshape(rows, K)


# ---------------------------------------------------------------------------
# 3. Kernel 1 mirror: Q4_U bytes -> row-major dequant + WHT256
# ---------------------------------------------------------------------------
def unpack_q4u_rows(buf, N, K):
    """Decode Q4_U exactly like dequantise_q4u_to_i8_wht256.

    Returns W_raw [N,K] (dequantised before WHT) and W_rot [N,K] (after WHT).
    """
    tiles, nu = N // 16, K // 256
    B = tiles * nu
    size = tiles * nu * 16
    xq = buf[: size * 128].view(np.uint32).reshape(B, 512)
    xd = buf[size * 128: size * 132].view(np.uint32).reshape(B, 16)
    xm = buf[size * 132: size * 133].reshape(B, 16)

    d_bits = (xd & 0xFFFF).astype(np.uint16)
    dm_bits = ((xd >> 16) & 0xFFFF).astype(np.uint16)
    d = d_bits.view(np.float16).astype(np.float32)      # [B,16]
    dmin = dm_bits.view(np.float16).astype(np.float32)  # [B,16]
    m = xm.astype(np.float32)
    bias = (np.float32(8.0) * d - dmin * m).astype(np.float32)  # 8d - dmin*m

    # --- coalesced global load + shared-memory transpose (exact mapping) ---
    # global word g = j*128 + r8*16 + t*4 + wsel, wsel=(r//8) + 2*part
    xq5 = xq.reshape(B, 4, 8, 4, 4)  # [B, j, r8, t, wsel]
    sq = np.zeros((B, 16, 4, 8), dtype=np.uint32)  # [B, row, j, off(part*4+t)]
    for r8 in range(8):
        for t in range(4):
            for wsel in range(4):
                row = r8 + 8 * (wsel & 1)
                off = (wsel >> 1) * 4 + t
                sq[:, row, :, off] = xq5[:, :, r8, t, wsel]

    # --- each warp row reads 2 words per lane (2p, 2p+1), extracts 8 nibbles ---
    lanes = np.arange(32)
    j = lanes // 8
    q = lanes % 8
    p = q & 3
    hi = (q >> 2) & 1
    w0 = sq[:, :, j, 2 * p]      # [B,16,32]
    w1 = sq[:, :, j, 2 * p + 1]
    v = np.empty((B, 16, 32, 8), dtype=np.float32)
    for k in range(8):
        word = w0 if k < 4 else w1
        byte = (word >> np.uint32(8 * (k & 3))) & np.uint32(0xFF)
        nib = np.where(hi[None, None, :] == 0, byte & 0xF, byte >> 4).astype(np.int32)
        qs = np.where(nib >= 8, nib - 16, nib).astype(np.float32)  # signed q-8
        v[..., k] = (d[:, :, None] * qs + bias[:, :, None]).astype(np.float32)

    W_raw = v.reshape(tiles, nu, 16, 256).transpose(0, 2, 1, 3).reshape(N, K)
    vrot = fwht256_warp_np(v)
    W_rot = vrot.reshape(tiles, nu, 16, 256).transpose(0, 2, 1, 3).reshape(N, K)
    return W_raw, W_rot


def quant_i8_rowwise(V):
    """V: [R, K] float32. One FP32 scale per row, symmetric int8 [-127,127]."""
    amax = np.max(np.abs(V), axis=1).astype(np.float32)
    peak = amax
    scale = np.where(peak > 0, peak / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    iscale = np.where(peak > 0, np.float32(127.0) / peak, np.float32(0.0)).astype(np.float32)
    q = np.rint(V * iscale[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, scale


# ---------------------------------------------------------------------------
# 4. Reference dense rotation matrix
# ---------------------------------------------------------------------------
def dense_rotation_matrix():
    eye = np.eye(256, dtype=np.float32)
    out = fwht256_warp_np(eye.reshape(256, 32, 8)).reshape(256, 256)
    return out.T.copy()  # out[s, pos] = R[pos, s]


# ---------------------------------------------------------------------------
# 5. Tests
# ---------------------------------------------------------------------------
def test_fwht_orthogonality():
    R = dense_rotation_matrix().astype(np.float64)
    err_orth = np.max(np.abs(R.T @ R - np.eye(256)))
    signs = np.zeros(256, dtype=np.int64)
    for lane in range(32):
        word = int(K_ROTATION_SIGNS[lane >> 2])
        byte = (word >> (8 * (lane & 3))) & 0xFF
        for e in range(8):
            signs[8 * lane + e] = -1 if ((byte >> e) & 1) else 1
    D = np.diag(signs)
    H = np.array([[1.0]])
    for _ in range(8):
        H = np.block([[H, H], [H, -H]])
    err_mat = np.max(np.abs(R - (H @ D) / 16.0))
    print(f"[FWHT] max |R^T R - I| = {err_orth:.3e}   max |R - H D/16| = {err_mat:.3e}")
    assert err_orth < 1e-6, err_orth
    assert err_mat < 1e-6, err_mat


def test_q4u_indexing_exact(N=512, K=2048, seed=7):
    """Prove nibble/byte/row/block indexing with values that identify positions."""
    rng = np.random.default_rng(seed)
    nu = K // 256
    q = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    # Case A: d=1, dmin=0, m=0 -> w = q exactly (exact in fp32).
    d = np.ones((N, nu), dtype=np.float16)
    dmin = np.zeros((N, nu), dtype=np.float16)
    m = np.zeros((N, nu), dtype=np.uint8)
    W_raw, _ = unpack_q4u_rows(pack_q4u(q, d, dmin, m), N, K)
    assert np.array_equal(W_raw, q.astype(np.float32)), "nibble/row/block mapping mismatch"
    # Case B: d=1, dmin=2.5, m=3 -> w = q - 7.5 (exact binary in fp32).
    d = np.ones((N, nu), dtype=np.float16)
    dmin = np.full((N, nu), 2.5, dtype=np.float16)
    m = np.full((N, nu), 3, dtype=np.uint8)
    W_raw, _ = unpack_q4u_rows(pack_q4u(q, d, dmin, m), N, K)
    ref = q.astype(np.float32) - np.float32(7.5)
    assert np.array_equal(W_raw, ref), "bias (8d - dmin*m) mapping mismatch"
    print(f"[INDEX] exact unpack OK: N={N} K={K} (random q, 16-row tiles x {nu} blocks)")
    # Case C: random fp16 d,dmin, uint8 m; compare to fp64.
    d_r = rng.uniform(0.005, 0.04, size=(N, nu)).astype(np.float16)
    dmin_r = rng.uniform(-0.08, 0.08, size=(N, nu)).astype(np.float16)
    m_r = rng.integers(0, 64, size=(N, nu), dtype=np.uint8)
    W_raw, W_rot = unpack_q4u_rows(pack_q4u(q, d_r, dmin_r, m_r), N, K)
    d_rep = np.repeat(d_r.astype(np.float64), 256, axis=1)
    dm_rep = np.repeat(dmin_r.astype(np.float64), 256, axis=1)
    m_rep = np.repeat(m_r.astype(np.float64), 256, axis=1)
    ref = q.astype(np.float64) * d_rep - dm_rep * m_rep
    rel = np.linalg.norm(W_raw.astype(np.float64) - ref) / np.linalg.norm(ref)
    print(f"[INDEX] random affine dequant rel L2 vs fp64 = {rel:.3e}")
    assert rel < 1e-6, rel
    # Orthogonality preserves dot products: W_rot @ X_rot^T == W_raw @ X^T
    rngx = np.random.default_rng(seed + 1)
    X = rngx.standard_normal((33, K)).astype(np.float32)
    X_rot = fwht256_apply_blocks(X)
    lhs = W_rot.astype(np.float64) @ X_rot.astype(np.float64).T
    rhs = W_raw.astype(np.float64) @ X.astype(np.float64).T
    rel_dot = np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)
    print(f"[INDEX] WHT dot-product invariance rel L2 = {rel_dot:.3e}")
    assert rel_dot < 1e-4, rel_dot


def test_w8a8_accuracy(N=512, K=2048, M=64, seed=123, label="base", offset_o=2.0, random_m=False):
    """Full pipeline: pack Q4_U -> dequant+WHT+INT8 -> INT8 GEMM -> epilogue.

    Mimics FRAC_Q4_G256 -> Q4_K uniform -> Q4_U:
      w = (q + o) * s  <=>  d = s, m = 1, dmin = -o*s (all fp16)
    With random_m=True the affine term is spread: m in 1..63 and
      dmin = fp16(-o*s / m), so w = d*q - dmin*m ~= (q + o) * s.
    """
    rng = np.random.default_rng(seed)
    nu = K // 256
    q = rng.integers(0, 16, size=(N, K), dtype=np.uint8)

    s = rng.uniform(0.004, 0.03, size=(N, nu)).astype(np.float16)
    o = rng.uniform(-offset_o, offset_o, size=(N, nu)).astype(np.float32)
    d_half = s
    if random_m:
        m_u8 = rng.integers(1, 64, size=(N, nu), dtype=np.uint8)
        dmin_half = (-o * s.astype(np.float32) / m_u8.astype(np.float32)).astype(np.float16)
    else:
        m_u8 = np.ones((N, nu), dtype=np.uint8)
        dmin_half = (-o * s.astype(np.float32)).astype(np.float16)
    buf = pack_q4u(q, d_half, dmin_half, m_u8)

    W_raw, W_rot = unpack_q4u_rows(buf, N, K)
    m_rep = np.repeat(m_u8.astype(np.float64), 256, axis=1)
    d_rep = np.repeat(d_half.astype(np.float64), 256, axis=1)
    dm_rep = np.repeat(dmin_half.astype(np.float64), 256, axis=1)
    W_ref = q.astype(np.float64) * d_rep - dm_rep * m_rep

    # Activation: F32 [M, K] Gaussian (like prefill hidden states).
    X = rng.standard_normal((M, K)).astype(np.float32)
    X_rot = fwht256_apply_blocks(X)

    # Quantize both rotated operands
    W_i8, w_scale = quant_i8_rowwise(W_rot)
    X_i8, x_scale = quant_i8_rowwise(X_rot)

    # INT8 x INT8 -> INT32 GEMM, C[t, n] = sum_k X_i8[t,k] W_i8[n,k]
    C64 = X_i8.astype(np.int64) @ W_i8.astype(np.int64).T
    assert np.abs(C64).max() < (1 << 31), "int32 overflow"
    C = C64.astype(np.int32)
    out = (C.astype(np.float32) * w_scale[None, :] * x_scale[:, None]).astype(np.float32)

    # FP64 reference W @ X^T (shape [M, N])
    ref = X.astype(np.float64) @ W_ref.T
    diff = out.astype(np.float64) - ref
    rel_l2 = np.linalg.norm(diff) / np.linalg.norm(ref)
    max_abs = np.abs(diff).max()
    cos = []
    for t in range(M):
        num = np.dot(out[t].astype(np.float64), ref[t])
        den = np.linalg.norm(out[t].astype(np.float64)) * np.linalg.norm(ref[t])
        cos.append(1.0 - num / den)
    cos = np.array(cos)
    print(f"[W8A8 {label}] N={N} K={K} M={M} o~U[-{offset_o},{offset_o}] random_m={random_m}")
    print(f"    rel L2 error      = {rel_l2 * 100:.4f} %   (assert <= 2.5%)")
    print(f"    max abs error     = {max_abs:.6f}")
    print(f"    max token cos dist= {cos.max():.6e}  (assert < 0.001)")
    print(f"    w_scale range     = [{w_scale.min():.3e}, {w_scale.max():.3e}]")
    print(f"    x_scale range     = [{x_scale.min():.3e}, {x_scale.max():.3e}]")
    assert rel_l2 <= 0.025, rel_l2
    assert cos.max() < 0.001, cos.max()
    return rel_l2, cos.max()


def test_swiglu_epilogue(N=256, K=1024, M=32, seed=99):
    """Sequential gate->silu and up->multiply epilogue matches fused silu(g)*u."""
    rng = np.random.default_rng(seed)
    nu = K // 256
    qg = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    qu = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    s = rng.uniform(0.004, 0.03, size=(N, nu)).astype(np.float16)
    o = rng.uniform(-2, 2, size=(N, nu)).astype(np.float32)
    dmin = (-o * s.astype(np.float32)).astype(np.float16)
    one = np.ones((N, nu), dtype=np.uint8)
    Wg_raw, Wg_rot = unpack_q4u_rows(pack_q4u(qg, s, dmin, one), N, K)
    Wu_raw, Wu_rot = unpack_q4u_rows(pack_q4u(qu, s, dmin, one), N, K)
    X = rng.standard_normal((M, K)).astype(np.float32)
    X_rot = fwht256_apply_blocks(X)
    X_i8, xs = quant_i8_rowwise(X_rot)
    Wg_i8, wsg = quant_i8_rowwise(Wg_rot)
    Wu_i8, wsu = quant_i8_rowwise(Wu_rot)
    Cg = X_i8.astype(np.int32) @ Wg_i8.astype(np.int32).T
    Cu = X_i8.astype(np.int32) @ Wu_i8.astype(np.int32).T
    g = (Cg.astype(np.float32) * wsg[None, :] * xs[:, None]).astype(np.float32)
    u = (Cu.astype(np.float32) * wsu[None, :] * xs[:, None]).astype(np.float32)
    out = (g / (np.float32(1.0) + np.exp(-g)) * u).astype(np.float32)
    X64 = X.astype(np.float64)
    ref = X64 @ Wg_raw.astype(np.float64).T
    refu = X64 @ Wu_raw.astype(np.float64).T
    ref_glu = ref / (1.0 + np.exp(-ref)) * refu
    rel = np.linalg.norm(out.astype(np.float64) - ref_glu) / np.linalg.norm(ref_glu)
    print(f"[SWIGLU] rel L2 = {rel*100:.4f} %")
    assert rel <= 0.025, rel


def test_scratch_budget():
    """Check tiled M budget for Glimmer projections (<= 240 MiB)."""
    MiB = 1 << 20
    budget = 240 * MiB
    align = lambda x: (x + 255) & ~255
    for name, N, K, M in [
        ("gate/up  [19968,6656] M=4096", 19968, 6656, 4096),
        ("down     [ 6656,19968] M=4096", 6656, 19968, 4096),
        ("gate/up  [19968,6656] M=512", 19968, 6656, 512),
        ("qkv      [ 4096,6656] M=4096", 4096, 6656, 4096),
        ("gate/up  [19968,6656] M=768", 19968, 6656, 768),
    ]:
        w_bytes = N * K
        x_bytes = M * K
        ws = N * 4
        xs = M * 4
        # layout: [W][X][C(tile,N) int32][w_scale][x_scale]
        base_x = align(w_bytes)
        base_c = align(base_x + x_bytes)
        per_row = N * 4
        avail_without_c = base_c + align(ws) + align(xs)
        tile = max(1, (budget - avail_without_c) // per_row)
        tile = max(16, (tile // 16) * 16) if tile >= 16 else tile
        tile = min(tile, M)
        c_bytes = tile * per_row
        total = align(base_c + c_bytes) + align(ws) + align(xs)
        ntiles = (M + tile - 1) // tile
        print(f"[BUDGET] {name}: tile_M={tile} x{ntiles} tiles, total={total/MiB:.2f} MiB <= 240 MiB")
        assert total <= budget, total


if __name__ == "__main__":
    print("=== glimmer-prefill-w8a8 Q4_U proof script ===")
    test_fwht_orthogonality()
    test_q4u_indexing_exact()
    test_w8a8_accuracy(N=512, K=2048, M=64, seed=123, label="base", offset_o=2.0)
    test_w8a8_accuracy(N=512, K=6656, M=32, seed=456, label="K=6656", offset_o=2.0)
    test_w8a8_accuracy(N=256, K=1024, M=128, seed=789, label="wide-M", offset_o=4.0)
    test_w8a8_accuracy(N=384, K=2048, M=48, seed=321, label="random-m", offset_o=2.0, random_m=True)
    test_swiglu_epilogue()
    test_scratch_budget()
    print("ALL CHECKS PASSED")
