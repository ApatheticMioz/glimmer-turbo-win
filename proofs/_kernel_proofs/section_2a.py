"""2a Q4_U sign-extension / IMMA / grid-fill proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
import numpy as np
import math
from .common import (sec)

def run():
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
