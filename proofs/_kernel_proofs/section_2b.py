"""2b S1 packed encoding and density proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
from .common import (sec)

def run():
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
