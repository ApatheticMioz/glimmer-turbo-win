"""2c topk.max_rows D2H reduction proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
from .common import (sec)

def run(MiB):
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
