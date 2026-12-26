"""2d 24 GB RTX 3090 VRAM bounds proof.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.  The model
constants it shares with 1d arrive via ``ctx`` (the dict ``run`` of
section_1d returns).
"""
from .common import sec

def run(ctx):
    DRAFT_LAYER = ctx["DRAFT_LAYER"]
    DRAFT_SWA = ctx["DRAFT_SWA"]
    MiB = ctx["MiB"]
    N_GLOBAL = ctx["N_GLOBAL"]
    N_SWA = ctx["N_SWA"]
    N_SWA_TOK = ctx["N_SWA_TOK"]
    N_UBATCH = ctx["N_UBATCH"]
    layer_inp_bytes = ctx["layer_inp_bytes"]
    pad256 = ctx["pad256"]
    w_target_bytes = ctx["w_target_bytes"]
    w_total_bytes = ctx["w_total_bytes"]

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
