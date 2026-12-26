"""1d roofline and VRAM capacity model.

Section body moved verbatim from the former monolith; ``run`` executes
it in place so the shared RNG/RESULTS stream is unchanged.
"""
import os
from .common import (sec, parse_gguf_meta)

def run():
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

    return {
        "N_GLOBAL": N_GLOBAL, "N_SWA": N_SWA,
        "N_SWA_TOK": N_SWA_TOK, "N_UBATCH": N_UBATCH,
        "DRAFT_LAYER": DRAFT_LAYER, "DRAFT_SWA": DRAFT_SWA,
        "MiB": MiB, "GiB": GiB, "GB": GB,
        "pad256": pad256, "layer_inp_bytes": layer_inp_bytes,
        "w_target_bytes": w_target_bytes, "w_total_bytes": w_total_bytes,
    }
