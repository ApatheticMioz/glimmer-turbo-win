#!/usr/bin/env python3
"""Roofline checks for EXL3 Tree-16 and glimmer-turbo INT4 on RTX 3090 (262.5 W)."""
from __future__ import annotations
import json

GPU_BW_GBS = 936.2          # nominal 19.5 Gbps * 384-bit / 8
GPU_FP16_TFLOPS = 142.0     # dense FP16 tensor peak
GPU_INT8_TOPS = 284.0
PARAMS_DENSE = 29.6e9
POWER_CAP = 262.5
EXL3_W_GB = 17.78
TQL_W_GB = 15.12
AUTHOR_REF_W = 420.0
AUTHOR_TREE16_STEP_MS = 27.7   # danbunnell/muse-glimmer-1.5-rtx3090 docs/EVALS.md @ ~420W
MEASURED_EXL3_STEP_MS = 44.7   # local tree-16 short xhigh ~85 tok/s, 3.8 emitted/step
MEASURED_GT_STEP_MS = 23.75    # local tree sweep explain_warm
MEASURED_GT_TPS = 171.56
MEASURED_GT_ACCEPTED = 290
MEASURED_GT_TOKENS = 384


def kv_bytes_per_token(bits_per_value: float, scale_bits_per_group: float = 16.0):
    vals = 13 * 2 * 128 * 2  # 13 global layers * 2 KV heads * 128 dim * K,V
    return vals * (bits_per_value / 8.0 + (scale_bits_per_group / 32.0) / 8.0)


def main():
    # 1) plain dense decode bandwidth roofline
    exl3_floor_ms = EXL3_W_GB / GPU_BW_GBS * 1000.0
    exl3_plain_max = 1000.0 / exl3_floor_ms
    tql_floor_ms = TQL_W_GB / GPU_BW_GBS * 1000.0
    tql_plain_max = 1000.0 / tql_floor_ms

    # 2) EXL3 M=16 tree verification (power/SM-clock bound in practice)
    flops_per_tok = 2.0 * PARAMS_DENSE / 1e9  # GFLOP/token
    m16_compute_floor_ms = 16 * flops_per_tok / GPU_FP16_TFLOPS
    power_scale = POWER_CAP / AUTHOR_REF_W
    exl3_scaled_step_ms = AUTHOR_TREE16_STEP_MS / power_scale
    exl3_m16_mem_ceiling = 16.0 / (exl3_floor_ms / 1000.0)
    exl3_measured_ceiling_at_step = 16.0 / (MEASURED_EXL3_STEP_MS / 1000.0)

    # 3) glimmer-turbo INT4 Q4U (133/144 B per Q4_K block)
    target_file_gb = 15.686273440
    target_q4k_gb = 15.668
    target_f32_gb = target_file_gb - target_q4k_gb
    packed_target_gb = target_q4k_gb * 133.0 / 144.0 + target_f32_gb
    packed_draft_gb = 1.883980192 * 133.0 / 144.0
    gt_packed_gb = packed_target_gb + packed_draft_gb
    gt_floor_ms = gt_packed_gb / GPU_BW_GBS * 1000.0
    gt_emitted_per_step = MEASURED_GT_TOKENS / (MEASURED_GT_TOKENS - MEASURED_GT_ACCEPTED)
    gt_pred_tps = gt_emitted_per_step / (MEASURED_GT_STEP_MS / 1000.0)
    gt_effective_bw = gt_packed_gb / (MEASURED_GT_STEP_MS / 1000.0)
    gt_ceiling_same_accept = gt_emitted_per_step / (gt_floor_ms / 1000.0)
    gt_ceiling_perfect_path = 16.0 / (MEASURED_GT_STEP_MS / 1000.0)

    # 4) KV sizes
    kv = {
        "f16_bytes_per_tok": kv_bytes_per_token(16.0, 0.0),
        "q8_bytes_per_tok": kv_bytes_per_token(8.0, 16.0),
        "q4_bytes_per_tok": kv_bytes_per_token(4.0, 16.0),
        "q8_gib_524288": kv_bytes_per_token(8.0, 16.0) * 524288 / 2**30,
        "q4_gib_524288": kv_bytes_per_token(4.0, 16.0) * 524288 / 2**30,
        "q4_gib_1049600": kv_bytes_per_token(4.0, 16.0) * 1049600 / 2**30,
        "q8_gib_1048576": kv_bytes_per_token(8.0, 16.0) * 1048576 / 2**30,
        "swa_ring_mib_f16": 39 * 2048 * 2 * 128 * 2 * 2 / 2**20,
    }
    assert 0 < gt_effective_bw < GPU_BW_GBS
    assert gt_pred_tps < gt_ceiling_perfect_path
    assert gt_floor_ms < MEASURED_GT_STEP_MS

    out = {
        "hardware": {"nominal_bw_gbs": GPU_BW_GBS, "fp16_tflops": GPU_FP16_TFLOPS,
                     "int8_tops": GPU_INT8_TOPS, "power_cap_w": POWER_CAP,
                     "author_ref_w": AUTHOR_REF_W, "power_scale_of_ref": power_scale},
        "exl3_plain_decode": {"weights_gb": EXL3_W_GB, "hbm_floor_ms": round(exl3_floor_ms, 2),
                              "max_tok_s_nominal_bw": round(exl3_plain_max, 2),
                              "tq_l_weights_gb": TQL_W_GB, "tq_l_hbm_floor_ms": round(tql_floor_ms, 2),
                              "tq_l_max_tok_s": round(tql_plain_max, 2),
                              "measured_stock_exl3_speculative_wall_tps": [53.3, 62.4],
                              "measured_stock_exl3_speculative_server_tps": [55.8, 64.0],
                              "tq_l_single_probe_t1_no_draft_tps": [32.6, 33.0],
                              "note": "floor is theoretical no-speculation bandwidth bound; stock ExLlama bench used its drafter; TQLLM 32.6-33 is a single probe (log only, not a raw bench JSON)"},
        "exl3_tree16": {"flops_per_token_gflop": round(flops_per_tok, 2),
                        "m16_mem_floor_ms": round(exl3_floor_ms, 2),
                        "m16_fp16_compute_floor_ms": round(m16_compute_floor_ms, 2),
                        "ideal_m16_bw_ceiling_tps": round(exl3_m16_mem_ceiling, 1),
                        "author_step_ms_420w_docs": AUTHOR_TREE16_STEP_MS,
                        "scaled_step_ms_at_262_5w": round(exl3_scaled_step_ms, 2),
                        "measured_step_ms_local": MEASURED_EXL3_STEP_MS,
                        "ceiling_if_all16_at_measured_step": round(exl3_measured_ceiling_at_step, 1),
                        "note": "power scaling 0.625 is empirical for compute-bound EXL3 only"},
        "glimmer_turbo_int4": {"target_file_gb": target_file_gb,
                               "packed_target_gb": round(packed_target_gb, 3),
                               "packed_draft_gb": round(packed_draft_gb, 3),
                               "packed_total_gb": round(gt_packed_gb, 3),
                               "hbm_floor_ms": round(gt_floor_ms, 2),
                               "measured_step_ms": MEASURED_GT_STEP_MS,
                               "emitted_tokens_per_step": round(gt_emitted_per_step, 2),
                               "accepted_drafts_per_step": round(gt_emitted_per_step - 1.0, 2),
                               "predicted_tps": round(gt_pred_tps, 1),
                               "measured_tps": MEASURED_GT_TPS,
                               "effective_bw_gbs": round(gt_effective_bw, 1),
                               "effective_bw_pct": round(100.0 * gt_effective_bw / GPU_BW_GBS, 1),
                               "ceiling_same_accept_at_floor_tps": round(gt_ceiling_same_accept, 1),
                               "ceiling_perfect_accept_at_measured_step_tps": round(gt_ceiling_perfect_path, 1)},
        "prefill_measured_tps": {
            "glimmer_turbo": {"1K": 1102.9, "32K": 1240.3, "126K": 962.4, "513K": 587.5},
            "exl3_tree16": {"1K": 1373.3, "32K": 1578.0, "126K": 1305.7, "523K": 646.5},
            "qwen4_live_moe": {"742tok": 1642.5, "33K": 7335.9, "130K": 6839.4},
            "dense_fp16_peak_tps": round(GPU_FP16_TFLOPS * 1000.0 / flops_per_tok, 1),
            "dense_int8_peak_tps": round(GPU_INT8_TOPS * 1000.0 / flops_per_tok, 1),
        },
        "kv": kv,
        "measurement_note": "short-prompt decode ranges are wall-derived (completion_tokens/wall_s) unless labelled server; 32K/126K/513K prefill+decode are server timings; see RESULTS.md",
        "decode_measured_tps": {
            "glimmer_turbo": {"short_wall_initial": [141.8, 152.4], "short_wall_final": [145.4, 175.0],
                              "short_server_initial": [146.7, 155.3], "short_server_final": [155.6, 178.2],
                              "32K": 386.2, "126K": 260.3, "513K": 73.2},
            "qwen4": {"short_effort_high_wall": [281.7, 363.6], "33K": 279.5, "130K": 226.0},
            "exl3_tree16": {"short_wall_explain_512tok": [79.4, 81.9],
                            "short_wall_effort_400tok": [65.7, 128.2],
                            "short_server_explain_512tok": [84.1, 85.1],
                            "short_server_effort_400tok": [68.1, 138.5],
                            "32K": 75.0, "126K": 50.5, "523K": 34.7},
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
