#!/usr/bin/env python3
"""Roofline checks for EXL3 Tree-16 and glimmer-turbo INT4 on RTX 3090 (262.5 W)."""
from __future__ import annotations
import json

GPU_BW_GBS = 936.2          # nominal 19.5 Gbps * 384-bit / 8
GPU_FP16_TFLOPS = 142.0     # dense FP16 tensor peak
GPU_INT8_TOPS = 284.0
PARAMS_DENSE = 27.855e9     # GGUF/server n_params=27,854,794,240 (not 29.6B vendor prose); 2N=55.71 GFLOP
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

    # 3) glimmer-turbo INT4 Q4U (133/144 B per Q4_K block) - exact GGUF tensor bytes, no file padding
    # Tensor sums verified by gguf reader (SHA/patch source audited):
    #   target packed tensors 14.529896576 GB (Q4U layers+output 13.772024448 + token_embd Q4_K 0.756467712
    #     + F32 0.001404416); draft packed tensors 1.760036096 GB (Q4U 1.327872 + BF16 0.431816704 + F32
    #     0.000347392); model total 16.289932672 GB.
    # Actual per-step traffic from kernel grids/partial unit mask (nsys sqlite):
    #   u4 traffic 15.457775 GB = target layers+output 13.772024448 + draft unique Q4U excl fc 1.212790
    #     + partial output-head selector re-read of target output 0.322469 + inject fc+k/v 0.150492.
    #   BF16 matmul traffic ~0.2249 GB (10 conv_proj 0.221512 + selector_hidden 0.003408; predecessor/
    #     successor 0.2069 GB rows only via dflash2_score, never full matrices). Total >=15.6827 GB.
    target_packed_gb = 14.529896576
    draft_packed_gb = 1.760036096
    gt_packed_gb = target_packed_gb + draft_packed_gb
    u4_traffic_gb = 15.457775
    bf16_traffic_gb = 0.2249
    gt_read_gb = u4_traffic_gb + bf16_traffic_gb
    gt_floor_nominal_ms = gt_read_gb / GPU_BW_GBS * 1000.0
    gt_floor_practical_ms = gt_read_gb / 843.6 * 1000.0
    gt_emitted_per_step = MEASURED_GT_TOKENS / (MEASURED_GT_TOKENS - MEASURED_GT_ACCEPTED)
    gt_pred_tps = gt_emitted_per_step / (MEASURED_GT_STEP_MS / 1000.0)
    gt_effective_bw = gt_read_gb / (MEASURED_GT_STEP_MS / 1000.0)
    gt_ceiling_same_accept = gt_emitted_per_step / (gt_floor_nominal_ms / 1000.0)
    gt_ceiling_perfect_path = 16.0 / (MEASURED_GT_STEP_MS / 1000.0)
    # measured nsys/LPROF warm-step decomposition (see glimmer_turbo_profiling.json; 95 steps, one 384-token
    # request, context 170->554): listed graphs 22.9095 + omitted non-graph top-k 0.06078 = GPU busy 22.9703
    meas_u4_ms = 19.7421
    meas_bf16_ms = 0.3456
    meas_gpu_ms = 22.9703
    meas_non_u4_ms = meas_gpu_ms - meas_u4_ms       # 3.2282 incl BF16 0.3456 + top-k 0.0608 + other 2.8218
    meas_non_weight_ms = meas_non_u4_ms - meas_bf16_ms  # 2.8826
    meas_step_lprof_ms = 23.358
    meas_host_ms = meas_step_lprof_ms - meas_gpu_ms
    practical_total_ms = gt_floor_practical_ms + meas_non_weight_ms + meas_host_ms
    practical_tps = gt_emitted_per_step / (practical_total_ms / 1000.0)
    meas_matmul_bw = u4_traffic_gb / (meas_u4_ms / 1000.0)
    meas_bf16_bw = bf16_traffic_gb / (meas_bf16_ms / 1000.0)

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
    assert gt_floor_nominal_ms < gt_floor_practical_ms < MEASURED_GT_STEP_MS
    assert 0 < meas_matmul_bw < 843.6 < GPU_BW_GBS
    assert 0 < meas_bf16_bw < 843.6 < GPU_BW_GBS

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
        "glimmer_turbo_int4": {"target_file_gb": 15.686273440,
                               "packed_target_tensor_gb": round(target_packed_gb, 6),
                               "packed_draft_tensor_gb": round(draft_packed_gb, 6),
                               "packed_total_tensor_gb": round(gt_packed_gb, 6),
                               "u4_traffic_per_step_gb": u4_traffic_gb,
                               "bf16_traffic_per_step_gb": bf16_traffic_gb,
                               "weight_traffic_per_step_gb": round(gt_read_gb, 4),
                               "hbm_floor_nominal_936_2_ms": round(gt_floor_nominal_ms, 2),
                               "hbm_floor_practical_843_6_ms": round(gt_floor_practical_ms, 2),
                               "measured_u4_matmul_ms": meas_u4_ms,
                               "measured_u4_effective_bw_gbs": round(meas_matmul_bw, 1),
                               "measured_u4_effective_bw_pct_practical": round(100.0 * meas_matmul_bw / 843.6, 1),
                               "measured_u4_effective_bw_pct_nominal": round(100.0 * meas_matmul_bw / GPU_BW_GBS, 1),
                               "measured_bf16_matmul_ms": meas_bf16_ms,
                               "measured_bf16_effective_bw_gbs": round(meas_bf16_bw, 1),
                               "measured_gpu_busy_ms_incl_nongraph_topk": meas_gpu_ms,
                               "measured_non_u4_gpu_ms": round(meas_non_u4_ms, 3),
                               "measured_non_weight_gpu_ms": round(meas_non_weight_ms, 3),
                               "measured_host_ms": round(meas_host_ms, 3),
                               "measured_step_lprof_ms": meas_step_lprof_ms,
                               "realistic_floor_practical_plus_nonweight_plus_host_ms": round(practical_total_ms, 4),
                               "realistic_residual_ms": round(meas_step_lprof_ms - practical_total_ms, 4),
                               "realistic_residual_pct": round(100.0 * (meas_step_lprof_ms - practical_total_ms) / meas_step_lprof_ms, 2),
                               "realistic_ceiling_same_accept_tps": round(practical_tps, 1),
                               "measured_step_ms": MEASURED_GT_STEP_MS,
                               "emitted_tokens_per_step": round(gt_emitted_per_step, 2),
                               "accepted_drafts_per_step": round(gt_emitted_per_step - 1.0, 2),
                               "predicted_tps": round(gt_pred_tps, 1),
                               "measured_tps": MEASURED_GT_TPS,
                               "effective_bw_gbs": round(gt_effective_bw, 1),
                               "effective_bw_pct": round(100.0 * gt_effective_bw / GPU_BW_GBS, 1),
                               "ceiling_same_accept_at_nominal_floor_tps": round(gt_ceiling_same_accept, 1),
                               "ceiling_perfect_accept_at_measured_step_tps": round(gt_ceiling_perfect_path, 1),
                               "note": "Exact GGUF tensor bytes exclude 5.3 MB file padding. Per-step traffic counts partial output-head selector re-read (12/26 units) and draft k/v re-read; token_embd is GET_ROWS-only; selector predecessor/successor 0.207 GB are row-only via dflash2_score (not in BF16 matmul traffic). GPU busy includes 0.0608 ms non-graph top-k kernels omitted from graph IDs. Residual = measured LPROF step 23.358 - realistic floor (see numbers) ~1.5 ms (6.4%), concentrated in small-grid Q4U kernels; no tested config/scheduling/block lever beat defaults, but other untested env knobs remain and this is not a physical irreducibility proof."},
        "prefill_measured_tps": {
            "glimmer_turbo": {"1K": 1102.9, "32K": 1240.3, "126K": 962.4, "513K": 587.5},
            "exl3_tree16": {"1K": 1373.3, "32K": 1578.0, "126K": 1305.7, "523K": 646.5},
            "qwen4_live_moe": {"742tok": 1642.5, "33K": 7335.9, "130K": 6839.4},
            "dense_params_b": round(PARAMS_DENSE / 1e9, 3),
            "dense_flops_per_token_gflop": round(flops_per_tok, 2),
            "dense_active_excl_token_embd_gflop": 53.02,
            "dense_fp16_peak_tps": round(GPU_FP16_TFLOPS * 1000.0 / flops_per_tok, 1),
            "dense_int8_peak_tps": round(GPU_INT8_TOPS * 1000.0 / flops_per_tok, 1),
            "glimmer_1240_tflops": round(1240.3 * flops_per_tok / 1000.0, 1),
            "glimmer_1240_pct_fp16_peak": round(100.0 * 1240.3 * flops_per_tok / 1000.0 / GPU_FP16_TFLOPS, 1),
        },
        "kv": kv,
        "measurement_note": "short-prompt decode ranges are wall-derived (completion_tokens/wall_s) unless labelled server; 32K/126K/513K prefill+decode are server timings; see RESULTS.md",
        "decode_measured_tps": {
            "glimmer_turbo": {"short_wall_initial": [141.8, 152.4], "short_wall_final": [145.4, 174.7],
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
