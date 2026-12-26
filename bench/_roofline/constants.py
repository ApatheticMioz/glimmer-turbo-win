"""Fixed RTX 3090 ceilings, GGUF type info, model profiles and KV formats."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

# RTX 3090 (sm_86) Hardware Constants
RTX3090_BW_NOMINAL_GBS = 936.2      # 19.5 Gbps * 384-bit / 8

RTX3090_BW_PRACTICAL_GBS = 843.6    # Empirically achievable GDDR6X streaming ceiling

RTX3090_FP16_TC_TFLOPS = 142.0      # Dense FP16 Tensor Core peak (non-sparse)

RTX3090_INT8_TC_TOPS = 284.0        # Dense INT8 Tensor Core peak (non-sparse)

RTX3090_VRAM_GIB = 24.0

DEFAULT_POWER_CAP_W = 262.5

# GGML tensor type block sizes: (block_elements, block_bytes, label)
GGML_TYPE_INFO: dict[int, tuple[int, int, str]] = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    2: (32, 18, "Q4_0"),     # 4.5 bpv
    3: (32, 20, "Q4_1"),     # 5.0 bpv (d:2 + m:2 + 16 data bytes)
    6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"),
    8: (32, 34, "Q8_0"),     # 8.5 bpv (d:2 + 32 data bytes)
    9: (32, 36, "Q8_1"),
    10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    15: (256, 292, "Q8_K"),
    16: (256, 66, "IQ2_XXS"),
    17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"),
    24: (1, 1, "I8"),
    25: (1, 2, "I16"),
    26: (1, 4, "I32"),
    27: (1, 8, "I64"),
    28: (1, 8, "F64"),
    29: (256, 56, "IQ1_M"),
    30: (1, 2, "BF16"),
    34: (256, 54, "TQ1_0"),
    35: (256, 66, "TQ2_0"),
    39: (32, 17, "MXFP4"),
    42: (256, 98, "Q2_0_RCO"),
}

# Built-in verified model profiles (aligned with SPEC.md §3.2 & §4)
MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "muse-glimmer-1.5-meta-int4": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,          # excl token_embd for matmul GFLOP/tok (53.02 GFLOP/tok)
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.609,         # 15,686,273,440 B
        "weights_gpu_gb": 14.529897,        # packed Q4U/Q4TC + F32 (14.27 GiB eff on turbo-win)
        "weights_gpu_gib": 14.27,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.6827,     # target + draft + partial head + BF16 conv/score
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-ud-q4kxl": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.609,         # 15,686,273,120 B (418/418 uniform Q4_K)
        "weights_gpu_gb": 14.529897,
        "weights_gpu_gib": 14.27,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.6827,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-unbound-int4": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.609,
        "weights_gpu_gb": 14.529897,
        "weights_gpu_gib": 14.27,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.6827,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-spellbreak-lora": {
        # Profile 3: Unbound INT4-Q4_K base + Spellbreak F16 LoRA adapter (~117.6 MB)
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 14.718,          # 15,686,273,440 B base + 117,600,192 B F16 LoRA
        "weights_gpu_gb": 14.647,
        "weights_gpu_gib": 14.381,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 15.80,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-ista-iq3xxs": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 11.760,         # 12,627,774,976 B (9.26 GiB GPU + 2.51 GiB CPU BF16 emb)
        "weights_gpu_gb": 9.943,
        "weights_gpu_gib": 9.26,
        "token_embd_cpu_gib": 2.51,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 11.40,       # 9.94 GB GPU target + draft + conv/score
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "muse-glimmer-1.5-ista-iq2s": {
        "architecture": "dense",
        "total_params_b": 27.854794240,
        "active_params_b": 26.510,
        "gflop_per_tok_total": 55.71,
        "gflop_per_tok_active": 53.02,
        "weights_file_gib": 11.00,
        "weights_gpu_gb": 9.116,
        "weights_gpu_gib": 8.49,
        "token_embd_cpu_gib": 2.51,
        "draft_gpu_gb": 1.760036,
        "draft_gpu_gib": 1.755,
        "step_weight_read_gb": 10.55,
        "n_global_layers": 13,
        "n_swa_layers": 39,
        "swa_window": 2048,
        "n_kv_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
    },
    "qwen4-35b-a3b-moe": {
        "architecture": "moe",
        "total_params_b": 35.0,
        "active_params_b": 3.0,             # Sparse MoE: ~3B active params per token!
        "gflop_per_tok_total": 6.0,         # 2 * active_params_b, NEVER 2 * total_params_b
        "gflop_per_tok_active": 6.0,
        "weights_file_gib": 18.0,
        "weights_gpu_gb": 19.3,
        "weights_gpu_gib": 18.0,
        "token_embd_cpu_gib": 0.0,
        "draft_gpu_gb": 0.0,
        "draft_gpu_gib": 0.0,
        "step_weight_read_gb": 3.0,         # active expert weights read per token
        "n_global_layers": 40,
        "n_swa_layers": 0,
        "swa_window": 0,
        "n_kv_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 262144,
    },
}

KV_FORMAT_BITS_PER_VAL: dict[str, float] = {
    "f16": 16.0,    # 16 bits/value
    "q8_0": 8.5,    # 8 bits + 16-bit scale per 32 = 8.5 bits/value
    "q4_1": 5.0,    # 4 bits + 16-bit scale d + 16-bit min m per 32 = 5.0 bits/value
    "q4_0": 4.5,    # 4 bits + 16-bit scale d per 32 = 4.5 bits/value (legacy reference only)
}
