"""Measured-benchmark ingestion and roofline analysis."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from .constants import DEFAULT_POWER_CAP_W, RTX3090_BW_NOMINAL_GBS, RTX3090_BW_PRACTICAL_GBS, RTX3090_FP16_TC_TFLOPS, RTX3090_INT8_TC_TOPS, RTX3090_VRAM_GIB
from .kv import _canon_engine, kv_bytes_per_token, swa_ring_bytes
from .vram import compute_context_traffic_gb, compute_vram_budget

def _extract_measured_records(measured: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize measured benchmarks from production_gate.py, fast_roi_bench.py, or custom JSON."""
    records: list[dict[str, Any]] = []
    if not isinstance(measured, dict):
        return records

    # Custom direct schema {"measurements": [...]}
    if isinstance(measured.get("measurements"), list):
        for m in measured["measurements"]:
            if isinstance(m, dict):
                records.append(m)

    # production_gate.py saturation schema
    sat = (measured.get("gates") or {}).get("saturation") or measured.get("saturation") or {}
    if isinstance(sat, dict):
        for row in sat.get("decode_ladder") or []:
            if isinstance(row, dict) and row.get("decode_tps"):
                records.append({
                    "label": f"decode_ctx_{row.get('context_tokens', 0)}",
                    "stage": "decode",
                    "context_len": int(row.get("context_tokens") or 0),
                    "concurrency": 1,
                    "tps": float(row["decode_tps"]),
                    "step_ms": row.get("step_ms"),
                    "tokens_per_step": row.get("tokens_per_step") or 1.0,
                })
        for row in sat.get("prefill_ladder") or []:
            if isinstance(row, dict) and row.get("prefill_tps"):
                records.append({
                    "label": f"prefill_ctx_{row.get('context_tokens', 0)}",
                    "stage": "prefill",
                    "context_len": int(row.get("context_tokens") or 0),
                    "concurrency": 1,
                    "tps": float(row["prefill_tps"]),
                    "compute_mode": row.get("compute_mode") or "int8",
                })
        for row in sat.get("multi_stream") or []:
            if isinstance(row, dict) and row.get("aggregate_decode_tps"):
                records.append({
                    "label": f"multistream_n{row.get('concurrency', 1)}",
                    "stage": "batched_decode",
                    "context_len": int(row.get("context_tokens") or 2048),
                    "concurrency": int(row.get("concurrency") or 1),
                    "tps": float(row["aggregate_decode_tps"]),
                })

    # fast_roi_bench.py schema
    secs = measured.get("sections") or {}
    if isinstance(secs, dict):
        sd = secs.get("short_decode") or {}
        if isinstance(sd, dict) and sd.get("cold_decode_tps"):
            records.append({
                "label": "fast_roi_short_decode",
                "stage": "decode",
                "context_len": 256,
                "concurrency": 1,
                "tps": float(sd["cold_decode_tps"]),
            })
        if isinstance(sd, dict) and sd.get("warm_prefill_tps"):
            records.append({
                "label": "fast_roi_warm_restore",
                "stage": "warm_restore",
                "context_len": 256,
                "concurrency": 1,
                "tps": float(sd["warm_prefill_tps"]),
            })
        conc = secs.get("concurrency") or {}
        if isinstance(conc, dict):
            for n_key, cdata in (conc.get("levels") or {}).items():
                if isinstance(cdata, dict) and cdata.get("agg_decode_tps"):
                    records.append({
                        "label": f"fast_roi_conc_n{n_key}",
                        "stage": "batched_decode",
                        "context_len": 2048,
                        "concurrency": int(n_key),
                        "tps": float(cdata["agg_decode_tps"]),
                    })
    return records

def analyze_measurement(
    profile: dict[str, Any],
    kv_ctx: int = 1048576,
    slots: int = 8,
    kv_global: str = "q4_1",
    kv_swa: str = "q8_0",
    engine: str = "turbo-win",
    power_w: float = DEFAULT_POWER_CAP_W,
    bw_nominal: float = RTX3090_BW_NOMINAL_GBS,
    bw_practical: float = RTX3090_BW_PRACTICAL_GBS,
    measured: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce full analytical roofline report separating physical hardware floors vs baselines beaten."""
    engine = _canon_engine(engine)
    gflop_active = float(profile["gflop_per_tok_active"])
    gflop_total = float(profile["gflop_per_tok_total"])
    w_gb = float(profile["step_weight_read_gb"])

    # Physical hardware ceilings (never exceeded on a single pass)
    ridge_fp16_flops_per_byte = (RTX3090_FP16_TC_TFLOPS * 1e3) / bw_nominal
    ridge_int8_tops_per_byte = (RTX3090_INT8_TC_TOPS * 1e3) / bw_nominal

    # M=1 unspeculated HBM decode baseline ceiling (single-token per step)
    m1_traffic_0 = compute_context_traffic_gb(profile, 0, kv_global, kv_swa, tokens_per_step=1)
    m1_floor_nominal_ms = (m1_traffic_0["total_step_traffic_gb"] / bw_nominal) * 1000.0
    m1_floor_practical_ms = (m1_traffic_0["total_step_traffic_gb"] / bw_practical) * 1000.0
    m1_hbm_decode_ceiling_nominal_tps = 1000.0 / m1_floor_nominal_ms
    m1_hbm_decode_ceiling_practical_tps = 1000.0 / m1_floor_practical_ms

    # Dense FP16 & INT8 compute ceilings (tok/s) using active GFLOP/tok (MoE-safe!)
    fp16_compute_ceiling_tps = (RTX3090_FP16_TC_TFLOPS * 1000.0) / gflop_active
    int8_compute_ceiling_tps = (RTX3090_INT8_TC_TOPS * 1000.0) / gflop_active

    # Context ladder physical decode floors (M=1 plain vs M=4 effective speculative step)
    context_ladder = []
    for ctx in (0, 32768, 131072, 524288, 1048576, 2097152):
        if ctx > kv_ctx:
            continue
        tr_m1 = compute_context_traffic_gb(profile, ctx, kv_global, kv_swa, tokens_per_step=1)
        floor_nom_ms = (tr_m1["total_step_traffic_gb"] / bw_nominal) * 1000.0
        floor_prac_ms = (tr_m1["total_step_traffic_gb"] / bw_practical) * 1000.0
        context_ladder.append({
            "context_len": ctx,
            "step_traffic_gb": tr_m1["total_step_traffic_gb"],
            "kv_read_gb": round(tr_m1["global_kv_read_gb"] + tr_m1["swa_kv_read_gb"], 5),
            "physical_step_floor_nominal_ms": round(floor_nom_ms, 3),
            "physical_step_floor_practical_ms": round(floor_prac_ms, 3),
            "m1_plain_decode_ceiling_nominal_tps": round(1000.0 / floor_nom_ms, 2),
            "m1_plain_decode_ceiling_practical_tps": round(1000.0 / floor_prac_ms, 2),
        })

    # KV table across common contexts
    kv_table = {
        "kv_global_fmt": kv_global,
        "kv_swa_fmt": kv_swa,
        "q4_1_bytes_per_tok": kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])),
        "q8_0_bytes_per_tok": kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])),
        "f16_bytes_per_tok": kv_bytes_per_token("f16", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])),
        "q4_1_gib_512k": round(kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 524288 / (2 ** 30), 6),
        "q4_1_gib_1m": round(kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 1048576 / (2 ** 30), 6),
        "q4_1_gib_2m": round(kv_bytes_per_token("q4_1", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 2097152 / (2 ** 30), 6),
        "q8_0_gib_512k": round(kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 524288 / (2 ** 30), 6),
        "q8_0_gib_1m": round(kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 1048576 / (2 ** 30), 6),
        "q8_0_gib_2m": round(kv_bytes_per_token("q8_0", int(profile["n_global_layers"]), int(profile["n_kv_heads"]), int(profile["head_dim"])) * 2097152 / (2 ** 30), 6),
        "swa_q8_0_ring_8slots_forge": swa_ring_bytes("q8_0", 8, int(profile["n_swa_layers"]), int(profile["swa_window"]), int(profile["n_kv_heads"]), int(profile["head_dim"]), engine="forge"),
        "swa_q8_0_ring_8slots_turbo": swa_ring_bytes("q8_0", 8, int(profile["n_swa_layers"]), int(profile["swa_window"]), int(profile["n_kv_heads"]), int(profile["head_dim"]), engine="turbo-win"),
    }

    vram_budget = compute_vram_budget(profile, kv_ctx, slots, kv_global, kv_swa, engine=engine)

    # Evaluate measured records if provided
    records = _extract_measured_records(measured or {})
    physical_evals = []
    baseline_evals = []
    single_stream_baseline_tps = m1_hbm_decode_ceiling_nominal_tps

    for rec in records:
        label = str(rec.get("label", "unknown"))
        stage = str(rec.get("stage", "decode"))
        ctx_l = int(rec.get("context_len") or 0)
        conc = int(rec.get("concurrency") or 1)
        tps = float(rec.get("tps") or 0.0)
        if tps <= 0.0:
            continue

        tr = compute_context_traffic_gb(
            profile,
            ctx_l,
            kv_global,
            kv_swa,
            tokens_per_step=max(1, conc),
            n_streams=max(1, conc) if stage == "batched_decode" else 1,
        )
        step_floor_nom_ms = (tr["total_step_traffic_gb"] / bw_nominal) * 1000.0
        step_floor_prac_ms = (tr["total_step_traffic_gb"] / bw_practical) * 1000.0

        if stage == "decode":
            step_ms = rec.get("step_ms")
            tok_per_step = float(rec.get("tokens_per_step") or 1.0)
            if step_ms and float(step_ms) > 0:
                meas_step_ms = float(step_ms)
                achieved_bw_gbs = tr["total_step_traffic_gb"] / (meas_step_ms / 1000.0)
                bw_pct_nom = 100.0 * achieved_bw_gbs / bw_nominal
                bw_pct_prac = 100.0 * achieved_bw_gbs / bw_practical
            else:
                # Without explicit step_ms, cannot claim HBM step BW > 100% due to speculative drafting
                meas_step_ms = None
                achieved_bw_gbs = None
                bw_pct_nom = None
                bw_pct_prac = None

            physical_evals.append({
                "label": label,
                "stage": stage,
                "context_len": ctx_l,
                "physical_step_floor_nominal_ms": round(step_floor_nom_ms, 3),
                "physical_step_floor_practical_ms": round(step_floor_prac_ms, 3),
                "measured_step_ms": round(meas_step_ms, 3) if meas_step_ms is not None else None,
                "achieved_bw_gbs": round(achieved_bw_gbs, 2) if achieved_bw_gbs is not None else None,
                "hbm_saturation_nominal_pct": round(min(100.0, bw_pct_nom), 2) if bw_pct_nom is not None else None,
                "hbm_saturation_practical_pct": round(min(100.0, bw_pct_prac), 2) if bw_pct_prac is not None else None,
                "physical_bound_valid": (bw_pct_nom <= 100.0) if bw_pct_nom is not None else True,
            })

            ctx_m1_ceiling = 1000.0 / step_floor_nom_ms
            baseline_evals.append({
                "label": label,
                "baseline_name": "m1_unspeculated_hbm_decode_ceiling",
                "baseline_ceiling_tps": round(ctx_m1_ceiling, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / ctx_m1_ceiling, 3),
                "beats_baseline": tps > ctx_m1_ceiling,
                "effective_tokens_per_step": tok_per_step,
            })

        elif stage == "prefill":
            achieved_tflops = (tps * gflop_active) / 1000.0
            cmode = str(rec.get("compute_mode") or "int8")
            peak = RTX3090_INT8_TC_TOPS if cmode == "int8" else RTX3090_FP16_TC_TFLOPS
            sat_pct = 100.0 * achieved_tflops / peak
            physical_evals.append({
                "label": label,
                "stage": stage,
                "context_len": ctx_l,
                "achieved_tflops_active": round(achieved_tflops, 2),
                "hardware_peak_label": f"{cmode}_tc",
                "hardware_peak_tflops": peak,
                "compute_saturation_pct": round(min(100.0, sat_pct), 2),
                "physical_bound_valid": sat_pct <= 100.0,
            })
            baseline_evals.append({
                "label": label,
                "baseline_name": "fp16_dense_compute_ceiling",
                "baseline_ceiling_tps": round(fp16_compute_ceiling_tps, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / fp16_compute_ceiling_tps, 3),
                "beats_baseline": tps > fp16_compute_ceiling_tps,
            })

        elif stage == "warm_restore":
            # Cold prefill baseline ceiling vs warm CoW radix restore
            cold_prefill_ceiling = fp16_compute_ceiling_tps
            baseline_evals.append({
                "label": label,
                "baseline_name": "cold_prefill_fp16_ceiling",
                "baseline_ceiling_tps": round(cold_prefill_ceiling, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / cold_prefill_ceiling, 2),
                "beats_baseline": tps > cold_prefill_ceiling,
            })

        elif stage == "batched_decode":
            # Batch N amortizes weights across N concurrent sequences. The plain ceiling below
            # assumes each stream emits exactly one token per model step; batched speculative
            # decode (e.g. ZE trees in Forge / llama.cpp) can emit >1 token per stream per step,
            # so exceeding this plain ceiling WITHOUT step_ms is not a physical violation.
            batch_step_floor_ms = (tr["total_step_traffic_gb"] / bw_nominal) * 1000.0
            batch_hbm_ceiling_tps = (conc * 1000.0) / batch_step_floor_ms
            rec_step_ms = rec.get("step_ms")
            if rec_step_ms is not None and float(rec_step_ms) > 0:
                meas_step_ms = float(rec_step_ms)
                achieved_bw_gbs = tr["total_step_traffic_gb"] / (meas_step_ms / 1000.0)
                bw_pct_nom = 100.0 * achieved_bw_gbs / bw_nominal
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "measured_step_ms": round(meas_step_ms, 3),
                    "achieved_bw_gbs": round(achieved_bw_gbs, 2),
                    "hbm_saturation_nominal_pct": round(bw_pct_nom, 2),
                    "physical_bound_valid": bw_pct_nom <= 100.0,
                })
            elif conc == 1 and tps > batch_hbm_ceiling_tps:
                # Speculative N=1 emits multiple tokens per step (cannot compute step BW without step_ms)
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "m1_unspeculated_hbm_ceiling_tps": round(batch_hbm_ceiling_tps, 2),
                    "measured_aggregate_tps": round(tps, 2),
                    "hbm_saturation_nominal_pct": None,
                    "physical_bound_valid": True,
                    "note": "Speculative decode at N=1 emits multiple tokens per step; step_ms required for HBM %.",
                })
            elif tps > batch_hbm_ceiling_tps:
                # Batched speculation at N>1: physically valid until proven otherwise with step_ms.
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "batched_hbm_ceiling_nominal_tps": round(batch_hbm_ceiling_tps, 2),
                    "measured_aggregate_tps": round(tps, 2),
                    "hbm_saturation_nominal_pct": None,
                    "physical_bound_valid": True,
                    "note": "Batched speculative decode emits >1 token/stream/step; aggregate output can exceed the plain one-token-per-stream ceiling. step_ms required for HBM saturation %.",
                })
            else:
                sat_pct = 100.0 * tps / batch_hbm_ceiling_tps
                physical_evals.append({
                    "label": label,
                    "stage": stage,
                    "concurrency": conc,
                    "batched_hbm_ceiling_nominal_tps": round(batch_hbm_ceiling_tps, 2),
                    "measured_aggregate_tps": round(tps, 2),
                    "hbm_saturation_nominal_pct": round(min(100.0, sat_pct), 2),
                    "physical_bound_valid": sat_pct <= 100.0,
                })
            baseline_evals.append({
                "label": label,
                "baseline_name": "single_stream_m1_hbm_decode_ceiling",
                "baseline_ceiling_tps": round(single_stream_baseline_tps, 2),
                "measured_tps": round(tps, 2),
                "speedup_vs_ceiling": round(tps / single_stream_baseline_tps, 3),
                "beats_baseline": tps > single_stream_baseline_tps,
            })

    return {
        "schema_version": "roofline/2.0",
        "hardware": {
            "device": "NVIDIA GeForce RTX 3090 (sm_86)",
            "vram_gib": RTX3090_VRAM_GIB,
            "bw_nominal_gbs": bw_nominal,
            "bw_practical_gbs": bw_practical,
            "fp16_tc_tflops": RTX3090_FP16_TC_TFLOPS,
            "int8_tc_tops": RTX3090_INT8_TC_TOPS,
            "power_cap_w": power_w,
            "ridge_fp16_flop_per_byte": round(ridge_fp16_flops_per_byte, 2),
            "ridge_int8_op_per_byte": round(ridge_int8_tops_per_byte, 2),
        },
        "model": {
            "architecture": profile["architecture"],
            "total_params_b": profile["total_params_b"],
            "active_params_b": profile["active_params_b"],
            "gflop_per_tok_total": gflop_total,
            "gflop_per_tok_active": gflop_active,
            "weights_gpu_gb": profile["weights_gpu_gb"],
            "weights_gpu_gib": profile["weights_gpu_gib"],
            "step_weight_read_gb": w_gb,
            "n_global_layers": profile["n_global_layers"],
            "n_swa_layers": profile["n_swa_layers"],
            "swa_window": profile["swa_window"],
            "n_kv_heads": profile["n_kv_heads"],
            "head_dim": profile["head_dim"],
            "max_position_embeddings": profile["max_position_embeddings"],
        },
        "kv_and_vram_budget": {
            "kv_table": kv_table,
            "active_budget": vram_budget,
        },
        "physical_hardware_floors": {
            "description": "Physical step floors & achieved % of RTX 3090 HBM BW / Tensor Core peaks (must remain <= 100%).",
            "m1_zero_ctx_step_floor_nominal_ms": round(m1_floor_nominal_ms, 3),
            "m1_zero_ctx_step_floor_practical_ms": round(m1_floor_practical_ms, 3),
            "context_ladder": context_ladder,
            "measured_evaluations": physical_evals,
        },
        "theoretical_baselines_beaten": {
            "description": "Comparison against plain baseline theoretical ceilings (M=1 unspeculated HBM decode, cold prefill, FP16 dense compute, single-stream decode).",
            "baseline_ceilings": {
                "m1_unspeculated_hbm_decode_nominal_tps": round(m1_hbm_decode_ceiling_nominal_tps, 2),
                "m1_unspeculated_hbm_decode_practical_tps": round(m1_hbm_decode_ceiling_practical_tps, 2),
                "fp16_dense_compute_tps": round(fp16_compute_ceiling_tps, 2),
                "int8_compute_tps": round(int8_compute_ceiling_tps, 2),
            },
            "measured_comparisons": baseline_evals,
        },
    }
