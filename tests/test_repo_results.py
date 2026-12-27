"""JSON evidence, manifest, and summary-schema checks.

Split from the former ``tests/test_repo.py`` monolith; every
assertion is preserved verbatim.
"""
import hashlib
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _repo_common import (ROOT, EXPECTED, EXPECTED_RELEASE, EXPECTED_BINARIES, load_json, letter_counts_ok)


class RepoTests(unittest.TestCase):
    def test_results_json(self):
        for p in sorted((ROOT / "results").glob("*.json")):
            with self.subTest(file=p.name):
                json.loads(p.read_text(encoding="utf-8"))

    def test_manifest_files(self):
        m = load_json("results/MANIFEST.json")
        self.assertEqual(m["release"], EXPECTED_RELEASE["release"])
        self.assertEqual(m["binaries_release_asset"], EXPECTED_RELEASE["asset"])
        self.assertEqual(m["binary_asset_file"], EXPECTED_RELEASE["local_file"])
        self.assertEqual(m["binary_asset_sha256"], EXPECTED_RELEASE["sha256"])
        self.assertEqual(m["binary_asset_bytes"], EXPECTED_RELEASE["bytes"])
        self.assertEqual(m["runtime_asset_file"], EXPECTED_RELEASE["runtime_local_file"])
        self.assertEqual(m["runtime_asset_sha256"], EXPECTED_RELEASE["runtime_sha256"])
        self.assertEqual(m["runtime_asset_bytes"], EXPECTED_RELEASE["runtime_bytes"])
        self.assertEqual(set(m["binaries"].keys()), set(EXPECTED_BINARIES))
        for name, (size, sha) in EXPECTED_BINARIES.items():
            self.assertEqual(m["binaries"][name]["bytes"], size, name)
            self.assertEqual(m["binaries"][name]["sha256"], sha, name)
        self.assertEqual(m["binaries"]["ggml-cuda.dll"]["sha256"],
                         EXPECTED_BINARIES["ggml-cuda.dll"][1])
        self.assertEqual(m["binaries"]["ggml-cpu.dll"]["sha256"],
                         EXPECTED_BINARIES["ggml-cpu.dll"][1])
        self.assertEqual(m["binaries"]["llama-common.dll"]["sha256"],
                         EXPECTED_BINARIES["llama-common.dll"][1])
        listed = set()
        entry_by_file = {}
        for e in m["results"]:
            p = ROOT / "results" / e["file"]
            listed.add(e["file"])
            entry_by_file[e["file"]] = e
            self.assertTrue(p.exists(), e["file"])
            data = p.read_bytes()
            self.assertEqual(len(data), e["bytes"], e["file"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), e["sha256"], e["file"])
        actual = {p.name for p in (ROOT / "results").glob("*.json") if p.name != "MANIFEST.json"}
        self.assertEqual(listed, actual)
        for new in ("glimmer_gpqa_extra80_summary.json",
                    "glimmer_w16_occ2_rejected.json",
                    "glimmer_v030_512k_1m.json",
                    "v044_rtx3090_1m_needle_summary.json",
                    "v044_rejected_experiments_summary.json",
                    "v044_rtx3090_520k_agentic_summary.json"):
            self.assertIn(new, entry_by_file)

    def test_v060_summary_schema(self):
        d = load_json("results/v060_rtx3090_full_summary.json")
        self.assertEqual(d["release"], "v0.6.0")
        self.assertEqual(d["portable_cpu_check"]["ggml_cpu_avx512_zmm_instructions"], 0)
        q = d["quality_gate_recommended_t1"]
        self.assertEqual((q["gpqa_diamond_100"]["passed"], q["gpqa_diamond_100"]["total"]), (92, 100))
        self.assertEqual((q["humaneval_40"]["passed"], q["humaneval_40"]["total"]), (40, 40))
        self.assertEqual((q["gsm8k_40"]["passed"], q["gsm8k_40"]["total"]), (39, 40))
        self.assertTrue(all(q["niah_4depths"].values()))
        self.assertTrue(q["vision_6checks"])
        self.assertTrue(q["tool_call_5turn"])

    def test_gpqa_summary_counts(self):
        s = load_json("results/glimmer_gpqa_extra80_summary.json")
        c = s["combined_n100"]
        self.assertEqual(c["strict_resolved"], 83)
        self.assertEqual(c["questions"], 100)
        self.assertAlmostEqual(c["strict_accuracy"], 0.83)
        self.assertEqual(c["strict_wilson_95_ci_percent"], [74.45, 89.11])
        self.assertEqual(c["finished_finish_stop"], 88)
        self.assertEqual(c["completed_resolved"], 83)
        self.assertAlmostEqual(c["completed_accuracy"], 83 / 88)
        self.assertEqual(c["completed_wilson_95_ci_percent"], [87.38, 97.55])
        self.assertEqual(c["still_length_at_16384"], 12)
        self.assertEqual(c["wrong_finished"], 5)
        self.assertEqual(c["base_strict"]["resolved"], 67)
        self.assertEqual(c["base_truncations_at_8192"], 30)
        self.assertEqual(c["retry_16384"],
                         {"attempted": 30, "finished": 18, "right": 16, "wrong": 2, "still_length": 12})
        e80 = s["subsets"]["extra_80_release_w8"]
        self.assertEqual((e80["strict_resolved"], e80["strict_total"]), (65, 80))
        self.assertEqual((e80["completed_resolved"], e80["completed_total"]), (65, 70))
        self.assertEqual(e80["base_strict"], {"resolved": 52, "total": 80})
        self.assertEqual(e80["retry_16384"],
                         {"attempted": 25, "finished": 15, "right": 13, "wrong": 2, "still_length": 10})
        self.assertEqual(e80["still_length_indices"], [28, 30, 41, 46, 69, 71, 76, 87, 88, 97])
        self.assertEqual(e80["wrong_finished_indices"], [31, 42, 43, 70, 72])
        first20 = s["subsets"]["first_20_pre_w8"]
        self.assertEqual((first20["strict_resolved"], first20["strict_total"]), (18, 20))
        self.assertEqual(first20["still_length_indices"], [10, 18])
        raw = load_json("results/glimmer_gpqa_extra80_release.json")
        self.assertEqual((raw["passed"], raw["total"]), (65, 80))
        self.assertEqual(len(raw["cases"]), 80)
        self.assertEqual(sum(1 for x in raw["cases"] if x["finish"] == "length"), 10)
        self.assertEqual(sum(1 for x in raw["cases"] if not x["ok"] and x["finish"] == "stop"), 5)
        self.assertEqual(sum(1 for x in raw["cases"] if x.get("retry") is not None), 25)
        self.assertEqual(letter_counts_ok(e80["case_outcomes"]), True)

    def test_w8_512k_paired_math(self):
        p = load_json("results/w8_512k_parity.json")
        self.assertTrue(p["message_sha256_equal"])
        old, new = p["cases"]["old"], p["cases"]["new"]
        self.assertEqual(old["message_sha256"], new["message_sha256"])
        self.assertEqual(old["usage"]["prompt_tokens"], 505540)
        self.assertEqual(old["timings"]["predicted_n"], 64)
        self.assertEqual(old["timings"]["draft_n_accepted"], 56)
        self.assertEqual(new["timings"]["predicted_n"], 64)
        self.assertEqual(new["timings"]["draft_n_accepted"], 56)
        self.assertEqual((old["timings"]["draft_n"], new["timings"]["draft_n"]), (105, 105))
        self.assertEqual(old["timings"]["predicted_ms"], 486.341)
        self.assertEqual(new["timings"]["predicted_ms"], 455.365)
        steps = old["timings"]["predicted_n"] - old["timings"]["draft_n_accepted"]
        self.assertEqual(steps, 8)
        old_ms, new_ms = 486.341 / 8, 455.365 / 8
        self.assertAlmostEqual(old_ms, 60.79, places=2)
        self.assertAlmostEqual(new_ms, 56.92, places=2)
        self.assertAlmostEqual((new_ms / old_ms - 1) * 100, -6.37, places=2)
        needle = load_json("results/w8_512k_needle.json")
        steps_n = needle["timings"]["predicted_n"] - needle["timings"]["draft_n_accepted"]
        self.assertEqual(steps_n, 10)
        self.assertAlmostEqual(needle["timings"]["predicted_ms"] / 10, 51.20, places=2)

    def test_v030_evidence(self):
        d = load_json("results/glimmer_v030_512k_1m.json")
        self.assertEqual(d["binaries"]["ggml-cuda.dll"]["sha256"],
                         "f57e4a6407dbfb0b82bf5fa9695227849319d98f7698e3debec617d6ac059a71")
        self.assertEqual(d["version"]["v030_incremental_patch"]["sha256"], EXPECTED["patches/glimmer-v030-longctx.patch"])
        self.assertEqual(d["cuobjdump_resources_sm86"]["kernels_parsed"], 52)
        k = d["cuobjdump_resources_sm86"]["key_kernels"]
        self.assertEqual(k["smallops_attn_q8blk_maskfree<8,true,true>"],
                         {"REG": 255, "STACK": 0, "SHARED": 38912, "LOCAL": 0})
        self.assertEqual(k["smallops_attn_q8blk_maskfree<4,false,true>"],
                         {"REG": 252, "STACK": 0, "SHARED": 41984, "LOCAL": 0})
        self.assertEqual(k["smallops_attn_q8blk_w16_maskfree<true,true>"],
                         {"REG": 128, "STACK": 40, "SHARED": 39936, "LOCAL": 0})
        self.assertEqual(d["windows_ram_mmap_fix"]["before_mib_at_120k"], 16468.5)
        self.assertEqual(d["windows_ram_mmap_fix"]["after_mib_at_120k"], [3071.5, 3177.5])
        ms = d["mask_free_savings_detail"]
        self.assertEqual(ms["512k_q4_1_q4_1"]["delta_ws_mib"], -510.2)
        self.assertEqual(ms["1m_q4_1_q4_1"]["delta_ws_mib"], -1021.7)
        self.assertEqual(ms["512k_q4_1_q4_1"]["delta_gpu_used_mib"], -754.0)
        self.assertEqual(ms["1m_q4_1_q4_1"]["delta_gpu_used_mib"], -1598.0)
        b = d["bench_505k_q8q8_mf1"]
        self.assertEqual(b["turn1"]["prompt_tokens"], 505540)
        self.assertAlmostEqual(b["turn1"]["prefill_tok_s"], 686.45, places=2)
        self.assertAlmostEqual(b["turn1"]["decode_tok_s"], 223.50, places=2)
        self.assertAlmostEqual(b["turn1"]["lprof_srv_step_ms"]["mean"], 54.40, places=2)
        self.assertEqual(b["turn1"]["message_sha256"], b["baseline_reference"]["message_sha256"])
        self.assertAlmostEqual(b["delta"]["prefill_percent"], 20.59, places=2)
        self.assertAlmostEqual(b["delta"]["lprof_step_mean_percent"], -10.73, places=2)
        q4 = d["bench_505k_q4q4_mf1"]
        self.assertEqual(q4["turn1"]["prompt_tokens"], 506072)
        self.assertAlmostEqual(q4["turn1"]["lprof_srv_step_ms"]["mean"], 52.88, places=2)
        self.assertTrue(q4["needle"]["recalled_verbatim"])
        self.assertEqual(q4["needle"]["text"], "NEEDLE-C505-Q4-512K-9F3A")
        self.assertTrue(q4["turn2"]["tool_call_ok"])
        self.assertEqual(q4["turn2"]["finish"], "tool_calls")
        self.assertEqual(q4["turn3"]["content"], "It is sunny in Paris at 17\u00b0C.")
        self.assertTrue(q4["agentic_3turn_pass"])
        self.assertEqual(d["np2_512k"]["verdict"], "PASS")
        self.assertEqual(d["np2_512k"]["mf1"]["gpu_idle"]["used_mib"], 19281.0)
        self.assertEqual(d["np2_512k"]["mf1"]["gpu_active"], {"vram_used_max": 19470.0, "vram_free_min": 4853.0})
        m = d["mega_1m"]
        self.assertEqual(m["turn1"]["prompt_tokens"], 856289)
        self.assertTrue(m["needle"]["recalled_verbatim"])
        self.assertEqual(m["needle"]["text"], "NEEDLE-MEGA-1M-7C4E-872K")
        self.assertAlmostEqual(m["turn1"]["prefill_tok_s"], 468.47, places=2)
        self.assertAlmostEqual(m["turn1"]["decode_tok_s"], 57.96, places=2)
        self.assertAlmostEqual(m["turn1"]["lprof_srv_step_ms"]["mean"], 72.16, places=2)
        self.assertEqual(m["config_load_only_1m_q8q4"]["idle_gpu_free_mib"], 2005.0)
        loads = {x["name"]: x for x in d["ram_vram_loads"]}
        self.assertEqual(loads["1m_q4q4_mf1"]["gpu_idle"]["free_mib"], 3401.0)
        self.assertEqual(loads["1m_q8q4_mf1"]["gpu_idle"]["free_mib"], 2005.0)
        self.assertEqual(d["gpqa_spot_rows_0_9"]["q4q4_mf1"]["passed"], 9)
        self.assertEqual(d["gpqa_spot_rows_0_9"]["q8q8_mf1"]["passed"], 9)
        self.assertEqual(d["gpqa_spot_rows_0_9"]["baseline_pre_v030_strict"]["passed"], 8)
        self.assertEqual(d["ud_q4kxl_probe"]["tensors"]["Q4_U_types_in_file"], 0)
        self.assertEqual(d["ud_q4kxl_probe"]["tensors"]["total"], 731)

    def test_rejected_experiments(self):
        d = load_json("results/glimmer_w16_occ2_rejected.json")
        occ = d["occupancy2_w16_experiment"]
        self.assertEqual(occ["cuobjdump_resource_usage_sm86"]["smallops_attn_occ2<16,false>"],
                         {"REG": 128, "STACK": 16, "SHARED": 47104, "LOCAL": 0})
        self.assertEqual(occ["cuobjdump_resource_usage_sm86"]["smallops_attn_occ2<8,false>"],
                         {"REG": 128, "STACK": 16, "SHARED": 46592, "LOCAL": 0})
        self.assertEqual(occ["restored_state"]["ggml_cuda_dll_sha256"],
                         "ecd92e7416f4d71c963fa9a97c62545bfdda3333b20af67400d43148a84a1977")
        self.assertEqual(occ["benchmarks"]["505k_prompt_505540_max256"]["w8_orig"]["step_ms"], 58.08)
        self.assertEqual(occ["benchmarks"]["256k_prompt_260468_max256"]["w16_82sm_c1"]["step_ms"], 41.08)
        self.assertEqual(occ["nsys_32k_substitute"]["total_traced_ms"]["delta_percent"], 0.71)
        a = d["int8_pv_and_resident_q_audit"]
        self.assertAlmostEqual(a["int8_pv"]["sass_model"]["s8pv_p32_w16"]["relative_perf"], 0.690)
        self.assertEqual(a["int8_pv"]["sass_model"]["s8pv_p32_w16"]["issue_cycles"], 11944)
        self.assertEqual(a["resident_q"]["sass_model"]["qres_w16"]["stack_b"], 88)
        self.assertEqual(a["resident_q"]["sass_model"]["qres_w16"]["spill_st"], 220)
        self.assertEqual(a["single_plane_q8_blk"]["sass_model"]["q8blk_reload_w16"]["predicted_speedup_vs_prod"], 1.300)
        self.assertAlmostEqual(a["single_plane_q8_blk"]["numerical_kld_vs_fp32_n524288"]["gauss"]["q8_blk"], 2.830e-5)

    def test_v040_results_schema(self):
        kld = load_json("results/colab_f16_kld_summary.json")
        self.assertIn("Colab A100 40 GB Linux", kld["hardware"])
        self.assertIn("exact F16-KV quality reference only", kld["hardware"])
        self.assertEqual(set(kld["depths"].keys()), {"32k", "131k", "262k", "524k"})
        self.assertAlmostEqual(kld["depths"]["32k"]["f16_ppl"], 3.111, places=3)
        a1 = kld["depths"]["32k"]["arms"]["arm1_q8_q8_exact"]
        a4 = kld["depths"]["524k"]["arms"]["arm4_q4_q4_q8blk"]
        self.assertAlmostEqual(a1["kld_mean"], 0.000228, places=6)
        self.assertAlmostEqual(a4["kld_mean"], 0.025597, places=6)
        self.assertEqual(len(kld["depths"]["32k"]["arms"]), 5)
        self.assertIn("Q8_blk", kld["depths"]["32k"]["arms"]["arm2_q8_q8_q8blk"]["label"])

        gpqa = load_json("results/colab_gpqa100_ab_summary.json")
        self.assertIn("Colab A100 40 GB Linux", gpqa["hardware"])
        self.assertIn("paired 100-item GPQA A/B quality only", gpqa["hardware"])
        q8 = gpqa["arms"]["q8_global"]["summary"]
        q41 = gpqa["arms"]["q4_1_global"]["summary"]
        self.assertEqual((q8["passed"], q8["total"]), (91, 100))
        self.assertEqual((q41["passed"], q41["total"]), (92, 100))
        self.assertEqual(q8["strict_wilson_95ci"], [0.837738, 0.951927])
        self.assertEqual((q8["completed"], q41["completed"]), (99, 98))
        self.assertEqual(gpqa["paired_mcnemar"]["paired_items"], 100)
        self.assertEqual(gpqa["paired_mcnemar"]["mcnemar"]["discordant"], 3)
        self.assertEqual(gpqa["paired_mcnemar"]["mcnemar"]["exact_two_sided_p"], 1.0)
        self.assertEqual(gpqa["paired_mcnemar"]["mcnemar"]["table"],
                         {"both_pass": 90, "q8_only_pass": 1, "q41_only_pass": 2, "both_fail": 7})

        conc = load_json("results/v044_rtx3090_concurrency_summary.json")
        self.assertIn("Native Windows 11", conc["hardware"])
        self.assertIn("RTX 3090", conc["hardware"])
        self.assertIn("262.5 W", conc["hardware"])
        pd = conc["pure_decode"]
        self.assertEqual([c["N"] for c in pd["262k_np64_q4_1_swa_q8_0_draft4_busy2"]["results"]], [1, 8, 16, 32, 64])
        self.assertEqual([c["N"] for c in pd["524k_np128_q4_1_all_nodraft"]["results"]], [32, 64, 128])
        self.assertEqual([c["N"] for c in pd["1m_np32_q4_1_swa_q8_0_draft4_busy2"]["results"]], [1, 8, 16, 32])
        c262 = {c["N"]: c for c in pd["262k_np64_q4_1_swa_q8_0_draft4_busy2"]["results"]}
        self.assertAlmostEqual(c262[64]["overlap"], 1108.852, places=3)
        self.assertAlmostEqual(c262[32]["overlap"], 1059.18, places=2)
        c524 = {c["N"]: c for c in pd["524k_np128_q4_1_all_nodraft"]["results"]}
        self.assertAlmostEqual(c524[128]["overlap"], 1243.385, places=3)
        c1m = {c["N"]: c for c in pd["1m_np32_q4_1_swa_q8_0_draft4_busy2"]["results"]}
        self.assertAlmostEqual(c1m[32]["overlap"], 850.717, places=3)
        self.assertEqual(set(conc["spec_busy_max_ab"]["results"].keys()), {"1", "2", "4"})
        b1 = {r["n"]: r for r in conc["spec_busy_max_ab"]["results"]["1"]}
        b2 = {r["n"]: r for r in conc["spec_busy_max_ab"]["results"]["2"]}
        b4 = {r["n"]: r for r in conc["spec_busy_max_ab"]["results"]["4"]}
        self.assertAlmostEqual(b1[4]["decode_tps_window_overlap"], 195.618, places=3)
        self.assertAlmostEqual(b2[4]["decode_tps_window_overlap"], 194.957, places=3)
        self.assertAlmostEqual(b4[4]["decode_tps_window_overlap"], 151.846, places=3)
        sr = conc["np8_kvu_zero_regression"]["comparisons"]
        self.assertAlmostEqual(sr["32k"]["client_decode_tps_median"]["delta_pct"], 8.74, places=2)
        self.assertAlmostEqual(sr["131k"]["client_decode_tps_median"]["delta_pct"], 3.36, places=2)
        st = conc["stress_65_requests"]["summary"]
        self.assertEqual((st["expected_requests"], st["total_requests"], st["total_ok"], st["total_errors"]), (65, 65, 65, 0))
        self.assertTrue(st["all_http_200"])
        self.assertTrue(st["zero_crashes_assertions"])
        asym = conc["asymmetric_1m_512k_plus_7_workers"]
        self.assertEqual(asym["cell"]["k_workers"], 7)
        self.assertEqual(asym["cell"]["heavy"]["prompt_tokens"], 555068)
        self.assertEqual(asym["cell"]["workers"]["n_ok"], 7)
        self.assertEqual(asym["cell"]["vram"]["peak_used_mib"], 21665.0)
        ns = conc["nsys_before_after"]
        self.assertEqual(ns["before_v043_w16"]["attn_ms"], 15.99)
        self.assertEqual(ns["after_v044_s1"]["attn_ms"], 2.079)
        self.assertEqual(ns["delta"]["attn_pct"], -87.0)
        self.assertEqual(ns["before_v043_w16"]["d2h_logits_bytes_per_step"], 51724288)
        self.assertEqual(ns["after_v044_s1"]["d2h_topk_bytes_per_step"], 65792)

        pre = load_json("results/v044_rtx3090_prefill_decode_summary.json")
        self.assertIn("Native Windows 11", pre["hardware"])
        self.assertIn("RTX 3090", pre["hardware"])
        self.assertEqual(set(pre["s8_vs_p3"]["lengths"].keys()), {"32k", "131k", "505k"})
        self.assertAlmostEqual(pre["s8_vs_p3"]["lengths"]["32k"]["prefill_delta_pct"], 10.21, places=2)
        self.assertAlmostEqual(pre["s8_vs_p3"]["lengths"]["131k"]["prefill_delta_pct"], 7.15, places=2)
        self.assertAlmostEqual(pre["s8_vs_p3"]["lengths"]["505k"]["prefill_delta_pct"], 2.97, places=2)
        self.assertAlmostEqual(pre["s8_vs_p3"]["lengths"]["505k"]["s8"]["prefill_tps"], 702.774, places=3)
        self.assertAlmostEqual(pre["s8_vs_p3"]["lengths"]["505k"]["p3"]["prefill_tps"], 682.483, places=3)
        self.assertIn("p3_512k_q8_vs_1m_q4_1_swa_q8", pre["512k_q8_vs_1m"])
        self.assertEqual(len(pre["512k_q8_vs_1m"]["p3_512k_q8_vs_1m_q4_1_swa_q8"]), 3)
        self.assertEqual(len(pre["w16_dbuf_ab"]["rows"]), 3)
        mmq = pre["mmq_baseline_llama_q4u_0"]
        self.assertAlmostEqual(mmq["prefill_32k_n1_greedy"]["prefill_tps"], 1230.202, places=3)
        self.assertAlmostEqual(mmq["prefill_32k_n1_greedy"]["decode_tps"], 36.644, places=3)
        mmq_pd = {x["n"]: x for x in mmq["pure_decode_128prompt_256out"]}
        self.assertAlmostEqual(mmq_pd[32]["agg_decode_tps_window_overlap"], 617.046, places=3)
        self.assertAlmostEqual(mmq_pd[64]["agg_decode_tps_window_overlap"], 692.707, places=3)
        self.assertAlmostEqual(mmq_pd[32]["agg_decode_tps_window"], 563.723, places=3)
        self.assertAlmostEqual(mmq_pd[64]["agg_decode_tps_window"], 490.572, places=3)

    def test_v040_rebase_results(self):
        n = load_json("results/v044_rtx3090_1m_needle_summary.json")
        self.assertIn("Native Windows 11", n["hardware"])
        self.assertIn("RTX 3090", n["hardware"])
        self.assertIn("262.5 W", n["hardware"])
        self.assertEqual([r["prompt_tokens"] for r in n["runs"]], [524503, 786662, 960230])
        self.assertEqual([r["needles_exact"] for r in n["runs"]], [8, 8, 8])
        self.assertEqual(n["summary"]["needles_checked"], 24)
        self.assertEqual(n["summary"]["all_codes_exact"], 24)
        self.assertEqual(n["summary"]["all_depths_exact"], 24)
        self.assertEqual(n["summary"]["all_checksums_exact"], 24)
        self.assertEqual(n["summary"]["all_sums_exact"], 24)
        self.assertEqual(n["summary"]["all_sorted_codes_exact"], 24)
        self.assertEqual(n["summary"]["xor_ok_runs"], 0)
        self.assertEqual(n["summary"]["strict_passed"], 0)
        for run in n["runs"]:
            g = run["grade"]
            for key in ("parsed", "all_codes", "depths_ok", "checksums_ok", "sum_ok", "sorted_codes_ok", "ordered_by_depth"):
                self.assertTrue(g[key], key)
            self.assertFalse(g["xor_ok"])
            self.assertEqual(run["finish_reason"], "stop")
            self.assertTrue(run["exact_token_hit"])
            self.assertIn("reasoning_effort=low", n["summary"]["note"])
        self.assertEqual([round(r["timings"]["decode_tps"], 1) for r in n["runs"]], [116.9, 79.2, 74.9])
        self.assertEqual([r["timings"]["draft_accept_pct"] for r in n["runs"]], [36.4, 29.9, 31.6])
        self.assertEqual([r["vram"]["min_free_mib"] for r in n["runs"]], [2443.0, 2281.0, 278.0])
        self.assertEqual([r["vram"]["max_power_w"] for r in n["runs"]], [262.77, 262.74, 262.84])

        rej = load_json("results/v044_rejected_experiments_summary.json")
        self.assertIn("Native Windows 11", rej["hardware"])
        self.assertIn("RTX 3090", rej["hardware"])
        exps = {e["id"]: e for e in rej["experiments"]}
        self.assertEqual(set(exps.keys()), {
            "W16_DBUF", "backend_sampling", "CAUSAL_CLAMP", "u4_mul_mat_s8_sliced",
            "LLAMA_Q4U_0_stock_mmq", "GLIMMER_U4_S8_2_at_N32", "HOIST_Q",
        })
        w = exps["W16_DBUF"]
        self.assertEqual(w["resource_usage_sm86"]["smallops_attn_q8blk_w16_maskfree<true,true,true>"]["STACK"], 24)
        self.assertAlmostEqual(w["measurements"]["505k"]["dbuf0_vs_dbuf1_pct"], 4.69, places=2)
        self.assertIn("-4.7%", w["measurements"]["505k"]["summary"])
        bs = exps["backend_sampling"]
        self.assertAlmostEqual(bs["measurements"]["N32_delta_pct"], -10.0, places=1)
        self.assertAlmostEqual(bs["measurements"]["N32_overlap_tps_base"], 969.2, places=1)
        self.assertAlmostEqual(bs["measurements"]["N32_overlap_tps_with_bs"], 872.1, places=1)
        clamp = exps["CAUSAL_CLAMP"]
        self.assertEqual(clamp["resource_usage_sm86"]["smallops_attn_q8blk_w16_maskfree<1,1,0>"]["STACK"], 8)
        self.assertAlmostEqual(clamp["measurements"]["131k_delta_pct"], -1.8, places=1)
        self.assertAlmostEqual(clamp["measurements"]["131k_clamp1_prefill_tps"], 999.0, places=1)
        self.assertAlmostEqual(clamp["measurements"]["131k_clamp0_prefill_tps"], 1017.2, places=1)
        self.assertIn("LLAMA_ARG_BATCH=1536", clamp["reason"])
        sliced = exps["u4_mul_mat_s8_sliced"]
        self.assertIn("BK=64", sliced["configuration"])
        self.assertIn("4-barrier", sliced["configuration"])
        self.assertAlmostEqual(sliced["measurements"]["32k_delta_pct"], -22.2, places=1)
        self.assertAlmostEqual(sliced["measurements"]["505k_delta_pct"], -19.3, places=1)
        self.assertAlmostEqual(sliced["measurements"]["262k_n64_delta_pct"], -11.6, places=1)
        self.assertAlmostEqual(sliced["measurements"]["524k_n128_delta_pct"], -17.7, places=1)
        self.assertAlmostEqual(sliced["measurements"]["nsys_n64_262k_u4_total_ms"]["v044"], 46.60, places=2)
        self.assertAlmostEqual(sliced["measurements"]["nsys_n64_262k_u4_total_ms"]["v050b"], 55.52, places=2)
        mmq = exps["LLAMA_Q4U_0_stock_mmq"]
        self.assertAlmostEqual(mmq["measurements"]["prefill_32k_n1_greedy_tps"], 1230.202, places=3)
        self.assertIn("491-693", mmq["measurements"]["batched_range_tps"])
        s8 = exps["GLIMMER_U4_S8_2_at_N32"]
        self.assertAlmostEqual(s8["measurements"]["S8_2_n32_delta_vs_P3_pct"], -34.0, places=1)
        self.assertAlmostEqual(s8["measurements"]["S8_2_n32_overlap_tps"], 624.5, places=1)
        self.assertAlmostEqual(s8["measurements"]["P3_n32_overlap_tps"], 946.0, places=1)
        self.assertIn("ncol=32", s8["reason"])
        hoist = exps["HOIST_Q"]
        self.assertAlmostEqual(hoist["measurements"]["cold_delta_pct"], -11.4, places=1)
        self.assertAlmostEqual(hoist["measurements"]["cached_delta_pct"], -7.2, places=1)
        self.assertEqual(hoist["resource_usage_sm86"]["hoist1_stack_bytes_range"], [112, 176])

    def test_v044_520k_agentic_summary(self):
        s = load_json("results/v044_rtx3090_520k_agentic_summary.json")
        self.assertEqual(s["schema"], "glimmer-turbo-win/v044-rtx3090-520k-agentic-summary/v1")
        self.assertEqual(s["hardware"], "RTX 3090 24 GB (sm_86, 262.50 W), Windows 11, native")
        self.assertEqual(
            s["config"],
            "1m (-c 1048576 -np 8 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0, DFlash tree16, "
            "draft-n-parallel=4, busy-max=2, CPU vision, Meta T=1.0)",
        )
        self.assertEqual(s["tokenized_prompt_tokens"], 520000)
        self.assertFalse(s["strict_pass"])
        self.assertIn("final_turn_stop=false", s["strict_pass_note"])
        run = s["run"]
        self.assertEqual(run["turns"], 5)
        self.assertEqual(run["sandbox_files"], 103)
        self.assertTrue(run["prompt_exact_token_hit"])
        self.assertEqual(run["token_delta"], 0)
        self.assertEqual(run["pre_fix_tests_exit"], 1)
        self.assertTrue(run["pre_fix_tests_failed_as_expected"])
        self.assertEqual(run["total_wall_s"], 770.303)
        self.assertEqual(run["vram_overall"], {"peak_used_mib": 23050.0, "min_free_mib": 1273.0})
        turns = s["turn_by_turn"]
        self.assertEqual([t["turn"] for t in turns], [0, 1, 2, 3, 4])
        self.assertEqual([t["finish_reason"] for t in turns], ["tool_calls"] * 5)
        self.assertEqual([t["wall_s"] for t in turns], [755.686, 2.07, 2.404, 2.167, 2.981])
        self.assertEqual([t["prompt_tokens"] for t in turns], [521183, 521538, 522079, 522425, 522853])
        self.assertEqual([t["new_tokens"] for t in turns], [521183, 354, 540, 345, 427])
        self.assertEqual([t["cached_tokens"] for t in turns], [0, 521184, 521539, 522080, 522426])
        self.assertEqual([t["cache_hit_ratio"] for t in turns], [0.0, 0.9993, 0.999, 0.9993, 0.9992])
        self.assertEqual([round(t["ttft_s"], 5) for t in turns], [753.28142, 1.21462, 1.39327, 1.22886, 1.25668])
        self.assertEqual([t["prefill_tps"] for t in turns], [691.884, 291.45, 387.579, 280.748, 339.783])
        self.assertEqual([t["completion_tokens"] for t in turns], [337, 72, 79, 71, 178])
        self.assertEqual([t["decode_tps"] for t in turns], [178.475, 194.684, 145.162, 183.053, 163.053])
        self.assertEqual([t["draft_accept_rate"] for t in turns], [0.5922, 0.6095, 0.4533, 0.6, 0.5233])
        self.assertEqual([t["tokens_per_step"] for t in turns], [9.629, 9.0, 7.182, 8.875, 8.476])
        self.assertEqual([t["min_free_mib"] for t in turns], [1540.0, 1489.0, 1508.0, 1273.0, 1476.0])
        tc = s["tool_calls"]
        self.assertEqual((tc["total"], tc["strict_json_valid"], tc["args_valid"]), (6, 6, 6))
        self.assertEqual(tc["hallucinated_paths"], [])
        self.assertEqual([c["name"] for c in tc["calls"]],
                         ["edit_file", "edit_file", "run_tests", "run_tests", "git_diff", "submit_answer"])
        self.assertEqual([c["ok"] for c in tc["calls"]], [True, True, False, True, True, True])
        self.assertTrue(all(c["args_json_valid"] for c in tc["calls"]))
        ut = s["final_independent_unittest"]
        self.assertEqual((ut["exit_code"], ut["tests_run"], ut["failures"], ut["errors"], ut["result"]),
                         (0, 9, 0, 0, "OK"))
        g = s["grading"]
        self.assertFalse(g["strict_pass"])
        self.assertEqual((g["gates_passed"], g["gates_total"]), (10, 11))
        self.assertEqual(len(g["gates"]), 11)
        self.assertEqual(g["gates"], {
            "all_tool_json_valid": True, "used_tools": True, "no_hallucinated_paths": True,
            "expected_files_changed": True, "no_unexpected_changes": True, "tests_pass_final": True,
            "submit_answer_present": True, "final_turn_stop": False, "visible_summary_nonempty": True,
            "summary_mentions_files": True, "summary_mentions_test_result": True,
        })
        self.assertEqual(g["final_finish_reason"], "tool_calls")
        self.assertEqual(s["zeros"], {"ggml_assert": 0, "ctx_dft_pos_max_minus1": 0})
        scan = s["server_log_scan"]
        for k in ("ggml_assert", "ctx_dft_pos_max_minus1", "invalid_seq_id_agnostic",
                  "failed_to_find_memory_slot", "failed_to_find_free_space",
                  "failed_to_process_speculative_batch", "did_not_run_on_every_prefill_ubatch",
                  "abort", "terminate_called", "crash"):
            self.assertEqual(scan[k], 0, k)
        self.assertEqual(scan["slot_tasks"], 5)
        self.assertEqual(len(scan["draft_acceptance_logged"]), 5)
        pc = s["portable_cpu_verification"]
        self.assertIn("-DGGML_NATIVE=OFF", pc["build"])
        db = pc["dumpbin_disasm_ggml_cpu_dll"]
        self.assertEqual((db["lines"], db["zmm"], db["k_mask_k0_k7"], db["ymm"], db["xmm"]),
                         (253074, 0, 0, 14044, 16781))
        self.assertTrue(db["zero_avx512_verified"])
        smoke = pc["zero_regression_smoke"]
        s32 = smoke["single_32k_stream"]
        self.assertEqual((s32["cold_prefill_tps"], s32["cold_decode_tps"], s32["cached_decode_tps"]),
                         (1628.761, 260.661, 324.823))
        self.assertEqual((s32["draft_n"], s32["draft_n_accepted"], s32["draft_accept_rate"]), (217, 112, 0.516))
        self.assertEqual(s32["min_free_mib"], 3352.0)
        self.assertEqual(s32["output_sha256"],
                         "fcb8ff8b052c7b0e7074f92fc51224427ab326e6e1f75fecd43bedccbc38cc52")
        self.assertEqual(s32["errors"], 0)
        self.assertTrue(s32["baseline_hash_match"])
        n64 = smoke["n64_pure_decode_262k"]
        self.assertEqual((n64["prefill_tps"], n64["overlap_decode_tps"], n64["window_decode_tps"]),
                         (1665.317, 1126.395, 759.56))
        self.assertEqual((n64["per_stream_tps_mean"], n64["tpot_ms_p50"], n64["min_free_mib"]),
                         (15.385, 63.539, 3447.0))
        self.assertEqual((n64["n_ok"], n64["n_errors"], n64["all_ok"]), (64, 0, True))
        self.assertEqual(smoke["server_log_scan"],
                         {"ggml_assert": 0, "ctx_dft_pos_max_minus1": 0, "all_other_patterns": 0})


if __name__ == "__main__":
    unittest.main()
