import hashlib
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED = {
    "patches/glimmer-turbo.patch": "8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43",
    "patches/glimmer-w8-attn.patch": "01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead",
    "patches/glimmer-v030-longctx.patch": "c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35",
    "patches/glimmer-nothink-parser.patch": "512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0",
}
EXPECTED_RELEASE = {
    "release": "v0.3.1",
    "asset": "glimmer-turbo-win-cu131-sm86.zip",
    "local_file": "glimmer-turbo-win-cu131-sm86-v0.3.1.zip",
    "bytes": 64243228,
    "sha256": "7f4f86617cc8c6dbd5b02d9d3049e3e6c132ae8c05dac1a4bb874fdc0613248c",
}


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


class RepoTests(unittest.TestCase):
    def test_patches(self):
        for rel, sha in EXPECTED.items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), sha, rel)

    def test_results_json(self):
        for p in sorted((ROOT / "results").glob("*.json")):
            with self.subTest(file=p.name):
                json.loads(p.read_text(encoding="utf-8"))

    def test_manifest_files(self):
        m = load_json("results/MANIFEST.json")
        self.assertEqual(m["release"], EXPECTED_RELEASE["release"])
        self.assertEqual(m["binaries_release_asset"], EXPECTED_RELEASE["asset"])
        self.assertEqual(m["binary_asset_sha256"], EXPECTED_RELEASE["sha256"])
        self.assertEqual(m["binary_asset_bytes"], EXPECTED_RELEASE["bytes"])
        self.assertEqual(set(m["binaries"].keys()), {
            "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll", "ggml.dll",
            "llama-common.dll", "llama-server-impl.dll", "llama-server.exe",
            "llama.dll", "mtmd.dll",
        })
        self.assertEqual(m["binaries"]["ggml-cuda.dll"]["sha256"],
                         "f57e4a6407dbfb0b82bf5fa9695227849319d98f7698e3debec617d6ac059a71")
        self.assertEqual(m["binaries"]["llama-common.dll"]["sha256"],
                         "de62e6634bba2e94618032fc95d3b28ac267be24695cafaaff14e51f35aad125")
        self.assertEqual(m["binaries"]["llama-server.exe"]["sha256"],
                         "e21166dc88fefa2d74de6d24b1f70d2697b20b5bab1d4f97a41bb4682632d82a")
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
                    "glimmer_v030_512k_1m.json"):
            self.assertIn(new, entry_by_file)

    def test_manifest_and_build_patches(self):
        m = load_json("results/MANIFEST.json")
        actual = {p.name for p in (ROOT / "patches").iterdir() if p.is_file()}
        self.assertEqual(set(m["patches"].keys()), actual)
        details = {d["file"]: d for d in m["patch_details"]}
        self.assertEqual(set(details.keys()), actual)
        s = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
        for rel, sha in EXPECTED.items():
            name = rel.split("/")[-1]
            self.assertEqual(m["patches"][name], sha)
            self.assertEqual(details[name]["sha256"], sha)
            data = (ROOT / rel).read_bytes()
            self.assertEqual(details[name]["bytes"], len(data))
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            self.assertIn(sha, s)
        self.assertIn("smallops.cu'         = '713725b95c0b14e78479f719b0d36663db4217e4a253142d28a34ae239204204'", s)
        self.assertIn("cache-type-k-swa", s)
        self.assertIn("glimmer-v030-longctx.patch", s)
        self.assertIn("glimmer-nothink-parser.patch", s)
        self.assertLess(s.index("glimmer-v030-longctx.patch"), s.index("glimmer-nothink-parser.patch"))

    def test_no_think_template_and_parser_patch(self):
        template = (ROOT / "config/glimmer-compat.jinja").read_text(encoding="utf-8")
        self.assertNotIn("enable_thinking | default(true, true)", template)
        self.assertIn(
            "{%- set enable_thinking = enable_thinking if enable_thinking is defined and enable_thinking is not none else true -%}",
            template,
        )
        patch_path = ROOT / "patches/glimmer-nothink-parser.patch"
        self.assertTrue(patch_path.exists())
        patch = patch_path.read_text(encoding="utf-8")
        for rel in ("common/parsers/muse-glimmer.cpp", "common/parsers/muse-spark.cpp"):
            self.assertIn(f"diff --git a/{rel} b/{rel}", patch)
        self.assertEqual(patch.count("+    static const std::string no_think_gen ="), 2)
        self.assertEqual(patch.count("+        data.generation_prompt = no_think_gen;"), 2)
        m = load_json("results/MANIFEST.json")
        self.assertIn("glimmer-nothink-parser.patch", m["patches"])
        self.assertIn("glimmer-nothink-parser.patch", {d["file"] for d in m["patch_details"]})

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

    def test_proof_script_present_and_sanitized(self):
        p = ROOT / "proofs/verify_kernel_proofs.py"
        s = p.read_text(encoding="utf-8")
        self.assertIn("1a shift-accumulate mma_s8", s)
        self.assertIn("1b Q4_1 asymmetric dot identity", s)
        self.assertIn("1c Q4_1 block format", s)
        for bad in ("C:" + "\\Users", "D:" + "\\LLM", "Ap" + "ath", "cas" + "tor", "Cas" + "tor"):
            self.assertNotIn(bad, s)


    def test_start_modes(self):
        s = (ROOT / "scripts/start.ps1").read_text(encoding="utf-8")
        self.assertIn("ValidateSet('512k', '1m', '1m-q8k')", s)
        self.assertIn("[string]$Mode = '512k'", s)
        self.assertIn("'512k'   { $ctk = 'q8_0'; $ctv = 'q8_0'; $ctks = 'q8_0'; $ctvs = 'q8_0'; $defaultTreeN = '32' }", s)
        self.assertIn("'1m'     { $ctk = 'q4_1'; $ctv = 'q4_1'; $ctks = 'q8_0'; $ctvs = 'q8_0'; $defaultTreeN = '16' }", s)
        self.assertIn("'1m-q8k' { $ctk = 'q8_0'; $ctv = 'q4_1'; $ctks = 'q8_0'; $ctvs = 'q8_0'; $defaultTreeN = '16' }", s)
        self.assertIn("if ($Ctx -le 0) { $Ctx = if ($Mode -eq '512k') { 524288 } else { 1048576 } }", s)
        self.assertIn("GLIMMER_Q8_ATTN", s)
        self.assertIn("GLIMMER_MASK_FREE", s)
        self.assertIn("'-ctks', $ctks, '-ctvs', $ctvs", s)
        self.assertIn("[string]$CurrentDate = ''", s)
        # through the environment: Windows PowerShell 5.1 strips the JSON's inner quotes from native arguments
        self.assertIn("$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = $templateKwargs", s)
        self.assertNotIn("'--chat-template-kwargs', $templateKwargs", s)
        self.assertIn("current_date = $CurrentDate", s)

    def test_start_gpu_and_lora(self):
        s = (ROOT / "scripts/start.ps1").read_text(encoding="utf-8")
        self.assertIn("[string]$Gpu = ''", s)
        self.assertIn("$smiArgs += \"--id=$visibleGpu\"", s)
        self.assertIn("$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'", s)
        self.assertIn("[string]$Lora = ''", s)
        self.assertIn("'--lora-scaled', ((Split-Path -Leaf $Lora) + ':' + $scale)", s)
        self.assertIn("Push-Location (Split-Path -Parent $Lora)", s)

    def test_build_not_native(self):
        s = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
        self.assertIn("-DGGML_NATIVE=OFF", s)

    def test_docs_no_stale_strings_and_v030_values(self):
        docs = {name: (ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "RESULTS.md")}
        for name, text in docs.items():
            for bad in ("18/20 = 90.0% strict", "vendor reference 90.91%", "~56.0 vs ~56.5"):
                self.assertNotIn(bad, text, f"{name}: stale string {bad!r}")
        readme = docs["README.md"]
        results = docs["RESULTS.md"]
        for token in (
            "83/100", "83/88", "94.3%", "56.92", "60.79", "-6.37%",
            "686.4", "223.5", "54.40", "52.88", "657.2",
            "468.5", "58.0", "72.16", "856,289", "3,401", "2,005",
            "1,021.7", "510.2", "9/10", "262.5 W",
            EXPECTED["patches/glimmer-v030-longctx.patch"],
            EXPECTED_RELEASE["sha256"],
        ):
            self.assertIn(token, readme, f"README missing v0.3.0 fact {token!r}")
        for token in (
            "83/100", "83/88", "94.32%", "56.92 ms new against 60.79 ms old (-6.37%)",
            "686.45", "223.50", "54.40 ms", "52.88 ms", "657.22",
            "468.47", "57.96", "72.16 ms", "856,289", "3,401", "2,005", "1,021.7",
            "9/10", "8/10", "262.50 W",
            EXPECTED["patches/glimmer-v030-longctx.patch"],
            EXPECTED_RELEASE["sha256"],
        ):
            self.assertIn(token, results, f"RESULTS missing v0.3.0 fact {token!r}")

    def test_public_files_no_forbidden_strings(self):
        path_pat = r"C:" + r"\\Users|D:" + r"\\LLM"
        proxy_name_pat = "(?i)" + "cas" + "tor"
        extra_path_pat = "Ap" + "ath(?!etic)"
        internal_peer_pat = r"(?i)\bpeer\s*[a-z0-9]|peerc\b"
        token_pat = "gh" + "o_[A-Za-z0-9]{10,}|github_" + "pat_[A-Za-z0-9_]{10,}|sk-" + "[A-Za-z0-9]{20,}"
        files = [ROOT / "README.md", ROOT / "RESULTS.md", ROOT / "proofs/verify_kernel_proofs.py"]
        files += sorted((ROOT / "results").glob("*.json"))
        files += sorted((ROOT / "patches").glob("*.patch"))
        files += sorted((ROOT / "scripts").glob("*.ps1"))
        for p in files:
            text = p.read_text(encoding="utf-8", errors="replace")
            self.assertNotRegex(text, path_pat, str(p))
            self.assertNotRegex(text, proxy_name_pat, str(p))
            self.assertNotRegex(text, extra_path_pat, str(p))
            self.assertNotRegex(text, internal_peer_pat, str(p))
            self.assertNotRegex(text, token_pat, str(p))


def letter_counts_ok(outcomes):
    # all 80 dataset indices 20..99 appear exactly once
    return sorted(o["dataset_index"] for o in outcomes) == list(range(20, 100))


if __name__ == "__main__":
    unittest.main()
