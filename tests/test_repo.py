import hashlib
import json
import pathlib
import py_compile
import re
import shutil
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED = {
    "patches/glimmer-turbo.patch": "8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43",
    "patches/glimmer-w8-attn.patch": "01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead",
    "patches/glimmer-v030-longctx.patch": "c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35",
    "patches/glimmer-nothink-parser.patch": "512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0",
    "patches/glimmer-v040-1m-concurrency-sm86.patch": "e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33",
    "patches/glimmer-v041-compact-mask-guards.patch": "14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d",
    "patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch": "5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd",
    "patches/glimmer-v070-zero-fallback.patch": "f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908",
    "patches/glimmer-v070-srpf-sched.patch": "ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2",
    "patches/glimmer-v073-swa-donor-guard.patch": "acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67",
}
EXPECTED_RELEASE = {
    "release": "v0.7.3",
    "asset": "glimmer-turbo-win-cu131-sm86.zip",
    "local_file": "glimmer-turbo-win-cu131-sm86-v0.7.3.zip",
    "bytes": 65564224,
    "sha256": "239d55ed2c4648f27624c3715763d8a093a730de341c348483a43389531c7101",
}
EXPECTED_BINARIES = {
    "ggml-base.dll": (748544, "c175a0757f7dc7a671d11102d89bf54e2d3b6dae5c3e06793675bfc3a00923f5"),
    "ggml-cpu.dll": (1147392, "56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5"),
    "ggml-cuda.dll": (72109568, "3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c"),
    "ggml.dll": (61440, "344920d3fefdaee511f837b0bf8a713739fc600088f983a67d4faf918e65016e"),
    "llama-common.dll": (9988096, "1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c"),
    "llama-perplexity-impl.dll": (346112, "8cb973565cfcaab4a8ea4690bb590c6794b61139315ff73acd9a368c4927fa35"),
    "llama-perplexity.exe": (11264, "2c64c41185c711dccf1151809a3ed2929a39fa36f0cfbc93878f4351be3c22ed"),
    "llama-server-impl.dll": (7809536, "bb15a6f309e051d4722bd32aa1167eeef00196a7c174d8f619198e4003b9d3a2"),
    "llama-server.exe": (11264, "02d6736ed5a6aaa2faa7775ef8b35a5132b65ba6e269a494deb85e61a2448de7"),
    "llama.dll": (3909120, "2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96"),
    "mtmd.dll": (4340224, "c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96"),
}


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


class RepoTests(unittest.TestCase):
    def test_patches(self):
        for rel, sha in EXPECTED.items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), sha, rel)

    def test_linux_scripts(self):
        for rel in ("scripts/build.sh", "scripts/download_models.sh", "scripts/start.sh"):
            data = (ROOT / rel).read_bytes()
            self.assertNotIn(b"\r", data, rel)
            self.assertTrue(data.startswith(b"#!/usr/bin/env bash\n"), rel)
            self.assertIn(b"set -euo pipefail", data, rel)
        build = (ROOT / "scripts/build.sh").read_text(encoding="utf-8")
        positions = []
        for rel, sha in EXPECTED.items():
            name = rel.split("/")[-1]
            self.assertIn(name, build)
            self.assertIn(sha, build)
            positions.append(build.index(name))
        self.assertEqual(positions, sorted(positions))
        self.assertIn("e922afc6eaafefa3aafe1ef5a806643171b46841", build)
        self.assertIn("f49fc1fd6fb450aa0e2bb1cfdf26530606913c2cd7f6228a3816d499f228ea89", build)
        self.assertIn("glimmer-prefill-w8a8.cu:ee67ce8c9d70077e0032a1839572b1dfb1578e68b24b07ce34b7e0a2a448e451", build)
        self.assertIn("hidraft.cu:22bef9623c7ea6ab7cf0846be0c652ae7dac67915776dbd7be8847964d0597a8", build)
        start = (ROOT / "scripts/start.sh").read_text(encoding="utf-8")
        for mode in ("1m", "2m", "512k", "batch64", "batch128", "1m-q8k"):
            self.assertIn(f"{mode})", start, mode)
        for flag in ("--mmproj-vram-swap", "--no-mmproj-offload", "--cache-type-k-swa",
                     "--prefill-batch-size", "--spec-draft-n-parallel", "--spec-busy-max",
                     "--temp", "--top-p", "--top-k", "--min-p", "--lora-scaled",
                     "--model", "--draft", "--mmproj", "--ot",
                     "TARGET_MODEL", "DRAFT_MODEL", "MMPROJ_MODEL", "token_embd.weight=CPU",
                     "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"):
            self.assertIn(flag, start, flag)
        for token in ("Canonical 3-profile alignment", "Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
                      "ISTA GSQ-RCO IQ3_XXS", "Unbound INT4-Q4_K", "Spellbreak F16 LoRA",
                      "preset_hidraft_mb=1024", "preset_pinned_cache_mb=1024",
                      "preset_cache_ram=2048", "preset_img_max_tokens=1024",
                      "GLIMMER_HIDRAFT_HOST_MB:=0"):
            self.assertIn(token, start, token)
        download = (ROOT / "scripts/download_models.sh").read_text(encoding="utf-8")
        for name in ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                     "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                     "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"):
            self.assertIn(name, download)
        for sha in ("ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
                    "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
                    "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"):
            self.assertIn(sha, download)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("### Option 3 - Linux (experimental)", readme)
        self.assertIn("https://github.com/NevermindNilas/glimmer-turbo", readme)
        self.assertIn("https://github.com/skyline624/glimmer", readme)
        bash = shutil.which("bash")
        if bash:
            r = subprocess.run([bash, "-n", "scripts/build.sh", "scripts/download_models.sh",
                                "scripts/start.sh"], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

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
        self.assertIn("smallops.cu'             = '8ec42e881b937634655bb0a3d425fdf96b037a112ab052f718efc85d8681b1ae'", s)
        self.assertIn("smallops-fattn.cuh'      = 'dee3f84edc39d33869156f52e44ccd3591124e4219f0a5504d7f2f9d05fc9e52'", s)
        self.assertIn("u4.cu'                   = 'bf5901ea81f9b63ad5b630e6b4235795afd465a7d7ae5cac5ba7df04430b5a1f'", s)
        self.assertIn("glimmer-prefill-w8a8.cu' = 'ee67ce8c9d70077e0032a1839572b1dfb1578e68b24b07ce34b7e0a2a448e451'", s)
        self.assertIn("hidraft.cu'              = '22bef9623c7ea6ab7cf0846be0c652ae7dac67915776dbd7be8847964d0597a8'", s)
        self.assertIn("cache-type-k-swa", s)
        self.assertIn("glimmer-v030-longctx.patch", s)
        self.assertIn("glimmer-nothink-parser.patch", s)
        self.assertIn("glimmer-v040-1m-concurrency-sm86.patch", s)
        self.assertIn("glimmer-v041-compact-mask-guards.patch", s)
        self.assertIn("glimmer-v060-w8a8-hidraft-maskfree-swarm.patch", s)
        self.assertIn("glimmer-v070-zero-fallback.patch", s)
        self.assertIn("glimmer-v070-srpf-sched.patch", s)
        self.assertLess(s.index("glimmer-v030-longctx.patch"), s.index("glimmer-nothink-parser.patch"))
        self.assertLess(s.index("glimmer-nothink-parser.patch"), s.index("glimmer-v040-1m-concurrency-sm86.patch"))
        self.assertLess(s.index("glimmer-v040-1m-concurrency-sm86.patch"), s.index("glimmer-v041-compact-mask-guards.patch"))
        self.assertLess(s.index("glimmer-v041-compact-mask-guards.patch"), s.index("glimmer-v060-w8a8-hidraft-maskfree-swarm.patch"))
        self.assertLess(s.index("glimmer-v060-w8a8-hidraft-maskfree-swarm.patch"), s.index("glimmer-v070-zero-fallback.patch"))
        self.assertLess(s.index("glimmer-v070-zero-fallback.patch"), s.index("glimmer-v070-srpf-sched.patch"))
        self.assertIn(EXPECTED["patches/glimmer-v040-1m-concurrency-sm86.patch"], s)
        self.assertIn(EXPECTED["patches/glimmer-v041-compact-mask-guards.patch"], s)
        self.assertIn(EXPECTED["patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch"], s)
        self.assertIn(EXPECTED["patches/glimmer-v070-zero-fallback.patch"], s)
        self.assertIn(EXPECTED["patches/glimmer-v070-srpf-sched.patch"], s)
        for marker in (r"common\spec-ze.h", r"common\spec-dfork-pmi.h", r"common\spec-suffix-v5.h",
                       r"ggml\src\ggml-cuda\hidraft.cu", "prefill-batch-size", "mmproj-vram-swap",
                       "GLIMMER_W8A8_FUSE_DOWN", "smallops_attn_q8blk_s1_cascade_shared",
                       "GLIMMER_TREE_MASK_FREE", r"ggml_nrows\(x\) <= 128", "GLIMMER_PINNED_CACHE_MB"):
            self.assertIn(marker, s, marker)
        self.assertIn("common\\parsers\\muse.cpp", s)
        self.assertIn("max_rows = 256", s)
        self.assertIn("ggml_backend_buffer_is_host", s)

    def test_v060_patch_scope(self):
        p = ROOT / "patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch"
        data = p.read_bytes()
        self.assertNotIn(b"\r", data)
        patch = data.decode("utf-8")
        self.assertEqual(patch.count("diff --git "), 66)
        self.assertEqual(patch.count("new file mode 100644"), 12)
        for new in ("common/spec-dfork-pmi.h", "common/spec-suffix-v5.h", "common/spec-ze.h",
                    "ggml/include/ggml-hidraft.h", "ggml/src/ggml-cuda/glimmer-prefill-w8a8.cu",
                    "ggml/src/ggml-cuda/hidraft.cu", "ggml/src/ggml-cuda/hidraft.cuh",
                    "src/llama-hidraft-state.h", "src/llama-hidraft.cpp", "src/llama-hidraft.h",
                    "tests/test-q4u-w8a8.cpp", "tests/test-spec-suffix-v5.cpp"):
            self.assertIn(f"+++ b/{new}", patch)
        for marker in ("--prefill-batch-size", "--mmproj-vram-swap",
                       "GLIMMER_PINNED_CACHE_MB", "GLIMMER_HIDRAFT_HOST_MB",
                       "GLIMMER_TREE_MASK_FREE", "GLIMMER_W8A8_FUSE_DOWN",
                       "common_ze_exp_race_draw", "common_pmi_rescore_row",
                       "common_suffix_drafter_v5", "common_spec_budget_for_batch",
                       "smallops_attn_q8blk_s1_cascade_shared", "ggml_nrows(x) <= 128"):
            self.assertIn(marker, patch)
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(),
                                 "trailing whitespace in added patch line")

    def test_v070_srpf_sched_patch_scope(self):
        p = ROOT / "patches/glimmer-v070-srpf-sched.patch"
        data = p.read_bytes()
        self.assertNotIn(b"\r", data)
        patch = data.decode("utf-8")
        self.assertIn("diff --git a/tools/server/server-context.cpp b/tools/server/server-context.cpp", patch)
        self.assertIn("prompt_skips", patch)
        self.assertIn("prompt_order", patch)
        self.assertIn("has_prompt_work", patch)
        self.assertIn("prompt_skips /= 2", patch)
        self.assertIn("is_donor_id", patch)
        self.assertIn("prompt_sort_item", patch)
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(),
                                 "trailing whitespace in added patch line")
        for bad in ("C:" + "\\Users", "D:" + "\\LLM", "D:" + "/LLM",
                    "v044_harness", "test_hmma", "180" + "50"):
            self.assertNotIn(bad, patch)
        self.assertNotRegex(patch, "Ap" + "ath(?!etic)")
        self.assertNotRegex(patch, "(?i)" + "cas" + "tor")

    def test_v070_zero_fallback_patch_scope(self):
        p = ROOT / "patches/glimmer-v070-zero-fallback.patch"
        data = p.read_bytes()
        self.assertNotIn(b"\r", data)
        patch = data.decode("utf-8")
        self.assertIn("diff --git a/common/arg.cpp b/common/arg.cpp", patch)
        self.assertIn("diff --git a/tools/mtmd/mtmd.cpp b/tools/mtmd/mtmd.cpp", patch)
        self.assertIn("diff --git a/tools/server/server-context.cpp b/tools/server/server-context.cpp", patch)
        self.assertIn("GGML_BACKEND_DEVICE_TYPE_CPU", patch)
        self.assertIn("--no-mmproj-offload", patch)
        self.assertIn("-    bool cpu_fallback = false;", patch)
        self.assertIn("-    void enable_cpu_fallback() {", patch)
        self.assertIn("-            ctx->enable_cpu_fallback();", patch)
        self.assertNotRegex(patch, r"(?m)^\+.*enable_cpu_fallback")
        self.assertNotRegex(patch, r"(?m)^\+.*\bcpu_fallback\b")
        self.assertIn("LOG_ERR", patch)
        self.assertIn("throw std::runtime_error", patch)
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(),
                                 "trailing whitespace in added patch line")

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

    def test_v050_python_assets_compile(self):
        for rel in ("bench/fast_roi_bench.py", "tests/test_fast_roi_bench.py",
                    "scripts/build_glimmer_pmi.py", "proofs/verify_cascade_lse.py",
                    "proofs/verify_q4u_wht256.py", "proofs/verify_u4_p2_p1.py",
                    "proofs/verify_ze_suffix.py"):
            with self.subTest(file=rel):
                py_compile.compile(str(ROOT / rel), doraise=True)

    def test_v050_cpu_proofs_run(self):
        cases = [
            ("proofs/verify_cascade_lse.py", [],
             ("PASS: cascade shared+private base-2 LSE merge", "max_abs_diff=")),
            ("proofs/verify_q4u_wht256.py", [],
             ("=== glimmer-prefill-w8a8 Q4_U proof script ===", "ALL CHECKS PASSED")),
            ("proofs/verify_u4_p2_p1.py", [],
             ("=== u4 P=2 / P=1 W4A4 accuracy & packing proof", "DONE")),
            ("proofs/verify_ze_suffix.py", [],
             ("=== ZE EXACTNESS ===", "=== SUFFIXDRAFTERV5 ===", "ALL TESTS PASSED")),
            ("scripts/build_glimmer_pmi.py", ["--self-test"],
             ("PASS GPMI v1 round-trip", "PASS MacKay-Peto PMI",
              "PASS Eq. 4 rescoring", "PASS ZE losslessness",
              "[self-test] ALL CHECKS PASSED")),
        ]
        for rel, args, markers in cases:
            with self.subTest(file=rel):
                r = subprocess.run([sys.executable, str(ROOT / rel), *args],
                                   cwd=str(ROOT), capture_output=True, text=True,
                                   timeout=180)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                for marker in markers:
                    self.assertIn(marker, r.stdout)

    def test_fast_roi_bench_selftest(self):
        r = subprocess.run([sys.executable, str(ROOT / "tests/test_fast_roi_bench.py")],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertIn("ALL_TESTS_PASSED", r.stdout)
        # The adapted test routes all JSON/PNG output to a TemporaryDirectory.
        self.assertEqual(sorted(p.name for p in (ROOT / "tests").glob("unit_*")), [])
        self.assertEqual(sorted(p.name for p in (ROOT / "tests").glob("test_compare_*")), [])
        src = (ROOT / "tests/test_fast_roi_bench.py").read_text(encoding="utf-8")
        self.assertIn('ROOT = Path(__file__).resolve().parents[1]', src)
        self.assertIn('BENCH = ROOT / "bench"', src)
        self.assertIn('SCRIPT = BENCH / "fast_roi_bench.py"', src)
        self.assertIn("tempfile.TemporaryDirectory", src)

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
        self.assertIn("Q4_U -> s8 nibble sign-extension", s)
        self.assertIn("2b S1 packed (seq_id << 23) | pos", s)
        self.assertIn("2c topk.max_rows 32 -> 256", s)
        self.assertIn("2d 24 GB RTX 3090 VRAM bounds", s)
        self.assertIn("0x08080808", s)
        self.assertIn("284.0", s)
        self.assertIn("189.3", s)
        self.assertIn("312", s)
        self.assertIn("8_388_608", s)
        self.assertIn("51_724_288", s)
        self.assertIn("65_792", s)
        for bad in ("C:" + "\\Users", "D:" + "\\LLM", "Ap" + "ath", "cas" + "tor", "Cas" + "tor", "180" + "50"):
            self.assertNotIn(bad, s)

    def test_v040_proofs_run(self):
        script = ROOT / "proofs/verify_kernel_proofs.py"
        r = subprocess.run([sys.executable, str(script)], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        for marker in ("=== 2a Q4_U", "=== 2b S1", "=== 2c topk", "=== 2d 24 GB", "ALL CHECKS PASSED"):
            self.assertIn(marker, r.stdout)

    def test_v040_patch_scope(self):
        p = ROOT / "patches/glimmer-v040-1m-concurrency-sm86.patch"
        patch = p.read_text(encoding="utf-8")
        self.assertIn("max_rows = 256", patch)
        self.assertIn("op_params[6]", patch)
        self.assertIn("spec-busy-max", patch)
        self.assertIn("--spec-draft-n-parallel", patch)
        self.assertIn("u4_mul_mat_s8", patch)
        self.assertIn("smallops_attn_q8blk_s1_maskfree", patch)
        self.assertIn("GLIMMER_S1_ATTN", patch)
        self.assertIn("GLIMMER_U4_S8", patch)
        self.assertIn("no_think_gen", patch)
        self.assertIn("rename from common/parsers/muse-glimmer.cpp", patch)
        self.assertIn("rename to common/parsers/muse.cpp", patch)
        self.assertIn("deleted file mode", patch)
        self.assertIn("--- a/common/parsers/muse-spark.cpp", patch)
        paths = set()
        for line in patch.splitlines():
            if line.startswith("diff --git "):
                parts = line.split()
                for x in parts[2:4]:
                    self.assertTrue(x.startswith(("a/", "b/")), line)
                    paths.add(x[2:])
        expected_paths = {
            "common/arg.cpp", "common/chat.cpp", "common/common.cpp", "common/common.h",
            "common/parsers/muse-glimmer.cpp", "common/parsers/muse.cpp", "common/parsers/muse-spark.cpp",
            "common/parsers/parsers.h", "common/parsers/sources.cmake", "common/speculative.cpp",
            "common/speculative.h", "ggml/src/ggml-cuda/smallops-fattn.cuh", "ggml/src/ggml-cuda/smallops.cu",
            "ggml/src/ggml-cuda/u4-kernels.cuh", "ggml/src/ggml-cuda/u4.cu", "src/llama-context.cpp",
            "src/llama-context.h", "src/llama-graph.cpp", "src/llama-kv-cache.cpp", "src/llama-kv-cells.h",
            "tools/server/server-context.cpp", "tools/server/server-slot-sched.cpp",
        }
        self.assertEqual(paths, expected_paths)
        for bad in ("v044_harness", "test_hmma", "scratch", ".exe", "C:" + "\\Users", "D:" + "\\LLM",
                    "Ap" + "ath", "use" + "castor", "180" + "50"):
            self.assertNotIn(bad, patch)
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(), "trailing whitespace in added patch line")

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

    def test_v040_public_sanitized(self):
        port_pat = "180" + "50"
        use_pat = "use" + "castor"
        apath_pat = "Ap" + "ath(?!etic)"
        files = [ROOT / "README.md", ROOT / "RESULTS.md", ROOT / "proofs/verify_kernel_proofs.py",
                 ROOT / "tests/test_repo.py"]
        files += sorted((ROOT / "results").glob("*.json"))
        files += sorted((ROOT / "patches").glob("*.patch"))
        files += sorted((ROOT / "scripts").glob("*.ps1"))
        for p in files:
            text = p.read_text(encoding="utf-8", errors="replace")
            self.assertNotRegex(text, port_pat, str(p))
            if p == ROOT / "README.md":
                allowed = text
                allowed = allowed.replace("https://github.com/" + "use" + "castor/" + "castor", "")
                allowed = allowed.replace("https://use" + "castor.dev", "")
                allowed = allowed.replace("use" + "castor.dev", "")
                allowed = allowed.replace("Cas" + "tor", "")
                self.assertNotRegex(allowed, use_pat, str(p))
            else:
                self.assertNotRegex(text, use_pat, str(p))
            self.assertNotRegex(text, apath_pat, str(p))
            for bad in ("C:" + "\\Users", "D:" + "\\LLM", "D:" + "\\use" + "castor",
                        "C:" + "/Users", "D:" + "/LLM", "D:" + "/use" + "castor"):
                self.assertNotIn(bad, text, str(p))
        for name in ("colab_f16_kld_summary.json", "colab_gpqa100_ab_summary.json",
                     "v044_rtx3090_concurrency_summary.json", "v044_rtx3090_prefill_decode_summary.json",
                     "v044_rtx3090_1m_needle_summary.json", "v044_rejected_experiments_summary.json",
                     "v044_rtx3090_520k_agentic_summary.json"):
            m = load_json("results/MANIFEST.json")
            self.assertIn(name, m["patches"] if name.endswith(".patch") else {e["file"] for e in m["results"]})


    def test_start_modes(self):
        s = (ROOT / "scripts/start.ps1").read_text(encoding="utf-8")
        self.assertIn("ValidateSet('1m', '2m', '512k', 'batch64', 'batch128', '1m-q8k')", s)
        self.assertIn("[string]$Mode = '1m'", s)
        self.assertIn("[string]$ModelPath = ''", s)
        self.assertIn("[string]$DraftPath = ''", s)
        self.assertIn("[string]$MmprojPath = ''", s)
        self.assertIn("[string]$Ot = ''", s)
        self.assertIn("[int]$Port = 18020", s)
        self.assertIn("[int]$Np = 0", s)
        self.assertIn("[int]$DraftNp = -1", s)
        self.assertIn("[int]$SpecBusyMax = -1", s)
        self.assertIn("[switch]$Kvu", s)
        self.assertIn("Ctx = 1048576; Np = 8; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 8; Busy = 0; Ot = ''", s)
        self.assertIn("Ctx = 2097152; Np = 8; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q4_1'; Ctvs = 'q4_1'; Draft = $true; TreeN = '16'; DraftNp = 8; Busy = 0; Ot = 'token_embd.weight=CPU'", s)
        self.assertIn("HidraftMb = '1024'; PinnedCacheMb = '1024'; CacheRam = '2048'; ImgMaxTokens = '1024'; PrefillBatch = '1024'; W8a8BudgetMb = '256'", s)
        self.assertIn("Ctx = 524288; Np = 1; Kvu = $false; Ctk = 'q8_0'; Ctv = 'q8_0'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '32'; DraftNp = 0; Busy = 0", s)
        self.assertIn("Ctx = 262144; Np = 64; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 4; Busy = 2", s)
        self.assertIn("Ctx = 524288; Np = 128; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q4_1'; Ctvs = 'q4_1'; Draft = $false", s)
        self.assertIn("Draft = $false; TreeN = ''; DraftNp = 0; Busy = 0; Ot = ''; HidraftMb = '0'", s)
        self.assertIn("$defaultHidraft = if ($hasDraft) { [string]$preset.HidraftMb } else { '0' }", s)
        self.assertIn("'--cache-type-k-swa', $ctks, '--cache-type-v-swa', $ctvs", s)
        self.assertIn("'--spec-draft-n-parallel', \"$DraftNp\"", s)
        self.assertIn("'--spec-busy-max', \"$SpecBusyMax\"", s)
        self.assertIn("--no-mmproj-offload", s)
        self.assertIn("'--mmproj', $Mmproj, '--image-max-tokens', \"$($preset.ImgMaxTokens)\"", s)
        self.assertIn("'--cache-ram', \"$($preset.CacheRam)\"", s)
        self.assertIn("Canonical 3-profile alignment", s)
        self.assertIn("Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", s)
        self.assertIn("ISTA GSQ-RCO IQ3_XXS", s)
        self.assertIn("Unbound INT4-Q4_K", s)
        self.assertIn("Spellbreak F16 LoRA", s)
        self.assertIn("'--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.0'", s)
        self.assertIn("$env:GLIMMER_MASKFREE_SKIP = if ($env:GLIMMER_MASKFREE_SKIP) { $env:GLIMMER_MASKFREE_SKIP } else { 'auto' }", s)
        self.assertIn("$env:GLIMMER_U4_S8 = if ($env:GLIMMER_U4_S8) { $env:GLIMMER_U4_S8 } else { '1' }", s)
        self.assertIn("$env:GLIMMER_S1_ATTN = if ($env:GLIMMER_S1_ATTN) { $env:GLIMMER_S1_ATTN } else { '1' }", s)
        self.assertIn("$env:GLIMMER_W16_DBUF = if ($env:GLIMMER_W16_DBUF) { $env:GLIMMER_W16_DBUF } else { '0' }", s)
        self.assertIn("GLIMMER_Q8_ATTN", s)
        self.assertIn("GLIMMER_MASK_FREE", s)
        self.assertIn("[string]$CurrentDate = ''", s)
        # PR #2: through the environment (Windows PowerShell 5.1 strips the JSON's inner quotes from native arguments)
        self.assertIn("$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = $templateKwargs", s)
        self.assertNotIn("'--chat-template-kwargs', $templateKwargs", s)
        self.assertIn("current_date = $CurrentDate", s)
        # follow-up: save/restore the caller's prior value in finally
        self.assertIn("$hadTemplateKwargs = Test-Path Env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS", s)
        self.assertIn("$prevTemplateKwargs = $env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS", s)
        self.assertGreater(s.rindex("$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = $prevTemplateKwargs"),
                           s.rindex("} finally {"))
        self.assertGreater(s.rindex("Remove-Item Env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS -ErrorAction SilentlyContinue"),
                           s.rindex("} finally {"))
        # follow-up: batch128 has no drafter, so $Draft is required/resolved only when $hasDraft
        self.assertIn("if ($hasDraft) { $required += $Draft }", s)
        self.assertIn("$Exe, $Target, $Mmproj, $Template = @($Exe, $Target, $Mmproj, $Template)", s)
        self.assertIn("if ($hasDraft) { $Draft = (Resolve-Path -LiteralPath $Draft).Path }", s)
        self.assertNotIn("$Exe, $Target, $Draft, $Mmproj, $Template", s)

    def test_start_gpu_and_lora(self):
        s = (ROOT / "scripts/start.ps1").read_text(encoding="utf-8")
        # PR #2 multi-GPU / LoRA support
        self.assertIn("[string]$Gpu = ''", s)
        self.assertIn("if ($Gpu) { $env:CUDA_VISIBLE_DEVICES = $Gpu }", s)
        self.assertIn("$smiArgs += \"--id=$visibleGpu\"", s)
        self.assertIn("$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'", s)
        self.assertIn("[string]$Lora = ''", s)
        self.assertIn("[double]$LoraScale = 1.0", s)
        self.assertIn("'--lora-scaled', ((Split-Path -Leaf $Lora) + ':' + $scale)", s)
        self.assertIn("Push-Location (Split-Path -Parent $Lora)", s)
        self.assertIn("if ($Lora) { Pop-Location }", s)
        # follow-up guards: -1 / comma-list CUDA_VISIBLE_DEVICES, PathType Leaf, finite positive scale
        self.assertIn("Where-Object { $_ -and $_ -ne '-1' }", s)
        self.assertIn("if ($visibleTokens.Count -gt 1)", s)
        self.assertIn("if ($cudaVisible -and -not $visibleGpu)", s)
        self.assertIn("Test-Path -LiteralPath $Lora -PathType Leaf", s)
        self.assertIn("[double]::IsNaN($LoraScale)", s)
        self.assertIn("[double]::IsInfinity($LoraScale)", s)
        self.assertIn("$LoraScale -le 0", s)

    def test_build_not_native(self):
        s = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
        self.assertIn("-DGGML_NATIVE=OFF", s)
        for flag in ("-DGGML_AVX512=OFF", "-DGGML_AVX512_VBMI=OFF", "-DGGML_AVX512_VNNI=OFF",
                     "-DGGML_AVX512_BF16=OFF", "-DGGML_AVX_VNNI=OFF"):
            self.assertIn(flag, s)
        self.assertIn("glimmer-v040-1m-concurrency-sm86.patch", s)
        self.assertIn("common\\parsers\\muse.cpp", s)
        self.assertIn("max_rows = 256", s)

    def test_docs_no_stale_strings_and_v040_values(self):
        docs = {name: (ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "RESULTS.md")}
        for name, text in docs.items():
            for bad in ("18/20 = 90.0% strict", "vendor reference 90.91%", "~56.0 vs ~56.5",
                        "An earlier version of this README", "An earlier version of this file"):
                self.assertNotIn(bad, text, f"{name}: stale string {bad!r}")
        readme = docs["README.md"]
        results = docs["RESULTS.md"]
        for token in (
            "1,947.0", "1,487.0", "775.0", "537.7",
            "1,056.7", "358.5", "211.9", "85.6", "64.1",
            "407.5", "729.1", "1,069.0", "1,139.6", "30.9 ms",
            "92 / 100", "40 / 40", "39 / 40",
            "262.5 W",
            EXPECTED["patches/glimmer-v040-1m-concurrency-sm86.patch"],
            EXPECTED["patches/glimmer-v041-compact-mask-guards.patch"],
            EXPECTED["patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch"],
            EXPECTED["patches/glimmer-v070-zero-fallback.patch"],
            EXPECTED["patches/glimmer-v070-srpf-sched.patch"],
            EXPECTED_RELEASE["sha256"],
            EXPECTED_BINARIES["ggml-cuda.dll"][1],
            EXPECTED_BINARIES["ggml-cpu.dll"][1],
            EXPECTED_BINARIES["llama.dll"][1],
        ):
            self.assertIn(token, readme, f"README missing v0.7.0 fact {token!r}")
        for token in (
            "1,947.0", "1,487.0", "775.0", "537.7",
            "1,056.7", "358.5", "211.9", "85.6", "64.1",
            "407.5", "729.1", "1,069.0", "1,139.6",
            "92 / 100", "40 / 40", "39 / 40",
            "1,616.2", "1,262.3", "702.8",
            "1,059.2", "1,108.9", "1,243.4", "850.7",
            "91/100", "92/100", "960,230", "520,000",
            "262.50 W", "-87.0%", "2.079 ms/step",
            "83/100", "83/88", "94.32%", "56.92 ms new against 60.79 ms old (-6.37%)",
            EXPECTED["patches/glimmer-v030-longctx.patch"],
            EXPECTED["patches/glimmer-v040-1m-concurrency-sm86.patch"],
            EXPECTED["patches/glimmer-v041-compact-mask-guards.patch"],
            EXPECTED["patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch"],
            EXPECTED["patches/glimmer-v070-zero-fallback.patch"],
            EXPECTED["patches/glimmer-v070-srpf-sched.patch"],
            EXPECTED_RELEASE["sha256"],
        ):
            self.assertIn(token, results, f"RESULTS missing v0.7.0/archive fact {token!r}")
        start = (ROOT / "scripts/start.ps1").read_text(encoding="utf-8")
        for token in ("--mmproj-vram-swap", "--prefill-batch-size",
                      "GLIMMER_U4_P2", "GLIMMER_PINNED_CACHE_MB",
                      "GLIMMER_HIDRAFT_HOST_MB", "GLIMMER_TREE_MASK_FREE"):
            self.assertIn(token, start)

    def test_public_files_no_forbidden_strings(self):
        path_pat = (r"C:" + r"\\Users|D:" + r"\\LLM|D:" + r"\\use" + "cast" + "or"
                    + r"|D:" + r"/use" + "cast" + "or|C:" + r"/Users|D:" + r"/LLM")
        proxy_name_pat = "(?i)" + "cas" + "tor"
        extra_path_pat = "Ap" + "ath(?!etic)"
        internal_peer_pat = r"(?i)\bpeer\s*[a-z0-9]|peerc\b"
        token_pat = "gh" + "o_[A-Za-z0-9]{10,}|github_" + "pat_[A-Za-z0-9_]{10,}|sk-" + "[A-Za-z0-9]{20,}"
        files = [ROOT / "README.md", ROOT / "RESULTS.md", ROOT / "proofs/verify_kernel_proofs.py",
                 ROOT / "tests/test_fast_roi_bench.py", ROOT / "scripts/build_glimmer_pmi.py"]
        files += sorted((ROOT / "bench").glob("*.py"))
        files += sorted((ROOT / "scripts").glob("*.py"))
        files += sorted((ROOT / "proofs").glob("*.py"))
        files += sorted((ROOT / "results").glob("*.json"))
        files += sorted((ROOT / "patches").glob("*.patch"))
        files += sorted((ROOT / "scripts").glob("*.ps1"))
        for p in files:
            text = p.read_text(encoding="utf-8", errors="replace")
            self.assertNotRegex(text, path_pat, str(p))
            if p == ROOT / "README.md":
                allowed = text
                allowed = allowed.replace("https://github.com/" + "use" + "cast" + "or/" + "cast" + "or", "")
                allowed = allowed.replace("https://use" + "cast" + "or.dev", "")
                allowed = allowed.replace("use" + "cast" + "or.dev", "")
                allowed = allowed.replace("Cas" + "tor", "")
                self.assertNotRegex(allowed, proxy_name_pat, str(p))
            else:
                self.assertNotRegex(text, proxy_name_pat, str(p))
            self.assertNotRegex(text, extra_path_pat, str(p))
            self.assertNotRegex(text, internal_peer_pat, str(p))
            self.assertNotRegex(text, token_pat, str(p))


def letter_counts_ok(outcomes):
    # all 80 dataset indices 20..99 appear exactly once
    return sorted(o["dataset_index"] for o in outcomes) == list(range(20, 100))


if __name__ == "__main__":
    unittest.main()
