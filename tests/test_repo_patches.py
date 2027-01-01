"""Patch hashes, patch scope, and parser/build patch checks.

Split from the former ``tests/test_repo.py`` monolith; every
assertion is preserved verbatim.
"""
import hashlib
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _repo_common import (ROOT, EXPECTED, load_json)


class RepoTests(unittest.TestCase):
    def test_patches(self):
        for rel, sha in EXPECTED.items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), sha, rel)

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
        self.assertIn("glimmer-prefill-w8a8.cu' = '2845cdbbd42b79de778bc783d8a5a6f9d29f79a1ee86586a1f8913afc6faab5e'", s)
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
                    "Ap" + "ath", "use" + "cas" + "tor", "180" + "50"):
            self.assertNotIn(bad, patch)
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(), "trailing whitespace in added patch line")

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

    def test_w8a8_direct_pack_transpose_proof(self):
        p = ROOT / "patches/glimmer-w8a8-direct-pack.patch"
        data = p.read_bytes()
        self.assertNotIn(b"\r", data)
        patch = data.decode("utf-8")
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(),
                                 "trailing whitespace in added patch line")
        for token in ("GLIMMER_W8A8_DIRECT_PACK", "0x3715", "0x6240", "0x3276", "0x5410",
                      "__shfl_xor_sync", "make_uint2(word[0], word[1])"):
            self.assertIn(token, patch)

        def byte_perm(a, b, sel):
            src = [(a >> (8 * i)) & 0xFF for i in range(4)] + [(b >> (8 * i)) & 0xFF for i in range(4)]
            out = 0
            for k in range(4):
                out |= src[(sel >> (4 * k)) & 0x7] << (8 * k)
            return out

        def pack4(q):
            return (q[0] & 0xFF) | ((q[1] & 0xFF) << 8) | ((q[2] & 0xFF) << 16) | ((q[3] & 0xFF) << 24)

        # Unique byte ID per (gc, l5) proves exact bijection across all 256 positions.
        r = [[(gc * 32 + l5) & 0xFF for l5 in range(32)] for gc in range(8)]
        old = [None] * 256
        for gc in range(8):
            gc_hi_w = (gc & 4) << 1
            if (gc & 3) == 0:
                for l5 in range(32):
                    w_out = ((l5 & 0x18) << 1) | gc_hi_w | (l5 & 7)
                    for k in range(4):
                        old[w_out * 4 + k] = r[gc + k][l5]

        new = [None] * 256
        for j8 in range(0, 32, 8):
            for b in range(2):
                vs = [pack4([r[gc][j8 + 2 * i + b] for i in range(4)]) for gc in range(8)]
                vs1 = [byte_perm(vs[gc], vs[gc ^ 1], 0x3715 if (gc & 1) else 0x6240) for gc in range(8)]
                vs2 = [byte_perm(vs1[gc], vs1[gc ^ 2], 0x3276 if (gc & 2) else 0x5410) for gc in range(8)]
                for gc in range(8):
                    off = j8 * 8 + gc * 8 + b * 4
                    for k in range(4):
                        new[off + k] = (vs2[gc] >> (8 * k)) & 0xFF

        self.assertEqual(old, new)

    def test_sfx_long_prompt_patch_scope(self):
        p = ROOT / "patches/glimmer-sfx-long-prompt.patch"
        data = p.read_bytes()
        self.assertNotIn(b"\r", data)
        patch = data.decode("utf-8")
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(),
                                 "trailing whitespace in added patch line")
        self.assertNotIn("atoll(", patch)
        for token in ("#include <cerrno>", "std::strtoll", "errno == 0",
                      "GLIMMER_SPEC_SFX_MAX", "GLIMMER_SPEC_SFX_WIDE_MAX",
                      "std::min(spec_suffix_limit(\"GLIMMER_SPEC_SFX_WIDE_MAX\"), spec_suffix_v5_max_prompt())"):
            self.assertIn(token, patch)

    def test_restore_pp_patch_scope(self):
        p = ROOT / "patches/glimmer-restore-pp.patch"
        data = p.read_bytes()
        self.assertNotIn(b"\r", data)
        patch = data.decode("utf-8")
        for line in patch.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                self.assertEqual(line.rstrip("\n"), line.rstrip(),
                                 "trailing whitespace in added patch line")
        files = [l[len("diff --git "):] for l in patch.splitlines() if l.startswith("diff --git ")]
        self.assertEqual(files, ["a/src/llama-context.cpp b/src/llama-context.cpp",
                                 "a/src/llama-context.h b/src/llama-context.h"])
        for token in ("GLIMMER_RESTORE_PP", "tree_plan_pending", "sched_plan_revision",
                      "init_full()", "graph_reserve"):
            self.assertIn(token, patch)
        for banned in ("sampling", "vocab", "GGML_TYPE_Q", "llama_sampler"):
            self.assertNotIn(banned, patch)

    def test_build_not_native(self):
        s = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
        self.assertIn("-DGGML_NATIVE=OFF", s)
        for flag in ("-DGGML_AVX512=OFF", "-DGGML_AVX512_VBMI=OFF", "-DGGML_AVX512_VNNI=OFF",
                     "-DGGML_AVX512_BF16=OFF", "-DGGML_AVX_VNNI=OFF", "-DLLAMA_OPENSSL=OFF"):
            self.assertIn(flag, s)
        self.assertIn("glimmer-v040-1m-concurrency-sm86.patch", s)
        self.assertIn("common\\parsers\\muse.cpp", s)
        self.assertIn("max_rows = 256", s)


if __name__ == "__main__":
    unittest.main()
