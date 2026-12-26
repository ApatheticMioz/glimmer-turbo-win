"""Proof-script hygiene, documentation values, and forbidden-string scans.

Split from the former ``tests/test_repo.py`` monolith; every
assertion is preserved verbatim.
"""
import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _repo_common import (ROOT, EXPECTED, EXPECTED_RELEASE, EXPECTED_BINARIES, load_json)


class RepoTests(unittest.TestCase):
    def test_proof_script_present_and_sanitized(self):
        files = [ROOT / "proofs/verify_kernel_proofs.py"]
        files += sorted((ROOT / "proofs" / "_kernel_proofs").glob("*.py"))
        s = "\n".join(p.read_text(encoding="utf-8") for p in files)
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

    def test_v040_public_sanitized(self):
        port_pat = "180" + "50"
        use_pat = "use" + "cas" + "tor"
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
                allowed = allowed.replace("https://github.com/" + "use" + "cas" + "tor/" + "cas" + "tor", "")
                allowed = allowed.replace("https://use" + "cas" + "tor.dev", "")
                allowed = allowed.replace("use" + "cas" + "tor.dev", "")
                allowed = allowed.replace("Cas" + "tor", "")
                self.assertNotRegex(allowed, use_pat, str(p))
            else:
                self.assertNotRegex(text, use_pat, str(p))
            self.assertNotRegex(text, apath_pat, str(p))
            for bad in ("C:" + "\\Users", "D:" + "\\LLM", "D:" + "\\use" + "cas" + "tor",
                        "C:" + "/Users", "D:" + "/LLM", "D:" + "/use" + "cas" + "tor"):
                self.assertNotIn(bad, text, str(p))
        for name in ("colab_f16_kld_summary.json", "colab_gpqa100_ab_summary.json",
                     "v044_rtx3090_concurrency_summary.json", "v044_rtx3090_prefill_decode_summary.json",
                     "v044_rtx3090_1m_needle_summary.json", "v044_rejected_experiments_summary.json",
                     "v044_rtx3090_520k_agentic_summary.json"):
            m = load_json("results/MANIFEST.json")
            self.assertIn(name, m["patches"] if name.endswith(".patch") else {e["file"] for e in m["results"]})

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
        internal_peer_pat = r"(?i)\bpeer\s*[a-z0-9]|peer" + "c\b"
        token_pat = "gh" + "o_[A-Za-z0-9]{10,}|github_" + "pat_[A-Za-z0-9_]{10,}|sk-" + "[A-Za-z0-9]{20,}"
        files = [ROOT / "README.md", ROOT / "RESULTS.md"]
        files += sorted((ROOT / "bench").rglob("*.py"))
        files += sorted((ROOT / "proofs").rglob("*.py"))
        files += sorted((ROOT / "scripts").rglob("*.py"))
        files += sorted((ROOT / "tests").rglob("*.py"))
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


if __name__ == "__main__":
    unittest.main()
