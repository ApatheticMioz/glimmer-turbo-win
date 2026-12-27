"""Shell/PowerShell scripts, python assets, and proof-run checks.

Split from the former ``tests/test_repo.py`` monolith; every
assertion is preserved verbatim.
"""
import os
import py_compile
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _repo_common import (ROOT, EXPECTED)


class RepoTests(unittest.TestCase):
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


    def test_release_split_archives(self):
        s = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        for token in ("cuda131-runtime-dlls-win-x64.zip", "cublas64_13.dll",
                      "cublasLt64_13.dll", "cudart64_13.dll",
                      "verify_release_assets.py", "dist/*.zip", "SHA256SUMS.txt",
                      "actions/attest-build-provenance@v4"):
            self.assertIn(token, s)
        build = (ROOT / "scripts/build.sh").read_text(encoding="utf-8")
        self.assertIn("-DLLAMA_OPENSSL=OFF", build)
        ps = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
        for token in ("CMAKE_CUDA_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER",
                      "Get-Command ccache.exe"):
            self.assertIn(token, ps)
        for token in ("actions/cache@v4", "CCACHE_DIR", "CCACHE_MAXSIZE",
                      'sub-packages: \'["nvcc","crt","nvvm","thrust","cudart","cublas","cublas_dev","nvml_dev"]\'',
                      "Verify CUDA 13.1 subpackages", "include\\nvml.h", "lib\\x64\\nvml.lib"):
            self.assertIn(token, s)
        sys.path.insert(0, str(ROOT / "scripts"))
        import verify_release_assets as v
        self.assertTrue(v.is_system_dll("KERNEL32.dll"))
        self.assertTrue(v.is_system_dll("api-ms-win-crt-runtime-l1-1-0.dll"))
        self.assertTrue(v.is_system_dll("vcruntime140_1.dll"))
        self.assertFalse(v.is_system_dll("libssl-3-x64.dll"))
        self.assertFalse(v.is_system_dll("libcrypto-3-x64.dll"))


if __name__ == "__main__":
    unittest.main()
