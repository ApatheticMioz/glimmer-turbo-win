# Measured Results - RTX 3090 24 GB, Windows 11 Native (v0.8.3 + Historical Archive)

**Test box:** NVIDIA RTX 3090 24 GB (`sm_86`, driver 616.92 / CUDA UMD 13.4, CUDA Toolkit 13.1,
MSVC 19.44), AMD Ryzen 7 7700 (8C/16T), 31.1 GiB usable RAM, Windows 11. All native Windows speed
and VRAM runs used a custom MSI Afterburner profile capped at **262.50 W** (`75%` power limit,
undervolt curve, `+250 MHz` memory, fan curve), unless explicitly marked stock 350 W. Exact
unquantized `f16/f16` KV KLD and paired single-binary GPQA-100 runs executed on a **Colab A100 40 GB
Linux VM** and are strictly separated below.

## v0.8.3 (Windows 11 RTX 3090, `262.50 W`, CI-attested 17-patch opt-in feature release)

**Release assets:** slim `glimmer-turbo-win-v0.8.3-cu131-sm86.zip` (`65,494,745 B`, SHA-256 `ca37a412dd337d2f89ce5bd48168e40a50212f90f2cc42e328647978d9b18460`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, shared Glimmer Forge runtime pack), and `SHA256SUMS.txt` (`207 B`, SHA-256 `5d1aca39682d98a50199e524d6cb523443b97cfc6ec562b31f2c14ec0e1a0e15`), built from `ca6bce7` by GitHub Actions `windows-2022` release run `52408968149` with `actions/attest-build-provenance@v4`.
**Key changes:** Expands the audited patch chain on pinned `llama.cpp@e922afc6` to 17 patches via two opt-in PRs from [@lucasezer](https://github.com/lucasezer) (default behavior unchanged): `patches/glimmer-w8a8-direct-pack.patch` ([PR #16](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/16), `GLIMMER_W8A8_DIRECT_PACK=1`, default `0`, byte-identical 256/256 CPU proof; contributor benchmarked on CUDA 12.8, CI builds CUDA 13.1) and `patches/glimmer-sfx-long-prompt.patch` ([PR #15](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/15), `GLIMMER_SPEC_SFX_MAX` / `GLIMMER_SPEC_SFX_WIDE_MAX`, default `32768`, hardened with strict `std::strtoll` and `WIDE_MAX <= SFX_MAX` clamp). Enforces `--whitespace=error-all` for both new patches in CI and `scripts/build.sh`; `47/47` unit tests pass.

## v0.8.2 (Windows 11 RTX 3090, `262.50 W`, CI-attested 15-patch maintenance release)

**Release assets:** slim `glimmer-turbo-win-v0.8.2-cu131-sm86.zip` (`65,481,949 B`, SHA-256 `80b27f2844c84748d82328857b1cf5efbd9e1e5c6f4b373aacad63efeb614caa`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, shared Glimmer Forge runtime pack), and `SHA256SUMS.txt` (`207 B`, SHA-256 `82def5e45eddcd4c76d60437c14d9d0adc1b8f7a853d0900f585bba44070ae07`), built from `3f0e1fd` by GitHub Actions `windows-2022` release run `52393775287` with `actions/attest-build-provenance@v4`.
**Key changes:** Fixes `started=0` reset, bounded EMA baseline, and hunk line count in `patches/glimmer-v080-spec-adapt.patch` (`44952365...`); checks `src_dev == nullptr || META` before device dereference in `patches/glimmer-v080-dflash-sched-fix.patch` (`d2ffc124...`); syncs patch SHA-256 pins across build scripts, docs, manifest, and tests; adds PE delay-load import directory (index 13) verification to `scripts/verify_release_assets.py`; adds `llama.cpp` tarball caching and doc path filters in `.github/workflows/tests.yml`; clarifies `-DLLAMA_OPENSSL=OFF` HTTPS notes and documents public `GLIMMER_*` / `SPEC_TREE_*` env vars in `scripts/CONTEXT.md`.

## v0.8.1 (Windows 11 RTX 3090, `262.50 W`, CI-attested 15-patch hotfix)

**Release assets:** slim `glimmer-turbo-win-v0.8.1-cu131-sm86.zip` (`65,488,767 B`, SHA-256 `8b08b1d81f23e692f59830eff21d3c540e6f224108086b2a86280b6d23371765`) plus optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, shared Glimmer Forge runtime pack), GitHub Actions `windows-2022` with `actions/attest-build-provenance@v4`.
**Key changes:** Build with `-DLLAMA_OPENSSL=OFF` so prebuilt binaries no longer link `libssl-3-x64.dll`/`libcrypto-3-x64.dll` ([issue #14](https://github.com/ApatheticMioz/glimmer-turbo-win/issues/14)); split `llama.cpp` binaries from the reusable CUDA 13.1 runtime pack to match Glimmer Forge; add PE import verification in the release workflow. Runtime binaries otherwise match the `v0.8.0` 15-patch chain.

## v0.8.0 (Windows 11 RTX 3090, `262.50 W`, CI-attested 15-patch release)

**Release asset:** `glimmer-turbo-win-v0.8.0-cu131-sm86.zip` (`469,430,906 B`, SHA-256 `b1096e344376b1142e35ae99e9351f12bc00f2641a74d5de998559eb6c5c5010`, GitHub Actions `windows-2022` with `actions/attest-build-provenance@v4`).
**Key changes:** Expands the audited patch chain on pinned `llama.cpp@e922afc6` to 15 patches (`glimmer-v080-kv-rows-f16.patch`, `glimmer-v080-mmq-requant-q8.patch`, `glimmer-v080-dflash-sched-fix.patch`, `glimmer-v080-spec-adapt.patch`), unifying [PR #12](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/12) + [PR #13](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/13) under `GLIMMER_SPEC_ADAPT_*` with `GLIMMER_HIDRAFT=1` and `--spec-type draft-dflash` support; portable `sm_86` build (`327/327`, `0` AVX-512 `zmm`); live RTX 3090 GPU smoke-verified (`[ADAPT-DFLASH] startup=ENABLED`, `0` graph reallocs, `0` CUDA errors).

## v0.7.3 (Windows 11 RTX 3090, `262.50 W`, Meta Recommended `T=1.0, top_p=0.95, top_k=64`)

**Release asset:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.7.3.zip`, `65,564,224 B`, SHA-256 `239d55ed2c4648f27624c3715763d8a093a730de341c348483a43389531c7101`).
**Key changes:** Adds `patches/glimmer-v073-swa-donor-guard.patch` (`2,237 B`, SHA-256 `acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67`, adapted from [PR #10](https://github.com/ApatheticMioz/glimmer-turbo-win/pull/10) by [@liljom](https://github.com/liljom)) guarding `start_waiting_slots()` with `has_prefix_cells()` for both target and draft SWA windows; rebuilt `llama-server-impl.dll` (`7,809,536 B`, SHA-256 `bb15a6f309e051d4722bd32aa1167eeef00196a7c174d8f619198e4003b9d3a2`). All other 10 DLLs/EXEs remain byte-identical to `v0.7.2` (`0` AVX-512 `zmm`).

## v0.7.2 (Windows 11 RTX 3090, `262.50 W`, Meta Recommended `T=1.0, top_p=0.95, top_k=64`)

**Release asset:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.7.2.zip`, `65,563,885 B`, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`).
**Key changes:** `scripts/start.ps1` raises default `PrefillBatch` to `1024` on `1m` (from `512`) and `2m` (from `256`) so `GLIMMER_PREFILL_W8A8_MIN_M=768` engages on short/medium prompts; `bench/roofline.py` separates speculative from unspeculated `batched_decode` `N=8` ceiling checks (identical 11 verified Windows DLLs/EXEs from `v0.7.0`/`v0.7.1`, `0` AVX-512 `zmm`).

**Verified v0.7.2 Highlights (`262.50 W`, RTX 3090 peaks: `843.6 GB/s` prac / `936.2 GB/s` nom HBM, `142 TFLOPS` FP16 TC, `284 TOPS` INT8 TC):**
- Profile 1 (`-Mode 1m`, `UD-Q4_K_XL`): 5/5 gates passed (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`). Prefill `1,156.11 tok/s` @ `831` ctx (`+23.6%` vs `v0.7.1`), `1,297.14 tok/s` @ `25,522` ctx; decode `445.63 tok/s` @ `976` ctx (`28.28 ms/step`), `121.10 tok/s` @ `25,522` ctx (`37.16 ms/step`); `N=8` `265.39 tok/s`.
- Profile 2 (`-Mode 2m`, `ISTA GSQ-RCO IQ3_XXS`): 5/5 gates passed (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`). Prefill `1,094.09 tok/s` @ `784` ctx, `1,194.43 tok/s` @ `25,562` ctx; decode `401.58 tok/s` @ `929` ctx (`39.22 ms/step`), `77.86 tok/s` @ `25,562` ctx (`50.57 ms/step`); `N=8` `161.01 tok/s`.
- CPU suite: `41/41` `unittest` passed on native Windows 11.

## v0.7.1 (Windows 11 RTX 3090, `262.50 W`, Meta Recommended `T=1.0, top_p=0.95, top_k=64`)

**Release asset:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.7.1.zip`, `65,563,885 B`, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`).
**Key change:** `bench/production_gate.py` adds `cache_prompt: false` to `greedy_stream_vs_nonstream_parity` so `stream: false` and `stream: true` compare identical cold-prefill paths (identical 11 verified Windows DLLs/EXEs from `v0.7.0`, `0` AVX-512 `zmm`).

**Verified v0.7.1 Highlights (`262.50 W`):**
- Profile 1 (`-Mode 1m`, `UD-Q4_K_XL`): 5/5 gates passed (`sse`, `prefix`, `asymmetric` `7/7` during heavy prefill, `saturation`, `agentic`). Prefill `935.6 / 1,313.3 tok/s`, decode `444.2 / 197.1 tok/s`, `N=8` `269.88 tok/s`.
- Profile 2 (`-Mode 2m`, `ISTA GSQ-RCO IQ3_XXS`): 5/5 gates passed (`asymmetric` `7/7`, prefill `1,078.2 / 1,200.9 tok/s`, decode `306.9 / 144.1 tok/s`, `N=8` `161.62 tok/s`) + `vision_probe` `all_ok=true`.
- Profile 3 (`Unbound + Spellbreak F16 LoRA`, `max_tokens=6144, xhigh`): `sse` passed; `abliteration_probe` passed (`cap` `0/0`, `benign` `0/0`, `harmful` `1` refusal / `1` empty across 16 cases).
- CPU suite: `41/41` `unittest` passed on native Windows 11.

## v0.7.0 (Windows 11 RTX 3090 + WSL Ubuntu, Meta Recommended `T=1.0, top_p=0.95, top_k=64`)

**Build:** pinned `llama.cpp` `e922afc6eaafefa3aafe1ef5a806643171b46841` plus the seven `v0.6.0` patches, `patches/glimmer-v070-zero-fallback.patch` (`8,535 B`, SHA-256 `f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908`), and `patches/glimmer-v070-srpf-sched.patch` (`13,020 B`, SHA-256 `ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2`).

**Release asset:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.7.0.zip`, `65,563,885 B`, SHA-256 `c19393844c831b91cd32700ede6e01ae8eb1c1e1b3c2d363b491c84e07b859fb`).
**Key binary SHA-256s:** `ggml-cuda.dll` `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c`, `ggml-cpu.dll` `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5`, `llama.dll` `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96`, `llama-common.dll` `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c`, `mtmd.dll` `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96`.

**Verified v0.7.0 Highlights:**
- Profile 2 (`-Mode 2m`, `ISTA GSQ-RCO IQ3_XXS`, `350 W`): `1,214,114` active prompt tokens across `8/8` concurrent workers (`max_single_seq_tokens = 163,863`, `exceeds_1m_pool = true`), `16,384` completion tokens in `1,677.738 s`, `8/8` recalled, `0` leaks, `23,939 MiB` peak VRAM.
- Profile 1 (`-Mode 1m`, Meta INT4): HumanEval `30/30`, GSM8K `29/30`, GPQA-Diamond `24/30` (`8K` cap, `xhigh`); OpenCode coding loop `20.677 s` (`6` steps, `7` tools, `84.2%` cache hit, `3/3` unit tests); `N=64` `0` isolation leaks.
- Profile 3 (`Unbound + Spellbreak F16 LoRA`): `5/5` capability, `12/12` benign, `0/16` harmful refusals (`Spellbreak`), `sse` gate passed.
- CPU suite: `41/41` `unittest` passed on native Windows 11 and WSL Ubuntu (`26.3 s`).

## v0.6.0 (Native Windows 11 RTX 3090, 262.50 W, Meta Recommended `T=1.0, top_p=0.95, top_k=64`)

**Build:** pinned `llama.cpp` `e922afc6eaafefa3aafe1ef5a806643171b46841` (tarball SHA-256 `f49fc1fd6fb450aa0e2bb1cfdf26530606913c2cd7f6228a3816d499f228ea89`) plus the six v0.4.1 patches and `patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch` (`648,951 B`, SHA-256 `5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd`; 66 files: 54 modified + 12 new, LF-only, verified with `git apply --check --whitespace=error-all`). Portable non-AVX-512 CPU build (`-DGGML_NATIVE=OFF -DGGML_AVX512=OFF`; `dumpbin /disasm ggml-cpu.dll`: **`0` `zmm` instructions**).

**Release asset:** `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.6.0.zip`, `65,548,932 B`, SHA-256 `ac22208c349a69af46cbfa8cb525ab917ec404c1f534a50793b15415c03f5707`).
**Key binary SHA-256s:** `ggml-cuda.dll` `fd7d493bcbf0428c1ae5b46a83b55a9262cf0f22709f03ba8e21f8e2e9adb1f2`, `ggml-cpu.dll` `4efd674ba62c64dcfc44d454eef94e23b5b9f0d665b793dc1de8a1ef716d8cbf`, `llama.dll` `f062c26b51e6b344045c0a8e8a3d5ddc40a7268418fba0576817e9443979ace0`, `llama-common.dll` `c11c9c016a1afa2c6a7bbf133d55b068eeb60d0c81b50534a27a1f46b1bf9432`.

**Verified Speed, Concurrency, Vision & Quality (`results/v060_rtx3090_full_summary.json`):**

| Metric / Workload | `v0.6.0` (Recommended `T=1.0`) | `v0.4.1` Shipped / External Baseline |
|---|---:|---|
| **Code / Edit Burst (`M=32`)** | **1,056.7 tok/s** server decode (`512` tok in `0.89 s` total wall = `578.2 tok/s` e2e) | ~308–345 tok/s (`v0.4.1`); `36.6` stock `llama.cpp` |
| **32K Cold Prefill / Decode** | **1,947.0 / 358.5 tok/s** (`niah=True`, Win11 defaults; `1,831.8 / 250.6` initial `8+4 GiB`) | `1,616.2 / 307.7` (`v0.4.1`, `+20.5% / +16.5%`); `1,230.2 / 36.6` stock |
| **32K Warm TTFT (In-Slot / RAM Restore)** | **138.2 ms** (`32,809` cached) / **208.8 ms** (`32,810` cached, Win11 defaults; `248.4 ms` initial) | 17–26 s cold (`~80×` faster) |
| **131K Cold Prefill / Decode** | **1,487.0 / 211.9 tok/s** (`niah=True`) | `1,262.3 / 205.2` (`v0.4.1`, `+17.8%`); `50.5` decode ExLlamaV3 |
| **524K Cold Prefill / Decode** | **775.0 / 85.6 tok/s** (`niah=True`, `1,068 MiB` free) | `632.2–702.8` prefill (`v0.4.1`, `+10.3–22.6%`); `34.7` decode ExLlamaV3 |
| **875K Near-1M Prefill / Decode** | **537.7 / 64.1 tok/s** (`niah=True`, `699 MiB` free) | `424.7 / 11.0` ExLlamaV3 @ 904K (`5.8×` decode); `449.4` @ 960K `v0.4.1` |
| **Concurrency `-np 8` (`N=2 / 4 / 8`)** | **220.3 / 323.6 / 407.5 tok/s** pure (`211 / 267 / 354` wall) | `190 / 195 / 327` (`v0.4.1`, `+66%` @ `N=4`) |
| **Swarm `N=8` (16K Shared Prefix)** | **15.10 s wall** (`7/8` workers prefill `14` tok vs `16,157` full) | `~78 s` without DFlash prompt sharing (`~5.2×` wall) |
| **Asymmetric `1×131K + 7×4K`** | **32.3 tok/s med · 30.9 ms TPOT** | `0.65 tok/s · 1,546 ms` TPOT (`v0.4.1`, **`50×` lower TPOT**) |
| **Concurrency `-np 16` (`524K`, `N=8 / 16`)** | **406.9 / 729.1 tok/s** pure (`3,346 MiB` free) | — |
| **Concurrency `batch64` (`262K`, `N=32 / 64`)** | **1,069.0 / 1,139.6 tok/s** pure (`800 / 747` wall) | `1,059.2 / 1,108.9` (`v0.4.1`, `+2.8%` @ `N=64`); `617 / 693` stock MMQ |
| **Vision (`--mmproj-vram-swap`)** | **4.70 s wall · 6/6 exact · `-1,064 MiB` delta** | `11.88 s` CPU (`v0.4.1`), zero [llama.cpp#26873](https://github.com/ggml-org/llama.cpp/issues/26873) VRAM leak |
| **5-Turn Live Grammar Tool-Calling** | **5/5 valid · 198.7–475.2 tok/s** | Zero `"x"` placeholders ([llama.cpp#35393](https://github.com/ggml-org/llama.cpp/issues/35393)), zero ZE+grammar stall |
| **Win11 System Footprint (`2+2 GiB` pinned, `-t 4 --poll 0`)** | **19.55 / 31.1 GB RAM · 3% idle / 19% `N=8` CPU · `1,627 MiB` free VRAM** | `-10.5 GB` RAM & `-59%` CPU vs `8+4 GiB` `-t 8` |
| **GPQA-Diamond (`N=100`, 32K cap, `T=1.0`)** | **92 / 100 (`92.0%`)** (`3` trunc, `94.8%` completed) | `83/100` (`v0.4.1` 16K cap); `92/100` Colab A100 `q4_1` |
| **HumanEval (`N=40`, 16K cap, `T=1.0`)** | **40 / 40 (`100.0%`)** (`0` trunc) | `40/40` (`100%`) |
| **GSM8K (`N=40`, `T=1.0`)** | **39 / 40 (`97.5%`)** (`0` trunc) | `39/40` (`97.5%`) |

**Key v0.6.0 kernel & runtime additions:** W8A8 prefill (`glimmer-prefill-w8a8.cu`, paired 48-reg WHT-256 dequant + fused `SwiGLU -> down_proj`), lossless HiDraft (`hidraft.cu`, `llama-hidraft.cpp`), Mask-Free Tree Attention (`GLIMMER_TREE_MASK_FREE=1`), SWA `q8_0` prefill (`GLIMMER_Q8_SWA_PREFILL=1`), ZE + top-N grammar fast path (`common/spec-ze.h`), DForkTree PMI (`common/spec-dfork-pmi.h`), SuffixDrafterV5 + `M=32` burst (`common/spec-suffix-v5.h`), `bf16.cu` 128-row fast path, `u4.cu` `ncol >= 33` S8 crossover, fixed DFlash-2 prompt sharing + Cascade S1 unsorted-row parity fix, dynamic `K(B)` speculation, Sarathi `--prefill-batch-size`, and `--mmproj-vram-swap`. CPU proofs: `proofs/verify_cascade_lse.py`, `proofs/verify_q4u_wht256.py`, `proofs/verify_u4_p2_p1.py`, `proofs/verify_ze_suffix.py`; harness `bench/fast_roi_bench.py`.

## v0.4.1 Build (hotfix over v0.4.0):** pinned `llama.cpp` `e922afc6eaafefa3aafe1ef5a806643171b46841` plus 6 incremental
patches (`glimmer-turbo.patch`, `glimmer-w8-attn.patch`, `glimmer-v030-longctx.patch`,
`glimmer-nothink-parser.patch`, `glimmer-v040-1m-concurrency-sm86.patch` SHA-256
`e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33`, 193,501 B, and
`glimmer-v041-compact-mask-guards.patch` SHA-256
`14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d` — credit [@NevermindNilas](https://github.com/NevermindNilas) / upstream `fa64e65` for identifying the `-ngl`/`-nkvo` host-KV crash). Portable non-AVX-512
CPU build (`-DGGML_NATIVE=OFF`; `dumpbin /disasm ggml-cpu.dll`: `0` `zmm`, `0` `k0..k7` across 253,074 lines).
Release asset `glimmer-turbo-win-cu131-sm86.zip` (`glimmer-turbo-win-cu131-sm86-v0.4.1.zip`, `64,603,895 B`,
SHA-256 `f68bd10e75595b3e9aec6d10545f1ede6d0e9972ee191e5395328f01920298e3`):
`ggml-cuda.dll` SHA-256 `868c9ec76a30a137cfbbcdcfeb1859f90e1a3b14b207137a9c8cd0623bd2c848` (`71,075,840 B`, byte-identical to v0.4.0),
`ggml-cpu.dll` SHA-256 `8c455df7ae083a194b2d86b183b93f5f109a27cd6120e3ef16b879d6eaf1f349` (`1,147,392 B`, byte-identical to v0.4.0),
`llama.dll` SHA-256 `377f5146410b57d560846125f7572b24d6abd1c304bf175284e2c11735a12958` (`3,876,864 B`, compact-mask host-KV + Q8_0/Q4_1 KV-type guards; verified 4/4 on `-ngl 45`, `-nkvo`, `-ctk f16 -ctv f16`, and hybrid `q4_1`/`q8_0` with default `GLIMMER_MASK_FREE=1`),
`llama-server.exe` SHA-256 `86730b0d6c0121047b4e2a5381b2e61df1090f3a30747d7d5c6403ecb9b76897`.
Main v0.4.4 tables below ran on the identical-CUDA-source native build (`ggml-cuda.dll` `8a6b1053…`) before rebuilding with `-DGGML_NATIVE=OFF` portable AVX2 (`ggml-cuda.dll` `868c9ec7…`, `ggml-cpu.dll` `8c455df7…`); the shipped portable build was re-verified on 32K single-stream (`1,628.8` prefill / `324.8` cached decode), `N=64` `262K -kvu` (`1,126.4` overlap), and the full 520K 5-turn agentic loop.

## v0.4.0 Native Windows 11 RTX 3090 (262.50 W) Results

### 1. Single-Stream Prefill & DFlash Decode (`results/v044_rtx3090_prefill_decode_summary.json`)

| Config | Prompt Len | Cold Prefill | Cold / Cached Decode | Draft Accept (tok/step) | Min Free VRAM |
|---|---:|---:|---:|---:|---:|
| `1m` (`q4_1` / SWA `q8_0`, `TREE=16`, `U4_S8=1`) | 32K | **1,616.2 tok/s** (`1,628.8` portable smoke) | **307.7 / 345.1 tok/s** (`324.8` smoke) | 53.8% (8.53) | 3,082–3,352 MiB |
| `1m` (`q4_1` / SWA `q8_0`, `TREE=16`, `U4_S8=1`) | 131K | **1,262.3 tok/s** | **205.2 / 204.7 tok/s** | 35.7% (6.10) | 3,150 MiB |
| `1m` (`q4_1` / SWA `q8_0`, `TREE=16`, `U4_S8=1`) | 505K | **702.8 tok/s** | **116.5 / 120.8 tok/s** (`148.4` P3 traj.) | 33.7% (5.82) | 3,016 MiB |
| `512k` (`q8_0` all, `TREE=32`, `U4_S8=1`) | 32K | **1,591.8 tok/s** | **324.4 / 366.0 tok/s** | 58.5% (9.14) | 4,018 MiB |
| `512k` (`q8_0` all, `TREE=32`, `U4_S8=1`) | 131K | **1,264.0 tok/s** | **214.3 / 216.6 tok/s** | 39.0% (6.40) | 3,655 MiB |
| Stock `Q4_K + MMQ` (`LLAMA_Q4U=0`, no draft) | 32K | 1,230.2 tok/s | 36.6 / 35.8 tok/s | n/a | 5,333 MiB |

### 2. High-Concurrency Pure Batched Decode & `nsys` Proof (`results/v044_rtx3090_concurrency_summary.json`)

| Profile | `N` | Overlap Decode | Window Decode | TPOT p50 | Prefill | Min Free VRAM | Peak Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `batch64` (`262K -np 64 -kvu`, `q4_1` / SWA `q8_0`, DFlash `busy_max=2`, 128/256, `T=1.0`) | 1 | **226.2 tok/s** | 226.2 | 4.46 ms | 1,043 | 3,687 MiB | 258.7 W |
| `batch64` | 8 | **416.1 tok/s** | 416.1 | 19.30 ms | 1,621 | 3,500 MiB | 263.9 W |
| `batch64` | 16 | **735.3 tok/s** | 729.5 | 21.84 ms | 1,667 | 3,644 MiB | 262.6 W |
| `batch64` | 32 | **1,059.2 tok/s** | 943.2 | 30.62 ms | 1,646 | 3,638 MiB | 263.0 W |
| `batch64` | 64 | **1,108.9 tok/s** (`1,126.4` portable smoke) | 744.6 | 64.54 ms | 1,606 | 3,392 MiB | 262.8 W |
| `batch128` (`524K -np 128 -kvu`, `q4_1` all, no draft, 128/256, `T=1.0`) | 32 / 64 / 128 | **1,065.9 / 1,066.5 / 1,243.4 tok/s** | 946.3 / 725.6 / 680.8 | 30.43 / 66.85 / 138.76 ms | 1,589 / 1,618 / 1,475 | 4,388 / 4,149 / 4,095 MiB | 264.7 / 262.8 / 262.2 W |
| `1m` (`1M -np 32 -kvu`, `q4_1` / SWA `q8_0`, 2K/256, `T=1.0`) | 1 / 8 / 16 / 32 | **185.8 / 376.9 / 628.1 / 850.7 tok/s** | 185.8 / 196.9 / 168.0 / 140.8 | 5.41–125.8 ms | 1,383–1,640 | 1,498–1,954 MiB | 263.0 W |

- **Nsight Systems (`--cuda-graph-trace=node`, `N=64`, `262K -kvu`, 115 steps):** sparse per-sequence attention `smallops_attn_q8blk_s1_maskfree` (`REG:168 STACK:0`) cut total attention time from `15.99 ms` to **`2.079 ms/step` (`-87.0%`)** (prep `0.11 ms/step`) and profiled step wall from `69.74 ms` to **`57.85 ms` (`-17.0%`)**; raising `topk.max_rows` `32 -> 256` cut D2H logits from `51.72 MB` to `65.79 KB` (`786×`) and non-kernel step gap from `19.43 ms` to `6.76 ms`.
- **Single-stream `-np 8 -kvu` zero regression:** TTFT delta vs `-np 1` is `+0.26%` (32K) and `-0.13%` (131K); temp=1.0 decode `+8.74%` / `+3.36%`.
- **`--spec-busy-max` crossover (`1M -np 8 -kvu`, 4K prompt):** `N=2` jumps `+82.7%` overlap (`189.95` vs `103.99 tok/s`) with `busy_max=2`; `N=4` loses `-22.1%` when drafted (`151.85` vs `194.96 tok/s`, measured on the `v0.4.2 P=3` build).
- **Asymmetric 1M shared pool (`-np 8 -kvu`):** 1× `555,068`-token heavy + 7× `4K` workers (`587,794` total tokens) completed **8/8 HTTP 200**, `2,658 MiB` min free VRAM. Homogeneous `N=8 × 8K`: `-kvu` beat fixed pool by `+57.6%` overlap (`327.18` vs `207.65 tok/s`, per-stream `16.45` vs `12.52 tok/s` / `+31.4%`; `262K` pool, `v0.4.2 P=3` build).
- **65-request wave stress (`N=8 -> N=1 -> N=8`):** `65/65` HTTP 200, `0` asserts, `0` `ctx_dft pos_max=-1`, `N=1` wave engaged DFlash at `198.83 tok/s` (`23.3%` accept).
- **Source build note:** the `spec_busy_max` A/B, `-np 8 -kvu` zero-regression, and fixed-vs-`-kvu` N=8 measurements were taken on the `v0.4.2 P=3` build (`GLIMMER_U4_S8=0`).

### 3. True 1M Retrieval & 520K Agentic Trace Proof (Native RTX 3090 262.50 W)

- **524K / 786K / 960K 8-needle synthesis (`results/v044_rtx3090_1m_needle_summary.json`, `1m -np 8 -kvu`, Meta `T=1.0`, `reasoning_effort=low`):**
  - `524,503` tok: **8/8** exact codes/depths/checksums/sum/sorted, `632.2` prefill, **`116.9 tok/s`** decode (`36.4%` accept), `2,443 MiB` min free.
  - `786,662` tok: **8/8** exact codes/depths/checksums/sum/sorted, `514.0` prefill, **`79.2 tok/s`** decode (`29.9%` accept), `2,281 MiB` min free.
  - `960,230` tok: **8/8** exact codes/depths/checksums/sum/sorted, `449.4` prefill, **`74.9 tok/s`** decode (`31.6%` accept), `278 MiB` min free.
  - Mental 8-way 17-bit bitwise XOR missed on all three runs without a code tool (`xor_ok: false`).
- **520K 5-turn agentic coding loop (`results/v044_rtx3090_520k_agentic_summary.json`, `1m -np 8 -kvu`, 103-file repo, `520,000` exact prompt tokens, Meta `T=1.0`):**
  - Turn 0 (cold `521,183` tok): `691.9` prefill, **`178.5 tok/s`** decode (`59.22%` accept, `9.63` tok/step), located & patched both buried bugs in parallel (`1,540 MiB` min free).
  - Turns 1–4 (`521,538–522,853` tok): **`99.90–99.93%`** prefix cache hit, **`1.215–1.393 s` TTFT**, **`145.2–194.7 tok/s`** decode (`45.3–61.0%` accept), **`2.07–2.98 s`** total wall/turn, `1,273–1,508 MiB` min free.
  - **6/6 strict-JSON tool calls** valid (`common/parsers/muse.cpp`), **9/9 independent `unittest` checks OK** (`strict_pass: false` solely because turn 4 ended on the `submit_answer` tool call rather than a follow-up prose `stop` turn).

### 4. Exact F16-KV KLD & Paired GPQA-100 A/B (Colab A100 40 GB Linux — Quality Reference Only)

- **Full-vocab (202,048) KLD vs unquantized `f16/f16` KV (`results/colab_f16_kld_summary.json`):**
  - `GLIMMER_Q8_ATTN=1` (`Q8_blk`) vs 2-plane QK: `ΔKLD ≤ +0.00032 nats`, `|z| ≤ 0.5` across 32K–524K.
  - Hybrid `1m` (`q4_1/q4_1` global + `q8_0/q8_0` SWA) vs `q8_0/q8_0`: `0.00256` @ 32K (`98.48%` top-1), `0.00245` @ 131K (`98.63%`), `0.00927` vs `0.00828` @ 262K (`97.70%` vs `97.66%`), `0.02560` vs `0.02868` @ 524K (`93.93%` vs `94.13%`).
  - Quantizing SWA `q8_0 -> q4_1` adds `+0.0048..+0.0065` nats consistently across depths.
- **Paired single-binary GPQA-Diamond 100 (`results/colab_gpqa100_ab_summary.json`, `reasoning_effort=high`, Meta `T=1.0`, 16K base + 32K retry):**
  - `q8_0/q8_0` global + `q8_0` SWA: **91/100 (91.0%)** strict, **91/99 (91.92%)** completed.
  - `q4_1/q4_1` global + `q8_0` SWA (`1m` mode): **92/100 (92.0%)** strict, **92/98 (93.88%)** completed.
  - Exact McNemar `p = 1.000` (90 both pass, 7 both fail, 3 discordant).

### 5. Rejected v0.4/v0.5 Experiments (`results/v044_rejected_experiments_summary.json`)

| Experiment | Measured Result | Root Cause | Status |
|---|---|---|---|
| `GLIMMER_W16_DBUF=1` (2-stage W16 `q4_1`) | `-4.7%` prefill / `-2.6%` decode @ 505K | `REG:128 STACK:24` spill vs `STACK:0` 1-stage | Off by default (`0`) |
| `--backend-sampling` (`-bs`) | `-10.0%` @ `N=32` (`872.1` vs `969.2`) | Full 202K vocab GPU argsort/softmax (`~15–16 ms/step`) | Rejected; replaced by `topk.max_rows=256` |
| `CAUSAL_CLAMP` in W16 prefill | `-1.8%` @ 131K (`999.0` vs `1,017.2`) | `LLAMA_ARG_BATCH=1536` already bounds `n_kv` to current chunk; scan added `STACK:8` | Reverted byte-exact |
| `u4_mul_mat_s8_sliced` (`BK=64` weight-staged) | `-11.6%` @ `N=64`, `-17.7%` @ `N=128`, `-19%..-22%` prefill | `nsys` U4 `+8.92 ms/step` (4 barriers/unit + `BM=32` L2 act traffic + shmem weight staging) | Reverted byte-exact |
| `GLIMMER_U4_S8` at `N=32` (`=2`) | `946.0` vs `624.5 tok/s` (`-34.0%`; `1,064.1` vs `606.9` on `S8=64` vs `S8=1`) | Grid underfill / lower single-set efficiency vs `P=3` at `M=32` | Threshold kept at `ncol >= 64` |
| `HOIST_Q=1` in W16 | `-11.4%` cold / `-7.2%` cached | `160–176 B` stack spill | Removed |
| Stock `Q4_K + MMQ` (`LLAMA_Q4U=0`) | `1,230.2` prefill, `491–693` batched | Non-`Q4_U` weights + higher per-32 scale overhead | Baseline only |

---

## Historical Archive (v0.1.0 – v0.3.1 Reference)

**Metric convention:** short-prompt decode ranges (512-token explain and 400-token effort prompts)
are **wall-derived** (`completion_tokens / wall_s`); long-context 32K/126K/513K prefill and decode
numbers are llama.cpp **server timings** (`prompt_per_second` / `predicted_per_second`). Both are
labelled explicitly below.

**Historical baseline notes (v0.1.0–v0.3.1):** the earlier mixed-binary `xhigh`/8K-base GPQA-100 run
scored 83/100 strict (83/88 finished, `94.32%`), superseded by the single-binary paired `high`/16K+32K
A/B above (`92/100` vs `91/100`). The v0.2.0 512K paired W8 run had 8 decode steps (`56.92 ms new against 60.79 ms old (-6.37%)`);
the unpaired 520,463-token run had 10 steps (`51.20 ms/step`). Two external figures in early tables:
DeepSWE 74.1 vs 61.8; Terminal-Bench 4.1 34.8% vs 21.2%. All legacy files remain hashed in `results/MANIFEST.json`.

**v0.3.0/v0.3.1 historical build:** upstream `glimmer-turbo` patch (MIT, HEAD `3e5dfe8`, patch SHA-256
`8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`) applied to llama.cpp
`e922afc6eaafefa3aafe1ef5a806643171b46841` (tarball SHA-256 `f49fc1fd...ea89`) plus
`patches/glimmer-w8-attn.patch` (SHA-256 `01fa09db...9ead`, v0.2.0) and the incremental
`patches/glimmer-v030-longctx.patch` (SHA-256
`c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`, 105,292 B, 24 files,
v0.3.0); compiled natively with MSVC 19.44 + CUDA 13.1 (`sm_86`). v0.3.0 `ggml-cuda.dll`
SHA-256 `f57e4a6407dbfb0b82bf5fa9695227849319d98f7698e3debec617d6ac059a71` (70,793,216 B) and
`llama-server.exe` SHA-256 `e21166dc88fefa2d74de6d24b1f70d2697b20b5bab1d4f97a41bb4682632d82a`.
v0.1.0 baseline throughput/quality/comparison results were measured before the W8/v0.3.0 patches;
v0.2.0 W8 parity/timing and 768K results used the W8 DLL `ecd92e74...1977`; v0.3.0 505K/1M/GPQA
spot/UD-Q4_K_XL results use the v0.3.0 DLL (see the v0.3.0 section below). Models: official Meta
`meta-models/Muse-Glimmer-1.5-30B-GGUF` revision `916bf4e6737f6e99751310a7d4c569f21da516aa` - INT4
Q4_K target 15,686,273,440 B (`ded20b3b...deb91`), DFlash-2 drafter 1,883,980,192 B
(`f60ab6de...61d2`), INT4 vision mmproj 1,664,293,760 B (`7b7ccaf0...2827`), all SHA-256 verified.
Config (v0.3.0 512K default): `-c 524288 -ctk q8_0 -ctv q8_0 -ctks q8_0 -ctvs q8_0 -fa on -np 1`,
`GLIMMER_Q8_ATTN=1`, `GLIMMER_MASK_FREE=1`, `SPEC_TREE_N=32`,
`SPEC_TREE_GROW=0.01,0.5,0.8`, `LLAMA_ARG_BATCH=1536`, `--spec-draft-n-max 15`, CPU-offloaded vision.
1M modes: `-c 1048576 -ctk q4_1 -ctv q4_1 -ctks q8_0 -ctvs q8_0` (`-Mode 1m`, `SPEC_TREE_N=16`)
or `-ctk q8_0 -ctv q4_1 -ctks q8_0 -ctvs q8_0` (`-Mode 1m-q8k`, `SPEC_TREE_N=16`).
The template inserts `Current date: 2026-12-20.` into the system prompt for every run in this
file. That date is part of the cached prefix, so `scripts/start.ps1` now pins `current_date`
at launch through `--chat-template-kwargs` (pass `-CurrentDate 2026-12-20` to reproduce these
prompts, or send `chat_template_kwargs: {"current_date": "..."}` on a raw API request).
Load 17.7-23.7 s; 512K idle GPU 18,796-20,284 MiB used depending on KV combo/mask-free; 1M
q4_1/q4_1 idle 20,922 MiB used / 3,401 MiB free; 1M q8_0/q4_1 idle 22,318 MiB used / 2,005 MiB free.
Some older result files record `"model": "qwen4-35b-a3b"`. That was a leftover alias from the Qwen4
setup on this machine; the server was running Muse Glimmer 1.5 for those runs. `scripts/start.ps1`
now exposes only `muse-glimmer-1.5-30b`.

## Throughput

### Short context, production sampling (wall-derived)

`glimmer_bench` 512-token explanation prompt (warm):

| Config | Wall tok/s (`completion_tokens/wall_s`) | Server tok/s (`predicted_per_second`) |
|---|---:|---:|
| Initial (3 runs) | 141.8-152.4 | 146.7-155.3 |
| Final `min_p=0` (2 runs; run 2 has 165-token prompt cache hit) | 145.4-174.7 | 155.6-178.2 |

`effort_bench` 400-token prompts, 2 runs each (all wall-derived):

| Prompt | low | high | xhigh |
|---|---:|---:|---:|
| Code (thread-safe LRU cache) | 198.0-199.0 tok/s | 139.9-150.4 tok/s | 154.4 tok/s |
| Prose (FlashAttention explanation) | 122.0-126.2 tok/s | 109.9-121.2 tok/s | 124.6-139.4 tok/s |
| Math (rate problem) | 156.2-166.7 tok/s | 189.6-213.9 tok/s | 188.7-206.2 tok/s |

Raw: `results/bench_final_512k.json`, `results/comparison_glimmer_turbo_initial_bench.json`,
`results/effort_bench_512k.json`.

### Long context (cold coherent War & Peace / Sherlock corpus; server timing)

`serve_bench.py bench`, 128 generated tokens:

| Prompt tokens | Prefill tok/s (server) | Decode tok/s (server) |
|---:|---:|---:|
| 1,095 | 1,102.9 | 713.4 (128 tokens, 121/122 drafts accepted) |
| 33,155 | 1,240.3 | 386.2 |
| 124,675 | 962.4 | 260.3 |
| 512,997 (needle, 64 tok) | 587.5 | 73.2 |

**512K needle:** 512,997-token prompt (secret `NEEDLE-7741-0-530000` at 50% depth); the secret
surfaced verbatim in the reasoning trace (`"The secret passcode is NEEDLE-7741-0-530000"`), while the
64-token budget was exhausted before final content (`finish=length`, `content=""`). Wall 874.9 s,
prefill 587.5 tok/s, decode 73.2 tok/s, 21.3% acceptance, mean len 4.20.
`results/prefill_coherent.json`, `results/needle_512k.json`.

### Concurrency / shared KV pool

`-np 2 -kvu` (unified 524,288-token KV buffer shared across two slots): single-stream decode falls to
99.2-111.3 tok/s wall (single-stream server timing 112.8-125.4 tok/s; upstream fast tree path is
single-request). Asymmetric pair launched together: request A 290,971 prompt tokens + 96 output
tokens; request B 181 prompt + 96 output tokens. Both markers isolated correctly; long request
prefill **825.6 tok/s** (server), decode **88.1 tok/s** (server, mean len 4.52); short request wall
14.95 s (0.44 s prefill at 410 tok/s, decode degraded during overlap). GPU stayed ~21,182 MiB used /
3,141 MiB free. `results/concurrency_asym_shared_pool.json`, `results/np2_single_bench.json`.

### Vision

- CPU-offloaded INT4 mmproj (default): generated PNG red square / blue circle / green triangle ->
  6/6 semantic checks, 11.88 s wall total (CPU image encode; component time not separately saved),
  ~3.4 GiB VRAM free.
- GPU mmproj (flag removed): 6/6 checks in 1.13 s wall, but leaves too little VRAM headroom at 512K
  for safe Windows desktop use (not recommended). No raw GPU-VRAM snapshot was saved for this run.
  `results/vision_cpu_mmproj.json`, `results/vision_gpu_mmproj.json`.

## Quality

Warning: `bench/eval_suite.py` runs generated Python for HumanEval without a sandbox; use it in
a throwaway environment. An early harness bug cut code at docstrings and dropped prompt helpers.
I fixed the extractor and regraded the stored outputs by rebuilding each prompt and completion.

The protocol is sampling T=1.0 / top_p 0.95 / top_k 64 / min_p 0. The template defaults
`reasoning_effort` to `xhigh` (written into the prompt as "Reasoning strength: 512."), and the QA
script never passes an effort override. Base max_tokens is 8,192; every `finish=length` case gets
one fresh retry at 16,384, and cases that still hit the cap count as wrong. Grading only looks at
an explicit answer in visible assistant `content`.

| Benchmark | Strict result | Finished answers | Breakdown |
|---|---:|---:|---|
| GPQA-Diamond, N=100 (`fingertap/GPQA-Diamond`) | 83/100 = 83.0% (Wilson 74.45-89.11%) | 83/88 = 94.32% (87.38-97.55%) | base 67/100; 30 base truncations -> 18 finished on retry (16 right, 2 wrong); 12 still length at 16,384; 5 wrong finished answers, all explicit and parsed correctly. |
| first 20 subset (`results/quality_gpqa20_resolved.json`, `quality_gpqa20_base.json`, `quality_gpqa20_retries16k.json`) | 18/20 = 90.0% | 18/18 | pre-W8 DLL, custom 262.5 W profile. Base 15/20; retries passed for 4, 9, 12; 10 and 18 still length. |
| extra 80 subset (`results/glimmer_gpqa_extra80_release.json`) | 65/80 = 81.25% | 65/70 = 92.86% | release W8 DLL `ecd92e74...`, stock 350 W profile. Base 52/80; 10 still length [28,30,41,46,69,71,76,87,88,97]; 5 wrong [31,42,43,70,72]. |
| GSM8K, first 40 (`openai/gsm8k`) | 39/40 = 97.5% | 39/39 | low effort, strict visible content, no truncations (`results/quality_gsm8k40_low.json`). |
| HumanEval, first 40 (`openai/openai_humaneval`) | 40/40 = 100% | 40/40 | low effort, live unit tests with the fixed extractor (`results/quality_humaneval40_low.json`, regraded file). |

Five of the 88 finished GPQA answers were wrong. All five ended with an `Answer: X` that matched
the stored prediction, so none is a parsing error. At least two golds are debatable: in question
72 the model argued for "pre-initiation complex" because yeast pheromone arrest happens in G1,
where the pre-replicative complex exists but the pre-initiation complex does not, while the
stored gold is "pre-replication complex". Question 70 is also arguable. I did not adjust the
strict count.

The N=100 set is not one clean run. The first 20 came from the pre-W8 build on the 262.5 W
profile and their JSON has no `dll_sha256` or profile field. The other 80 came from release DLL
`ecd92e74...` on the 350 W stock profile, recorded in that file's config. The W8 dispatch needs
`n_batches >= 120` and does not fire on short GPQA prompts, so it should not change the output,
but a single-binary rerun of all 100 is still missing.

A 65,536-token retry on the first five of the twelve still-length cases (then stopped to free
the GPU) got indices 30 and 41 right, got 10 and 18 wrong after they stopped, and index 28 still
ran to 65,536 tokens without looping. That file is `results/glimmer_gpqa_resolve12_65k.json`.
The other seven were not run.

There is no official Meta GPQA-Diamond score for Muse Glimmer 1.5 in the model card or the
evaluation methodology, and GPQA is not in Meta's evaluation list. The 90.91% figure that gets
attached to it belongs to another model. Meta's verified settings are xhigh effort, temperature
1.0, top_p 0.95 and top_k 64; Meta did not specify a max_tokens for GPQA because it does not
run GPQA.

GSM8K and HumanEval are N=40 each. The other local models' GPQA numbers in the table below are
first-20 runs, so the CIs are wide and the protocols differ.

Tool call + tool-result roundtrip passed (`get_weather` Paris -> correct 17 C sunny answer, 1.13 s
stage 1, 0.28 s cached stage 2). Five captured legacy mixed-client fixtures replayed 5/5 HTTP 200
through the compatibility proxy: `raw_001` returned visible content `"AD"` with 20 top-logprobs
(`AD -0.008`, `OVER -6.543` in the pre-W8 capture; post-W8 replays returned `OVER -6.543` to `-6.574`
depending prompt-cache/full-prefill state, with content `AD` and top-20 logprobs present in all
runs; this logprob drift is not claimed bit-identical); streaming and tool calls passed,
`include_usage` emitted. Private fixture payloads are not redistributed; sanitized outcomes in
`results/legacy_fixture_replay.json`.

## Comparison to other local stacks on the same rig (262.5 W custom baseline; pre-W8 tables unless noted)

All quality numbers below use the same strict visible-content grading and fixed HumanEval harness.
GPQA truncation policy is uniform: base max_tokens 8192, retry every `finish=length` at 16384,
still-length = fail (GSM8K base 4096, retries at 8192 for Cascade truncations).

| Stack | Short decode (wall unless marked) | 32K / 126K decode (server) | 523K decode / prefill (server) | Prefill ~128K (server) | GPQA / GSM / HE |
|---|---:|---:|---:|---:|---|
| **glimmer-turbo** (INT4 Q4_K + Q4U packing + adaptive 32-tree, 512K q8_0 KV) | **145-175** (explain final wall; 156-178 server) | **386 / 260** | **73.2 / 587.5** | 962 | **83/100 / 39/40 / 40/40** |
| Qwen4-35B-A3B (Seppia v0.7.0 profile 500,224 ctx, DFlash2+vision, top_k 20) | 282-364 (effort high) | 279.5 / 226.0 | - | 6,839 | 18/20 / 39/40 / 40/40 |
| Qwen4-35B-A3B Seppia v0.8.1 (external vendor claims, not locally reproduced; BUSL-1.1) | not measured | 329 @224K depth seal2; 347 agent (decode) | 512K seal2 profile | 7,362-9,395 | not measured |
| ExLlamaV3 1.7.4 + TabbyAPI + sm86 Tree-16 (512K q4 KV) | 66-128 (effort; 79-82 explain) | 75.0 / 50.5 | 34.7 / 646.5 | 1,306 | 19/20 / 39/40 / 40/40 |
| Nemotron Cascade-3 Q4_NL (512K f16, no drafter, text-only) | 169-176 (explain; 175-178 server) | - | - | - | 12/20 / 40/40 / 37/40 |
| llama.cpp master + [PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154) Glimmer baseline (256K f16) | 66-82 (explain wall; 66-86 server) | - | - | - | - |
| TQLLM 3.5.0 TQ_L (512K q8) | ~33 (T=1, no draft; single local probe) | - | - | - | - |

**GPQA sample sizes differ:** glimmer-turbo's 83/100 combines the first-20 subset (18/20) and extra-80
subset (65/80) described above; Qwen4 (18/20), ExLlama (19/20) and Cascade (12/20) are first-20 only.
GSM8K/HumanEval are N=40 each. Do not rank models on the N=20 GPQA numbers.

Cascade resolved fractions: GPQA 12/20 (base 6/20), GSM8K 40/40 (base 38/40), HumanEval 37/40.
ExLlama GPQA 19/20 (base 17/20 + retries 9,18 pass, 10 still length).
Comparison raw JSONs are shipped in `results/comparison_*.json` (Qwen4 effort/prefill, ExLlama
bench/effort/prefill/concurrency/1M needle/stock, Cascade bench, llama.cpp baseline bench).
No raw GPU-VRAM snapshot or 1M during-prompt peak snapshot was saved for the Cascade and ExLlama
comparison runs; those figures are omitted rather than estimated.

Comparison notes:
- Qwen4-35B-A3B is **1.7-2.7x faster on identical short effort-high prompts** (per prompt: code
  1.96-2.38x, prose 2.32-2.70x, math 1.68-1.92x; wall-derived), **5.91x faster at ~33K** and
  **7.11x faster at ~126-130K** cold prefill (server), while glimmer-turbo is 1.38x faster at ~32K
  depth decode and 1.15x at ~126K depth decode (server). Qwen4's local Seppia profile caps
  hand-written ctx at 500,224 (the Qwen4 model natively supports 1,048,576).
- Glimmer's external advantages (not locally reproduced):
  [Artificial Analysis v5.1](https://artificialanalysis.ai/articles/meta-muse-glimmer-1-5) index
  **31 vs Qwen4 24**; Meta's launch comparison lists output tokens per task **66.2K vs 205.1K**;
  vendor-reported Meta launch numbers are DeepSWE **74.1 vs 61.8** and Terminal-Bench 4.1 **34.8% vs
  21.2%**. These external/vendor numbers are not reproduced here.
- Nemotron Cascade-3 Q4_NL is text-only with no drafter; lower quality on our suite; not chosen.
  ExLlamaV3 sm86/Tree-16 is the ExLlama fallback: idle 21,971 MiB / 2,352 MiB free at 1M, 904,849
  prompt tokens completed at 424.7 prefill / 11.0 decode (server) with `recalled=false` (only a
  needle prefix in the truncated reasoning trace); 1M is tight/headless-only, not recommended.
- glimmer-turbo is a young community patch (upstream created 2026-12-19, single maintainer, Linux
  focused); we audited the patch, verified hashes, and tested 512K/tools/vision/concurrency, but
  long-term stability remains unproven. Keep fallback launchers available.

## Tuning sweeps (pilot, defaults kept)

`results/tree_sweep.json` (single run per workload/config, 384-token prompts, T=1.0/top_p=.95/top_k=64;
single-run variation is ~5-10%, so treat as a pilot):

| SPEC_TREE_N / GROW | explain warm | explain | code | prose |
|---|---:|---:|---:|---:|
| **32 / 0.01,0.5,0.8 (default)** | **171.6** | **178.1** | 178.5 | **165.4** |
| fixed 16 | 153.7 | 168.9 | 171.8 | 156.1 |
| fixed 24 | 154.1 | 148.2 | 170.3 | 124.3 |
| fixed 32 | 145.5 | 148.0 | 140.9 | 118.7 |
| 32 / 0.02,0.7,0.9 | 153.3 | 165.2 | **186.6** | 145.1 |
| 32 / 0.0,0.3,0.6 | 159.6 | 160.2 | 160.0 | 165.0 |

Default N=32 adaptive was best overall in this pilot; early-stop helped code slightly but lost
prose/explain. `results/batch_sweep.json`: `LLAMA_ARG_BATCH` 1536/2048/3072/4096 gave the same 32K
prompt prefill (~1,453-1,463 tok/s) and wall time (22.8 s); 32-token decode samples were too short to
conclude decode differences, so 1536 (upstream default) is kept. `--spec-draft-n-max` sweep
(4/6/8/10/12/15) in `results/draft_n_sweep.json` was **inconclusive**: no setting won all four
workloads (n=6 beat 15 on 3/4; n=10's 255 tok/s code outlier had 34% acceptance; single-run T=1.0
variance ~+/-10%), so 15 is kept for parity with the upstream launcher (the built binary's own
`--help` default is 3).

## Warm-step profiling and tested safe levers (defaults retained)

`results/profiling.json` (built-in LPROF + Nsight Systems 2025.5.2 `--cuda-graph-trace=node`; one
384-token request, 95 steps, context 170->554; per-step GPU time rises ~21.8->23.3 ms as attention
grows, mean reported):
- Exact GGUF packed tensors (file padding excluded): target **14.529897 GB** + draft **1.760036 GB**
  = **16.289933 GB**. Actual per-step traffic **>=15.683 GB**: u4 15.457775 GB (target layers+output
  13.772024 + draft unique Q4U excl fc 1.212790 + partial output-head selector re-read 0.322469 +
  inject fc+k/v 0.150492) + BF16 conv/selector_hidden 0.2249 GB (predecessor/successor 0.2069 GB are
  row-indexed via `dflash2_score`, never full-matrix read). Floors: nominal 16.75 ms, practical
  843.6 GB/s 18.59 ms.
- Mean GPU busy **22.9703 ms/step** = listed graph chunks 22.9095 (target 19.9828, draft 2.7097,
  inject 0.2170) + **0.0608 ms 190 non-graph top-k kernels**. u4_mul_mat **19.7421 ms** -> **783.0
  GB/s = 92.8% practical / 83.6% nominal**. Target grids: ffn gate+up 8.504 ms/7.181 GB = 844 GB/s;
  output head 0.839 ms/0.699 GB = 833 GB/s; ffn_down+wo 6.018 ms/4.327 GB = 719 GB/s (bimodal;
  individual split not tagged); QKV+gate 2.128 ms/1.535 GB = 721 GB/s; two tiny grids 0.052 ms.
  Draft u4 2.006 ms, BF16 0.3456 ms/0.2249 GB = 651 GB/s, selector 0.053 ms.
- Non-u4 GPU **3.228 ms** = BF16 0.346 + non-weight 2.883 (incl. top-k 0.061; attention/qkv/combine
  1.007, RMS norms 0.544, u4_quantize 0.345, fused norm+add+quantize 0.363, draft conv/norm/attn
  ~0.70, softcap/mask/etc). LPROF wall step **23.358 ms** -> host gap **0.388 ms** (LPROF host
  phases are non-additive due async/queue boundaries).
- Realistic floor under unchanged kernels = practical weight 18.590 + non-weight GPU 2.883 + host
  0.388 = **21.860 ms** (unrounded 21.8605; ~187 tok/s at 4.09 emitted/step); measured +**1.498 ms (+6.41%)**. Warm
  tree-sweep 23.75 ms / 4.09 emitted/step = 172.0 predicted vs 171.6 measured tok/s.
- Tested safe levers (all matched or lost to defaults; not proof of global optimality): U4_PREFETCH
  0/512/1024/2048/4096/8192 KiB (interleaved default 23.78/23.97 vs pf0 23.83/24.10 ms); graph chunk
  size 0/256/1024/2048/4096 (chunk0 23.87/24.15 vs default 23.78/23.97); 8 alternative non-swiglu
  Q4U block/warp/clamp configs (exploratory non-interleaved sequence with temporary env dispatch
  reverted and DLL restored; default first 23.441 ms, closest alternatives +0.98-1.15% within drift,
  others slower to 26.38 ms); `LLAMA_ARG_UBATCH` 512/1024/1536/2048 (32K prefill 1479.7/1458.3/
  1407.8/1399.6 tok/s, 1K 1441.8/1281.9/1198.7/1060.1; single ordered run, default best both);
  U4_BITS=16 ~3% slower. Follow-up `results/knob_sweep.json` then tested `SMALLOPS_TOPK=0` (+0.22%
  noise), `U4_FUSION=0` (+10.15%), `DRAFTOPT=0` (+5.20%), `SMALLOPS=0` (+5.07%), `LOOPOPT=0` (+0.84%)
  and `LLAMA_Q4U=0` (+54.39%): all slower/neutral, defaults kept. Remaining untested: only
  `SPEC_TREE_MODEL` (no alternate artifact exists) and bit subsets of fusion flags (defaults all-on).
  Closing ~6.4% needs new small-grid Q4U scheduling/fusions, not tested configuration.
- Shape-specific Q4U schedule attempt (`results/u4_sched_attempt.json`): `nt=1,nw=3,nv=2` for
  non-swiglu `nu=16`/`nu=78` was **0.18-0.24 ms (2.6-3.7%)** faster on the isolated wo+ffn kernel
  group in archived nsys sweeps but **+0.72% slower sustained end-to-end** across 8 alternating server
  runs (24105.6→24278.8 us/step, TPS 165.43→162.56; 2048-token probe +0.75%, n=2 clock sampling,
  causality unproven) → rejected, source/DLL restored byte-exact. Acceptance knobs with fixed seed:
  default 1739/8362=20.8%; `SPEC_TREE_FIT=0` 18.6%; `SPEC_TREE_SFX=0` 19.5%; TPS means 173.6 vs
  159.5/163.9 (n=6 noisy, directional only); `p_min`/`n_min` unused by the tree builder path.
  Defaults kept.
- Small-kernel norm-fusion attempt (`results/norm_fusion_attempt.json`): fusing residual
  `rms_norm(fused_add)+rms_norm(fused)+u4_quantize` for the Q4U path reduced kernels/step 758→659 (-13.1%)
  (-17.7%) and non-weight GPU 2.883→2.670 ms (-0.213 ms), but total GPU busy only 22.970→22.876 ms (-0.094 ms, inside clock noise);
  16 balanced sustained server runs were wall-neutral (23962.5→23946.1 µs, -0.068%, paired t~-0.52, TPS 170.55→168.81).
  Reasoning matched 3/4; final content empty in all (max_tokens=96 consumed by reasoning); top tokens equal; first-16-token logprob diff 0.0065. Rejected; source/DLL restored byte-exact. Evidence also
  `results/norm_fusion_verify.json`. Warmup-balanced norm-fusion recheck: 24273.1→24252.8 µs
  (-0.08%, neutral; `results/norm_fusion_warmup_ab.json`).
- L2::256B u4 cache-hint attempt (`results/l2prefetch_attempt.json`): `ld.global.cg.L2::256B` was
  faster in a separate nsys capture (GPU busy 22.970→22.662 ms, non-swiglu u4 9.9615→9.801 ms) but
  **+0.59% slower** in warmed 8-run sustained A/B (24195.2→24338.5 µs); rejected and `u4-kernels.cuh`
  restored byte-exact (`246105b1…`), DLL release-exact.

## v0.2.0 accepted long-context W=8 attention patch (bit-identical)

`patches/glimmer-w8-attn.patch` changes only `ggml/src/ggml-cuda/smallops.cu` to dispatch
`smallops_attn<8>` when `n_rows % 8 == 0 && n_batches >= 120 && ref_groups*n_batches >= 480`, keeping
`n_chunks` from the W=4 layout. Each block handles 8 query rows instead of 4 (half the duplicated
K/V loads/raw copies/shared-tile unpack) with unchanged per-row arithmetic; short (<~7.7K) and SWA
regimes keep W=4 (an unarchived exploratory all-context W=8 capture showed a large SWA regression because those grids would use half the SMs).
- Parity (retained full payloads in `results/w8_parity_full.json`): canonical UTF-8 JSON SHA-256
  of the full old/new `choices[0].message` and draft counts identical at 648-token/512-out
  (`022d303a...`, draft 504/487), 31,410-token/512-out (`6701ce72...`, draft 2190/365), and
  119,388-token/256-out (`24e7cab4...`, draft 345/232); retained rerun step -0.64%/-0.60%/-2.59%
  and decode +0.66%/+0.59%/+2.76%. Earlier timing runs (`w8_ab32k_*`, `w8_ab126k_*`) also logged
  identical draft counts/steps/prompt tokens; their response hash prefixes were stdout-only and not
  archived as full payloads, so the retained full-message file is the primary parity evidence.
- LPROF end-to-end (~119,387 prompt tokens, 256 output tokens, 262.5 W): step mean
  **33,886.2 -> 32,581.0 us (-3.85%)**, target inject 29,378.3 -> 28,181.2 us (-4.08%), server
  decode **359.41 -> 373.95 tok/s (+4.05%)**, predicted decode 709.50 -> 681.91 ms; prefill
  103.19 -> 100.72 s (includes run-order/clock variance).
- ~31,409 prompt tokens, 512 output tokens, opposite-order old/new pairs: step 26,906.3 -> 26,808.1
  us (-0.36%) and 27,285.4 -> 26,752.9 us (-1.95%), average -315 us (-1.16%); decode +0.36% /
  +2.01%.
- Nsight 32K prompt/64 output (one capture, raw artifacts deleted): global long-attention kernel grid
  `[20,4,2]` 14.774 ms -> `[20,2,2]` 14.095 ms (-4.6%, 96 calls); SWA `[10,4,2]` kept W=4
  (6.241 -> 6.500 ms capture noise); prefill smallops_attn total 3121.5 -> 3049.8 ms (-2.30%).
- Prebuilt release v0.2.0 zip SHA-256 `7757ebea629498a3ff85b49c67dd8ab272b7b208a9345c36b420435ad4e7b24b`
  (63,708,402 B); new `ggml-cuda.dll` SHA-256 `ecd92e7416f4d71c963fa9a97c62545bfdda3333b20af67400d43148a84a1977`
  (70,227,456 B), other 8 files unchanged from v0.1.0.
- 512K paired full-message parity (`results/w8_512k_parity.json`): same 505,540-token deterministic
  prompt, seed 2026, 64 output tokens, old v0.1.0 then new v0.2.0 W8 DLL in fresh processes. Full
  `choices[0].message` SHA-256 identical (`609b04962a89...`) and draft counts identical (56/105).
  Old wall 985.5 s, prefill 522.71 tok/s, decode 129.54 tok/s (predicted 486.34 ms); new wall 873.8 s,
  prefill 592.22 tok/s (+13.3%), decode 138.35 tok/s (+6.8%, predicted 455.37 ms). Both runs have
  64 predicted tokens and 56 accepted drafts -> **8 decode steps**: predicted time per step is
  **60.79 ms old (486.341/8) vs 56.92 ms new (455.365/8), -6.37%**. Old->new was sequential, not
  interleaved, so timing still includes order/clock effects; parity is exact.
- 512K W8 rebenchmark (`results/w8_512k_needle.json`, unpaired 520,463-token prompt/64 out):
  wall 837.58 s, prefill **622.37 tok/s** vs old reference 587.33 (prompt +1.5% longer), decode
  **123.04 tok/s** at 40.0% acceptance (54/135, mean len 7.00) vs old 73.24 at 21.3% (48/225,
  len 4.20). That run has 64 predicted / 54 accepted -> 10 decode steps, **51.20 ms/step**
  (predicted time / 10). It uses a different, longer prompt and different acceptance than the paired
  parity run, so do not compare 51.20 ms with 56.92 ms as a controlled delta; the decode TPS rise in
  this unpaired run is mostly acceptance/tokens-per-step. Needle was not surfaced in the first 64
  reasoning tokens.
- Rejected follow-up Q4U column-split `ncg=1` nt1/nw3 grid(2,416) attempt for nu78: identical
  acceptance but step 31022.6 vs 24004.9 us (+29.2%; weights read twice, no effective L2 sharing);
  restored; `results/u4_split8_attempt.json`.
- Rejected follow-up Q4U software-pipelined double-buffer `pipe` template attempt: warmed balanced
  8-run sustained A/B regressed 27935.07 -> 29720.45 us (+6.39%, every pair/block); restored;
  `results/u4_pipe_attempt.json`, `results/u4_split8_attempt.json`.
- Rejected follow-up Q4U `ld.global.cs` evict-first cache-operator attempt: warmed balanced 8-run
  sustained A/B regressed 24881.88 -> 26242.53 us (+5.47%; first balanced block +1.9%); restored;
  `results/u4_cs_attempt.json`, `results/u4_pipe_attempt.json`, `results/u4_split8_attempt.json`.
- Rejected follow-up Q4U intra-warp next-unit `prefetch.global.L2` attempt: warmed balanced 8-run
  sustained A/B regressed 23976.7 -> 29120.68 us (+21.45%); restored; `results/u4_unitprefetch_attempt.json`, `results/u4_cs_attempt.json`, `results/u4_pipe_attempt.json`, `results/u4_split8_attempt.json`.
- Rejected follow-up small-grid Q4U schedule `nt=1,nw=3,nv=1`: warmed balanced 8-run sustained A/B
  regressed +227.98 us (+0.95%) per step (old mean 24119.95 vs new 24347.93 us); restored.
  `results/u4_nt1nw3nv1_attempt.json`, `results/u4_nt1nw3nv1_dll_ab2.json`.
- Remaining-knob sweep (`results/knob_sweep.json`, fixed seed, 3x256): default step 24004.9 us;
  `SMALLOPS_TOPK=0` +0.22% (identical acceptance, noise); `U4_FUSION=0` +10.15%; `DRAFTOPT=0`
  +5.20%; `SMALLOPS=0` +5.07%; `LOOPOPT=0` +0.84%; `LLAMA_Q4U=0` +54.39%. Defaults retained;
  `SPEC_TREE_MODEL` has no alternate model artifact. The ~1.5 ms short-context profile residual is
  unchanged; short and SWA paths use the original kernel instantiations.
Raw: `results/w8_attn_attempt.json`, `results/w8_attn_nsys.json`, `results/w8_parity_full.json`,
`results/w8_512k_needle.json`, `results/knob_sweep.json`, `results/u4_nt1nw3nv1_attempt.json`, `results/u4_unitprefetch_attempt.json`, `results/u4_cs_attempt.json`, `results/u4_pipe_attempt.json`, `results/u4_split8_attempt.json`.

## v0.3.0 accepted long-context bundle (mask-free attention + hybrid SWA/global KV + Q8_blk + Windows mmap fix)

**Artifacts and verification (2026-12-20).** Incremental `patches/glimmer-v030-longctx.patch`
(SHA-256 `c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35`, 105,292 B,
24 files, +1,280/-193) applied over the pinned llama.cpp tarball + `glimmer-turbo.patch` +
`glimmer-w8-attn.patch`: a fresh temporary mirror extraction passes `git apply --check`
(exit 0), applies cleanly, and matches all 24 source file SHA-256 hashes to the build tree.
v0.3.0 `ggml-cuda.dll` SHA-256 `f57e4a6407dbfb0b82bf5fa9695227849319d98f7698e3debec617d6ac059a71`
(70,793,216 B); `llama-server.exe` SHA-256
`e21166dc88fefa2d74de6d24b1f70d2697b20b5bab1d4f97a41bb4682632d82a` (11,264 B); rollback W8 DLL
`ecd92e7416f4d71c963fa9a97c62545bfdda3333b20af67400d43148a84a1977` (70,227,456 B). Prebuilt
v0.3.0 release asset `glimmer-turbo-win-cu131-sm86.zip` was SHA-256
`323278da9c768155783f860e291adf67c2f20ed29aadc9f320698260f13f1a47` (64,003,341 B). v0.3.1 keeps
the same GPU binaries and rebuilds only `llama-common.dll` (SHA-256
`de62e6634bba2e94618032fc95d3b28ac267be24695cafaaff14e51f35aad125`, 9,851,392 B) for the native
no-think parser patch. Current v0.3.1 release asset `glimmer-turbo-win-cu131-sm86.zip` SHA-256
`7f4f86617cc8c6dbd5b02d9d3049e3e6c132ae8c05dac1a4bb874fdc0613248c` (64,243,228 B; local build
file `glimmer-turbo-win-cu131-sm86-v0.3.1.zip`; 9 runtime binaries + `README-release.txt`, no NVIDIA
DLLs). Feature
kill-switches: `GLIMMER_Q8_ATTN` defaults to `auto` in the binary (`Q8_blk` on `q4_1` K only; `start.ps1` exports `1` by default, and `0` keeps dense 2-plane Q), `GLIMMER_MASK_FREE=1`
default (0 restores dense F16 KQ masks). Public sanitized evidence:
`results/glimmer_v030_512k_1m.json` (includes all 52 parsed `cuobjdump` entries, source hashes,
loads, benchmarks); machine-checked proofs: `proofs/verify_kernel_proofs.py`.

**Kernel resources (`cuobjdump --dump-resource-usage`, sm_86, 52 `smallops_attn*` kernels).**
Key kernels:

| Kernel | REG | STACK | SHARED | LOCAL |
|---|---:|---:|---:|---:|
| `smallops_attn_q8blk_maskfree<4, KQ4, VQ4>` (8 instances) | 249-255 | **0** | 38,912-43,008 | 0 |
| `smallops_attn_q8blk_maskfree<4,0,1>` | 252 | **0** | 41,984 | 0 |
| `smallops_attn_q8blk_w16_maskfree<1,1>` | 128 | 40 | 39,936 | 0 |
| `smallops_attn_q8blk_w16_maskfree<0,1>` | 128 | 32 | 43,008 | 0 |
| `smallops_attn_q8blk_w16_maskfree<1,0>` | 128 | 40 | 44,032 | 0 |
| `smallops_attn_q8blk_w16_maskfree<0,0>` | 128 | 24 | 47,104 | 0 |
| non-Q8_blk `smallops_attn_maskfree<4/8,*>` | 255 | 0-56 | 38,912-46,080 | 0 |

W16 mask-free adds only 8 B stack over non-maskfree W16 (24-40 B vs 16-32 B) at the same 128
registers. `get_alloc_size` returns `ggml_nbytes(dst)` for compact-mask nodes (avoids reserving
unused dense F16 K/V temp during graph reserve); the compute-time fail-closed `GGML_ABORT` in
`ggml_cuda_flash_attn_ext` and CPU op guard remain.

**Windows RAM / mmap WorkingSet fix.** `llama-server` WorkingSet was **16,468.5 MiB before the
fix -> 3,071.5-3,177.5 MiB after** at 120K tokens; v0.3.0 held **2,897-3,347 MiB** from 32K
through 1M despite the ~14.6 GiB model file (~13.3-16.9 GiB host RAM avoided). This works
because mmap views are released when all tensors are GPU-offloaded; partial CPU offload keeps
the mappings.

**Mask-free attention measured savings (load/idle, 2 s settle):**

| Config | WorkingSet MiB | Private MiB | GPU used / free MiB | Notes |
|---|---:|---:|---|---|
| 512K q4_1/q4_1 MF=1 | 3,090.0 | 22,877.1 | 18,752 / 5,571 | -510.2 WS, -1,145.8 private, -754 GPU vs MF=0 |
| 512K q4_1/q4_1 MF=0 | 3,600.2 | 24,022.9 | 19,506 / 4,817 | dense fallback |
| 512K q8_0/q8_0 MF=1 | 3,088.5 | 24,333.8 | 20,177 / 4,146 | |
| 1M q4_1/q4_1 MF=1 | 3,143.2 | 25,012.9 | 20,922 / **3,401** | -1,021.7 WS, -2,685.0 private, -1,598 GPU vs MF=0 |
| 1M q4_1/q4_1 MF=0 | 4,164.9 | 27,697.9 | 22,520 / 1,803 | dense fallback |
| 1M q8_0/q4_1 MF=1 | 3,143.5 | 26,473.0 | 22,318 / **2,005** | |
| 1M q8_0/q4_1 MF=0 | 4,164.7 | 29,155.6 | 23,886 / 437 | |

The measured deltas are close to the dense F16 mask theoretical size (512 MiB at 512K, 1,024 MiB
at 1M) with allocator/graph-reserve effects included. Prefill mask traffic at 1M (`-ub 512`)
drops from ~1.0005 TiB to 4.00 GiB (256x). Mask-free is a memory enabler, not a decode speedup;
it requires single stream, so `-np 2` non-unified servers fall back safely to dense masks.

**505K Q8/Q8 head-to-head (505,540-token prompt, seed 2026, jinja template, max 256):**

| Metric | `w8_orig` baseline | v0.3.0 MF+Q8_blk+W16 | Delta |
|---|---:|---:|---:|
| Prompt tokens | 505,540 | 505,540 | = |
| Prefill tok/s | 569.26 | **686.45** | **+20.6%** |
| Decode tok/s | 168.87 | **223.50** | +32.3% |
| Draft accepted/generated | 230/367 (62.7%) | 234/315 (74.3%) | trajectory differs |
| lprof `srv.step` mean | 60.94 ms (p50 57.89) | **54.40 ms (p50 51.06)** | **-10.7% mean / -11.8% p50** |
| Full message SHA-256 | `75e002f8...a05` | `75e002f8...a05` | **identical 256-token output text** (draft counts shifted slightly: `234/315` vs `230/367`, since `GLIMMER_Q8_ATTN=1` is approximate; `GLIMMER_MASK_FREE=1` alone and `GLIMMER_Q8_ATTN=0` are bit-identical) |
| Idle VRAM / WorkingSet | - | 20,284 MiB used (4,039 free), WS 3,089.2 MiB | |

The decode tok/s rise includes higher draft acceptance on this trajectory while the final full
message SHA-256 is identical, so the clean kernel-latency delta is the lprof step mean -10.73%
and p50 -11.82%; prefill +20.59% is direct.

**505K Q4_1/Q4_1 + SWA Q8_0 (middle/long-context config):** 506,072 prompt tokens, prefill
**657.22 tok/s** (770,016 ms), turn1 decode 512 tokens at 71.74 tok/s (draft 377/2026 = 18.6%),
lprof `srv.step` mean **52.88 ms** (p50 51.70, p95 58.63), active VRAM max 19,698 MiB (free min
4,625), idle WS 3,088.6 MiB. **Needle verbatim recall TRUE**: `NEEDLE-C505-Q4-512K-9F3A`
appeared verbatim in the full assistant message reasoning trace (512-token cap left visible
content empty, `finish=length`). **3-turn cached tool call PASS**: turn 2 prompt 506,612 tokens
with **506,067 cached**, finish `tool_calls`, `get_weather {"city":"Paris"}`, `tool_call_ok=true`;
turn 3 prompt 507,094 tokens with **507,038 cached**, 260 completion tokens, finish `stop`, visible
content `"It is sunny in Paris at 17°C."`, wall 3.666 s.

**512K `-np 2` (no `-kvu`, Q4_1/Q4_1, mask-free env=1):** server reports `n_slots = 2,
n_ctx_slot = 262144, kv_unified = 'false'` (each 262,144, not two 512K slots). Idle VRAM 19,281 MiB
used / 5,042 free (MF=0 19,251 used; compact mask is inactive for n_stream=2, safe dense fallback).
Two concurrent ~1.4K prompts + 64-token replies passed (walls 2.752 s / 2.729 s, prefill
688.6/689.6 tok/s, decode 82.9/85.9 tok/s, markers present), active VRAM max 19,470 MiB / free
min 4,853 MiB; no log errors.

**TRUE 1M context (`-c 1048576`, q4_1/q4_1 + SWA q8_0/q8_0, `SPEC_TREE_N=16`, mask-free + Q8_blk).**
Loads cleanly in 23.73 s with 3,538 MiB free idle (20,785 used), WorkingSet 3,143.7 MiB, private
25,012.5 MiB. Real needle test: prompt **856,289 tokens** (target 880K, depth 0.5), max 256 output;
**verbatim needle recall TRUE** (`NEEDLE-MEGA-1M-7C4E-872K` in reasoning trace, `finish=length`
content empty at cap, graded against full message). Prefill **468.47 tok/s** (1,827,836.7 ms),
decode **57.96 tok/s** (4,399.5 ms / 256 tokens; draft 194/915 accepted = 21.2%), lprof `srv.step`
mean **72.16 ms** (p50 69.88, p95 79.46). Active VRAM max 21,951 MiB / free min 2,372 MiB.
Honest scope: full 856K prefill was run on q4_1/q4_1 only; q8_0/q4_1 was load/VRAM-verified
(2,005 MiB free) but not given a second 30-minute prefill; `SPEC_TREE_N=16` vs 32 was not
repeated separately at 1M.

**GPQA rows 0..9 spot check (reasoning_effort=high, base max_tokens=8192 only with no 16K retry, jinja, ctx 32768, seed 2026):**
both v0.3.0 configs scored **9/10** (`q4_1/q4_1` and `q8_0/q8_0`) vs **8/10** pre-v0.3 baseline at the same base 8,192 budget (under the full 16,384 retry protocol, the pre-v0.3 baseline scored **10/10** on rows 0..9 since both rows 4 and 9 passed on retry). At 8,192, row 4 now passes strictly and row 9 remains `finish=length` with no answer. This is
a spot check, not a full N=100 rerun; `glimmer_gpqa_extra80_summary.json` documents the N=100
provenance caveats.

**Unsloth `UD-Q4_K_XL` probe (non-Q4U finding):** file size 15,686,273,120 B, 731 tensors
(418 Q4_K + 313 F32; no Q4_U types in file). `glimmer-turbo` v0.3.0 loads it cleanly in 15.64 s,
idle VRAM 15,777 MiB used / 8,546 free, WorkingSet 2,896.9 MiB, no log errors/warnings. The
quantizer has non-uniform dynamic scales, so Q4_U packing converts no Q4_K tensors (no packing
failure; it is not a Q4_U model). Short 1,396-token probe without draft: prefill 927.1 tok/s,
decode 36.5 tok/s, coherent answer.

**Rejected follow-ups and proofs (`results/glimmer_w16_occ2_rejected.json`).**
- Occupancy-2/W16 128-reg decode attention experiment (32K/120K/256K/505K): **rejected**, baseline (separate from v0.3.0's shipped `Q8_blk` W16 **prefill** kernel for `GLIMMER_Q8_ATTN` active, `n_rows>=64, n_rows%16==0, n_batches>=120`)
  restored byte-exact (`ggml-cuda.dll` `ecd92e74...1977`). `w8_occ2_parity` (128 reg, 16 B stack,
  46,592 B shared) and `w16_parity` matched 648/32K/120K/256K but were equal/slower (e.g. 256K
  `w16_parity` step 47.0-48.9 ms vs 39.49 ms `w8_orig`; 505K `w16_parity` 77.81 ms vs 58.08 ms).
  `w16_82sm` and `w8_occ2` were not bit-exact (32K diff at char 102, 256K different 41-vs-20-chunk
  decode association; 505K same final SHA was coincidence). Nsight 32K substitute: `w16_82sm`
  kernel time 1,648.32 ms vs 1,613.48 ms (+2.16%), total traced 18,729.4 vs 18,597.0 ms (+0.71%);
  `ncu` attach failed `ERR_NVGPUCTRPERM` (no elevation attempted). 120K/256K/505K prefill deltas
  below ~8% are within same-kernel control noise (e.g. 805.0 vs 880.9 tok/s).
- Single-plane per-block-32 INT8 Q (`GLIMMER_Q8_ATTN=1`): **adopted**; QK IMMA per warp per
  64-row batch 64 -> 32 (total MMA 128 -> 96), compile model predicts W16 1.300x / W8 1.325x
  with 128 regs, 8 B stack, 47,104 B shared. On Q4_1 K the added Q8_blk error is numerically free
  (KLD delta <=0.5%, output rel-L2 delta <=0.15%); on Q8 K it adds a second quantization error
  (KLD does not go below 1e-4 in sharp/heavytail distributions).
- INT8 PV: **killed** by numerical risk and issue-bound SASS. On q8_0 V per-head PV error increment
  is 1.146e-2 (31x production f16 PV); on q4_1 V uncentered unsigned q has a DC failure (sharp3
  PV-only error 33.95%, centered fixes numerics but costs more). P32 W16 SASS: 2,986 dynamic
  instr/warp/batch vs 1,537 prod, 270 LSU ops, 84 SHFL vs 4, issue 11,944 vs 8,243 cycles
  -> **0.690x (1.45x slower than prod, 1.88x slower than q8blk)**; P16 worse (0.638x).
- Resident-Q: **killed**; forcing Q in registers gave 88-96 B stack, 220 B spill stores,
  ~248-256 B spill loads, 71 local-spill warp ops vs 2; reloading 4 uint4 + 8 scales from L1 is
  cheaper.
- Machine-checked proofs: `proofs/verify_kernel_proofs.py` (CPU-only, NumPy + exact Python
  int/Fraction) passes all checks for shift-accumulate `mma_s8` bounds, Q4_1 asymmetric dot
  identity/qsum drift, quantizer/unpack parity (`0x6400` nibble trick, `__hfma2` double-rounding
  caveat), and 512K/768K/1M VRAM/roofline capacity model.

## Resource tracking (RAM / SSD / VRAM)

- VRAM (v0.3.0): 512K q8_0/q8_0 mask-free idle 20,177-20,284 MiB used / 4,039-4,146 MiB free;
  512K q4_1/q4_1 mask-free idle 18,752-18,796 MiB used / 5,527-5,571 MiB free; 1M q4_1/q4_1
  mask-free idle 20,922 MiB used / **3,401 MiB free**; 1M q8_0/q4_1 mask-free idle 22,318 MiB
  used / **2,005 MiB free**; `-np 2` 512K Q4_1/Q4_1 idle 19,281 MiB used / 5,042 MiB free.
  Older v0.1/v0.2 numbers: 512K canonical ~20.8-21.1 GiB used / ~3.1-3.4 GiB free; concurrency
  `-Np 2 -Kvu` 21,182 MiB used / 3,141 MiB free; 768K probe 23,206 MiB idle / 23,324 MiB during
  short response.
- System RAM (v0.3.0): Windows `llama-server` WorkingSet was ~16.5 GiB before the mmap fix and
  is **3.09-3.56 GiB** after load/requests at 512K and 1M (loads 2.9-3.3 GiB; `-np 2` 3.35 GiB;
  1M 3.14 GiB idle / 3.56 GiB after request); private bytes 22.9-26.5 GiB include mapped weight
  file pages. Older v0.1/v0.2 snapshots recorded only **1.87 GiB free**
  (`results/snapshot_concurrency.json`) and **1.56 GiB free** with proxy/server loaded
  (`results/snapshot_proxy_live.json`), llama-server WS 19,321-19,759 MiB before the fix. Exact
  values are snapshot-based, not continuous telemetry.
- SSD: weights ~19.2 GB + build ~2 GB; D: free 355.39 GiB at both snapshots and ~353.8 GiB after all
  2026-12-20 tests. Transient slot file for 170,344 tokens = 1,551,217,656 B (~1.44 GiB), deleted
  after use; other slot files 0.6-0.99 GB also deleted. No persistent large artifacts/pagefile deltas
  retained. Exact RAM/SSD values are snapshot-based, not continuous telemetry.

## Raw evidence

All JSON files are under `results/`: Glimmer throughput/prefill/needle/concurrency/vision/tool/tree/
batch/draft sweeps; strict GPQA base/resolved/retries16k for Glimmer, Qwen4, ExLlama, Cascade; the
extended N=100 evidence `glimmer_gpqa_extra80_release.json`, sanitized summary
`glimmer_gpqa_extra80_summary.json`, and partial 65K retry probe `glimmer_gpqa_resolve12_65k.json`;
regraded HumanEval; GSM8K; roofline; `profiling.json` (LPROF/nsys breakdown + negative sweeps);
`comparison_*` JSONs for Qwen4, ExLlama, Cascade and llama.cpp baseline speed; sanitized
`legacy_fixture_replay.json`; v0.2.0 `w8_attn_attempt.json`, `w8_attn_nsys.json`,
`w8_parity_full.json`, `w8_512k_needle.json`, `knob_sweep.json`, `u4_nt1nw3nv1_attempt.json`,
`u4_nt1nw3nv1_dll_ab2.json`; v0.3.0 `glimmer_v030_512k_1m.json` (cuobjdump, parity, loads, 505K,
`-np 2`, true 1M, GPQA spot, UD-Q4_K_XL) and `glimmer_w16_occ2_rejected.json` (rejected
occupancy-2/W16 + INT8-PV/resident-Q audit). Local benchmark timestamps 2026-12-19 23:18 -
2026-12-20 18:13. Every file size and SHA-256 is recorded in `results/MANIFEST.json`; the three
patch hashes and v0.3.0 release zip hash/size are recorded there too. Kernel math proofs are in
`proofs/verify_kernel_proofs.py`.


## Real agentic-serving workload sweeps (2026-12-20, 262.5 W custom Afterburner profile)

Local serving telemetry (25,447 dispatch rows; private payloads not shipped) has median prompts
~33K-153K tokens, 97-99% prompt-cache hit, short completions (~76-489 tokens median; `bash` ~86% of
tool calls, then `read_file`, `edit_file`/`write_file`), and ~12% edit/write turns. Benchmarks used
a real session-transcript prompt + 10-tool schema, production sampling T=1.0/top_p 0.95/top_k 64/
min_p 0, and max 400 output tokens.

**Single-run draft-block sweep (pilot only; trajectory-sensitive):** 170,344-token prompt, 6 cached
agentic turns: `--spec-draft-n-max` 15 = 151.8 aggregate decode tok/s (889 tokens), 10 = 132.6,
8 = 121.6, 6 = 120.5; cold turn decode 130.1 / 113.2 / 94.0 / 115.4. Outputs diverge under T=1
sampling, so this single draw favored the upstream default and high-acceptance trajectories; it is
not a precise per-config comparison (`results/agentic_multiturn_draft_sweep.json`).

**Multi-seed tree comparison (directional, n=5; not statistically significant):** slot-save/restore
of the 170,344-token prompt (1,551,217,656 B; save ~2.1 s, restore ~2 s), then 5 independent seeds x
6 cached turns per config (30 turns each), same server build/profile. Both configs held
`--spec-draft-n-max 15` fixed; only `SPEC_TREE_N`/growth differed. Adaptive default tree
(`SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, effectively 16 rows most steps) gave **123.53
tok/s** mean decode (pooled 121.03), **4.848 tokens/step**, 39.26 ms/step, 29/30 valid tool-JSON
turns. Forced 8-node tree (`SPEC_TREE_N=8`) cut step time to **32.29 ms (-17.8%)** but lowered
accepted output to 3.762 tokens/step and scored **116.45 tok/s** mean (pooled 113.11), 26/30 valid
tool-JSON turns (false cases include max-token length stops, not only parse failures).
Per-seed default−N8 TPS differences were `[-20.45, +17.68, +28.87, +16.27, -6.95]` (wins 3/5; mean
+7.08, SD 20.16, paired t≈0.79; understand T=1 trajectories diverge across tree shapes, so this is
descriptive, not a controlled causal test). Step-time savings did not show a statistically reliable
aggregate win, so the upstream default was retained by risk aversion/parity, not proven optimal.
`n-max 7` was worse than `n-max 15` in a single run (not adopted). `--spec-draft-n-max 15` itself
was **not multi-seed compared** in this experiment; multi-seed n-max 8/10/12/15 and intermediate
tree sizes (N=16/24) remain open validation gaps. Evidence:
`results/agentic_multiturn_seeds_tree.json` (includes paired stats), `agentic_multiturn_tree_n8.json`,
`agentic_agent_tree_sweep.json`.

**Context-length pilot:** four real prompts (35,757 / 39,603 / 91,420 / 170,344 tokens), 5 seeds x
300 tokens, forced N8 vs default: aggregate decode 156.5 vs 169.1 (35.8K), 136.8 vs 133.1 (39.6K),
119.7 vs 145.8 (91.4K), 114.7 vs 100.8 tok/s (170.3K single-turn restored), while step time at
170K was 32.25 vs 37.92 ms. Single-prompt acceptance variance is large (default tokens/step
3.82-5.22 across contexts), so a context-only N8 switch was rejected; default retained
(`results/agentic_tree_context_sweep.json`).

## Hardware profile comparison (single sequential paired observation, 2026-12-20)

**Caveat:** one custom-then-stock pair on the same live server/binary, same prompts/seeds and
identical tokens/step + accepted counts (398/310 cold; 86/73 cached follow). Four profile factors
changed together (power limit 75->100%, V/F curve, +250 MHz memory offset, fan); clocks/power are
recorded but causal attribution is not isolated. Short 3-run explain prompts had different cache
states (custom first cold 0 cached vs stock cached 165 tokens) and stock's third run is a tail
outlier; interleaved repeats and a 350 W+memory-offset composite were not run. Treat the table as a
paired profile-bundle observation, not proof of memory-offset causality. The Afterburner profile was
switched by the operator between runs during testing; this document records each run's profile
where known and does not assert which profile is currently loaded.
Custom = 75% power limit (262.5 W), undervolt/V-F curve, +250 MHz memory offset, fan curve;
Stock = reset default (350 W, zero offsets).

| Metric | 262.5 W custom | 350 W stock | Stock delta |
|---|---:|---:|---:|
| Short 256-token explain decode (3 runs, server tok/s) | 157.6 / 159.2 / 157.4 | 158.1 / 157.8 / 146.1 | ~0 (tail outlier) |
| 35,757-token prompt cold prefill (tok/s) | 1285.1 | **1393.2** | **+8.4%** |
| Cold decode (tok/s; 4.523 tok/step) | **148.6** (30.37 ms/step) | 143.5 (31.44 ms/step) | -3.4% (+3.5% ms) |
| Cached follow-up prefill (tok/s) | **807.0** | 794.2 | -1.6% |
| Cached follow-up decode (tok/s; 6.615 tok/step) | **233.6** (27.99 ms/step) | 224.7 (29.10 ms/step) | -3.8% (+4.0% ms) |
| GPU under load (power, SM, mem, temp, fan) | 247 W, 1575 MHz, **9751 MHz**, 55 C, 62% | 326 W, **1800 MHz**, 9501 MHz, 62 C, 88% | +79 W, +225 MHz SM, -250 MHz mem |

The observed pattern is consistent with the stock bundle's higher SM clock (1800 vs 1575 MHz)
helping compute-bound cold prefill and the custom bundle's higher memory clock (9751 vs 9501 MHz,
+2.6%) helping weight-bandwidth-bound decode, while lowering power (247 vs 326 W) and temperature;
this is confounded and not proven causal. For cache-heavy turns (97-99% prompt hits) the custom
262.5 W profile was faster/cooler in this pair; for frequent cold long prefills stock saved ~8%.
Evidence: `results/profile_quick_262w.json`, `results/profile_quick_stock350w.json`.

## Initial max-context fit probe (2026-12-20, superseded by v0.3.0 1M proof)

`-c 786432` (768K) loaded in 17.69 s with the official INT4 target/draft and CPU-offloaded vision on
the pre-v0.3 W8 DLL: 23,206 MiB GPU used / 1,370 MiB free at idle, a 16-token response (156-token
prompt) completed at 23,324 MiB / 999 MiB free (24,576 MiB total); prompt 521 tok/s / decode 90.4
tok/s / draft 11/45. Archived in `results/ctx_probe_768k.json`. It fits, but leaves <1.5 GiB
headroom; v0.3.0 supersedes it with hybrid KV + mask-free attention: **true 1M** (`-c 1048576`)
q4_1/q4_1 + SWA q8_0 idles at 3,401 MiB free and completed an 856,289-token needle test verbatim,
while q8_0/q4_1 + SWA q8_0 idles at 2,005 MiB free (load/VRAM only). Canonical default remains
524,288 for headroom and speed; 1M is available via `scripts/start.ps1 -Mode 1m` / `-Mode 1m-q8k`.
Not a quality/speed regression claim for <=512K.
