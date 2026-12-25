# glimmer-turbo-win v0.7.0 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 + experimental Linux (`sm_86`) release adding strict zero-fallback vision guards, Shortest-Remaining-Prompt-First (SRPF) scheduling with anti-starvation aging, canonical 3-profile alignment (`1m`, `2m`, `batch64`, `batch128`), and non-toy roofline and production verification gates.

## Highlights

- **SRPF Prompt Scheduler (`patches/glimmer-v070-srpf-sched.patch`):** Orders pending prompt admission by shortest remaining prompt tokens with anti-starvation aging so short interactive requests do not stall behind long prefills.
- **Zero-Fallback Vision Guards (`patches/glimmer-v070-zero-fallback.patch`):** Removes silent CPU fallback (`enable_cpu_fallback`) from `mtmd.cpp`, `common/arg.cpp`, and `server-context.cpp`. Invalid offload combinations and GPU OOM abort explicitly with clear errors.
- **Canonical 3-Profile Alignment (`scripts/start.ps1`, `scripts/start.sh`):**
  - Profile 1 (`1m`): `1,048,576` ctx, `-np 8 -kvu`, global `q4_1` / SWA `q8_0`, Unsloth `UD-Q4_K_XL` / Meta `INT4-Q4_K`.
  - Profile 2 (`2m`): `2,097,152` ctx, `-np 8 -kvu`, global `q4_1` / SWA `q4_1`, `-ot "token_embd.weight=CPU"`, reduced pinned host/cache (`1024 MiB` HiDraft, `1024 MiB` pinned cache, `2048 MiB` cache RAM), `--image-max-tokens 1024`, `--prefill-batch-size 256` for `ISTA GSQ-RCO IQ3_XXS`.
  - Profile 3 (`-Lora` / `--lora`): `Unbound INT4-Q4_K` with optional `Spellbreak F16 LoRA`.
- **Release Asset (`glimmer-turbo-win-cu131-sm86.zip`):** `glimmer-turbo-win-cu131-sm86-v0.7.0.zip`, `65,563,885` B, SHA-256 `c19393844c831b91cd32700ede6e01ae8eb1c1e1b3c2d363b491c84e07b859fb`.

## Key Binary SHA-256s

- `ggml-cuda.dll`: `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c` (`72,109,568` B)
- `ggml-cpu.dll`: `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5` (`1,147,392` B)
- `llama.dll`: `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96` (`3,909,120` B)
- `llama-common.dll`: `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c` (`9,988,096` B)
- `mtmd.dll`: `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96` (`4,340,224` B)

## Verification Summary (RTX 3090 24 GB, Windows 11 + WSL Ubuntu)

- **Profile 2 (`2m`, ISTA `GSQ-RCO IQ3_XXS`, `350 W`):** `1,214,114` active prompt tokens across `8/8` concurrent workers (`max_single_seq_tokens = 163,863`, `exceeds_1m_pool = true`), `16,384` completion tokens in `1,677.738 s` wall, `8/8` recalled, `0` leaks, `23,939 MiB` peak VRAM.
- **Profile 1 (`1m`, Meta INT4):** HumanEval `30/30`, GSM8K `29/30`, GPQA-Diamond `24/30` (`8K` cap, `xhigh`); OpenCode real coding loop `20.677 s` (`6` steps, `7` tools, `84.2%` cache hit, `3/3` unit tests); `N=64` `0` isolation leaks.
- **Profile 3 (`Unbound + Spellbreak F16 LoRA`):** `5/5` capability, `12/12` benign, `0/16` harmful refusals (`Spellbreak`), `sse` gate passed.
- **CPU Tests & Proofs:** `41/41` `unittest` passed on native Windows and WSL Ubuntu (`26.3 s`).
