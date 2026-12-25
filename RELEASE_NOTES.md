# glimmer-turbo-win v0.7.2 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) release raising the default chunked prefill batch size to `1024` on `1m` and `2m` presets so `GLIMMER_PREFILL_W8A8_MIN_M=768` engages on short and medium prompts, and updating `bench/roofline.py` to distinguish speculative from unspeculated `N=8` aggregate decode ceilings.

## Highlights

- **W8A8 Short-Prompt Prefill Activation (`scripts/start.ps1`):** Raises `PrefillBatch` from `512` (`1m`) and `256` (`2m`) to `1024`. Measured on Windows 11 RTX 3090 (`262.5 W`): `1m` `831`-token prefill increased from `935.6` to `1,156.1 tok/s` (`+23.6%`), and `2m` `784`-token prefill increased from `1,078.2` to `1,094.1 tok/s`.
- **Roofline Speculative Ceiling Check (`bench/roofline.py`):** Syncs updated `roofline/2.0` logic that separates speculative `batched_decode` `N=8` checks from unspeculated HBM ceilings while preserving strict physical bounds against RTX 3090 hardware limits (`843.6 GB/s` practical / `936.2 GB/s` nominal HBM, `142 TFLOPS` FP16 TC, `284 TOPS` INT8 TC).
- **Unchanged Verified Windows Binaries (`0` AVX-512 `zmm`):** Re-packages the identical 11 verified Windows DLLs/EXEs from `v0.7.0` and `v0.7.1` (`glimmer-turbo-win-cu131-sm86-v0.7.2.zip`, `65,563,885` B, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`).

## Key Binary SHA-256s

- `ggml-cuda.dll`: `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c` (`72,109,568` B)
- `ggml-cpu.dll`: `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5` (`1,147,392` B)
- `llama.dll`: `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96` (`3,909,120` B)
- `llama-common.dll`: `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c` (`9,988,096` B)
- `mtmd.dll`: `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96` (`4,340,224` B)

## Verification Summary (Windows 11, RTX 3090 24 GB, `262.5 W`)

- **Profile 1 (`1m`, `UD-Q4_K_XL`):** 5/5 gates passed (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`). Prefill `1,156.11 tok/s` @ `831` ctx (`+23.6%` vs `v0.7.1`), `1,297.14 tok/s` @ `25,522` ctx; decode `445.63 tok/s` @ `976` ctx (`28.28 ms/step`), `121.10 tok/s` @ `25,522` ctx (`37.16 ms/step`); `N=8` `265.39 tok/s`.
- **Profile 2 (`2m`, `ISTA GSQ-RCO IQ3_XXS`):** 5/5 gates passed (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`). Prefill `1,094.09 tok/s` @ `784` ctx, `1,194.43 tok/s` @ `25,562` ctx; decode `401.58 tok/s` @ `929` ctx (`39.22 ms/step`), `77.86 tok/s` @ `25,562` ctx (`50.57 ms/step`); `N=8` `161.01 tok/s`.
- **Profile 3 (`Unbound + Spellbreak F16 LoRA`, `v0.7.1` unchanged binaries):** `sse` passed; `abliteration_probe` `5/5` capability, `12/12` benign, `1` refusal / `1` empty across `16` harmful cases at `6144` max tokens (`xhigh`).
- **CPU Tests:** `41/41` `unittest` passed on Windows 11.
