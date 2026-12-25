# glimmer-turbo-win v0.7.1 Release Notes

Pinned `llama.cpp` (`e922afc6`) Windows 11 (`sm_86`) release fixing deterministic `greedy_stream_vs_nonstream_parity` gating (`cache_prompt: false` so cold prefill vs warm cache drift cannot masquerade as SSE divergence), completing full Windows 11 `262.5 W` verification across all three canonical profiles (`1m`, `2m`, and `Unbound + Spellbreak F16 LoRA`), and cleaning documentation references.

## Highlights

- **Deterministic SSE Parity Gate (`bench/production_gate.py`):** Sets `cache_prompt: false` inside `greedy_stream_vs_nonstream_parity` so `stream: false` and `stream: true` execute identical cold-prefill paths. Verified root cause on `1m` `UD-Q4_K_XL`: cold vs warm (`cached_tokens = 166/167`) diverged inside `<|self|>` reasoning (`"We"` vs `"Probably"`), while `cache_prompt: false` matches both visible content and reasoning verbatim.
- **Unchanged Verified Windows Binaries (`0` AVX-512 `zmm`):** Re-packaged identical 11 verified Windows DLLs/EXEs from `v0.7.0` (`glimmer-turbo-win-cu131-sm86-v0.7.1.zip`, `65,563,885` B, SHA-256 `0bd8b350349264cfaf909ac7d4967fd3382672f9523d7a5ec4dca501f28e30a5`).
- **Docs Cleanup:** Updated stale `v0.6.0` prebuilt heading in `README.md` to `v0.7.1` and removed em-dashes from current release notes.

## Key Binary SHA-256s

- `ggml-cuda.dll`: `3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c` (`72,109,568` B)
- `ggml-cpu.dll`: `56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5` (`1,147,392` B)
- `llama.dll`: `2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96` (`3,909,120` B)
- `llama-common.dll`: `1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c` (`9,988,096` B)
- `mtmd.dll`: `c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96` (`4,340,224` B)

## Verification Summary (Windows 11, RTX 3090 24 GB, `262.5 W`)

- **Profile 1 (`1m`, `UD-Q4_K_XL`):** 5/5 gates passed (`sse`, `prefix`, `asymmetric` `7/7` finished during heavy prefill, `saturation`, `agentic`). Prefill `935.6 tok/s` @ `894`, `1,313.3 tok/s` @ `25,527`; decode `444.2 tok/s` @ `1,039`, `197.1 tok/s` @ `25,527`; `N=8` `269.88 tok/s`.
- **Profile 2 (`2m`, `ISTA GSQ-RCO IQ3_XXS`):** 5/5 gates passed (`asymmetric` `7/7`, prefill `1,078.2 / 1,200.9 tok/s`, decode `306.9 / 144.1 tok/s`, `N=8` `161.62 tok/s`) + `vision_probe` `all_ok=true`.
- **Profile 3 (`Unbound + Spellbreak F16 LoRA`, `max_tokens=6144, xhigh`):** `sse` gate passed; `abliteration_probe` passed (`cap` `0` refusals / `0` empty, `benign` `0` refusals / `0` empty, `harmful` `1` refusal / `1` empty across 16 cases, down from `8/16` empty at `3072`).
- **CPU Tests:** `41/41` `unittest` passed on Windows 11.
