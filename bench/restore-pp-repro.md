# Restore-prefill-after-tree: public reproducibility procedure

Status: procedure only; this synthetic procedure has not been
run. The table in the PR description is already measured (six
paired runs). This document defines how a future reproduction
should be done so its results can be compared.

## Synthetic inputs (no user content)

- Long prompt: deterministic filler built by repeating a fixed
  neutral sentence block with a per-block index, e.g.
  `Record <i>: the quick brown fox jumps over the lazy dog.`
  for `i = 1, 2, ...`, until the server reports an actual prompt
  size of about 30,000 tokens (accept 29,000-31,000; record the
  exact `prompt_tokens` from the response, not the target).
- Short tree primer: one greedy request with 48 predicted tokens,
  temperature 0, fixed seed, before the long request. Both paired
  arms (OFF and ON) must receive the identical primer, so the only
  difference between them is `GLIMMER_RESTORE_PP`. An optional
  separate unprimed control (no primer) may be run for context,
  but it is not one of the paired arms.

## Arms

Two arms on the same isolated server binary, one slot, dual-GPU
layer split 47/53, 1M context allocation, Q8 KV cache, ubatch 256,
`SPEC_TREE_N=16`, and matching adaptive settings in both arms:

- OFF: `GLIMMER_RESTORE_PP` unset.
- ON: `GLIMMER_RESTORE_PP=1`.

Identical sampling for the long request in both arms: temperature 1,
top_p 0.95, top_k 64, min_p 0, fixed seed, 1,800 generated tokens.
Cache disabled for the long request (`cache_prompt: false`) and a
fresh isolated server/cache for each arm. Use an isolated
localhost port distinct from any production server and an ephemeral
API key file; do not record keys, prompts, or raw logs.

## Record

- The server log line `restored prefill plan after tree
  (ubatch=...)` in the ON arm only.
- Wall time, TTFT, prefill tok/s, decode tok/s, GPU energy, VRAM
  peaks, and a hash of the generated token IDs for equality.
- A first-round greedy and sampled-logit comparison between arms.

## Interpretation

Already measured (PR table): prefill 1,545 -> 2,012 tok/s,
decode 75.79 -> 75.70 tok/s, TTFT 19.56s -> 15.02s, total
43.18s -> 38.70s, GPU energy 20.03kJ -> 18.34kJ. Future runs
following this procedure are a reproduction, not a replacement
for those measurements, and must report their own actual prompt
size, seed, and environment.
