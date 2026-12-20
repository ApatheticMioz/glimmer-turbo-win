# Notices and attribution

`glimmer-turbo-win` packages a native Windows build/launch workflow around
[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT), which is a patch
against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) pinned at commit
`e922afc6eaafefa3aafe1ef5a806643171b46841`.

- `patches/glimmer-turbo.patch`: unmodified upstream patch (SHA-256 `8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43`),
  MIT licensed, see `LICENSE.upstream-glimmer-turbo`.
- `LICENSE.llama.cpp`: upstream llama.cpp MIT license.
- `config/glimmer-compat.jinja`: derived from the Muse Glimmer 1.5 chat template published by Meta in
  `meta-models/Muse-Glimmer-1.5-30B-GGUF` (Apache-2.0; see `LICENSE.apache-2.0`) with an added `no_think`
  direct-answer generation-prompt branch for compatibility. Meta and Muse Glimmer are trademarks of
  Meta Platforms, Inc.; this project is not affiliated with or endorsed by Meta.
- `proxy/anthropic_compat_proxy.py`, scripts and benchmarks: our original MIT-licensed code.
- Model weights are **not** included. The scripts download official Meta Muse Glimmer 1.5 INT4 GGUF files from
  `meta-models/Muse-Glimmer-1.5-30B-GGUF` (Apache-2.0 + Meta usage policy). Review that model license/usage
  policy before use.

No warranty; benchmark results are specific to one RTX 3090 + Ryzen 7 7700 + Windows 11 machine and
two documented MSI Afterburner profiles (a 262.5 W custom profile and a stock 350 W comparison; see
README/RESULTS), and will vary with GPU/power/OC/driver/config.
