# patches/ contract

Incremental LF-only patches applied, in order, to a pinned `llama.cpp`
tree. Files in this directory are locked: do not edit them in place.

## Pin

- Upstream commit: `e922afc6eaafefa3aafe1ef5a806643171b46841`
- Tarball SHA-256: `f49fc1fd6fb450aa0e2bb1cfdf26530606913c2cd7f6228a3816d499f228ea89`
- Fetchers: [scripts/build.ps1](../scripts/build.ps1),
  [scripts/build.sh](../scripts/build.sh)

## Chain (order is normative)

| # | File | SHA-256 |
|---|---|---|
| 1 | `glimmer-turbo.patch` | `8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43` |
| 2 | `glimmer-w8-attn.patch` | `01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead` |
| 3 | `glimmer-v030-longctx.patch` | `c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35` |
| 4 | `glimmer-nothink-parser.patch` | `512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0` |
| 5 | `glimmer-v040-1m-concurrency-sm86.patch` | `e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33` |
| 6 | `glimmer-v041-compact-mask-guards.patch` | `14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d` |
| 7 | `glimmer-v060-w8a8-hidraft-maskfree-swarm.patch` | `5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd` |
| 8 | `glimmer-v070-zero-fallback.patch` | `f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908` |
| 9 | `glimmer-v070-srpf-sched.patch` | `ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2` |
| 10 | `glimmer-v073-swa-donor-guard.patch` | `acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67` |
| 11 | `glimmer-cache-prefix.patch` | `250755280aec70b16ac79e429a9ae4e35bc6f56b9241b85e1b1008eaa34c98b8` |
| 12 | `glimmer-v080-kv-rows-f16.patch` | `f660c28443f39f9e7a9f03990159b64fe6599e1f6d465ee802ae13fd7121306e` |
| 13 | `glimmer-v080-mmq-requant-q8.patch` | `654c03ee51548fc397654e18229d50828dd17bb86e5a385a3086c773a53fabb1` |
| 14 | `glimmer-v080-dflash-sched-fix.patch` | `d2ffc124f6836a97d019d0208b44c91e1e6223fad18f88ff5e6df999d5515b9c` |
| 15 | `glimmer-v080-spec-adapt.patch` | `44952365410023d62b983b0fea309816d41d19e3ef7129eca9a85438fe3847fa` |
| 16 | `glimmer-w8a8-direct-pack.patch` | `7b5ebf4006e649613041bd805d6edbd982071231a0aff796e8bf17a069d4da3b` |
| 17 | `glimmer-sfx-long-prompt.patch` | `eeb5c75d78980d2ee3d08bd3348720bd4a7649bb630ea13a3d6740cdb3eb557b` |
| 18 | `glimmer-tp-dflash2.patch` | `8f5b77522eee95bcffa8dff17719875db8e8bc76fa1c66fd77702769e297dbe0` |

The same order, hashes, and commit are enforced in
[../scripts/build.ps1](../scripts/build.ps1),
[../scripts/build.sh](../scripts/build.sh), `tests/test_repo_patches.py` and `tests/_repo_common.py`, and
[../results/MANIFEST.json](../results/MANIFEST.json). Patched CUDA sources
are additionally hash-checked by the build scripts after application.

## Verification

```bash
python -I -m unittest discover -s tests -v
```

Build verification applies the chain to the pinned tarball and checks the
patched CUDA file hashes; see [scripts/CONTEXT.md](../scripts/CONTEXT.md).
CI repeats the apply-and-marker check on Windows and Linux.
