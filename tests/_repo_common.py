"""Shared fixtures and expected hashes for the repo tests.

Not a test module (leading underscore): imported by the
``test_repo_*`` modules so the expected patch/release data lives once.
"""
import hashlib
import json
import pathlib
import py_compile
import re
import shutil
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED = {
    "patches/glimmer-turbo.patch": "8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43",
    "patches/glimmer-w8-attn.patch": "01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead",
    "patches/glimmer-v030-longctx.patch": "c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35",
    "patches/glimmer-nothink-parser.patch": "512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0",
    "patches/glimmer-v040-1m-concurrency-sm86.patch": "e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33",
    "patches/glimmer-v041-compact-mask-guards.patch": "14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d",
    "patches/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch": "5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd",
    "patches/glimmer-v070-zero-fallback.patch": "f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908",
    "patches/glimmer-v070-srpf-sched.patch": "ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2",
    "patches/glimmer-v073-swa-donor-guard.patch": "acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67",
    "patches/glimmer-cache-prefix.patch": "250755280aec70b16ac79e429a9ae4e35bc6f56b9241b85e1b1008eaa34c98b8",
    "patches/glimmer-v080-kv-rows-f16.patch": "f660c28443f39f9e7a9f03990159b64fe6599e1f6d465ee802ae13fd7121306e",
    "patches/glimmer-v080-mmq-requant-q8.patch": "654c03ee51548fc397654e18229d50828dd17bb86e5a385a3086c773a53fabb1",
    "patches/glimmer-v080-dflash-sched-fix.patch": "d2ffc124f6836a97d019d0208b44c91e1e6223fad18f88ff5e6df999d5515b9c",
    "patches/glimmer-v080-spec-adapt.patch": "44952365410023d62b983b0fea309816d41d19e3ef7129eca9a85438fe3847fa",
    "patches/glimmer-w8a8-direct-pack.patch": "7b5ebf4006e649613041bd805d6edbd982071231a0aff796e8bf17a069d4da3b",
    "patches/glimmer-sfx-long-prompt.patch": "eeb5c75d78980d2ee3d08bd3348720bd4a7649bb630ea13a3d6740cdb3eb557b",
    "patches/glimmer-restore-pp.patch": "7c9a94604f9747c974e5a605e7d3b8c247dc97aa6581a444bc5f1006756460d5",
}
EXPECTED_RELEASE = {
    "release": "v0.8.3",
    "asset": "glimmer-turbo-win-v0.8.3-cu131-sm86.zip",
    "local_file": "glimmer-turbo-win-v0.8.3-cu131-sm86.zip",
    "bytes": 65494745,
    "sha256": "ca37a412dd337d2f89ce5bd48168e40a50212f90f2cc42e328647978d9b18460",
    "runtime_asset": "cuda131-runtime-dlls-win-x64.zip",
    "runtime_local_file": "cuda131-runtime-dlls-win-x64.zip",
    "runtime_bytes": 403887915,
    "runtime_sha256": "3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33",
}
EXPECTED_BINARIES = {
    "ggml-base.dll": (748544, "c175a0757f7dc7a671d11102d89bf54e2d3b6dae5c3e06793675bfc3a00923f5"),
    "ggml-cpu.dll": (1147392, "56dd0fcc91a0728fdfcccf25c0e8118ab5fa50cb85bf52f77938b0539b5ac3f5"),
    "ggml-cuda.dll": (72109568, "3d7e707c16709f0f5c1f94810ac12a7fe8ea339eab33ce29344dd7e05624866c"),
    "ggml.dll": (61440, "344920d3fefdaee511f837b0bf8a713739fc600088f983a67d4faf918e65016e"),
    "llama-common.dll": (9988096, "1951112635979b27474145c710a72a6d9758c9cde771ae991bf2115a6fd6945c"),
    "llama-perplexity-impl.dll": (346112, "8cb973565cfcaab4a8ea4690bb590c6794b61139315ff73acd9a368c4927fa35"),
    "llama-perplexity.exe": (11264, "2c64c41185c711dccf1151809a3ed2929a39fa36f0cfbc93878f4351be3c22ed"),
    "llama-server-impl.dll": (7809536, "bb15a6f309e051d4722bd32aa1167eeef00196a7c174d8f619198e4003b9d3a2"),
    "llama-server.exe": (11264, "02d6736ed5a6aaa2faa7775ef8b35a5132b65ba6e269a494deb85e61a2448de7"),
    "llama.dll": (3909120, "2471977f308323b55a8d4bee8bf867b68b1d5646c85d11a96"),
    "mtmd.dll": (4340224, "c33126593fe50868f69f4baf75ebd0715189dc48eb07889dd5f502aa37102f96"),
}


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def letter_counts_ok(outcomes):
    # all 80 dataset indices 20..99 appear exactly once
    return sorted(o["dataset_index"] for o in outcomes) == list(range(20, 100))
