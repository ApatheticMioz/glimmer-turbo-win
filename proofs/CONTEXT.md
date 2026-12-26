# proofs/ contract

CPU-only, exactness proofs for the patched kernels. No GPU, server, or
model weights are required; each script exits non-zero on failure and
prints an explicit pass marker on success. All five are exercised by
`python -I -m unittest discover -s tests -v`.

| File | Proves | Pass marker |
|---|---|---|
| `verify_kernel_proofs.py` | Q4_1 / Hadamard-rotated KV-cache and smallops shift-accumulate arithmetic, including 24 GiB VRAM bounds | `ALL CHECKS PASSED` |

`verify_kernel_proofs.py` is a thin entry shim: the checks live in the
`_kernel_proofs/` package (`common.py` plus one `section_*` module per
check, each under 550 lines), which the shim runs in the original order
1a, 1b, 1c, 1d, 2a, 2b, 2c, 2d, preserving the shared RNG stream, the
`sec()` report, and the `--write-json` behaviour.  Do not move checks
between sections without keeping that order.
| `verify_cascade_lse.py` | Shared-prefix cascade S1 base-2 LSE merge against independent full attention | `PASS: cascade shared+private base-2 LSE merge` |
| `verify_q4u_wht256.py` | Q4_U to INT8 WHT-256 W8A8 packing and rotation, byte-for-byte | `ALL CHECKS PASSED` |
| `verify_u4_p2_p1.py` | Q4_U activation quantization paths P=2 and P=1, packing and accuracy | `DONE` |
| `verify_ze_suffix.py` | Zero-entropy speculative exactness and suffix-drafter v5 behaviour | `ALL TESTS PASSED` |

Run individually from the repository root, for example:

```bash
python -I proofs/verify_kernel_proofs.py
python -I proofs/verify_cascade_lse.py
python -I proofs/verify_q4u_wht256.py
python -I proofs/verify_u4_p2_p1.py
python -I proofs/verify_ze_suffix.py
```

Proofs encode mathematical identities and bit-exact packing; they do not
replace GPU benchmarks in [../bench/CONTEXT.md](../bench/CONTEXT.md) or
measured evidence in [../RESULTS.md](../RESULTS.md).
