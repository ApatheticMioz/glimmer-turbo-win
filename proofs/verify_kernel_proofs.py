#!/usr/bin/env python3
"""
Machine-checked mathematical & bit-exactness verification for the
Q4_1 / Hadamard-rotated asymmetric KV-cache + smallops shift-accumulate design.

Run:  python proofs/verify_kernel_proofs.py
Outputs a human readable pass/fail report and writes verify_kernel_proofs_results.json
next to this script.  CPU only; no GPU/CUDA libraries are imported.

Proofs / checks
  1a  Exactness and range of mma_s8 shift-accumulate  ((hi << 8) + lo)
  1b  Exact Q4_1 asymmetric dot identity and qsum float-vs-int32 drift
  1c  Q4_1 block format: quantizer parity, 0x6400 nibble unpack, __hfma2
      double-rounding audit against ggml dequantization, degenerate inputs
  1d  sm_86 roofline and VRAM capacity model at 512K / 768K / 1M for
      Q8/Q8, Q8/Q4_1, Q4_1/Q4_1 and W = 4, 8, 16, n_rows = 1, 8, 16, 24, 32, 1536
  2a  Q4_U -> s8 nibble sign-extension exhaustive 16^4 proof, IMMA.16832.S8
      284 TOPS = 1.5x P=3 189.3 TOPS ceiling, 82-SM grid-fill (<8,1,4>
      104/136 blocks; SwiGLU mb=4 REG:124 = 4 blk/SM = 312 blocks in 1 wave)
  2b  smallops_attn_q8blk_s1_maskfree packed (seq_id << 23) | pos encoding
      (pos < 2^23 = 8,388,608 > 1M, seq_id <= 255) and 1/N vs 16/N density
  2c  topk.max_rows 32 -> 256 D2H reduction (64: 51.72 MB -> 65.79 KB,
      786x; 128: 103.45 MB -> 131.58 KB)
  2d  exact 24 GB RTX 3090 allocation bounds: 1M -np 1..32 -kvu, 524K
      -np 128 -kvu q4_1 all (no draft), 262K -np 64 -kvu, decoupled draft-N

Modular layout: the checks live in ``proofs/_kernel_proofs/`` (``common``
plus one ``section_*`` module per check); this file only wires them in
order, applies the same ``--write-json`` behaviour, and prints the pass
marker.
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _kernel_proofs.common import HERE, RESULTS  # noqa: E402
from _kernel_proofs.section_1a import run as run_1a  # noqa: E402
from _kernel_proofs.section_1b import run as run_1b  # noqa: E402
from _kernel_proofs.section_1c import run as run_1c  # noqa: E402
from _kernel_proofs.section_1d import run as run_1d  # noqa: E402
from _kernel_proofs.section_2a import run as run_2a  # noqa: E402
from _kernel_proofs.section_2b import run as run_2b  # noqa: E402
from _kernel_proofs.section_2c import run as run_2c  # noqa: E402
from _kernel_proofs.section_2d import run as run_2d  # noqa: E402


def main():
    RESULTS["meta"]["script"] = os.path.basename(__file__)
    run_1a()
    run_1b()
    run_1c()
    ctx = run_1d()
    run_2a()
    run_2b()
    run_2c(ctx["MiB"])
    run_2d(ctx)
    if "--write-json" in sys.argv:
        out_path = os.path.join(HERE, "verify_kernel_proofs_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(RESULTS, f, indent=2, sort_keys=True)
        print("\nWrote", out_path)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
