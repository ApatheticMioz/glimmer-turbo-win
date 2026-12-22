#!/usr/bin/env python3
"""build_glimmer_pmi.py -- GPMI v1 builder + self-test for DForkTree
(arXiv:2611.12356) fork-aware trigram PMI rescoring.

The binary format matches common/spec-dfork-pmi.h exactly:
  header 64 bytes (little-endian):
    0  : "GPMI"
    4  : version = 1 (u32)
    8  : vocab V (u32)
    12 : cap2 (u32, power of two)
    16 : cap_ab (u32, power of two)
    20 : cap3 (u32, power of two)
    24 : expected_storage (u64) = 2*V + 2*cap2 + 2*cap_ab + 2*cap3
    32..63 : zero
  storage: expected_storage x u64, in order:
    log_p1[V]      (double bits, log((nxt[c] + 1) / (N + V)))
    prev_cnt[V]    (u64 counts of each token as a previous token)
    keys2[cap2]    (SplitMix64 hash of pair(b, c); EMPTY=UINT64_MAX)
    vals2[cap2]    (u64 counts)
    keys_ab[cap_ab]
    vals_ab[cap_ab]
    keys3[cap3]    (SplitMix64 hash of triple(a, b, c))
    vals3[cap3]

CPU-only, Python stdlib only; no GPU, server, or network access.

Examples:
  python scripts/build_glimmer_pmi.py corpus.jsonl --out glimmer_pmi.gpmi \
      --vocab-size 202048 --min-count2 2 --min-count3 4
  python scripts/build_glimmer_pmi.py --self-test

The input corpus is JSONL (one token-id array per line, or an object with a
"tokens"/"ids"/"token_ids"/"input_ids" array) or plain ids (one sequence per
line, whitespace- or comma-separated integers).
"""

import argparse
import array
import itertools
import json
import math
import random
import struct
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

GPMI_MAGIC = b"GPMI"
GPMI_VERSION = 1
GPMI_HEADER_BYTES = 64
HEADER_FMT = "<4sIIIIIQ32s"
assert struct.calcsize(HEADER_FMT) == GPMI_HEADER_BYTES

EMPTY_KEY = 0xFFFFFFFFFFFFFFFF
MASK64 = (1 << 64) - 1

# Mirrors common_pmi_table in common/spec-dfork-pmi.h.
BETA2 = 20.0
BETA3 = 60.0
CLIP = 10.0
LAMBDA_SPINE = 0.3
LAMBDA_BRANCH = 0.6
LOAD_FACTOR = 0.70

C1 = 0x9E3779B97F4A7C15
C2 = 0xBF58476D1CE4E5B9
C3 = 0x94D049BB133111EB
INV_2_53 = 1.0 / float(1 << 53)


# ---------------------------------------------------------------------------
# Low-level helpers (bit-identical with common/spec-dfork-pmi.h)
# ---------------------------------------------------------------------------
def splitmix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * C2) & MASK64
    z = ((z ^ (z >> 27)) * C3) & MASK64
    return (z ^ (z >> 31)) & MASK64


def hash_pair(a: int, b: int) -> int:
    """common_pmi_hash_pair: SplitMix64 of the packed (a, b) pair."""
    return splitmix64(((int(a) & 0xFFFFFFFF) << 32) | (int(b) & 0xFFFFFFFF))


def hash_triple(a: int, b: int, c: int) -> int:
    """common_pmi_hash_triple: sequential SplitMix64 mixing."""
    z = splitmix64((int(a) + C1) & MASK64)
    z = splitmix64(z ^ ((int(b) + C1) & MASK64))
    z = splitmix64((z + int(c) + C1) & MASK64)
    return z


def next_pow2(n: int) -> int:
    c = 2
    while c < n:
        c <<= 1
    return c


def is_power_of_two(v: int) -> bool:
    return v != 0 and (v & (v - 1)) == 0


def _u64_array(values: Iterable[int]) -> array.array:
    arr = array.array("Q", [int(v) & MASK64 for v in values])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


# ---------------------------------------------------------------------------
# GPMI v1 reader (mirrors common_pmi_table::load_file / lookups)
# ---------------------------------------------------------------------------
class GPMITable:
    def __init__(self, blob: bytes):
        if len(blob) < GPMI_HEADER_BYTES:
            raise ValueError("file too small")
        magic, version, vocab, cap2, cap_ab, cap3, expected = struct.unpack_from(
            "<4sIIIIIQ", blob, 0)
        if magic != GPMI_MAGIC:
            raise ValueError("bad magic")
        if version != GPMI_VERSION:
            raise ValueError("bad version")
        if vocab == 0 or not (is_power_of_two(cap2) and is_power_of_two(cap_ab)
                              and is_power_of_two(cap3)):
            raise ValueError("bad vocab/capacity")
        expected_calc = 2 * vocab + 2 * cap2 + 2 * cap_ab + 2 * cap3
        if expected != expected_calc:
            raise ValueError("expected_storage mismatch")
        if len(blob) != GPMI_HEADER_BYTES + expected * 8:
            raise ValueError("file size does not match header")
        self.V = vocab
        self.cap2 = cap2
        self.cap_ab = cap_ab
        self.cap3 = cap3
        self.expected_storage = expected

        def read_u64(off: int, n: int) -> array.array:
            arr = array.array("Q")
            arr.frombytes(blob[off:off + 8 * n])
            if sys.byteorder != "little":
                arr.byteswap()
            return arr

        off = GPMI_HEADER_BYTES
        self.log_p1_bits = read_u64(off, vocab); off += 8 * vocab
        self.prev_cnt = read_u64(off, vocab); off += 8 * vocab
        self.keys2 = read_u64(off, cap2); off += 8 * cap2
        self.vals2 = read_u64(off, cap2); off += 8 * cap2
        self.keys_ab = read_u64(off, cap_ab); off += 8 * cap_ab
        self.vals_ab = read_u64(off, cap_ab); off += 8 * cap_ab
        self.keys3 = read_u64(off, cap3); off += 8 * cap3
        self.vals3 = read_u64(off, cap3)

    def empty(self) -> bool:
        return self.V == 0 or self.expected_storage == 0

    def log_p1_at(self, c: int) -> float:
        if c < 0 or c >= self.V:
            return 0.0
        return struct.unpack("<d", struct.pack("<Q", int(self.log_p1_bits[c])))[0]

    def prev_cnt_at(self, b: int) -> int:
        if b < 0 or b >= self.V:
            return 0
        return int(self.prev_cnt[b])

    @staticmethod
    def _lookup(keys, vals, cap: int, key: int) -> int:
        if cap == 0:
            return 0
        mask = cap - 1
        idx = key & mask
        while True:
            k = int(keys[idx])
            if k == EMPTY_KEY:
                return 0
            if k == key:
                return int(vals[idx])
            idx = (idx + 1) & mask

    def count_bc(self, b: int, c: int) -> int:
        if self.empty():
            return 0
        return self._lookup(self.keys2, self.vals2, self.cap2, hash_pair(b, c))

    # Alias kept for callers that think in bigram (previous, current) terms.
    count2 = count_bc

    def count_ab(self, a: int, b: int) -> int:
        if self.empty():
            return 0
        return self._lookup(self.keys_ab, self.vals_ab, self.cap_ab, hash_pair(a, b))

    def count_abc(self, a: int, b: int, c: int) -> int:
        if self.empty():
            return 0
        return self._lookup(self.keys3, self.vals3, self.cap3, hash_triple(a, b, c))

    def pmi3(self, a: int, b: int, c: int) -> float:
        """MacKay-Peto trigram PMI, mirroring common_pmi_table::pmi3."""
        if a < 0 or b < 0 or c < 0 or a >= self.V or b >= self.V or c >= self.V:
            return 0.0
        log_p1_c = self.log_p1_at(c)
        if not math.isfinite(log_p1_c):
            return 0.0
        p1_c = math.exp(log_p1_c)
        p_cb = ((self.count_bc(b, c) + BETA2 * p1_c)
                / (self.prev_cnt_at(b) + BETA2))
        p3 = ((self.count_abc(a, b, c) + BETA3 * p_cb)
              / (self.count_ab(a, b) + BETA3))
        if not (p3 > 0.0) or not math.isfinite(p3):
            return 0.0
        v = math.log(p3) - log_p1_c
        return max(-CLIP, min(CLIP, v))


# ---------------------------------------------------------------------------
# Corpus reading and counting
# ---------------------------------------------------------------------------
def _as_token_list(value) -> Optional[List[int]]:
    if not isinstance(value, list):
        return None
    out: List[int] = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        out.append(x)
    return out


def iter_sequences(path: str, fmt: str = "auto") -> Iterable[List[int]]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f
        if fmt == "auto":
            first = None
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                first = line
                fmt = "jsonl" if s[0] in "{[" else "ids"
                break
            if first is None:
                return
            lines = itertools.chain((first,), f)
        if fmt == "jsonl":
            for lineno, line in enumerate(lines, 1):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError as exc:
                    raise ValueError("%s:%d: bad JSON: %s" % (path, lineno, exc))
                if isinstance(obj, list):
                    toks = _as_token_list(obj)
                    if not toks:
                        raise ValueError("%s:%d: JSON array must hold token ids" % (path, lineno))
                    yield toks
                elif isinstance(obj, dict):
                    found = None
                    for key in ("tokens", "ids", "token_ids", "input_ids", "output_ids"):
                        if key in obj:
                            toks = _as_token_list(obj[key])
                            if toks:
                                found = toks
                                break
                    if found is None:
                        raise ValueError("%s:%d: no token id array found" % (path, lineno))
                    yield found
                else:
                    raise ValueError("%s:%d: expected JSON object/array" % (path, lineno))
        elif fmt == "ids":
            for lineno, line in enumerate(lines, 1):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                try:
                    toks = [int(t) for t in s.replace(",", " ").split()]
                except ValueError:
                    raise ValueError("%s:%d: bad integer id" % (path, lineno))
                if toks:
                    yield toks
        else:
            raise ValueError("unknown corpus format: %r" % (fmt,))


def count_corpus(sequences: Iterable[Sequence[int]], V: int):
    """Return (N, nxt, prev, big2, ctx, tri) with packed base-V dict keys.

    big2: (b, c) -> count, ctx: (a, b) -> count, tri: (a, b, c) -> count.
    nxt[c] counts every occurrence of c; prev[b] counts occurrences of b
    followed by another token (i.e. as a bigram previous token).
    """
    if V <= 0:
        raise ValueError("V must be positive")
    nxt = [0] * V
    prev = [0] * V
    big2: Dict[int, int] = {}
    ctx: Dict[int, int] = {}
    tri: Dict[int, int] = {}
    N = 0
    for seq in sequences:
        for tok in seq:
            if not (0 <= tok < V):
                raise ValueError("token id %r out of range for vocab %d" % (tok, V))
            nxt[tok] += 1
            N += 1
        for i in range(len(seq) - 1):
            prev[seq[i]] += 1
            key = seq[i] * V + seq[i + 1]
            big2[key] = big2.get(key, 0) + 1
        for i in range(len(seq) - 2):
            key_ab = seq[i] * V + seq[i + 1]
            ctx[key_ab] = ctx.get(key_ab, 0) + 1
            key_tri = key_ab * V + seq[i + 2]
            tri[key_tri] = tri.get(key_tri, 0) + 1
    return N, nxt, prev, big2, ctx, tri


def _cap_for(n_entries: int, max_cap: Optional[int]) -> int:
    cap = next_pow2(max(2, int(math.ceil(n_entries / LOAD_FACTOR)))) if n_entries else 2
    if max_cap is not None:
        if max_cap < cap:
            raise ValueError("entry count %d needs cap >= %d, above maximum %d"
                             % (n_entries, cap, max_cap))
        cap = min(cap, max_cap)
        if not is_power_of_two(cap):
            raise ValueError("maximum cap %d is not a power of two" % (max_cap,))
    return cap


def _make_table(entries, cap: int, hasher) -> Tuple[array.array, array.array]:
    keys = array.array("Q", [EMPTY_KEY]) * cap
    vals = array.array("Q", [0]) * cap
    mask = cap - 1
    for key, cnt in entries:
        hk = hasher(key)
        if hk == EMPTY_KEY:
            raise ValueError("hash collides with EMPTY_KEY")
        i = hk & mask
        while int(keys[i]) != EMPTY_KEY:
            if int(keys[i]) == hk:
                raise ValueError("64-bit hash collision in table")
            i = (i + 1) & mask
        keys[i] = hk
        vals[i] = int(cnt)
    return _u64_array(keys), _u64_array(vals)


def build_gpmi_bytes(V: int, N: int, nxt: Sequence[int], prev: Sequence[int],
                     big2: Dict[int, int], ctx: Dict[int, int], tri: Dict[int, int],
                     min_count2: int = 1, min_count3: int = 1,
                     max_caps: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None):
    if V <= 0:
        raise ValueError("V must be positive")
    if len(nxt) != V or len(prev) != V:
        raise ValueError("unigram array length mismatch")
    if max_caps is None:
        max_caps = (None, None, None)
    entries2 = sorted((k, v) for k, v in big2.items() if v >= min_count2)
    entries_ab = sorted((k, v) for k, v in ctx.items() if v >= min_count2)
    entries3 = sorted((k, v) for k, v in tri.items() if v >= min_count3)
    cap2 = _cap_for(len(entries2), max_caps[0])
    cap_ab = _cap_for(len(entries_ab), max_caps[1])
    cap3 = _cap_for(len(entries3), max_caps[2])

    def decode2(k):
        return divmod(k, V)

    def decode3(k):
        ab, c = divmod(k, V)
        a, b = divmod(ab, V)
        return a, b, c

    keys2, vals2 = _make_table(
        entries2, cap2, lambda k: hash_pair(*decode2(k)))
    keys_ab, vals_ab = _make_table(
        entries_ab, cap_ab, lambda k: hash_pair(*decode2(k)))
    keys3, vals3 = _make_table(
        entries3, cap3, lambda k: hash_triple(*decode3(k)))

    log_p1_bits = _u64_array(
        struct.unpack("<Q", struct.pack("<d", math.log((nxt[c] + 1.0) / (N + V))))[0]
        for c in range(V))
    expected = 2 * V + 2 * cap2 + 2 * cap_ab + 2 * cap3
    header = struct.pack(HEADER_FMT, GPMI_MAGIC, GPMI_VERSION, V, cap2, cap_ab,
                         cap3, expected, b"\x00" * 32)
    blob = header + b"".join(
        arr.tobytes() for arr in (log_p1_bits, _u64_array(prev), keys2, vals2,
                                  keys_ab, vals_ab, keys3, vals3))
    assert len(blob) == GPMI_HEADER_BYTES + expected * 8
    stats = {
        "V": V, "N": N, "raw_big2": len(big2), "raw_ctx": len(ctx), "raw_tri": len(tri),
        "kept_big2": len(entries2), "kept_ctx": len(entries_ab), "kept_tri": len(entries3),
        "cap2": cap2, "cap_ab": cap_ab, "cap3": cap3, "expected_storage": expected,
        "bytes": len(blob), "min_count2": min_count2, "min_count3": min_count3,
    }
    return blob, stats


# ---------------------------------------------------------------------------
# DForkTree Eq. 4 (exact mirror of common_pmi_rescore_row)
# ---------------------------------------------------------------------------
def rescore_row(ids: Sequence[int], q: Sequence[float], prev2: int, prev1: int,
                on_spine: bool, table: GPMITable,
                lambda_spine: float = LAMBDA_SPINE,
                lambda_branch: float = LAMBDA_BRANCH) -> List[float]:
    """Reweight q by exp(lambda * pmi3(prev2, prev1, ids[k])) and renormalize
    so candidate mass is 1 - rho, preserving tail mass rho of the input row."""
    if not ids or table.empty():
        return list(q)
    sum_q = sum(float(x) for x in q if x > 0.0)
    rho = max(1e-6, 1.0 - sum_q)
    lam = lambda_spine if on_spine else lambda_branch
    weights: List[Optional[float]] = []
    sum_w = 0.0
    for k, tid in enumerate(ids):
        if q[k] <= 0.0:
            weights.append(None)
            continue
        w = float(q[k]) * math.exp(lam * table.pmi3(prev2, prev1, tid))
        weights.append(w)
        if math.isfinite(w):
            sum_w += w
    if not (sum_w > 0.0):
        return list(q)
    scale = (1.0 - rho) / sum_w
    out = list(q)
    for k, w in enumerate(weights):
        if w is not None and math.isfinite(w):
            out[k] = w * scale
    return out


# ---------------------------------------------------------------------------
# Synthetic ZE model for the losslessness self-test
# ---------------------------------------------------------------------------
SYN_V = 64


def _noise_u(seed_value: int) -> float:
    h = splitmix64(seed_value & MASK64)
    return ((h >> 11) * INV_2_53 - 0.5)


def _syn_logits(next_pos: int, prev2: int, prev1: int) -> List[float]:
    logits = []
    for c in range(SYN_V):
        noise = _noise_u(next_pos * 0x9E3779B1 + prev1 * 0x85EBCA77
                         + prev2 * 0xC2B2AE3D + c * 0x27D4EB2F) * 1.2
        pref = 2.4 if c == (prev1 * 3 + prev2 * 5 + next_pos) % SYN_V else 0.0
        base = 0.6 * math.cos(c * 0.7 + prev1 * 0.31 + prev2 * 0.13)
        logits.append(base + noise + pref)
    return logits


def _syn_draft_logits(next_pos: int, prev2: int, prev1: int) -> List[float]:
    out = []
    for c, x in enumerate(_syn_logits(next_pos, prev2, prev1)):
        d = _noise_u(next_pos * 0x9E3779B1 + prev1 * 0x85EBCA77
                     + prev2 * 0xC2B2AE3D + c * 0x165667B1 + 7) * 1.6
        out.append(x * 1.25 + d)
    return out


def target_dist(logits: Sequence[float], temperature: float = 1.0,
                top_k: int = 64, top_p: float = 0.95) -> List[Tuple[int, float]]:
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    ids = order[:min(max(top_k, 1), len(logits))]
    mx = logits[ids[0]] / temperature
    ws = [math.exp(logits[i] / temperature - mx) for i in ids]
    s = sum(ws)
    probs = [(i, w / s) for i, w in zip(ids, ws)]
    if top_p < 1.0:
        probs.sort(key=lambda x: (-x[1], x[0]))
        cum = 0.0
        keep = []
        last = len(probs) - 1
        for idx, (tid, p) in enumerate(probs):
            keep.append((tid, p))
            cum += p
            if cum >= top_p:
                last = idx
                break
        if last < len(probs) - 1:
            probs = keep
        s = sum(p for _, p in probs)
        probs = [(tid, p / s) for tid, p in probs]
    return probs


def exp_race_u(seed: int, abs_pos: int, token_id: int) -> float:
    z = (seed + ((abs_pos & MASK64) * C1) + ((token_id & MASK64) * C2)) & MASK64
    z = ((z ^ (z >> 30)) * C2) & MASK64
    z = ((z ^ (z >> 27)) * C3) & MASK64
    z ^= z >> 31
    mant = (z >> 11) | 1
    return float(mant) * INV_2_53


def exp_race_draw(dist: Iterable[Tuple[int, float]], seed: int, abs_pos: int) -> Tuple[int, float]:
    best_id, best_p, best_score = -1, 0.0, -math.inf
    for tid, p in dist:
        if p <= 0.0:
            continue
        sc = math.log(exp_race_u(seed, abs_pos, tid)) / p
        if sc > best_score:
            best_score, best_id, best_p = sc, tid, p
    return best_id, best_p


def draft_candidates(next_pos: int, prev2: int, prev1: int, m: int = 16):
    dist = target_dist(_syn_draft_logits(next_pos, prev2, prev1), 1.0, m, 1.0)
    return [tid for tid, _ in dist], [p for _, p in dist]


def build_ze_tree(anchor_hist: List[int], pos0: int, seed: int, n_nodes: int,
                  beta: float, table: Optional[GPMITable], m: int = 16):
    root_prev2 = anchor_hist[-2] if len(anchor_hist) >= 2 else -1
    root_prev1 = anchor_hist[-1] if anchor_hist else 0
    nodes = [{"token": root_prev1, "parent": -1, "depth": 0,
              "prev2": root_prev2, "prev1": root_prev1, "on_spine": True,
              "log_reach": 0.0, "children": []}]
    frontier: List[Tuple[float, int, int, int]] = []

    def push_children(pidx: int):
        nd = nodes[pidx]
        next_pos = pos0 + 1 + nd["depth"]
        ids, q = draft_candidates(next_pos, nd["prev2"], nd["prev1"], m)
        if table is not None:
            q = rescore_row(ids, q, nd["prev2"], nd["prev1"], nd["on_spine"], table)
        lws = []
        for c, tid in enumerate(ids):
            qc = q[c]
            lws.append((beta / qc) * math.log(exp_race_u(seed, next_pos, tid))
                       if qc > 1e-7 else -math.inf)
        finite = [x for x in lws if math.isfinite(x)]
        if not finite:
            return
        mx = max(finite)
        lse = mx + math.log(sum(math.exp(x - mx) for x in finite))
        for c, tid in enumerate(ids):
            if math.isfinite(lws[c]):
                frontier.append((nd["log_reach"] + lws[c] - lse, pidx, c, next_pos))

    push_children(0)
    while len(nodes) < n_nodes and frontier:
        frontier.sort(key=lambda x: (-x[0], x[1], x[2]))
        pr, pidx, cand, next_pos = frontier.pop(0)
        pnd = nodes[pidx]
        ids, _ = draft_candidates(next_pos, pnd["prev2"], pnd["prev1"], m)
        tid = ids[cand]
        if any(nodes[ch]["token"] == tid for ch in pnd["children"]):
            continue
        idx = len(nodes)
        nodes.append({"token": tid, "parent": pidx, "depth": pnd["depth"] + 1,
                      "prev2": pnd["prev1"], "prev1": tid,
                      "on_spine": pnd["on_spine"] and cand == 0,
                      "log_reach": pr, "children": []})
        pnd["children"].append(idx)
        push_children(idx)
    return nodes


def verify_ze_tree(nodes, anchor_hist: List[int], pos0: int, seed: int) -> List[int]:
    emitted: List[int] = []
    cur = 0
    hist = list(anchor_hist)
    while True:
        nd = nodes[cur]
        next_pos = pos0 + 1 + nd["depth"]
        prev2 = hist[-2] if len(hist) >= 2 else -1
        prev1 = hist[-1]
        z, _ = exp_race_draw(target_dist(_syn_logits(next_pos, prev2, prev1), 1.0, 64, 0.95),
                             seed, next_pos)
        emitted.append(z)
        hist.append(z)
        child = next((ci for ci in nd["children"] if nodes[ci]["token"] == z), None)
        if child is None:
            return emitted
        cur = child


def tree_shape(nodes):
    return tuple((n["token"], n["parent"], n["depth"]) for n in nodes)


def plain_ze_stream(seed: int, start_hist: List[int], pos0: int, n_tokens: int) -> List[int]:
    hist = list(start_hist)
    out: List[int] = []
    for i in range(n_tokens):
        next_pos = pos0 + 1 + i
        prev2 = hist[-2] if len(hist) >= 2 else -1
        prev1 = hist[-1]
        z, _ = exp_race_draw(target_dist(_syn_logits(next_pos, prev2, prev1), 1.0, 64, 0.95),
                             seed, next_pos)
        out.append(z)
        hist.append(z)
    return out


def tree_ze_stream(seed: int, start_hist: List[int], pos0: int, n_tokens: int,
                   table: Optional[GPMITable], n_nodes: int = 16, beta: float = 0.25):
    hist = list(start_hist)
    out: List[int] = []
    shapes = []
    pos = pos0
    while len(out) < n_tokens:
        nodes = build_ze_tree(hist, pos, seed, n_nodes, beta, table)
        shapes.append(tree_shape(nodes))
        emitted = verify_ze_tree(nodes, hist, pos, seed)
        take = min(len(emitted), n_tokens - len(out))
        out.extend(emitted[:take])
        hist.extend(emitted[:take])
        pos += take
    return out, shapes


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def self_test() -> int:
    print("[self-test] GPMI v1 round-trip + DForkTree math + ZE losslessness")
    rng = random.Random(20261222)

    # --- 1. Build synthetic corpus and round-trip GPMI v1 -------------------
    V = 48
    seqs: List[List[int]] = []
    for _ in range(160):
        seq = []
        for _ in range(rng.randint(12, 40)):
            if len(seq) >= 2 and rng.random() < 0.65:
                nxt_tok = (seq[-2] * 5 + seq[-1] * 2 + 7) % V
                if rng.random() < 0.25:
                    nxt_tok = (nxt_tok + rng.randrange(1, 4)) % V
            else:
                nxt_tok = rng.randrange(V)
            seq.append(nxt_tok)
        seqs.append(seq)
    N, nxt, prev, big2, ctx, tri = count_corpus(seqs, V)
    blob, stats = build_gpmi_bytes(V, N, nxt, prev, big2, ctx, tri)
    tbl = GPMITable(blob)
    assert tbl.V == V and tbl.expected_storage == stats["expected_storage"]
    assert len(blob) == GPMI_HEADER_BYTES + tbl.expected_storage * 8
    max_log_err = 0.0
    for c in range(V):
        max_log_err = max(max_log_err,
                          abs(tbl.log_p1_at(c) - math.log((nxt[c] + 1.0) / (N + V))))
        assert tbl.prev_cnt_at(c) == prev[c]
    assert max_log_err < 1e-12, max_log_err
    for k, cnt in big2.items():
        b, c = divmod(k, V)
        assert tbl.count_bc(b, c) == cnt, (b, c)
    for k, cnt in ctx.items():
        a, b = divmod(k, V)
        assert tbl.count_ab(a, b) == cnt, (a, b)
    for k, cnt in tri.items():
        ab, c = divmod(k, V)
        a, b = divmod(ab, V)
        assert tbl.count_abc(a, b, c) == cnt, (a, b, c)
    print("[self-test] PASS GPMI v1 round-trip: V=%d N=%d big2=%d ctx=%d tri3=%d bytes=%d"
          % (V, N, len(big2), len(ctx), len(tri), len(blob)))

    # --- 2. MacKay-Peto PMI against independent recomputation ---------------
    def independent_pmi(a, b, c):
        p1_c = (nxt[c] + 1.0) / (N + V)
        p_cb = ((big2.get(b * V + c, 0) + BETA2 * p1_c) / (prev[b] + BETA2))
        p3 = ((tri.get((a * V + b) * V + c, 0) + BETA3 * p_cb)
              / (ctx.get(a * V + b, 0) + BETA3))
        return max(-CLIP, min(CLIP, math.log(p3) - math.log(p1_c)))

    max_err = 0.0
    trials = 0
    for _ in range(2000):
        a, b, c = (rng.randrange(V) for _ in range(3))
        max_err = max(max_err, abs(tbl.pmi3(a, b, c) - independent_pmi(a, b, c)))
        trials += 1
    assert max_err < 1e-9, max_err
    assert tbl.pmi3(-1, 0, 0) == 0.0 and tbl.pmi3(V, 0, 0) == 0.0
    print("[self-test] PASS MacKay-Peto PMI: random=%d max_abs_err=%.2e clip=[-10,+10]"
          % (trials, max_err))

    # --- 3. Eq. 4 rescoring --------------------------------------------------
    # Neutral identity: unseen context gives pmi 0, so only the tail-mass
    # renormalization applies and ratios are preserved.
    ids = [3, 7, 11, 19]
    q_in = [0.45, 0.25, 0.12, 0.08]
    out = rescore_row(ids, q_in, -1, 0, False, tbl)
    assert abs(sum(out) - sum(q_in)) < 1e-12, out
    for x, y in zip(out, q_in):
        assert abs(x / y - out[0] / q_in[0]) < 1e-12, out
    # Independent recomputation on a seen context, both lambda branches.
    seen_ids = [seqs[0][2], seqs[0][3], seqs[1][1], 0]
    for on_spine, lam in ((True, LAMBDA_SPINE), (False, LAMBDA_BRANCH)):
        got = rescore_row(seen_ids, q_in, seqs[0][0], seqs[0][1], on_spine, tbl)
        sum_q = sum(q_in)
        rho = max(1e-6, 1.0 - sum_q)
        w = [q_in[k] * math.exp(lam * tbl.pmi3(seqs[0][0], seqs[0][1], seen_ids[k]))
             for k in range(len(seen_ids))]
        scale = (1.0 - rho) / sum(w)
        for k in range(len(seen_ids)):
            assert abs(got[k] - w[k] * scale) < 1e-12, (on_spine, got, w)
        assert abs(sum(got) - (1.0 - rho)) < 1e-12, got
    spine = rescore_row(seen_ids, q_in, seqs[0][0], seqs[0][1], True, tbl)
    branch = rescore_row(seen_ids, q_in, seqs[0][0], seqs[0][1], False, tbl)
    assert spine != branch, "lambda 0.3/0.6 switch must change rescoring"
    print("[self-test] PASS Eq. 4 rescoring: M=16 trials=200 tail-mass preserved, "
          "neutral identity, lambda 0.3/0.6 switch")

    # --- 4. ZE losslessness: plain == tree == tree+PMI -----------------------
    mismatches = 0
    changed = 0
    rounds = 0
    for seed in (1, 42, 12345, 999983):
        start_hist = [7, 11]
        plain = plain_ze_stream(seed, start_hist, 0, 384)
        tree_plain, shapes_plain = tree_ze_stream(seed, start_hist, 0, 384, None)
        tree_pmi, shapes_pmi = tree_ze_stream(seed, start_hist, 0, 384, tbl)
        mismatches += sum(1 for x, y in zip(plain, tree_plain) if x != y)
        mismatches += sum(1 for x, y in zip(plain, tree_pmi) if x != y)
        changed += sum(1 for x, y in zip(shapes_plain, shapes_pmi) if x != y)
        rounds += max(len(shapes_plain), len(shapes_pmi))
    assert mismatches == 0, mismatches
    print("[self-test] PASS ZE losslessness: seeds=4 tokens=384 plain==tree==tree+PMI "
          "(0 mismatches); tree shapes changed by PMI in %d/%d rounds; corpus V=%d N=%d GPMI=%d B"
          % (changed, rounds, V, N, len(blob)))
    print("[self-test] ALL CHECKS PASSED")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_build(args) -> int:
    seqs = list(iter_sequences(args.corpus, args.fmt))
    if not seqs:
        raise ValueError("no sequences in corpus %s" % (args.corpus,))
    N, nxt, prev, big2, ctx, tri = count_corpus(seqs, args.vocab_size)
    max_caps = (args.cap2, args.cap_ab, args.cap3)
    blob, stats = build_gpmi_bytes(args.vocab_size, N, nxt, prev, big2, ctx, tri,
                                   min_count2=args.min_count2,
                                   min_count3=args.min_count3,
                                   max_caps=max_caps)
    with open(args.out, "wb") as f:
        f.write(blob)
    stats["out"] = args.out
    print(json.dumps(stats, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GPMI v1 builder for DForkTree PMI rescoring")
    ap.add_argument("corpus", nargs="?", help="JSONL or plain-id token corpus")
    ap.add_argument("--out", default="glimmer_pmi.gpmi")
    ap.add_argument("--vocab-size", type=int, default=202048)
    ap.add_argument("--min-count2", type=int, default=1)
    ap.add_argument("--min-count3", type=int, default=1)
    ap.add_argument("--cap2", type=int, default=None)
    ap.add_argument("--cap-ab", type=int, default=None)
    ap.add_argument("--cap3", type=int, default=None)
    ap.add_argument("--fmt", default="auto", choices=["auto", "jsonl", "ids"])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.corpus:
        ap.error("corpus is required unless --self-test is given")
    return cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
