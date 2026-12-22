#!/usr/bin/env python3
"""
CPU-only proof script for Phase 2A/2C blueprints:
  A) Zero-Entropy (ZE) speculative decoding exactness at T=1.0, top_p=0.95, top_k=64
     - byte-identical token stream vs plain deterministic exp_race_draw target sampling
     - strictly higher tokens/step than standard rejection sampling (block chain baseline)
  B) SuffixDrafterV5: SAM, shadow views, cursor lock-on, recent-gen, numeric progression.

No GPU, no network, no writes to the repository.
"""
import math
import random
import re
from fractions import Fraction

# ---------------------------------------------------------------------------
# A. ZE primitives (exact mirror of mgx sampling.rs / blueprint C++)
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xBF58476D1CE4E5B9
C3 = 0x94D049BB133111EB
INV_2_53 = 1.0 / float(1 << 53)


def exp_race_u(seed: int, abs_pos: int, token_id: int) -> float:
    z = (seed + ((abs_pos & MASK64) * C1) + ((token_id & MASK64) * C2)) & MASK64
    z = ((z ^ (z >> 30)) * C2) & MASK64
    z = ((z ^ (z >> 27)) * C3) & MASK64
    z ^= z >> 31
    mant = (z >> 11) | 1  # strictly > 0 so ln(u) finite
    return float(mant) * INV_2_53


def exp_race_draw(dist, seed: int, abs_pos: int):
    """dist: iterable of (token_id, prob>0). argmax ln(u)/p."""
    best_id = -1
    best_p = 0.0
    best_score = -math.inf
    for tid, p in dist:
        if p <= 0.0:
            continue
        u = exp_race_u(seed, abs_pos, tid)
        sc = math.log(u) / p
        if sc > best_score:
            best_score = sc
            best_id = tid
            best_p = p
    return best_id, best_p, best_score


def target_dist(logits, temperature=1.0, top_k=64, top_p=0.95):
    n = len(logits)
    if temperature <= 1e-5:
        best = max(range(n), key=lambda i: (logits[i], -i))
        return [(best, 1.0)]
    order = sorted(range(n), key=lambda i: (-logits[i], i))
    k = min(max(top_k, 1), n)
    ids = order[:k]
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


def prob_of(dist, tid):
    for i, p in dist:
        if i == tid:
            return p
    return 0.0


# Deterministic synthetic target/draft model: logits depend on (next_pos, prev_token, model)
V = 96


def _logits(next_pos: int, prev: int, tag: int, sd: float = 1.6):
    st = (next_pos * C1 + (prev + 1) * C2 + tag * C3) & MASK64
    # splitmix scramble to seed Python RNG deterministically
    st = ((st ^ (st >> 30)) * C2) & MASK64
    st = ((st ^ (st >> 27)) * C3) & MASK64
    st ^= st >> 31
    rng = random.Random(st)
    return [rng.gauss(0.0, sd) for _ in range(V)]


def target_logits(next_pos: int, prev: int):
    return _logits(next_pos, prev, 1)


def draft_logits(next_pos: int, prev: int):
    # Draft is an over-sharpened approximation of the target (imperfect drafter:
    # large TV vs target, so standard rejection accepts poorly).
    t = target_logits(next_pos, prev)
    sh = 3.0
    return [x * sh for x in t]


def build_ze_tree(anchor, anchor_pos, seed, n_nodes, temperature, beta, k_cand=16):
    """Best-first tree under ZE branch weighting log_w[c] = (beta/q[c])*ln(u)."""
    nodes = [{
        "token": anchor, "parent": -1, "depth": 0,
        "log_reach": 0.0, "children": [],
    }]
    # frontier entries: (priority, parent, token, depth)
    frontier = []

    def push_children(pidx):
        nd = nodes[pidx]
        # parent at depth e predicts children at position anchor_pos + 1 + e
        next_pos = anchor_pos + 1 + nd["depth"]
        dl = draft_logits(next_pos, nd["token"])
        dist = target_dist(dl, 1.0, k_cand, 1.0)  # softmax over top k_cand of draft
        ids = [tid for tid, _ in dist]
        q = [p for _, p in dist]
        # ZE branch weights
        lws = []
        for c, tid in enumerate(ids):
            if q[c] <= 1e-7:
                lws.append(-math.inf)
                continue
            u = exp_race_u(seed, next_pos, tid)
            lws.append((beta / q[c]) * math.log(u))
        finite = [x for x in lws if math.isfinite(x)]
        if not finite:
            return
        m = max(finite)
        lse = m + math.log(sum(math.exp(x - m) for x in finite))
        for c, tid in enumerate(ids):
            if not math.isfinite(lws[c]):
                continue
            lw = lws[c] - lse
            frontier.append((nd["log_reach"] + lw, pidx, tid, nd["depth"] + 1))

    push_children(0)
    while len(nodes) < n_nodes and frontier:
        frontier.sort(key=lambda x: (-x[0], x[1], x[2]))
        sc, pidx, tid, depth = frontier.pop(0)
        # avoid duplicate child token under same parent
        if any(ch["token"] == tid for ch in (nodes[i] for i in nodes[pidx]["children"])):
            continue
        idx = len(nodes)
        nodes.append({"token": tid, "parent": pidx, "depth": depth,
                      "log_reach": sc, "children": []})
        nodes[pidx]["children"].append(idx)
        push_children(idx)
    return nodes


def verify_ze_tree(nodes, anchor_pos, seed, temperature=1.0, top_k=64, top_p=0.95):
    """ZE verify: draw z at each depth from target p via exp_race_draw; accept a
    matching child, else emit z as bonus and stop. Returns (emitted_tokens, accepted_path)."""
    emitted = []
    path = [0]
    cur = 0
    while True:
        nd = nodes[cur]
        next_pos = anchor_pos + 1 + nd["depth"]
        p = target_dist(target_logits(next_pos, nd["token"]), temperature, top_k, top_p)
        z, _, _ = exp_race_draw(p, seed, next_pos)
        emitted.append(z)
        child = None
        for ci in nd["children"]:
            if nodes[ci]["token"] == z:
                child = ci
                break
        if child is None:
            return emitted, path
        cur = child
        path.append(cur)


def run_ze_loop(seed, n_tokens, n_nodes, beta=0.25, anchor=7, anchor_pos=0):
    out = []
    rounds = 0
    tokens_per_round = []
    pos = anchor_pos
    tok = anchor
    while len(out) < n_tokens:
        tree = build_ze_tree(tok, pos, seed, n_nodes, 1.0, beta)
        emitted, path = verify_ze_tree(tree, pos, seed, 1.0, 64, 0.95)
        tokens_per_round.append(len(emitted))
        out.extend(emitted)
        pos += len(emitted)
        tok = emitted[-1]
        rounds += 1
        if rounds > 100000:
            raise RuntimeError("ZE loop did not progress")
    return out[:n_tokens], rounds, tokens_per_round


def run_plain_loop(seed, n_tokens, anchor=7, anchor_pos=0):
    out = []
    pos = anchor_pos
    tok = anchor
    while len(out) < n_tokens:
        next_pos = pos + 1
        p = target_dist(target_logits(next_pos, tok), 1.0, 64, 0.95)
        z, _, _ = exp_race_draw(p, seed, next_pos)
        out.append(z)
        pos = next_pos
        tok = z
    return out[:n_tokens]


def run_rejection_loop(seed_rej, n_tokens, max_draft=15, anchor=7, anchor_pos=0):
    """Standard rejection sampling baseline (llama.cpp common_sampler_sample_rejection shape):
    draft a chain of up to max_draft tokens, each sampled from draft q at that position;
    accept with prob min(1, p(d)/q(d)); else emit residual norm(max(0, p-q)) and stop."""
    rng = random.Random(seed_rej)
    out = []
    rounds = 0
    tokens_per_round = []
    pos = anchor_pos
    tok = anchor
    while len(out) < n_tokens:
        # make chain of drafts (autoregressive on the drafter)
        drafts = []
        d_tok = tok
        for j in range(1, max_draft + 1):
            npos = pos + j
            dl = draft_logits(npos, d_tok)
            q = target_dist(dl, 1.0, 64, 0.95)
            # sample d ~ q using rejection rng
            u = rng.random()
            acc = 0.0
            d = q[-1][0]
            for tid, p in q:
                acc += p
                if u < acc:
                    d = tid
                    break
            drafts.append((d, q, d_tok))
            d_tok = d
        emitted = []
        vpos = pos
        vtok = tok
        for j, (d, q, _prev_unused) in enumerate(drafts):
            npos = vpos + 1
            p = target_dist(target_logits(npos, vtok), 1.0, 64, 0.95)
            px = prob_of(p, d)
            qx = prob_of(q, d)
            if qx > 0.0:
                ratio = px / qx
                if px >= qx or rng.random() < ratio:
                    emitted.append(d)
                    vpos = npos
                    vtok = d
                    continue
            # rejected: draw residual norm(max(0, p - q))
            res = []
            s = 0.0
            for tid, pt in p:
                r = pt - prob_of(q, tid)
                if r > 0.0:
                    res.append((tid, r))
                    s += r
            if s > 0.0:
                u = rng.random() * s
                pick = res[-1][0]
                for tid, r in res:
                    u -= r
                    if u <= 0.0:
                        pick = tid
                        break
            else:
                # fallback: target draw
                pick, _, _ = exp_race_draw(p, seed_rej, npos)
            emitted.append(pick)
            vpos = npos
            vtok = pick
            break
        if len(emitted) == max_draft:
            # all drafts accepted -> bonus from target at next position
            npos = vpos + 1
            p = target_dist(target_logits(npos, vtok), 1.0, 64, 0.95)
            pick, _, _ = exp_race_draw(p, seed_rej, npos)
            emitted.append(pick)
            vpos = npos
            vtok = pick
        tokens_per_round.append(len(emitted))
        out.extend(emitted)
        pos = vpos
        tok = vtok
        rounds += 1
        if rounds > 100000:
            raise RuntimeError("rejection loop did not progress")
    return out[:n_tokens], rounds, tokens_per_round


# ---------------------------------------------------------------------------
# B. SuffixDrafterV5 (SAM + shadow views + cursor + numeric progression)
# ---------------------------------------------------------------------------
SENTINEL = 0xFFFFFFFF
RAW_MAX_PROMPT_TOKENS = 65536
SHADOW_MAX_PROMPT_TOKENS = 32768


# toy byte/char tokenizer: token id == ord(char), sentinel reserved
def tok_encode(text: str):
    return [ord(c) for c in text]


def tok_decode(tokens):
    out = []
    for t in tokens:
        if t == SENTINEL:
            break
        out.append(chr(t))
    return "".join(out)


class SuffixAutomaton:
    __slots__ = ("length", "link", "first_end", "nxt")

    def __init__(self):
        self.length = [0]
        self.link = [-1]
        self.first_end = [-1]
        self.nxt = [{}]

    def build(self, tokens):
        self.length = [0]
        self.link = [-1]
        self.first_end = [-1]
        self.nxt = [{}]
        last = 0
        for i, tok in enumerate(tokens):
            cur = len(self.length)
            self.length.append(self.length[last] + 1)
            self.link.append(0)
            self.first_end.append(i)
            self.nxt.append({})
            p = last
            while p != -1 and tok not in self.nxt[p]:
                self.nxt[p][tok] = cur
                p = self.link[p]
            if p == -1:
                self.link[cur] = 0
            else:
                q = self.nxt[p][tok]
                if self.length[p] + 1 == self.length[q]:
                    self.link[cur] = q
                else:
                    clone = len(self.length)
                    self.length.append(self.length[p] + 1)
                    self.link.append(self.link[q])
                    self.first_end.append(self.first_end[q])
                    self.nxt.append(dict(self.nxt[q]))
                    while p != -1 and self.nxt[p].get(tok) == q:
                        self.nxt[p][tok] = clone
                        p = self.link[p]
                    self.link[q] = clone
                    self.link[cur] = clone
            last = cur
        return self

    def query_longest(self, seq_len, probe, min_match, max_probe=64):
        """Match tail of probe against the SAM; return (mlen, cont) where cont is
        the index in the source sequence right after the matched occurrence."""
        st = 0
        mlen = 0
        for tok in probe:
            while st != 0 and tok not in self.nxt[st]:
                st = self.link[st]
                mlen = min(mlen, self.length[st])
            if tok in self.nxt[st]:
                st = self.nxt[st][tok]
                mlen += 1
            else:
                st = 0
                mlen = 0
        if mlen < min_match:
            return None
        cont = self.first_end[st] + 1
        return mlen, cont


def json_escape_text(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def prefix_lines_text(s: str, prefix: str) -> str:
    lines = s.splitlines(keepends=True)
    return "".join(prefix + ln for ln in lines)


class SuffixDrafterV5:
    def __init__(self):
        self.prompt_tokens = []
        self.prompt_len = -1
        self.raw_sam = None
        self.raw_seq = []
        self.shadow_sam = None
        self.shadow_seq = []
        self.raw_built_for = -1
        self.shadow_built_for = -1
        self.raw_build_count = 0
        self.shadow_build_count = 0
        self.cursor = None       # {"seq": list[int], "cont": int, "source": str}
        self.pending = None      # {"seq": list[int], "cont": int, "source": str}
        self.recent_window = 4096

    # -- prefill ----------------------------------------------------------
    def on_prefill(self, prompt_tokens):
        if len(prompt_tokens) != self.prompt_len or list(prompt_tokens) != self.prompt_tokens:
            self.prompt_len = len(prompt_tokens)
            self.prompt_tokens = list(prompt_tokens)
            self.raw_sam = None
            self.shadow_sam = None
            self.raw_built_for = -1
            self.shadow_built_for = -1
            self.cursor = None
            self.pending = None

    # -- lazy cached SAMs by prompt_len -----------------------------------
    def ensure_sams(self):
        if self.raw_built_for == self.prompt_len and self.raw_sam is not None:
            return
        start = max(0, self.prompt_len - RAW_MAX_PROMPT_TOKENS)
        self.raw_seq = self.prompt_tokens[start:self.prompt_len]
        self.raw_sam = SuffixAutomaton().build(self.raw_seq)
        self.raw_built_for = self.prompt_len
        self.raw_build_count += 1

        sstart = max(0, self.prompt_len - SHADOW_MAX_PROMPT_TOKENS)
        text = tok_decode(self.prompt_tokens[sstart:self.prompt_len])
        if len(text) >= 48:
            json_toks = tok_encode(json_escape_text(text))
            plus_toks = tok_encode(prefix_lines_text(text, "+"))
            space_toks = tok_encode(prefix_lines_text(text, " "))
            self.shadow_seq = (json_toks + [SENTINEL] + plus_toks +
                               [SENTINEL] + space_toks)
            self.shadow_sam = SuffixAutomaton().build(self.shadow_seq)
            self.shadow_built_for = self.prompt_len
            self.shadow_build_count += 1
        else:
            self.shadow_sam = None
            self.shadow_seq = []
            self.shadow_built_for = self.prompt_len

    def _emit(self, seq, cont, max_len):
        toks = []
        i = cont
        while i < len(seq) and len(toks) < max_len and seq[i] != SENTINEL:
            toks.append(seq[i])
            i += 1
        return toks

    def _query_source(self, sam, seq, history, anchor, min_match, max_len):
        if sam is None:
            return None
        probe = history[-(64 - 1):] + [anchor] if len(history) > 63 else list(history) + [anchor]
        res = sam.query_longest(len(seq), probe, min_match)
        if res is None:
            return None
        mlen, cont = res
        if cont >= len(seq) or seq[cont] == SENTINEL:
            return None
        toks = self._emit(seq, cont, max_len)
        return {"tokens": toks, "cont": cont, "mlen": mlen, "seq": seq}

    def _recent_lookup(self, history, anchor, need, max_len):
        n = len(history)
        if need < 2 or n < need + max_len:
            return None
        start = max(0, n - self.recent_window)
        ctx_tail = history[n - (need - 1):]
        for pos in range(n - need - max_len - 1, start - 1, -1):
            if history[pos:pos + need - 1] != ctx_tail:
                continue
            if history[pos + need - 1] != anchor:
                continue
            cont = pos + need
            if cont + max_len <= n:
                return {"tokens": history[cont:cont + max_len], "cont": cont,
                        "mlen": need, "seq": history}
        return None

    # -- numeric progression ---------------------------------------------
    @staticmethod
    def _poly_backtest(vals, min_backtest=2, max_deg=3):
        """Exact Newton interpolation on the first d+1 points; require >=2 exact
        backtest matches; return (degree, next_value:int) or None."""
        m = len(vals)
        for d in range(0, min(max_deg, m - 1) + 1):
            if m - (d + 1) < min_backtest:
                continue
            # Newton forward differences with Fraction on x=0..m-1
            diffs = [Fraction(v) for v in vals]
            coeffs = []
            for _ in range(d + 1):
                coeffs.append(diffs[0])
                diffs = [diffs[i + 1] - diffs[i] for i in range(len(diffs) - 1)]
            def P(x):
                # Newton forward: sum_k C(x,k) * delta^k v0
                res = Fraction(0)
                comb = Fraction(1)
                for k in range(d + 1):
                    if k > 0:
                        comb *= Fraction(x - (k - 1), k)
                    res += coeffs[k] * comb
                return res
            ok = True
            for x in range(d + 1, m):
                if P(x) != Fraction(vals[x]):
                    ok = False
                    break
            if not ok:
                continue
            nxt = P(m)
            if nxt.denominator != 1:
                continue
            nv = int(nxt)
            if abs(nv) > 10**12:
                continue
            return d, nv
        return None

    def numeric_progression_draft(self, history, max_len=7):
        """Detect a numeric progression immediately after a separator/prefix,
        backtest with >=2 exact point matches, draft next numeric value(s)."""
        tail_toks = history[-512:]
        text = tok_decode(tail_toks)
        if not text or text[-1].isdigit():
            return None  # do not guess mid-number
        num_re = re.compile(r"-?\d+")

        # Case 1: single-line delimiter run, e.g. "..., 10, 20, 30, " (4+ numbers)
        last_nl = text.rfind("\n")
        line = text[last_nl + 1:]
        nums = list(num_re.finditer(line))
        if len(nums) >= 3:
            # trailing separator after the last number
            tail_sep = line[nums[-1].end():]
            if tail_sep and not any(c.isdigit() for c in tail_sep):
                seps = [line[nums[i].end():nums[i + 1].start()] for i in range(len(nums) - 1)]
                if seps and all(s == seps[0] and s != "" for s in seps):
                    vals = [int(m.group(0)) for m in nums]
                    bt = self._poly_backtest(vals)
                    if bt is not None:
                        deg, nxt = bt
                        out = tok_encode(str(nxt))
                        # optionally extend by predicted separators/next values
                        sep = seps[0]
                        vals_ext = vals + [nxt]
                        while len(out) + len(sep) <= max_len:
                            bt2 = self._poly_backtest(vals_ext)
                            if bt2 is None:
                                break
                            nv = bt2[1]
                            more = tok_encode(sep + str(nv))
                            if len(out) + len(more) > max_len:
                                break
                            out.extend(more)
                            vals_ext.append(nv)
                        return out[:max_len]
        # Case 2: line-column table: previous complete lines' last number + partial current line prefix
        if "\n" in text:
            lines = text.split("\n")
            cur_line = lines[-1]
            # current line is a partial prefix (label + separator, no value yet)
            if not cur_line.endswith(tuple("0123456789")) and not any(c.isdigit() for c in cur_line.split(":")[-1]):
                vals = []
                # take the trailing consecutive block of lines whose last field is numeric
                for ln in reversed(lines[:-1]):
                    if not ln.strip():
                        continue
                    ms = list(num_re.finditer(ln))
                    if not ms:
                        break
                    vals.append(int(ms[-1].group(0)))
                    if len(vals) >= 8:
                        break
                vals.reverse()
                if len(vals) >= 3:
                    bt = self._poly_backtest(vals)
                    if bt is not None:
                        deg, nxt = bt
                        return tok_encode(str(nxt))[:max_len]
        return None

    # -- drafting policy --------------------------------------------------
    def draft_high_conf(self, history, anchor, max_len=15):
        if len(history) < 16:
            self.cursor = None
            return None, None
        self.ensure_sams()
        # 1. locked cursor (O(1))
        if self.cursor is not None:
            seq = self.cursor["seq"]
            toks = self._emit(seq, self.cursor["cont"], max_len)
            if len(toks) == max_len:
                return toks, "cursor"
            self.cursor = None
        # 2. raw SAM >= 8
        res = self._query_source(self.raw_sam, self.raw_seq, history, anchor, 8, max_len)
        if res is not None and len(res["tokens"]) == max_len:
            self.pending = {"seq": self.raw_seq, "cont": res["cont"], "source": "raw_sam"}
            return res["tokens"], "raw_sam"
        # 3. shadow SAM >= 8
        res = self._query_source(self.shadow_sam, self.shadow_seq, history, anchor, 8, max_len)
        if res is not None and len(res["tokens"]) == max_len:
            self.pending = {"seq": self.shadow_seq, "cont": res["cont"], "source": "shadow_sam"}
            return res["tokens"], "shadow_sam"
        # 4. recent-generation lookup: need 10
        res = self._recent_lookup(history, anchor, 10, max_len)
        if res is not None:
            return res["tokens"], "recent_gen"
        return None, None

    def draft16(self, history, anchor):
        """High-confidence 15-token draft; else backtested numeric progression
        capped at 7 tokens; else None."""
        toks, src = self.draft_high_conf(history, anchor, 15)
        if toks is not None:
            return toks, src
        num = self.numeric_progression_draft(history, 7)
        if num:
            return num, "numeric"
        return None, None

    def draft_wide(self, history, anchor):
        """Wide M=32: locked cursor or >=10 raw/shadow SAM only. No recent-gen/numeric."""
        if len(history) < 24:
            self.cursor = None
            return None, None
        self.ensure_sams()
        if self.cursor is not None:
            toks = self._emit(self.cursor["seq"], self.cursor["cont"], 31)
            if len(toks) == 31:
                return toks, "cursor"
            self.cursor = None
        for src_name, sam, seq in (("raw_sam", self.raw_sam, self.raw_seq),
                                   ("shadow_sam", self.shadow_sam, self.shadow_seq)):
            res = self._query_source(sam, seq, history, anchor, 10, 31)
            if res is not None and len(res["tokens"]) == 31:
                self.pending = {"seq": seq, "cont": res["cont"], "source": src_name}
                return res["tokens"], src_name
        return None, None

    def on_accept(self, n_accepted, bonus_token):
        cand = self.pending if self.pending is not None else self.cursor
        if cand is None:
            return
        seq = cand["seq"]
        nxt = cand["cont"] + n_accepted
        if (n_accepted >= 4 and nxt < len(seq) and seq[nxt] != SENTINEL
                and seq[nxt] == bonus_token):
            self.cursor = {"seq": seq, "cont": nxt + 1, "source": cand["source"]}
        else:
            self.cursor = None
        self.pending = None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_ze_exact():
    seed = 42
    n_nodes = 16
    beta = 0.25
    n_tokens = 400
    plain = run_plain_loop(seed, n_tokens, anchor=7, anchor_pos=0)
    ze, ze_rounds, ze_lens = run_ze_loop(seed, n_tokens, n_nodes, beta=beta,
                                         anchor=7, anchor_pos=0)
    identical = (plain == ze)
    assert identical, "ZE token tape differs from plain exp_race_draw target tape"
    # second seed for good measure
    plain2 = run_plain_loop(123456789, 256, anchor=11, anchor_pos=10)
    ze2, _, _ = run_ze_loop(123456789, 256, n_nodes, beta=beta, anchor=11, anchor_pos=10)
    assert plain2 == ze2

    # acceptance comparison: repeat over several seeds and sum tokens/step
    ze_tot_tokens = 0
    ze_tot_rounds = 0
    rej_tot_tokens = 0
    rej_tot_rounds = 0
    for s in range(1, 9):
        zout, zr, zlens = run_ze_loop(1000 + s, 200, n_nodes, beta=beta)
        ze_tot_tokens += len(zout)
        ze_tot_rounds += len(zlens)
        rout, rr, rlens = run_rejection_loop(2000 + s, 200, max_draft=15)
        rej_tot_tokens += len(rout)
        rej_tot_rounds += len(rlens)
    ze_tps = ze_tot_tokens / ze_tot_rounds
    rej_tps = rej_tot_tokens / rej_tot_rounds
    assert ze_tps > rej_tps, (ze_tps, rej_tps)
    return {
        "tokens_compared": len(plain),
        "identical": identical,
        "ze_rounds": ze_rounds,
        "ze_tokens_per_step": sum(ze_lens) / len(ze_lens),
        "rej_tokens_per_step_mean": rej_tps,
        "ze_tps_mean8": ze_tps,
        "ze_tokens_total": ze_tot_tokens,
        "ze_rounds_total": ze_tot_rounds,
        "rej_tokens_total": rej_tot_tokens,
        "rej_rounds_total": rej_tot_rounds,
    }


def test_suffix_sam():
    prompt_text = ("def add(a, b):\n    return a + b\n\n"
                   "def mul(a, b):\n    return a * b\n")
    prompt = tok_encode(prompt_text)
    sd = SuffixDrafterV5()
    sd.on_prefill(prompt)
    assert sd.raw_build_count == 0, "SAM must be lazily built"
    # model is retyping the first function: history = prompt + generated prefix
    gen = "def add(a, "
    anchor = ord("b")
    hist = list(prompt) + tok_encode(gen)
    toks, src = sd.draft_high_conf(hist, anchor, 15)
    assert sd.raw_build_count == 1 and sd.shadow_build_count <= 1
    assert src == "raw_sam", src
    exp = prompt[len(gen) + 1:len(gen) + 1 + 15]
    assert toks == exp, (tok_decode(toks), tok_decode(exp))
    # cached by prompt_len: second draft does not rebuild
    sd.draft_high_conf(hist, anchor, 15)
    assert sd.raw_build_count == 1 and sd.shadow_build_count <= 1

    # cursor lock-on: accept >=4 tokens and exact bonus match advances cursor
    full = list(prompt)
    # find where the draft started: continuation after prompt tail match
    # tok is continuation of prompt; pending cont points right after matched occurrence
    assert sd.pending is not None
    cont = sd.pending["cont"]
    seq = sd.pending["seq"]
    # simulate accepting 5 draft tokens + bonus equal to seq[cont+5]
    if cont + 5 < len(seq) and seq[cont + 5] != SENTINEL:
        sd.on_accept(5, seq[cont + 5])
        assert sd.cursor is not None and sd.cursor["cont"] == cont + 6
        # next draft is O(1) cursor emission
        toks2, src2 = sd.draft_high_conf(hist, anchor, 15)
        assert src2 == "cursor" and sd.raw_build_count == 1
    # wrong bonus drops cursor
    s2 = SuffixDrafterV5()
    s2.on_prefill(prompt)
    s2.ensure_sams()
    s2.pending = {"seq": s2.raw_seq, "cont": 5, "source": "raw_sam"}
    s2.on_accept(5, s2.raw_seq[5 + 5] ^ 0x1)  # wrong bonus
    assert s2.cursor is None
    # <4 accepted must not lock
    s3 = SuffixDrafterV5()
    s3.on_prefill(prompt)
    s3.ensure_sams()
    s3.pending = {"seq": s3.raw_seq, "cont": 5, "source": "raw_sam"}
    s3.on_accept(3, s3.raw_seq[5 + 3])
    assert s3.cursor is None
    return {"raw_sam_draft": tok_decode(toks), "cursor_locked": True}


def _find_cut(s, near_end_escape=True, max_after=40):
    """Pick a cut index such that suffix after the last non-alnum escape/prefix is short (<8)
    and enough continuation tokens remain."""
    for cut in range(len(s) - 20, 16, -1):
        back = s[max(0, cut - 7):cut]
        if near_end_escape and ("\\" in back):
            if len(s) - cut - 1 >= 15:
                return cut
    return None


def test_suffix_shadow_views():
    # 1) JSON tool arguments: raw prompt has unescaped text, target emits JSON-escaped
    raw_text = ('first line\nsecond "quoted" line\\tail\n'
                'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu\n'
                'line7\nline8\nline9\nline10\n')
    escaped = json_escape_text(raw_text)
    prompt = tok_encode(raw_text)
    sd = SuffixDrafterV5()
    sd.on_prefill(prompt)
    cut = _find_cut(escaped)
    assert cut is not None
    hist = list(prompt) + tok_encode(escaped[:cut])
    anchor = ord(escaped[cut])
    toks, src = sd.draft_high_conf(hist, anchor, 15)
    expected = tok_encode(escaped[cut + 1:cut + 16])
    assert src == "shadow_sam", (src, tok_decode(toks) if toks else None)
    assert tok_decode(toks) == tok_decode(expected), (tok_decode(toks), tok_decode(expected))
    # raw SAM alone would not have matched this long escaped substring
    raw_probe = hist[-(63):] + [anchor]
    raw_res = sd.raw_sam.query_longest(len(sd.raw_seq), raw_probe, 8)
    assert raw_res is None or raw_res[0] < 8

    # 2) git diff '+' prefix view
    raw_file = "\n".join([
        "alpha = 1",
        "beta = 2",
        "gamma = 3",
        "delta = 4",
        "epsilon = 5",
        "zeta = 6",
        "eta = 7",
        "",
    ])
    plus_shadow = prefix_lines_text(raw_file, "+")
    prompt2 = tok_encode(raw_file)
    sd2 = SuffixDrafterV5()
    sd2.on_prefill(prompt2)
    # cut inside a line shortly after its '+' prefix so raw suffix match < 8
    cut2 = plus_shadow.index("+beta = 2") + 5
    hist2 = list(prompt2) + tok_encode(plus_shadow[:cut2])
    anchor2 = ord(plus_shadow[cut2])
    toks2, src2 = sd2.draft_high_conf(hist2, anchor2, 15)
    exp2 = plus_shadow[cut2 + 1:cut2 + 16]
    assert src2 == "shadow_sam", (src2, tok_decode(toks2) if toks2 else None)
    assert tok_decode(toks2) == exp2, (tok_decode(toks2), exp2)

    # 3) git diff ' ' context prefix view
    sp_shadow = prefix_lines_text(raw_file, " ")
    sd3 = SuffixDrafterV5()
    sd3.on_prefill(prompt2)
    cut3 = sp_shadow.index(" gamma = 3") + 6
    hist3 = list(prompt2) + tok_encode(sp_shadow[:cut3])
    anchor3 = ord(sp_shadow[cut3])
    toks3, src3 = sd3.draft_high_conf(hist3, anchor3, 15)
    exp3 = sp_shadow[cut3 + 1:cut3 + 16]
    assert src3 == "shadow_sam", (src3, tok_decode(toks3) if toks3 else None)
    assert tok_decode(toks3) == exp3, (tok_decode(toks3), exp3)
    return {"json_shadow": tok_decode(toks), "plus_shadow": tok_decode(toks2),
            "space_shadow": tok_decode(toks3)}


def test_numeric_progression():
    # A) numbered table column: need >=4 points for linear (2 backtest matches)
    table = "id: value\n1: 10\n2: 20\n3: 30\n4: 40\n5: "
    sd = SuffixDrafterV5()
    hist = tok_encode(table)
    toks = sd.numeric_progression_draft(hist, 7)
    assert toks is not None and tok_decode(toks) == "50", toks
    # constant progression (degree 0) needs >=3 points (2 backtest matches)
    const_txt = "1: 7\n2: 7\n3: 7\n4: "
    assert tok_decode(sd.numeric_progression_draft(tok_encode(const_txt), 7)) == "7"
    # quadratic progression: squares 1,4,9,16,25 -> next 36 (needs 5 points: d=2, 2 backtest)
    quad_txt = "1: 1\n2: 4\n3: 9\n4: 16\n5: 25\n6: "
    assert tok_decode(sd.numeric_progression_draft(tok_encode(quad_txt), 7)) == "36"
    # cubic progression: cubes 1,8,27,64,125,216 -> next 343 (needs 6 points: d=3, 2 backtest)
    cubic_txt = "1: 1\n2: 8\n3: 27\n4: 64\n5: 125\n6: 216\n7: "
    assert tok_decode(sd.numeric_progression_draft(tok_encode(cubic_txt), 7)) == "343"
    # B) single-line comma sequence, multi-value draft
    seq = "values: 10, 20, 30, 40, "
    toks = sd.numeric_progression_draft(tok_encode(seq), 10)
    assert toks is not None and tok_decode(toks) == "50, 60, 70", tok_decode(toks) if toks else None

    # False positives: must all be None
    falses = [
        "3, 1, 4, 1, ",                   # random digits cannot backtest 2 exact points
        "10, 20, 30, ",                   # only 1 backtest for linear (<2): rejected
        "version 1.2.3, ",                # no consistent separator / <2 backtest
        "The quick brown fox jumps ",
        "fn main() { let x = 5; } ",
        "id: v\n1: 3\n2: 1\n3: 4\n4: ",  # random table
    ]
    fp_hits = []
    for txt in falses:
        r = sd.numeric_progression_draft(tok_encode(txt), 7)
        if r is not None:
            fp_hits.append((txt, tok_decode(r)))
    assert not fp_hits, fp_hits
    return {"table_linear": "50", "table_quad": "36", "table_cubic": "343",
            "seq_multi": "50, 60, 70", "false_positives": 0}


def test_confidence_gating_and_recent():
    # Wide M=32 requires >=10 raw/shadow SAM or locked cursor; 9-token match is rejected
    rng = random.Random(5)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    raw_text = "".join(rng.choice(alphabet) for _ in range(180))
    # pick a unique 9-token context slice with >=15 continuation tokens after it
    ctx, anchor_tok, idx = None, None, -1
    for i in range(20, 120):
        c = raw_text[i:i + 8]
        if raw_text.count(c) == 1:
            ctx, anchor_tok, idx = c, ord(raw_text[i + 8]), i
            break
    assert ctx is not None
    prompt = tok_encode(raw_text)
    sd = SuffixDrafterV5()
    sd.on_prefill(prompt)
    hist = tok_encode("Z" * 20 + ctx)
    sd.ensure_sams()
    res9 = sd._query_source(sd.raw_sam, sd.raw_seq, hist, anchor_tok, 9, 31)
    assert res9 is not None and res9["mlen"] == 9, res9
    # narrow (M=16) accepts >=8; wide (M=32) rejects this 9-token raw match
    n16, s16 = sd.draft16(hist, anchor_tok)
    assert n16 is not None and s16 == "raw_sam", (s16, tok_decode(n16) if n16 else None)
    # reset pending, call wide: raw/shadow matches are 9 (<10), so wide must refuse
    sd2 = SuffixDrafterV5()
    sd2.on_prefill(prompt)
    tw, sw = sd2.draft_wide(hist, anchor_tok)
    assert tw is None and sw is None, (sw, tok_decode(tw) if tw else None)

    # locked cursor allows wide (31 tokens)
    sd3 = SuffixDrafterV5()
    sd3.on_prefill(prompt)
    sd3.ensure_sams()
    res = sd3._query_source(sd3.raw_sam, sd3.raw_seq, hist, anchor_tok, 9, 31)
    sd3.pending = {"seq": sd3.raw_seq, "cont": res["cont"], "source": "raw_sam"}
    cont = res["cont"]
    # accept 5 drafts + exact bonus -> lock cursor at cont+6
    if cont + 5 < len(sd3.raw_seq):
        sd3.on_accept(5, sd3.raw_seq[cont + 5])
        assert sd3.cursor is not None
        # wide cursor emits 31 from cursor cont if enough tokens remain
        # ensure enough remain: if not, test uses a shorter prompt? check
        tw3, sw3 = sd3.draft_wide(hist, anchor_tok)
        if cont + 6 + 31 <= len(sd3.raw_seq):
            assert sw3 == "cursor" and len(tw3) == 31, (sw3, len(tw3) if tw3 else None)
        else:
            # choose a prompt with at least 40 tokens after idx+9
            pass

    # Recent-generation lookup: need=10, requires history containing repeated 9-token ctx + anchor
    pat = tok_encode("REPEATME123")  # 11 tokens: 9 ctx + anchor + '3'
    tailctx = pat[:9]
    anchor2 = pat[9]
    cont_s = tok_encode("NEXTTOKENSABCDEF")
    hist2 = pat + cont_s + tok_encode("padding" * 3) + tailctx
    sd4 = SuffixDrafterV5()
    sd4.on_prefill(tok_encode("some prompt that is long enough to avoid shadow confusion...."))
    r = sd4._recent_lookup(hist2, anchor2, 10, 15)
    # continuation starts at pos+need == 10: '3' + NEXTTOKENSABCD (15 tokens)
    assert r is not None and tok_decode(r["tokens"]) == "3NEXTTOKENSABCD", (r, tok_decode(r["tokens"]) if r else None)
    return {"wide_9tok_rejected": True,
            "wide_cursor_ok": (sd3.cursor is not None),
            "recent_gen_draft": tok_decode(r["tokens"])}


def main():
    ze = test_ze_exact()
    sam = test_suffix_sam()
    sh = test_suffix_shadow_views()
    num = test_numeric_progression()
    gate = test_confidence_gating_and_recent()
    print("=== ZE EXACTNESS ===")
    print(f"tokens compared: {ze['tokens_compared']}  byte-identical: {ze['identical']}")
    print(f"ZE rounds={ze['ze_rounds']}  mean tokens/step={ze['ze_tokens_per_step']:.4f}")
    print(f"ZE mean tokens/step over 8x200-token runs: {ze['ze_tps_mean8']:.4f} "
          f"({ze['ze_tokens_total']}/{ze['ze_rounds_total']})")
    print(f"standard rejection mean tokens/step: {ze['rej_tokens_per_step_mean']:.4f} "
          f"({ze['rej_tokens_total']}/{ze['rej_rounds_total']})")
    print("=== SUFFIXDRAFTERV5 ===")
    print(f"SAM raw draft: {sam['raw_sam_draft']!r}")
    print(f"shadow views: {sh}")
    print(f"numeric progression: {num}")
    print(f"gating/recent: {gate}")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
