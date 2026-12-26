"""Task 2 torture tests: SSI cycles, phantoms, and savepoints."""

from __future__ import annotations

import json
import os
import struct
import tempfile

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.common import check, expect_raises

def make_t2_cycles_tests(mvcc):
    MVCCStore = mvcc.MVCCStore
    SerializationError = mvcc.SerializationError
    WriteConflictError = mvcc.WriteConflictError
    WalCorruptionError = mvcc.WalCorruptionError
    SavepointError = mvcc.SavepointError
    TransactionClosedError = mvcc.TransactionClosedError

    def init_store(store, pairs):
        tx = store.begin()
        for k, v in pairs.items():
            tx.put(k, v)
        return tx.commit()

    # ------------------------------------------------------------------
    def t2_four_five_tx_cycles():
        # n-transaction rw ring: Ti reads k[(i+1)%n], writes k[i]
        details = []
        for n in (4, 5):
            for rotate in (0, 1):
                store = MVCCStore()
                init_store(store, {f"k{i}": "0" for i in range(n)})
                txs = [store.begin() for _ in range(n)]
                for i in range(n):
                    check(txs[i].get(f"k{(i + 1) % n}") == "0", "init read")
                    txs[i].put(f"k{i}", f"v{i}")
                order = [(rotate + i) % n for i in range(n)]
                committed = []
                aborted = []
                for idx in order:
                    try:
                        ts = txs[idx].commit()
                        committed.append((idx, ts))
                    except SerializationError as exc:
                        aborted.append((idx, type(exc).__name__))
                check(len(committed) == n - 1,
                      f"ring n={n} rot={rotate}: expected {n-1} commits, "
                      f"got committed={committed} aborted={aborted}")
                check(len(aborted) == 1 and aborted[0][0] == order[-1],
                      f"ring last committer not aborted: {aborted} order={order}")
                check(aborted[0][1] in ("SerializationError", "WriteConflictError"),
                      f"wrong exception {aborted}")
                # final state: only aborted tx's key stays "0"
                ro = store.begin(read_only=True)
                for i in range(n):
                    expected = "0" if i == aborted[0][0] else f"v{i}"
                    check(ro.get(f"k{i}") == expected,
                          f"final key k{i}={ro.get(f'k{i}')} != {expected}")
                ro.abort()
                store.close()
                details.append(f"n={n}/rot={rotate} aborted={aborted[0][0]}")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_phantoms_mixed_delete():
        details = []

        def run_pair(direction, scenario):
            store = MVCCStore()
            if scenario == "put_phantom":
                init_store(store, {"a": "0", "b": "0"})
            elif scenario == "delete_phantom":
                init_store(store, {"a": "0", "b": "0", "c": "0"})
            elif scenario == "mixed":
                init_store(store, {"a": "0", "m": "0", "o": "0"})
            elif scenario == "post_scan_commit":
                init_store(store, {"a": "0"})
            t1 = store.begin()
            t2 = store.begin()
            if scenario in ("put_phantom", "delete_phantom"):
                # T1 scans range and writes summary; T2 reads summary, writes/deletes in range
                expected_scan = ([("a", "0"), ("b", "0")]
                                 if scenario == "put_phantom"
                                 else [("a", "0"), ("b", "0"), ("c", "0")])
                check(t1.scan("a", "z") == expected_scan, "scan init")
                t1.put("summary", "1")
                check(t2.get("summary") is None, "t2 summary init")
                if scenario == "put_phantom":
                    t2.put("c", "9")
                else:
                    t2.delete("b")
            elif scenario == "mixed":
                # point read + range read + delete + point get
                check(t1.get("a") == "0", "t1 a")
                check(t1.scan("m", "o") == [("m", "0")], "t1 scan")
                t1.put("out", "1")
                check(t2.get("out") is None, "t2 out")
                t2.delete("a")
                t2.put("n", "2")  # inside range m..p
            else:  # post_scan_commit: T2 commits before T1 scans, but T1 snapshot older
                check(t1.get("a") == "0", "t1 a")
                t1.put("summary", "1")
                t2.put("c", "9")
                t2.get("summary")  # read summary (None) -> T2->T1
                order2 = ["T2", "T1"] if direction == "t1_first" else ["T1", "T2"]
                # Actually commit T2 first always here, then T1 scans (invisible c)
                ts2 = t2.commit()
                check(t1.scan("a", "z") == [("a", "0"), ("summary", "1")],
                      "scan should not see c (but must see own overlay)")
                expect_raises(SerializationError, t1.commit,
                              "post-scan phantom T1 must abort")
                ro = store.begin(read_only=True)
                check(ro.get("c") == "9" and ro.get("summary") is None,
                      "post-scan phantom final state unexpected")
                ro.abort()
                store.close()
                return "aborted=T1"
            if direction == "t1_first":
                try:
                    t1.commit()
                    first = "T1"
                except SerializationError:
                    first = "abort:T1"
                try:
                    t2.commit()
                    second = "T2"
                except SerializationError as exc:
                    second = f"abort:T2({type(exc).__name__})"
            else:
                try:
                    t2.commit()
                    first = "T2"
                except SerializationError:
                    first = "abort:T2"
                try:
                    t1.commit()
                    second = "T1"
                except SerializationError as exc:
                    second = f"abort:T1({type(exc).__name__})"
            expected_second = "abort:T2" if direction == "t1_first" else "abort:T1"
            check(first == ("T1" if direction == "t1_first" else "T2"),
                  f"{scenario} {direction}: first commit failed: {first}")
            check(second.startswith(expected_second),
                  f"{scenario} {direction}: second not aborted: {first},{second}")
            # final state must correspond to only first committer
            ro = store.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            if direction == "t1_first":
                t1_written = "out" if scenario == "mixed" else "summary"
                check(state.get(t1_written) == "1",
                      "T1 committed write missing")
                if scenario == "put_phantom":
                    check("c" not in state, "aborted T2 write c visible")
                elif scenario == "delete_phantom":
                    check(state.get("b") == "0", "aborted T2 delete visible")
                else:
                    check(state.get("a") == "0" and state.get("m") == "0"
                          and "n" not in state,
                          "aborted T2 mixed writes visible")
            else:
                check("summary" not in state or scenario == "mixed",
                      "aborted T1 summary visible")
                if scenario == "mixed":
                    check("out" not in state,
                          "aborted T1 out visible")
                    check(state.get("a") is None and state.get("m") == "0"
                          and state.get("n") == "2",
                          "T2 mixed committed state wrong")
            store.close()
            return f"{first}/{second}"

        for scen in ("put_phantom", "delete_phantom", "mixed"):
            for direction in ("t1_first", "t2_first"):
                details.append(f"{scen}/{direction}:{run_pair(direction, scen)}")
        details.append("post_scan_commit:" + run_pair("t1_first", "post_scan_commit"))

        # boundary end-exclusive no false abort, start-inclusive positive control
        def boundary_case(write_key):
            store = MVCCStore()
            init_store(store, {"x": "0"})
            t1 = store.begin()
            t2 = store.begin()
            check(t1.scan("a", "c") == [], "range a..c not empty")
            t1.put("x", "1")
            t2.put("x" if False else write_key, "in-or-out")
            t2.get("x")  # old value "0" => T2 precedes T1
            results = []
            for tx, name in ((t1, "T1"), (t2, "T2")):
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            ro = store.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            store.close()
            return results, state

        res_out, state_out = boundary_case("c")  # c is end_key (exclusive)
        check(res_out == ["T1", "T2"],
              f"end-exclusive boundary caused false abort: {res_out}")
        check(state_out.get("c") == "in-or-out" and state_out.get("x") == "1",
              "boundary final state wrong")
        res_in, state_in = boundary_case("a")  # a is start_key (inclusive)
        check(sum(1 for r in res_in if r.startswith("abort:")) == 1,
              f"start-inclusive phantom not detected: {res_in}")
        details.append(f"boundary_end_excl={res_out} start_incl={res_in}")

        # point read missing key phantom
        store = MVCCStore()
        t1 = store.begin()
        t2 = store.begin()
        check(t1.get("k") is None, "t1 k")
        t1.put("s", "1")
        check(t2.get("s") is None, "t2 s")
        t2.put("k", "1")
        try:
            t1.commit()
            first = "T1"
        except SerializationError:
            first = "abort:T1"
        try:
            t2.commit()
            second = "T2"
        except SerializationError as exc:
            second = f"abort:T2({type(exc).__name__})"
        check(first == "T1" and second.startswith("abort:T2"),
              f"missing-key point phantom: {first}/{second}")
        store.close()
        details.append(f"missing_point={first}/{second}")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_savepoint_ssi():
        details = []
        # 1) rolled-back write -> no left-over WW conflict, both orders
        for order in ("t2_first", "t1_first"):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                wal = os.path.join(td, "w.log")
                store = MVCCStore(wal)
                init_store(store, {"x": "0"})
                t1 = store.begin()
                t1.savepoint("s")
                t1.put("x", "1")
                t1.rollback_to("s")
                t2 = store.begin()
                check(t2.get("x") == "0", "t2 x")
                t2.put("x", "2")
                if order == "t2_first":
                    t2.commit()
                    t1.commit()  # should commit (no writes left)
                else:
                    t1.commit()
                    t2.commit()
                ro = store.begin(read_only=True)
                check(ro.get("x") == "2", f"x final {ro.get('x')}")
                ro.abort()
                store.close()
                # WAL must not contain t1's rolled-back put
                raw = open(wal, "rb").read()
                pos = 0
                ops_seen = []
                while pos < len(raw):
                    length = struct.unpack(">I", raw[pos + 4:pos + 8])[0]
                    payload = raw[pos + 12:pos + 12 + length]
                    obj = json.loads(payload.decode("utf-8"))
                    if obj.get("kind") == "commit":
                        ops_seen.append(obj["ops"])
                    pos += 12 + length
                check(all(not any(op[1] == "x" and op[2] == "1" for op in ops
                                 if op[0] == "put") for ops in ops_seen),
                      f"rolled-back write in WAL: {ops_seen}")
                details.append(f"rollback_no_ww/{order}:ok")

        # 2) savepoint rollback preserves point read SSI (write skew with noise)
        for order in ("t2_first", "t1_first"):
            store = MVCCStore()
            init_store(store, {"y": "0", "z": "0"})
            t1 = store.begin()
            check(t1.get("y") == "0", "t1 y")
            t1.put("z", "1")
            t1.savepoint("s")
            t1.put("x", "9")
            t1.rollback_to("s")
            t2 = store.begin()
            check(t2.get("z") == "0", "t2 z")
            t2.put("y", "1")
            results = []
            order_list = [(t2, "T2"), (t1, "T1")] if order == "t2_first" else \
                         [(t1, "T1"), (t2, "T2")]
            for tx, name in order_list:
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            check(results[0] == ("T2" if order == "t2_first" else "T1"),
                  f"savepoint-skew first failed {order}: {results}")
            check(results[1].startswith("abort:"),
                  f"savepoint-skew second not aborted {order}: {results}")
            ro = store.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            store.close()
            details.append(f"savepoint_read_retained/{order}:{results}")

        # 3) rolled-back write must NOT create a false cycle/dependency
        for order in ("t2_first", "t1_first"):
            store = MVCCStore()
            init_store(store, {"y": "0"})
            t1 = store.begin()
            check(t1.get("y") == "0", "t1 y")
            t1.savepoint("s")
            t1.put("x", "1")
            t1.rollback_to("s")
            t2 = store.begin()
            check(t2.get("x") is None, "t2 x")
            t2.put("y", "1")
            results = []
            order_list = [(t2, "T2"), (t1, "T1")] if order == "t2_first" else \
                         [(t1, "T1"), (t2, "T2")]
            for tx, name in order_list:
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            check(len(results) == 2 and
                  not any(r.startswith("abort") for r in results),
                  f"rolled-back write caused false abort {order}: {results}")
            ro = store.begin(read_only=True)
            check(ro.get("x") is None and ro.get("y") == "1",
                  "false-align state wrong")
            ro.abort()
            store.close()
            details.append(f"rollback_no_false_abort/{order}:ok")

        # 4) savepoint rollback preserves scan predicate SSI
        for direction in ("t1_first", "t2_first"):
            store = MVCCStore()
            init_store(store, {"a": "0"})
            t1 = store.begin()
            check(t1.scan("a", "z") == [("a", "0")], "t1 scan")
            t1.put("summary", "1")
            t1.savepoint("s")
            t1.put("m", "1")
            t1.rollback_to("s")
            t2 = store.begin()
            check(t2.get("summary") is None, "t2 summary")
            t2.put("b", "1")
            results = []
            order_list = [(t1, "T1"), (t2, "T2")] if direction == "t1_first" else \
                         [(t2, "T2"), (t1, "T1")]
            for tx, name in order_list:
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            check(not results[0].startswith("abort") and results[1].startswith("abort"),
                  f"predicate retained wrong {direction}: {results}")
            store.close()
            details.append(f"savepoint_predicate_retained/{direction}:{results}")

        # 5) nested savepoint ordering semantics
        store = MVCCStore()
        init_store(store, {"a": "0", "b": "0"})
        t = store.begin()
        t.put("a", "1")
        t.savepoint("s1")
        t.put("b", "2")
        t.delete("a")
        t.savepoint("s2")
        t.put("c", "3")
        t.delete("b")
        nested = []
        nested.append(t.scan())
        t.rollback_to("s2")
        nested.append(t.scan())
        t.put("d", "4")
        t.release_savepoint("s2")
        nested.append(t.scan())
        expect_raises(SavepointError, lambda: t.rollback_to("s2"), "destroyed s2")
        expect_raises(SavepointError, lambda: t.release_savepoint("s2"), "released s2")
        t.rollback_to("s1")
        nested.append(t.scan())
        t.release_savepoint("s1")
        nested.append(t.scan())
        check(nested == [
            [("c", "3")],
            [("b", "2")],
            [("b", "2"), ("d", "4")],
            [("a", "1"), ("b", "0")],
            [("a", "1"), ("b", "0")],
        ], f"nested savepoint scan states wrong: {nested}")
        expect_raises(SavepointError, lambda: t.rollback_to("s1"), "released s1")
        # name reuse after release
        t.savepoint("s1")
        t.release_savepoint("s1")
        for bad in ("", None, 1):
            expect_raises(SavepointError, lambda b=bad: t.savepoint(b),
                          f"bad sp name {bad!r}")
        expect_raises(SavepointError, lambda: t.release_savepoint(""),
                      "empty release")
        expect_raises(SavepointError, lambda: t.rollback_to(123), "non-str rollback")
        t.savepoint("dup")
        expect_raises(SavepointError, lambda: t.savepoint("dup"), "dup savepoint")
        t.release_savepoint("dup")
        t.commit()
        ro = store.begin(read_only=True)
        check(ro.get("a") == "1" and ro.get("b") == "0",
              f"nested final overlay wrong: {ro.scan()}")
        ro.abort()
        store.close()
        details.append(f"nested_ok(states={len(nested)})")
        return "; ".join(details)

    return [
        ('t2_four_five_tx_cycles', t2_four_five_tx_cycles),
        ('t2_phantoms_mixed_delete', t2_phantoms_mixed_delete),
        ('t2_savepoint_ssi', t2_savepoint_ssi),
    ]
