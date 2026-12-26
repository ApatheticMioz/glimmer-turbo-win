"""Task 2 torture tests: liveness, performance, GC, and threads."""

from __future__ import annotations

import os
import tempfile
import threading
import time

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.common import check, expect_raises

def make_t2_liveness_tests(mvcc):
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
    def t2_liveness_200():
        # (a) 200 disjoint concurrent tx in 20 waves of 10
        store = MVCCStore()
        results = {"commit": 0, "abort": 0, "errors": []}
        t0 = time.perf_counter()
        for wave in range(20):
            txs = []
            for i in range(10):
                idx = wave * 10 + i
                tx = store.begin()
                tx.put(f"d{idx}", str(idx))
                tx.get(f"d{idx}")
                tx.put(f"e{idx}", "v")
                tx.delete(f"missing{idx}")
                txs.append(tx)
            for tx in txs:
                try:
                    tx.commit()
                    results["commit"] += 1
                except SerializationError:
                    results["abort"] += 1
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append(repr(exc))
        # (b) 200 tx all reading a shared hot key and writing disjoint keys
        init_store(store, {"hot": "0"})
        for wave in range(20):
            txs = []
            for i in range(10):
                idx = wave * 10 + i
                tx = store.begin()
                check(tx.get("hot") == "0", "hot read")
                tx.put(f"h{idx}", str(idx))
                txs.append(tx)
            for tx in txs:
                try:
                    tx.commit()
                    results["commit"] += 1
                except SerializationError:
                    results["abort"] += 1
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append(repr(exc))
        # (c) 100 write-skew pairs = 200 tx, concurrent per pair, exactly one abort/pair
        for i in range(100):
            init_store(store, {f"sa{i}": "0", f"sb{i}": "0"})
        pair_commits = 0
        pair_aborts = 0
        for i in range(100):
            t1 = store.begin()
            t2 = store.begin()
            check(t1.get(f"sa{i}") == "0" and t1.get(f"sb{i}") == "0", "t1 pair")
            check(t2.get(f"sa{i}") == "0" and t2.get(f"sb{i}") == "0", "t2 pair")
            t1.put(f"sa{i}", "1")
            t2.put(f"sb{i}", "1")
            order = (t1, t2) if i % 2 == 0 else (t2, t1)
            c = 0
            a = 0
            for tx in order:
                try:
                    tx.commit()
                    c += 1
                    results["commit"] += 1
                except SerializationError:
                    a += 1
                    results["abort"] += 1
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append(repr(exc))
            if c == 1 and a == 1:
                pair_commits += 1
                pair_aborts += 1
            else:
                results["errors"].append(f"pair {i}: commits={c} aborts={a}")
        elapsed = time.perf_counter() - t0
        check(not results["errors"], f"liveness errors: {results['errors'][:5]}")
        # disjoint+readshared: 400 tx expected all commit; pairs: 100 commit+100 abort
        expected_commit = 200 + 200 + 100
        expected_abort = 100
        check(results["commit"] == expected_commit and
              results["abort"] == expected_abort,
              f"liveness counts wrong: {results} expected "
              f"{expected_commit}/{expected_abort}")
        # verify final pair states exactly one side written
        ro = store.begin(read_only=True)
        for i in range(100):
            a, b = ro.get(f"sa{i}"), ro.get(f"sb{i}")
            check((a, b) in (("1", "0"), ("0", "1")),
                  f"pair {i} final state lost serializability: {a},{b}")
        ro.abort()
        store.close()
        return (f"500 tx (400 clean + 100 skew pairs): commits={results['commit']} "
                f"aborts={results['abort']} in {elapsed:.2f}s")

    # ------------------------------------------------------------------
    def t2_perf_10k():
        # bulk 10,000 keys insert + scan
        store = MVCCStore()
        t0 = time.perf_counter()
        tx = store.begin()
        for i in range(10000):
            tx.put(f"key{i:05d}", f"val{i}")
        for i in range(0, 10000, 7):
            tx.put(f"key{i:05d}", f"upd{i}")
        ts = tx.commit()
        t_insert = time.perf_counter() - t0
        t0 = time.perf_counter()
        ro = store.begin(read_only=True)
        res = ro.scan()
        t_scan = time.perf_counter() - t0
        check(len(res) == 10000, f"bulk scan count {len(res)}")
        check(res == sorted(res), "bulk scan not sorted")
        check(dict(res)["key00007"] == "upd7", "bulk updated value wrong")
        ro.abort()
        # bounded scan
        t0 = time.perf_counter()
        ro2 = store.begin(read_only=True)
        bounded = ro2.scan("key01000", "key02000")
        t_bounded = time.perf_counter() - t0
        check(len(bounded) == 1000, f"bounded scan {len(bounded)}")
        ro2.abort()
        store.close()

        # 3,000 serial single-key commits (memory): detects O(C^2) SSI history scans
        store2 = MVCCStore()
        n_serial = 3000
        t0 = time.perf_counter()
        for i in range(n_serial):
            tx = store2.begin()
            tx.put(f"s{i:05d}", str(i))
            tx.commit()
        t_serial = time.perf_counter() - t0
        # 1,000 overwrites of one key with a long-lived reader reading each time
        store3 = MVCCStore()
        init_store(store3, {"k": "0"})
        reader = store3.begin(read_only=True)
        n_over = 1000
        t0 = time.perf_counter()
        for i in range(n_over):
            tx = store3.begin()
            tx.put("k", str(i))
            tx.commit()
            check(reader.get("k") == "0", "long reader saw newer value")
        t_versions = time.perf_counter() - t0
        ro3 = store3.begin(read_only=True)
        check(ro3.get("k") == str(n_over - 1), "latest value wrong")
        ro3.abort()
        reader.abort()
        store3.close()
        store2.close()
        detail = (f"bulk10k insert={t_insert:.3f}s scan={t_scan:.3f}s "
                  f"bounded={t_bounded:.3f}s; 3000 serial commits={t_serial:.3f}s; "
                  f"1000 overwrite+reader_get={t_versions:.3f}s")
        check(t_insert < 10.0 and t_scan < 10.0, "bulk 10k excessively slow")
        return detail

    # ------------------------------------------------------------------
    def t2_gc_interleaved():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            st = MVCCStore(p)
            tx = st.begin(); tx.put("a", "1"); check(tx.commit() == 1, "ts1")
            r1 = st.begin(read_only=True)  # snapshot 1
            tx = st.begin(); tx.put("a", "2"); tx.put("b", "1")
            check(tx.commit() == 2, "ts2")
            tx = st.begin(); tx.put("a", "3"); check(tx.commit() == 3, "ts3")
            tx = st.begin(); tx.delete("a"); check(tx.commit() == 4, "ts4 delete")
            tx = st.begin(); tx.put("a", "4"); check(tx.commit() == 5, "ts5")
            r2 = st.begin(read_only=True)  # snapshot 5
            wal_before = open(p, "rb").read()
            g1 = st.gc()
            check(g1 == 0, f"gc with oldest snapshot 1 removed {g1}")
            check(r1.get("a") == "1" and r1.get("b") is None, "r1 view 1")
            check(r2.get("a") == "4" and r2.get("b") == "1", "r2 view 1")
            check(open(p, "rb").read() == wal_before, "gc modified WAL")
            # a new write after r2 begins
            tx = st.begin(); tx.put("a", "5"); check(tx.commit() == 6, "ts6")
            check(r1.get("a") == "1", "r1 view after ts6")
            check(r2.get("a") == "4", "r2 view after ts6")
            wal_before = open(p, "rb").read()
            g2 = st.gc()
            check(g2 == 0, f"gc with r1 still active removed {g2}")
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (g2)")
            # close r1: oldest snapshot now 5. For a chain [6,5,4,3,2,1]:
            # anchor = ts5 -> keep ts6,ts5 -> remove ts4(delete),ts3,ts2,ts1 = 4
            r1.abort()
            g3 = st.gc()
            check(g3 == 4, f"gc after r1 close expected 4 removed, got {g3}")
            check(r2.get("a") == "4" and r2.get("b") == "1",
                  "r2 view after gc3")
            # tombstones: delete b, keep reader r2 (snapshot 5 still sees b=1)
            tx = st.begin(); tx.delete("b"); check(tx.commit() == 7, "ts7")
            wal_before = open(p, "rb").read()
            g4 = st.gc()
            check(g4 == 0, f"gc with reader should remove 0, got {g4}")
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (g4)")
            check(r2.get("b") == "1", "r2 lost b before delete commit")
            check(r2.get("a") == "4", "r2 a wrong")
            r2.abort()
            # no active: oldest=last=7. chain a [6:5,5:4] anchor ts6 idx => remove ts5 =1
            # chain b [7:None,3:1] anchor ts7 => remove ts3 =1
            wal_before = open(p, "rb").read()
            g5 = st.gc()
            check(g5 == 2, f"gc after all closed expected 2, got {g5}")
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (g5)")
            # logic view unchanged, tombstone remains invisible
            ro = st.begin(read_only=True)
            check(ro.get("a") == "5" and ro.get("b") is None,
                  "final gc view wrong")
            check(ro.scan() == [("a", "5")], "final scan wrong")
            ro.abort()
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (later)")
            st.close()
            # reopen after gc sees same state
            st2 = MVCCStore(p)
            ro2 = st2.begin(read_only=True)
            check(dict(ro2.scan()) == {"a": "5"}, "reopen after gc wrong")
            ro2.abort(); st2.close()
        return "gc counts 0,0,4,0,2; readers and tombstones preserved; WAL untouched"

    # ------------------------------------------------------------------
    def t2_threads_mvcc():
        # 8 threads x 60 disjoint tx
        store = MVCCStore()
        errors = []
        elock = threading.Lock()
        commits = []
        cl = threading.Lock()

        def worker(tid):
            try:
                for i in range(60):
                    tx = store.begin()
                    tx.put(f"w{tid}-{i}", str(i))
                    tx.get(f"w{tid}-{i}")
                    tx.scan(f"w{tid}-", f"w{tid}.")
                    ts = tx.commit()
                    with cl:
                        commits.append(ts)
            except BaseException as exc:  # noqa: BLE001
                with elock:
                    errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        elapsed = time.perf_counter() - t0
        check(not errors, f"disjoint thread errors {errors[:3]}")
        check(len(commits) == 480 and len(set(commits)) == 480,
              f"disjoint commits {len(commits)}/{len(set(commits))}")
        store.close()

        # counter increment with retries: no lost updates
        cstore = MVCCStore()
        init_store(cstore, {"counter": "0"})
        per_thread = 25
        successes = []
        sl = threading.Lock()

        def inc_worker(tid):
            done = 0
            attempts = 0
            while done < per_thread and attempts < 500:
                attempts += 1
                tx = cstore.begin()
                cur = int(tx.get("counter"))
                tx.put("counter", str(cur + 1))
                try:
                    tx.commit()
                    done += 1
                    with sl:
                        successes.append(1)
                except SerializationError:
                    pass

        threads = [threading.Thread(target=inc_worker, args=(i,)) for i in range(8)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90)
        inc_elapsed = time.perf_counter() - t0
        ro = cstore.begin(read_only=True)
        final = int(ro.get("counter"))
        ro.abort()
        cstore.close()
        check(len(successes) == 8 * per_thread,
              f"counter incomplete {len(successes)}/{8 * per_thread}")
        check(final == len(successes),
              f"lost update: final={final} successes={len(successes)}")

        # concurrent WAL commits + reopen
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            wst = MVCCStore(p)
            werrs = []
            wcommits = []
            wl = threading.Lock()
            def wworker(tid):
                try:
                    for i in range(4):
                        tx = wst.begin()
                        tx.put(f"tw{tid}-{i}", str(i))
                        ts = tx.commit()
                        with wl:
                            wcommits.append(ts)
                except BaseException as exc:  # noqa: BLE001
                    with wl:
                        werrs.append(repr(exc))
            th = [threading.Thread(target=wworker, args=(i,)) for i in range(4)]
            for t in th:
                t.start()
            for t in th:
                t.join(timeout=60)
            check(not werrs, f"wal thread errors {werrs}")
            check(len(wcommits) == 16 and len(set(wcommits)) == 16,
                  f"wal ts unique failed {wcommits}")
            wst.close()
            wst2 = MVCCStore(p)
            ro = wst2.begin(read_only=True)
            keys = dict(ro.scan())
            ro.abort(); wst2.close()
            check(len(keys) == 16, f"wal reopen lost keys: {len(keys)}")
        return (f"480 disjoint commits in {elapsed:.2f}s; counter "
                f"{final}/{len(successes)} in {inc_elapsed:.2f}s; 16 WAL commits ok")

    return [
        ('t2_liveness_200', t2_liveness_200),
        ('t2_perf_10k', t2_perf_10k),
        ('t2_gc_interleaved', t2_gc_interleaved),
        ('t2_threads_mvcc', t2_threads_mvcc),
    ]
