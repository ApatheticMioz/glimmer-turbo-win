"""Task 2 torture tests: WAL edges, commit failure, and closed transactions."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import zlib

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.common import check, expect_raises

def make_t2_wal_tests(mvcc):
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
    def t2_wal_edges():
        details = []
        Frame = lambda obj: (
            b"MVW1" + struct.pack(">II", len(json.dumps(
                obj, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False).encode("utf-8")),
                zlib.crc32(json.dumps(
                    obj, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False).encode("utf-8")) & 0xFFFFFFFF)
            + json.dumps(obj, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8"))

        def commit_stream(path, keys):
            st = MVCCStore(path)
            for i, (k, v) in enumerate(keys):
                tx = st.begin()
                tx.put(k, v)
                tx.commit()
            st.close()

        # 1) empty WAL file
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "empty.log")
            open(p, "wb").close()
            st = MVCCStore(p)
            check(st.begin(read_only=True).scan() == [], "empty wal not empty")
            tx = st.begin(); tx.put("a", "1"); ts = tx.commit()
            check(ts == 1, f"first ts after empty wal {ts}")
            st.close()
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            check(ro.get("a") == "1", "empty wal reopen lost key")
            ro.abort(); st2.close()
            details.append("empty_wal:ok")

        # 2) header-only / 1-byte / 4-byte / payload-truncated tail
        for label, tail in [
            ("zero_header12", b"\x00" * 12),
            ("mvw1_trunc_claim12", b"MVW1" + struct.pack(">II", 10, 0)),
            ("one_byte", b"X"),
            ("four_bytes", b"MVW1"),
            ("trunc_payload",
             b"MVW1" + struct.pack(">II", 50, 0) + b'{"kind":"commit"'),
        ]:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                p = os.path.join(td, "w.log")
                commit_stream(p, [("a", "1"), ("b", "2")])
                valid = os.path.getsize(p)
                with open(p, "ab") as f:
                    f.write(tail)
                st = MVCCStore(p)
                check(os.path.getsize(p) == valid,
                      f"{label}: file not truncated to {valid} "
                      f"(is {os.path.getsize(p)})")
                ro = st.begin(read_only=True)
                check(ro.scan() == [("a", "1"), ("b", "2")],
                      f"{label}: recovered state wrong")
                ro.abort()
                # new commit after truncation + reopen
                tx = st.begin(); tx.put("c", "3"); ts = tx.commit()
                check(ts == 3, f"{label}: ts continuation wrong {ts}")
                st.close()
                st2 = MVCCStore(p)
                ro2 = st2.begin(read_only=True)
                check(ro2.scan() == [("a", "1"), ("b", "2"), ("c", "3")],
                      f"{label}: reopen after new commit wrong")
                ro2.abort(); st2.close()
                details.append(f"{label}:ok")

        # 3) bad final CRC (frame_end == file_size) -> torn tail recover prior frame
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1"), ("b", "2")])
            raw = bytearray(open(p, "rb").read())
            # frame boundaries
            off = 0
            offs = []
            while off < len(raw):
                ln = struct.unpack(">I", bytes(raw[off + 4:off + 8]))[0]
                offs.append((off, 12 + ln))
                off += 12 + ln
            f2_off, f2_len = offs[1]
            raw[f2_off + 8] ^= 0xFF  # corrupt final frame CRC
            open(p, "wb").write(bytes(raw))
            before = os.path.getsize(p)
            st = MVCCStore(p)
            check(os.path.getsize(p) == offs[1][0],
                  f"final bad CRC not truncated to prev frame: "
                  f"{os.path.getsize(p)} vs {offs[1][0]}")
            ro = st.begin(read_only=True)
            check(ro.scan() == [("a", "1")], "final bad CRC state wrong")
            ro.abort(); st.close()
            details.append("final_bad_crc_torn:ok")

        # 4) bit flip frame 1 of 3 -> WalCorruptionError, no truncation
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1"), ("b", "2"), ("c", "3")])
            raw = bytearray(open(p, "rb").read())
            raw[12 + 2] ^= 0x01  # flip payload byte in frame 1
            open(p, "wb").write(bytes(raw))
            size_before = os.path.getsize(p)
            expect_raises(WalCorruptionError, lambda: MVCCStore(p),
                          "bitflip frame1of3")
            check(os.path.getsize(p) == size_before,
                  "mid-log corruption truncated file")
            check(open(p, "rb").read() == bytes(raw),
                  "mid-log corruption modified file bytes")
            details.append("bitflip_frame1of3:WalCorruptionError")

        # 5) malformed JSON with valid CRC as final frame -> WalCorruptionError
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1")])
            bad_payload = b'{"kind":"commit","ts":2,"ops":'  # truncated JSON
            frame = (b"MVW1" + struct.pack(">II", len(bad_payload),
                     zlib.crc32(bad_payload) & 0xFFFFFFFF) + bad_payload)
            with open(p, "ab") as f:
                f.write(frame)
            before = os.path.getsize(p)
            expect_raises(WalCorruptionError, lambda: MVCCStore(p),
                          "malformed final valid CRC")
            check(os.path.getsize(p) == before,
                  "malformed valid-CRC payload truncated")
            details.append("malformed_valid_crc:WalCorruptionError")

        # 6) schema probe matrix: unsorted ops, extra field, ts=0, dup snapshot
        schema_notes = []

        def try_wal(label, frames):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                p = os.path.join(td, "w.log")
                # always add a trailing valid frame so the probed frame is mid-log
                trailing = Frame({"kind": "commit", "ts": 99, "ops": []})
                with open(p, "wb") as f:
                    for fr in frames:
                        f.write(fr)
                    f.write(trailing)
                try:
                    st = MVCCStore(p)
                    ro = st.begin(read_only=True)
                    scan = ro.scan()
                    ro.abort(); st.close()
                    schema_notes.append(f"{label}=ACCEPT(scan={scan})")
                except WalCorruptionError:
                    schema_notes.append(f"{label}=WalCorruptionError")
                except Exception as exc:  # noqa: BLE001
                    schema_notes.append(f"{label}={type(exc).__name__}:{exc}")

        try_wal("unsorted_ops", [Frame({"kind": "commit", "ts": 1,
                 "ops": [["put", "b", "2"], ["put", "a", "1"]]})])
        try_wal("extra_field", [Frame({"kind": "commit", "ts": 1,
                 "ops": [], "extra": 1})])
        try_wal("ts_zero", [Frame({"kind": "commit", "ts": 0, "ops": []})])
        try_wal("dup_ops", [Frame({"kind": "commit", "ts": 1,
                 "ops": [["put", "a", "1"], ["put", "a", "2"]]})])
        try_wal("unsorted_snapshot", [Frame({"kind": "snapshot", "ts": 0,
                 "data": [["b", "2"], ["a", "1"]]})])
        details.append("schema_probes: " + ", ".join(schema_notes))

        # 7) torn tail + new commits + reopen
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1"), ("b", "2")])
            with open(p, "ab") as f:
                f.write(b"\xde\xad\xbe\xef\x01\x02")  # garbage partial header
            st = MVCCStore(p)
            tx = st.begin(); tx.put("c", "3"); ts = tx.commit()
            check(ts == 3, f"post-torn new commit ts {ts}")
            st.close()
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            check(ro.scan() == [("a", "1"), ("b", "2"), ("c", "3")],
                  "reopen after torn+commit wrong")
            ro.abort()
            tx = st2.begin(); tx.put("d", "4"); check(tx.commit() == 4, "ts4")
            st2.close()
            details.append("torn_then_new_commits:ok")

        # 8) multiple checkpoints + active tx + reopen
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            st = MVCCStore(p)
            tx = st.begin(); tx.put("a", "1"); check(tx.commit() == 1, "c1")
            open_tx = st.begin()
            check(open_tx.get("a") == "1", "open sees a")
            tx = st.begin(); tx.put("b", "2"); check(tx.commit() == 2, "c2")
            st.checkpoint()
            check(open_tx.get("a") == "1" and open_tx.get("b") is None,
                  "active tx disturbed by checkpoint")
            tx = st.begin(); tx.put("c", "3"); check(tx.commit() == 3, "c3")
            st.checkpoint()
            check(open_tx.scan() == [("a", "1")], "active tx scan after ckpt")
            open_tx.commit()  # readonly commit ts4
            tx = st.begin(); tx.put("d", "4"); check(tx.commit() == 5, "c5")
            st.close()
            # file should be snapshot ts4 + commit ts5
            raw = open(p, "rb").read()
            recs = []
            off = 0
            while off < len(raw):
                ln = struct.unpack(">I", raw[off + 4:off + 8])[0]
                payload = raw[off + 12:off + 12 + ln]
                recs.append(json.loads(payload.decode("utf-8")))
                off += 12 + ln
            check(len(recs) == 3 and recs[0]["kind"] == "snapshot"
                  and recs[0]["ts"] == 3 and recs[1]["kind"] == "commit"
                  and recs[1]["ts"] == 4 and recs[1]["ops"] == []
                  and recs[2]["kind"] == "commit" and recs[2]["ts"] == 5,
                  f"checkpoint file layout wrong: {[(r.get('kind'), r.get('ts')) for r in recs]}")
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            check(dict(ro.scan()) == {"a": "1", "b": "2", "c": "3", "d": "4"},
                  "checkpoint reopen state wrong")
            ro.abort()
            tx = st2.begin(); tx.put("e", "5")
            check(tx.commit() == 6, "ts after checkpoint reopen")
            st2.close()
            details.append("multi_checkpoint:ok")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_wal_commit_failure():
        # Both candidates expose only the public constructor/commit API, and
        # differ in WAL handle management (one keeps a persistent handle, the
        # other opens the WAL per commit).  Inject the fault at the common
        # public OS boundary - os.fsync - so the test is symmetric and makes
        # no assumption about private attributes.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            st = MVCCStore(p)
            tx = st.begin(); tx.put("base", "0"); t1 = tx.commit()
            check(t1 == 1, "baseline ts")
            tx = st.begin(); tx.put("a", "1")
            fsync_calls = {"n": 0}
            real_fsync = os.fsync
            def failing_fsync(fd):
                fsync_calls["n"] += 1
                raise OSError("simulated disk full")
            os.fsync = failing_fsync
            try:
                expect_raises(OSError, tx.commit, "commit with failing fsync")
            finally:
                os.fsync = real_fsync
            check(fsync_calls["n"] >= 1,
                  "commit did not call os.fsync through the WAL path")
            # failed tx closed
            expect_raises(TransactionClosedError, lambda: tx.get("a"),
                          "failed tx not closed")
            # database must have no side effects
            probe = st.begin(read_only=True)
            check(probe.get("a") is None, "failed commit leaked write to db")
            check(probe.get("base") == "0", "failed commit disturbed db")
            probe.abort()
            # timestamp must not have been consumed by the failed commit
            tx2 = st.begin(); tx2.put("b", "2")
            ts2 = tx2.commit()
            check(ts2 == 2,
                  f"failed commit consumed a commit timestamp: next ts={ts2}, expected 2")
            # WAL frames on disk must contain only successful commits
            st.close()
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            check("a" not in state and state.get("base") == "0"
                  and state.get("b") == "2",
                  f"reopened state after failed commit wrong: {state}")
            # next commit ts after reopen
            tx3 = st2.begin(); tx3.put("c", "2" if False else "3")
            ts3 = tx3.commit()
            st2.close()
            return (f"next_ts_after_failed_commit={ts2} (expected 2), "
                    f"reopen_next_ts={ts3} (expected 3), state={state}")

    # ------------------------------------------------------------------
    def t2_closed_edges():
        store = MVCCStore()
        tx = store.begin()
        tx.put("a", "1")
        ts = tx.commit()
        # ops after commit raise
        for fn, name in [
            (lambda: tx.get("a"), "get"),
            (lambda: tx.put("a", "2"), "put"),
            (lambda: tx.delete("a"), "delete"),
            (lambda: tx.scan(), "scan"),
            (lambda: tx.savepoint("s"), "savepoint"),
            (lambda: tx.rollback_to("s"), "rollback"),
            (lambda: tx.release_savepoint("s"), "release"),
            (lambda: tx.commit(), "commit"),
            (lambda: tx.abort(), "abort-after-commit"),
        ]:
            expect_raises(TransactionClosedError, fn, f"committed {name}")
        # abort idempotent
        t2 = store.begin()
        t2.put("z", "1")
        t2.abort(); t2.abort()
        for fn, name in [
            (lambda: t2.get("z"), "get"),
            (lambda: t2.commit(), "commit"),
        ]:
            expect_raises(TransactionClosedError, fn, f"aborted {name}")
        # read-only put/delete ValueError no mutation
        ro = store.begin(read_only=True)
        expect_raises(ValueError, lambda: ro.put("a", "2"), "ro put")
        expect_raises(ValueError, lambda: ro.delete("a"), "ro delete")
        check(ro.get("a") == "1", "ro read after rejected write")
        ro.savepoint("s")
        ro.release_savepoint("s")
        ro.commit()
        # failed commit closes tx
        a = store.begin(); b = store.begin()
        a.get("a"); a.put("a", "2")
        b.get("a"); b.put("a", "3")
        a.commit()
        expect_raises(WriteConflictError, b.commit, "ww conflict")
        expect_raises(TransactionClosedError, lambda: b.get("a"),
                      "failed-commit tx not closed")
        b.abort()  # aborted commit failure -> idempotent no-op
        # store close marks active tx closed (all ops incl abort raise)
        active = store.begin()
        active.put("live", "1")
        ro_active = store.begin(read_only=True)
        store.close()
        store.close()  # idempotent
        for fn, name in [
            (lambda: active.get("live"), "get"),
            (lambda: active.put("k", "v"), "put"),
            (lambda: active.scan(), "scan"),
            (lambda: active.commit(), "commit"),
        ]:
            expect_raises(TransactionClosedError, fn, f"closed-store {name}")
        expect_raises(TransactionClosedError, lambda: active.abort(),
                      "abort on tx closed by store.close must raise")
        expect_raises(TransactionClosedError, lambda: ro_active.scan(),
                      "ro scan after store close")
        expect_raises(TransactionClosedError, lambda: store.begin(),
                      "begin after close")
        expect_raises(TransactionClosedError, lambda: store.gc(),
                      "gc after close")
        expect_raises(TransactionClosedError, lambda: store.checkpoint(),
                      "checkpoint after close")
        return "closed/committed/aborted/store-closed semantics ok"

    return [
        ('t2_wal_edges', t2_wal_edges),
        ('t2_wal_commit_failure', t2_wal_commit_failure),
        ('t2_closed_edges', t2_closed_edges),
    ]
