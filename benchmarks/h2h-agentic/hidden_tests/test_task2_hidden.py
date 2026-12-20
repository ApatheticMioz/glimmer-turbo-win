"""Hidden adversarial grading suite for Task 2 (serializable MVCC KV + WAL)."""

from __future__ import annotations

import itertools
import json
import os
import random
import struct
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path

MAGIC = b"MVW1"


def _resolve_task2_dir() -> Path:
    candidates: list[Path] = []
    for env_name in ("CANDIDATE_DIR", "TASK2_DIR"):
        value = os.environ.get(env_name)
        if not value:
            continue
        p = Path(value).expanduser().resolve()
        if p.name == "task2_ssi_mvcc" and p.is_dir():
            candidates.append(p)
        candidates.extend([p / "task2_ssi_mvcc", p])
    here = Path(__file__).resolve()
    candidates.extend(
        [
            Path.cwd() / "task2_ssi_mvcc",
            here.parent.parent / "starter" / "task2_ssi_mvcc",
        ]
    )
    for p in candidates:
        if (p / "mvcc_kv.py").is_file():
            return p
    raise RuntimeError(
        "Cannot locate Task 2 candidate directory. Set CANDIDATE_DIR or pass PYTHONPATH."
    )


_TASK2_DIR = _resolve_task2_dir()
if str(_TASK2_DIR) not in sys.path:
    sys.path.insert(0, str(_TASK2_DIR))

from mvcc_kv import (  # noqa: E402
    MVCCStore,
    SavepointError,
    SerializationError,
    TransactionClosedError,
    WalCorruptionError,
    WriteConflictError,
)


def _encode_frame(payload_obj: dict) -> bytes:
    payload = json.dumps(
        payload_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return MAGIC + struct.pack(">II", len(payload), crc) + payload


def _parse_frames(data: bytes) -> list[tuple[int, int, dict]]:
    frames: list[tuple[int, int, dict]] = []
    offset = 0
    while offset < len(data):
        if len(data) - offset < 12:
            raise AssertionError(f"partial header at {offset}")
        if data[offset : offset + 4] != MAGIC:
            raise AssertionError(f"bad magic at {offset}")
        length, crc = struct.unpack(">II", data[offset + 4 : offset + 12])
        end = offset + 12 + length
        if end > len(data):
            raise AssertionError(f"truncated frame at {offset}")
        payload = data[offset + 12 : end]
        if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            raise AssertionError(f"bad crc at {offset}")
        obj = json.loads(payload.decode("utf-8"))
        frames.append((offset, end, obj))
        offset = end
    return frames


class Task2HiddenTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def new_store(self, wal_name: str | None = None) -> MVCCStore:
        path = None if wal_name is None else str(self.tmp_path / wal_name)
        store = MVCCStore(path)
        self.addCleanup(store.close)
        return store

    @staticmethod
    def dump(store: MVCCStore) -> dict[str, str]:
        reader = store.begin(read_only=True)
        rows = reader.scan()
        reader.abort()
        return dict(rows)

    @staticmethod
    def attempt_commits(txs):
        committed: list[int] = []
        aborted: list[int] = []
        for index, tx in enumerate(txs):
            try:
                ts = tx.commit()
            except SerializationError:
                aborted.append(index)
            else:
                if not isinstance(ts, int) or ts <= 0:
                    raise AssertionError(f"invalid commit timestamp {ts!r}")
                committed.append(index)
        return committed, aborted

    # --------------------------------------------------------------- snapshots

    def test_snapshot_read_your_writes_and_later_commits_invisible(self) -> None:
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "base")
        setup.put("b", "base")
        ts0 = setup.commit()
        self.assertGreater(ts0, 0)

        reader = store.begin()
        writer = store.begin()

        writer.put("a", "new")
        writer.put("c", "c1")
        writer.delete("b")
        self.assertEqual(writer.get("a"), "new")
        self.assertIsNone(writer.get("b"))
        self.assertEqual(writer.get("c"), "c1")
        self.assertEqual(
            writer.scan(), [("a", "new"), ("c", "c1")]
        )
        # Uncommitted writes are invisible to other transactions.
        self.assertEqual(reader.get("a"), "base")
        self.assertEqual(reader.scan(), [("a", "base"), ("b", "base")])

        ts1 = writer.commit()
        self.assertGreater(ts1, ts0)
        # Earlier snapshot remains stable after writer commits.
        self.assertEqual(reader.get("a"), "base")
        self.assertEqual(reader.get("c"), None)
        self.assertEqual(reader.scan(), [("a", "base"), ("b", "base")])

        fresh = store.begin(read_only=True)
        self.assertEqual(fresh.get("a"), "new")
        self.assertIsNone(fresh.get("b"))
        self.assertEqual(fresh.get("c"), "c1")
        self.assertEqual(fresh.scan(), [("a", "new"), ("c", "c1")])
        fresh.commit()
        reader.commit()

    def test_scan_bounds_order_and_local_overlay(self) -> None:
        store = self.new_store()
        tx = store.begin()
        tx.put("a", "1")
        tx.put("b", "2")
        tx.put("c", "3")
        tx.put("d", "4")
        tx.commit()

        ro = store.begin(read_only=True)
        self.assertEqual(
            ro.scan(),
            [("a", "1"), ("b", "2"), ("c", "3"), ("d", "4")],
        )
        self.assertEqual(
            ro.scan("b", "d"), [("b", "2"), ("c", "3")]
        )
        self.assertEqual(
            ro.scan("b", None), [("b", "2"), ("c", "3"), ("d", "4")]
        )
        self.assertEqual(
            ro.scan(None, "c"), [("a", "1"), ("b", "2")]
        )
        self.assertEqual(ro.scan("b", "b"), [])
        self.assertEqual(ro.scan("d", "a"), [])
        self.assertEqual(ro.scan("zz", None), [])
        ro.commit()

        writer = store.begin()
        writer.put("bb", "22")
        writer.delete("c")
        writer.put("e", "5")
        self.assertEqual(
            writer.scan("b", "e"),
            [("b", "2"), ("bb", "22"), ("d", "4")],
        )
        writer.abort()
        self.assertEqual(
            self.dump(store),
            {"a": "1", "b": "2", "c": "3", "d": "4"},
        )

    # ---------------------------------------------------------- write conflicts

    def test_write_write_conflict_put_put_aborts_later_committer(self) -> None:
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "0")
        setup.commit()

        t1 = store.begin()
        t2 = store.begin()
        self.assertEqual(t1.get("a"), "0")
        self.assertEqual(t2.get("a"), "0")
        t1.put("a", "1")
        t2.put("a", "2")
        ts1 = t1.commit()
        self.assertGreater(ts1, 0)
        with self.assertRaises(WriteConflictError):
            t2.commit()
        self.assertTrue(issubclass(WriteConflictError, SerializationError))
        with self.assertRaises(TransactionClosedError):
            t2.get("a")
        self.assertEqual(self.dump(store), {"a": "1"})

    def test_write_write_conflicts_put_delete_delete_put_and_delete_delete(self) -> None:
        scenarios = [
            ("put_delete", ("put", "one"), ("delete", None), {"a"}),
            ("delete_put", ("delete", None), ("put", "two"), set()),
            ("delete_delete", ("delete", None), ("delete", None), set()),
        ]
        for name, op1, op2, expected_keys in scenarios:
            with self.subTest(case=name):
                store = self.new_store()
                setup = store.begin()
                setup.put("a", "0")
                setup.commit()

                t1 = store.begin()
                t2 = store.begin()
                for tx, (kind, value) in ((t1, op1), (t2, op2)):
                    if kind == "put":
                        tx.put("a", value)
                    else:
                        tx.delete("a")
                t1.commit()
                with self.assertRaises(WriteConflictError):
                    t2.commit()
                self.assertEqual(set(self.dump(store).keys()), expected_keys)

        # Reverse committer order for delete/put.
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "0")
        setup.commit()
        t1 = store.begin()
        t2 = store.begin()
        t1.delete("a")
        t2.put("a", "two")
        t2.commit()
        with self.assertRaises(WriteConflictError):
            t1.commit()
        self.assertEqual(self.dump(store), {"a": "two"})

    # ----------------------------------------------------------------- SSI tests

    def test_write_skew_doctors_both_commit_orders(self) -> None:
        for order in ("t1_first", "t2_first"):
            with self.subTest(order=order):
                store = self.new_store()
                setup = store.begin()
                setup.put("x", "on")
                setup.put("y", "on")
                setup.commit()

                t1 = store.begin()
                t2 = store.begin()
                self.assertEqual(t1.get("x"), "on")
                self.assertEqual(t1.get("y"), "on")
                self.assertEqual(t2.get("x"), "on")
                self.assertEqual(t2.get("y"), "on")
                t1.put("x", "off")
                t2.put("y", "off")

                txs = [t1, t2] if order == "t1_first" else [t2, t1]
                committed, aborted = self.attempt_commits(txs)
                self.assertEqual(len(committed), 1, (committed, aborted))
                self.assertEqual(len(aborted), 1, (committed, aborted))
                final = self.dump(store)
                if committed == [0]:
                    expected = {"x": "off", "y": "on"} if order == "t1_first" else {"x": "on", "y": "off"}
                else:
                    expected = {"x": "on", "y": "off"} if order == "t1_first" else {"x": "off", "y": "on"}
                self.assertEqual(final, expected)

    def test_three_transaction_read_only_anomaly(self) -> None:
        for order in ("t1_then_t3", "t3_then_t1"):
            with self.subTest(order=order):
                store = self.new_store()
                setup = store.begin()
                setup.put("x", "0")
                setup.put("y", "0")
                setup.commit()

                t1 = store.begin()
                self.assertEqual(t1.get("x"), "0")
                t1.put("y", "1")

                t2 = store.begin()
                t2.put("x", "1")
                t2.commit()  # T2 must commit: no cycle exists with T2 alone.

                t3 = store.begin(read_only=True)
                self.assertEqual(t3.get("x"), "1")
                self.assertEqual(t3.get("y"), "0")

                # Attempt to commit T1 and T3 in the requested order.
                if order == "t1_then_t3":
                    t1_result = None
                    try:
                        t1_result = t1.commit()
                    except SerializationError:
                        t1_result = None
                    t3_result = None
                    try:
                        t3_result = t3.commit()
                    except SerializationError:
                        t3_result = None
                else:
                    t3_result = None
                    try:
                        t3_result = t3.commit()
                    except SerializationError:
                        t3_result = None
                    t1_result = None
                    try:
                        t1_result = t1.commit()
                    except SerializationError:
                        t1_result = None

                successes = int(t1_result is not None) + int(t3_result is not None)
                self.assertEqual(successes, 1, (order, t1_result, t3_result))
                final = self.dump(store)
                if t1_result is not None:
                    self.assertEqual(final, {"x": "1", "y": "1"})
                else:
                    self.assertEqual(final, {"x": "1", "y": "0"})

    def test_disjoint_writers_and_concurrent_readers_commit(self) -> None:
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "0")
        setup.put("b", "0")
        setup.commit()

        t1 = store.begin()
        t2 = store.begin()
        self.assertEqual(t1.get("a"), "0")
        self.assertEqual(t2.get("b"), "0")
        t1.put("a", "a1")
        t2.put("b", "b1")
        ts1 = t1.commit()
        ts2 = t2.commit()
        self.assertNotEqual(ts1, ts2)
        self.assertEqual(self.dump(store), {"a": "a1", "b": "b1"})

        readers = [store.begin(read_only=True) for _ in range(4)]
        for reader in readers:
            self.assertEqual(reader.get("a"), "a1")
            self.assertEqual(reader.scan(), [("a", "a1"), ("b", "b1")])
        for reader in readers:
            ts = reader.commit()
            self.assertIsInstance(ts, int)

        # Same-key readers with no writers must all commit.
        r1 = store.begin()
        r2 = store.begin()
        self.assertEqual(r1.get("b"), "b1")
        self.assertEqual(r2.get("b"), "b1")
        r1.commit()
        r2.commit()

    def test_range_scan_phantom_write_skew_insert_both_orders(self) -> None:
        for order in ("t1_first", "t2_first"):
            with self.subTest(order=order):
                store = self.new_store()
                setup = store.begin()
                setup.put("a", "1")
                setup.put("z", "1")
                setup.put("summary", "old")
                setup.commit()

                t1 = store.begin()
                self.assertEqual(t1.scan("a", "n"), [("a", "1")])
                t1.put("summary", "new")

                t2 = store.begin()
                self.assertEqual(t2.get("summary"), "old")
                t2.put("m", "2")

                txs = [t1, t2] if order == "t1_first" else [t2, t1]
                committed, aborted = self.attempt_commits(txs)
                self.assertEqual(len(committed), 1, (committed, aborted))
                self.assertEqual(len(aborted), 1, (committed, aborted))
                final = self.dump(store)
                if committed == [0]:
                    expected = (
                        {"a": "1", "z": "1", "summary": "new"}
                        if order == "t1_first"
                        else {"a": "1", "z": "1", "summary": "old", "m": "2"}
                    )
                else:
                    expected = (
                        {"a": "1", "z": "1", "summary": "old", "m": "2"}
                        if order == "t1_first"
                        else {"a": "1", "z": "1", "summary": "new"}
                    )
                self.assertEqual(final, expected)

    def test_range_scan_phantom_delete_both_orders(self) -> None:
        for order in ("t1_first", "t2_first"):
            with self.subTest(order=order):
                store = self.new_store()
                setup = store.begin()
                for key in ("a", "b", "c", "d"):
                    setup.put(key, key.upper())
                setup.put("summary", "old")
                setup.commit()

                t1 = store.begin()
                self.assertEqual(
                    t1.scan("a", "d"),
                    [("a", "A"), ("b", "B"), ("c", "C")],
                )
                t1.put("summary", "new")

                t2 = store.begin()
                self.assertEqual(t2.get("summary"), "old")
                t2.delete("b")

                txs = [t1, t2] if order == "t1_first" else [t2, t1]
                committed, aborted = self.attempt_commits(txs)
                self.assertEqual(len(committed), 1, (committed, aborted))
                self.assertEqual(len(aborted), 1, (committed, aborted))
                final = self.dump(store)
                if committed == [0]:
                    if order == "t1_first":
                        expected = {"a": "A", "b": "B", "c": "C", "d": "D", "summary": "new"}
                    else:
                        expected = {"a": "A", "c": "C", "d": "D", "summary": "old"}
                else:
                    if order == "t1_first":
                        expected = {"a": "A", "c": "C", "d": "D", "summary": "old"}
                    else:
                        expected = {"a": "A", "b": "B", "c": "C", "d": "D", "summary": "new"}
                self.assertEqual(final, expected)

    # ----------------------------------------------------------------- savepoints

    def test_nested_savepoints_rollback_release(self) -> None:
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "base")
        setup.put("keep", "k")
        setup.commit()

        tx = store.begin()
        tx.put("a", "1")
        tx.savepoint("s1")
        tx.put("b", "2")
        tx.put("a", "2")
        tx.savepoint("s2")
        tx.delete("a")
        tx.put("c", "3")
        self.assertIsNone(tx.get("a"))
        self.assertEqual(
            tx.scan(),
            [("b", "2"), ("c", "3"), ("keep", "k")],
        )

        tx.rollback_to("s1")
        self.assertEqual(tx.get("a"), "1")
        self.assertIsNone(tx.get("b"))
        self.assertIsNone(tx.get("c"))
        self.assertEqual(
            tx.scan(), [("a", "1"), ("keep", "k")]
        )
        with self.assertRaises(SavepointError):
            tx.rollback_to("s2")
        with self.assertRaises(SavepointError):
            tx.savepoint("s1")

        tx.put("d", "4")
        tx.savepoint("s3")
        tx.put("e", "5")
        tx.release_savepoint("s3")
        self.assertEqual(tx.get("e"), "5")
        with self.assertRaises(SavepointError):
            tx.rollback_to("s3")
        with self.assertRaises(SavepointError):
            tx.release_savepoint("s3")

        tx.rollback_to("s1")
        self.assertEqual(tx.get("a"), "1")
        self.assertIsNone(tx.get("d"))
        self.assertIsNone(tx.get("e"))
        tx.release_savepoint("s1")
        with self.assertRaises(SavepointError):
            tx.rollback_to("s1")
        tx.put("f", "6")
        tx.commit()
        self.assertEqual(
            self.dump(store), {"a": "1", "f": "6", "keep": "k"}
        )

    def test_savepoint_errors_and_rolled_back_write_has_no_ww_conflict(self) -> None:
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "0")
        setup.commit()

        tx = store.begin()
        with self.assertRaises(SavepointError):
            tx.rollback_to("missing")
        with self.assertRaises(SavepointError):
            tx.release_savepoint("missing")
        with self.assertRaises(SavepointError):
            tx.savepoint("")
        tx.savepoint("s")
        tx.put("a", "99")
        tx.rollback_to("s")
        tx.release_savepoint("s")

        t2 = store.begin()
        t2.put("a", "1")
        t2.commit()
        # The rolled-back write must not participate in first-committer-wins.
        ts = tx.commit()
        self.assertIsInstance(ts, int)
        self.assertEqual(self.dump(store), {"a": "1"})

    def test_savepoint_rollback_preserves_ssi_predicate_and_point_reads(self) -> None:
        # Predicate read before savepoint, rolled-back write inside, final write.
        store = self.new_store()
        setup = store.begin()
        setup.put("a", "1")
        setup.put("summary", "old")
        setup.commit()
        t1 = store.begin()
        self.assertEqual(t1.scan("a", "n"), [("a", "1")])
        t1.savepoint("s")
        t1.put("m", "temp")
        t1.rollback_to("s")
        t1.put("summary", "new")
        t2 = store.begin()
        self.assertEqual(t2.get("summary"), "old")
        t2.put("m", "final")
        committed, aborted = self.attempt_commits([t1, t2])
        self.assertEqual(len(committed), 1, (committed, aborted))
        self.assertEqual(len(aborted), 1, (committed, aborted))
        final = self.dump(store)
        if committed == [0]:
            self.assertEqual(final, {"a": "1", "summary": "new"})
        else:
            self.assertEqual(
                final, {"a": "1", "summary": "old", "m": "final"}
            )

        # Point-read write skew with a rolled-back intermediate write.
        store2 = self.new_store()
        setup2 = store2.begin()
        setup2.put("x", "0")
        setup2.put("y", "0")
        setup2.commit()
        p1 = store2.begin()
        self.assertEqual(p1.get("x"), "0")
        p1.savepoint("sp")
        p1.put("z", "temp")
        p1.rollback_to("sp")
        p1.put("y", "1")
        p2 = store2.begin()
        self.assertEqual(p2.get("y"), "0")
        p2.put("x", "1")
        committed2, aborted2 = self.attempt_commits([p1, p2])
        self.assertEqual(len(committed2), 1, (committed2, aborted2))
        self.assertEqual(len(aborted2), 1, (committed2, aborted2))

    # ----------------------------------------------------------------------- GC

    def test_gc_respects_long_lived_reader_and_reclaims_after_close(self) -> None:
        store = self.new_store()
        tx = store.begin()
        tx.put("k", "v0")
        tx.put("other", "o0")
        tx.commit()

        reader = store.begin(read_only=True)
        self.assertEqual(reader.get("k"), "v0")
        self.assertEqual(reader.get("other"), "o0")

        for value in ("v1", "v2"):
            w = store.begin()
            w.put("k", value)
            w.commit()
        w = store.begin()
        w.put("other", "o1")
        w.commit()

        # Reader needs v0 and o0; newer versions must remain for newer snapshots.
        self.assertEqual(store.gc(), 0)
        self.assertEqual(reader.get("k"), "v0")
        self.assertEqual(reader.get("other"), "o0")
        self.assertEqual(
            reader.scan(), [("k", "v0"), ("other", "o0")]
        )

        reader.abort()
        # k: anchor is v2; reclaim v0, v1 (2). other: anchor o1; reclaim o0 (1).
        self.assertEqual(store.gc(), 3)
        self.assertEqual(self.dump(store), {"k": "v2", "other": "o1"})
        self.assertEqual(store.gc(), 0)

    def test_gc_with_delete_tombstones_and_old_reader(self) -> None:
        store = self.new_store()
        tx = store.begin()
        tx.put("k", "v1")
        tx.commit()
        old_reader = store.begin(read_only=True)
        self.assertEqual(old_reader.get("k"), "v1")

        d = store.begin()
        d.delete("k")
        d.commit()
        self.assertEqual(store.gc(), 0)
        self.assertEqual(old_reader.get("k"), "v1")
        old_reader.abort()

        self.assertEqual(store.gc(), 1)  # removes v1, keeps tombstone anchor
        self.assertIsNone(self.dump(store).get("k"))
        self.assertEqual(store.gc(), 0)

        tx2 = store.begin()
        tx2.put("k", "v3")
        tx2.commit()
        self.assertEqual(store.gc(), 1)  # removes tombstone
        self.assertEqual(self.dump(store), {"k": "v3"})

    # ---------------------------------------------------------------------- WAL

    def test_wal_recovery_replays_commits_and_skips_aborted(self) -> None:
        wal_name = "basic.wal"
        path = self.tmp_path / wal_name
        store = MVCCStore(str(path))
        tx1 = store.begin()
        tx1.put("a", "1")
        tx1.put("b", "2")
        ts1 = tx1.commit()
        tx2 = store.begin()
        tx2.put("a", "3")
        tx2.delete("b")
        ts2 = tx2.commit()
        ro = store.begin(read_only=True)
        ts3 = ro.commit()
        tx4 = store.begin()
        tx4.put("c", "4")
        ts4 = tx4.commit()
        aborted = store.begin()
        aborted.put("z", "9")
        aborted.abort()
        dangling = store.begin()
        dangling.put("y", "8")
        store.close()

        self.assertEqual([ts1, ts2, ts3, ts4], [1, 2, 3, 4])
        frames = _parse_frames(path.read_bytes())
        self.assertEqual(len(frames), 4)
        self.assertTrue(all(frame[2]["kind"] == "commit" for frame in frames))
        self.assertEqual([frame[2]["ts"] for frame in frames], [1, 2, 3, 4])
        self.assertEqual(frames[2][2]["ops"], [])

        reopened = MVCCStore(str(path))
        self.addCleanup(reopened.close)
        self.assertEqual(
            self.dump(reopened), {"a": "3", "c": "4"}
        )
        check = reopened.begin()
        self.assertEqual(check.get("a"), "3")
        self.assertEqual(check.get("b"), None)
        check.put("d", "5")
        ts5 = check.commit()
        self.assertEqual(ts5, 5)

        store2 = MVCCStore(str(path))
        self.addCleanup(store2.close)
        self.assertEqual(
            self.dump(store2), {"a": "3", "c": "4", "d": "5"}
        )

    def test_wal_torn_tail_partial_frame_truncated_and_recovered(self) -> None:
        path = self.tmp_path / "torn_partial.wal"
        store = MVCCStore(str(path))
        for key in ("a", "b", "c"):
            tx = store.begin()
            tx.put(key, key.upper())
            tx.commit()
        store.close()
        original = path.read_bytes()
        frames = _parse_frames(original)
        self.assertEqual(len(frames), 3)
        last_start, last_end, _ = frames[-1]
        self.assertGreater(last_end - last_start, 14)
        # Truncate inside the final frame's payload.
        path.write_bytes(original[: last_end - 3])
        reopened = MVCCStore(str(path))
        self.addCleanup(reopened.close)
        self.assertEqual(self.dump(reopened), {"a": "A", "b": "B"})
        self.assertEqual(path.stat().st_size, last_start)
        tx = reopened.begin()
        tx.put("d", "D")
        tx.commit()
        reopened.close()
        again = MVCCStore(str(path))
        self.addCleanup(again.close)
        self.assertEqual(self.dump(again), {"a": "A", "b": "B", "d": "D"})

    def test_wal_torn_tail_bad_final_crc_and_partial_header(self) -> None:
        path = self.tmp_path / "torn_crc.wal"
        store = MVCCStore(str(path))
        for key in ("a", "b", "c"):
            tx = store.begin()
            tx.put(key, key.upper())
            tx.commit()
        store.close()
        original = path.read_bytes()
        frames = _parse_frames(original)
        last_start, last_end, _ = frames[-1]
        corrupted = bytearray(original)
        corrupted[last_end - 1] ^= 0x01
        path.write_bytes(bytes(corrupted))
        reopened = MVCCStore(str(path))
        self.addCleanup(reopened.close)
        self.assertEqual(self.dump(reopened), {"a": "A", "b": "B"})
        self.assertEqual(path.stat().st_size, last_start)
        reopened.close()

        # Partial header appended after valid frames is a torn tail.
        path2 = self.tmp_path / "torn_header.wal"
        store2 = MVCCStore(str(path2))
        for key in ("a", "b", "c"):
            tx = store2.begin()
            tx.put(key, key.upper())
            tx.commit()
        store2.close()
        valid_bytes = path2.read_bytes()
        path2.write_bytes(valid_bytes + b"MVW1\x00")
        reopened2 = MVCCStore(str(path2))
        self.addCleanup(reopened2.close)
        self.assertEqual(
            self.dump(reopened2), {"a": "A", "b": "B", "c": "C"}
        )
        self.assertEqual(path2.stat().st_size, len(valid_bytes))

    def test_wal_mid_log_corruption_raises_and_file_untouched(self) -> None:
        for corrupt_kind in ("payload", "magic"):
            with self.subTest(corrupt_kind=corrupt_kind):
                path = self.tmp_path / f"mid_{corrupt_kind}.wal"
                store = MVCCStore(str(path))
                for index in range(4):
                    tx = store.begin()
                    tx.put(f"k{index}", f"v{index}")
                    tx.commit()
                store.close()
                original = path.read_bytes()
                frames = _parse_frames(original)
                self.assertEqual(len(frames), 4)
                corrupt_index = 1  # non-final frame, has trailing frames
                start, end, _ = frames[corrupt_index]
                corrupted = bytearray(original)
                if corrupt_kind == "payload":
                    corrupted[end - 1] ^= 0x01
                else:
                    corrupted[start] ^= 0x01
                corrupted_bytes = bytes(corrupted)
                path.write_bytes(corrupted_bytes)
                with self.assertRaises(WalCorruptionError):
                    MVCCStore(str(path))
                self.assertEqual(path.read_bytes(), corrupted_bytes)

    def test_checkpoint_compacts_wal_and_preserves_active_snapshot(self) -> None:
        path = self.tmp_path / "checkpoint.wal"
        store = MVCCStore(str(path))
        t = store.begin()
        t.put("a", "1")
        t.put("b", "2")
        t.commit()
        old_reader = store.begin(read_only=True)
        self.assertEqual(old_reader.get("a"), "1")

        t = store.begin()
        t.put("a", "10")
        t.put("c", "3")
        t.commit()
        store.checkpoint()

        data = path.read_bytes()
        frames = _parse_frames(data)
        self.assertEqual(len(frames), 1)
        record = frames[0][2]
        self.assertEqual(record["kind"], "snapshot")
        self.assertEqual(record["ts"], 2)
        self.assertEqual(
            record["data"], [["a", "10"], ["b", "2"], ["c", "3"]]
        )

        # Old snapshot continues to work in the running process.
        self.assertEqual(old_reader.get("a"), "1")
        self.assertEqual(old_reader.scan(), [("a", "1"), ("b", "2")])

        t = store.begin()
        t.put("d", "4")
        t.commit()
        self.assertEqual(
            old_reader.scan(), [("a", "1"), ("b", "2")]
        )
        old_reader.abort()
        frames2 = _parse_frames(path.read_bytes())
        self.assertEqual(len(frames2), 2)
        self.assertEqual(frames2[1][2]["kind"], "commit")
        self.assertEqual(frames2[1][2]["ts"], 3)
        store.close()

        reopened = MVCCStore(str(path))
        self.addCleanup(reopened.close)
        self.assertEqual(
            self.dump(reopened), {"a": "10", "b": "2", "c": "3", "d": "4"}
        )
        t = reopened.begin()
        t.put("e", "5")
        self.assertEqual(t.commit(), 4)

        # Memory-only checkpoint is a no-op and remains usable.
        mem = self.new_store()
        tx = mem.begin()
        tx.put("x", "1")
        tx.commit()
        mem.checkpoint()
        self.assertEqual(self.dump(mem), {"x": "1"})

    # ----------------------------------------------------------- errors/perf/oracle

    def test_closed_transactions_store_and_read_only_errors(self) -> None:
        store = self.new_store()
        tx = store.begin()
        tx.put("a", "1")
        tx.commit()
        for action in (
            lambda: tx.get("a"),
            lambda: tx.put("a", "2"),
            lambda: tx.delete("a"),
            lambda: tx.scan(),
            lambda: tx.savepoint("s"),
            lambda: tx.rollback_to("s"),
            lambda: tx.release_savepoint("s"),
            lambda: tx.commit(),
            lambda: tx.abort(),
        ):
            with self.assertRaises(TransactionClosedError):
                action()

        aborted = store.begin()
        aborted.abort()
        aborted.abort()  # no-op on already aborted
        with self.assertRaises(TransactionClosedError):
            aborted.get("a")
        with self.assertRaises(TransactionClosedError):
            aborted.commit()

        ro = store.begin(read_only=True)
        with self.assertRaises(ValueError):
            ro.put("x", "y")
        with self.assertRaises(ValueError):
            ro.delete("a")
        self.assertEqual(ro.get("x"), None)
        self.assertEqual(ro.get("a"), "1")
        ro.commit()

        active = store.begin()
        active.put("pending", "x")
        store.close()
        store.close()  # idempotent
        with self.assertRaises(TransactionClosedError):
            active.get("pending")
        with self.assertRaises(TransactionClosedError):
            store.begin()
        with self.assertRaises(TransactionClosedError):
            store.gc()
        with self.assertRaises(TransactionClosedError):
            store.checkpoint()

    def test_performance_bulk_5000_keys_and_100_interleaved_txns(self) -> None:
        store = self.new_store()
        started = time.perf_counter()

        tx = store.begin()
        for i in range(5000):
            tx.put(f"k{i:05d}", f"v{i}")
        tx.commit()
        reader = store.begin(read_only=True)
        rows = reader.scan()
        self.assertEqual(len(rows), 5000)
        self.assertEqual(rows[0], ("k00000", "v0"))
        self.assertEqual(rows[-1], ("k04999", "v4999"))
        self.assertEqual([k for k, _ in rows], sorted(k for k, _ in rows))
        reader.commit()

        for batch in range(20):
            txs = [store.begin() for _ in range(5)]
            for j, txi in enumerate(txs):
                key = f"k{batch * 5 + j:05d}"
                self.assertIsNotNone(txi.get(key))
                txi.put(key, f"updated-{batch}-{j}")
            for txi in txs:
                txi.commit()

        check = store.begin(read_only=True)
        sample = check.scan("k00000", "k00005")
        self.assertEqual(sample[0], ("k00000", "updated-0-0"))
        self.assertEqual(sample[4], ("k00004", "updated-0-4"))
        check.commit()
        elapsed = time.perf_counter() - started
        self.assertLess(
            elapsed,
            5.0,
            f"performance requirement missed: {elapsed:.3f}s",
        )

    @staticmethod
    def _serial_replay(initial, traces, order, tomb):
        state = dict(initial)
        for txid in order:
            trace = traces[txid]
            local: dict[str, object] = {}
            for op in trace["ops"]:
                kind = op[0]
                if kind == "get":
                    _, key, observed = op
                    value = local[key] if key in local else state.get(key)
                    if value is tomb:
                        value = None
                    if value != observed:
                        return None
                elif kind == "scan":
                    _, start, end, observed = op
                    merged = dict(state)
                    for key, value in local.items():
                        if value is tomb:
                            merged.pop(key, None)
                        else:
                            merged[key] = value
                    got = sorted(
                        (key, value)
                        for key, value in merged.items()
                        if (start is None or key >= start)
                        and (end is None or key < end)
                    )
                    if got != [tuple(row) for row in observed]:
                        return None
                elif kind == "put":
                    _, key, value = op
                    local[key] = value
                elif kind == "delete":
                    _, key = op
                    local[key] = tomb
            for key, value in local.items():
                if value is tomb:
                    state.pop(key, None)
                else:
                    state[key] = value
        return state

    @classmethod
    def _is_serializable(cls, initial, traces, committed_ids, final_state, tomb):
        for order in itertools.permutations(committed_ids):
            replayed = cls._serial_replay(initial, traces, order, tomb)
            if replayed == final_state:
                return True, order
        return False, None

    def test_randomized_serializability_oracle_30_schedules(self) -> None:
        tomb = object()
        keys = ["a", "b", "c"]
        scan_bounds = [
            (None, None),
            ("a", "c"),
            ("a", "d"),
            ("b", "c"),
            ("b", None),
            (None, "b"),
            ("c", None),
            ("a", "a"),
        ]
        for seed in range(30):
            rng = random.Random(1000 + seed)
            store = self.new_store()
            setup = store.begin()
            for key in keys:
                setup.put(key, "0")
            setup.commit()
            initial = {key: "0" for key in keys}

            n_tx = 4 + (seed % 2)  # 4 or 5 concurrent transactions
            plans = []
            for i in range(n_tx):
                read_only = rng.random() < 0.25
                op_count = rng.randint(1, 5)
                ops = []
                for j in range(op_count):
                    r = rng.random()
                    if read_only:
                        if r < 0.55:
                            ops.append(("get", rng.choice(keys)))
                        else:
                            start, end = rng.choice(scan_bounds)
                            ops.append(("scan", start, end))
                    else:
                        if r < 0.30:
                            ops.append(("get", rng.choice(keys)))
                        elif r < 0.58:
                            ops.append(
                                (
                                    "put",
                                    rng.choice(keys),
                                    f"t{i}o{j}",
                                )
                            )
                        elif r < 0.72:
                            ops.append(("delete", rng.choice(keys)))
                        else:
                            start, end = rng.choice(scan_bounds)
                            ops.append(("scan", start, end))
                if not ops:
                    ops.append(("get", rng.choice(keys)))
                plans.append({"read_only": read_only, "ops": ops})

            status = [0] * n_tx  # 0 not started, 1 active, 2 done
            next_op = [0] * n_tx
            traces = [{"ops": []} for _ in range(n_tx)]
            txs: list = [None] * n_tx
            committed: set[int] = set()
            aborted: set[int] = set()

            while len(committed) + len(aborted) < n_tx:
                actions = []
                for i in range(n_tx):
                    if status[i] == 0:
                        actions.append(("begin", i))
                    elif status[i] == 1:
                        if next_op[i] < len(plans[i]["ops"]):
                            actions.append(("op", i))
                        else:
                            actions.append(("commit", i))
                action, i = rng.choice(actions)
                if action == "begin":
                    txs[i] = store.begin(read_only=plans[i]["read_only"])
                    status[i] = 1
                elif action == "op":
                    op = plans[i]["ops"][next_op[i]]
                    next_op[i] += 1
                    tx = txs[i]
                    trace = traces[i]
                    kind = op[0]
                    if kind == "get":
                        observed = tx.get(op[1])
                        trace["ops"].append(("get", op[1], observed))
                    elif kind == "put":
                        tx.put(op[1], op[2])
                        trace["ops"].append(("put", op[1], op[2]))
                    elif kind == "delete":
                        tx.delete(op[1])
                        trace["ops"].append(("delete", op[1]))
                    else:
                        observed_scan = tx.scan(op[1], op[2])
                        trace["ops"].append(
                            ("scan", op[1], op[2], observed_scan)
                        )
                else:
                    try:
                        ts = txs[i].commit()
                    except SerializationError:
                        aborted.add(i)
                    else:
                        self.assertIsInstance(ts, int)
                        self.assertGreater(ts, 0)
                        committed.add(i)
                    status[i] = 2

            self.assertGreaterEqual(
                len(committed),
                1,
                f"seed {seed}: all transactions aborted",
            )
            final_state = self.dump(store)
            ok, order = self._is_serializable(
                initial,
                traces,
                sorted(committed),
                final_state,
                tomb,
            )
            self.assertTrue(
                ok,
                msg=(
                    f"seed={seed} committed={sorted(committed)} "
                    f"aborted={sorted(aborted)} plans={plans} "
                    f"traces={traces} final={final_state}"
                ),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
