import unittest

from mvcc_kv import (
    MVCCStore,
    SavepointError,
    SerializationError,
    TransactionClosedError,
    WalCorruptionError,
    WriteConflictError,
)


class SmokeTests(unittest.TestCase):
    def test_snapshot_commit_and_scan(self) -> None:
        store = MVCCStore()
        tx = store.begin()
        tx.put("alpha", "1")
        tx.put("beta", "2")
        self.assertEqual(tx.get("alpha"), "1")
        tx.commit()

        reader = store.begin(read_only=True)
        self.assertEqual(
            reader.scan("alpha", "gamma"), [("alpha", "1"), ("beta", "2")]
        )
        self.assertEqual(reader.get("beta"), "2")
        reader.commit()
        store.close()

    def test_write_conflict_is_serialization_error(self) -> None:
        store = MVCCStore()
        t1 = store.begin()
        t2 = store.begin()
        t1.put("k", "one")
        t2.put("k", "two")
        t1.commit()
        with self.assertRaises(WriteConflictError):
            t2.commit()
        self.assertTrue(issubclass(WriteConflictError, SerializationError))
        store.close()


if __name__ == "__main__":
    unittest.main()
