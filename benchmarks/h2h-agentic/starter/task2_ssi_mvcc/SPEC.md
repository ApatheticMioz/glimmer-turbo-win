# Task 2 — Serializable Snapshot Isolation MVCC Key-Value Store with Crash-Safe WAL

Implement `mvcc_kv.py` using **Python 3.12 standard library only** (`sqlite3` is not needed;
immutable in-memory structures, `threading`, `json`, `struct`, `zlib`, `os`, `tempfile`, etc. are
fine).

Public API (all in `mvcc_kv.py`):

```python
class SerializationError(Exception): ...
class WriteConflictError(SerializationError): ...
class WalCorruptionError(Exception): ...
class SavepointError(Exception): ...
class TransactionClosedError(Exception): ...

class MVCCStore:
    def __init__(self, wal_path: str | os.PathLike[str] | None = None) -> None: ...
    def begin(self, read_only: bool = False) -> "Transaction": ...
    def checkpoint(self) -> None: ...
    def gc(self) -> int: ...
    def close(self) -> None: ...

class Transaction:
    def get(self, key: str) -> str | None: ...
    def put(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> None: ...
    def scan(
        self,
        start_key: str | None = None,
        end_key: str | None = None,
    ) -> list[tuple[str, str]]: ...
    def savepoint(self, name: str) -> None: ...
    def rollback_to(self, name: str) -> None: ...
    def release_savepoint(self, name: str) -> None: ...
    def commit(self) -> int: ...
    def abort(self) -> None: ...
```

Keys and values are `str`. Keys use normal Python string (Unicode code point) lexicographic order.
All public store/transaction methods are thread-safe. A store may have multiple simultaneously
active transactions.

## 1. Transactions, snapshots, and visibility

- `begin()` creates an active transaction whose snapshot includes exactly all transactions
  committed before `begin()` returned. Let `last_commit_ts` be the largest commit timestamp
  assigned so far (`0` initially). The new transaction's `snapshot_ts = last_commit_ts`.
- Every read (`get`, `scan`) observes the database state as of `snapshot_ts`, overlaid with the
  transaction's own uncommitted puts/deletes. Later commits by other transactions are never visible
  to it.
- `put(key, value)` records a write visible to this transaction (`get(key) == value`, included in
  `scan`); it does not affect other transactions before commit.
- `delete(key)` records a delete visible to this transaction (`get(key) is None`, omitted from
  `scan`); deleting a missing key is allowed.
- `get(key)` returns the current visible string or `None`.
- `scan(start_key=None, end_key=None)` returns `(key, value)` pairs for all live keys in
  `[start_key, end_key)` in ascending key order: `start_key` is inclusive, `end_key` is
  exclusive; `None` means unbounded on that side. If both are present and `start_key >= end_key`,
  return `[]`. Local puts/deletes are applied, deletes omitted, and keys sorted ascending.
- Calling any operation (`get/put/delete/scan/savepoint/rollback_to/release_savepoint/commit/abort`)
  on a closed/aborted/committed transaction raises `TransactionClosedError`, except that
  `abort()` on an already aborted transaction is a no-op.
- A read-only transaction (`begin(read_only=True)`) may read, scan, use savepoints, commit, or
  abort; `put`/`delete` on it raise `ValueError` and make no change.
- `abort()` discards all local writes immediately and makes the transaction inactive; nothing is
  written to the WAL. Aborting an active transaction always succeeds.
- `commit() -> int` closes the transaction on success or failure. On success it returns the
  assigned positive integer `commit_ts` (strictly greater than all previous commit timestamps,
  including read-only commits). On failure it raises one of the serialization errors below, the
  transaction is aborted/closed, and none of its writes become visible. A commit failure has no
  side effects on the database or WAL.
- Committing a transaction with no net writes (including read-only transactions) is allowed; it
  still receives the next `commit_ts` and must still satisfy serializability validation. It may be
  aborted with `SerializationError` if required (for example the read-only third transaction in a
  3-transaction cycle).

## 2. Isolation guarantees

The store must provide **full serializable snapshot isolation**. Equivalently, for every set of
transactions that commit, there must exist a total serial order of those transactions such that
executing them one at a time from the initial database produces exactly the read/scan results each
transaction observed and the same final database state. (Snapshot reads plus this serializability
requirement; strict serializability with respect to commit order is not required.)

Required conflict behavior:

1. **First-committer-wins / write-write conflicts.** If an active transaction has written
   (`put` or `delete`) key `k`, and another transaction commits a write to `k` after the first
   transaction's `snapshot_ts` (i.e. concurrent overlapping transactions), the first transaction's
   later `commit()` must raise `WriteConflictError` (which is a subclass of `SerializationError`).
   This applies to put/put, put/delete, delete/put, and delete/delete. No lost updates. The
   earlier committer succeeds.
2. **Write skew / rw cycles.** Two concurrent transactions that each read something the other
   writes (for example both read `x` and `y`, one writes `x`, the other writes `y`) must not both
   commit: the later committer (or both if aborted for another reason) must raise
   `SerializationError` so the committed set is serializable.
3. **Read-only anomaly / 3-transaction cycles.** A read-only transaction can participate in a
   serialization cycle with two writers and may be the transaction that must be aborted. Any
   committed set must remain serializable; at least one transaction in such a cycle must raise
   `SerializationError`.
4. **Range/predicate phantoms.** A `scan(start, end)` is a predicate read over the half-open key
   range. A concurrent committed `put` or `delete` of a key inside that range that was not visible
   to the scan's snapshot creates a read-write (anti-dependency) conflict with the scanning
   transaction. Combined with a reverse conflict, one transaction must abort with
   `SerializationError` (e.g. T1 scans range and writes summary; T2 reads summary and
   inserts/deletes a key in range). It is not sufficient to track only point `get`s.
5. **No spurious aborts.** Concurrent transactions with no conflicting reads/writes must commit:
   two concurrent disjoint writers (`T1` reads/writes `a`, `T2` reads/writes `b`) must both
   commit; concurrent read-only transactions must commit; concurrent transactions that both read
   the same key without writing (no cycle) must commit.
6. **Savepoints and SSI safety.** Savepoints only affect the transaction's local write overlay.
   `savepoint(name)` records the current local write state; duplicate active savepoint names raise
   `SavepointError`; names must be non-empty `str` else `SavepointError`.
   `rollback_to(name)` requires an active savepoint (else `SavepointError`), restores the local
   write overlay to exactly its state when `name` was created (undoing later puts/deletes),
   destroys savepoints created after `name`, and keeps `name` itself active.
   `release_savepoint(name)` requires an active savepoint (else `SavepointError`), destroys it and
   all savepoints created after it, and leaves the local write overlay unchanged.
   Savepoint operations on a closed transaction raise `TransactionClosedError`.
   Rolling back local writes must still preserve serializability: read/scan observations made
   before a rollback remain part of the transaction's SSI tracking (do not erase predicate/read
   dependencies just because a local write was rolled back). A rolled-back write must not cause a
   write-write conflict at commit.
7. Deadlocks must not occur; commit validation and state publication are atomic.

## 3. Garbage collection (`gc`)

Committed versions are immutable MVCC records per key (value or tombstone), each tagged with its
commit timestamp. `store.gc() -> int` removes obsolete records that can never be visible to any
active or future transaction and returns the number of version records physically removed.

Let `oldest_snapshot = min(tx.snapshot_ts for every active transaction)` if any transaction is
active, else `last_commit_ts`. For each key, let `anchor` be the newest version with
`commit_ts <= oldest_snapshot` (if any). Remove every version older than `anchor`; keep `anchor`
and every version newer than `oldest_snapshot`. If there is no version `<= oldest_snapshot`, keep
all versions. This guarantees every active transaction keeps seeing its snapshot and future
transactions keep seeing the latest state. In particular, a long-lived reader's visible version
must never be deleted; after it closes, the next `gc()` reclaims older versions. GC must not change
logical visibility or WAL content.

## 4. WAL format and crash recovery (`wal_path`)

When `wal_path is None`, the store is memory-only (no file I/O on commit; `checkpoint()` is a
no-op).

When `wal_path` is given, it is a binary file of frames. **Exact frame layout:**

```text
offset 0:  magic           4 bytes   b"MVW1"
offset 4:  payload_length  uint32 big-endian
offset 8:  crc32           uint32 big-endian
offset 12: payload         payload_length bytes UTF-8 JSON
```

- `crc32 = zlib.crc32(payload) & 0xFFFFFFFF` (CRC over payload bytes only).
- Payload JSON canonical form: `json.dumps(obj, sort_keys=True, separators=(",", ":"),
  ensure_ascii=False).encode("utf-8")`.
- A **commit record** is:

  ```json
  {"kind":"commit","ts":<int commit_ts>,"ops":[<op>, ...]}
  ```

  where `ops` is sorted by key ascending and each op is `["put", key, value]` or
  `["delete", key]`. Net writes for a commit are emitted (a committed transaction that only
  returned to its snapshot state may emit `[]`). Read-only commits emit `ops: []`.
- A **snapshot record** (written by `checkpoint`) is:

  ```json
  {"kind":"snapshot","ts":<int last_commit_ts>,"data":[[key, value], ...]}
  ```

  `data` contains all live key/value pairs sorted by key. Replaying a snapshot replaces the
  committed state with exactly `data` at timestamp `ts` and sets `last_commit_ts = ts`. Replaying
  commits applies their ops to the latest committed state at their `ts` (strictly increasing) and
  updates `last_commit_ts`.

**Commit durability:** `tx.commit()` must append its commit frame (even for read-only/empty),
flush, and `os.fsync` before returning successfully. Opening `MVCCStore(wal_path)` loads an
existing file by replaying all valid frames. The recovered store must expose all committed state
and continue commit timestamps after the largest recovered `ts`.

**Torn tail vs mid-log corruption** (on open/replay):

- Scan frames from offset 0.
- At an offset, if `remaining == 0`, replay is complete.
- If `0 < remaining < 12` (partial header at EOF), or a frame header+payload extends beyond EOF
  (`offset + 12 + length > file_size`), that is a torn tail: ignore it, truncate the file to the
  last complete valid frame offset, and recover all earlier records cleanly.
- If a frame at EOF has invalid magic or bad CRC and its computed frame end would be `>=` the file
  size (it is the final/incomplete frame), also treat it as a torn tail: truncate to the start of
  that frame and recover earlier records. No exception is raised for a torn tail.
- If a complete frame followed by trailing bytes (`frame_end < file_size`) has bad magic, bad CRC,
  or an invalid/truncated JSON payload/schema, raise `WalCorruptionError`; this is corruption in
  the middle of the log and the file must not be silently truncated. Malformed payload with a valid
  CRC also raises `WalCorruptionError`.
- Torn-tail truncation must physically truncate the WAL file to the last valid offset (so a later
  reopen succeeds and appended frames follow valid data).

**Checkpoint:** `checkpoint()` atomically replaces the WAL file with a single valid snapshot frame
containing the current committed live state and `ts = last_commit_ts`; it must use a temporary file
in the same directory + flush/fsync + `os.replace` so a crash before replacement leaves the old
WAL intact. After checkpoint, subsequent commits append commit frames to the new WAL. Checkpoint
must not affect active transactions' snapshots or MVCC visibility in the running process. If no
WAL path, it is a no-op.

`close()` is idempotent, closes the WAL file handle, and marks active transactions closed (any
further transaction/store operation except idempotent `close()` raises `TransactionClosedError`).

## 5. Performance

The implementation must comfortably handle a bulk transaction inserting/scanning 5,000 keys plus
100 interleaved transactions in under 5 seconds on a normal developer machine (in-memory store).
Avoid O(n^2) read paths / quadratic per-commit history scans.

## 6. Hidden-test summary

The hidden suite exercises: snapshot + read-your-writes, ordered/bounded scans, WW conflicts for
put/delete combinations, classic write skew in both commit orders, 3-transaction read-only anomaly,
range-scan and delete-scan phantoms, disjoint-concurrency liveness, nested savepoint rollback and
SSI retention, GC with long-lived readers and deletes, WAL replay, torn-tail truncation (partial
frame and bad final CRC), mid-log `WalCorruptionError`, checkpoint compaction/reopen, performance,
and a randomized serializability oracle over 30 interleaved 4–5 transaction schedules.
