"""Serializable Snapshot Isolation MVCC KV store with WAL.

Starter stub: implement the public API specified in SPEC.md.
"""

from __future__ import annotations

import os


class SerializationError(Exception):
    """Raised when a transaction cannot commit without violating serializability."""


class WriteConflictError(SerializationError):
    """Raised for first-committer-wins write-write conflicts."""


class WalCorruptionError(Exception):
    """Raised when the WAL has corruption before the final torn tail."""


class SavepointError(Exception):
    """Raised for invalid savepoint operations."""


class TransactionClosedError(Exception):
    """Raised when operating on a closed store or transaction."""


class MVCCStore:
    def __init__(self, wal_path: str | os.PathLike[str] | None = None) -> None:
        raise NotImplementedError("MVCCStore is not implemented yet")

    def begin(self, read_only: bool = False) -> "Transaction":
        raise NotImplementedError

    def checkpoint(self) -> None:
        raise NotImplementedError

    def gc(self) -> int:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class Transaction:
    def get(self, key: str) -> str | None:
        raise NotImplementedError

    def put(self, key: str, value: str) -> None:
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError

    def scan(
        self,
        start_key: str | None = None,
        end_key: str | None = None,
    ) -> list[tuple[str, str]]:
        raise NotImplementedError

    def savepoint(self, name: str) -> None:
        raise NotImplementedError

    def rollback_to(self, name: str) -> None:
        raise NotImplementedError

    def release_savepoint(self, name: str) -> None:
        raise NotImplementedError

    def commit(self) -> int:
        raise NotImplementedError

    def abort(self) -> None:
        raise NotImplementedError

