"""SQLite persistence layer for the DAG scheduler."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterable

from models import Job, JobStatus


class LeaseStore:
    """A small thread-safe SQLite store holding jobs and idempotency records."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            parent = Path(self.db_path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                try:
                    self._conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.Error:
                    pass
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    max_attempts INTEGER NOT NULL,
                    attempts INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    depends_on TEXT NOT NULL,
                    available_at REAL NOT NULL,
                    ready_at REAL,
                    started_at REAL,
                    expires_at REAL,
                    worker_id TEXT,
                    fence_token INTEGER NOT NULL,
                    result TEXT,
                    error TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency (
                    key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    job_ids TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_tenant ON jobs(tenant_id)"
            )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        return Job(
            job_id=row["job_id"],
            tenant_id=row["tenant_id"],
            priority=int(row["priority"]),
            max_attempts=int(row["max_attempts"]),
            attempts=int(row["attempts"]),
            status=JobStatus(row["status"]),
            depends_on=tuple(json.loads(row["depends_on"])),
            available_at=float(row["available_at"]),
            ready_at=None if row["ready_at"] is None else float(row["ready_at"]),
            started_at=None if row["started_at"] is None else float(row["started_at"]),
            expires_at=None if row["expires_at"] is None else float(row["expires_at"]),
            worker_id=row["worker_id"],
            fence_token=int(row["fence_token"]),
            result=row["result"],
            error=row["error"],
        )

    def insert_job(self, job: Job) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, tenant_id, priority, max_attempts, attempts, status,
                    depends_on, available_at, ready_at, started_at, expires_at,
                    worker_id, fence_token, result, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.tenant_id,
                    int(job.priority),
                    int(job.max_attempts),
                    int(job.attempts),
                    job.status.value,
                    json.dumps(list(job.depends_on), separators=(",", ":")),
                    float(job.available_at),
                    job.ready_at,
                    job.started_at,
                    job.expires_at,
                    job.worker_id,
                    int(job.fence_token),
                    job.result,
                    job.error,
                ),
            )

    def update_job(self, job: Job) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs SET
                    tenant_id = ?, priority = ?, max_attempts = ?, attempts = ?,
                    status = ?, depends_on = ?, available_at = ?, ready_at = ?,
                    started_at = ?, expires_at = ?, worker_id = ?,
                    fence_token = ?, result = ?, error = ?
                WHERE job_id = ?
                """,
                (
                    job.tenant_id,
                    int(job.priority),
                    int(job.max_attempts),
                    int(job.attempts),
                    job.status.value,
                    json.dumps(list(job.depends_on), separators=(",", ":")),
                    float(job.available_at),
                    job.ready_at,
                    job.started_at,
                    job.expires_at,
                    job.worker_id,
                    int(job.fence_token),
                    job.result,
                    job.error,
                    job.job_id,
                ),
            )

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return None if row is None else self._row_to_job(row)

    def list_jobs(self, tenant_id: str | None = None) -> list[Job]:
        with self._lock:
            if tenant_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY job_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE tenant_id = ? ORDER BY job_id ASC",
                    (tenant_id,),
                ).fetchall()
            return [self._row_to_job(row) for row in rows]

    def count_running(self, tenant_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE tenant_id = ? AND status = ?",
                (tenant_id, JobStatus.RUNNING.value),
            ).fetchone()
            return int(row["n"])

    def get_idempotency(self, key: str) -> tuple[str, list[str]] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload, job_ids FROM idempotency WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            return row["payload"], list(json.loads(row["job_ids"]))

    def put_idempotency(self, key: str, payload: str, job_ids: Iterable[str]) -> None:
        ids = list(job_ids)
        with self._lock:
            self._conn.execute(
                "INSERT INTO idempotency (key, payload, job_ids) VALUES (?, ?, ?)",
                (key, payload, json.dumps(ids, separators=(",", ":"))),
            )

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

