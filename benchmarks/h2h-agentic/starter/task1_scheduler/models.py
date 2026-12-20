"""Core value objects and errors for the DAG scheduler."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class SchedulerError(Exception):
    """Base class for all scheduler errors."""


class CycleError(SchedulerError):
    """Raised when a dependency graph would contain a cycle."""


class IdempotencyConflictError(SchedulerError):
    """Raised when an idempotency key is reused with a different payload."""


class StaleFenceError(SchedulerError):
    """Raised when a worker presents a stale or invalid lease fence."""


class NotFoundError(SchedulerError):
    """Raised when a referenced job does not exist."""


class JobStatus(Enum):
    BLOCKED = "BLOCKED"
    READY = "READY"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    DEAD = "DEAD"
    CANCELLED = "CANCELLED"


TERMINAL_STATUSES = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.DEAD, JobStatus.CANCELLED}
)
ACTIVE_STATUSES = frozenset({JobStatus.BLOCKED, JobStatus.READY, JobStatus.RUNNING})


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    priority: int = 0
    max_attempts: int = 3
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise ValueError("priority must be an integer")
        if (
            not isinstance(self.max_attempts, int)
            or isinstance(self.max_attempts, bool)
            or self.max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")
        try:
            deps = tuple(sorted(set(self.depends_on)))
        except TypeError as exc:
            raise ValueError("depends_on must be an iterable of strings") from exc
        if any(not isinstance(dep, str) or not dep for dep in deps):
            raise ValueError("dependency IDs must be non-empty strings")
        object.__setattr__(self, "depends_on", deps)


@dataclass(frozen=True)
class Lease:
    job_id: str
    worker_id: str
    fence_token: int
    expires_at: float


@dataclass
class Job:
    job_id: str
    tenant_id: str
    priority: int
    max_attempts: int
    attempts: int
    status: JobStatus
    depends_on: tuple[str, ...]
    available_at: float
    ready_at: float | None
    started_at: float | None
    expires_at: float | None
    worker_id: str | None
    fence_token: int
    result: str | None
    error: str | None


class FakeClock:
    """Thread-safe monotonic injectable clock for deterministic tests."""

    def __init__(self, initial: float = 0.0) -> None:
        if not isinstance(initial, (int, float)) or isinstance(initial, bool):
            raise ValueError("initial time must be a number")
        self._now = float(initial)
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, delta: float) -> float:
        if (
            not isinstance(delta, (int, float))
            or isinstance(delta, bool)
            or delta < 0
        ):
            raise ValueError("delta must be a non-negative number")
        with self._lock:
            self._now += float(delta)
            return self._now

