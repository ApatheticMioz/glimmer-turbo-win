"""Multi-tenant DAG scheduler built on the SQLite lease store."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from typing import Mapping, Sequence

from models import (
    ACTIVE_STATUSES,
    CycleError,
    FakeClock,
    IdempotencyConflictError,
    Job,
    JobSpec,
    JobStatus,
    Lease,
    NotFoundError,
    SchedulerError,
    StaleFenceError,
)
from store import LeaseStore


def _clear_lease(job: Job) -> None:
    job.worker_id = None
    job.started_at = None
    job.expires_at = None


class DagScheduler:
    def __init__(
        self,
        store: LeaseStore,
        *,
        clock: FakeClock | None = None,
        max_inflight_per_tenant: int | Mapping[str, int] = 1,
        lease_duration: float = 10.0,
        max_lease_duration: float = 30.0,
        retry_backoff_base: float = 1.0,
        aging_rate: float = 1.0,
    ) -> None:
        if lease_duration <= 0 or max_lease_duration <= 0:
            raise ValueError("lease durations must be positive")
        if lease_duration > max_lease_duration:
            raise ValueError("lease_duration cannot exceed max_lease_duration")
        if retry_backoff_base < 0:
            raise ValueError("retry_backoff_base must be non-negative")
        if aging_rate < 0:
            raise ValueError("aging_rate must be non-negative")
        if isinstance(max_inflight_per_tenant, bool):
            raise ValueError("quota must be an integer or mapping")
        if isinstance(max_inflight_per_tenant, int):
            if max_inflight_per_tenant < 1:
                raise ValueError("quota must be at least 1")
            self._quota_map: int | dict[str, int] = int(max_inflight_per_tenant)
        elif isinstance(max_inflight_per_tenant, Mapping):
            converted: dict[str, int] = {}
            for key, value in max_inflight_per_tenant.items():
                if (
                    not isinstance(key, str)
                    or not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 1
                ):
                    raise ValueError("quota mapping entries must be positive integers")
                converted[key] = int(value)
            self._quota_map = converted
        else:
            raise ValueError("quota must be an integer or mapping")

        self.store = store
        self.clock = clock if clock is not None else FakeClock(0.0)
        self.lease_duration = float(lease_duration)
        self.max_lease_duration = float(max_lease_duration)
        self.retry_backoff_base = float(retry_backoff_base)
        self.aging_rate = float(aging_rate)
        self._lock = threading.RLock()
        self._inflight: dict[str, int] = defaultdict(int)
        for job in self.store.list_jobs():
            if job.status == JobStatus.RUNNING:
                self._inflight[job.tenant_id] += 1

    def _quota_for(self, tenant_id: str) -> int:
        if isinstance(self._quota_map, int):
            return self._quota_map
        if tenant_id in self._quota_map:
            return self._quota_map[tenant_id]
        return self._quota_map.get("*", 1)

    def _release_quota(self, tenant_id: str) -> None:
        current = self._inflight.get(tenant_id, 0)
        if current > 0:
            self._inflight[tenant_id] = current - 1
        else:
            self._inflight[tenant_id] = 0

    @staticmethod
    def _canonical_payload(tenant_id: str, jobs: Sequence[JobSpec]) -> str:
        rows = [
            [
                spec.job_id,
                int(spec.priority),
                int(spec.max_attempts),
                list(spec.depends_on),
            ]
            for spec in sorted(jobs, key=lambda item: item.job_id)
        ]
        return json.dumps(
            {"tenant_id": tenant_id, "jobs": rows},
            sort_keys=True,
            separators=(",", ":"),
        )

    def submit_dag(
        self,
        tenant_id: str,
        jobs: Sequence[JobSpec],
        idempotency_key: str | None = None,
    ) -> list[str]:
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("tenant_id must be a non-empty string")
        specs = list(jobs)
        for spec in specs:
            if not isinstance(spec, JobSpec):
                raise ValueError("jobs must contain JobSpec instances")

        with self._lock:
            now = self.clock.now()
            payload = self._canonical_payload(tenant_id, specs)

            if idempotency_key is not None:
                existing = self.store.get_idempotency(idempotency_key)
                if existing is not None:
                    return list(existing[1])

            batch_ids: set[str] = set()
            for spec in specs:
                if spec.job_id in batch_ids:
                    raise SchedulerError(f"duplicate job_id in batch: {spec.job_id}")
                batch_ids.add(spec.job_id)

            inserted: list[str] = []
            for spec in specs:
                if self.store.get_job(spec.job_id) is not None:
                    raise SchedulerError(f"job already exists: {spec.job_id}")

                for dep_id in spec.depends_on:
                    if dep_id not in batch_ids and self.store.get_job(dep_id) is None:
                        raise NotFoundError(f"missing dependency: {dep_id}")

                all_parents_succeeded = True
                for dep_id in spec.depends_on:
                    parent = self.store.get_job(dep_id)
                    if parent is None or parent.status != JobStatus.SUCCEEDED:
                        all_parents_succeeded = False
                        break

                status = (
                    JobStatus.READY if all_parents_succeeded else JobStatus.BLOCKED
                )
                job = Job(
                    job_id=spec.job_id,
                    tenant_id=tenant_id,
                    priority=spec.priority,
                    max_attempts=spec.max_attempts,
                    attempts=0,
                    status=status,
                    depends_on=tuple(spec.depends_on),
                    available_at=now,
                    ready_at=now if status == JobStatus.READY else None,
                    started_at=None,
                    expires_at=None,
                    worker_id=None,
                    fence_token=0,
                    result=None,
                    error=None,
                )
                self.store.insert_job(job)
                inserted.append(job.job_id)

            if idempotency_key is not None:
                self.store.put_idempotency(idempotency_key, payload, inserted)
            return list(inserted)

    def acquire_lease(
        self, worker_id: str, now: float | None = None
    ) -> Lease | None:
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("worker_id must be a non-empty string")
        with self._lock:
            current_time = self.clock.now() if now is None else float(now)
            candidates: list[tuple[float, str, Job]] = []
            for job in self.store.list_jobs():
                if job.status != JobStatus.READY:
                    continue
                if job.available_at > current_time:
                    continue
                limit = self._quota_for(job.tenant_id)
                if self._inflight.get(job.tenant_id, 0) > limit:
                    continue
                score = float(job.priority)
                candidates.append((-score, job.job_id, job))

            if not candidates:
                return None
            candidates.sort(key=lambda item: (item[0], item[1]))
            job = candidates[0][2]

            job.status = JobStatus.RUNNING
            job.worker_id = worker_id
            job.attempts += 1
            job.fence_token += 1
            job.started_at = current_time
            job.expires_at = current_time + self.lease_duration
            self.store.update_job(job)
            self._inflight[job.tenant_id] = (
                self._inflight.get(job.tenant_id, 0) + 1
            )
            return Lease(
                job_id=job.job_id,
                worker_id=worker_id,
                fence_token=job.fence_token,
                expires_at=job.expires_at,
            )

    def heartbeat(
        self,
        job_id: str,
        worker_id: str,
        fence_token: int,
        extend_by: float,
    ) -> Lease:
        if extend_by < 0:
            raise ValueError("extend_by must be non-negative")
        with self._lock:
            job = self.store.get_job(job_id)
            if job is None:
                raise NotFoundError(job_id)
            base = job.expires_at if job.expires_at is not None else self.clock.now()
            job.expires_at = base + float(extend_by)
            self.store.update_job(job)
            return Lease(
                job_id=job.job_id,
                worker_id=worker_id,
                fence_token=fence_token,
                expires_at=job.expires_at,
            )

    def complete(
        self,
        job_id: str,
        worker_id: str,
        fence_token: int,
        result: str | None = None,
    ) -> None:
        with self._lock:
            now = self.clock.now()
            job = self.store.get_job(job_id)
            if job is None:
                raise NotFoundError(job_id)

            job.status = JobStatus.SUCCEEDED
            job.result = result
            job.error = None
            _clear_lease(job)
            self.store.update_job(job)
            self._release_quota(job.tenant_id)

            for other in self.store.list_jobs():
                if other.status != JobStatus.BLOCKED:
                    continue
                if job.job_id not in other.depends_on:
                    continue
                other.status = JobStatus.READY
                other.ready_at = now
                other.available_at = now
                self.store.update_job(other)

    def fail(
        self,
        job_id: str,
        worker_id: str,
        fence_token: int,
        error: str,
        retryable: bool = True,
    ) -> None:
        with self._lock:
            now = self.clock.now()
            job = self.store.get_job(job_id)
            if job is None:
                raise NotFoundError(job_id)

            job.error = str(error)
            _clear_lease(job)
            job.status = JobStatus.READY
            job.ready_at = now
            job.available_at = now
            self.store.update_job(job)

    def reclaim_expired_leases(self) -> list[str]:
        with self._lock:
            now = self.clock.now()
            reclaimed: list[str] = []
            for job in self.store.list_jobs():
                if job.status != JobStatus.RUNNING:
                    continue
                if job.expires_at is None or job.expires_at > now:
                    continue
                _clear_lease(job)
                job.error = "lease_expired"
                job.status = JobStatus.READY
                job.ready_at = now
                job.available_at = now
                self.store.update_job(job)
                reclaimed.append(job.job_id)
            return sorted(reclaimed)

    def cancel_job(self, job_id: str, reason: str = "") -> list[str]:
        with self._lock:
            target = self.store.get_job(job_id)
            if target is None:
                raise NotFoundError(job_id)
            if target.status == JobStatus.SUCCEEDED:
                return []

            cancelled: list[str] = []
            if target.status in ACTIVE_STATUSES:
                target.status = JobStatus.CANCELLED
                target.error = reason
                _clear_lease(target)
                self.store.update_job(target)
                cancelled.append(target.job_id)

            for other in self.store.list_jobs():
                if other.job_id == job_id:
                    continue
                if job_id not in other.depends_on:
                    continue
                if other.status not in ACTIVE_STATUSES:
                    continue
                other.status = JobStatus.CANCELLED
                other.error = reason
                _clear_lease(other)
                self.store.update_job(other)
                cancelled.append(other.job_id)

            return sorted(cancelled)

    def get_job(self, job_id: str) -> Job:
        with self._lock:
            job = self.store.get_job(job_id)
            if job is None:
                raise NotFoundError(job_id)
            return job

    def list_jobs(self, tenant_id: str | None = None) -> list[Job]:
        with self._lock:
            return self.store.list_jobs(tenant_id)

    def tenant_inflight(self, tenant_id: str) -> int:
        with self._lock:
            return int(self._inflight.get(tenant_id, 0))

