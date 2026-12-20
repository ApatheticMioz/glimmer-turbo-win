# Task 1 — Multi-tenant DAG Scheduler with Leases, Fencing, Quotas, and Atomic Idempotency

Implement (or repair) the scheduler in this directory. Use **Python 3.12 standard library only**
(`sqlite3`, `threading`, `dataclasses`, `enum`, `json`, `hashlib`, etc.).

Files:

- `models.py`: exceptions, enums, value objects, `FakeClock`.
- `store.py`: `LeaseStore` (SQLite).
- `scheduler.py`: `DagScheduler`.
- `test_basic.py`: happy-path smoke tests (already passing).

All public classes and method signatures listed below are part of the contract. Extra internal
methods/fields are allowed.

## 1. Exceptions

All inherit from `SchedulerError` unless stated:

```python
class SchedulerError(Exception): ...
class CycleError(SchedulerError): ...
class IdempotencyConflictError(SchedulerError): ...
class StaleFenceError(SchedulerError): ...
class NotFoundError(SchedulerError): ...
```

Invalid arguments (for example negative `extend_by` or invalid job specs) raise `ValueError`.

## 2. Models (`models.py`)

```python
class JobStatus(Enum):
    BLOCKED = "BLOCKED"
    READY = "READY"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    DEAD = "DEAD"
    CANCELLED = "CANCELLED"

@dataclass(frozen=True)
class JobSpec:
    job_id: str
    priority: int = 0
    max_attempts: int = 3
    depends_on: tuple[str, ...] = ()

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
    def __init__(self, initial: float = 0.0) -> None: ...
    def now(self) -> float: ...
    def advance(self, delta: float) -> float: ...
```

- `JobSpec.depends_on` is normalized to a sorted tuple of distinct dependency IDs.
  `job_id` must be a non-empty string, `max_attempts >= 1`, and `priority` an integer.
- `FakeClock` is thread-safe and monotonic: `now()` returns the current injected time (float),
  `advance(delta)` adds `delta` (`delta >= 0`, else `ValueError`) and returns the new time.
  Never use `time.time()`, `time.monotonic()`, `datetime.now()`, or sleeps for scheduling logic.
- `Lease.fence_token` and `Job.fence_token` start at `0`; a successful `acquire_lease` increments
  the job's token by exactly 1. Tokens are strictly increasing per job across all retries.
- `Job.attempts` starts at `0`; a successful `acquire_lease` increments it by exactly 1.
- `Job.ready_at` is the clock time at which the job most recently entered/started being `READY`.
  It is set on initial ready submission, when a blocked job becomes unblocked, and when a retry is
  scheduled. It is unchanged while `RUNNING`/terminal. For an initially `BLOCKED` job it is `None`.
- `Job.started_at` / `Job.expires_at` / `Job.worker_id` describe the active lease while `RUNNING`.
  When a lease ends for any reason (`complete`, `fail`, reclaim, `cancel`), these three fields are
  cleared to `None`; `attempts` and `fence_token` are retained.
- `Job.available_at` is the earliest clock time at which a `READY` job may be leased.

## 3. `LeaseStore` (`store.py`)

```python
class LeaseStore:
    def __init__(self, db_path: str = ":memory:") -> None: ...
    def close(self) -> None: ...
```

- SQLite-backed persistent store for jobs and idempotency records. `":memory:"` is allowed; file
  paths must persist committed scheduler state across `LeaseStore.close()` and reopening a new
  `LeaseStore(same_path)` (then constructing a new `DagScheduler` on it).
- Must be safe to call from multiple threads sharing one `DagScheduler` instance.
- Schema details are internal. All scheduler state changes after construction must be durable in
  SQLite (autocommit or explicit commit) before the public scheduler method returns.

## 4. `DagScheduler` (`scheduler.py`)

```python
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
    ) -> None: ...
```

- `clock` defaults to `FakeClock(0.0)`.
- Require `0 < lease_duration <= max_lease_duration`, `retry_backoff_base >= 0`,
  `aging_rate >= 0`; otherwise `ValueError`.
- Quota resolution: if `max_inflight_per_tenant` is an `int`, that is the limit for every tenant.
  If it is a mapping, a tenant's limit is `mapping[tenant]` if present, else `mapping.get("*", 1)`.
  Every limit must be an integer `>= 1` (otherwise `ValueError`).
- All public methods are atomic and thread-safe (serialize mutations with a re-entrant lock or
  equivalent).
- Methods that do not take an explicit `now` read `self.clock.now()` exactly once at the start of
  the operation and use that value consistently.
- `acquire_lease(worker_id, now=None)` uses `now` if it is not `None`, else `self.clock.now()`.
  Passing an explicit `now` is equivalent to evaluating the selection at that time.

### 4.1 Time and lease rules

- On acquire at time `t`: `status = RUNNING`, `worker_id = worker_id`, `attempts += 1`,
  `fence_token += 1`, `started_at = t`, `expires_at = t + lease_duration`. Return
  `Lease(job_id, worker_id, fence_token, expires_at)`.
- A lease is active at time `t` iff `status == RUNNING` and `t < expires_at`. At
  `t >= expires_at` the lease is expired. An expired lease is reclaimed only by an explicit
  `reclaim_expired_leases()` call; until then the job remains `RUNNING` and occupies quota.
- Every lease-holder operation (`heartbeat`, `complete`, `fail`) first resolves the job (missing ->
  `NotFoundError`) and then requires: `status == RUNNING`, matching `worker_id`, matching
  `fence_token`, and `clock.now() < expires_at`. If any requirement fails, raise
  `StaleFenceError` and make **no** state change (including no quota change, no result/error
  change, no timestamp change).
- `heartbeat(job_id, worker_id, fence_token, extend_by) -> Lease`:
  - `extend_by < 0` -> `ValueError` (no mutation).
  - `new_expires = min(started_at + max_lease_duration, expires_at + extend_by)`.
  - Update `expires_at` (it may stay clamped or even equal the old value) and return the updated
    `Lease`.
- `complete(job_id, worker_id, fence_token, result=None) -> None`:
  - Set `status = SUCCEEDED`, `result = result`, `error = None`, clear active lease fields.
  - Release the job's tenant inflight count.
  - Atomically promote every dependent job that is currently `BLOCKED` and for which **all**
    dependencies are now `SUCCEEDED` to `READY`, with `ready_at = now` and `available_at = now`.
- `fail(job_id, worker_id, fence_token, error, retryable=True) -> None`:
  - Release the tenant inflight count and clear active lease fields.
  - Set `error = str(error)`.
  - If `retryable` is true **and** `attempts < max_attempts`: set `status = READY`,
    `available_at = now + retry_backoff_base * (2 ** (attempts - 1))`, `ready_at = now`.
  - Otherwise set `status = DEAD`.
  - Does not automatically cancel or promote dependents.
- `reclaim_expired_leases() -> list[str]`:
  - At `now = clock.now()`, consider every `RUNNING` job with `expires_at <= now`, in any order.
  - For each: release its tenant inflight count and clear active lease fields; set
    `error = "lease_expired"`.
  - If `attempts < max_attempts`: set `status = READY`,
    `available_at = now + retry_backoff_base * (2 ** (attempts - 1))`, `ready_at = now`.
  - Else: set `status = DEAD`.
  - Return the sorted list of job IDs that were reclaimed.
- `tenant_inflight(tenant_id) -> int`: number of jobs of that tenant currently in `RUNNING`
  status. This must equal the quota accounting at all times.
- Quota must never be exceeded: at every instant a tenant has at most its limit of `RUNNING`
  jobs, and every path that ends a `RUNNING` job (`complete`, `fail`, reclaim, `cancel_job`) must
  release exactly one quota slot. No leaks or double releases.

### 4.2 Leasing selection and aging fairness

`acquire_lease(worker_id, now=None) -> Lease | None`:

- Eligible jobs are `READY` jobs with `available_at <= now` whose tenant's current inflight count
  is strictly less than that tenant's quota. A job is only `READY` when all dependencies have
  succeeded (maintain this invariant).
- Among all eligible jobs across all tenants, choose the job maximizing

  ```text
  effective_priority = job.priority + max(0.0, now - job.ready_at) * aging_rate
  ```

  Ties are broken by `job_id` ascending (standard lexicographic string order). If none are
  eligible, return `None`.
- Selection and transition to `RUNNING` (including quota increment) must be atomic under
  concurrency: two concurrent callers must never receive leases for the same job and no scheduler
  call may observe quota exceeded.

### 4.3 DAG submission, cycles, and idempotency

`submit_dag(tenant_id: str, jobs: Sequence[JobSpec], idempotency_key: str | None = None) -> list[str]`

- `tenant_id` must be a non-empty string; `jobs` may be empty (returns `[]`).
- Duplicate `job_id` within the batch, or a `job_id` that already exists, raises `SchedulerError`
  (unless this call is an exact idempotent replay of the key). No partial state is kept.
- Initial status of an inserted job: `READY` iff every dependency is already `SUCCEEDED` in the
  store; otherwise `BLOCKED`. For a `READY` initial job: `ready_at = now`, `available_at = now`.
  For a `BLOCKED` job: `ready_at = None`, `available_at = now` (its real availability is set when
  it becomes ready).
- **Canonical payload** for idempotency is the UTF-8 JSON (sort keys, separators `(",", ":")`) of:

  ```json
  {
    "tenant_id": tenant_id,
    "jobs": [
      [job_id, priority, max_attempts, [sorted unique dependencies]]
    ]
  }
  ```

  with the `jobs` list sorted by `job_id` ascending (dependencies sorted ascending). Batch input
  order therefore does not change the canonical payload.
- If `idempotency_key` is `None`, no idempotency record is required.
- If `idempotency_key` is given and already stored:
  - Same canonical payload: return the exact job-ID list returned by the original successful
    submission (same order as that original call), without inserting or modifying anything.
  - Different canonical payload: raise `IdempotencyConflictError` without any mutation.
  - Idempotency keys are global across tenants; `tenant_id` is part of the payload.
- For a new key: validate and insert the key, all jobs, and all dependency edges atomically. If any
  error occurs, nothing is inserted or modified (zero jobs, no key record, no partial batch, no
  status changes).
- **Dependencies:** every `depends_on` entry must name either a job in this batch or an existing
  stored job. Otherwise raise `NotFoundError` and roll back the entire submission.
- **Cycles:** the full graph (existing jobs plus new batch, with all `depends_on` edges) must be
  acyclic. Any cycle — self-loop, 2-cycle, 3+-cycle, or a cycle involving jobs from an earlier
  batch — raises `CycleError` and rolls back the entire submission.
- Return job IDs in the input batch order for the first successful call.

### 4.4 Cancellation

`cancel_job(job_id: str, reason: str = "") -> list[str]`

- Missing `job_id` -> `NotFoundError`.
- If target is `SUCCEEDED`: return `[]` and change nothing (do not cancel dependents).
- Otherwise, atomically cancel the target (if it is non-terminal: `BLOCKED`, `READY`, or
  `RUNNING`) and **every transitive dependent** reachable through `depends_on` edges that is
  currently non-terminal. Traversal continues through all intermediate jobs regardless of their
  status; already terminal jobs (`SUCCEEDED`, `DEAD`, `CANCELLED`) are never mutated.
- Each newly cancelled job gets `status = CANCELLED`, `error = reason`, cleared active lease fields,
  and keeps `attempts`/`fence_token`.
- Any cancelled job that was `RUNNING` releases its tenant quota slot.
- Jobs that are not the target and do not transitively depend on the target are never modified
  (for example, the other parent of a diamond is untouched).
- Return the sorted list of job IDs newly transitioned to `CANCELLED` by this call.

### 4.5 Observation API

```python
def get_job(self, job_id: str) -> Job: ...           # missing -> NotFoundError
def list_jobs(self, tenant_id: str | None = None) -> list[Job]: ...  # sorted by job_id
```

`get_job`/`list_jobs` return fresh `Job` snapshots (mutating them must not affect scheduler state)
and are thread-safe.

## 5. Required invariants (summary)

1. Fencing: stale `fence_token`, wrong worker, or expired lease -> `StaleFenceError`, zero
   mutation, even after another worker re-acquired the job.
2. Atomic DAG submission/cycle rejection: cycle or missing dependency leaves store byte-for-byte
   unchanged logically (no jobs/key/edges).
3. Diamond readiness: a job becomes `READY` exactly once, only when all parents are `SUCCEEDED`;
   never leased to two workers simultaneously.
4. Quota and fairness: per-tenant `RUNNING` count never exceeds limit and never leaks on any exit
   path; selection maximizes the exact aging formula above.
5. Idempotency: same key + same canonical payload -> same IDs/no duplication; same key + different
   payload -> `IdempotencyConflictError`/no mutation.
6. Lease lifecycle: heartbeat expiry clamps to `started_at + max_lease_duration`; reclaim uses
   exact exponential backoff / `DEAD` at `attempts >= max_attempts`.
7. Cancellation: transitive dependents cancelled atomically, running cancelled jobs release quota,
   unrelated jobs untouched, successful targets are no-ops.
