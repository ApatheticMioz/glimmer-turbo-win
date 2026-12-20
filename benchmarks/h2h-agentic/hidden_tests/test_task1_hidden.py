"""Hidden adversarial grading suite for Task 1 (DAG scheduler with leases)."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path


def _resolve_task1_dir() -> Path:
    candidates: list[Path] = []
    for env_name in ("CANDIDATE_DIR", "TASK1_DIR"):
        value = os.environ.get(env_name)
        if not value:
            continue
        p = Path(value).expanduser().resolve()
        if p.name == "task1_scheduler" and p.is_dir():
            candidates.append(p)
        candidates.extend([p / "task1_scheduler", p])
    here = Path(__file__).resolve()
    candidates.extend(
        [
            Path.cwd() / "task1_scheduler",
            here.parent.parent / "starter" / "task1_scheduler",
        ]
    )
    for p in candidates:
        if (p / "models.py").is_file() and (p / "scheduler.py").is_file():
            return p
    raise RuntimeError(
        "Cannot locate Task 1 candidate directory. Set CANDIDATE_DIR or pass PYTHONPATH."
    )


_TASK1_DIR = _resolve_task1_dir()
if str(_TASK1_DIR) not in sys.path:
    sys.path.insert(0, str(_TASK1_DIR))

from models import (  # noqa: E402
    CycleError,
    FakeClock,
    IdempotencyConflictError,
    JobSpec,
    JobStatus,
    NotFoundError,
    SchedulerError,
    StaleFenceError,
)
from scheduler import DagScheduler  # noqa: E402
from store import LeaseStore  # noqa: E402


def _job_tuple(job):
    return (
        job.job_id,
        job.tenant_id,
        job.priority,
        job.max_attempts,
        job.attempts,
        job.status,
        job.depends_on,
        job.available_at,
        job.ready_at,
        job.started_at,
        job.expires_at,
        job.worker_id,
        job.fence_token,
        job.result,
        job.error,
    )


class Task1HiddenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(0.0)

    def make_scheduler(self, **kwargs) -> DagScheduler:
        store = kwargs.pop("store", None)
        if store is None:
            store = LeaseStore(":memory:")
            self.addCleanup(store.close)
        defaults = dict(
            clock=self.clock,
            max_inflight_per_tenant=10,
            lease_duration=10.0,
            max_lease_duration=30.0,
            retry_backoff_base=1.0,
            aging_rate=1.0,
        )
        if (
            "lease_duration" in kwargs
            and "max_lease_duration" not in kwargs
            and kwargs["lease_duration"] > defaults["max_lease_duration"]
        ):
            defaults["max_lease_duration"] = kwargs["lease_duration"]
        defaults.update(kwargs)
        return DagScheduler(store, **defaults)

    # ---------------------------------------------------------------- fencing

    def test_fake_clock_is_monotonic_and_used_for_scheduling(self) -> None:
        clock = FakeClock(5.0)
        self.assertEqual(clock.now(), 5.0)
        self.assertEqual(clock.advance(2.5), 7.5)
        with self.assertRaises(ValueError):
            clock.advance(-0.1)
        self.assertEqual(clock.now(), 7.5)

        self.clock = clock
        sched = self.make_scheduler(lease_duration=10.0, max_lease_duration=40.0)
        sched.submit_dag("t", [JobSpec("j")])
        job = sched.get_job("j")
        self.assertAlmostEqual(job.available_at, 7.5)
        self.assertAlmostEqual(job.ready_at, 7.5)
        lease = sched.acquire_lease("w")
        self.assertAlmostEqual(lease.expires_at, 17.5)
        clock.advance(1.0)
        renewed = sched.heartbeat("j", "w", lease.fence_token, 2.0)
        self.assertAlmostEqual(renewed.expires_at, 19.5)
        sched.complete("j", "w", lease.fence_token, result="ok")
        self.assertEqual(sched.get_job("j").status, JobStatus.SUCCEEDED)

    def test_fencing_rejects_wrong_worker_for_all_lease_operations(self) -> None:
        sched = self.make_scheduler()
        sched.submit_dag("t", [JobSpec("j", max_attempts=3)])
        lease = sched.acquire_lease("w1")
        self.assertIsNotNone(lease)
        self.assertEqual(lease.fence_token, 1)
        before = _job_tuple(sched.get_job("j"))

        with self.assertRaises(StaleFenceError):
            sched.heartbeat("j", "w2", lease.fence_token, 5.0)
        self.assertEqual(_job_tuple(sched.get_job("j")), before)
        with self.assertRaises(StaleFenceError):
            sched.complete("j", "w2", lease.fence_token, result="stolen")
        self.assertEqual(_job_tuple(sched.get_job("j")), before)
        with self.assertRaises(StaleFenceError):
            sched.fail("j", "w2", lease.fence_token, "stolen failure")
        self.assertEqual(_job_tuple(sched.get_job("j")), before)
        self.assertEqual(sched.tenant_inflight("t"), 1)

    def test_fencing_rejects_wrong_token_without_mutation(self) -> None:
        sched = self.make_scheduler()
        sched.submit_dag("t", [JobSpec("j", max_attempts=3)])
        lease = sched.acquire_lease("w1")
        before = _job_tuple(sched.get_job("j"))

        for bad_token in (0, lease.fence_token + 1, -1):
            with self.subTest(token=bad_token):
                with self.assertRaises(StaleFenceError):
                    sched.heartbeat("j", "w1", bad_token, 5.0)
                self.assertEqual(_job_tuple(sched.get_job("j")), before)
                with self.assertRaises(StaleFenceError):
                    sched.complete("j", "w1", bad_token, result="x")
                self.assertEqual(_job_tuple(sched.get_job("j")), before)
                with self.assertRaises(StaleFenceError):
                    sched.fail("j", "w1", bad_token, "x")
                self.assertEqual(_job_tuple(sched.get_job("j")), before)
        self.assertEqual(sched.tenant_inflight("t"), 1)

    def test_fencing_rejects_operations_after_lease_expiry_before_reclaim(self) -> None:
        sched = self.make_scheduler(lease_duration=5.0, max_lease_duration=20.0)
        sched.submit_dag("t", [JobSpec("j", max_attempts=3)])
        lease = sched.acquire_lease("w1", now=0.0)
        self.clock.advance(5.0)
        before = _job_tuple(sched.get_job("j"))

        with self.assertRaises(StaleFenceError):
            sched.heartbeat("j", "w1", lease.fence_token, 1.0)
        self.assertEqual(_job_tuple(sched.get_job("j")), before)
        with self.assertRaises(StaleFenceError):
            sched.complete("j", "w1", lease.fence_token, result="late")
        self.assertEqual(_job_tuple(sched.get_job("j")), before)
        with self.assertRaises(StaleFenceError):
            sched.fail("j", "w1", lease.fence_token, "late")
        self.assertEqual(_job_tuple(sched.get_job("j")), before)
        self.assertEqual(sched.get_job("j").status, JobStatus.RUNNING)
        self.assertEqual(sched.tenant_inflight("t"), 1)
        self.assertEqual(sched.reclaim_expired_leases(), ["j"])
        self.assertEqual(sched.get_job("j").status, JobStatus.READY)
        self.assertEqual(sched.tenant_inflight("t"), 0)

    def test_fencing_rejects_stale_worker_after_expiry_reclaim_and_reacquire(self) -> None:
        self.clock = FakeClock(0.0)
        sched = self.make_scheduler(
            max_inflight_per_tenant=1,
            lease_duration=5.0,
            max_lease_duration=20.0,
            retry_backoff_base=1.0,
        )
        sched.submit_dag("t", [JobSpec("j", max_attempts=3)])
        lease1 = sched.acquire_lease("w1", now=0.0)
        self.clock.advance(5.0)
        self.assertEqual(sched.reclaim_expired_leases(), ["j"])
        job = sched.get_job("j")
        self.assertEqual(job.status, JobStatus.READY)
        self.assertAlmostEqual(job.available_at, 6.0)
        self.assertAlmostEqual(job.ready_at, 5.0)
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.assertIsNone(sched.acquire_lease("w2", now=5.5))
        self.clock.advance(1.0)
        lease2 = sched.acquire_lease("w2", now=6.0)
        self.assertIsNotNone(lease2)
        self.assertEqual(lease2.fence_token, lease1.fence_token + 1)
        self.assertAlmostEqual(lease2.expires_at, 11.0)
        before = _job_tuple(sched.get_job("j"))

        for action in (
            lambda: sched.heartbeat("j", "w1", lease1.fence_token, 3.0),
            lambda: sched.complete("j", "w1", lease1.fence_token, result="old"),
            lambda: sched.fail("j", "w1", lease1.fence_token, "old"),
        ):
            with self.assertRaises(StaleFenceError):
                action()
            self.assertEqual(_job_tuple(sched.get_job("j")), before)
        self.assertEqual(sched.tenant_inflight("t"), 1)
        sched.complete("j", "w2", lease2.fence_token, result="new")
        self.assertEqual(sched.get_job("j").result, "new")

    def test_fence_tokens_strictly_increase_across_retries(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=1,
            lease_duration=1.0,
            max_lease_duration=10.0,
            retry_backoff_base=1.0,
        )
        sched.submit_dag("t", [JobSpec("j", max_attempts=5)])
        tokens = []
        for _ in range(3):
            lease = sched.acquire_lease("w")
            self.assertIsNotNone(lease)
            tokens.append(lease.fence_token)
            self.clock.advance(1.0)
            self.assertEqual(sched.reclaim_expired_leases(), ["j"])
            self.clock.advance(1.0 + 2.0)  # skip any increasing backoff
        self.assertEqual(tokens, sorted(set(tokens)))
        self.assertEqual(tokens, [1, 2, 3])

    # ------------------------------------------------------------ lease limits

    def test_heartbeat_clamps_to_max_lease_duration(self) -> None:
        sched = self.make_scheduler(lease_duration=10.0, max_lease_duration=25.0)
        sched.submit_dag("t", [JobSpec("j")])
        lease = sched.acquire_lease("w1", now=0.0)
        self.assertAlmostEqual(lease.expires_at, 10.0)
        self.clock.advance(2.0)
        renewed = sched.heartbeat("j", "w1", lease.fence_token, 4.0)
        self.assertAlmostEqual(renewed.expires_at, 14.0)
        self.clock.advance(1.0)
        clamped = sched.heartbeat("j", "w1", lease.fence_token, 1000.0)
        self.assertAlmostEqual(clamped.expires_at, 25.0)
        still = sched.heartbeat("j", "w1", lease.fence_token, 5.0)
        self.assertAlmostEqual(still.expires_at, 25.0)
        self.assertEqual(sched.get_job("j").started_at, 0.0)
        self.assertEqual(sched.get_job("j").expires_at, 25.0)
        sched.complete("j", "w1", lease.fence_token, result="ok")

    def test_heartbeat_negative_extension_rejected_without_mutation(self) -> None:
        sched = self.make_scheduler()
        sched.submit_dag("t", [JobSpec("j")])
        lease = sched.acquire_lease("w1")
        before = _job_tuple(sched.get_job("j"))
        with self.assertRaises(ValueError):
            sched.heartbeat("j", "w1", lease.fence_token, -1.0)
        self.assertEqual(_job_tuple(sched.get_job("j")), before)

    def test_reclaim_backoff_available_at_and_dead_at_max_attempts(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=1,
            lease_duration=5.0,
            max_lease_duration=30.0,
            retry_backoff_base=2.0,
        )
        sched.submit_dag("t", [JobSpec("j", max_attempts=3)])

        lease1 = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(sched.get_job("j").attempts, 1)
        self.clock.advance(4.0)
        self.assertEqual(sched.reclaim_expired_leases(), [])
        self.clock.advance(1.0)  # now == 5, lease expired at 5
        self.assertEqual(sched.reclaim_expired_leases(), ["j"])
        job = sched.get_job("j")
        self.assertEqual(job.status, JobStatus.READY)
        self.assertEqual(job.attempts, 1)
        self.assertAlmostEqual(job.available_at, 5.0 + 2.0 * (2 ** 0))
        self.assertAlmostEqual(job.ready_at, 5.0)
        self.assertEqual(job.error, "lease_expired")
        self.assertIsNone(job.worker_id)
        self.assertIsNone(job.expires_at)
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.clock.advance(1.0)  # now == 6 < 7
        self.assertIsNone(sched.acquire_lease("w1"))
        self.clock.advance(1.0)  # now == 7
        lease2 = sched.acquire_lease("w1", now=7.0)
        self.assertIsNotNone(lease2)
        self.assertEqual(sched.get_job("j").attempts, 2)
        self.assertAlmostEqual(lease2.expires_at, 12.0)
        self.clock.advance(5.0)  # now == 12
        self.assertEqual(sched.reclaim_expired_leases(), ["j"])
        job = sched.get_job("j")
        self.assertEqual(job.status, JobStatus.READY)
        self.assertAlmostEqual(job.available_at, 12.0 + 2.0 * (2 ** 1))
        self.assertAlmostEqual(job.ready_at, 12.0)
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.clock.advance(3.0)  # now == 15 < 16
        self.assertIsNone(sched.acquire_lease("w1", now=15.0))
        self.clock.advance(1.0)  # now == 16 exactly
        lease3 = sched.acquire_lease("w1", now=16.0)
        self.assertIsNotNone(lease3)
        self.assertEqual(sched.get_job("j").attempts, 3)
        self.clock.advance(5.0)  # now == 21
        self.assertEqual(sched.reclaim_expired_leases(), ["j"])
        job = sched.get_job("j")
        self.assertEqual(job.status, JobStatus.DEAD)
        self.assertEqual(job.attempts, 3)
        self.assertEqual(job.error, "lease_expired")
        self.assertIsNone(job.worker_id)
        self.assertIsNone(job.expires_at)
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.assertIsNone(sched.acquire_lease("w1"))
        self.assertEqual(lease1.fence_token, 1)

    def test_fail_retry_backoff_and_dead(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=1,
            lease_duration=10.0,
            max_lease_duration=30.0,
            retry_backoff_base=3.0,
        )
        sched.submit_dag(
            "t",
            [
                JobSpec("retry", max_attempts=2),
                JobSpec("fatal", max_attempts=5),
            ],
        )
        lease1 = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(lease1.job_id, "fatal")  # tie break: fatal < retry
        sched.complete("fatal", "w1", lease1.fence_token, result="done")

        lease_r1 = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(lease_r1.job_id, "retry")
        self.clock.advance(1.0)
        sched.fail("retry", "w1", lease_r1.fence_token, "boom", retryable=True)
        job = sched.get_job("retry")
        self.assertEqual(job.status, JobStatus.READY)
        self.assertEqual(job.error, "boom")
        self.assertEqual(job.attempts, 1)
        self.assertAlmostEqual(job.available_at, 1.0 + 3.0 * (2 ** 0))
        self.assertAlmostEqual(job.ready_at, 1.0)
        self.assertIsNone(job.worker_id)
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.clock.advance(1.0)  # now 2 < 4
        self.assertIsNone(sched.acquire_lease("w1", now=2.0))
        self.clock.advance(1.0)  # now 3 < 4
        self.assertIsNone(sched.acquire_lease("w1", now=3.0))
        self.clock.advance(1.0)  # now 4
        lease_r2 = sched.acquire_lease("w1", now=4.0)
        self.assertIsNotNone(lease_r2)
        self.assertEqual(lease_r2.fence_token, lease_r1.fence_token + 1)
        sched.fail("retry", "w1", lease_r2.fence_token, "boom2", retryable=True)
        job = sched.get_job("retry")
        self.assertEqual(job.status, JobStatus.DEAD)
        self.assertEqual(job.attempts, 2)
        self.assertEqual(job.error, "boom2")
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.assertIsNone(sched.acquire_lease("w1"))

        # non-retryable goes straight to DEAD and releases quota
        sched.submit_dag("t", [JobSpec("fatal2")])
        lease_f = sched.acquire_lease("w1", now=4.0)
        self.assertIsNotNone(lease_f)
        self.assertEqual(lease_f.job_id, "fatal2")
        sched.fail("fatal2", "w1", lease_f.fence_token, "fatal", retryable=False)
        self.assertEqual(sched.get_job("fatal2").status, JobStatus.DEAD)
        self.assertEqual(sched.get_job("fatal2").error, "fatal")
        self.assertEqual(sched.tenant_inflight("t"), 0)

    # ------------------------------------------------------------ quotas/aging

    def test_quota_never_exceeds_limit_single_thread(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=2,
            lease_duration=100.0,
            aging_rate=0.0,
        )
        sched.submit_dag("t", [JobSpec("a"), JobSpec("b"), JobSpec("c")])
        l1 = sched.acquire_lease("w1")
        l2 = sched.acquire_lease("w2")
        self.assertIsNotNone(l1)
        self.assertIsNotNone(l2)
        self.assertIsNone(sched.acquire_lease("w3"))
        self.assertEqual(sched.tenant_inflight("t"), 2)
        running = [
            j for j in sched.list_jobs() if j.status == JobStatus.RUNNING
        ]
        self.assertEqual(len(running), 2)
        sched.complete(l1.job_id, "w1", l1.fence_token, result="ok")
        self.assertEqual(sched.tenant_inflight("t"), 1)
        l3 = sched.acquire_lease("w3")
        self.assertIsNotNone(l3)
        self.assertIsNone(sched.acquire_lease("w4"))
        self.assertEqual(sched.tenant_inflight("t"), 2)

    def test_quota_releases_on_complete_fail_cancel_and_reclaim(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=2,
            lease_duration=10.0,
            max_lease_duration=30.0,
            retry_backoff_base=1.0,
            aging_rate=0.0,
        )
        ids = ["A", "B", "C", "D", "E", "F"]
        sched.submit_dag("t", [JobSpec(j, max_attempts=2) for j in ids])

        lease_a = sched.acquire_lease("w1", now=0.0)
        lease_b = sched.acquire_lease("w2", now=0.0)
        self.assertEqual((lease_a.job_id, lease_b.job_id), ("A", "B"))
        self.assertEqual(sched.tenant_inflight("t"), 2)

        # complete path releases quota
        sched.complete("A", "w1", lease_a.fence_token, result="ok")
        self.assertEqual(sched.tenant_inflight("t"), 1)
        lease_c = sched.acquire_lease("w3", now=0.0)
        self.assertEqual(lease_c.job_id, "C")
        self.assertEqual(sched.tenant_inflight("t"), 2)

        # fail path releases quota (B becomes ready later at t=1)
        sched.fail("B", "w2", lease_b.fence_token, "boom", retryable=True)
        self.assertEqual(sched.tenant_inflight("t"), 1)
        self.assertEqual(sched.get_job("B").status, JobStatus.READY)
        lease_d = sched.acquire_lease("w4", now=0.0)
        self.assertIsNotNone(lease_d)
        self.assertEqual(lease_d.job_id, "D")
        self.assertEqual(sched.tenant_inflight("t"), 2)

        # cancel path releases quota for a running job
        cancelled = sched.cancel_job("C", "stop")
        self.assertEqual(cancelled, ["C"])
        self.assertEqual(sched.tenant_inflight("t"), 1)
        lease_e = sched.acquire_lease("w5", now=0.0)
        self.assertIsNotNone(lease_e)
        self.assertEqual(lease_e.job_id, "E")
        self.assertEqual(sched.tenant_inflight("t"), 2)

        # reclaim path releases quota for every expired job
        self.clock.advance(10.0)
        reclaimed = sched.reclaim_expired_leases()
        self.assertEqual(reclaimed, ["D", "E"])
        self.assertEqual(sched.tenant_inflight("t"), 0)
        self.assertEqual(
            len([j for j in sched.list_jobs() if j.status == JobStatus.RUNNING]),
            0,
        )
        self.clock.advance(1.0)  # now 11, all retries eligible
        lease1 = sched.acquire_lease("w6", now=11.0)
        lease2 = sched.acquire_lease("w7", now=11.0)
        self.assertIsNotNone(lease1)
        self.assertIsNotNone(lease2)
        self.assertIsNone(sched.acquire_lease("w8", now=11.0))
        self.assertEqual(sched.tenant_inflight("t"), 2)

    def test_tenant_quota_eligibility_and_priority_tiebreak(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant={"t1": 1, "t2": 1},
            lease_duration=100.0,
            aging_rate=0.0,
        )
        sched.submit_dag(
            "t1",
            [JobSpec("t1-low", priority=1), JobSpec("t1-high", priority=5)],
        )
        sched.submit_dag("t2", [JobSpec("t2-mid", priority=3)])
        l1 = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(l1.job_id, "t1-high")
        l2 = sched.acquire_lease("w2", now=0.0)
        self.assertEqual(l2.job_id, "t2-mid")
        self.assertIsNone(sched.acquire_lease("w3", now=0.0))
        self.assertEqual(sched.tenant_inflight("t1"), 1)
        self.assertEqual(sched.tenant_inflight("t2"), 1)

    def test_aging_formula_prevents_starvation(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=1,
            lease_duration=100.0,
            max_lease_duration=200.0,
            aging_rate=10.0,
        )
        # Both ready at t=0. A has higher priority, L waits.
        sched.submit_dag(
            "t",
            [
                JobSpec("A", priority=100),
                JobSpec("L", priority=0),
            ],
        )
        lease_a = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(lease_a.job_id, "A")
        self.clock.advance(12.0)
        sched.complete("A", "w1", lease_a.fence_token, result="ok")

        # H2 is submitted now (eff = 100 + 0); L has aged: 0 + 12*10 = 120.
        sched.submit_dag("t", [JobSpec("H2", priority=100)])
        self.assertAlmostEqual(sched.get_job("L").ready_at, 0.0)
        self.assertAlmostEqual(sched.get_job("H2").ready_at, 12.0)
        lease_next = sched.acquire_lease("w2", now=12.0)
        self.assertIsNotNone(lease_next)
        self.assertEqual(lease_next.job_id, "L")

    def test_effective_priority_exact_formula_and_job_id_tiebreak(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=2,
            lease_duration=100.0,
            aging_rate=2.0,
        )
        # At t=0 both jobs are ready; ready_at is 0 for both.
        sched.submit_dag(
            "t",
            [JobSpec("high", priority=3), JobSpec("medium", priority=1)],
        )
        l1 = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(l1.job_id, "high")
        # Submit two jobs later: old medium aged 0 + 10*2 = 20 > 5.
        self.clock.advance(10.0)
        sched.submit_dag("t", [JobSpec("new", priority=5)])
        l2 = sched.acquire_lease("w2", now=10.0)
        self.assertEqual(l2.job_id, "medium")

    # ------------------------------------------------------------- DAG atomicity

    def test_submit_missing_dependency_is_atomic(self) -> None:
        sched = self.make_scheduler()
        sched.submit_dag("t", [JobSpec("seed")])
        before = [_job_tuple(j) for j in sched.list_jobs()]

        with self.assertRaises(NotFoundError):
            sched.submit_dag(
                "t",
                [
                    JobSpec("partial-1"),
                    JobSpec("partial-2", depends_on=("does-not-exist",)),
                    JobSpec("partial-3"),
                ],
                idempotency_key="bad-key",
            )
        self.assertEqual([_job_tuple(j) for j in sched.list_jobs()], before)
        # key must not have been consumed by the failed submission
        ids = sched.submit_dag(
            "t",
            [JobSpec("valid-new")],
            idempotency_key="bad-key",
        )
        self.assertEqual(ids, ["valid-new"])
        self.assertIsNotNone(sched.get_job("valid-new"))

    def test_submit_cycles_rejected_atomically(self) -> None:
        cases = {
            "self_loop": [JobSpec("a", depends_on=("a",))],
            "two_cycle": [
                JobSpec("a", depends_on=("b",)),
                JobSpec("b", depends_on=("a",)),
            ],
            "three_cycle": [
                JobSpec("a", depends_on=("c",)),
                JobSpec("b", depends_on=("a",)),
                JobSpec("c", depends_on=("b",)),
            ],
            "cycle_with_acyclic_batch_member": [
                JobSpec("x"),
                JobSpec("y", depends_on=("x", "z")),
                JobSpec("z", depends_on=("y",)),
            ],
        }
        for name, batch in cases.items():
            with self.subTest(case=name):
                store = LeaseStore(":memory:")
                self.addCleanup(store.close)
                sched = self.make_scheduler(store=store)
                sched.submit_dag("t", [JobSpec("root")])
                sched.submit_dag("t", [JobSpec("other", depends_on=("root",))])
                before = [_job_tuple(j) for j in sched.list_jobs()]
                key = f"cycle-{name}"
                with self.assertRaises(CycleError):
                    sched.submit_dag(
                        "t",
                        batch,
                        idempotency_key=key,
                    )
                self.assertEqual(
                    [_job_tuple(j) for j in sched.list_jobs()], before
                )
                # key not consumed; valid submission with same key works.
                ids = sched.submit_dag(
                    "t",
                    [JobSpec("fresh", depends_on=("root",))],
                    idempotency_key=key,
                )
                self.assertEqual(ids, ["fresh"])

    def test_submit_batch_applies_dependencies_in_any_order(self) -> None:
        sched = self.make_scheduler()
        ids = sched.submit_dag(
            "t",
            [
                JobSpec("child", depends_on=("parent",)),
                JobSpec("parent"),
            ],
        )
        self.assertEqual(ids, ["child", "parent"])
        self.assertEqual(sched.get_job("child").status, JobStatus.BLOCKED)
        self.assertEqual(sched.get_job("parent").status, JobStatus.READY)
        lease = sched.acquire_lease("w1")
        self.assertEqual(lease.job_id, "parent")
        sched.complete("parent", "w1", lease.fence_token, result="ok")
        self.assertEqual(sched.get_job("child").status, JobStatus.READY)

    # --------------------------------------------------------------- idempotency

    def test_idempotency_same_canonical_payload_returns_same_ids(self) -> None:
        sched = self.make_scheduler()
        first = sched.submit_dag(
            "t",
            [JobSpec("b"), JobSpec("a", priority=2, depends_on=("b",))],
            idempotency_key="key-1",
        )
        self.assertEqual(first, ["b", "a"])
        # Different input ordering, same canonical payload.
        replay = sched.submit_dag(
            "t",
            [JobSpec("a", priority=2, depends_on=("b",)), JobSpec("b")],
            idempotency_key="key-1",
        )
        self.assertEqual(replay, first)
        self.assertEqual(len(sched.list_jobs()), 2)
        self.assertEqual(sched.get_job("a").fence_token, 0)
        self.assertEqual(sched.get_job("a").attempts, 0)

    def test_idempotency_conflicts_with_any_payload_change_no_mutation(self) -> None:
        sched = self.make_scheduler()
        base_jobs = [
            JobSpec("a", priority=1, max_attempts=2),
            JobSpec("b", priority=0, max_attempts=3, depends_on=("a",)),
        ]
        base_ids = sched.submit_dag("t1", base_jobs, idempotency_key="idem")
        self.assertEqual(base_ids, ["a", "b"])
        before = [_job_tuple(j) for j in sched.list_jobs()]
        variants = [
            ("priority", "t1", [JobSpec("a", priority=99, max_attempts=2), JobSpec("b", depends_on=("a",))]),
            ("max_attempts", "t1", [JobSpec("a", priority=1, max_attempts=9), JobSpec("b", depends_on=("a",))]),
            ("deps", "t1", [JobSpec("a", priority=1, max_attempts=2), JobSpec("b", depends_on=())]),
            ("tenant", "t2", [JobSpec("a", priority=1, max_attempts=2), JobSpec("b", depends_on=("a",))]),
            ("extra_job", "t1", base_jobs + [JobSpec("c")]),
            ("removed_job", "t1", [JobSpec("a", priority=1, max_attempts=2)]),
        ]
        for name, tenant, jobs in variants:
            with self.subTest(variant=name):
                with self.assertRaises(IdempotencyConflictError):
                    sched.submit_dag(tenant, jobs, idempotency_key="idem")
                self.assertEqual(
                    [_job_tuple(j) for j in sched.list_jobs()], before
                )
        # Original key still maps to original payload.
        self.assertEqual(
            sched.submit_dag("t1", base_jobs, idempotency_key="idem"),
            base_ids,
        )

    def test_persistence_across_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sched.sqlite")
            store1 = LeaseStore(path)
            clock = FakeClock(0.0)
            s1 = self.make_scheduler(
                store=store1,
                clock=clock,
                max_inflight_per_tenant=1,
                aging_rate=0.0,
            )
            ids = s1.submit_dag(
                "t",
                [JobSpec("a"), JobSpec("b", depends_on=("a",))],
                idempotency_key="persist",
            )
            lease = s1.acquire_lease("w1", now=0.0)
            s1.complete("a", "w1", lease.fence_token, result="done")
            store1.close()

            store2 = LeaseStore(path)
            try:
                s2 = self.make_scheduler(
                    store=store2,
                    clock=FakeClock(0.0),
                    max_inflight_per_tenant=1,
                    aging_rate=0.0,
                )
                self.assertEqual(s2.get_job("a").status, JobStatus.SUCCEEDED)
                self.assertEqual(s2.get_job("b").status, JobStatus.READY)
                self.assertEqual(
                    s2.submit_dag(
                        "t",
                        [JobSpec("a"), JobSpec("b", depends_on=("a",))],
                        idempotency_key="persist",
                    ),
                    ids,
                )
            finally:
                store2.close()

    # ------------------------------------------------------------------ diamonds

    def test_diamond_waits_for_all_parents_and_unlocks_once(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=5,
            lease_duration=100.0,
            aging_rate=0.0,
        )
        sched.submit_dag(
            "t",
            [
                JobSpec("A"),
                JobSpec("B", depends_on=("A",)),
                JobSpec("C", depends_on=("A",)),
                JobSpec("D", depends_on=("B", "C")),
                JobSpec("E", depends_on=("D",)),
            ],
        )
        la = sched.acquire_lease("w", now=0.0)
        self.assertEqual(la.job_id, "A")
        self.clock.advance(2.0)
        sched.complete("A", "w", la.fence_token, result="ok")
        self.assertEqual(sched.get_job("B").status, JobStatus.READY)
        self.assertEqual(sched.get_job("C").status, JobStatus.READY)
        self.assertAlmostEqual(sched.get_job("B").ready_at, 2.0)
        self.assertAlmostEqual(sched.get_job("C").ready_at, 2.0)
        self.assertEqual(sched.get_job("D").status, JobStatus.BLOCKED)
        self.assertIsNone(sched.get_job("D").ready_at)

        lb = sched.acquire_lease("w1", now=2.0)
        lc = sched.acquire_lease("w2", now=2.0)
        self.assertEqual(lb.job_id, "B")
        self.assertEqual(lc.job_id, "C")

        self.clock.advance(3.0)  # now 5
        sched.complete("B", "w1", lb.fence_token, result="ok")
        self.assertEqual(sched.get_job("D").status, JobStatus.BLOCKED)
        self.assertIsNone(sched.get_job("D").ready_at)
        self.assertIsNone(sched.acquire_lease("w3", now=5.0))

        self.clock.advance(4.0)  # now 9
        sched.complete("C", "w2", lc.fence_token, result="ok")
        job_d = sched.get_job("D")
        self.assertEqual(job_d.status, JobStatus.READY)
        self.assertAlmostEqual(job_d.ready_at, 9.0)
        self.assertAlmostEqual(job_d.available_at, 9.0)

        ld = sched.acquire_lease("w4", now=9.0)
        self.assertIsNotNone(ld)
        self.assertEqual(ld.job_id, "D")
        self.assertIsNone(sched.acquire_lease("w5", now=9.0))
        sched.complete("D", "w4", ld.fence_token, result="ok")
        self.assertEqual(sched.get_job("E").status, JobStatus.READY)
        self.assertAlmostEqual(sched.get_job("E").ready_at, 9.0)

    def test_diamond_concurrent_parent_completion_single_lease(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=10,
            lease_duration=100.0,
            aging_rate=0.0,
        )
        sched.submit_dag(
            "t",
            [
                JobSpec("A"),
                JobSpec("B", depends_on=("A",)),
                JobSpec("C", depends_on=("A",)),
                JobSpec("D", depends_on=("B", "C")),
            ],
        )
        la = sched.acquire_lease("w", now=0.0)
        sched.complete("A", "w", la.fence_token)
        lb = sched.acquire_lease("w1", now=0.0)
        lc = sched.acquire_lease("w2", now=0.0)
        self.assertEqual(lb.job_id, "B")
        self.assertEqual(lc.job_id, "C")

        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def finish(job_id, worker, token):
            try:
                barrier.wait(timeout=5.0)
                sched.complete(job_id, worker, token, result="ok")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=finish, args=("B", "w1", lb.fence_token)),
            threading.Thread(target=finish, args=("C", "w2", lc.fence_token)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(sched.get_job("D").status, JobStatus.READY)

        lease_barrier = threading.Barrier(6)
        leases: list = []
        lock = threading.Lock()

        def grab(i):
            lease_barrier.wait(timeout=5.0)
            lease = sched.acquire_lease(f"w{i}", now=0.0)
            with lock:
                leases.append(lease)

        threads = [threading.Thread(target=grab, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
        got = [lease for lease in leases if lease is not None]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].job_id, "D")
        self.assertEqual(sched.tenant_inflight("t"), 1)
        sched.complete("D", got[0].worker_id, got[0].fence_token, result="ok")

    # ---------------------------------------------------------------- cancellation

    def test_cancel_transitive_diamond_and_running_quota_release(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=2,
            lease_duration=100.0,
            aging_rate=0.0,
        )
        sched.submit_dag(
            "t",
            [
                JobSpec("B"),
                JobSpec("C"),
                JobSpec("D", depends_on=("B", "C")),
                JobSpec("E", depends_on=("B",)),
                JobSpec("F", depends_on=("E",)),
                JobSpec("X"),
            ],
        )
        lb = sched.acquire_lease("w1", now=0.0)
        lc = sched.acquire_lease("w2", now=0.0)
        self.assertEqual((lb.job_id, lc.job_id), ("B", "C"))
        self.assertEqual(sched.tenant_inflight("t"), 2)

        cancelled = sched.cancel_job("B", reason="root failed")
        self.assertEqual(cancelled, ["B", "D", "E", "F"])
        for job_id in ("B", "D", "E", "F"):
            job = sched.get_job(job_id)
            self.assertEqual(job.status, JobStatus.CANCELLED, job_id)
            self.assertEqual(job.error, "root failed")
        self.assertEqual(sched.get_job("C").status, JobStatus.RUNNING)
        self.assertEqual(sched.get_job("C").worker_id, "w2")
        self.assertEqual(sched.get_job("X").status, JobStatus.READY)
        self.assertEqual(sched.tenant_inflight("t"), 1)

        lx = sched.acquire_lease("w3", now=0.0)
        self.assertIsNotNone(lx)
        self.assertEqual(lx.job_id, "X")
        self.assertEqual(sched.tenant_inflight("t"), 2)
        self.assertIsNone(sched.acquire_lease("w4", now=0.0))

    def test_cancel_succeeded_target_is_noop_and_dead_target_cascades(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=2,
            lease_duration=100.0,
            aging_rate=0.0,
        )
        sched.submit_dag(
            "t",
            [
                JobSpec("A"),
                JobSpec("B", depends_on=("A",)),
                JobSpec("C"),
                JobSpec("D", depends_on=("C",)),
            ],
        )
        la = sched.acquire_lease("w1", now=0.0)
        self.assertEqual(la.job_id, "A")
        sched.complete("A", "w1", la.fence_token, result="ok")
        self.assertEqual(sched.get_job("B").status, JobStatus.READY)
        self.assertEqual(sched.cancel_job("A", "too late"), [])
        self.assertEqual(sched.get_job("A").status, JobStatus.SUCCEEDED)
        self.assertEqual(sched.get_job("B").status, JobStatus.READY)

        # C is READY, D BLOCKED. Complete? Instead acquire C (but B has smaller id,
        # so A/B scenario already consumed; acquire chooses B first).
        lb = sched.acquire_lease("w2", now=0.0)
        self.assertEqual(lb.job_id, "B")
        sched.complete("B", "w2", lb.fence_token, result="ok")
        lc = sched.acquire_lease("w3", now=0.0)
        self.assertEqual(lc.job_id, "C")
        sched.fail("C", "w3", lc.fence_token, "fatal", retryable=False)
        self.assertEqual(sched.get_job("C").status, JobStatus.DEAD)
        self.assertEqual(sched.get_job("D").status, JobStatus.BLOCKED)
        self.assertEqual(sched.cancel_job("C", "cleanup"), ["D"])
        self.assertEqual(sched.get_job("C").status, JobStatus.DEAD)
        self.assertEqual(sched.get_job("D").status, JobStatus.CANCELLED)
        self.assertEqual(sched.get_job("D").error, "cleanup")

    # ------------------------------------------------------------------- threads

    def test_threaded_workers_never_exceed_quota_and_finish_all_jobs(self) -> None:
        sched = self.make_scheduler(
            max_inflight_per_tenant=2,
            lease_duration=100.0,
            max_lease_duration=100.0,
            aging_rate=0.0,
        )
        total = 12
        job_ids = [f"j{i:02d}" for i in range(total)]
        sched.submit_dag("t", [JobSpec(jid) for jid in job_ids])

        state_lock = threading.Lock()
        active = 0
        max_active = 0
        completed = 0
        acquired_ids: list[str] = []
        errors: list[str] = []
        start_barrier = threading.Barrier(6)
        stop_at = time.monotonic() + 12.0

        def worker(idx: int) -> None:
            nonlocal active, max_active, completed
            worker_name = f"w{idx}"
            try:
                start_barrier.wait(timeout=5.0)
                while time.monotonic() < stop_at:
                    with state_lock:
                        if completed >= total:
                            return
                    lease = sched.acquire_lease(worker_name, now=0.0)
                    if lease is None:
                        with state_lock:
                            if completed >= total:
                                return
                        time.sleep(0.001)
                        continue
                    with state_lock:
                        active += 1
                        max_active = max(max_active, active)
                        acquired_ids.append(lease.job_id)
                        if active > 2:
                            errors.append(
                                f"quota exceeded: active={active} job={lease.job_id}"
                            )
                    time.sleep(0.01)
                    try:
                        sched.complete(
                            lease.job_id,
                            worker_name,
                            lease.fence_token,
                            result=f"by-{worker_name}",
                        )
                    finally:
                        with state_lock:
                            active -= 1
                            completed += 1
            except BaseException as exc:  # pragma: no cover
                with state_lock:
                    errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(completed, total)
        self.assertEqual(len(acquired_ids), total)
        self.assertEqual(len(set(acquired_ids)), total)
        self.assertEqual(set(acquired_ids), set(job_ids))
        self.assertLessEqual(max_active, 2)
        self.assertEqual(sched.tenant_inflight("t"), 0)
        for jid in job_ids:
            self.assertEqual(sched.get_job(jid).status, JobStatus.SUCCEEDED)
            self.assertEqual(sched.get_job(jid).attempts, 1)

    # --------------------------------------------------------------- observation

    def test_observation_snapshots_and_not_found_errors(self) -> None:
        sched = self.make_scheduler()
        sched.submit_dag("t", [JobSpec("b"), JobSpec("a")])
        jobs = sched.list_jobs()
        self.assertEqual([j.job_id for j in jobs], ["a", "b"])
        snapshot = sched.get_job("a")
        snapshot.status = JobStatus.DEAD
        snapshot.attempts = 99
        again = sched.get_job("a")
        self.assertEqual(again.status, JobStatus.READY)
        self.assertEqual(again.attempts, 0)
        self.assertEqual(len(sched.list_jobs("t")), 2)
        self.assertEqual(sched.list_jobs("nope"), [])

        for action in (
            lambda: sched.get_job("missing"),
            lambda: sched.heartbeat("missing", "w", 1, 1.0),
            lambda: sched.complete("missing", "w", 1, result="x"),
            lambda: sched.fail("missing", "w", 1, "x"),
            lambda: sched.cancel_job("missing"),
        ):
            with self.assertRaises(NotFoundError):
                action()


if __name__ == "__main__":
    unittest.main(verbosity=2)
