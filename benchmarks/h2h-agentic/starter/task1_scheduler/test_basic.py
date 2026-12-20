import unittest

from models import FakeClock, JobSpec, JobStatus
from scheduler import DagScheduler
from store import LeaseStore


class BasicSchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(0.0)
        self.store = LeaseStore(":memory:")
        self.scheduler = DagScheduler(
            self.store,
            clock=self.clock,
            max_inflight_per_tenant=2,
            aging_rate=0.0,
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_linear_dag_runs_in_order(self) -> None:
        ids = self.scheduler.submit_dag(
            "tenant-a",
            [
                JobSpec("a"),
                JobSpec("b", depends_on=("a",)),
                JobSpec("c", depends_on=("b",)),
            ],
        )
        self.assertEqual(ids, ["a", "b", "c"])
        self.assertEqual(self.scheduler.get_job("a").status, JobStatus.READY)
        self.assertEqual(self.scheduler.get_job("b").status, JobStatus.BLOCKED)

        lease_a = self.scheduler.acquire_lease("w1")
        self.assertEqual(lease_a.job_id, "a")
        self.scheduler.complete("a", "w1", lease_a.fence_token, result="done")

        self.assertEqual(self.scheduler.get_job("a").status, JobStatus.SUCCEEDED)
        self.assertEqual(self.scheduler.get_job("b").status, JobStatus.READY)

        lease_b = self.scheduler.acquire_lease("w1")
        self.assertEqual(lease_b.job_id, "b")
        self.scheduler.complete("b", "w1", lease_b.fence_token, result="done")
        lease_c = self.scheduler.acquire_lease("w1")
        self.assertEqual(lease_c.job_id, "c")
        self.scheduler.complete("c", "w1", lease_c.fence_token, result="done")
        self.assertEqual(self.scheduler.tenant_inflight("tenant-a"), 0)

    def test_heartbeat_extends_lease(self) -> None:
        self.scheduler.submit_dag("tenant-a", [JobSpec("job")])
        lease = self.scheduler.acquire_lease("w1")
        self.assertAlmostEqual(lease.expires_at, 10.0)
        self.clock.advance(2.0)
        renewed = self.scheduler.heartbeat("job", "w1", lease.fence_token, 5.0)
        self.assertAlmostEqual(renewed.expires_at, 15.0)
        self.scheduler.complete("job", "w1", lease.fence_token, result="ok")
        self.assertEqual(self.scheduler.get_job("job").result, "ok")

    def test_higher_priority_job_is_selected_first(self) -> None:
        self.scheduler.submit_dag(
            "tenant-a",
            [JobSpec("low", priority=1), JobSpec("high", priority=10)],
        )
        lease = self.scheduler.acquire_lease("w1")
        self.assertIsNotNone(lease)
        self.assertEqual(lease.job_id, "high")

    def test_same_idempotency_key_same_payload_replays(self) -> None:
        jobs = [JobSpec("x"), JobSpec("y", depends_on=("x",))]
        first = self.scheduler.submit_dag("tenant-a", jobs, idempotency_key="k1")
        second = self.scheduler.submit_dag("tenant-a", jobs, idempotency_key="k1")
        self.assertEqual(first, ["x", "y"])
        self.assertEqual(second, first)
        self.assertEqual(len(self.scheduler.list_jobs()), 2)


if __name__ == "__main__":
    unittest.main()
