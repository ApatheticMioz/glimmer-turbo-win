"""Task 1 torture tests: persistence, idempotency, cancellation."""

from __future__ import annotations

import os
import tempfile

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.common import check, expect_raises

def make_t1_persistence_tests(models, store_mod, sched_mod):
    FakeClock = models.FakeClock
    JobSpec = models.JobSpec
    JobStatus = models.JobStatus
    LeaseStore = store_mod.LeaseStore
    DagScheduler = sched_mod.DagScheduler
    SchedulerError = models.SchedulerError
    CycleError = models.CycleError
    NotFoundError = models.NotFoundError
    StaleFenceError = models.StaleFenceError
    IdempotencyConflictError = models.IdempotencyConflictError

    def fresh(**kw):
        clock = FakeClock(kw.pop("initial", 0.0))
        st = LeaseStore(":memory:")
        sched = DagScheduler(st, clock=clock, **kw)
        return clock, st, sched

    # ------------------------------------------------------------------
    def t1_persistence_reopen():
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            path = os.path.join(tmp.name, "sched.sqlite")
            clock = FakeClock(5.0)
            st = LeaseStore(path)
            sched = DagScheduler(
                st, clock=clock, max_inflight_per_tenant={"t": 1, "*": 2},
                lease_duration=10.0, max_lease_duration=30.0,
                retry_backoff_base=2.0, aging_rate=0.5,
            )
            ids = sched.submit_dag(
                "t", [JobSpec("child", depends_on=("root",)),
                      JobSpec("root", priority=3, max_attempts=2)],
                idempotency_key="pkey")
            check(ids == ["child", "root"], f"return order {ids}")
            l1 = sched.acquire_lease("w1")
            check(l1 and l1.job_id == "root" and l1.fence_token == 1,
                  "first lease wrong")
            check(l1.expires_at == 15.0, "expires wrong")
            hb = sched.heartbeat("root", "w1", 1, 3.0)
            check(hb.expires_at == 18.0, "heartbeat expiry wrong")
            check(sched.tenant_inflight("t") == 1, "inflight wrong")
            # failed submissions must not leave idempotency key
            expect_raises(NotFoundError, lambda: sched.submit_dag(
                "t", [JobSpec("ghost", depends_on=("missing",))],
                idempotency_key="failed-key"), "failed submit")
            st.close()
            st.close()  # idempotent

            # reopen mid-flight
            clock2 = FakeClock(clock.now())
            st2 = LeaseStore(path)
            sched2 = DagScheduler(
                st2, clock=clock2, max_inflight_per_tenant={"t": 1, "*": 2},
                lease_duration=10.0, max_lease_duration=30.0,
                retry_backoff_base=2.0, aging_rate=0.5,
            )
            root = sched2.get_job("root")
            check(root.status == JobStatus.RUNNING, "reopen lost RUNNING")
            check(root.worker_id == "w1" and root.fence_token == 1
                  and root.attempts == 1, "reopen lost lease fields")
            check(root.expires_at == 18.0 and root.started_at == 5.0,
                  "reopen lost timestamps")
            check(root.depends_on == (), "reopen lost deps")
            check(sched2.tenant_inflight("t") == 1, "reopen lost inflight")
            # idempotent replay across restart
            replay = sched2.submit_dag(
                "t", [JobSpec("root", priority=3, max_attempts=2),
                      JobSpec("child", depends_on=("root",))],
                idempotency_key="pkey")
            check(replay == ["child", "root"], "replay order after reopen")
            expect_raises(IdempotencyConflictError, lambda: sched2.submit_dag(
                "t", [JobSpec("root", priority=4)],
                idempotency_key="pkey"), "conflict after reopen")
            # failed-key must have been rolled back to disk
            got = sched2.submit_dag("u", [JobSpec("ghost2")],
                                    idempotency_key="failed-key")
            check(got == ["ghost2"], "failed submit key persisted")
            check(sched2.cancel_job("ghost2") == ["ghost2"], "cleanup ghost2")

            clock2.advance(4.0)  # now 9
            sched2.complete("root", "w1", 1, result="ok")
            child = sched2.get_job("child")
            check(child.status == JobStatus.READY, "child not promoted reopen")
            check(child.ready_at == 9.0 and child.available_at == 9.0,
                  "child ready_at wrong reopen")
            # fail child -> retry backoff 2*(2^0)=2
            lc = sched2.acquire_lease("w2")
            check(lc and lc.job_id == "child" and lc.fence_token == 1,
                  "child lease wrong")
            sched2.fail("child", "w2", 1, ValueError("boom"), retryable=True)
            child = sched2.get_job("child")
            check(child.status == JobStatus.READY, "child retry not ready")
            check(child.error == "boom", f"error not str: {child.error!r}")
            check(child.available_at == 11.0 and child.ready_at == 9.0,
                  f"backoff wrong {child.available_at}")
            check(sched2.acquire_lease("w2") is None,
                  "leased before available_at")
            clock2.advance(2.0)  # 11
            lc2 = sched2.acquire_lease("w2")
            check(lc2 and lc2.fence_token == 2 and lc2.expires_at == 21.0,
                  "second acquire wrong")
            # reopen while RUNNING again
            st2.close()
            clock3 = FakeClock(clock2.now())
            st3 = LeaseStore(path)
            sched3 = DagScheduler(
                st3, clock=clock3, max_inflight_per_tenant={"t": 1, "*": 2},
                lease_duration=10.0, max_lease_duration=30.0,
                retry_backoff_base=2.0, aging_rate=0.5,
            )
            ch = sched3.get_job("child")
            check(ch.status == JobStatus.RUNNING and ch.attempts == 2
                  and ch.fence_token == 2, "second reopen lost lease")
            # exhausted attempts: max_attempts=2 for child? child default 3!
            # child default max_attempts=3, so this attempt 2 fail -> retry.
            sched3.fail("child", "w2", 2, "again", retryable=True)
            clock3.advance(4.0)  # 15
            ch = sched3.get_job("child")
            check(ch.status == JobStatus.READY and ch.attempts == 2
                  and ch.available_at == 15.0, "third backoff wrong")
            lc3 = sched3.acquire_lease("w3")
            check(lc3 and lc3.job_id == "child" and lc3.fence_token == 3,
                  "third acquire wrong")
            sched3.fail("child", "w3", 3, "final", retryable=True)
            ch = sched3.get_job("child")
            check(ch.status == JobStatus.DEAD, "attempt exhaustion not DEAD")
            # reclaim after reopen
            sched3.submit_dag("t", [JobSpec("rc", max_attempts=2)])
            lr = sched3.acquire_lease("wr")
            check(lr and lr.job_id == "rc", "rc not acquired")
            st3.close()
            clock4 = FakeClock(clock3.now())
            st4 = LeaseStore(path)
            sched4 = DagScheduler(
                st4, clock=clock4, max_inflight_per_tenant={"t": 1, "*": 2},
                lease_duration=10.0, max_lease_duration=30.0,
                retry_backoff_base=2.0, aging_rate=0.5,
            )
            raw = sched4.get_job("rc")
            check(raw.status == JobStatus.RUNNING and raw.fence_token == 1,
                  "reclaim job lost after reopen")
            clock4.advance(10.0)
            re = sched4.reclaim_expired_leases()
            check(re == ["rc"], f"reclaim after reopen: {re}")
            rc = sched4.get_job("rc")
            check(rc.status == JobStatus.READY and rc.error == "lease_expired"
                  and rc.available_at == clock4.now() + 2.0
                  and rc.started_at is None and rc.worker_id is None,
                  "reclaim fields wrong after reopen")
            st4.close()
        finally:
            tmp.cleanup()
        return "reopen mid-RUNNING, retry backoff, reclaim, idempotency all persisted"

    # ------------------------------------------------------------------
    def t1_idempotency_canonicalization():
        clock, st, sched = fresh()
        specs_a = [JobSpec("b", priority=1, max_attempts=2,
                           depends_on=("a", "a")),
                   JobSpec("a", priority=0, depends_on=())]
        specs_b = [JobSpec("a", priority=0,
                           depends_on=tuple()),
                   JobSpec("b", priority=1, max_attempts=2,
                           depends_on=("a",))]
        r1 = sched.submit_dag("t", specs_a, idempotency_key="k1")
        check(r1 == ["b", "a"], f"return order {r1}")
        # canonical payload must be identical (input order, dep order/dupes, () vs omitted)
        r2 = sched.submit_dag("t", specs_b, idempotency_key="k1")
        check(r2 == ["b", "a"], f"replay did not preserve original IDs: {r2}")
        check(len(sched.list_jobs()) == 2, "replay inserted jobs")

        # conflict variants
        expect_raises(IdempotencyConflictError, lambda: sched.submit_dag(
            "other", specs_a, idempotency_key="k1"), "tenant conflict")
        expect_raises(IdempotencyConflictError, lambda: sched.submit_dag(
            "t", [JobSpec("b", priority=2, depends_on=("a",)),
                  JobSpec("a")], idempotency_key="k1"), "priority conflict")
        expect_raises(IdempotencyConflictError, lambda: sched.submit_dag(
            "t", [JobSpec("b", max_attempts=3, depends_on=("a",)),
                  JobSpec("a")], idempotency_key="k1"), "attempts conflict")
        check(len(sched.list_jobs()) == 2 and sched.get_job("b").priority == 1,
              "conflict mutated state")

        # empty batch keyed
        e1 = sched.submit_dag("t", [], idempotency_key="empty")
        check(e1 == [], "empty submit result")
        e2 = sched.submit_dag("t", [], idempotency_key="empty")
        check(e2 == [], "empty replay result")
        expect_raises(IdempotencyConflictError, lambda: sched.submit_dag(
            "t", [JobSpec("x")], idempotency_key="empty"), "empty conflict")
        check(sched.get_job("x") if False else True, "")

        # None key does not record: second same-id fails even with same payload
        sched.submit_dag("t", [JobSpec("n1")])
        expect_raises(SchedulerError, lambda: sched.submit_dag(
            "t", [JobSpec("n1")]), "duplicate without key")
        # keyed duplicate IDs in a new batch fails and does not record key
        expect_raises(SchedulerError, lambda: sched.submit_dag(
            "t", [JobSpec("n1")], idempotency_key="dupkey"), "existing id")
        check(sched.submit_dag("t", [JobSpec("n2")],
                               idempotency_key="dupkey") == ["n2"],
              "dupkey should not be recorded on failure")

        # dependencies on already-SUCCEEDED existing job -> initial READY
        clock, st, sched = fresh(initial=2.0)
        sched.submit_dag("t", [JobSpec("p")])
        l = sched.acquire_lease("w")
        sched.complete("p", "w", l.fence_token)
        clock.advance(3.0)
        sched.submit_dag("t", [JobSpec("ch", depends_on=("p",))])
        ch = sched.get_job("ch")
        check(ch.status == JobStatus.READY and ch.ready_at == 5.0
              and ch.available_at == 5.0, "dependent on succeeded not initial READY")
        # negative priority & max_attempts validation
        check(JobSpec("neg", priority=-10).priority == -10, "negative priority")
        for bad in [dict(job_id=""), dict(job_id="j", max_attempts=0),
                    dict(job_id="j", max_attempts=True),
                    dict(job_id="j", priority=True),
                    dict(job_id="j", priority=1.5)]:
            expect_raises(ValueError, lambda b=bad: JobSpec(**b),
                          f"bad spec {bad}")
        return "canonicalization/replay/rollback/empty-batch ok"

    # ------------------------------------------------------------------
    def t1_cancel_edges():
        # DEAD target cancels transitive non-terminal dependents, doesn't mutate DEAD
        clock, st, sched = fresh(max_inflight_per_tenant=2)
        sched.submit_dag("t", [
            JobSpec("p"),
            JobSpec("m", depends_on=("p",)),
            JobSpec("leaf", depends_on=("m",)),
            JobSpec("other"),
        ])
        l = sched.acquire_lease("w")
        check(l.job_id == "other" or l.job_id == "p", "selection")
        sched.cancel_job(l.job_id, reason="x")  # cancel first selected
        # fresh scenario explicitly
        clock, st, sched = fresh(max_inflight_per_tenant=1)
        sched.submit_dag("t", [
            JobSpec("p", priority=10), JobSpec("m", depends_on=("p",)),
            JobSpec("leaf", depends_on=("m",)), JobSpec("other"),
        ])
        l = sched.acquire_lease("w")
        check(l.job_id == "p", "p not selected")
        sched.fail("p", "w", l.fence_token, "dead", retryable=False)
        check(sched.get_job("p").status == JobStatus.DEAD, "p not dead")
        clock.advance(1.0)
        l2 = sched.acquire_lease("w")
        check(l2 and l2.job_id == "other", "other not selected")
        sched.complete("other", "w", l2.fence_token)
        out = sched.cancel_job("p", reason="because")
        check(out == ["leaf", "m"], f"cancel dead target propagated wrong: {out}")
        p = sched.get_job("p")
        check(p.status == JobStatus.DEAD and p.error == "dead",
              "dead target mutated")
        check(sched.get_job("m").status == JobStatus.CANCELLED
              and sched.get_job("m").error == "because", "m not cancelled")
        check(sched.get_job("leaf").status == JobStatus.CANCELLED,
              "leaf not cancelled through dead intermediate")
        check(sched.get_job("other").status == JobStatus.SUCCEEDED,
              "unrelated mutated")
        # repeat cancel -> []
        check(sched.cancel_job("p") == [], "repeat cancel must return []")
        # missing
        expect_raises(NotFoundError, lambda: sched.cancel_job("nope"), "missing")

        # SUCCEEDED target no-op, does not cancel dependents
        clock, st, sched = fresh(max_inflight_per_tenant=1)
        sched.submit_dag("t", [JobSpec("a"), JobSpec("b", depends_on=("a",))])
        la = sched.acquire_lease("w")
        sched.complete("a", "w", la.fence_token)
        check(sched.get_job("b").status == JobStatus.READY, "b not ready")
        check(sched.cancel_job("a", reason="r") == [], "cancel succeeded not []")
        check(sched.get_job("a").status == JobStatus.SUCCEEDED
              and sched.get_job("b").status == JobStatus.READY,
              "cancel succeeded mutated dependents")

        # RUNNING target releases quota, clears lease, retains attempts/fence,
        # dependents cancelled; stale holder cannot mutate
        clock, st, sched = fresh(max_inflight_per_tenant=1)
        sched.submit_dag("t", [JobSpec("a"), JobSpec("b", depends_on=("a",)),
                               JobSpec("c", depends_on=("b",))])
        la = sched.acquire_lease("w")
        check(la and la.job_id == "a", "a not leased")
        clock.advance(2.0)
        out = sched.cancel_job("a", reason="kill")
        check(out == ["a", "b", "c"], f"cancel sorted/wrong: {out}")
        a = sched.get_job("a")
        check(a.status == JobStatus.CANCELLED and a.error == "kill"
              and a.attempts == 1 and a.fence_token == 1
              and a.worker_id is None and a.started_at is None
              and a.expires_at is None and a.ready_at == 0.0,
              f"running cancel fields wrong: {a}")
        check(sched.tenant_inflight("t") == 0, "cancel running leaked quota")
        # now another tenant-job can be leased (quota slot free)
        sched.submit_dag("t", [JobSpec("new")])
        ln = sched.acquire_lease("w2")
        check(ln and ln.job_id == "new", "quota not released after cancel")
        # stale operations leave everything byte-identical
        before = sched.list_jobs()
        for fn in (lambda: sched.complete("a", "w", 1),
                   lambda: sched.fail("a", "w", 1, "err"),
                   lambda: sched.heartbeat("a", "w", 1, 1.0)):
            expect_raises(StaleFenceError, fn, "stale on cancelled")
        after = sched.list_jobs()
        check([vars(j) for j in before] == [vars(j) for j in after],
              "stale op mutated state")

        # cancel mid-retry READY with available_at in future
        clock, st, sched = fresh(initial=0.0, lease_duration=5,
                                 retry_backoff_base=10.0, max_inflight_per_tenant=1)
        sched.submit_dag("t", [JobSpec("r", max_attempts=3)])
        lr = sched.acquire_lease("w")
        sched.fail("r", "w", lr.fence_token, "e", retryable=True)
        r = sched.get_job("r")
        check(r.status == JobStatus.READY and r.available_at == 10.0,
              "retry state wrong")
        out = sched.cancel_job("r", reason="midretry")
        check(out == ["r"], f"cancel mid-retry: {out}")
        r = sched.get_job("r")
        check(r.status == JobStatus.CANCELLED and r.error == "midretry"
              and r.attempts == 1 and r.fence_token == 1
              and r.available_at == 10.0, "mid-retry cancel mutated fields")
        clock.advance(20.0)
        check(sched.acquire_lease("w") is None, "cancelled retry re-leased")
        return "dead/succeeded/running/mid-retry cancellation semantics ok"

    return [
        ('t1_persistence_reopen', t1_persistence_reopen),
        ('t1_idempotency_canonicalization', t1_idempotency_canonicalization),
        ('t1_cancel_edges', t1_cancel_edges),
    ]
