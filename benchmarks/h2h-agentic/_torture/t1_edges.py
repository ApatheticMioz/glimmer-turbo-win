"""Task 1 torture tests: clock, fence, and completion edges."""

from __future__ import annotations

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.common import check, expect_raises

def make_t1_edges_tests(models, store_mod, sched_mod):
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
    def t1_clock_fence_edges():
        # fractional times, negative priorities, zero aging, exact tie
        clock, st, sched = fresh(initial=0.0, aging_rate=0.0,
                                 max_inflight_per_tenant=5)
        sched.submit_dag("t", [
            JobSpec("b", priority=-1),
            JobSpec("a", priority=-1),
            JobSpec("hi", priority=-5),
            JobSpec("top", priority=2),
        ])
        order = []
        for _ in range(4):
            l = sched.acquire_lease("w")
            order.append(l.job_id)
            sched.complete(l.job_id, "w", l.fence_token)
        check(order == ["top", "a", "b", "hi"], f"tie/priority order {order}")

        # zero aging rate + fractional ready times
        clock, st, sched = fresh(initial=0.1, aging_rate=0.0,
                                 max_inflight_per_tenant=5)
        sched.submit_dag("t", [JobSpec("old", priority=1),
                               JobSpec("new", priority=1)])
        clock.advance(10.0)
        l = sched.acquire_lease("w")
        check(l.job_id == "new", "tie with aging=0 should pick lexicographic")
        sched.complete("new", "w", l.fence_token)

        # exact aging formula with fractional floats
        clock, st, sched = fresh(initial=0.0, aging_rate=0.5,
                                 max_inflight_per_tenant=5)
        sched.submit_dag("t", [JobSpec("p1", priority=0),
                               JobSpec("p2", priority=1)])
        clock.advance(1.5)
        sched.submit_dag("t", [JobSpec("p3", priority=1)])  # ready_at 1.5
        clock.advance(0.5)  # now 2.0: p1=1.0, p2=2.0, p3=1.25
        l1 = sched.acquire_lease("w")
        check(l1.job_id == "p2", f"aging winner wrong: {l1.job_id}")
        sched.complete("p2", "w", l1.fence_token)
        l2 = sched.acquire_lease("w")
        check(l2.job_id == "p3", f"aging second wrong: {l2.job_id}")
        sched.complete("p3", "w", l2.fence_token)
        l3 = sched.acquire_lease("w")
        check(l3.job_id == "p1", "aging third wrong")
        sched.complete("p1", "w", l3.fence_token)

        # exact expiry boundary: active iff t < expires_at
        clock, st, sched = fresh(initial=0.0, lease_duration=10.0,
                                 max_lease_duration=30.0,
                                 retry_backoff_base=1.0,
                                 max_inflight_per_tenant=1)
        sched.submit_dag("t", [JobSpec("x", max_attempts=2),
                               JobSpec("y", priority=-100)])
        l = sched.acquire_lease("w")
        exp = l.expires_at
        check(exp == 10.0, "expires wrong")
        clock.advance(10.0)  # exactly expiry
        snap_before = [vars(j) for j in sched.list_jobs()]
        for fn in (lambda: sched.complete("x", "w", l.fence_token),
                   lambda: sched.fail("x", "w", l.fence_token, "e"),
                   lambda: sched.heartbeat("x", "w", l.fence_token, 5.0)):
            expect_raises(StaleFenceError, fn, "at exact expiry")
        check([vars(j) for j in sched.list_jobs()] == snap_before,
              "expired stale op mutated")
        # expired lease still occupies quota until reclaim
        check(sched.acquire_lease("w2") is None, "expired lease released quota")
        check(sched.reclaim_expired_leases() == ["x"], "reclaim at exact expiry")
        x = sched.get_job("x")
        check(x.status == JobStatus.READY and x.error == "lease_expired"
              and x.ready_at == 10.0 and x.available_at == 11.0
              and x.started_at is None and x.expires_at is None
              and x.worker_id is None and x.attempts == 1 and x.fence_token == 1,
              f"reclaim fields wrong: {x}")
        # reclaim idempotent / second call empty
        check(sched.reclaim_expired_leases() == [], "second reclaim not empty")

        # heartbeat clamp + boundary + zero extend + negative validation
        clock, st, sched = fresh(initial=0.0, lease_duration=10.0,
                                 max_lease_duration=30.0,
                                 max_inflight_per_tenant=1)
        sched.submit_dag("t", [JobSpec("h")])
        l = sched.acquire_lease("w")
        clock.advance(1.0)
        h1 = sched.heartbeat("h", "w", l.fence_token, 5.0)
        check(h1.expires_at == 15.0, f"hb1 {h1.expires_at}")
        h2 = sched.heartbeat("h", "w", l.fence_token, 100.0)
        check(h2.expires_at == 30.0, f"hb clamp {h2.expires_at}")
        h3 = sched.heartbeat("h", "w", l.fence_token, 0.0)
        check(h3.expires_at == 30.0, "hb zero changed expiry")
        snap = [vars(j) for j in sched.list_jobs()]
        expect_raises(ValueError, lambda: sched.heartbeat("h", "w", 1, -1.0),
                      "negative extend")
        expect_raises(ValueError, lambda: sched.heartbeat("h", "w", 1, -0.0001),
                      "small negative extend")
        check([vars(j) for j in sched.list_jobs()] == snap,
              "negative extend mutated")
        expect_raises(KeyError if False else ValueError, lambda: None) if False else None
        # wrong worker/token no mutation
        for w, tok in (("bad", 1), ("w", 2), ("w", 0), ("w", -1)):
            expect_raises(StaleFenceError,
                          lambda w=w, tok=tok: sched.heartbeat("h", w, tok, 1.0),
                          f"heartbeat wrong {w}/{tok}")
            expect_raises(StaleFenceError,
                          lambda w=w, tok=tok: sched.complete("h", w, tok),
                          f"complete wrong {w}/{tok}")
            expect_raises(StaleFenceError,
                          lambda w=w, tok=tok: sched.fail("h", w, tok, "e"),
                          f"fail wrong {w}/{tok}")
        check([vars(j) for j in sched.list_jobs()] == snap,
              "wrong lease op mutated")
        # fail error stringification & non-retryable/dead
        clock.advance(1.0)
        sched.fail("h", "w", 1, 12345, retryable=False)
        h = sched.get_job("h")
        check(h.status == JobStatus.DEAD and h.error == "12345"
              and h.worker_id is None and h.attempts == 1
              and h.fence_token == 1 and h.ready_at == 0.0,
              f"fail nonretryable fields: {h}")
        # reclaim sorted multiple and retry exposes attempts/fence increments
        clock, st, sched = fresh(initial=0.0, lease_duration=1.0,
                                 max_lease_duration=5.0,
                                 retry_backoff_base=0.0,
                                 max_inflight_per_tenant=5)
        sched.submit_dag("t", [JobSpec(f"j{i}", max_attempts=1 if i == 2 else 3)
                               for i in range(4)])
        leased = []
        for _ in range(4):
            ll = sched.acquire_lease("w")
            leased.append(ll.job_id)
        for jid in leased:
            # exhaust leases quickly: advance past expiry each time
            pass
        clock.advance(1.0)
        got = sched.reclaim_expired_leases()
        check(got == sorted(leased), f"reclaim sorted wrong {got}")
        statuses = {j.job_id: j.status for j in sched.list_jobs()}
        check(statuses["j2"] == JobStatus.DEAD, "max_attempts=1 should be DEAD")
        check(all(statuses[f"j{i}"] == JobStatus.READY for i in (0, 1, 3)),
              f"reclaim statuses {statuses}")
        # acquire one retried job: fence/attempt increments from 1 to 2
        lr = sched.acquire_lease("w2")
        jr = sched.get_job(lr.job_id)
        check(jr.attempts == 2 and jr.fence_token == 2, "retry fence not inc")
        # complete and verify lease fields cleared
        sched.complete(jr.job_id, "w2", lr.fence_token)
        jr = sched.get_job(jr.job_id)
        check(jr.started_at is None and jr.expires_at is None
              and jr.worker_id is None, "complete retained lease fields")
        return "clock/tie/aging/expiry/heartbeat/fail/reclaim edges ok"

    # ------------------------------------------------------------------
    def t1_explicit_now_and_once_clock():
        # custom clock counting now() calls
        class CountingClock(FakeClock):
            def __init__(self, initial=0.0):
                super().__init__(initial)
                self.calls = 0
            def now(self):
                self.calls += 1
                return super().now()

        clock = CountingClock(0.0)
        st = LeaseStore(":memory:")
        sched = DagScheduler(st, clock=clock, max_inflight_per_tenant=1,
                             lease_duration=10.0, retry_backoff_base=1.0)
        clock.calls = 0
        sched.submit_dag("t", [JobSpec("a")])
        check(clock.calls == 1, f"submit clock reads {clock.calls}")
        clock.calls = 0
        l = sched.acquire_lease("w", now=3.5)
        check(clock.calls == 0, f"explicit now read clock {clock.calls}")
        check(l.expires_at == 13.5 and sched.get_job("a").started_at == 3.5,
              "explicit now not honored")
        clock.calls = 0
        sched.heartbeat("a", "w", 1, 1.0)
        check(clock.calls == 1, f"heartbeat clock reads {clock.calls}")
        clock.calls = 0
        sched.complete("a", "w", 1)
        check(clock.calls == 1, f"complete clock reads {clock.calls}")
        sched.submit_dag("t", [JobSpec("b", max_attempts=2)])
        clock.calls = 0
        l = sched.acquire_lease("w")
        check(clock.calls == 1, f"acquire clock reads {clock.calls}")
        clock.calls = 0
        sched.fail("b", "w", l.fence_token, "e")
        check(clock.calls == 1, f"fail clock reads {clock.calls}")
        sched.submit_dag("t", [JobSpec("c")], idempotency_key="kk")
        clock.calls = 0
        sched.submit_dag("t", [JobSpec("c")], idempotency_key="kk")
        check(clock.calls == 1, f"replay submit clock reads {clock.calls}")
        clock.calls = 0
        sched.cancel_job("c")
        check(clock.calls == 0, f"cancel read clock {clock.calls}")
        clock.calls += 0
        # explicit now equivalence
        clock2, st2, sched2 = fresh(initial=0.0, max_inflight_per_tenant=1)
        sched2.submit_dag("t", [JobSpec("x", priority=5)])
        clock2.advance(4.0)
        le = sched2.acquire_lease("w", now=4.0)
        check(le.expires_at == 14.0 and sched2.get_job("x").ready_at == 0.0,
              "explicit now selection wrong")
        return f"clock read-once and explicit-now ok (calls={clock.calls})"

    # ------------------------------------------------------------------
    def t1_complete_atomicity_on_store_failure():
        clock, st, sched = fresh(max_inflight_per_tenant=2, lease_duration=10.0)
        sched.submit_dag("t", [JobSpec("root"),
                               JobSpec("child", depends_on=("root",))])
        l = sched.acquire_lease("w")
        check(l and l.job_id == "root", "root not leased")
        orig_update = st.update_job
        count = {"n": 0}

        def flaky_update(job):
            count["n"] += 1
            if count["n"] == 2:
                raise RuntimeError("simulated failure during dependent promotion")
            return orig_update(job)

        st.update_job = flaky_update
        try:
            expect_raises(RuntimeError,
                          lambda: sched.complete("root", "w", l.fence_token,
                                                 result="ok"),
                          "complete with failing second update")
        finally:
            st.update_job = orig_update
        root = sched.get_job("root")
        child = sched.get_job("child")
        check(root.status == JobStatus.RUNNING and root.worker_id == "w"
              and root.fence_token == 1 and root.started_at == 0.0
              and root.expires_at == 10.0,
              f"failed complete was not atomic: root={root}")
        check(child.status == JobStatus.BLOCKED, "child mutated on failed complete")
        check(sched.tenant_inflight("t") == 1, "inflight changed on failed complete")
        # retry now succeeds cleanly
        sched.complete("root", "w", l.fence_token, result="ok")
        check(sched.get_job("root").status == JobStatus.SUCCEEDED
              and sched.get_job("child").status == JobStatus.READY,
              "retry after failure did not complete")
        return "complete rolled back atomically when promotion write fails"

    # ------------------------------------------------------------------
    def t1_info_probes():
        info = []

        def probe(label, fn):
            try:
                val = fn()
                info.append(f"{label} -> OK: {val!r}")
            except BaseException as exc:  # noqa: BLE001
                info.append(f"{label} -> {type(exc).__name__}: {exc}")

        probe("JobSpec(depends_on='ab')",
              lambda: JobSpec("j", depends_on="ab").depends_on)
        probe("JobSpec(depends_on=[] )",
              lambda: JobSpec("j", depends_on=[]).depends_on)
        clock, st, sched = fresh()
        probe("submit idempotency_key=''",
              lambda: sched.submit_dag("t", [JobSpec("e0")], idempotency_key=""))
        probe("submit idempotency_key=None",
              lambda: sched.submit_dag("t", [JobSpec("e1")]))
        probe("acquire now=float('nan')",
              lambda: sched.acquire_lease("w", now=float("nan")))
        clock2, st2, sched2 = fresh()
        probe("FakeClock.advance(nan)",
              lambda: FakeClock(0.0).advance(float("nan")))
        probe("FakeClock.advance(inf)",
              lambda: FakeClock(0.0).advance(float("inf")))
        probe("FakeClock(inf).now()",
              lambda: FakeClock(float("inf")).now())
        probe("heartbeat extend_by=inf",
              lambda: (lambda c3, s3, sc3: (
                  sc3.submit_dag("t", [JobSpec("h")]),
                  sc3.acquire_lease("w"),
                  sc3.heartbeat("h", "w", 1, float("inf")).expires_at)[-1])(
                  *fresh()))
        probe("heartbeat extend_by=nan",
              lambda: (lambda c3, s3, sc3: (
                  sc3.submit_dag("t", [JobSpec("h2")]),
                  sc3.acquire_lease("w"),
                  sc3.heartbeat("h2", "w", 1, float("nan")).expires_at)[-1])(
                  *fresh()))
        probe("quota mapping non-str key",
              lambda: DagScheduler(LeaseStore(":memory:"), clock=FakeClock(),
                                   max_inflight_per_tenant={1: 2})._quota_for("x"))
        return "; ".join(info)

    return [
        ('t1_clock_fence_edges', t1_clock_fence_edges),
        ('t1_explicit_now_and_once_clock', t1_explicit_now_and_once_clock),
        ('t1_complete_atomicity_on_store_failure', t1_complete_atomicity_on_store_failure),
        ('t1_info_probes', t1_info_probes),
    ]
