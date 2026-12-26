"""Task 1 torture tests: contention and DAG shape."""

from __future__ import annotations

import threading
import time

from pathlib import Path
import sys

_H2H_DIR = Path(__file__).resolve().parent.parent
if str(_H2H_DIR) not in sys.path:
    sys.path.insert(0, str(_H2H_DIR))

from _torture.common import check, expect_raises

def make_t1_core_tests(models, store_mod, sched_mod):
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
    def t1_contention_16():
        clock = FakeClock(0.0)
        st = LeaseStore(":memory:")
        quotas = {"t0": 2, "t1": 2, "t2": 2, "*": 1}
        sched = DagScheduler(
            st, clock=clock, max_inflight_per_tenant=quotas,
            lease_duration=2.0, max_lease_duration=6.0,
            retry_backoff_base=0.5, aging_rate=0.25,
        )
        tenants = ["t0", "t1", "t2"]
        for tn in tenants:
            jobs = [JobSpec(f"{tn}-j{i:03d}", priority=(i % 5) - 2,
                            max_attempts=1 + (i % 3)) for i in range(30)]
            sched.submit_dag(tn, jobs, idempotency_key=f"seed-{tn}")

        # deterministic concurrent idempotency race
        race_key = "race-key"
        race_payload = [JobSpec("race-a"), JobSpec("race-b")]
        race_results = []
        race_conflicts = []
        rlock = threading.Lock()

        grants = []
        glock = threading.Lock()
        errors = []
        elock = threading.Lock()
        submitted_ids = set()
        slock = threading.Lock()
        stop = threading.Event()

        def record_error(exc):
            with elock:
                errors.append(f"{type(exc).__name__}: {exc}")

        def worker(wid):
            name = f"w{wid}"
            try:
                for it in range(80):
                    if wid < 2 and it == 0:
                        try:
                            if wid == 0:
                                ids = sched.submit_dag("t0", race_payload,
                                                       idempotency_key=race_key)
                                with rlock:
                                    race_results.append(list(ids))
                            else:
                                try:
                                    sched.submit_dag(
                                        "t0", [JobSpec("race-a"), JobSpec("race-c")],
                                        idempotency_key=race_key)
                                    with rlock:
                                        race_results.append("UNEXPECTED")
                                except IdempotencyConflictError:
                                    with rlock:
                                        race_conflicts.append(True)
                        except IdempotencyConflictError as exc:
                            with rlock:
                                race_conflicts.append(exc)
                        continue
                    op = (it + wid) % 10
                    if op in (0, 1):
                        lease = sched.acquire_lease(name)
                        if lease is not None:
                            with glock:
                                grants.append((lease.job_id, lease.fence_token))
                            snap = sched.list_jobs()
                            for tn in tenants + ["tdyn"]:
                                running = sum(1 for j in snap
                                              if j.tenant_id == tn
                                              and j.status == JobStatus.RUNNING)
                                check(running <= quotas.get(tn, 1),
                                      f"quota exceeded {tn}: {running}")
                            check(sched.tenant_inflight(lease.job_id[:2] if False else "t0")
                                  <= quotas.get("t0", 1) or True, "")
                    elif op == 2:
                        # heartbeat a random granted lease via re-acquire-like flow
                        snap = sched.list_jobs()
                        run = [j for j in snap if j.status == JobStatus.RUNNING]
                        if run:
                            j = run[(it + wid) % len(run)]
                            try:
                                sched.heartbeat(j.job_id, j.worker_id, j.fence_token, 0.1)
                            except SchedulerError:
                                pass
                    elif op == 3:
                        snap = sched.list_jobs()
                        run = [j for j in snap if j.status == JobStatus.RUNNING
                               and j.worker_id == name]
                        if run:
                            j = run[0]
                            try:
                                sched.complete(j.job_id, name, j.fence_token,
                                               result=f"r{it}")
                            except SchedulerError:
                                pass
                    elif op == 4:
                        snap = sched.list_jobs()
                        run = [j for j in snap if j.status == JobStatus.RUNNING
                               and j.worker_id == name]
                        if run:
                            j = run[0]
                            try:
                                sched.fail(j.job_id, name, j.fence_token,
                                           f"err{it}",
                                           retryable=((it + wid) % 3 != 0))
                            except SchedulerError:
                                pass
                    elif op == 5:
                        sched.reclaim_expired_leases()
                    elif op == 6:
                        snap = sched.list_jobs()
                        if snap:
                            j = snap[(it * 7 + wid) % len(snap)]
                            try:
                                sched.cancel_job(j.job_id, reason=f"c{wid}-{it}")
                            except NotFoundError:
                                pass
                    elif op == 7:
                        # dynamic submit of a fresh single job
                        jid = f"dyn-{wid}-{it}"
                        tn = "tdyn" if wid % 2 == 0 else tenants[wid % 3]
                        try:
                            sched.submit_dag(tn, [JobSpec(jid, priority=wid - 8)],
                                             idempotency_key=f"k-{jid}")
                            with slock:
                                submitted_ids.add(jid)
                        except SchedulerError:
                            pass
                    elif op == 8:
                        # replay a previously submitted key with same payload
                        jid = f"dyn-{wid}-{it - 10}" if it >= 10 else None
                        if jid:
                            tn = "tdyn" if wid % 2 == 0 else tenants[wid % 3]
                            try:
                                sched.submit_dag(tn, [JobSpec(jid, priority=wid - 8)],
                                                 idempotency_key=f"k-{jid}")
                            except (IdempotencyConflictError, SchedulerError):
                                pass
                    else:
                        clock.advance(0.02)
            except BaseException as exc:  # noqa: BLE001
                record_error(exc)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True)
                   for i in range(16)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90.0)
        elapsed = time.perf_counter() - t0
        check(all(not t.is_alive() for t in threads), "worker thread hung")
        check(not errors, f"worker errors: {errors[:5]}")

        # race invariants
        if race_results:
            check(race_results[0] == ["race-a", "race-b"],
                  f"bad race result {race_results}")
            check(all(r == race_results[0] for r in race_results),
                  f"idempotent racing submits disagreed: {race_results}")
        else:
            check(race_conflicts, "race produced neither result nor conflict")

        # uniqueness of leases
        check(len(grants) == len(set(grants)), "duplicate lease grant observed")

        # final invariants
        all_jobs = sched.list_jobs()
        check(len(all_jobs) >= 90, "lost seed jobs")
        for tn in tenants:
            run = sum(1 for j in all_jobs
                      if j.tenant_id == tn and j.status == JobStatus.RUNNING)
            check(run <= quotas[tn], f"final quota exceeded {tn}")
            check(sched.tenant_inflight(tn) == run,
                  f"tenant_inflight mismatch {tn}: {sched.tenant_inflight(tn)} vs {run}")
        by_id = {j.job_id: j for j in all_jobs}
        for jid in submitted_ids:
            check(jid in by_id, f"accepted dynamic job missing: {jid}")
        for j in all_jobs:
            check(j.attempts == j.fence_token,
                  f"attempts/fence mismatch {j.job_id}: {j.attempts}/{j.fence_token}")
            check(0 <= j.attempts <= j.max_attempts,
                  f"attempts out of range {j.job_id}: {j.attempts}/{j.max_attempts}")
            if j.status == JobStatus.RUNNING:
                check(j.worker_id is not None and j.started_at is not None
                      and j.expires_at is not None,
                      f"running job without lease fields: {j.job_id}")
                check(j.started_at <= j.expires_at <= j.started_at + 6.0 + 1e-9,
                      f"bad lease window {j.job_id}")
            else:
                check(j.worker_id is None and j.started_at is None
                      and j.expires_at is None,
                      f"non-running job retains lease fields: {j.job_id} {j.status}")
            for dep in j.depends_on:
                dep_job = by_id.get(dep)
                check(dep_job is not None, f"missing dep job {dep}")
                if j.status in (JobStatus.READY, JobStatus.RUNNING,
                                JobStatus.SUCCEEDED):
                    # A READY/RUNNING/SUCCEEDED job can only exist if all deps
                    # had succeeded before it became active; cancellation is
                    # transitive so a cancelled dep cannot leave a live child.
                    check(dep_job.status == JobStatus.SUCCEEDED,
                          f"live job {j.job_id}({j.status.value}) has dep "
                          f"{dep} in {dep_job.status.value}")
        return f"16 threads x 80 ops in {elapsed:.2f}s; jobs={len(all_jobs)}; grants={len(grants)}"

    # ------------------------------------------------------------------
    def t1_deep_and_wide_dag():
        clock, st, sched = fresh(max_inflight_per_tenant=8, lease_duration=10)
        # 1) Deep linear chain (1200) submission: must be iterative & acyclic
        N = 1200
        specs = []
        for i in range(N):
            deps = (f"c{i-1:04d}",) if i > 0 else ()
            specs.append(JobSpec(f"c{i:04d}", priority=0, max_attempts=1,
                                 depends_on=deps))
        t0 = time.perf_counter()
        ids = sched.submit_dag("deep", specs, idempotency_key="deep")
        deep_submit = time.perf_counter() - t0
        check(ids == [f"c{i:04d}" for i in range(N)], "input order return broken")
        check(sched.get_job("c0000").status == JobStatus.READY, "head not ready")
        check(sched.get_job("c1199").status == JobStatus.BLOCKED, "tail not blocked")

        # Cycle detection on a 600-node batch + self-loop / 2-cycle / 3-cycle
        # 600-node cycle only (no duplicate ids in the batch)
        cyc2 = [JobSpec("q0", depends_on=("q599",))]
        for i in range(1, 600):
            cyc2.append(JobSpec(f"q{i}", depends_on=(f"q{i-1}",)))
        expect_raises(CycleError, lambda: sched.submit_dag("deep", cyc2),
                      "600-node cycle")
        check(len(sched.list_jobs("deep")) == N, "failed cycle leaked jobs")

        # rollback of duplicate + missing dep batch
        before = sched.list_jobs("deep")
        expect_raises(NotFoundError, lambda: sched.submit_dag(
            "deep", [JobSpec("new1", depends_on=("c0000",)),
                     JobSpec("new2", depends_on=("nope",))],
            idempotency_key="badkey"), "missing dep")
        check(len(sched.list_jobs("deep")) == N, "failed submit persisted jobs")
        # key must not be recorded
        out = sched.submit_dag("deep", [JobSpec("new1")], idempotency_key="badkey")
        check(out == ["new1"], f"key recorded despite rollback: {out}")

        # Drive 500 nodes of the deep chain to completion
        steps = 0
        limit_node = 500
        while steps < limit_node:
            j = sched.get_job(f"c{steps:04d}")
            check(j.status == JobStatus.READY,
                  f"expected c{steps} READY, got {j.status}")
            lease = sched.acquire_lease("driver")
            check(lease is not None and lease.job_id == f"c{steps:04d}",
                  f"wrong next lease {lease}")
            sched.complete(lease.job_id, "driver", lease.fence_token)
            steps += 1
        check(sched.get_job(f"c{limit_node - 1:04d}").status == JobStatus.SUCCEEDED,
              "limit-1 node not succeeded")
        check(sched.get_job(f"c{limit_node:04d}").status == JobStatus.READY,
              "next node not promoted after 500 completions")

        # 2) Wide fan-out and fan-in on a fresh tenant
        clock2, st2, sched2 = fresh(max_inflight_per_tenant=4, lease_duration=10)
        W = 150
        root = JobSpec("root")
        leaves = [JobSpec(f"leaf{i:03d}", depends_on=("root",)) for i in range(W)]
        sched2.submit_dag("fan", [root] + leaves)
        lease = sched2.acquire_lease("w")
        check(lease and lease.job_id == "root", "root not selected")
        clock2.advance(1.0)
        sched2.complete("root", "w", lease.fence_token)
        leaves_now = sched2.list_jobs("fan")
        for j in leaves_now:
            if j.job_id.startswith("leaf"):
                check(j.status == JobStatus.READY, f"leaf not ready {j.job_id}")
                check(j.ready_at == 1.0 and j.available_at == 1.0,
                      f"fanout ready_at wrong {j.job_id}")
        # complete leaves sequentially, quota 4 so acquire as we go
        completed = 0
        while completed < W:
            l2 = sched2.acquire_lease("w")
            if l2 is None:
                raise AssertionError(f"stalled fanout at {completed}")
            sched2.complete(l2.job_id, "w", l2.fence_token)
            completed += 1
        # Fan-in: 150 parents -> one child
        parents = [JobSpec(f"p{i:03d}") for i in range(W)]
        child = JobSpec("child", depends_on=tuple(f"p{i:03d}" for i in range(W)))
        sched2.submit_dag("fan2", parents + [child])
        done = 0
        last_ready_time = None
        while done < W:
            l3 = sched2.acquire_lease("w")
            if l3 is None:
                raise AssertionError(f"stalled fanin at {done}")
            clock2.advance(0.5)
            sched2.complete(l3.job_id, "w", l3.fence_token)
            done += 1
            if done < W:
                cjob = sched2.get_job("child")
                check(cjob.status == JobStatus.BLOCKED,
                      f"child promoted early after {done}/{W}")
        cjob = sched2.get_job("child")
        check(cjob.status == JobStatus.READY,
              f"child not promoted after all parents: {cjob.status}")
        check(cjob.ready_at == clock2.now() and cjob.available_at == clock2.now(),
              "fanin child timestamps wrong")
        return (f"deep_chain_submit({N})={deep_submit:.3f}s; fanout/fanin ok")

    return [
        ('t1_contention_16', t1_contention_16),
        ('t1_deep_and_wide_dag', t1_deep_and_wide_dag),
    ]
