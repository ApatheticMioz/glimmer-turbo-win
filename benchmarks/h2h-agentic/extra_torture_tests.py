"""Extra adversarial torture suite for the head-to-head agentic benchmark.

Usage:  python extra_torture_tests.py <candidate_dir>
        python extra_torture_tests.py --dir <candidate_dir>

<candidate_dir> is a folder containing task1_scheduler/ and task2_ssi_mvcc/,
for example starter/ or a candidate workspace copy. Loads the candidate's
Task 1 modules (models/store/scheduler) and Task 2 mvcc_kv.py, then runs
adversarial tests beyond the hidden suites.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
import traceback
import zlib

BASE = os.path.dirname(os.path.abspath(__file__))


def _load_candidate(cand: str):
    root = os.path.abspath(cand)
    if not os.path.isdir(os.path.join(root, "task1_scheduler")) and os.path.basename(root) == "task1_scheduler":
        root = os.path.dirname(root)
    t1_dir = os.path.join(root, "task1_scheduler")
    if not os.path.isfile(os.path.join(t1_dir, "scheduler.py")):
        raise SystemExit(f"candidate directory {root!r} has no task1_scheduler/scheduler.py")
    sys.path.insert(0, t1_dir)
    import models  # noqa: F401
    import store  # noqa: F401
    import scheduler  # noqa: F401
    t2_path = os.path.join(root, "task2_ssi_mvcc", "mvcc_kv.py")
    if not os.path.isfile(t2_path):
        raise SystemExit(f"candidate directory {root!r} has no task2_ssi_mvcc/mvcc_kv.py")
    spec = importlib.util.spec_from_file_location("candidate_mvcc_kv", t2_path)
    mvcc = importlib.util.module_from_spec(spec)
    sys.modules["candidate_mvcc_kv"] = mvcc
    spec.loader.exec_module(mvcc)
    return models, store, scheduler, mvcc


def expect_raises(exc_types, fn, label=""):
    try:
        result = fn()
    except exc_types as exc:
        return exc
    except BaseException as exc:  # noqa: BLE001
        raise AssertionError(
            f"{label}: expected {exc_types}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"{label}: expected {exc_types}, returned {result!r}")


def check(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "assertion failed")


# ===========================================================================
# Task 1 torture tests
# ===========================================================================

def make_t1_tests(models, store_mod, sched_mod):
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

    import inspect
    funcs = [
        ("t1_contention_16", t1_contention_16),
        ("t1_deep_and_wide_dag", t1_deep_and_wide_dag),
        ("t1_persistence_reopen", t1_persistence_reopen),
        ("t1_idempotency_canonicalization", t1_idempotency_canonicalization),
        ("t1_cancel_edges", t1_cancel_edges),
        ("t1_clock_fence_edges", t1_clock_fence_edges),
        ("t1_explicit_now_and_once_clock", t1_explicit_now_and_once_clock),
        ("t1_complete_atomicity_on_store_failure",
         t1_complete_atomicity_on_store_failure),
        ("t1_info_probes", t1_info_probes),
    ]
    return funcs


# ===========================================================================
# Task 2 torture tests
# ===========================================================================

def make_t2_tests(mvcc):
    MVCCStore = mvcc.MVCCStore
    SerializationError = mvcc.SerializationError
    WriteConflictError = mvcc.WriteConflictError
    WalCorruptionError = mvcc.WalCorruptionError
    SavepointError = mvcc.SavepointError
    TransactionClosedError = mvcc.TransactionClosedError

    def init_store(store, pairs):
        tx = store.begin()
        for k, v in pairs.items():
            tx.put(k, v)
        return tx.commit()

    # ------------------------------------------------------------------
    def t2_four_five_tx_cycles():
        # n-transaction rw ring: Ti reads k[(i+1)%n], writes k[i]
        details = []
        for n in (4, 5):
            for rotate in (0, 1):
                store = MVCCStore()
                init_store(store, {f"k{i}": "0" for i in range(n)})
                txs = [store.begin() for _ in range(n)]
                for i in range(n):
                    check(txs[i].get(f"k{(i + 1) % n}") == "0", "init read")
                    txs[i].put(f"k{i}", f"v{i}")
                order = [(rotate + i) % n for i in range(n)]
                committed = []
                aborted = []
                for idx in order:
                    try:
                        ts = txs[idx].commit()
                        committed.append((idx, ts))
                    except SerializationError as exc:
                        aborted.append((idx, type(exc).__name__))
                check(len(committed) == n - 1,
                      f"ring n={n} rot={rotate}: expected {n-1} commits, "
                      f"got committed={committed} aborted={aborted}")
                check(len(aborted) == 1 and aborted[0][0] == order[-1],
                      f"ring last committer not aborted: {aborted} order={order}")
                check(aborted[0][1] in ("SerializationError", "WriteConflictError"),
                      f"wrong exception {aborted}")
                # final state: only aborted tx's key stays "0"
                ro = store.begin(read_only=True)
                for i in range(n):
                    expected = "0" if i == aborted[0][0] else f"v{i}"
                    check(ro.get(f"k{i}") == expected,
                          f"final key k{i}={ro.get(f'k{i}')} != {expected}")
                ro.abort()
                store.close()
                details.append(f"n={n}/rot={rotate} aborted={aborted[0][0]}")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_phantoms_mixed_delete():
        details = []

        def run_pair(direction, scenario):
            store = MVCCStore()
            if scenario == "put_phantom":
                init_store(store, {"a": "0", "b": "0"})
            elif scenario == "delete_phantom":
                init_store(store, {"a": "0", "b": "0", "c": "0"})
            elif scenario == "mixed":
                init_store(store, {"a": "0", "m": "0", "o": "0"})
            elif scenario == "post_scan_commit":
                init_store(store, {"a": "0"})
            t1 = store.begin()
            t2 = store.begin()
            if scenario in ("put_phantom", "delete_phantom"):
                # T1 scans range and writes summary; T2 reads summary, writes/deletes in range
                expected_scan = ([("a", "0"), ("b", "0")]
                                 if scenario == "put_phantom"
                                 else [("a", "0"), ("b", "0"), ("c", "0")])
                check(t1.scan("a", "z") == expected_scan, "scan init")
                t1.put("summary", "1")
                check(t2.get("summary") is None, "t2 summary init")
                if scenario == "put_phantom":
                    t2.put("c", "9")
                else:
                    t2.delete("b")
            elif scenario == "mixed":
                # point read + range read + delete + point get
                check(t1.get("a") == "0", "t1 a")
                check(t1.scan("m", "o") == [("m", "0")], "t1 scan")
                t1.put("out", "1")
                check(t2.get("out") is None, "t2 out")
                t2.delete("a")
                t2.put("n", "2")  # inside range m..p
            else:  # post_scan_commit: T2 commits before T1 scans, but T1 snapshot older
                check(t1.get("a") == "0", "t1 a")
                t1.put("summary", "1")
                t2.put("c", "9")
                t2.get("summary")  # read summary (None) -> T2->T1
                order2 = ["T2", "T1"] if direction == "t1_first" else ["T1", "T2"]
                # Actually commit T2 first always here, then T1 scans (invisible c)
                ts2 = t2.commit()
                check(t1.scan("a", "z") == [("a", "0"), ("summary", "1")],
                      "scan should not see c (but must see own overlay)")
                expect_raises(SerializationError, t1.commit,
                              "post-scan phantom T1 must abort")
                ro = store.begin(read_only=True)
                check(ro.get("c") == "9" and ro.get("summary") is None,
                      "post-scan phantom final state unexpected")
                ro.abort()
                store.close()
                return "aborted=T1"
            if direction == "t1_first":
                try:
                    t1.commit()
                    first = "T1"
                except SerializationError:
                    first = "abort:T1"
                try:
                    t2.commit()
                    second = "T2"
                except SerializationError as exc:
                    second = f"abort:T2({type(exc).__name__})"
            else:
                try:
                    t2.commit()
                    first = "T2"
                except SerializationError:
                    first = "abort:T2"
                try:
                    t1.commit()
                    second = "T1"
                except SerializationError as exc:
                    second = f"abort:T1({type(exc).__name__})"
            expected_second = "abort:T2" if direction == "t1_first" else "abort:T1"
            check(first == ("T1" if direction == "t1_first" else "T2"),
                  f"{scenario} {direction}: first commit failed: {first}")
            check(second.startswith(expected_second),
                  f"{scenario} {direction}: second not aborted: {first},{second}")
            # final state must correspond to only first committer
            ro = store.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            if direction == "t1_first":
                t1_written = "out" if scenario == "mixed" else "summary"
                check(state.get(t1_written) == "1",
                      "T1 committed write missing")
                if scenario == "put_phantom":
                    check("c" not in state, "aborted T2 write c visible")
                elif scenario == "delete_phantom":
                    check(state.get("b") == "0", "aborted T2 delete visible")
                else:
                    check(state.get("a") == "0" and state.get("m") == "0"
                          and "n" not in state,
                          "aborted T2 mixed writes visible")
            else:
                check("summary" not in state or scenario == "mixed",
                      "aborted T1 summary visible")
                if scenario == "mixed":
                    check("out" not in state,
                          "aborted T1 out visible")
                    check(state.get("a") is None and state.get("m") == "0"
                          and state.get("n") == "2",
                          "T2 mixed committed state wrong")
            store.close()
            return f"{first}/{second}"

        for scen in ("put_phantom", "delete_phantom", "mixed"):
            for direction in ("t1_first", "t2_first"):
                details.append(f"{scen}/{direction}:{run_pair(direction, scen)}")
        details.append("post_scan_commit:" + run_pair("t1_first", "post_scan_commit"))

        # boundary end-exclusive no false abort, start-inclusive positive control
        def boundary_case(write_key):
            store = MVCCStore()
            init_store(store, {"x": "0"})
            t1 = store.begin()
            t2 = store.begin()
            check(t1.scan("a", "c") == [], "range a..c not empty")
            t1.put("x", "1")
            t2.put("x" if False else write_key, "in-or-out")
            t2.get("x")  # old value "0" => T2 precedes T1
            results = []
            for tx, name in ((t1, "T1"), (t2, "T2")):
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            ro = store.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            store.close()
            return results, state

        res_out, state_out = boundary_case("c")  # c is end_key (exclusive)
        check(res_out == ["T1", "T2"],
              f"end-exclusive boundary caused false abort: {res_out}")
        check(state_out.get("c") == "in-or-out" and state_out.get("x") == "1",
              "boundary final state wrong")
        res_in, state_in = boundary_case("a")  # a is start_key (inclusive)
        check(sum(1 for r in res_in if r.startswith("abort:")) == 1,
              f"start-inclusive phantom not detected: {res_in}")
        details.append(f"boundary_end_excl={res_out} start_incl={res_in}")

        # point read missing key phantom
        store = MVCCStore()
        t1 = store.begin()
        t2 = store.begin()
        check(t1.get("k") is None, "t1 k")
        t1.put("s", "1")
        check(t2.get("s") is None, "t2 s")
        t2.put("k", "1")
        try:
            t1.commit()
            first = "T1"
        except SerializationError:
            first = "abort:T1"
        try:
            t2.commit()
            second = "T2"
        except SerializationError as exc:
            second = f"abort:T2({type(exc).__name__})"
        check(first == "T1" and second.startswith("abort:T2"),
              f"missing-key point phantom: {first}/{second}")
        store.close()
        details.append(f"missing_point={first}/{second}")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_savepoint_ssi():
        details = []
        # 1) rolled-back write -> no left-over WW conflict, both orders
        for order in ("t2_first", "t1_first"):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                wal = os.path.join(td, "w.log")
                store = MVCCStore(wal)
                init_store(store, {"x": "0"})
                t1 = store.begin()
                t1.savepoint("s")
                t1.put("x", "1")
                t1.rollback_to("s")
                t2 = store.begin()
                check(t2.get("x") == "0", "t2 x")
                t2.put("x", "2")
                if order == "t2_first":
                    t2.commit()
                    t1.commit()  # should commit (no writes left)
                else:
                    t1.commit()
                    t2.commit()
                ro = store.begin(read_only=True)
                check(ro.get("x") == "2", f"x final {ro.get('x')}")
                ro.abort()
                store.close()
                # WAL must not contain t1's rolled-back put
                raw = open(wal, "rb").read()
                pos = 0
                ops_seen = []
                while pos < len(raw):
                    length = struct.unpack(">I", raw[pos + 4:pos + 8])[0]
                    payload = raw[pos + 12:pos + 12 + length]
                    obj = json.loads(payload.decode("utf-8"))
                    if obj.get("kind") == "commit":
                        ops_seen.append(obj["ops"])
                    pos += 12 + length
                check(all(not any(op[1] == "x" and op[2] == "1" for op in ops
                                 if op[0] == "put") for ops in ops_seen),
                      f"rolled-back write in WAL: {ops_seen}")
                details.append(f"rollback_no_ww/{order}:ok")

        # 2) savepoint rollback preserves point read SSI (write skew with noise)
        for order in ("t2_first", "t1_first"):
            store = MVCCStore()
            init_store(store, {"y": "0", "z": "0"})
            t1 = store.begin()
            check(t1.get("y") == "0", "t1 y")
            t1.put("z", "1")
            t1.savepoint("s")
            t1.put("x", "9")
            t1.rollback_to("s")
            t2 = store.begin()
            check(t2.get("z") == "0", "t2 z")
            t2.put("y", "1")
            results = []
            order_list = [(t2, "T2"), (t1, "T1")] if order == "t2_first" else \
                         [(t1, "T1"), (t2, "T2")]
            for tx, name in order_list:
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            check(results[0] == ("T2" if order == "t2_first" else "T1"),
                  f"savepoint-skew first failed {order}: {results}")
            check(results[1].startswith("abort:"),
                  f"savepoint-skew second not aborted {order}: {results}")
            ro = store.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            store.close()
            details.append(f"savepoint_read_retained/{order}:{results}")

        # 3) rolled-back write must NOT create a false cycle/dependency
        for order in ("t2_first", "t1_first"):
            store = MVCCStore()
            init_store(store, {"y": "0"})
            t1 = store.begin()
            check(t1.get("y") == "0", "t1 y")
            t1.savepoint("s")
            t1.put("x", "1")
            t1.rollback_to("s")
            t2 = store.begin()
            check(t2.get("x") is None, "t2 x")
            t2.put("y", "1")
            results = []
            order_list = [(t2, "T2"), (t1, "T1")] if order == "t2_first" else \
                         [(t1, "T1"), (t2, "T2")]
            for tx, name in order_list:
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            check(len(results) == 2 and
                  not any(r.startswith("abort") for r in results),
                  f"rolled-back write caused false abort {order}: {results}")
            ro = store.begin(read_only=True)
            check(ro.get("x") is None and ro.get("y") == "1",
                  "false-align state wrong")
            ro.abort()
            store.close()
            details.append(f"rollback_no_false_abort/{order}:ok")

        # 4) savepoint rollback preserves scan predicate SSI
        for direction in ("t1_first", "t2_first"):
            store = MVCCStore()
            init_store(store, {"a": "0"})
            t1 = store.begin()
            check(t1.scan("a", "z") == [("a", "0")], "t1 scan")
            t1.put("summary", "1")
            t1.savepoint("s")
            t1.put("m", "1")
            t1.rollback_to("s")
            t2 = store.begin()
            check(t2.get("summary") is None, "t2 summary")
            t2.put("b", "1")
            results = []
            order_list = [(t1, "T1"), (t2, "T2")] if direction == "t1_first" else \
                         [(t2, "T2"), (t1, "T1")]
            for tx, name in order_list:
                try:
                    tx.commit()
                    results.append(name)
                except SerializationError as exc:
                    results.append(f"abort:{name}({type(exc).__name__})")
            check(not results[0].startswith("abort") and results[1].startswith("abort"),
                  f"predicate retained wrong {direction}: {results}")
            store.close()
            details.append(f"savepoint_predicate_retained/{direction}:{results}")

        # 5) nested savepoint ordering semantics
        store = MVCCStore()
        init_store(store, {"a": "0", "b": "0"})
        t = store.begin()
        t.put("a", "1")
        t.savepoint("s1")
        t.put("b", "2")
        t.delete("a")
        t.savepoint("s2")
        t.put("c", "3")
        t.delete("b")
        nested = []
        nested.append(t.scan())
        t.rollback_to("s2")
        nested.append(t.scan())
        t.put("d", "4")
        t.release_savepoint("s2")
        nested.append(t.scan())
        expect_raises(SavepointError, lambda: t.rollback_to("s2"), "destroyed s2")
        expect_raises(SavepointError, lambda: t.release_savepoint("s2"), "released s2")
        t.rollback_to("s1")
        nested.append(t.scan())
        t.release_savepoint("s1")
        nested.append(t.scan())
        check(nested == [
            [("c", "3")],
            [("b", "2")],
            [("b", "2"), ("d", "4")],
            [("a", "1"), ("b", "0")],
            [("a", "1"), ("b", "0")],
        ], f"nested savepoint scan states wrong: {nested}")
        expect_raises(SavepointError, lambda: t.rollback_to("s1"), "released s1")
        # name reuse after release
        t.savepoint("s1")
        t.release_savepoint("s1")
        for bad in ("", None, 1):
            expect_raises(SavepointError, lambda b=bad: t.savepoint(b),
                          f"bad sp name {bad!r}")
        expect_raises(SavepointError, lambda: t.release_savepoint(""),
                      "empty release")
        expect_raises(SavepointError, lambda: t.rollback_to(123), "non-str rollback")
        t.savepoint("dup")
        expect_raises(SavepointError, lambda: t.savepoint("dup"), "dup savepoint")
        t.release_savepoint("dup")
        t.commit()
        ro = store.begin(read_only=True)
        check(ro.get("a") == "1" and ro.get("b") == "0",
              f"nested final overlay wrong: {ro.scan()}")
        ro.abort()
        store.close()
        details.append(f"nested_ok(states={len(nested)})")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_liveness_200():
        # (a) 200 disjoint concurrent tx in 20 waves of 10
        store = MVCCStore()
        results = {"commit": 0, "abort": 0, "errors": []}
        t0 = time.perf_counter()
        for wave in range(20):
            txs = []
            for i in range(10):
                idx = wave * 10 + i
                tx = store.begin()
                tx.put(f"d{idx}", str(idx))
                tx.get(f"d{idx}")
                tx.put(f"e{idx}", "v")
                tx.delete(f"missing{idx}")
                txs.append(tx)
            for tx in txs:
                try:
                    tx.commit()
                    results["commit"] += 1
                except SerializationError:
                    results["abort"] += 1
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append(repr(exc))
        # (b) 200 tx all reading a shared hot key and writing disjoint keys
        init_store(store, {"hot": "0"})
        for wave in range(20):
            txs = []
            for i in range(10):
                idx = wave * 10 + i
                tx = store.begin()
                check(tx.get("hot") == "0", "hot read")
                tx.put(f"h{idx}", str(idx))
                txs.append(tx)
            for tx in txs:
                try:
                    tx.commit()
                    results["commit"] += 1
                except SerializationError:
                    results["abort"] += 1
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append(repr(exc))
        # (c) 100 write-skew pairs = 200 tx, concurrent per pair, exactly one abort/pair
        for i in range(100):
            init_store(store, {f"sa{i}": "0", f"sb{i}": "0"})
        pair_commits = 0
        pair_aborts = 0
        for i in range(100):
            t1 = store.begin()
            t2 = store.begin()
            check(t1.get(f"sa{i}") == "0" and t1.get(f"sb{i}") == "0", "t1 pair")
            check(t2.get(f"sa{i}") == "0" and t2.get(f"sb{i}") == "0", "t2 pair")
            t1.put(f"sa{i}", "1")
            t2.put(f"sb{i}", "1")
            order = (t1, t2) if i % 2 == 0 else (t2, t1)
            c = 0
            a = 0
            for tx in order:
                try:
                    tx.commit()
                    c += 1
                    results["commit"] += 1
                except SerializationError:
                    a += 1
                    results["abort"] += 1
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append(repr(exc))
            if c == 1 and a == 1:
                pair_commits += 1
                pair_aborts += 1
            else:
                results["errors"].append(f"pair {i}: commits={c} aborts={a}")
        elapsed = time.perf_counter() - t0
        check(not results["errors"], f"liveness errors: {results['errors'][:5]}")
        # disjoint+readshared: 400 tx expected all commit; pairs: 100 commit+100 abort
        expected_commit = 200 + 200 + 100
        expected_abort = 100
        check(results["commit"] == expected_commit and
              results["abort"] == expected_abort,
              f"liveness counts wrong: {results} expected "
              f"{expected_commit}/{expected_abort}")
        # verify final pair states exactly one side written
        ro = store.begin(read_only=True)
        for i in range(100):
            a, b = ro.get(f"sa{i}"), ro.get(f"sb{i}")
            check((a, b) in (("1", "0"), ("0", "1")),
                  f"pair {i} final state lost serializability: {a},{b}")
        ro.abort()
        store.close()
        return (f"500 tx (400 clean + 100 skew pairs): commits={results['commit']} "
                f"aborts={results['abort']} in {elapsed:.2f}s")

    # ------------------------------------------------------------------
    def t2_perf_10k():
        # bulk 10,000 keys insert + scan
        store = MVCCStore()
        t0 = time.perf_counter()
        tx = store.begin()
        for i in range(10000):
            tx.put(f"key{i:05d}", f"val{i}")
        for i in range(0, 10000, 7):
            tx.put(f"key{i:05d}", f"upd{i}")
        ts = tx.commit()
        t_insert = time.perf_counter() - t0
        t0 = time.perf_counter()
        ro = store.begin(read_only=True)
        res = ro.scan()
        t_scan = time.perf_counter() - t0
        check(len(res) == 10000, f"bulk scan count {len(res)}")
        check(res == sorted(res), "bulk scan not sorted")
        check(dict(res)["key00007"] == "upd7", "bulk updated value wrong")
        ro.abort()
        # bounded scan
        t0 = time.perf_counter()
        ro2 = store.begin(read_only=True)
        bounded = ro2.scan("key01000", "key02000")
        t_bounded = time.perf_counter() - t0
        check(len(bounded) == 1000, f"bounded scan {len(bounded)}")
        ro2.abort()
        store.close()

        # 3,000 serial single-key commits (memory): detects O(C^2) SSI history scans
        store2 = MVCCStore()
        n_serial = 3000
        t0 = time.perf_counter()
        for i in range(n_serial):
            tx = store2.begin()
            tx.put(f"s{i:05d}", str(i))
            tx.commit()
        t_serial = time.perf_counter() - t0
        # 1,000 overwrites of one key with a long-lived reader reading each time
        store3 = MVCCStore()
        init_store(store3, {"k": "0"})
        reader = store3.begin(read_only=True)
        n_over = 1000
        t0 = time.perf_counter()
        for i in range(n_over):
            tx = store3.begin()
            tx.put("k", str(i))
            tx.commit()
            check(reader.get("k") == "0", "long reader saw newer value")
        t_versions = time.perf_counter() - t0
        ro3 = store3.begin(read_only=True)
        check(ro3.get("k") == str(n_over - 1), "latest value wrong")
        ro3.abort()
        reader.abort()
        store3.close()
        store2.close()
        detail = (f"bulk10k insert={t_insert:.3f}s scan={t_scan:.3f}s "
                  f"bounded={t_bounded:.3f}s; 3000 serial commits={t_serial:.3f}s; "
                  f"1000 overwrite+reader_get={t_versions:.3f}s")
        check(t_insert < 10.0 and t_scan < 10.0, "bulk 10k excessively slow")
        return detail

    # ------------------------------------------------------------------
    def t2_wal_edges():
        details = []
        Frame = lambda obj: (
            b"MVW1" + struct.pack(">II", len(json.dumps(
                obj, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False).encode("utf-8")),
                zlib.crc32(json.dumps(
                    obj, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False).encode("utf-8")) & 0xFFFFFFFF)
            + json.dumps(obj, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8"))

        def commit_stream(path, keys):
            st = MVCCStore(path)
            for i, (k, v) in enumerate(keys):
                tx = st.begin()
                tx.put(k, v)
                tx.commit()
            st.close()

        # 1) empty WAL file
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "empty.log")
            open(p, "wb").close()
            st = MVCCStore(p)
            check(st.begin(read_only=True).scan() == [], "empty wal not empty")
            tx = st.begin(); tx.put("a", "1"); ts = tx.commit()
            check(ts == 1, f"first ts after empty wal {ts}")
            st.close()
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            check(ro.get("a") == "1", "empty wal reopen lost key")
            ro.abort(); st2.close()
            details.append("empty_wal:ok")

        # 2) header-only / 1-byte / 4-byte / payload-truncated tail
        for label, tail in [
            ("zero_header12", b"\x00" * 12),
            ("mvw1_trunc_claim12", b"MVW1" + struct.pack(">II", 10, 0)),
            ("one_byte", b"X"),
            ("four_bytes", b"MVW1"),
            ("trunc_payload",
             b"MVW1" + struct.pack(">II", 50, 0) + b'{"kind":"commit"'),
        ]:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                p = os.path.join(td, "w.log")
                commit_stream(p, [("a", "1"), ("b", "2")])
                valid = os.path.getsize(p)
                with open(p, "ab") as f:
                    f.write(tail)
                st = MVCCStore(p)
                check(os.path.getsize(p) == valid,
                      f"{label}: file not truncated to {valid} "
                      f"(is {os.path.getsize(p)})")
                ro = st.begin(read_only=True)
                check(ro.scan() == [("a", "1"), ("b", "2")],
                      f"{label}: recovered state wrong")
                ro.abort()
                # new commit after truncation + reopen
                tx = st.begin(); tx.put("c", "3"); ts = tx.commit()
                check(ts == 3, f"{label}: ts continuation wrong {ts}")
                st.close()
                st2 = MVCCStore(p)
                ro2 = st2.begin(read_only=True)
                check(ro2.scan() == [("a", "1"), ("b", "2"), ("c", "3")],
                      f"{label}: reopen after new commit wrong")
                ro2.abort(); st2.close()
                details.append(f"{label}:ok")

        # 3) bad final CRC (frame_end == file_size) -> torn tail recover prior frame
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1"), ("b", "2")])
            raw = bytearray(open(p, "rb").read())
            # frame boundaries
            off = 0
            offs = []
            while off < len(raw):
                ln = struct.unpack(">I", bytes(raw[off + 4:off + 8]))[0]
                offs.append((off, 12 + ln))
                off += 12 + ln
            f2_off, f2_len = offs[1]
            raw[f2_off + 8] ^= 0xFF  # corrupt final frame CRC
            open(p, "wb").write(bytes(raw))
            before = os.path.getsize(p)
            st = MVCCStore(p)
            check(os.path.getsize(p) == offs[1][0],
                  f"final bad CRC not truncated to prev frame: "
                  f"{os.path.getsize(p)} vs {offs[1][0]}")
            ro = st.begin(read_only=True)
            check(ro.scan() == [("a", "1")], "final bad CRC state wrong")
            ro.abort(); st.close()
            details.append("final_bad_crc_torn:ok")

        # 4) bit flip frame 1 of 3 -> WalCorruptionError, no truncation
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1"), ("b", "2"), ("c", "3")])
            raw = bytearray(open(p, "rb").read())
            raw[12 + 2] ^= 0x01  # flip payload byte in frame 1
            open(p, "wb").write(bytes(raw))
            size_before = os.path.getsize(p)
            expect_raises(WalCorruptionError, lambda: MVCCStore(p),
                          "bitflip frame1of3")
            check(os.path.getsize(p) == size_before,
                  "mid-log corruption truncated file")
            check(open(p, "rb").read() == bytes(raw),
                  "mid-log corruption modified file bytes")
            details.append("bitflip_frame1of3:WalCorruptionError")

        # 5) malformed JSON with valid CRC as final frame -> WalCorruptionError
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1")])
            bad_payload = b'{"kind":"commit","ts":2,"ops":'  # truncated JSON
            frame = (b"MVW1" + struct.pack(">II", len(bad_payload),
                     zlib.crc32(bad_payload) & 0xFFFFFFFF) + bad_payload)
            with open(p, "ab") as f:
                f.write(frame)
            before = os.path.getsize(p)
            expect_raises(WalCorruptionError, lambda: MVCCStore(p),
                          "malformed final valid CRC")
            check(os.path.getsize(p) == before,
                  "malformed valid-CRC payload truncated")
            details.append("malformed_valid_crc:WalCorruptionError")

        # 6) schema probe matrix: unsorted ops, extra field, ts=0, dup snapshot
        schema_notes = []

        def try_wal(label, frames):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                p = os.path.join(td, "w.log")
                # always add a trailing valid frame so the probed frame is mid-log
                trailing = Frame({"kind": "commit", "ts": 99, "ops": []})
                with open(p, "wb") as f:
                    for fr in frames:
                        f.write(fr)
                    f.write(trailing)
                try:
                    st = MVCCStore(p)
                    ro = st.begin(read_only=True)
                    scan = ro.scan()
                    ro.abort(); st.close()
                    schema_notes.append(f"{label}=ACCEPT(scan={scan})")
                except WalCorruptionError:
                    schema_notes.append(f"{label}=WalCorruptionError")
                except Exception as exc:  # noqa: BLE001
                    schema_notes.append(f"{label}={type(exc).__name__}:{exc}")

        try_wal("unsorted_ops", [Frame({"kind": "commit", "ts": 1,
                 "ops": [["put", "b", "2"], ["put", "a", "1"]]})])
        try_wal("extra_field", [Frame({"kind": "commit", "ts": 1,
                 "ops": [], "extra": 1})])
        try_wal("ts_zero", [Frame({"kind": "commit", "ts": 0, "ops": []})])
        try_wal("dup_ops", [Frame({"kind": "commit", "ts": 1,
                 "ops": [["put", "a", "1"], ["put", "a", "2"]]})])
        try_wal("unsorted_snapshot", [Frame({"kind": "snapshot", "ts": 0,
                 "data": [["b", "2"], ["a", "1"]]})])
        details.append("schema_probes: " + ", ".join(schema_notes))

        # 7) torn tail + new commits + reopen
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            commit_stream(p, [("a", "1"), ("b", "2")])
            with open(p, "ab") as f:
                f.write(b"\xde\xad\xbe\xef\x01\x02")  # garbage partial header
            st = MVCCStore(p)
            tx = st.begin(); tx.put("c", "3"); ts = tx.commit()
            check(ts == 3, f"post-torn new commit ts {ts}")
            st.close()
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            check(ro.scan() == [("a", "1"), ("b", "2"), ("c", "3")],
                  "reopen after torn+commit wrong")
            ro.abort()
            tx = st2.begin(); tx.put("d", "4"); check(tx.commit() == 4, "ts4")
            st2.close()
            details.append("torn_then_new_commits:ok")

        # 8) multiple checkpoints + active tx + reopen
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            st = MVCCStore(p)
            tx = st.begin(); tx.put("a", "1"); check(tx.commit() == 1, "c1")
            open_tx = st.begin()
            check(open_tx.get("a") == "1", "open sees a")
            tx = st.begin(); tx.put("b", "2"); check(tx.commit() == 2, "c2")
            st.checkpoint()
            check(open_tx.get("a") == "1" and open_tx.get("b") is None,
                  "active tx disturbed by checkpoint")
            tx = st.begin(); tx.put("c", "3"); check(tx.commit() == 3, "c3")
            st.checkpoint()
            check(open_tx.scan() == [("a", "1")], "active tx scan after ckpt")
            open_tx.commit()  # readonly commit ts4
            tx = st.begin(); tx.put("d", "4"); check(tx.commit() == 5, "c5")
            st.close()
            # file should be snapshot ts4 + commit ts5
            raw = open(p, "rb").read()
            recs = []
            off = 0
            while off < len(raw):
                ln = struct.unpack(">I", raw[off + 4:off + 8])[0]
                payload = raw[off + 12:off + 12 + ln]
                recs.append(json.loads(payload.decode("utf-8")))
                off += 12 + ln
            check(len(recs) == 3 and recs[0]["kind"] == "snapshot"
                  and recs[0]["ts"] == 3 and recs[1]["kind"] == "commit"
                  and recs[1]["ts"] == 4 and recs[1]["ops"] == []
                  and recs[2]["kind"] == "commit" and recs[2]["ts"] == 5,
                  f"checkpoint file layout wrong: {[(r.get('kind'), r.get('ts')) for r in recs]}")
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            check(dict(ro.scan()) == {"a": "1", "b": "2", "c": "3", "d": "4"},
                  "checkpoint reopen state wrong")
            ro.abort()
            tx = st2.begin(); tx.put("e", "5")
            check(tx.commit() == 6, "ts after checkpoint reopen")
            st2.close()
            details.append("multi_checkpoint:ok")
        return "; ".join(details)

    # ------------------------------------------------------------------
    def t2_wal_commit_failure():
        # Both candidates expose only the public constructor/commit API, and
        # differ in WAL handle management (one keeps a persistent handle, the
        # other opens the WAL per commit).  Inject the fault at the common
        # public OS boundary - os.fsync - so the test is symmetric and makes
        # no assumption about private attributes.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            st = MVCCStore(p)
            tx = st.begin(); tx.put("base", "0"); t1 = tx.commit()
            check(t1 == 1, "baseline ts")
            tx = st.begin(); tx.put("a", "1")
            fsync_calls = {"n": 0}
            real_fsync = os.fsync
            def failing_fsync(fd):
                fsync_calls["n"] += 1
                raise OSError("simulated disk full")
            os.fsync = failing_fsync
            try:
                expect_raises(OSError, tx.commit, "commit with failing fsync")
            finally:
                os.fsync = real_fsync
            check(fsync_calls["n"] >= 1,
                  "commit did not call os.fsync through the WAL path")
            # failed tx closed
            expect_raises(TransactionClosedError, lambda: tx.get("a"),
                          "failed tx not closed")
            # database must have no side effects
            probe = st.begin(read_only=True)
            check(probe.get("a") is None, "failed commit leaked write to db")
            check(probe.get("base") == "0", "failed commit disturbed db")
            probe.abort()
            # timestamp must not have been consumed by the failed commit
            tx2 = st.begin(); tx2.put("b", "2")
            ts2 = tx2.commit()
            check(ts2 == 2,
                  f"failed commit consumed a commit timestamp: next ts={ts2}, expected 2")
            # WAL frames on disk must contain only successful commits
            st.close()
            st2 = MVCCStore(p)
            ro = st2.begin(read_only=True)
            state = dict(ro.scan())
            ro.abort()
            check("a" not in state and state.get("base") == "0"
                  and state.get("b") == "2",
                  f"reopened state after failed commit wrong: {state}")
            # next commit ts after reopen
            tx3 = st2.begin(); tx3.put("c", "2" if False else "3")
            ts3 = tx3.commit()
            st2.close()
            return (f"next_ts_after_failed_commit={ts2} (expected 2), "
                    f"reopen_next_ts={ts3} (expected 3), state={state}")

    # ------------------------------------------------------------------
    def t2_gc_interleaved():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            st = MVCCStore(p)
            tx = st.begin(); tx.put("a", "1"); check(tx.commit() == 1, "ts1")
            r1 = st.begin(read_only=True)  # snapshot 1
            tx = st.begin(); tx.put("a", "2"); tx.put("b", "1")
            check(tx.commit() == 2, "ts2")
            tx = st.begin(); tx.put("a", "3"); check(tx.commit() == 3, "ts3")
            tx = st.begin(); tx.delete("a"); check(tx.commit() == 4, "ts4 delete")
            tx = st.begin(); tx.put("a", "4"); check(tx.commit() == 5, "ts5")
            r2 = st.begin(read_only=True)  # snapshot 5
            wal_before = open(p, "rb").read()
            g1 = st.gc()
            check(g1 == 0, f"gc with oldest snapshot 1 removed {g1}")
            check(r1.get("a") == "1" and r1.get("b") is None, "r1 view 1")
            check(r2.get("a") == "4" and r2.get("b") == "1", "r2 view 1")
            check(open(p, "rb").read() == wal_before, "gc modified WAL")
            # a new write after r2 begins
            tx = st.begin(); tx.put("a", "5"); check(tx.commit() == 6, "ts6")
            check(r1.get("a") == "1", "r1 view after ts6")
            check(r2.get("a") == "4", "r2 view after ts6")
            wal_before = open(p, "rb").read()
            g2 = st.gc()
            check(g2 == 0, f"gc with r1 still active removed {g2}")
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (g2)")
            # close r1: oldest snapshot now 5. For a chain [6,5,4,3,2,1]:
            # anchor = ts5 -> keep ts6,ts5 -> remove ts4(delete),ts3,ts2,ts1 = 4
            r1.abort()
            g3 = st.gc()
            check(g3 == 4, f"gc after r1 close expected 4 removed, got {g3}")
            check(r2.get("a") == "4" and r2.get("b") == "1",
                  "r2 view after gc3")
            # tombstones: delete b, keep reader r2 (snapshot 5 still sees b=1)
            tx = st.begin(); tx.delete("b"); check(tx.commit() == 7, "ts7")
            wal_before = open(p, "rb").read()
            g4 = st.gc()
            check(g4 == 0, f"gc with reader should remove 0, got {g4}")
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (g4)")
            check(r2.get("b") == "1", "r2 lost b before delete commit")
            check(r2.get("a") == "4", "r2 a wrong")
            r2.abort()
            # no active: oldest=last=7. chain a [6:5,5:4] anchor ts6 idx => remove ts5 =1
            # chain b [7:None,3:1] anchor ts7 => remove ts3 =1
            wal_before = open(p, "rb").read()
            g5 = st.gc()
            check(g5 == 2, f"gc after all closed expected 2, got {g5}")
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (g5)")
            # logic view unchanged, tombstone remains invisible
            ro = st.begin(read_only=True)
            check(ro.get("a") == "5" and ro.get("b") is None,
                  "final gc view wrong")
            check(ro.scan() == [("a", "5")], "final scan wrong")
            ro.abort()
            check(open(p, "rb").read() == wal_before,
                  "gc modified WAL bytes (later)")
            st.close()
            # reopen after gc sees same state
            st2 = MVCCStore(p)
            ro2 = st2.begin(read_only=True)
            check(dict(ro2.scan()) == {"a": "5"}, "reopen after gc wrong")
            ro2.abort(); st2.close()
        return "gc counts 0,0,4,0,2; readers and tombstones preserved; WAL untouched"

    # ------------------------------------------------------------------
    def t2_closed_edges():
        store = MVCCStore()
        tx = store.begin()
        tx.put("a", "1")
        ts = tx.commit()
        # ops after commit raise
        for fn, name in [
            (lambda: tx.get("a"), "get"),
            (lambda: tx.put("a", "2"), "put"),
            (lambda: tx.delete("a"), "delete"),
            (lambda: tx.scan(), "scan"),
            (lambda: tx.savepoint("s"), "savepoint"),
            (lambda: tx.rollback_to("s"), "rollback"),
            (lambda: tx.release_savepoint("s"), "release"),
            (lambda: tx.commit(), "commit"),
            (lambda: tx.abort(), "abort-after-commit"),
        ]:
            expect_raises(TransactionClosedError, fn, f"committed {name}")
        # abort idempotent
        t2 = store.begin()
        t2.put("z", "1")
        t2.abort(); t2.abort()
        for fn, name in [
            (lambda: t2.get("z"), "get"),
            (lambda: t2.commit(), "commit"),
        ]:
            expect_raises(TransactionClosedError, fn, f"aborted {name}")
        # read-only put/delete ValueError no mutation
        ro = store.begin(read_only=True)
        expect_raises(ValueError, lambda: ro.put("a", "2"), "ro put")
        expect_raises(ValueError, lambda: ro.delete("a"), "ro delete")
        check(ro.get("a") == "1", "ro read after rejected write")
        ro.savepoint("s")
        ro.release_savepoint("s")
        ro.commit()
        # failed commit closes tx
        a = store.begin(); b = store.begin()
        a.get("a"); a.put("a", "2")
        b.get("a"); b.put("a", "3")
        a.commit()
        expect_raises(WriteConflictError, b.commit, "ww conflict")
        expect_raises(TransactionClosedError, lambda: b.get("a"),
                      "failed-commit tx not closed")
        b.abort()  # aborted commit failure -> idempotent no-op
        # store close marks active tx closed (all ops incl abort raise)
        active = store.begin()
        active.put("live", "1")
        ro_active = store.begin(read_only=True)
        store.close()
        store.close()  # idempotent
        for fn, name in [
            (lambda: active.get("live"), "get"),
            (lambda: active.put("k", "v"), "put"),
            (lambda: active.scan(), "scan"),
            (lambda: active.commit(), "commit"),
        ]:
            expect_raises(TransactionClosedError, fn, f"closed-store {name}")
        expect_raises(TransactionClosedError, lambda: active.abort(),
                      "abort on tx closed by store.close must raise")
        expect_raises(TransactionClosedError, lambda: ro_active.scan(),
                      "ro scan after store close")
        expect_raises(TransactionClosedError, lambda: store.begin(),
                      "begin after close")
        expect_raises(TransactionClosedError, lambda: store.gc(),
                      "gc after close")
        expect_raises(TransactionClosedError, lambda: store.checkpoint(),
                      "checkpoint after close")
        return "closed/committed/aborted/store-closed semantics ok"

    # ------------------------------------------------------------------
    def t2_threads_mvcc():
        # 8 threads x 60 disjoint tx
        store = MVCCStore()
        errors = []
        elock = threading.Lock()
        commits = []
        cl = threading.Lock()

        def worker(tid):
            try:
                for i in range(60):
                    tx = store.begin()
                    tx.put(f"w{tid}-{i}", str(i))
                    tx.get(f"w{tid}-{i}")
                    tx.scan(f"w{tid}-", f"w{tid}.")
                    ts = tx.commit()
                    with cl:
                        commits.append(ts)
            except BaseException as exc:  # noqa: BLE001
                with elock:
                    errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        elapsed = time.perf_counter() - t0
        check(not errors, f"disjoint thread errors {errors[:3]}")
        check(len(commits) == 480 and len(set(commits)) == 480,
              f"disjoint commits {len(commits)}/{len(set(commits))}")
        store.close()

        # counter increment with retries: no lost updates
        cstore = MVCCStore()
        init_store(cstore, {"counter": "0"})
        per_thread = 25
        successes = []
        sl = threading.Lock()

        def inc_worker(tid):
            done = 0
            attempts = 0
            while done < per_thread and attempts < 500:
                attempts += 1
                tx = cstore.begin()
                cur = int(tx.get("counter"))
                tx.put("counter", str(cur + 1))
                try:
                    tx.commit()
                    done += 1
                    with sl:
                        successes.append(1)
                except SerializationError:
                    pass

        threads = [threading.Thread(target=inc_worker, args=(i,)) for i in range(8)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90)
        inc_elapsed = time.perf_counter() - t0
        ro = cstore.begin(read_only=True)
        final = int(ro.get("counter"))
        ro.abort()
        cstore.close()
        check(len(successes) == 8 * per_thread,
              f"counter incomplete {len(successes)}/{8 * per_thread}")
        check(final == len(successes),
              f"lost update: final={final} successes={len(successes)}")

        # concurrent WAL commits + reopen
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = os.path.join(td, "w.log")
            wst = MVCCStore(p)
            werrs = []
            wcommits = []
            wl = threading.Lock()
            def wworker(tid):
                try:
                    for i in range(4):
                        tx = wst.begin()
                        tx.put(f"tw{tid}-{i}", str(i))
                        ts = tx.commit()
                        with wl:
                            wcommits.append(ts)
                except BaseException as exc:  # noqa: BLE001
                    with wl:
                        werrs.append(repr(exc))
            th = [threading.Thread(target=wworker, args=(i,)) for i in range(4)]
            for t in th:
                t.start()
            for t in th:
                t.join(timeout=60)
            check(not werrs, f"wal thread errors {werrs}")
            check(len(wcommits) == 16 and len(set(wcommits)) == 16,
                  f"wal ts unique failed {wcommits}")
            wst.close()
            wst2 = MVCCStore(p)
            ro = wst2.begin(read_only=True)
            keys = dict(ro.scan())
            ro.abort(); wst2.close()
            check(len(keys) == 16, f"wal reopen lost keys: {len(keys)}")
        return (f"480 disjoint commits in {elapsed:.2f}s; counter "
                f"{final}/{len(successes)} in {inc_elapsed:.2f}s; 16 WAL commits ok")

    funcs = [
        ("t2_four_five_tx_cycles", t2_four_five_tx_cycles),
        ("t2_phantoms_mixed_delete", t2_phantoms_mixed_delete),
        ("t2_savepoint_ssi", t2_savepoint_ssi),
        ("t2_liveness_200", t2_liveness_200),
        ("t2_perf_10k", t2_perf_10k),
        ("t2_wal_edges", t2_wal_edges),
        ("t2_wal_commit_failure", t2_wal_commit_failure),
        ("t2_gc_interleaved", t2_gc_interleaved),
        ("t2_closed_edges", t2_closed_edges),
        ("t2_threads_mvcc", t2_threads_mvcc),
    ]
    return funcs


PER_TEST_TIMEOUT_S = 20.0


def _execute_one(tests, name):
    for test_name, fn in tests:
        if test_name != name:
            continue
        t0 = time.perf_counter()
        try:
            result = fn()
            dt = time.perf_counter() - t0
            print(f"[PASS] {name} ({dt:.2f}s) :: {result}")
            return 0
        except BaseException as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            tb = traceback.format_exc(limit=4)
            print(f"[FAIL] {name} ({dt:.2f}s) :: {type(exc).__name__}: {exc}")
            print("       " + tb.replace("\n", "\n       "))
            return 1
    print(f"[FAIL] {name} :: unknown test")
    return 2


def main():
    import subprocess

    args = list(sys.argv[1:])
    one_name = None
    if "--one" in args:
        i = args.index("--one")
        if i + 1 >= len(args):
            print("usage: extra_torture_tests.py <candidate_dir> [--one NAME]")
            sys.exit(2)
        one_name = args[i + 1]
        del args[i:i + 2]
    if args and args[0] == "--dir":
        args = args[1:]
    if len(args) != 1:
        print("usage: extra_torture_tests.py [--dir] <candidate_dir> [--one NAME]")
        sys.exit(2)
    cand = os.path.abspath(args[0])
    models, store, scheduler, mvcc = _load_candidate(cand)
    tests = make_t1_tests(models, store, scheduler) + make_t2_tests(mvcc)

    if one_name is not None:
        sys.exit(_execute_one(tests, one_name))

    passed = 0
    failed = 0
    timed_out = 0
    for name, _fn in tests:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), cand, "--one", name],
                capture_output=True,
                text=True,
                timeout=PER_TEST_TIMEOUT_S,
                cwd=BASE,
            )
        except subprocess.TimeoutExpired as exc:
            dt = time.perf_counter() - t0
            print(f"[TIMEOUT] {name} ({dt:.2f}s) :: exceeded "
                  f"{PER_TEST_TIMEOUT_S:.0f}s per-test timeout")
            out = exc.stdout or ""
            err = exc.stderr or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
            if out.strip():
                print("       " + out.strip().replace("\n", "\n       "))
            if err.strip():
                print("       " + err.strip().replace("\n", "\n       "))
            timed_out += 1
            continue
        dt = time.perf_counter() - t0
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if out:
            print(out)
        if err:
            print("       [stderr] " + err.replace("\n", "\n       "))
        if proc.returncode == 0:
            passed += 1
        else:
            failed += 1
    total = passed + failed + timed_out
    print(f"SUMMARY[{cand}] passed={passed} failed={failed} "
          f"timeout={timed_out} total={total}")


if __name__ == "__main__":
    main()
