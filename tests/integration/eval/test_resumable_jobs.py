"""Integration tests for Step 45: resumable matrix, detection, and memory jobs."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.taxonomy import FailureType, Severity
from oasis.eval.jobs import (
    JobSpec,
    h5_task_order,
    job_config_id,
    run_job,
    session_id_for,
)
from oasis.eval.runner import BenchmarkRunner, InjectionPlan
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget


class _ScriptedLLM(FakeLLM):
    """Offline FakeLLM returning valid L2 judge grades and matching reference answers."""

    def complete(
        self,
        model: str,
        messages: list[dict[str, object]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        result = super().complete(model, messages, temperature, tool_schema)
        prompt = " ".join(str(m.get("content", "")) for m in messages)
        if "support-triage-v0" in prompt:
            result["content"] = '{"factuality":0.9,"adherence":0.9,"completeness":0.9}'
        else:
            result["content"] = (
                "Fake response. Checkout latency root cause analysis and mitigation steps."
            )
        return result


def _make_env(tmp_path: Path, count: int = 5) -> tuple[Database, BenchmarkRunner, list[TaskRecord]]:
    db_file = tmp_path / "jobs_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    tasks: list[TaskRecord] = []
    for i in range(1, count + 1):
        task = TaskRecord(
            task_id=f"job-t{i}",
            domain="support_triage",
            source="authored",
            statement=f"Triage checkout latency incident number {i} and summarize the cause.",
            reference_answer="Fake response. Checkout latency root cause analysis and mitigation steps.",
            split="eval",
        )
        db.insert_task(task)
        tasks.append(task)
    runner = BenchmarkRunner(
        db=db,
        concurrency=4,
        mode="live",
        cache_dir=tmp_path / "cache",
        fake_llm=_ScriptedLLM(),
    )
    return db, runner, tasks


def _injection_plan() -> InjectionPlan:
    return InjectionPlan(
        config=InjectionConfig(
            enabled=True,
            rate=1.0,
            types=(FailureType.SILENT_TRUNCATION,),
            severity_weights={Severity.SUBTLE: 0.0, Severity.MODERATE: 0.0, Severity.GROSS: 1.0},
            min_tokens=1,
            min_truncation_chars=1,
            citation_patterns={"doi": True},
            sha256="test-injection-sha",
        ),
        off_topic_bank=("Unrelated gardening essay about pruning roses.",),
    )


@pytest.mark.asyncio
async def test_five_task_matrix_interrupt_and_resume_with_atomic_ledger(tmp_path: Path) -> None:
    db, runner, tasks = _make_env(tmp_path, count=5)
    progress = tmp_path / "matrix_ledger.json"
    spec = JobSpec(
        job_id="matrix-5",
        kind="matrix",
        task_ids=tuple(t.task_id for t in tasks),
        arms=("vanilla_fixed",),
        seeds=(1,),
        concurrency=1,
        tranche_size=2,
    )
    cancel_event = asyncio.Event()
    original_run_task = runner.run_task
    done_count = 0

    async def stop_after_two(*args, **kwargs):
        nonlocal done_count
        res = await original_run_task(*args, **kwargs)
        done_count += 1
        if done_count == 2:
            cancel_event.set()
        return res

    import unittest.mock

    with unittest.mock.patch.object(runner, "run_task", side_effect=stop_after_two):
        first = await run_job(
            runner, tasks, spec, progress_path=progress, cancel_event=cancel_event,
        )

    assert first.stopped_reason == "cancelled"
    assert len(first.scheduled) == 5
    assert len(first.succeeded) == 2
    assert len(first.pending) == 3
    assert len(first.halted) == 0 and len(first.failed) == 0
    assert progress.exists()
    assert not list(tmp_path.glob("*.tmp"))
    disk_first = json.loads(progress.read_text(encoding="utf-8"))
    assert disk_first["counts"]["succeeded"] == 2
    assert disk_first["counts"]["pending"] == 3

    # Resume finishes only the 3 remaining cells with zero duplicates.
    second = await run_job(runner, tasks, spec, progress_path=progress)
    assert second.stopped_reason is None
    assert len(second.scheduled) == 5
    assert len(second.succeeded) == 5
    assert len(second.pending) == 0
    assert len(second.halted) == 0 and len(second.failed) == 0
    assert len(second.attempts) == 5
    assert second.retried == 0
    assert len(db.list_runs(job_id="matrix-5")) == 5


@pytest.mark.asyncio
async def test_ledger_tracks_succeeded_halted_failed_pending_and_retried(tmp_path: Path) -> None:
    import unittest.mock

    import oasis.eval.runner as runner_mod

    _db, runner, tasks = _make_env(tmp_path, count=5)
    spec = JobSpec(
        job_id="matrix-outcomes",
        kind="matrix",
        task_ids=tuple(t.task_id for t in tasks),
        arms=("vanilla_fixed",),
        seeds=(1,),
        concurrency=1,
        max_retries=1,
    )
    original_audit = runner_mod.audit_condition
    original_run_task = runner.run_task
    retried_once = False

    def audit_with_failures(audit_db, run, *, calls: int) -> None:
        nonlocal retried_once
        if run.task_id == "job-t2" and not retried_once:
            retried_once = True
            raise ValueError("transient audit failure")
        if run.task_id == "job-t3":
            raise ValueError("permanent audit failure")
        original_audit(audit_db, run, calls=calls)

    async def halt_t4(task, *args, **kwargs):
        if task.task_id == "job-t4":
            tiny = Budget(max_tokens=100, max_cost_usd=0.001, max_wall_seconds=10.0, max_calls=1)
            return await original_run_task(task, *args, **{**kwargs, "budget": tiny})
        return await original_run_task(task, *args, **kwargs)

    with (
        unittest.mock.patch.object(runner_mod, "audit_condition", side_effect=audit_with_failures),
        unittest.mock.patch.object(runner, "run_task", side_effect=halt_t4),
    ):
        ledger = await run_job(runner, tasks, spec)

    assert len(ledger.scheduled) == 5
    # t1, t2 (after retry), t5 succeed; t4 halts; t3 fails permanently (2 attempts).
    assert {k[0] for k in ledger.succeeded} == {"job-t1", "job-t2", "job-t5"}
    assert {k[0] for k in ledger.halted} == {"job-t4"}
    assert {k[0] for k in ledger.failed} == {"job-t3"}
    assert len(ledger.pending) == 0
    assert ledger.retried == 2  # 1 retry for t2 + 1 retry for t3.
    assert len(ledger.attempts) == 7  # 5 initial + 2 retries.
    t2_attempts = [a for a in ledger.attempts if a.cell_key[0] == "job-t2"]
    assert [a.status for a in t2_attempts] == ["failed", "completed"]
    assert t2_attempts[1].retry_of_run_id == t2_attempts[0].run_id


@pytest.mark.asyncio
async def test_memory_job_h5_shuffled_isolated_sessions_and_safe_resume(tmp_path: Path) -> None:
    db, runner, tasks = _make_env(tmp_path, count=5)
    tids = tuple(t.task_id for t in tasks)
    expected_s1 = tuple(
        sorted(tids, key=lambda tid: (hashlib.sha256(f"h5:1:{tid}".encode()).hexdigest(), tid))
    )
    expected_s2 = tuple(
        sorted(tids, key=lambda tid: (hashlib.sha256(f"h5:2:{tid}".encode()).hexdigest(), tid))
    )
    assert h5_task_order(tids, 1) == expected_s1
    assert h5_task_order(tids, 2) == expected_s2
    assert expected_s1 != expected_s2

    spec = JobSpec(
        job_id="h5-mem",
        kind="memory",
        task_ids=tids,
        arms=("full",),
        seeds=(1,),
        memory_conditions=("cold", "warm"),
        concurrency=1,
    )
    cancel_event = asyncio.Event()
    original_run_task = runner.run_task
    count = 0

    async def stop_mid_session(*args, **kwargs):
        nonlocal count
        res = await original_run_task(*args, **kwargs)
        count += 1
        if count == 7:  # Finish all 5 cold + first 2 warm, interrupt before warm pos 2..4.
            cancel_event.set()
        return res

    import unittest.mock

    with unittest.mock.patch.object(runner, "run_task", side_effect=stop_mid_session):
        partial = await run_job(runner, tasks, spec, cancel_event=cancel_event)

    assert partial.stopped_reason == "cancelled"
    assert len(partial.succeeded) == 7
    assert len(partial.pending) == 3

    resumed = await run_job(runner, tasks, spec)
    assert len(resumed.succeeded) == 10
    assert len(resumed.pending) == 0

    runs = db.list_runs(job_id="h5-mem")
    assert len(runs) == 10
    cold_runs = [r for r in runs if r.memory_scope and r.memory_scope.condition == "cold"]
    warm_runs = [r for r in runs if r.memory_scope and r.memory_scope.condition == "warm"]
    assert len(cold_runs) == 5 and len(warm_runs) == 5
    cold_sid = session_id_for("h5-mem", 1, "full", "cold")
    warm_sid = session_id_for("h5-mem", 1, "full", "warm")
    assert cold_sid != warm_sid
    assert all(r.memory_scope.session_id == cold_sid for r in cold_runs if r.memory_scope)
    assert all(r.memory_scope.session_id == warm_sid for r in warm_runs if r.memory_scope)
    assert all(r.memory_scope.task_order == expected_s1 for r in runs if r.memory_scope)

    # Cold sessions never hit or store memory; warm session stores memories for later tasks
    # and only retrieves from strictly earlier positions in the same warm session.
    warm_by_id = {r.run_id: r for r in warm_runs}
    warm_memories = 0
    for run in cold_runs:
        decision_names = {d.decision for d in db.get_decisions(run.run_id)}
        assert "retrieve_seed_hit" not in decision_names
        assert db.memory_candidates(run.run_id) == []
    for run in warm_runs:
        warm_memories += len(db.memory_candidates(run.run_id))
        cur_pos = run.memory_scope.position if run.memory_scope else -1
        for dec in db.get_decisions(run.run_id):
            if dec.decision == "retrieve_seed_hit":
                payload = json.loads(dec.inputs_json) if isinstance(dec.inputs_json, str) else dec.inputs_json
                for source_id in payload.get("source_run_ids", []):
                    assert source_id in warm_by_id
                    src_scope = warm_by_id[source_id].memory_scope
                    assert src_scope is not None and src_scope.position < cur_pos
    assert warm_memories > 0


@pytest.mark.asyncio
async def test_detection_job_is_isolated_from_primary_quality_and_guards_mismatch(
    tmp_path: Path,
) -> None:
    db, runner, tasks = _make_env(tmp_path, count=5)
    tids = tuple(t.task_id for t in tasks)
    plan = _injection_plan()
    budget = Budget(max_tokens=200000, max_cost_usd=0.75, max_wall_seconds=300.0, max_calls=60)

    # Mixing guards: matrix/memory forbid injection; detection requires monitor_only + injection.
    matrix_spec = JobSpec(job_id="clean-matrix", kind="matrix", task_ids=tids, arms=("monitor_only",), seeds=(1,))
    with pytest.raises(ValueError, match="forbid failure injection"):
        await run_job(runner, tasks, matrix_spec, budget=budget, injection=plan)

    det_spec = JobSpec(job_id="det-5", kind="detection", task_ids=tids, arms=("monitor_only",), seeds=(1,))
    with pytest.raises(ValueError, match="enabled InjectionPlan"):
        await run_job(runner, tasks, det_spec, budget=budget)

    with pytest.raises(ValueError, match="monitor_only"):
        JobSpec(job_id="bad-det", kind="detection", task_ids=tids, arms=("vanilla_fixed",), seeds=(1,))

    det_ledger = await run_job(runner, tasks, det_spec, budget=budget, injection=plan)
    assert len(det_ledger.scheduled) == 5
    det_runs = db.list_runs(job_id="det-5")
    assert len(det_runs) == 5
    assert all(r.manifest.get("injection_enabled") is True for r in det_runs)
    assert any(db.get_injected_failures(r.run_id) for r in det_runs)

    # Reusing detection job_id as a primary matrix job or with changed off_topic_bank fails closed.
    reuse_spec = JobSpec(job_id="det-5", kind="matrix", task_ids=tids, arms=("monitor_only",), seeds=(1,))
    with pytest.raises(ValueError, match="manifest mismatch"):
        await run_job(runner, tasks, reuse_spec, budget=budget)
    changed_bank = InjectionPlan(
        config=plan.config,
        off_topic_bank=("Different off-topic essay bank.",),
    )
    with pytest.raises(ValueError, match="manifest mismatch"):
        await run_job(runner, tasks, det_spec, budget=budget, injection=changed_bank)

    # Wrong memory_scope on a full run fails closed on resume.
    mem_spec = JobSpec(
        job_id="mem-scope-guard", kind="memory", task_ids=(tasks[0].task_id,),
        arms=("full",), seeds=(1,), memory_conditions=("warm",),
    )
    mem_cid = job_config_id(mem_spec, budget=budget, mode="live", provenance_class="synthetic")
    db.create_run(
        RunRecord(
            run_id="wrong-scope-run", task_id=tasks[0].task_id, job_id="mem-scope-guard",
            arm="full", seed=1, framework="langgraph", mode="live", status="completed",
            budget_json=budget.model_dump(),
            manifest_json={
                "job_config_id": mem_cid,
                "job_kind": "memory",
                "provenance_class": "synthetic",
                "memory_scope": {
                    "session_id": "tampered-session",
                    "condition": "warm",
                    "position": 0,
                    "task_order": [tasks[0].task_id],
                },
            },
        )
    )
    with pytest.raises(ValueError, match="Memory scope mismatch"):
        await run_job(runner, [tasks[0]], mem_spec, budget=budget)

    # Active run in a job blocks resume.
    cid = job_config_id(matrix_spec, budget=budget, mode="live", provenance_class="synthetic")
    db.create_run(
        RunRecord(
            run_id="active-job-run", task_id=tasks[0].task_id, job_id="clean-matrix",
            arm="monitor_only", seed=1, framework="langgraph", mode="live", status="running",
            budget_json=budget.model_dump(),
            manifest_json={
                "job_config_id": cid,
                "job_kind": "matrix",
                "provenance_class": "synthetic",
            },
        )
    )
    with pytest.raises(ValueError, match="active attempt"):
        await run_job(runner, tasks, matrix_spec, budget=budget)

    # Calibration task rejected (FR-3).
    calib = TaskRecord(
        task_id="calib-j", domain="support_triage", source="authored",
        statement="Calibration example.", split="calibration",
    )
    db.insert_task(calib)
    calib_spec = JobSpec(job_id="calib-job", kind="matrix", task_ids=("calib-j",), arms=("vanilla_fixed",), seeds=(1,))
    with pytest.raises(ValueError, match="FR-3"):
        await run_job(runner, [calib], calib_spec, budget=budget)
