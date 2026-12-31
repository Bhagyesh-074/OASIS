"""Integration tests for Step 44: real-runner fixed-size oracle sweep and safe resume."""

from __future__ import annotations

from pathlib import Path

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.eval.oracle_sweep import (
    OracleSweepConfig,
    SQLiteSweepStore,
    oracle_sweep_config_id,
    run_oracle_sweep,
)
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget


def _env(tmp_path: Path) -> tuple[Database, BenchmarkRunner, TaskRecord]:
    db_file = tmp_path / "oracle_runner.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="oracle-fx-1",
        domain="support_triage",
        source="authored",
        statement="Triage this production checkout timeout incident.",
        reference_answer="Fake response.",
        split="eval",
    )
    db.insert_task(task)
    runner = BenchmarkRunner(
        db=db,
        concurrency=4,
        mode="live",
        cache_dir=tmp_path / "cache",
        fake_llm=FakeLLM(),
    )
    return db, runner, task


@pytest.mark.asyncio
async def test_oracle_sweep_runs_15_valid_cells_without_adaptation_or_memory(
    tmp_path: Path,
) -> None:
    db, runner, task = _env(tmp_path)
    cfg = OracleSweepConfig(k_values=[1, 2, 3, 4, 5], seeds=[1, 2, 3], concurrency=4)
    outcome = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-full")

    assert outcome.report.completed == 15
    assert outcome.report.failed == []
    assert outcome.infeasible == ()
    assert outcome.summary.incomplete == []
    assert task.task_id in outcome.summary

    rows = db.get_oracle_sweep("sweep-full")
    assert len(rows) == 15
    assert {(row.k, row.seed) for row in rows} == {(k, s) for k in range(1, 6) for s in (1, 2, 3)}

    runs = db.list_runs(job_id="sweep-full", arm="oracle")
    assert len(runs) == 15
    for run in runs:
        assert run.status == "completed"
        assert run.oracle_k is not None
        assert run.manifest["oracle_config_id"] == outcome.config_id
        assert run.manifest["turns_per_slot"] == 6
        assert run.manifest["use_memory"] is False
        assert run.manifest["memory_scope"] is None
        assert run.manifest["mechanisms"] == {
            "sizing": False,
            "adaptation": False,
            "monitoring": False,
            "replacement": False,
        }
        team = db.get_team_config(run.run_id)
        assert team is not None
        assert team.origin == "oracle"
        assert team.team_size == run.oracle_k
        assert len(db.get_agent_instances(run.run_id)) == run.oracle_k
        assert len(db.get_agent_outputs(run.run_id)) == run.oracle_k * 6
        assert db.get_scores_for_run(run.run_id) == []
        assert db.get_replacement_events(run.run_id) == []
        decisions = db.get_decisions(run.run_id)
        assert not any(d.component in ("TCE", "RE", "CM") for d in decisions)
        assert not any(d.decision.startswith("reduce_") for d in decisions)
        assert db.memory_candidates(run.run_id) == []

    # Re-running the same sweep skips all 15 completed cells without new runs.
    resumed = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-full")
    assert resumed.report.skipped_existing == 15
    assert resumed.report.completed == 0
    assert len(db.list_runs(job_id="sweep-full", arm="oracle")) == 15


@pytest.mark.asyncio
async def test_oracle_sweep_marks_oversized_cell_infeasible_without_resizing(
    tmp_path: Path,
) -> None:
    db, runner, task = _env(tmp_path)
    # Allows k=1 (15k tokens, 6 calls) and k=2 (30k tokens, 12 calls), rejects k=3 (45k tokens).
    tight = Budget(max_tokens=35000, max_cost_usd=0.50, max_wall_seconds=120.0, max_calls=20)
    cfg = OracleSweepConfig(k_values=[1, 2, 3], seeds=[1], max_retries=2, concurrency=1)

    outcome = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-tight", budget=tight)

    assert outcome.report.completed == 2
    assert outcome.report.retried == 0
    assert len(outcome.infeasible) == 1
    assert outcome.infeasible[0][:3] == (task.task_id, 3, 1)
    assert outcome.summary.incomplete == [task.task_id]

    runs = db.list_runs(job_id="sweep-tight", arm="oracle")
    assert len(runs) == 3  # No wasted retries for infeasible cell.
    k3_run = next(r for r in runs if r.oracle_k == 3)
    assert k3_run.status == "halted_budget"
    assert k3_run.total_calls == 0
    assert db.get_team_config(k3_run.run_id) is None
    decisions = db.get_decisions(k3_run.run_id)
    assert any(d.decision == "oracle_infeasible" and d.justification.strip() for d in decisions)
    assert not any(d.decision.startswith("reduce_") for d in decisions)


@pytest.mark.asyncio
async def test_oracle_sweep_resumes_after_failure_and_keeps_prior_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner, task = _env(tmp_path)
    cfg = OracleSweepConfig(k_values=[1, 2, 3, 4, 5], seeds=[1, 2, 3], max_retries=0, concurrency=2)
    import oasis.eval.runner as runner_mod

    original_audit = runner_mod.audit_condition
    fail_once = True

    def rejecting_audit(audit_db, run, *, calls: int) -> None:
        nonlocal fail_once
        if fail_once and run.oracle_k == 4 and run.seed == 2:
            fail_once = False
            raise ValueError("injected condition audit rejection")
        original_audit(audit_db, run, calls=calls)

    monkeypatch.setattr(runner_mod, "audit_condition", rejecting_audit)
    first = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-resume")
    assert first.report.completed == 14
    assert len(first.report.failed) == 1
    assert first.report.failed[0] == (task.task_id, 4, 2)
    assert first.summary.incomplete == [task.task_id]

    # Resume runs only the missing cell and preserves the failed/rejected attempt.
    second = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-resume")
    assert second.report.skipped_existing == 14
    assert second.report.completed == 1
    assert second.report.failed == []
    assert second.summary.incomplete == []
    assert len(db.get_oracle_sweep("sweep-resume")) == 15

    # The failed attempt is still preserved in SQLite alongside the 15 completions.
    runs = db.list_runs(job_id="sweep-resume", arm="oracle")
    assert len(runs) == 16
    failed_runs = [r for r in runs if r.status == "failed"]
    assert len(failed_runs) == 1
    assert failed_runs[0].oracle_k == 4 and failed_runs[0].seed == 2
    completed_k4_s2 = next(
        r for r in runs if r.oracle_k == 4 and r.seed == 2 and r.status == "completed"
    )
    assert completed_k4_s2.retry_of_run_id == failed_runs[0].run_id


@pytest.mark.asyncio
async def test_oracle_sweep_rejects_mismatched_manifest_active_run_and_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner, task = _env(tmp_path)
    cfg = OracleSweepConfig(k_values=[1], seeds=[1])
    budget = Budget(max_tokens=200000, max_cost_usd=0.75, max_wall_seconds=300.0, max_calls=60)
    await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-guard", budget=budget)

    # Changed tolerance or budget or model pin must refuse to resume into the same sweep_id.
    with pytest.raises(ValueError, match="manifest mismatch"):
        await run_oracle_sweep(
            runner, [task], OracleSweepConfig(k_values=[1], seeds=[1], tolerance=0.05),
            sweep_id="sweep-guard", budget=budget,
        )
    with pytest.raises(ValueError, match="manifest mismatch"):
        await run_oracle_sweep(
            runner, [task], cfg, sweep_id="sweep-guard",
            budget=Budget(max_tokens=199999, max_cost_usd=0.75, max_wall_seconds=300.0, max_calls=60),
        )
    cid_default = oracle_sweep_config_id("sweep-guard", cfg, budget=budget, framework="langgraph", mode="live")
    monkeypatch.setenv("OASIS_MODEL_DEFAULT", "gpt-4o-2024-11-20")
    cid_changed = oracle_sweep_config_id("sweep-guard", cfg, budget=budget, framework="langgraph", mode="live")
    assert cid_default != cid_changed
    with pytest.raises(ValueError, match="manifest mismatch"):
        await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-guard", budget=budget)
    monkeypatch.delenv("OASIS_MODEL_DEFAULT", raising=False)

    # Active run in the sweep blocks resume.
    active_cid = oracle_sweep_config_id(
        "sweep-active", cfg, budget=budget, framework="langgraph", mode="live",
        provenance_class="synthetic",
    )
    active_run = RunRecord(
        run_id="active-oracle", task_id=task.task_id, job_id="sweep-active", arm="oracle",
        seed=1, framework="langgraph", mode="live", oracle_k=1, status="running",
        budget_json=budget.model_dump(),
        manifest_json={
            "oracle_config_id": active_cid,
            "provenance_class": "synthetic",
            "mechanisms": {"sizing": False, "adaptation": False, "monitoring": False, "replacement": False},
            "use_memory": False,
            "estimator": "heuristic",
            "turns_per_slot": 6,
        },
    )
    db.create_run(active_run)
    active_store = SQLiteSweepStore(
        db, "sweep-active", active_cid, cfg, framework="langgraph", mode="live",
        provenance_class="synthetic",
    )
    with pytest.raises(ValueError, match="active attempt"):
        active_store.latest_attempts()

    # Old/legacy run missing oracle_config_id is rejected on resume.
    old_run = RunRecord(
        run_id="legacy-oracle", task_id=task.task_id, job_id="sweep-old", arm="oracle",
        seed=1, framework="langgraph", mode="live", oracle_k=1, status="completed",
        budget_json=budget.model_dump(), manifest_json={},
    )
    db.create_run(old_run)
    with pytest.raises(ValueError, match="manifest mismatch"):
        await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-old", budget=budget)

    # Calibration task rejected (FR-3).
    calib = TaskRecord(
        task_id="oracle-calib", domain="support_triage", source="authored",
        statement="Calibration task.", split="calibration",
    )
    db.insert_task(calib)
    with pytest.raises(ValueError, match="FR-3"):
        await run_oracle_sweep(runner, [calib], cfg, sweep_id="sweep-calib", budget=budget)

    # Non-oracle run sharing sweep_id is rejected.
    non_oracle = RunRecord(
        run_id="wrong-arm", task_id=task.task_id, job_id="sweep-mixed-arm", arm="vanilla_fixed",
        seed=1, framework="langgraph", mode="live", status="completed",
        budget_json=budget.model_dump(), manifest_json={"oracle_config_id": cid_default},
    )
    db.create_run(non_oracle)
    with pytest.raises(ValueError, match="non-oracle run"):
        await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-mixed-arm", budget=budget)

    # Poisoned manifest (matching oracle_config_id, wrong use_memory/turns_per_slot) is rejected.
    poisoned_cid = oracle_sweep_config_id(
        "sweep-poison", cfg, budget=budget, framework="langgraph", mode="live",
        provenance_class="synthetic",
    )
    poisoned_run = RunRecord(
        run_id="poison-oracle", task_id=task.task_id, job_id="sweep-poison", arm="oracle",
        seed=1, framework="langgraph", mode="live", oracle_k=1, status="completed",
        budget_json=budget.model_dump(),
        manifest_json={
            "oracle_config_id": poisoned_cid,
            "provenance_class": "synthetic",
            "mechanisms": {"sizing": False, "adaptation": False, "monitoring": False, "replacement": False},
            "use_memory": True,
            "estimator": "heuristic",
            "turns_per_slot": 6,
        },
    )
    db.create_run(poisoned_run)
    with pytest.raises(ValueError, match="non-oracle mechanism, memory, estimator, or turn schedule"):
        await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-poison", budget=budget)

    # Drifted oracle_sweep.quality vs run.quality_composite is rejected.
    from oasis.db.models import OracleSweepRecord

    drifted_cid = oracle_sweep_config_id(
        "sweep-drift", cfg, budget=budget, framework="langgraph", mode="live",
        provenance_class="synthetic",
    )
    drifted_run = RunRecord(
        run_id="drift-oracle", task_id=task.task_id, job_id="sweep-drift", arm="oracle",
        seed=1, framework="langgraph", mode="live", oracle_k=1, status="completed",
        quality_composite=0.80,
        budget_json=budget.model_dump(),
        manifest_json={
            "oracle_config_id": drifted_cid,
            "provenance_class": "synthetic",
            "mechanisms": {"sizing": False, "adaptation": False, "monitoring": False, "replacement": False},
            "use_memory": False,
            "estimator": "heuristic",
            "turns_per_slot": 6,
        },
    )
    db.create_run(drifted_run)
    db.insert_oracle_sweep(
        OracleSweepRecord(
            task_id=task.task_id, k=1, seed=1, sweep_id="sweep-drift",
            run_id="drift-oracle", quality=0.95, cost_usd=0.01, tokens=10, wall_ms=5,
        )
    )
    with pytest.raises(ValueError, match="quality mismatch"):
        await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-drift", budget=budget)

    # Direct runner guards.
    with pytest.raises(ValueError, match="oracle_k"):
        await runner.run_task(task, arm="oracle")
    with pytest.raises(ValueError, match="oracle_k"):
        await runner.run_task(task, arm="oracle", oracle_k=6)
    with pytest.raises(ValueError, match="memory"):
        await runner.run_task(task, arm="oracle", oracle_k=1, use_memory=True)
    with pytest.raises(ValueError, match="estimator"):
        await runner.run_task(task, arm="oracle", oracle_k=1, estimator="llm_planner")
    with pytest.raises(ValueError, match="require the oracle arm"):
        await runner.run_task(task, arm="vanilla_fixed", oracle_k=2)
    with pytest.raises(ValueError, match="run_oracle_sweep"):
        await runner.run_matrix([task], arms=("oracle",))

    # Retry dropping oracle_config_id from non-None to None is rejected.
    completed_guard = next(r for r in db.list_runs(job_id="sweep-guard", arm="oracle"))
    with pytest.raises(ValueError, match="Retry mismatch for oracle configuration"):
        await runner.run_task(
            task, arm="oracle", seed=1, budget=budget, framework="langgraph",
            job_id="sweep-guard", oracle_k=1, retry_of_run_id=completed_guard.run_id,
            oracle_config_id=None,
        )


@pytest.mark.asyncio
async def test_oracle_sweep_stops_on_spend_ceiling_and_resumes_cleanly(tmp_path: Path) -> None:
    import unittest.mock

    from oasis.db.spend import Spend

    db, runner, task = _env(tmp_path)
    cfg = OracleSweepConfig(k_values=[1, 2], seeds=[1], concurrency=1, tranche_size=1)
    original_run_task = runner.run_task
    blocked = False

    def snapshot_with_trip(run_id: str = "") -> Spend:
        return Spend(actual=100 if blocked else 0, held=0, ceiling=100, run_used=0)

    async def trip_after_first(*args, **kwargs):
        nonlocal blocked
        res = await original_run_task(*args, **kwargs)
        blocked = True
        return res

    with (
        unittest.mock.patch.object(runner.spend, "snapshot", side_effect=snapshot_with_trip),
        unittest.mock.patch.object(runner, "run_task", side_effect=trip_after_first),
    ):
        stopped = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-spend")

    assert stopped.report.stopped_reason == "spend_ceiling_reached"
    assert stopped.report.completed == 1
    assert stopped.summary.incomplete == [task.task_id]

    resumed = await run_oracle_sweep(runner, [task], cfg, sweep_id="sweep-spend")
    assert resumed.report.skipped_existing == 1
    assert resumed.report.completed == 1
    assert resumed.summary.incomplete == []
    assert len(db.get_oracle_sweep("sweep-spend")) == 2


@pytest.mark.asyncio
async def test_oracle_sweep_supports_autogen_framework(tmp_path: Path) -> None:
    db, runner, task = _env(tmp_path)
    cfg = OracleSweepConfig(k_values=[1, 2], seeds=[1], concurrency=2)
    outcome = await run_oracle_sweep(
        runner, [task], cfg, sweep_id="sweep-autogen", framework="autogen",
    )
    assert outcome.report.completed == 2
    assert outcome.report.failed == []
    for run in db.list_runs(job_id="sweep-autogen", arm="oracle"):
        assert run.framework == "autogen"
        team = db.get_team_config(run.run_id)
        assert team is not None and team.origin == "oracle" and team.team_size == run.oracle_k
        assert len(db.get_agent_outputs(run.run_id)) == (run.oracle_k or 0) * 6
