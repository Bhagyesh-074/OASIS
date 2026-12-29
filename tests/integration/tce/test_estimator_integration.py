"""Run both estimators against identical inputs through the budgeted runner."""

import json
from pathlib import Path

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget
from oasis.tce.llm_planner import DEFAULT_MODEL, build_planner_messages
from oasis.tce.types import Estimate

INSTRUCTION = "Classify the outage. Then notify the incident lead."
DOMAIN = "support_triage"


@pytest.mark.asyncio
async def test_estimators_share_fixture_and_planner_accounts_for_supervision(tmp_path: Path) -> None:
    path = tmp_path / "estimate.db"
    apply_migrations(path)
    db = Database(path)
    task = TaskRecord(
        task_id="incident", domain=DOMAIN, split="eval", source="authored",
        statement=f"{INSTRUCTION}\n### CONTEXT\nPrivate incident notes",
    )
    db.insert_task(task)
    provider = FakeLLM()
    prompt_sha = provider.script(
        model=DEFAULT_MODEL, messages=build_planner_messages(INSTRUCTION, DOMAIN),
        response={"content": json.dumps({
            "mvts": 2, "subtasks": ["Classify the outage", "Then notify the incident lead"],
            "rationale": "The incident lead needs the classification.",
        }), "usage": {"prompt_tokens": 80, "completion_tokens": 20}, "cost_usd": 0.001},
    )
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    heuristic = await runner.run_task(task, arm="tce_rbe", use_memory=True)
    planned = await runner.run_task(task, arm="tce_rbe", use_memory=True, estimator="llm_planner")
    assert heuristic.status == planned.status == "completed"
    assert heuristic.supervision_tokens == 0 and planned.supervision_tokens == 100
    assert planned.supervision_cost_usd == pytest.approx(0.001)
    saved = Database(path)
    for run in (heuristic, planned):
        team = saved.get_team_config(run.run_id)
        assert team is not None and team.origin == "estimator"
        estimate = Estimate.model_validate_json(str(team.subscores_json))
        assert estimate.mvts == team.mvts_proposed
        assert set(estimate.subscores.model_dump()) == set(estimate.contributions.model_dump()) == set(estimate.weights)
        decisions = saved.get_decisions(run.run_id)
        assert decisions[0].decision == "retrieve_miss"
        (decision,) = [row for row in decisions if row.component == "TCE"]
        inputs = json.loads(decision.inputs_json)
        assert inputs["subscores"] == estimate.subscores.model_dump()
        assert inputs["contributions"] == estimate.contributions.model_dump()
        assert len(saved.get_budget_events(run.run_id)) == run.total_calls
        assert len(saved.get_agent_outputs(run.run_id)) == run.total_calls - int(run == planned)
        if run == planned:
            assert estimate.mvts == 2 and estimate.subscores.subtask_count == 2
            assert inputs["context_chars_excluded"] == len("Private incident notes")
            assert inputs["estimator"] == "llm_planner"
            assert json.loads(str(run.manifest_json))["estimator"] == "llm_planner"
            assert decision.justification == estimate.justification
    calls = [json.loads(line) for line in (tmp_path / "calls" / "runs.jsonl").read_text("utf8").splitlines()]
    (planning,) = [call for call in calls if call["purpose"] == "supervision"]
    assert planning["operation"] == "planning" and planning["prompt_sha"] == prompt_sha
    assert planning["call_id"] == inputs["call_id"] and planning["trigger_id"] == inputs["trigger_id"]
    assert "Private incident notes" not in json.dumps(planning["messages"])
    assert provider.call_count == heuristic.total_calls + planned.total_calls
    with pytest.raises(ValueError, match="estimator"):
        await runner.run_task(task, arm="tce_rbe", use_memory=True, retry_of_run_id=planned.run_id)

    reduced = await runner.run_task(
        task, arm="tce_rbe", estimator="llm_planner",
        budget=Budget(max_tokens=30000, max_cost_usd=1, max_wall_seconds=120, max_calls=20),
    )
    assert reduced.status == "completed"
    reduced_team = saved.get_team_config(reduced.run_id)
    assert reduced_team is not None and reduced_team.mvts_proposed == 2 and reduced_team.team_size == 1
    assert any(row.decision == "reduce_merge" for row in saved.get_decisions(reduced.run_id))
    assert reduced.total_calls == 2

    halted = await runner.run_task(
        task, arm="tce_only", estimator="llm_planner",
        budget=Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=120, max_calls=0),
    )
    assert halted.status == "halted_budget" and halted.total_calls == 0
    assert saved.get_team_config(halted.run_id) is None
    assert provider.call_count == heuristic.total_calls + planned.total_calls + reduced.total_calls
