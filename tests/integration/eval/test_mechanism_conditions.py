"""Run every registered condition against the same task with offline model responses."""

from pathlib import Path
from typing import Any

import pytest

from oasis.api.schemas import TeamConfigModel
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.condition_audit import audit_condition
from oasis.eval.runner import BenchmarkRunner
from oasis.eval.study_design import ARMS, DESIGN
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget

ANSWER = "Notify the incident lead."


class Responses(FakeLLM):
    def complete(
        self, model: str, messages: list[dict[str, Any]], temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        prompt = messages[0]["content"]
        if temperature:
            content = ANSWER
        elif "support-triage-v0" in prompt:
            content = '{"factuality":0.2,"adherence":0.2,"completeness":0.2}'
        elif "Use seek_experts_help once" in prompt:
            content = '{"group_name":"triage","building_task":"Incident","execution_task":"Review the outage"}'
        elif "Suggest no more than" in prompt:
            content = "Operations_Expert,Review_Expert"
        elif "Expert name" in prompt:
            content = "Review the incident and check the answer."
        elif "summarize the conversation history" in prompt:
            content = "Experts agreed on the escalation."
        else:
            content = '{"mvts":1,"subtasks":["Triage outage"],"rationale":"One operator can handle this."}'
        self.script(model=model, messages=messages, temperature=temperature, response={"content": content})
        return super().complete(model, messages, temperature, tool_schema)


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[BenchmarkRunner, TaskRecord]:
    path = tmp_path / "conditions.db"
    apply_migrations(path)
    db = Database(path)
    task = TaskRecord(
        task_id="incident", domain="support_triage", split="eval", source="authored",
        statement="Triage the checkout outage", reference_answer=ANSWER,
    )
    db.insert_task(task)
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.2)
    return BenchmarkRunner(db, cache_dir=tmp_path / "cache", fake_llm=Responses()), task


@pytest.mark.asyncio
async def test_all_registered_arms_and_separate_planner(case: tuple[BenchmarkRunner, TaskRecord]) -> None:
    runner, task = case
    db = runner.db
    results = await runner.run_matrix(
        [task], arms=[name for name in ARMS if name != "captainagent"], concurrency=2, job_id="study",
    )
    results.extend(await runner.run_matrix([task], arms=["captainagent"], framework="autogen", job_id="ag2"))
    assert {row.arm for row in results} == ARMS.keys()
    for run in results:
        assert run.status == "completed", (run.arm, run.status_detail)
        assert run.quality_composite == 1.0
        assert run.manifest["mechanisms"] == ARMS[run.arm].model_dump()
        team = db.get_team_config(run.run_id)
        assert team is not None
        outputs = db.get_agent_outputs(run.run_id)
        assert len(outputs) == team.team_size * run.manifest["turns_per_slot"]
        assert len(db.get_budget_events(run.run_id)) == run.total_calls
        assert bool(db.get_scores_for_run(run.run_id)) == ARMS[run.arm].monitoring
        assert bool(db.get_replacement_events(run.run_id)) == ARMS[run.arm].replacement
        if run.arm in DESIGN.factorial or run.arm == "tce_rbe_monitor":
            assert run.manifest["turns_per_slot"] == 6
        if run.arm == "captainagent":
            assert team.topology == "ag2_captainagent" and run.supervision_tokens > 0
            assert TeamConfigModel(topology=team.topology, team_size=team.team_size).topology == team.topology
            assert [row.role for row in db.get_agent_instances(run.run_id)] == [
                "captain", "Operations_Expert", "Review_Expert",
            ]
            assert outputs[-1].agent_id == db.get_agent_instances(run.run_id)[0].agent_id
    planned, = await runner.run_matrix([task], arms=["tce_only"], estimator="llm_planner", job_id="planner")
    assert planned.status == "completed" and planned.manifest["comparison"] == "planner"
    assert planned.supervision_tokens > 0
    with pytest.raises(ValueError, match="separate tce_only"):
        await runner.run_matrix([task], arms=["tce_only", "full"], estimator="llm_planner")


@pytest.mark.asyncio
async def test_captain_replay_and_denied_nested_call(case: tuple[BenchmarkRunner, TaskRecord]) -> None:
    runner, task = case
    live = await runner.run_task(task, arm="captainagent", framework="autogen")
    assert live.status == "completed", live.status_detail
    replay = await BenchmarkRunner(runner.db, cache_dir=runner.cache_dir, mode="replay").run_task(
        task, arm="captainagent", framework="autogen",
    )
    assert replay.status == "completed" and replay.quality_composite == live.quality_composite
    assert replay.total_calls == live.total_calls and replay.total_cost_usd == live.total_cost_usd
    stopped = await runner.run_task(
        task, arm="captainagent", framework="autogen",
        budget=Budget(max_tokens=200000, max_cost_usd=0.75, max_wall_seconds=300, max_calls=2),
    )
    assert stopped.status == "halted_budget" and stopped.total_calls == 2
    assert runner.db.get_budget_events(stopped.run_id)[-1].action == "halt"
    assert not runner.db.get_agent_outputs(stopped.run_id)


@pytest.mark.asyncio
async def test_invalid_captain_response_cannot_fall_back_to_a_fixed_agent(
    case: tuple[BenchmarkRunner, TaskRecord],
) -> None:
    runner, task = case
    runner.fake_llm = FakeLLM()
    run = await runner.run_task(task, arm="captainagent", framework="autogen")
    assert run.status == "failed" and run.total_calls == 1
    assert run.quality_composite is None and runner.db.get_team_config(run.run_id) is None
    assert not runner.db.get_agent_outputs(run.run_id)
    assert len(runner.db.get_budget_events(run.run_id)) == 1


@pytest.mark.asyncio
async def test_audit_rejects_forbidden_and_missing_events(
    case: tuple[BenchmarkRunner, TaskRecord], monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, task = case
    db = runner.db
    run, = await runner.run_matrix([task], arms=["vanilla_fixed"])
    assert run.status == "completed"
    events = db.get_budget_events(run.run_id)
    with monkeypatch.context() as patch:
        patch.setattr(db, "get_budget_events", lambda key: [row.model_copy(update={"action": "downgrade"}) for row in events])
        with pytest.raises(ValueError, match="Forbidden budget adaptation"):
            audit_condition(db, run, calls=run.total_calls)
    run, = await runner.run_matrix([task], arms=["monitor_only"])
    assert run.status == "completed"
    original = db.get_decisions
    for missing, message in (("monitor_scored", "Missing monitor"), ("flag_agent", "sustained breach")):
        with monkeypatch.context() as patch:
            patch.setattr(db, "get_decisions", lambda key, exclude=missing: [row for row in original(key) if row.decision != exclude])
            with pytest.raises(ValueError, match=message):
                audit_condition(db, run, calls=run.total_calls)


@pytest.mark.asyncio
async def test_native_boundary_condition(case: tuple[BenchmarkRunner, TaskRecord]) -> None:
    runner, task = case
    run, = await runner.run_matrix([task], arms=["rtpm_re"], framework="autogen")
    assert run.status == "completed", run.status_detail
    swaps = runner.db.get_replacement_events(run.run_id)
    applied = [row for row in swaps if row.outcome == "executed"]
    assert applied and all(row.swap_mode == "boundary" for row in applied)
    assert any(row.outcome == "denied_cap" for row in swaps)
