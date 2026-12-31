"""Integration tests for paired opportunities across runs and swaps (Step 40)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM
from oasis.opportunities import VERSION, Opportunity, pair_opportunities

ANSWER = "Notify the incident lead."


class ScriptedResponses(FakeLLM):
    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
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
            content = '{"mvts":1,"subtasks":["Triage"],"rationale":"One role."}'
        self.script(model=model, messages=messages, temperature=temperature, response={"content": content})
        return super().complete(model, messages, temperature, tool_schema)


def _escalation_draws(db: Database, run_id: str) -> dict[Opportunity, tuple[float | None, bool]]:
    out: dict[Opportunity, tuple[float | None, bool]] = {}
    for row in db.get_decisions(run_id):
        if row.decision not in ("escalate_l2", "skip_l2"):
            continue
        inputs = json.loads(row.inputs_json) if isinstance(row.inputs_json, str) else row.inputs_json
        version, seed, task_id, role, ordinal = json.loads(inputs["opportunity"])
        assert version == VERSION
        opp = Opportunity(seed, task_id, role, ordinal)
        out[opp] = (inputs.get("audit_draw"), inputs["audit_eligible"])
    return out


@pytest.mark.asyncio
async def test_paired_audit_draws_and_seed_controls_across_runs_and_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "paired.db"
    apply_migrations(db_path)
    db = Database(db_path)
    task = TaskRecord(
        task_id="paired_triage",
        domain="support_triage",
        split="eval",
        source="authored",
        statement="Triage checkout outage.",
        reference_answer=ANSWER,
    )
    db.insert_task(task)
    cache_dir = tmp_path / "cache"
    runner = BenchmarkRunner(db, cache_dir=cache_dir, fake_llm=ScriptedResponses())

    # First run: low L1 forces escalation (audit_eligible=False) on every turn, triggers swap in full.
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.2)
    full_run, = await runner.run_matrix([task], arms=["full"], seeds=[3], job_id="job_a")
    assert full_run.status == "completed", full_run.status_detail
    assert full_run.manifest["opportunity_version"] == VERSION
    assert any(event.outcome == "executed" for event in db.get_replacement_events(full_run.run_id))

    # Second run: high L1 on the same task and seed (different arm, different run_id, different team size).
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.95)
    monitor_run, = await runner.run_matrix([task], arms=["monitor_only"], seeds=[3], job_id="job_b")
    assert monitor_run.status == "completed", monitor_run.status_detail
    assert monitor_run.manifest["opportunity_version"] == VERSION

    draws_full = _escalation_draws(db, full_run.run_id)
    draws_mon = _escalation_draws(db, monitor_run.run_id)
    shared = set(draws_full) & set(draws_mon)
    assert len(shared) == 6  # full single slot ran 6 turns across the swap

    for opp in sorted(shared):
        assert draws_full[opp][0] == opp.draw("audit")
        assert draws_mon[opp][0] == opp.draw("audit")
        assert draws_full[opp][1] is False
        assert draws_mon[opp][1] is True

    # Pairing report separates unmatched slots (extra roles in monitor_only) from ineligible draws (full).
    report = pair_opportunities(
        {opp: elig for opp, (_, elig) in draws_full.items()},
        {opp: elig for opp, (_, elig) in draws_mon.items()},
    )
    assert report.matched == ()
    assert len(report.ineligible_left) == len(draws_full)
    assert report.ineligible_right == ()
    assert len(report.unmatched_right) == len(draws_mon) - len(shared)
    assert report.unmatched_left == ()

    # Verify JSONL recorded unsupported provider seed control with the deterministic opportunity seeds.
    job_a_lines = [
        json.loads(line)
        for line in (cache_dir / "job_a.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    productive = [line for line in job_a_lines if line["purpose"] == "productive"]
    judges = [line for line in job_a_lines if line["operation"] == "judge"]
    assert len(productive) == 6 and len(judges) == 6
    expected_productive = [Opportunity(3, "paired_triage", "researcher", i).provider_seed("productive") for i in range(1, 7)]
    expected_judges = [Opportunity(3, "paired_triage", "researcher", i).provider_seed("judge") for i in range(1, 7)]
    assert [line["seed_control"]["requested"] for line in productive] == expected_productive
    assert [line["seed_control"]["requested"] for line in judges] == expected_judges
    for record in productive + judges:
        assert record["seed_control"]["supported"] is False
        assert record["seed_control"]["applied"] is False
        assert record["seed_control"]["reason"] == "prompt_hash_stub"


@pytest.mark.asyncio
async def test_concurrent_jobs_stay_invariant_and_planner_and_captain_seed_all_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "concurrent.db"
    apply_migrations(db_path)
    db = Database(db_path)
    task = TaskRecord(
        task_id="paired_triage",
        domain="support_triage",
        split="eval",
        source="authored",
        statement="Triage checkout outage.",
        reference_answer=ANSWER,
    )
    db.insert_task(task)
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.95)

    runner_a = BenchmarkRunner(db, cache_dir=cache_dir, fake_llm=ScriptedResponses())
    runner_b = BenchmarkRunner(db, cache_dir=cache_dir, fake_llm=ScriptedResponses())
    (run_a,), (run_b,) = await asyncio.gather(
        runner_a.run_matrix([task], arms=["monitor_only"], seeds=[3], job_id="conc_a"),
        runner_b.run_matrix([task], arms=["monitor_only"], seeds=[3], job_id="conc_b"),
    )
    assert run_a.status == "completed" and run_b.status == "completed"
    assert run_a.run_id != run_b.run_id
    draws_a = _escalation_draws(db, run_a.run_id)
    draws_b = _escalation_draws(db, run_b.run_id)
    assert draws_a == draws_b
    report = pair_opportunities(
        {opp: elig for opp, (_, elig) in draws_a.items()},
        {opp: elig for opp, (_, elig) in draws_b.items()},
    )
    assert report.summary() == {
        "matched": len(draws_a),
        "unmatched_left": 0,
        "unmatched_right": 0,
        "ineligible_left": 0,
        "ineligible_right": 0,
    }

    # Planner and CaptainAgent also forward deterministic provider seeds on every call.
    planned, = await runner_a.run_matrix(
        [task], arms=["tce_only"], seeds=[3], estimator="llm_planner", job_id="planner_seed",
    )
    assert planned.status == "completed", planned.status_detail
    planner_lines = [
        json.loads(line)
        for line in (cache_dir / "planner_seed.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    planning = [line for line in planner_lines if line["operation"] == "planning"]
    assert len(planning) == 1
    assert planning[0]["seed_control"]["requested"] == Opportunity(3, "paired_triage", "estimator", 1).provider_seed("planning")

    captain, = await runner_a.run_matrix(
        [task], arms=["captainagent"], seeds=[3], framework="autogen", job_id="captain_seed",
    )
    assert captain.status == "completed", captain.status_detail
    captain_lines = [
        json.loads(line)
        for line in (cache_dir / "captain_seed.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(captain_lines) >= 3
    for record in captain_lines:
        assert isinstance(record["seed_control"]["requested"], int)
        assert record["seed_control"]["supported"] is False
        assert record["seed_control"]["reason"] == "prompt_hash_stub"
