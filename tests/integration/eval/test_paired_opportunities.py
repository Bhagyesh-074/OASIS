"""Integration tests for paired opportunities across runs and swaps (Step 40)."""

from __future__ import annotations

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
    for record in productive + judges:
        assert record["seed_control"]["supported"] is False
        assert record["seed_control"]["applied"] is False
        assert record["seed_control"]["reason"] == "prompt_hash_stub"
        assert isinstance(record["seed_control"]["requested"], int)
