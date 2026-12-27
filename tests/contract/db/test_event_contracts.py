"""Step 06 storage, event and identity contracts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oasis.api.app import create_app
from oasis.api.routes_runs import ReplacementEventWriter
from oasis.db.migrate import SCHEMA_DIR, apply_migrations
from oasis.db.models import (
    AgentInstanceRecord,
    AgentOutputRecord,
    ConfigMemoryRecord,
    Database,
    DecisionLogRecord,
    DetectionRecord,
    InjectedFailureRecord,
    JudgeValidationRecord,
    OracleSweepRecord,
    ReplacementEventRecord,
    RunRecord,
    ScoreRecord,
    TaskRecord,
)
from oasis.rbe.admission import AdmissionController
from oasis.rbe.budget import Budget, BudgetState
from oasis.replacement.config import load_replacement_config
from oasis.replacement.engine import ReplacementEngine
from oasis.replacement.templates import load_template_library
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.rolling_window import RollingWindow
from oasis.xai.decision_log import DecisionLog, InMemorySink


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Database:
    path = tmp_path / "events.db"
    monkeypatch.setenv("OASIS_DB_PATH", str(path))
    monkeypatch.setenv("OASIS_API_KEY", "dev-local-key")
    apply_migrations(path)
    repo = Database(path)
    repo.insert_task(TaskRecord(
        task_id="t", source="mbpp", domain="code_generation", statement="Add numbers", split="eval",
    ))
    return repo


def run_record(**fields) -> RunRecord:
    return RunRecord(task_id="t", seed=1, framework="langgraph", budget_json={},
                     **{"mode": "live", "arm": "full", **fields})


def seed_output(db: Database) -> None:
    db.create_run(run_record(run_id="r", status="completed"))
    db.insert_agent_instance(AgentInstanceRecord(
        agent_id="worker", role_slot="slot", run_id="r", role="coder", template_id="fast_cheap",
        model="gpt-4o-mini-2024-07-18", temperature=0.2, active_from_step=1,
    ))
    db.insert_agent_output(AgentOutputRecord(
        output_id="o", run_id="r", agent_id="worker", step=3, content="code",
        prompt_sha="prompt", content_sha="answer", call_id="call",
    ))


def test_oracle_retries_jobs_and_replays_coexist(db: Database) -> None:
    for k in (1, 2):
        run = run_record(arm="oracle", job_id="sweep", oracle_k=k)
        db.create_run(run)
        db.insert_oracle_sweep(OracleSweepRecord(
            task_id="t", seed=1, k=k, sweep_id="sweep", run_id=run.run_id, quality=0.9, cost_usd=0.1,
        ))
    first = run_record(job_id="job")
    db.create_run(first)
    db.create_run(run_record(job_id="job", retry_of_run_id=first.run_id))
    db.create_run(run_record(job_id="other"))
    for session in ("one", "two"):
        db.create_run(run_record(job_id="job", mode="replay", replay_session_id=session))
    repo = Database(db.db_path)
    rows = repo.list_runs()
    assert len({r.attempt_id for r in rows}) == len(rows) == 7
    assert {r.replay_session_id for r in rows if r.mode == "replay"} == {"one", "two"}
    assert sum(r.retry_of_run_id == first.run_id for r in rows) == 1
    assert [r.k for r in repo.get_oracle_sweep("sweep")] == [1, 2]
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_run(run_record(attempt_id=first.attempt_id))


def test_evidence_round_trip(db: Database) -> None:
    seed_output(db)
    memory = ConfigMemoryRecord(
        task_id="t", source_run_id="r", domain="code_generation", statement="Add numbers",
        embedding=bytes(1536), embed_model="all-MiniLM-L6-v2", complexity_json={},
        budget_json={}, config_json={}, quality=0.85, cost_usd=0.01,
    )
    db.insert_config_memory(memory)
    with pytest.raises(ValueError, match="source run"):
        db.insert_config_memory(memory.model_copy(update={"task_id": "wrong"}))
    score = ScoreRecord(output_id="o", layer="l3_verifier", details_json={
        "verifier": "pytest", "passed": 3, "failed": 1, "cases": ["empty input"],
    })
    db.insert_score(score)
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_score(ScoreRecord(output_id="o", layer="l3_verifier"))
    labels = JudgeValidationRecord(
        output_id="o", domain="code_generation", label_type="binary",
        labels_json={"human_a": True, "human_b": False, "judge": True},
        human_a=1, human_b=0, judge_score=1, human_a_id="a", human_b_id="b",
        judge_model="gpt-4o-mini-2024-07-18", rubric_version="r3",
    )
    db.insert_judge_validation(labels)
    with pytest.raises(ValueError):
        JudgeValidationRecord.model_validate({
            **labels.model_dump(), "labels_json": {"human_a": True, "human_b": "false", "judge": True},
        })
    injected = InjectedFailureRecord(
        run_id="r", agent_id="worker", output_id="o", step=3, failure_type="numeric_perturb",
        severity="subtle", scope_key="t:1", mutation_detail={"span": [0, 1]}, token_overlap=0.8,
    )
    db.insert_injected_failure(injected)
    for layer, result in (("l1_embed", "missed"), ("l2_judge", "detected"), ("l3_verifier", "detected")):
        db.insert_detection(DetectionRecord.model_validate({
            "inj_id": injected.inj_id, "layer": layer, "observation": result, "step": 3,
        }))
    repo = Database(db.db_path)
    assert repo.list_config_memory()[0].task_id == "t"
    assert repo.get_scores_for_output("o") == [score]
    assert repo.get_judge_validations("o") == [labels]
    record = repo.get_injected_failures("r")[0]
    assert record.mutation_detail == injected.mutation_detail
    assert record.detected_by_layer == "l2_judge"
    assert [row.observation for row in repo.get_detections(record.inj_id)] == ["missed", "detected", "detected"]


def test_pending_and_confirmed_swap(db: Database) -> None:
    seed_output(db)
    pending = ReplacementEventRecord(
        event_id="swap", run_id="r", step=3, output_id="o", out_agent_id="worker",
        candidate_agent_id="next", outcome="pending", swap_mode="boundary", template_id="accurate_slow",
        trigger_dimension="factuality", justification="Queued for the task boundary.",
    )
    db.insert_replacement_event(pending)
    assert db.get_replacement_events("r") == [pending]
    with pytest.raises(ValueError):
        db.resolve_pending_replacement("swap", applied=True)
    db.insert_agent_instance(AgentInstanceRecord(
        agent_id="next", run_id="r", role="coder", role_slot="slot", template_id="accurate_slow",
        model="gpt-4o-2024-11-20", temperature=0.2, active_from_step=4, replaces_agent_id="worker",
    ))
    db.resolve_pending_replacement("swap", applied=True)
    applied = db.get_replacement_events("r")[0]
    assert (applied.event_id, applied.outcome, applied.in_agent_id, applied.swap_mode) == (
        "swap", "executed", "next", "boundary",
    )
    with pytest.raises(ValueError):
        db.resolve_pending_replacement("swap", applied=False)
    db.set_replacement_quality_after("swap", 0.85)
    assert db.get_replacement_event("swap").quality_after == 0.85
    with pytest.raises(ValueError):
        db.set_replacement_quality_after("swap", 0.7)


def test_budget_denial_from_engine_to_api_and_sse(db: Database) -> None:
    from oasis.adapters.langgraph_adapter import LangGraphAdapter

    seed_output(db)
    sink = InMemorySink()
    log = DecisionLog("r", sink)
    window = RollingWindow(load_rtpm_config(), log)
    adapter = LangGraphAdapter()
    engine = ReplacementEngine(
        load_replacement_config(), load_template_library(),
        AdmissionController(BudgetState(Budget(
            max_tokens=10, max_cost_usd=0.001, max_wall_seconds=60, max_calls=1,
        )), run_id="r", decision_log=log),
        adapter, ReplacementEventWriter(db), log, window, {"worker": "fast_cheap"}, run_id="r",
    )
    for _ in range(3):
        flag = window.add("worker", 0.2, {"factuality": 0.2})
    assert flag is not None
    denial = engine.handle_flag(
        flag, runnable=adapter.build({"roles": ["worker"]}), current_template_id="fast_cheap",
        step=3, output_id="o",
    )
    assert denial is not None and denial.outcome == "denied_budget"
    record = ReplacementEventRecord.model_validate(denial)
    for decision in sink.records:
        db.insert_decision(DecisionLogRecord(
            decision_id=decision.decision_id, component=decision.component, decision=decision.decision,
            run_id="r", inputs_json=decision.inputs, justification=decision.justification,
        ))
    assert db.get_replacement_events("r") == [record]
    assert db.get_replacement_suppression_rate("r") == 1.0
    db.insert_score(ScoreRecord(output_id="o", layer="l3_verifier", details_json={"passed": 2}))
    with TestClient(create_app(), headers={"X-API-Key": "dev-local-key"}) as client:
        detail = client.get("/v1/runs/r").json()
        assert detail["replacements_denied"] == 1 and detail["replacements"] == 0
        decisions = client.get("/v1/runs/r/decisions").json()["decisions"]
        assert [d["inputs"]["event_id"] for d in decisions if d["decision"] == "replacement_denied_budget"] == [
            denial.event_id
        ]
        stream = client.get("/v1/runs/r/events").text
    events = {e.splitlines()[0]: json.loads(e.splitlines()[1][6:]) for e in stream.strip().split("\n\n")}
    assert events["event: replacement_denied"] == {
        **record.model_dump(), "reason": "budget", "decision": "replacement_denied_budget",
    }
    assert events["event: score_computed"]["details_json"] == {"passed": 2}


def test_upgrade_preserves_v1_parents_and_children(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    initial = tmp_path / "initial"
    initial.mkdir()
    script = "001_initial_schema.sql"
    (initial / script).write_bytes((SCHEMA_DIR / script).read_bytes())
    apply_migrations(path, initial)
    db = Database(path)
    with db.get_connection() as conn:
        conn.execute("INSERT INTO task(task_id,domain,source,statement,split,created_at) VALUES "
                     "('t','code_generation','mbpp','add','eval','now')")
        conn.execute("INSERT INTO run(run_id,task_id,arm,seed,framework,mode,budget_json,status,manifest_json) VALUES "
                     "('r','t','full',1,'langgraph','live','{}','completed','{}')")
        conn.execute("INSERT INTO config_memory VALUES ('m','r','code_generation','add',X'00',"
                     "'model','{}','{}','{}',0.8,0.1,'now')")
        conn.execute("INSERT INTO oracle_sweep VALUES ('t',1,1,0.8,0.1,10,5)")
    assert apply_migrations(path) == ["002_event_contracts.sql"]
    assert apply_migrations(path) == []
    assert db.list_config_memory()[0].task_id == "t"
    assert db.get_oracle_sweep("legacy")[0].k == 1
    assert db.get_run("r").attempt_id == "legacy:r"
    with db.get_connection() as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
