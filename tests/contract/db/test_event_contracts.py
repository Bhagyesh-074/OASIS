"""Step 06 storage, event and identity contracts."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oasis.api.app import create_app
from oasis.api.routes_runs import ReplacementEventWriter
from oasis.cm.config import load_cm_config
from oasis.cm.retrieval import ConfigMemory
from oasis.cm.store import MemoryEntry
from oasis.db.migrate import SCHEMA_DIR, apply_migrations
from oasis.db.models import (
    AgentInstanceRecord,
    AgentOutputRecord,
    ConfigMemoryRecord,
    Database,
    DetectionRecord,
    InjectedFailureRecord,
    JudgeValidationRecord,
    OracleSweepRecord,
    ReplacementEventRecord,
    RunRecord,
    ScoreRecord,
    TaskRecord,
    TeamConfigRecord,
)
from oasis.db.sinks import (
    SQLiteDecisionSink,
    SQLiteInjectionSink,
    SQLiteMemoryStore,
    SQLiteScoreSink,
)
from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity
from oasis.rbe.admission import AdmissionController
from oasis.rbe.budget import Budget, BudgetState
from oasis.replacement.config import load_replacement_config
from oasis.replacement.engine import ReplacementEngine
from oasis.replacement.templates import load_template_library
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.escalation import EscalationDecision
from oasis.rtpm.l2_judge import parse_judgment
from oasis.rtpm.rolling_window import RollingWindow
from oasis.rtpm.scores import DuplicateLayerScoreError
from oasis.rtpm.scores import ScoreRecord as LayerScore
from oasis.rtpm.scoring import monitor_composite
from oasis.xai.decision_log import DecisionLog, DecisionRecord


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
    log = DecisionLog("r", SQLiteDecisionSink(db, "r"))
    class Embedder:
        model_name = "embed-v1"

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    memory = ConfigMemory(load_cm_config(), SQLiteMemoryStore(db, "r"), Embedder(), log)
    memory.retrieve("Add numbers", exclude_run_ids={"r"}, exclude_task_ids={"t"})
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
    log.seal()
    history = Database(db.db_path).get_decisions("r")
    assert [row.component for row in history] == ["CM", "RTPM", "RE", "RBE", "RE"]
    assert [row.decision for row in history[2:]] == [
        "request_handoff", "replacement_denied_budget", "replacement_aborted_budget",
    ]
    assert [json.loads(row.inputs_json)["event_id"] for row in history[2:]] == [denial.event_id] * 3
    assert db.get_replacement_events("r") == [record]
    assert db.get_replacement_suppression_rate("r") == 1.0
    db.insert_score(ScoreRecord(output_id="o", layer="l3_verifier", details_json={"passed": 2}))
    with TestClient(create_app(), headers={"X-API-Key": "dev-local-key"}) as client:
        detail = client.get("/v1/runs/r").json()
        assert detail["replacements_denied"] == 1 and detail["replacements"] == 0
        decisions = client.get("/v1/runs/r/decisions").json()["decisions"]
        assert [d["decision_id"] for d in decisions] == [row.decision_id for row in history]
        assert [d["inputs"]["event_id"] for d in decisions if d["decision"] == "replacement_denied_budget"] == [
            denial.event_id
        ]
        stream = client.get("/v1/runs/r/events").text
    events = {e.splitlines()[0]: json.loads(e.splitlines()[1][6:]) for e in stream.strip().split("\n\n")}
    assert events["event: replacement_denied"] == {
        **record.model_dump(), "reason": "budget", "decision": "replacement_denied_budget",
    }
    assert events["event: score_computed"]["details_json"] == {"passed": 2}


def test_exhaustion_upgrade_preserves_history_and_distinguishes_denials(tmp_path: Path, db: Database) -> None:
    path = tmp_path / "v4.db"
    scripts = tmp_path / "v4"
    scripts.mkdir()
    for script in SCHEMA_DIR.glob("00[1-4]_*.sql"):
        (scripts / script.name).write_bytes(script.read_bytes())
    apply_migrations(path, scripts)
    legacy = Database(path)
    legacy.insert_task(TaskRecord(
        task_id="t", source="mbpp", domain="code_generation", statement="Add numbers", split="eval",
    ))
    seed_output(legacy)
    historical = ReplacementEventRecord(
        event_id="old", run_id="r", step=3, output_id="o", out_agent_id="worker",
        outcome="denied_cap", trigger_dimension="efficiency", justification="Historical denial",
    )
    legacy.insert_replacement_event(historical)
    assert apply_migrations(path) == ["005_template_exhaustion.sql", "006_spend_reservations.sql"]
    assert not apply_migrations(path)
    saved = Database(path)
    assert saved.get_replacement_event("old") == historical
    with saved.get_connection() as conn:
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()

    seed_output(db)
    exhausted = historical.model_copy(update={
        "event_id": "new", "outcome": "denied_exhausted", "justification": "Only the starting template is eligible",
    })
    db.insert_replacement_event(exhausted)
    assert Database(db.db_path).get_replacement_event("new") == exhausted
    assert db.get_replacement_suppression_rate("r") == 1.0
    with TestClient(create_app(), headers={"X-API-Key": "dev-local-key"}) as client:
        assert client.get("/v1/runs/r").json()["replacements_denied"] == 1
        stream = client.get("/v1/runs/r/events").text
    event = next(e for e in stream.split("\n\n") if e.startswith("event: replacement_denied"))
    payload = json.loads(event.splitlines()[1][6:])
    assert payload["reason"] == "template_exhausted" and payload["outcome"] == "denied_exhausted"
    assert payload["output_id"] == "o" and payload["decision"] is None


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
    assert apply_migrations(path) == [
        "002_event_contracts.sql", "003_run_integrity.sql", "004_memory_reset.sql", "005_template_exhaustion.sql",
        "006_spend_reservations.sql",
    ]
    assert apply_migrations(path) == []
    assert db.list_config_memory()[0].task_id == "t"
    assert db.get_oracle_sweep("legacy")[0].k == 1
    assert db.get_run("r").attempt_id == "legacy:r"
    with db.get_connection() as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_run_sinks_preserve_provenance_and_reject_cross_run_writes(db: Database) -> None:
    seed_output(db)
    db.create_run(run_record(run_id="other"))
    scores = SQLiteScoreSink(db, "r")
    for layer in ("l1_embed", "l2_judge", "l3_verifier"):
        scores.write(LayerScore(layer, "o", layer, composite=0.6))
    with pytest.raises(DuplicateLayerScoreError):
        scores.write(LayerScore("duplicate", "o", "l1_embed", composite=1.0))
    with pytest.raises(ValueError, match="sink run"):
        SQLiteScoreSink(db, "other").write(LayerScore("foreign", "o", "l1_embed"))
    injection = InjectedFailure(
        "inj", "r", "worker", 3, FailureType.NUMERIC_PERTURB, Severity.SUBTLE,
        output_id="o", mutation_detail={"change": 1},
    )
    SQLiteInjectionSink(db, "r").write(injection)
    with pytest.raises(ValueError, match="another run"):
        SQLiteInjectionSink(db, "other").write(injection)
    memory = MemoryEntry("m", "r", "t", "code_generation", "Add numbers", [0.5, 0.25],
                         "embed-v1", {"score": 1}, {}, {"team": 2}, 0.8, 0.2)
    SQLiteMemoryStore(db, "r").add(memory)
    with pytest.raises(ValueError, match="another run"):
        SQLiteMemoryStore(db, "other").add(memory)
    reopened = Database(db.db_path)
    assert [s.composite for s in reopened.get_scores_for_run("r")] == [0.6] * 3
    assert reopened.get_injected_failures("r")[0].output_id == "o"
    assert SQLiteMemoryStore(reopened, "other").all() == []
    assert reopened.list_config_memory()[0].mem_id == memory.mem_id
    with pytest.raises(sqlite3.IntegrityError):
        reopened.insert_agent_output(AgentOutputRecord(
            run_id="other", agent_id="worker", step=4, content="bad", prompt_sha="p", content_sha="c",
        ))


def test_decisions_are_append_only_even_through_cascades(db: Database) -> None:
    db.create_run(run_record(run_id="r"))
    record = DecisionRecord("d", "r", "RBE", "allow", {"cost": 1}, "Within budget")
    SQLiteDecisionSink(db, "r").write(record)
    with pytest.raises(ValueError, match="another run"):
        SQLiteDecisionSink(db, "other").write(record)
    for statement in (
        "UPDATE decision_log SET justification = 'changed'",
        "DELETE FROM decision_log",
        "DELETE FROM run WHERE run_id = 'r'",
        "INSERT OR REPLACE INTO decision_log SELECT * FROM decision_log",
        (
            "INSERT OR REPLACE INTO decision_log(rowid,decision_id,run_id,component,decision,inputs_json,"
            "justification,created_at) SELECT rowid,'new',run_id,component,decision,inputs_json,"
            "justification,created_at FROM decision_log"
        ),
    ):
        with pytest.raises(sqlite3.IntegrityError), db.get_connection() as conn:
            conn.execute(statement)
    assert Database(db.db_path).get_decisions("r")[0].justification == "Within budget"


def test_failed_upgrade_rolls_back_schema_data_and_version(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for script in SCHEMA_DIR.glob("00[12]_*.sql"):
        (scripts / script.name).write_bytes(script.read_bytes())
    apply_migrations(path, scripts)
    repo = Database(path)
    repo.insert_task(TaskRecord(
        task_id="t", source="mbpp", domain="code_generation", statement="Add numbers", split="eval",
    ))
    seed_output(repo)
    repo.insert_score(ScoreRecord(output_id="o", layer="l1_embed", composite=0.6))
    (scripts / "003_broken.sql").write_text(
        "ALTER TABLE task ADD COLUMN extra TEXT; DELETE FROM score; DELETE FROM agent_output; "
        "INSERT INTO missing_table VALUES (1);", encoding="utf8",
    )
    with pytest.raises(sqlite3.OperationalError, match="missing_table"):
        apply_migrations(path, scripts)
    assert apply_migrations(path) == [
        "003_run_integrity.sql", "004_memory_reset.sql", "005_template_exhaustion.sql", "006_spend_reservations.sql",
    ]
    with repo.get_connection() as conn:
        assert "extra" not in {row[1] for row in conn.execute("PRAGMA table_info(task)")}
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert Database(path).get_agent_outputs("r")[0].output_id == "o"
    assert Database(path).get_scores_for_run("r")[0].composite == 0.6


def test_concurrent_startup_applies_each_migration_once(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(apply_migrations, [path] * 4))
    assert sorted(name for result in results for name in result) == sorted(
        script.name for script in SCHEMA_DIR.glob("*.sql")
    )
    assert apply_migrations(path) == []


def test_sqlite_sinks_import_before_runner() -> None:
    subprocess.run(
        [sys.executable, "-c", "from oasis.db.sinks import SQLiteDecisionSink"],
        check=True,
    )


def test_memory_reset_preserves_prior_team_provenance(db: Database) -> None:
    for run_id in ("a", "b"):
        db.create_run(run_record(run_id=run_id, status="completed"))
        SQLiteMemoryStore(db, run_id).add(MemoryEntry(
            "m" + run_id, run_id, "t", "code_generation", "Add numbers",
            [0.5, 0.25], "embed-v1", {}, {}, {}, 0.8, 0.2,
        ))
    db.insert_team_config(TeamConfigRecord(
        run_id="b", team_size=1, origin="memory", topology="hub_and_spoke",
        roles_json=[], memory_mem_id="ma",
    ))
    db.delete_config_memory()
    reopened = Database(db.db_path)
    assert SQLiteMemoryStore(reopened, "a").all() == []
    assert reopened.delete_config_memory() == 0
    assert reopened.get_team_config("b").memory_mem_id == "ma"
    with reopened.get_connection() as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    SQLiteMemoryStore(reopened, "a").add(MemoryEntry(
        "new", "a", "t", "code_generation", "Add numbers", [0.5], "embed-v2", {}, {}, {}, 0.9, 0.1,
    ))
    assert [row.mem_id for row in reopened.list_config_memory()] == ["new"]


def test_monitor_reads_separate_committed_layers(db: Database) -> None:
    seed_output(db)
    sink = SQLiteScoreSink(db, "r")
    sink.write(LayerScore("s1", "o", "l1_embed", relevance=0.2, composite=0.2))
    sink.write(parse_judgment('{"factuality":0.2,"adherence":0.4,"completeness":0.6}').record(
        score_id="s2", output_id="o", model="gpt-4o-2024-11-20", cost_usd=0.01,
    ))
    rows = Database(db.db_path).get_scores_for_output("o")
    layers = {row.layer: row for row in rows}
    assert set(layers) == {"l1_embed", "l2_judge"}
    assert layers["l1_embed"].composite == 0.2
    assert layers["l2_judge"].composite == pytest.approx(0.4)
    assert layers["l2_judge"].cost_usd == 0.01
    decision = EscalationDecision(True, "below_floor", 0.2, 0.5, 0.1)
    assert monitor_composite(rows, escalation=decision, policy="mean") == pytest.approx(0.3)
