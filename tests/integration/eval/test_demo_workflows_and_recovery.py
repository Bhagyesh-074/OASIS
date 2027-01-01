"""End-to-end Step 64 rehearsal: all operator workflows and DB/schema recovery paths."""

from __future__ import annotations

import gc
import socket
import sqlite3
from pathlib import Path

import pytest

from oasis.cm import MemoryScope
from oasis.db.migrate import apply_migrations, create_snapshot
from oasis.db.models import Database, TaskRecord
from oasis.eval.runner import BenchmarkRunner
from oasis.rbe.budget import Budget
from tests.integration.eval.test_supervisor_acceptance import (
    REFERENCE,
    TASK,
    TriageLLM,
)
from tests.integration.eval.test_supervisor_acceptance import (
    embeddings as _embeddings_fixture,
)

# Re-export the shared offline TriageEmbeddings fixture cleanly for pytest.
embeddings = _embeddings_fixture


def _triage_task(task_id: str = "wf-support-1") -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        domain="support_triage",
        source="authored",
        split="eval",
        statement=TASK,
        reference_answer=REFERENCE,
    )


@pytest.mark.asyncio
async def test_operator_workflows_good_replacement_denial_halt_memory_and_cache_miss(
    tmp_path: Path,
    embeddings: None,
) -> None:
    db_path = tmp_path / "workflows.db"
    cache_dir = tmp_path / "cache"
    apply_migrations(db_path)
    db = Database(db_path)
    task = _triage_task()
    db.insert_task(task)
    try:
        # 1. Good result + mid-run replacement (full arm, stores team config in memory).
        good_runner = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=cache_dir)
        good_run = await good_runner.run_task(
            task,
            arm="full",
            framework="langgraph",
            seed=1,
            budget=Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=150, max_calls=20),
            memory_scope=MemoryScope(session_id="wf-demo-session", condition="warm", position=0),
            job_id="wf-good",
        )
        assert good_run.status == "completed"
        assert good_run.manifest["provenance_class"] == "synthetic"
        good_decs = [d.decision for d in db.get_decisions(good_run.run_id)]
        assert "replace_agent" in good_decs
        assert "store_config" in good_decs
        assert db.get_scores_for_run(good_run.run_id)
        repl_events = db.get_replacement_events(good_run.run_id)
        assert any(ev.outcome == "executed" for ev in repl_events)

        # 2. Memory hit on a distinct second task in the same isolated warm session.
        query = task.model_copy(update={"task_id": "wf-support-2", "statement": TASK + " Please respond now."})
        db.insert_task(query)
        mem_runner = BenchmarkRunner(db=db, fake_llm=TriageLLM((REFERENCE,) * 6), cache_dir=cache_dir)
        mem_run = await mem_runner.run_task(
            query,
            arm="full",
            framework="langgraph",
            seed=1,
            budget=Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=150, max_calls=20),
            use_memory=True,
            memory_scope=MemoryScope(session_id="wf-demo-session", condition="warm", position=1),
            job_id="wf-good",
        )
        assert mem_run.status == "completed"
        mem_decs = [d.decision for d in db.get_decisions(mem_run.run_id)]
        assert "retrieve_seed_hit" in mem_decs
        mem_team = db.get_team_config(mem_run.run_id)
        assert mem_team is not None and mem_team.origin == "memory"

        # 3. Budget denial (tight handoff cap forces replacement_denied_budget).
        denial_runner = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=cache_dir)
        denied_run = await denial_runner.run_task(
            task,
            arm="full",
            framework="langgraph",
            seed=1,
            budget=Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=150, max_calls=6),
            job_id="wf-denial",
        )
        assert denied_run.status == "halted_budget"
        denial_decs = [d.decision for d in db.get_decisions(denied_run.run_id)]
        assert "replacement_denied_budget" in denial_decs
        assert "replacement_aborted_budget" in denial_decs
        assert any(ev.outcome == "denied_budget" for ev in db.get_replacement_events(denied_run.run_id))

        # 4. Budget halt (tiny token limit halts before dispatch).
        halt_runner = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=cache_dir)
        halt_run = await halt_runner.run_task(
            task,
            arm="vanilla_fixed",
            framework="langgraph",
            seed=1,
            budget=Budget(max_tokens=50, max_cost_usd=0.001, max_wall_seconds=30, max_calls=1),
            job_id="wf-halt",
        )
        assert halt_run.status == "halted_budget"
        halt_decs = [d.decision for d in db.get_decisions(halt_run.run_id)]
        assert "run_halt" in halt_decs

        # 5. Cache miss in replay mode with zero network access.
        empty_cache = tmp_path / "empty_cache"
        empty_cache.mkdir()
        orig_connect = socket.socket.connect

        def _block(*args: object, **kwargs: object) -> None:
            raise RuntimeError("FR-30 violation: network call attempted on replay cache miss")

        socket.socket.connect = _block  # type: ignore[method-assign]
        try:
            miss_runner = BenchmarkRunner(db=db, mode="replay", cache_dir=empty_cache, fake_llm=None)
            miss_run = await miss_runner.run_task(
                task,
                arm="vanilla_fixed",
                framework="langgraph",
                seed=1,
                budget=Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=60, max_calls=5),
                job_id="wf-miss",
            )
        finally:
            socket.socket.connect = orig_connect  # type: ignore[method-assign]
        assert miss_run.status == "failed"
        assert miss_run.manifest["provenance_class"] == "replay"
        assert miss_run.status_detail is not None and "cache_miss_in_replay" in miss_run.status_detail

        # 6. Process restart: fresh Database handle retains all runs, decisions, and provenance.
        restarted_db = Database(db_path)
        persisted = {r.run_id: r for r in restarted_db.list_runs()}
        assert {good_run.run_id, mem_run.run_id, denied_run.run_id, halt_run.run_id, miss_run.run_id} <= set(persisted)
        assert persisted[good_run.run_id].manifest["provenance_class"] == "synthetic"
        assert persisted[miss_run.run_id].manifest["provenance_class"] == "replay"
        assert len(restarted_db.get_decisions(good_run.run_id)) == len(good_decs)

        # 7. Online SQLite backup snapshot & restore parity.
        snapshot_path = create_snapshot(db_path, tmp_path / "snapshots")
        assert snapshot_path.exists()
        restored_path = tmp_path / "restored.db"
        restored_path.write_bytes(snapshot_path.read_bytes())
        restored_db = Database(restored_path)
        assert {r.run_id for r in restored_db.list_runs()} == set(persisted)
        assert len(restored_db.get_scores_for_run(good_run.run_id)) == len(db.get_scores_for_run(good_run.run_id))
    finally:
        gc.collect()


def test_corrupted_and_incompatible_schema_fail_closed_without_data_loss(tmp_path: Path) -> None:
    # Corrupted database file fails loudly with DatabaseError instead of silently overwriting.
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_bytes = b"not a valid sqlite database header!!!"
    corrupt_db.write_bytes(corrupt_bytes)
    with pytest.raises(sqlite3.DatabaseError):
        apply_migrations(corrupt_db)
    assert corrupt_db.read_bytes() == corrupt_bytes

    # Incompatible schema version table with missing required column fails without wiping rows.
    incompat_db = tmp_path / "incompat.db"
    conn = sqlite3.connect(str(incompat_db))
    try:
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (999, 'future.sql', '2027-01-01T00:00:00Z')"
        )
        conn.execute("CREATE TABLE run (run_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO run (run_id) VALUES ('preserved-row')")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises((sqlite3.OperationalError, sqlite3.IntegrityError)):
        apply_migrations(incompat_db)

    # Confirm the existing row and future migration marker remain intact.
    check = sqlite3.connect(str(incompat_db))
    try:
        assert check.execute("SELECT version FROM schema_migrations").fetchall() == [(999,)]
        assert check.execute("SELECT run_id FROM run").fetchall() == [("preserved-row",)]
    finally:
        check.close()
