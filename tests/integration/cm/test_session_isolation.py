"""Exercise memory isolation through the persisted run context and API."""

import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oasis.api.app import create_app
from oasis.cm import ConfigMemory, MemoryScope, load_cm_config
from oasis.db.migrate import apply_migrations
from oasis.db.models import ConfigMemoryRecord, Database, RunRecord, TaskRecord
from oasis.db.sinks import SQLiteMemoryStore
from oasis.xai.decision_log import DecisionLog, InMemorySink


class Encoder:
    model_name = "encoder-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Database:
    path = tmp_path / "memory.db"
    monkeypatch.setenv("OASIS_DB_PATH", str(path))
    monkeypatch.setenv("OASIS_API_KEY", "dev-local-key")
    apply_migrations(path)
    db = Database(path)
    for task_id in ("current", "earlier", "later", "blocked", "calibration"):
        db.insert_task(TaskRecord(
            task_id=task_id, statement=task_id, source="authored", domain="support_triage",
            split="calibration" if task_id == "calibration" else "eval",
        ))
    return db


def add_run(
    db: Database, run_id: str, task_id: str, scope: MemoryScope, *, candidate: bool = True,
    arm: str = "full", seed: int = 1, mode: str = "live", framework: str = "langgraph",
    estimator: str = "heuristic", job_id: str | None = None, budget: dict | None = None,
    status: str = "completed", ended_at: str = "2026-01-01T01:00:00Z", eligible: bool = False,
) -> None:
    db.create_run(RunRecord(
        run_id=run_id, task_id=task_id, arm=arm, seed=seed, framework=framework, mode=mode,
        job_id=job_id, budget_json=budget or {}, status=status, compliant_all=1,
        started_at="2026-01-01T02:00:00Z" if not candidate else "2026-01-01T00:00:00Z",
        ended_at=ended_at if candidate else None,
        manifest_json={"use_memory": True, "memory_scope": scope.model_dump(mode="json"), "estimator": estimator},
    ))
    if candidate:
        # A forbidden vector must never reach the compatibility checks.
        db.insert_config_memory(ConfigMemoryRecord(
            mem_id="m-" + run_id, source_run_id=run_id, task_id=task_id, domain="support_triage",
            statement=task_id, embed_model=Encoder.model_name if eligible else "incompatible-v1",
            embedding=struct.pack("<ff", 4.0, 3.0), complexity_json={}, budget_json={},
            config_json={"roles": [{"role": "researcher", "template_id": "fast_cheap"}]},
            quality=0.9, cost_usd=0.1,
        ))


def test_empty_exclusions_cannot_bypass_run_policy(store: Database) -> None:
    db = store
    first = MemoryScope(session_id="session")
    scope = MemoryScope(
        session_id="session", position=3, forbidden_task_ids=("blocked",), forbidden_run_ids=("excluded",),
    )
    add_run(db, "target", "current", scope, candidate=False)
    add_run(db, "same-1", "current", first)
    add_run(db, "same-2", "current", MemoryScope(session_id="session", position=1))
    add_run(db, "allowed", "earlier", first, eligible=True)
    add_run(db, "future", "later", MemoryScope(session_id="session", position=4))
    add_run(db, "same-position", "later", scope)
    add_run(db, "late", "later", first, ended_at="2026-01-01T03:00:00Z")
    add_run(db, "blocked", "blocked", first)
    add_run(db, "excluded", "earlier", first)
    add_run(db, "calibration", "calibration", first)
    add_run(db, "cold", "earlier", MemoryScope(session_id="session", condition="cold"))
    add_run(db, "other", "earlier", MemoryScope(session_id="other"))
    add_run(db, "order", "earlier", MemoryScope(session_id="session", task_order=("earlier", "current")))
    add_run(db, "arm", "earlier", first, arm="tce_rbe")
    add_run(db, "seed", "earlier", first, seed=2)
    add_run(db, "framework", "earlier", first, framework="autogen")
    add_run(db, "estimator", "earlier", first, estimator="llm_planner")
    add_run(db, "job", "earlier", first, job_id="other")
    add_run(db, "budget", "earlier", first, budget={"max_tokens": 1000})
    add_run(db, "failed", "earlier", first, status="failed")
    add_run(db, "unscoped", "earlier", first)
    with db.get_connection() as conn:
        conn.execute("UPDATE run SET manifest_json = '{}' WHERE run_id = 'unscoped'")
    add_run(db, "replay", "earlier", first, mode="replay")
    reopened = Database(db.db_path)
    sink = InMemorySink()
    memory = ConfigMemory(load_cm_config(), SQLiteMemoryStore(reopened, "target"), Encoder(), DecisionLog("target", sink))
    result = memory.retrieve("current", exclude_task_ids=set(), exclude_run_ids=set())
    assert result.seed is not None
    assert [n.source_run_id for n in result.neighbours] == ["allowed"]
    inputs = sink.records[-1].inputs
    assert inputs["selected_mem_id"] == "m-allowed" and inputs["embed_model"] == Encoder.model_name
    assert inputs["neighbours"] == [
        {"mem_id": "m-allowed", "source_run_id": "allowed", "task_id": "earlier", "similarity": 0.8}
    ]
    miss = memory.retrieve("current", exclude_task_ids=set(), exclude_run_ids={"allowed"})
    assert miss.seed is None and sink.records[-1].decision == "retrieve_miss"
    assert sink.records[-1].inputs["neighbours"] == []
    for name, other in (
        ("cold-target", MemoryScope(session_id="session", position=3, condition="cold")),
        ("new-target", MemoryScope(session_id="new", position=3)),
        ("first-target", first),
    ):
        add_run(db, name, "current", other, candidate=False)
        assert SQLiteMemoryStore(reopened, name).all() == []
    assert SQLiteMemoryStore(reopened, "missing").all() == []
    # The write guard must use the same eligible history as the reader.
    entry = reopened.memory_candidates("target")[0]
    reopened.insert_config_memory(entry.model_copy(update={
        "mem_id": "new", "source_run_id": "target", "task_id": "current", "statement": "current",
    }), validate_embedding=True)


def test_api_search_and_preview_use_the_recorded_scope(store: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    add_run(store, "source", "earlier", MemoryScope(session_id="session"), eligible=True)
    add_run(store, "foreign", "earlier", MemoryScope(session_id="other"))
    add_run(store, "target", "current", MemoryScope(session_id="session", position=1), candidate=False)
    for module in ("routes_ops", "routes_estimate"):
        monkeypatch.setattr(f"oasis.api.{module}.MiniLMEmbedder", lambda name: Encoder())
    headers = {"X-API-Key": "dev-local-key"}
    client = TestClient(create_app())
    url = "/v1/memory/search"
    params = {"statement": "current", "run_id": "target"}
    assert client.get(url, params={"statement": "current"}, headers=headers).json() == []
    (item,) = client.get(url, params=params, headers=headers).json()
    assert item["mem_id"] == "m-source" and item["similarity"] == pytest.approx(0.8)
    assert client.get(url, params={**params, "exclude_run": "source"}, headers=headers).json() == []
    assert client.get(url, params={**params, "statement": "earlier"}, headers=headers).status_code == 422
    request = {
        "statement": "current", "domain": "support_triage", "memory_run_id": "target",
        "budget": {"max_tokens": 50000, "max_cost_usd": 1, "max_wall_seconds": 120, "max_calls": 20},
    }
    response = client.post("/v1/plan", json=request, headers=headers)
    assert response.status_code == 200
    assert response.json()["memory_hit"]["mem_id"] == "m-source"
    assert response.json()["config"]["origin"] == "memory"
