"""Spend admission across independent connections, provider failures and restarts."""

import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pytest
from fastapi.testclient import TestClient

from oasis.api.app import create_app
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.db.spend import SCALE, SpendLedger
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM, FakeLLMCallError, FakeLLMError
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import Gateway, GatewayHaltError
from oasis.rbe.budget import Budget, BudgetState
from oasis.xai.decision_log import DecisionLog, InMemorySink

MODEL = "gpt-4o-mini-2024-07-18"
MESSAGES = [{"role": "user", "content": "Review"}]
BUDGET = Budget(max_tokens=50000, max_cost_usd=1, max_wall_seconds=120, max_calls=4)


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Database:
    path = tmp_path / "spend.db"
    monkeypatch.setenv("OASIS_DB_PATH", str(path))
    monkeypatch.setenv("OASIS_API_KEY", "dev-local-key")
    monkeypatch.setenv("OASIS_SPEND_CEILING_USD", "0.01")
    monkeypatch.setenv("OASIS_PER_RUN_MAX_COST_USD", "1")
    monkeypatch.delenv("OASIS_MODE", raising=False)
    apply_migrations(path)
    repo = Database(path)
    repo.insert_task(TaskRecord(task_id="t", domain="code_generation", source="mbpp", statement="Review", split="eval"))
    for key in ("a", "b"):
        repo.create_run(RunRecord(
            run_id=key, task_id="t", mode="live", arm="single_agent", seed=1, framework="langgraph",
            budget_json=BUDGET.model_dump(), status="running",
        ))
    return repo


def gateway(db: Database, key: str, fake: FakeLLM) -> Gateway:
    return Gateway(
        JSONLSink(db.db_path.parent / f"{key}.jsonl"), fake,
        budget_state=BudgetState(BUDGET), decision_log=DecisionLog(key, InMemorySink()),
        spend=SpendLedger(Database(db.db_path)),
    )


def test_concurrent_workers_cannot_spend_the_same_capacity(db: Database) -> None:
    started, release = Event(), Event()
    barrier = Barrier(2)

    class Delayed(FakeLLM):
        def complete(self, **kwargs: Any) -> dict[str, Any]:
            started.set()
            assert release.wait(10)
            return super().complete(**kwargs)

    fake = Delayed()
    fake.script(model=MODEL, messages=MESSAGES, response={"content": "ok", "cost_usd": 0.007})

    def invoke(key: str) -> str:
        gw = gateway(db, key, fake)
        barrier.wait(timeout=10)
        try:
            gw.call(model=MODEL, messages=MESSAGES)
        except GatewayHaltError:
            assert gw.admission_controller.events[-1]["action"] == "halt"
            return "halt"
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(invoke, key) for key in ("a", "b")]
        try:
            assert started.wait(10)
            spend = SpendLedger(Database(db.db_path)).snapshot()
            assert spend.held == 7_000_000 and spend.actual == 0
            done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
            assert [f.result() for f in done] == ["halt"]
        finally:
            release.set()
        assert sorted(f.result() for f in futures) == ["halt", "ok"]
    assert fake.call_count == 1
    assert db.get_cumulative_spend() == pytest.approx(0.007)
    assert SpendLedger(db).snapshot().held == 0


def test_retry_and_ambiguous_failure_are_accounted_across_restart(db: Database) -> None:
    fake = FakeLLM()
    fake.script(model=MODEL, messages=MESSAGES, response=FakeLLMError(error_type="timeout"))
    gw = gateway(db, "a", fake)
    with pytest.raises(FakeLLMCallError):
        gw.call(model=MODEL, messages=MESSAGES)
    failed = gw.admission_controller.events[0]["call_id"]
    assert SpendLedger(db).snapshot().held == 0
    fake.script(model=MODEL, messages=MESSAGES, response={"content": "ok", "cost_usd": 0.006})
    gw.call(model=MODEL, messages=MESSAGES, retry_of_call_id=failed)
    assert gw.admission_controller.budget_state.calls == 2
    with pytest.raises(GatewayHaltError):
        gateway(db, "b", fake).call(model=MODEL, messages=MESSAGES)
    assert fake.call_count == 2
    with db.get_connection() as conn:
        rows = conn.execute("SELECT status, retry_of_call_id FROM spend_reservation ORDER BY rowid").fetchall()
        assert [tuple(row) for row in rows] == [("released", None), ("settled", failed)]
    db.finalize_run("a", totals={"cost_usd": 0.006}, compliant_all=True)
    assert Database(db.db_path).get_cumulative_spend() == pytest.approx(0.006)


def test_unknown_charge_and_unfinished_hold_survive_reopening(db: Database) -> None:
    class Timeout(FakeLLM):
        def complete(self, **kwargs: Any) -> dict[str, Any]:
            raise TimeoutError

    fake = Timeout()
    fake.script(model=MODEL, messages=MESSAGES, response={"cost_usd": 0.006})
    with pytest.raises(TimeoutError):
        gateway(db, "a", fake).call(model=MODEL, messages=MESSAGES)
    ledger = SpendLedger(Database(db.db_path))
    assert ledger.snapshot().held == 6_000_000
    assert ledger.reserve({"run_id": "b", "call_id": "lost", "purpose": "productive"}, 0.004, 1) is None
    assert SpendLedger(Database(db.db_path)).snapshot().blocked
    assert ledger.reserve({"run_id": "b", "call_id": "new", "purpose": "productive"}, 0.001, 1)
    ledger.resolve("lost", "settled", 0.004)
    with pytest.raises(ValueError, match="outstanding"):
        ledger.resolve("lost", "settled", 0.004)
    assert ledger.snapshot().actual == 4_000_000 and ledger.snapshot().held == 6_000_000


def test_replay_totals_and_historical_usage_are_distinct(db: Database) -> None:
    db.finalize_run("a", totals={"cost_usd": 0.009}, compliant_all=True)
    db.create_run(RunRecord(
        run_id="replay", task_id="t", mode="replay", arm="single_agent", seed=1, framework="langgraph",
        budget_json=BUDGET.model_dump(), status="completed", total_cost_usd=0.1,
    ))
    assert db.get_cumulative_spend() == pytest.approx(0.009)
    ledger = SpendLedger(db)
    assert ledger.reserve({"run_id": "b", "call_id": "next", "purpose": "productive"}, 0.002, 1)
    assert ledger.snapshot().held == 0


def test_run_cap_and_cache_failure_survive_new_gateway(db: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OASIS_PER_RUN_MAX_COST_USD", "0.005")
    fake = FakeLLM()
    fake.script(model=MODEL, messages=MESSAGES, response={"content": "ok", "cost_usd": 0.004})

    def fail_cache(*args: Any, **kwargs: Any) -> None:
        raise OSError("cache write failed")

    monkeypatch.setattr(JSONLSink, "write", fail_cache)
    with pytest.raises(OSError, match="cache write failed"):
        gateway(db, "a", fake).call(model=MODEL, messages=MESSAGES)
    assert db.get_cumulative_spend() == pytest.approx(0.004)
    with pytest.raises(GatewayHaltError):
        gateway(Database(db.db_path), "a", fake).call(model=MODEL, messages=MESSAGES)
    assert fake.call_count == 1
    assert SpendLedger(db).snapshot().held == 0
    assert SpendLedger(db).reserve({"run_id": "b", "call_id": "other", "purpose": "productive"}, 0.004, 1) is None


def test_blocked_entry_points_and_disabled_live_configuration(db: Database) -> None:
    headers = {"X-API-Key": "dev-local-key"}
    client = TestClient(create_app())
    request = {"task_id": "t", "mode": "live", "budget": BUDGET.model_dump(), "arm": "single_agent"}
    assert client.post("/v1/runs", json=request, headers=headers).status_code == 503
    assert client.post("/v1/benchmark/jobs", json={"name": "job", "mode": "live"}, headers=headers).status_code == 503
    ledger = SpendLedger(db)
    assert ledger.reserve({"run_id": "a", "call_id": "hold", "purpose": "productive"}, 0.01, 1) is None
    for path, body in [
        ("/v1/runs", request), ("/v1/benchmark/jobs", {"name": "job"}),
        ("/v1/plan", {"statement": "Review", "domain": "code_generation", "budget": BUDGET.model_dump()}),
    ]:
        assert client.post(path, json=body, headers=headers).status_code == 429
    status = client.get("/v1/spend", headers=headers).json()
    assert status["reserved_usd"] == 0.01 and status["ceiling_exceeded"]
    assert len(db.list_runs()) == 2


@pytest.mark.asyncio
async def test_runner_refuses_unconfigured_live_dispatch_and_blocked_matrix(db: Database, tmp_path: Path) -> None:
    runner = BenchmarkRunner(db=db, cache_dir=tmp_path / "calls")
    task = db.get_task("t")
    assert task is not None
    with pytest.raises(RuntimeError, match="explicit configuration"):
        await runner.run_task(task, arm="single_agent")
    assert runner.spend.snapshot().actual == 0 and not list((tmp_path / "calls").glob("*.jsonl"))
    assert runner.spend.reserve({"run_id": "a", "call_id": "hold", "purpose": "productive"}, 0.01, 1) is None
    with pytest.raises(RuntimeError, match="Global spend"):
        await runner.run_matrix([task], arms=["single_agent"])
    with pytest.raises(RuntimeError, match="Global spend"):
        await runner.run_task(task, arm="single_agent")


def test_emergency_exit_is_durable_in_an_isolated_process(db: Database) -> None:
    code = """
from oasis.db.models import Database
from oasis.db.spend import SpendLedger
ledger = SpendLedger(Database())
assert ledger.reserve({"call_id": "overrun", "run_id": "a", "purpose": "productive"}, 0.01, 1) is None
ledger.resolve("overrun", "settled", 0.012)
raise AssertionError("Process must stop at the kill threshold")
"""
    proc = subprocess.run([sys.executable, "-c", code], env=os.environ.copy(), timeout=30, check=False)
    assert proc.returncode == 70
    with db.get_connection() as conn:
        row = conn.execute("SELECT status, actual_nusd FROM spend_reservation WHERE call_id = 'overrun'").fetchone()
    assert tuple(row) == ("settled", int(0.012 * SCALE))
