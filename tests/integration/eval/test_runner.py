"""Integration tests for BenchmarkRunner matrix execution and ablation integrity (FR-26, TESTING.md)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.runner import (
    BenchmarkRunner,
    ReplayCacheMissError,
    _LiteLLMBackend,
    _ReplayLLMBackend,
)
from oasis.gateway._hash import hash_request
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.rbe.budget import Budget
from oasis.tce.types import Estimate, SubScores
from oasis.xai.decision_log import InMemorySink, assert_all_justified


@pytest.fixture
def runner_env(tmp_path: Path) -> tuple[Database, BenchmarkRunner]:
    """Fixture providing an isolated database and BenchmarkRunner."""
    db_file = tmp_path / "runner_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    runner = BenchmarkRunner(
        db=db,
        concurrency=4,
        mode="live",
        cache_dir=tmp_path / "cache",
        fake_llm=FakeLLM(),
    )
    return db, runner


@pytest.mark.asyncio
async def test_runner_shares_decision_log_for_planning_and_execution(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="shared_log", domain="code_generation", source="mbpp",
        statement="Write a parser", split="eval",
    )
    db.insert_task(task)
    sink = InMemorySink()
    monkeypatch.setattr("oasis.eval.runner.InMemorySink", lambda: sink)
    result = await runner.run_task(
        task, arm="rbe_only", seed=1,
        budget=Budget(max_tokens=40000, max_cost_usd=1, max_wall_seconds=120, max_calls=20),
    )
    assert result.status == "completed"
    assert all(record.run_id == result.run_id for record in sink.records)
    assert_all_justified(sink.records)
    names = [record.decision for record in sink.records]
    assert "reduce_merge" in names
    assert "admit_allow" in names
    assert names.index("reduce_merge") < names.index("admit_allow")


@pytest.mark.asyncio
async def test_smoke_matrix_execution(runner_env: tuple[Database, BenchmarkRunner]) -> None:
    """FR-26: Execute matrix across tasks and arms with bounded concurrency."""
    db, runner = runner_env

    # Seed 2 tasks
    tasks = [
        TaskRecord(task_id="task_1", domain="code_generation", source="mbpp", statement="Write fibonacci function", split="eval"),
        TaskRecord(task_id="task_2", domain="research_qa", source="hotpotqa", statement="Summarize multi-agent consensus", split="eval"),
    ]
    for t in tasks:
        db.insert_task(t)

    arms = ["vanilla_fixed", "rbe_only"]
    seeds = [1]

    results = await runner.run_matrix(tasks=tasks, arms=arms, seeds=seeds, job_id="smoke_job", concurrency=2)
    assert len(results) == 4  # 2 tasks * 2 arms * 1 seed

    for r in results:
        assert r.status in ("completed", "halted_budget")
        assert r.total_tokens > 0
        assert r.wall_ms is not None

    for run in results:
        assert db.get_replacement_events(run.run_id) == []
        assert run.quality_composite is None


@pytest.mark.asyncio
async def test_unimplemented_arms_are_rejected_before_run_creation(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """Do not include hard-coded monitor/replacement behavior in experiment results."""
    db, runner = runner_env
    task = TaskRecord(
        task_id="task_full",
        domain="code_generation",
        source="mbpp",
        statement="Write a sorting function",
        split="eval",
    )
    db.insert_task(task)

    with pytest.raises(NotImplementedError, match="RTPM and replacement pipelines"):
        await runner.run_task(task, arm="full", seed=1)
    with pytest.raises(NotImplementedError, match="RTPM and replacement pipelines"):
        await runner.run_matrix([task], arms=["vanilla_fixed", "full"])

    assert db.list_runs() == []
    assert runner.fake_llm is not None
    assert runner.fake_llm.call_count == 0


@pytest.mark.asyncio
async def test_unknown_and_oracle_arms_are_rejected(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="task_unknown_arm",
        domain="code_generation",
        source="mbpp",
        statement="Write a sorting function",
        split="eval",
    )
    db.insert_task(task)

    with pytest.raises(ValueError, match="Unsupported benchmark arm"):
        await runner.run_task(task, arm="unknown_arm")
    with pytest.raises(NotImplementedError, match="oracle team-size sweep"):
        await runner.run_task(task, arm="oracle")

    assert db.list_runs() == []


@pytest.mark.asyncio
async def test_matrix_rejects_calibration_tasks_before_creating_runs(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """Calibration examples must never enter evaluation-arm runs."""
    db, runner = runner_env
    calibration_task = TaskRecord(
        task_id="calibration_only",
        domain="code_generation",
        source="mbpp",
        statement="Return the input unchanged",
        split="calibration",
    )
    db.insert_task(calibration_task)

    with pytest.raises(ValueError, match="evaluation-split"):
        await runner.run_matrix([calibration_task], arms=["single_agent"], seeds=[1])

    assert db.list_runs() == []
    assert runner.fake_llm is not None
    assert runner.fake_llm.call_count == 0


@pytest.mark.asyncio
async def test_matrix_rejects_invalid_execution_bounds(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    _, runner = runner_env
    task = TaskRecord(
        task_id="bounded_task",
        domain="code_generation",
        source="mbpp",
        statement="Return the input unchanged",
        split="eval",
    )

    with pytest.raises(ValueError, match="tranche_size"):
        await runner.run_matrix([task], arms=["single_agent"], tranche_size=0)
    with pytest.raises(ValueError, match="concurrency"):
        await runner.run_matrix([task], arms=["single_agent"], concurrency=0)


@pytest.mark.asyncio
async def test_tce_arm_uses_configured_estimator_and_persists_run_decision(
    runner_env: tuple[Database, BenchmarkRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="tce_task",
        domain="code_generation",
        source="mbpp",
        statement="Design, implement, and test a parser.",
        split="eval",
    )
    db.insert_task(task)

    def estimate(statement: str, domain: str) -> Estimate:
        assert statement == task.statement
        assert domain == task.domain
        return Estimate(
            mvts=8,
            subscores=SubScores(subtask_count=3, skill_clusters=2, dep_density=0.5),
            weights={"subtask_count": 0.4, "skill_clusters": 0.4, "dep_density": 0.2},
            contributions={
                "subtask_count": 0.2,
                "skill_clusters": 0.1,
                "dep_density": 0.1,
            },
            subtasks=["Design", "implement", "test"],
            justification="MVTS=8 from the configured estimator",
            latency_ms=1.0,
        )

    monkeypatch.setattr("oasis.eval.runner.estimate_complexity", estimate)

    result = await runner.run_task(task, arm="tce_only", seed=1)

    team = db.get_team_config(result.run_id)
    assert team is not None
    assert team.team_size == 8
    roles = (
        json.loads(team.roles_json)
        if isinstance(team.roles_json, str)
        else team.roles_json
    )
    role_names = [role["role"] for role in roles]
    assert len(set(role_names)) == 8
    decisions = db.get_decisions(result.run_id)
    assert len(decisions) == 1
    assert decisions[0].component == "TCE"
    assert decisions[0].decision == "estimate_mvts"
    assert decisions[0].justification == "MVTS=8 from the configured estimator"


@pytest.mark.asyncio
async def test_matrix_calls_are_concurrent_but_bounded(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """The matrix semaphore allows parallel provider waits without exceeding its limit."""
    db, runner = runner_env

    class SlowFakeLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self._lock = threading.Lock()
            self.active_calls = 0
            self.max_active_calls = 0

        def complete(
            self,
            model: str,
            messages: list[dict[str, Any]],
            temperature: float = 0.0,
            tool_schema: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            with self._lock:
                self.active_calls += 1
                self.max_active_calls = max(self.max_active_calls, self.active_calls)
            try:
                time.sleep(0.05)
                return super().complete(model, messages, temperature, tool_schema)
            finally:
                with self._lock:
                    self.active_calls -= 1

    fake_llm = SlowFakeLLM()
    runner.fake_llm = fake_llm
    tasks = [
        TaskRecord(
            task_id=f"parallel_{idx}",
            domain="code_generation",
            source="mbpp",
            statement=f"Write function {idx}",
            split="eval",
        )
        for idx in range(2)
    ]
    for task in tasks:
        db.insert_task(task)

    results = await runner.run_matrix(
        tasks=tasks,
        arms=["single_agent"],
        seeds=[1],
        job_id="parallel_job",
        concurrency=2,
    )

    assert all(result.status == "completed" for result in results)
    assert fake_llm.max_active_calls == 2


def test_litellm_backend_normalizes_provider_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live provider responses are adapted to the gateway accounting shape."""
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        model="gpt-4o-mini-2024-07-18",
    )
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: response)
    monkeypatch.setattr(
        litellm,
        "completion_cost",
        lambda *, completion_response: 0.001,
    )

    result = _LiteLLMBackend().complete(
        model="gpt-4o-mini-2024-07-18",
        messages=[{"role": "user", "content": "hello"}],
    )

    assert result["content"] == "answer"
    assert result["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }
    assert result["cost_usd"] == 0.001


def test_replay_backend_uses_prompt_hash_and_reports_cache_miss(tmp_path: Path) -> None:
    """Replay returns recorded responses and makes a cache miss explicit."""
    model = "gpt-4o-mini-2024-07-18"
    messages = [{"role": "user", "content": "hello"}]
    response = {
        "content": "cached answer",
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "cost_usd": 0.00004,
        "latency_ms": 3.0,
    }
    sink = JSONLSink(tmp_path / "cache.jsonl")
    sink.write(
        prompt_sha=hash_request(model, messages, 0.0, None),
        model=model,
        messages=messages,
        temperature=0.0,
        tool_schema=None,
        response=response,
        tokens_in=2,
        tokens_out=2,
        cost_usd=0.00004,
        latency_ms=3.0,
    )
    backend = _ReplayLLMBackend(sink)

    assert backend.complete(model, messages) == response
    with pytest.raises(ReplayCacheMissError, match="No cached response"):
        backend.complete(model, [{"role": "user", "content": "uncached"}])


@pytest.mark.asyncio
async def test_replay_run_reads_cache_without_overwriting_it(tmp_path: Path) -> None:
    """A replay run reads the live cache and writes its audit log separately."""
    db_file = tmp_path / "replay_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    cache_dir = tmp_path / "cache"
    task = TaskRecord(
        task_id="task_replay",
        domain="code_generation",
        source="mbpp",
        statement="Write fibonacci function",
        split="eval",
    )
    db.insert_task(task)

    model = "gpt-4o-mini-2024-07-18"
    messages = [
        {
            "role": "system",
            "content": "You are the generalist agent. Work on the task and use prior agent output where helpful.",
        },
        {"role": "user", "content": "Task:\nWrite fibonacci function"},
    ]
    response = {
        "content": "cached fibonacci implementation",
        "model": model,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "cost_usd": 0.00015,
        "latency_ms": 4.0,
    }
    source_sink = JSONLSink(cache_dir / "replay-job.jsonl")
    source_sink.write(
        prompt_sha=hash_request(model, messages, 0.2, None),
        model=model,
        messages=messages,
        temperature=0.2,
        tool_schema=None,
        response=response,
        tokens_in=10,
        tokens_out=5,
        cost_usd=0.00015,
        latency_ms=4.0,
    )

    runner = BenchmarkRunner(db=db, mode="replay", cache_dir=cache_dir)
    result = await runner.run_task(
        task,
        arm="single_agent",
        seed=1,
        job_id="replay-job",
    )

    assert result.status == "completed"
    assert result.total_calls == 1
    assert source_sink.all_hashes() == [hash_request(model, messages, 0.2, None)]
    stored = db.get_agent_outputs(result.run_id)
    assert len(stored) == 1
    assert stored[0].content == response["content"]


@pytest.mark.asyncio
async def test_replay_cache_miss_is_recorded_as_failed_run(tmp_path: Path) -> None:
    """A missing replay entry is surfaced in persisted run status, not left running."""
    db_file = tmp_path / "replay_miss_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="task_replay_miss",
        domain="code_generation",
        source="mbpp",
        statement="Write a binary search function",
        split="eval",
    )
    db.insert_task(task)
    runner = BenchmarkRunner(
        db=db,
        mode="replay",
        cache_dir=tmp_path / "empty_cache",
    )

    result = await runner.run_task(
        task,
        arm="single_agent",
        seed=1,
        job_id="missing-job",
    )

    assert result.status == "failed"
    assert result.status_detail is not None
    assert result.status_detail.startswith("cache_miss_in_replay:")


@pytest.mark.asyncio
async def test_tiny_budget_halt_behavior(runner_env: tuple[Database, BenchmarkRunner]) -> None:
    """FR-8: Deliberately tiny budget terminates with status halted_budget without raising."""
    db, runner = runner_env

    task = TaskRecord(task_id="task_tiny", domain="quant_analysis", source="gsm8k", statement="Calculate prime factors", split="eval")
    db.insert_task(task)

    tiny_budget = Budget(max_tokens=10, max_cost_usd=0.00001, max_wall_seconds=1.0, max_calls=1)

    result = await runner.run_task(task, arm="rbe_only", seed=1, budget=tiny_budget)
    assert result.status == "halted_budget"
    assert result.status_detail is not None
    assert "halt" in result.status_detail.lower() or "budget" in result.status_detail.lower()
