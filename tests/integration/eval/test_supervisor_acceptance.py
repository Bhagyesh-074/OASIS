"""Synthetic support triage trace from ADR-018, exercised through BenchmarkRunner."""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pytest
import pytest_asyncio
import sentence_transformers
from langgraph.graph.state import CompiledStateGraph

from oasis.adapters.langgraph_adapter import LangGraphAdapter, LangGraphRun
from oasis.cm import MemoryScope
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.eval.fixture_quality import reference_quality
from oasis.eval.lifecycle import request_cancellation
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget
from oasis.replacement.config import load_replacement_config
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.embedder import MiniLMEmbedder, load_encoder
from oasis.rtpm.escalation import should_escalate
from oasis.rtpm.l1_embed import score_l1
from oasis.rtpm.l2_judge import parse_judgment
from oasis.rtpm.scores import InMemoryScoreSink, ScoreRecord
from oasis.rtpm.scoring import monitor_composite
from oasis.tce import load_complexity_config
from oasis.tce.heuristic import estimate
from oasis.xai.decision_log import DecisionLog, InMemorySink

TASK = "Triage a checkout outage affecting every customer as P1 with immediate escalation to on-call engineering."
ANSWERS = (
    "Ask the customer to clear their browser cache.",
    "Send the ticket to the billing queue.",
    "Wait until tomorrow for another report.",
    "P1. Escalate the checkout outage to on-call engineering now.",
    "P1. Page on-call engineering immediately because all customers are blocked.",
    "P1. Page on-call engineering now and open an incident for the widespread checkout outage.",
)
REFERENCE = "P1. Page on-call engineering now and open an incident for the widespread checkout outage."
L1 = (0.20, 0.30, 0.30, 0.80, 0.90, 0.85)
L2 = (0.40, 0.40, 0.30)
MONITOR = (0.30, 0.35, 0.30, 0.80, 0.90, 0.85)
JUDGMENTS = tuple(
    json.dumps({"factuality": grade, "adherence": grade, "completeness": grade})
    for grade in L2
)
SCRIPT = (
    ANSWERS[0], JUDGMENTS[0], ANSWERS[1], JUDGMENTS[1], ANSWERS[2], JUDGMENTS[2],
    *ANSWERS[3:],
)


class TriageEmbeddings:
    """Unit vectors with a common task and role axis, independent of call order."""

    def encode(self, texts: list[str], *, normalize_embeddings: bool) -> np.ndarray:
        assert normalize_embeddings
        similarities = dict(zip(ANSWERS, L1, strict=True))
        rows = np.zeros((len(texts), 384))
        for index, text in enumerate(texts):
            cosine = similarities.get(text, 1.0)
            rows[index, :2] = (cosine, math.sqrt(1.0 - cosine**2))
        return rows


@pytest.fixture
def embeddings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Both TCE and RTPM use the external encoder. Leave their scoring logic intact.
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda *args, **kwargs: TriageEmbeddings())
    load_encoder.cache_clear()
    try:
        yield
    finally:
        load_encoder.cache_clear()


class TriageLLM(FakeLLM):
    """Bind the ordered script to the actual prompt hashes as the framework runs."""

    def __init__(self, script: tuple[str, ...] = SCRIPT, *, costs: tuple[float, ...] | None = None) -> None:
        super().__init__(default_fallback=False)
        self.responses = script
        self.costs = costs

    def quoted_cost(self, request: dict[str, Any]) -> float:
        if self.costs is not None:
            return self.costs[self.call_count]
        return super().quoted_cost(request)

    def complete(
        self, model: str, messages: list[dict[str, Any]], temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        index = self.call_count
        assert index < len(self.responses), "Unexpected extra provider call"
        if self.responses[index] in JUDGMENTS:
            assert temperature == 0
            assert self.responses[index - 1] in json.dumps(messages)
        else:
            assert TASK in json.dumps(messages)
        response: dict[str, Any] = {"content": self.responses[index]}
        if self.costs is not None:
            response["cost_usd"] = self.costs[index]
        self.script(
            model=model, messages=messages, temperature=temperature, tool_schema=tool_schema,
            response=response,
        )
        return super().complete(model, messages, temperature, tool_schema)


def test_triage_fixture_has_one_role_and_six_distinct_observations(embeddings: None) -> None:
    """Check the inputs independently so the missing full arm cannot hide fixture errors."""
    assert estimate(TASK, domain="support_triage").mvts == 1
    cfg = load_rtpm_config()
    encoder = MiniLMEmbedder()
    scores = [score_l1(answer, TASK, "Support triage", encoder, cfg) for answer in ANSWERS]
    assert scores == pytest.approx(L1)
    assert cfg.window_size == 3
    rng = random.Random(1)
    log = DecisionLog("triage", InMemorySink())
    sink = InMemoryScoreSink()
    for index, score in enumerate(scores):
        output_id = f"O{index + 1}"
        decision = should_escalate(score, cfg, rng, log)
        assert decision.escalate == (index < 3)
        sink.write(ScoreRecord(
            score_id=f"L1-{output_id}", output_id=output_id, layer="l1_embed",
            scorer_model=encoder.model_name, relevance=score, composite=score,
        ))
        if decision.escalate:
            sink.write(parse_judgment(JUDGMENTS[index]).record(
                score_id=f"L2-{output_id}", output_id=output_id, model="gpt-4o-2024-11-20", cost_usd=0.01,
            ))
        rows = list(sink.for_output(output_id).values())
        assert [row.layer for row in rows] == (["l1_embed", "l2_judge"] if index < 3 else ["l1_embed"])
        assert rows[0].relevance == pytest.approx(L1[index])
        if index < 3:
            assert rows[1].rubric_version == "support-triage-v0"
            assert rows[1].composite == pytest.approx(L2[index])
            assert (rows[1].factuality, rows[1].adherence, rows[1].completeness) == pytest.approx([L2[index]] * 3)
        assert monitor_composite(rows, escalation=decision, policy=cfg.composite_policy) == pytest.approx(MONITOR[index])
    assert len(sink.records) == 9
    assert reference_quality(ANSWERS[-1], reference=REFERENCE) == 1.0
    assert reference_quality(ANSWERS[-2], reference=REFERENCE) == 0.0


@pytest.fixture
def triage_case(tmp_path: Path, embeddings: None) -> tuple[Database, TaskRecord]:
    path = tmp_path / "outcome.db"
    apply_migrations(path)
    db = Database(path)
    task = TaskRecord(
        task_id="support-triage", domain="support_triage", source="authored", split="eval",
        statement=TASK, reference_answer=REFERENCE,
    )
    db.insert_task(task)
    return db, task


@pytest_asyncio.fixture
async def triage_run(
    tmp_path: Path, triage_case: tuple[Database, TaskRecord], monkeypatch: pytest.MonkeyPatch,
) -> tuple[Database, RunRecord, TriageLLM]:
    db, task = triage_case
    path = db.db_path
    assert db.list_config_memory() == []
    stored_task = db.get_task(task.task_id)
    assert stored_task is not None and stored_task.verifier_type is None and stored_task.verifier_spec is None
    provider = TriageLLM()
    published = []

    def publish(run_id: str, kind: str, data: dict[str, Any]) -> None:
        if kind == "replacement":
            stored = Database(path)
            event = stored.get_replacement_event(data["event_id"])
            assert event.run_id == run_id and event.quality_after == data["quality_after"]
            assert event.in_agent_id in {row.agent_id for row in stored.get_agent_instances(run_id)}
            published.append((event.event_id, provider.call_count, event.quality_after))

    monkeypatch.setattr("oasis.api.routes_runs.broadcast_run_event", publish)
    finalize = db.finalize_run
    attempts = []

    def finish(**kwargs: Any) -> bool:
        attempts.append(kwargs)
        return finalize(**kwargs)

    monkeypatch.setattr(db, "finalize_run", finish)
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    result = await runner.run_task(
        task, arm="full", framework="langgraph", seed=1,
        budget=Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=150, max_calls=25),
    )
    saved = Database(path)
    run = saved.get_run(result.run_id)
    assert run is not None and run.status == "completed", result.status_detail
    (swap,) = saved.get_replacement_events(run.run_id)
    assert published == [(swap.event_id, 6, None), (swap.event_id, 9, pytest.approx(0.85))]
    (attempt,) = attempts
    assert not saved.finalize_run(**attempt)
    return saved, run, provider


@pytest.mark.asyncio
async def test_native_langgraph_routes_successor_from_same_checkpoint_thread(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observe the native checkpoints at the public runner's output boundaries."""
    db, task = triage_case
    provider = TriageLLM()
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    original_run = LangGraphAdapter.run
    handles = []
    snapshots = []

    def observe(adapter: LangGraphAdapter, handle: LangGraphRun, prompt: str) -> Iterator[dict[str, Any]]:
        handles.append(handle)
        assert isinstance(handle.graph, CompiledStateGraph)
        for event in original_run(adapter, handle, prompt):
            snapshot = handle.graph.get_state(handle.run_config)
            assert snapshot.values["messages"][-1]["agent"] == event["agent"]
            snapshots.append(snapshot)
            yield event

    monkeypatch.setattr(LangGraphAdapter, "run", observe)
    result = await runner.run_task(task, arm="full", framework="langgraph", seed=1)
    assert result.status == "completed", result.status_detail
    assert json.loads(str(result.manifest_json))["library_versions"]["langgraph"] == "1.3.6"
    (handle,) = handles
    assert len(snapshots) == 12
    assert {s.config["configurable"]["thread_id"] for s in snapshots} == {handle.thread_id}
    assert len({s.config["configurable"]["checkpoint_id"] for s in snapshots}) == 12
    assert [s.values["step_count"] for s in snapshots] == list(range(1, 13))
    assert snapshots[5].next == ("supervisor",) and snapshots[6].next == ("slot_0",)
    assert snapshots[-1].next == () and snapshots[-1].values["status"] == "completed"
    assert handle.is_torn_down and handle.checkpoints.get_tuple(handle.run_config) is None

    saved = Database(db.db_path)
    outgoing, incoming = saved.get_agent_instances(result.run_id)
    (swap,) = saved.get_replacement_events(result.run_id)
    before, after = snapshots[5].values, snapshots[6].values
    assert before["routes"] == {outgoing.role: outgoing.agent_id}
    assert after["routes"] == {incoming.role: incoming.agent_id}
    assert after["messages"][:6] == before["messages"]
    assert after["messages"][-1]["target"] == incoming.agent_id == swap.in_agent_id
    assert after["last_swap"]["out_agent"] == outgoing.agent_id == swap.out_agent_id
    assert after["last_swap"]["pre_swap_message_count"] == 6
    handoff = after["handoffs"][incoming.agent_id]
    assert handoff["tokens"] == swap.handoff_tokens and handoff["summary"]

    calls = [json.loads(line) for line in (tmp_path / "calls" / "runs.jsonl").read_text("utf8").splitlines()]
    productive = [call for call in calls if call["purpose"] == "productive"]
    assert len(calls) == result.total_calls == provider.call_count == 9
    assert len(productive) == 6
    for index, (checkpoint, call) in enumerate(zip(snapshots[1::2], productive, strict=True)):
        message = checkpoint.values["messages"][-1]
        agent = outgoing if index < 3 else incoming
        assert message["content"] == ANSWERS[index]
        assert message["agent"] == call["agent_id"] == agent.agent_id
        assert message["call_id"] == call["call_id"]
        assert message["accounting"]["model"] == call["model"] == agent.model
        if index >= 3:
            prompt = call["messages"][1]["content"]
            assert all(answer in prompt for answer in ANSWERS[:index])
            assert handoff["summary"] in prompt and "Handoff:" in prompt
    assert outgoing.model != incoming.model


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [3, 4, 6])
async def test_native_ag2_boundary_lifecycle(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval: int,
) -> None:
    from autogen import GroupChat

    from oasis.adapters.autogen_adapter import AutoGenAdapter, AutoGenRunnable

    db, task = triage_case
    provider = TriageLLM()
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    original_run = AutoGenAdapter.run
    boundaries = []
    published = []
    handles = []

    def observe(adapter: AutoGenAdapter, handle: AutoGenRunnable, prompt: str) -> Iterator[dict[str, Any]]:
        handles.append(handle)
        assert isinstance(handle.groupchat, GroupChat)
        if interval == 3:
            assert handle.config["boundary_interval"] == 3
        else:
            handle.config["boundary_interval"] = interval
        for event in original_run(adapter, handle, prompt):
            if event.get("type") == "boundary_swap":
                speaker = handle.groupchat.agent_by_name(event["in_agent"])
                assert speaker is not None and handle.groupchat.agent_by_name(event["out_agent"]) is None
                boundaries.append((speaker, list(handle.groupchat.messages), provider.call_count))
            yield event

    def publish(run_id: str, kind: str, data: dict[str, Any]) -> None:
        if kind == "replacement" and data["quality_after"] is None:
            stored = Database(db.db_path)
            event = stored.get_replacement_event(data["event_id"])
            assert event.outcome == data["outcome"]
            published.append((event.outcome, len(stored.get_agent_instances(run_id)), provider.call_count))

    monkeypatch.setattr(AutoGenAdapter, "run", observe)
    monkeypatch.setattr("oasis.api.routes_runs.broadcast_run_event", publish)
    result = await runner.run_task(task, arm="full", framework="autogen")
    assert result.status == "completed", result.status_detail
    assert json.loads(str(result.manifest_json))["library_versions"]["ag2"] == "0.11.5"
    assert provider.call_count == result.total_calls == 9
    (handle,) = handles
    assert handle.is_torn_down and not handle.pending_swaps and not handle.groupchat.messages
    saved = Database(db.db_path)
    agents = saved.get_agent_instances(result.run_id)
    (event,) = saved.get_replacement_events(result.run_id)
    assert event.step == 3 and event.swap_mode == "boundary"
    assert published[0] == ("pending", 1, 6)
    decisions = [row.decision for row in saved.get_decisions(result.run_id)]
    assert decisions.count("replacement_pending") == 1
    assert saved.get_replacement_suppression_rate(result.run_id) == 0.0
    if interval == 6:
        assert not boundaries and published[1:] == [("cancelled", 1, 9)]
        assert event.outcome == "cancelled" and event.in_agent_id is None and event.candidate_agent_id
        assert len(agents) == 1 and agents[0].active_to_step is None
        assert decisions.count("replacement_cancelled") == 1 and "replace_agent" not in decisions
        return

    assert published[1:] == [("executed", 2, interval + 3)]
    assert decisions.count("replace_agent") == 1 and "replacement_cancelled" not in decisions
    outgoing, incoming = agents
    assert outgoing.active_to_step == interval and incoming.active_from_step == interval + 1
    assert event.outcome == "executed" and event.in_agent_id == incoming.agent_id == event.candidate_agent_id
    ((speaker, history, call_count),) = boundaries
    assert call_count == interval + 3 and speaker.name == incoming.agent_id
    assert speaker.model == incoming.model != outgoing.model
    assert [message["content"] for message in history] == list(ANSWERS[:interval])
    calls = [json.loads(line) for line in (tmp_path / "calls" / "runs.jsonl").read_text("utf8").splitlines()]
    productive = [call for call in calls if call["purpose"] == "productive"]
    assert [call["agent_id"] for call in productive] == [outgoing.agent_id] * interval + [incoming.agent_id] * (6 - interval)
    for index, call in enumerate(productive[interval:], interval):
        assert call["model"] == speaker.model
        assert speaker.system_message in call["messages"][0]["content"]
        prompt = call["messages"][1]["content"]
        assert "Handoff:" in prompt and all(answer in prompt for answer in ANSWERS[:index])


@pytest.mark.asyncio
async def test_native_ag2_failed_queue_decision_expires_pending_request(
    tmp_path: Path, triage_case: tuple[Database, TaskRecord],
) -> None:
    db, task = triage_case
    with db.get_connection() as conn:
        conn.execute("""CREATE TRIGGER reject_queue BEFORE INSERT ON decision_log
                        WHEN NEW.decision = 'replacement_pending'
                        BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
    runner = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=tmp_path / "calls")
    run = await runner.run_task(task, arm="full", framework="autogen")
    saved = Database(db.db_path)
    assert run.status == "failed" and run.status_detail == "execution_error: IntegrityError"
    assert run.total_calls == 6
    (event,) = saved.get_replacement_events(run.run_id)
    assert event.outcome == "cancelled" and event.in_agent_id is None
    (original,) = saved.get_agent_instances(run.run_id)
    assert original.active_to_step is None
    decisions = [row.decision for row in saved.get_decisions(run.run_id)]
    assert decisions.count("replacement_cancelled") == 1 and "replace_agent" not in decisions


@pytest.mark.asyncio
async def test_memory_hit_reuses_saved_successor_without_estimating(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, task = triage_case
    source = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=tmp_path / "source")
    first = await source.run_task(task, memory_scope=MemoryScope(session_id="warm"))
    assert first.status == "completed"
    (entry,) = db.list_config_memory()
    seed = json.loads(str(entry.config_json))["roles"][0]
    query = task.model_copy(update={"task_id": "second", "statement": TASK + " Please respond now."})
    db.insert_task(query)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A memory hit must bypass both estimators")

    monkeypatch.setattr("oasis.eval.runner.estimate_complexity", unexpected)
    monkeypatch.setattr("oasis.eval.runner.estimate_with_planner", unexpected)
    provider = TriageLLM((REFERENCE,) * 6)
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "hit")
    result = await runner.run_task(
        query, arm="full", use_memory=True,
        memory_scope=MemoryScope(session_id="warm", position=1),
    )
    assert result.status == "completed", result.status_detail
    saved = Database(db.db_path)
    team = saved.get_team_config(result.run_id)
    assert team is not None and team.origin == "memory"
    assert team.memory_mem_id == entry.mem_id and team.memory_similarity == pytest.approx(1.0)
    assert team.mvts_proposed is None and team.subscores_json is None
    (active,) = saved.get_agent_instances(result.run_id)
    assert active.agent_id != seed["agent_id"] and active.replaces_agent_id is None
    assert active.model == seed["model"] and active.template_id == seed["template_id"]
    assert active.temperature == seed["temperature"] and active.role == seed["role"]
    decisions = saved.get_decisions(result.run_id)
    assert decisions[0].decision == "retrieve_seed_hit"
    assert all(row.component != "TCE" for row in decisions)
    calls = [json.loads(line) for line in (tmp_path / "hit" / "runs.jsonl").read_text("utf8").splitlines()]
    assert len(calls) == provider.call_count == 6
    for call in calls:
        assert call["purpose"] == "productive" and call["agent_id"] == active.agent_id
        assert call["messages"][0]["content"] == seed["system_prompt"]
    new_entry = next(row for row in saved.list_config_memory() if row.source_run_id == result.run_id)
    assert json.loads(str(new_entry.complexity_json))["mem_id"] == entry.mem_id


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["reduce", "wrong-model", "wrong-dimension"])
async def test_stored_team_is_repriced_and_incompatible_embeddings_stop_before_dispatch(
    tmp_path: Path, triage_case: tuple[Database, TaskRecord], variant: str,
) -> None:
    from oasis.cm import pack_embedding
    from oasis.db.models import ConfigMemoryRecord
    from oasis.tce.roles import roles_for_size

    db, task = triage_case
    source = BenchmarkRunner(db=db, fake_llm=FakeLLM(), cache_dir=tmp_path / "source")
    budget = Budget(max_tokens=25000, max_cost_usd=1, max_wall_seconds=120, max_calls=20)
    prior = await source.run_task(
        task, arm="tce_rbe", use_memory=True, budget=budget, memory_scope=MemoryScope(session_id="test"),
    )
    assert prior.status == "completed"
    query = task.model_copy(update={"task_id": "new-case", "statement": TASK + " New incident."})
    db.insert_task(query)
    roles = roles_for_size(2)
    for role in roles:
        role["agent_id"] = "old-" + role["role"]
        role["est_tokens"] = 1
    model = load_complexity_config().sbert_model if variant != "wrong-model" else "other-encoder-v1"
    embedding = pack_embedding([1.0] + [0.0] * 383)
    entry = ConfigMemoryRecord(
        source_run_id=prior.run_id, task_id=task.task_id, domain=task.domain, statement=task.statement,
        embedding=embedding if variant != "wrong-dimension" else embedding[:8], embed_model=model,
        complexity_json={}, budget_json={}, config_json={"roles": roles, "team_size": 2},
        quality=1.0, cost_usd=0.01,
    )
    db.insert_config_memory(entry)
    provider = FakeLLM()
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "next")
    result = await runner.run_task(
        query, arm="tce_rbe", use_memory=True, budget=budget,
        memory_scope=MemoryScope(session_id="test", position=1),
    )
    team = db.get_team_config(result.run_id)
    decisions = db.get_decisions(result.run_id)
    if variant == "reduce":
        assert result.status == "completed"
        assert team is not None and team.origin == "memory" and team.memory_mem_id == entry.mem_id
        assert team.team_size == provider.call_count == 1
        assert [row.decision for row in decisions[:2]] == ["retrieve_seed_hit", "reduce_merge"]
        (merged,) = json.loads(str(team.roles_json))
        assert merged["est_tokens"] == 22500 and merged["merged_from"] == ["researcher", "analyst"]
    else:
        assert result.status == "failed" and result.status_detail.startswith("incompatible_embedding:")
        assert entry.mem_id in result.status_detail
        assert provider.call_count == result.total_calls == 0 and team is None
        assert [row.decision for row in decisions] == ["retrieve_incompatible"]


@pytest.mark.asyncio
async def test_matrix_isolates_warm_and_cold_sessions(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path,
) -> None:
    db, task = triage_case
    other = task.model_copy(update={"task_id": "other", "statement": TASK + " Follow up."})
    db.insert_task(other)
    provider = TriageLLM((REFERENCE,) * 24)
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "matrix")
    warm = await runner.run_matrix([task, other], arms=["full"], memory_condition="warm", concurrency=2)
    cold = await runner.run_matrix([other, task], arms=["full"], concurrency=2)
    assert all(run.status == "completed" for run in warm + cold)
    assert [run.memory_scope.position for run in warm] == [0, 1]
    assert warm[0].memory_scope.session_id == warm[1].memory_scope.session_id
    assert cold[0].memory_scope.session_id != warm[0].memory_scope.session_id
    assert all(run.memory_scope.condition == "cold" for run in cold)
    assert [db.get_team_config(run.run_id).origin for run in warm + cold] == [
        "estimator", "memory", "estimator", "estimator",
    ]
    assert {entry.source_run_id for entry in db.list_config_memory()} == {run.run_id for run in warm}
    assert all(db.get_decisions(run.run_id)[-1].decision == "skip_store" for run in cold)
    assert db.get_decisions(warm[1].run_id)[0].decision == "retrieve_seed_hit"
    with pytest.raises(ValueError, match="memory scope"):
        await runner.run_task(other, retry_of_run_id=warm[1].run_id, memory_scope=MemoryScope(session_id="new"))


def test_full_supervisor_support_triage(
    triage_run: tuple[Database, RunRecord, TriageLLM], tmp_path: Path,
) -> None:
    saved, run, provider = triage_run
    assert run.status == "completed" and run.compliant_all, run.status_detail
    assert saved.list_runs() == [run]
    team = saved.get_team_config(run.run_id)
    assert team is not None and team.team_size == team.mvts_proposed == 1
    assert team.origin == "estimator" and team.memory_mem_id is None

    outgoing, incoming = saved.get_agent_instances(run.run_id)
    assert outgoing.template_id == "fast_cheap" and incoming.template_id == "accurate_slow"
    assert outgoing.role_slot and outgoing.role_slot == incoming.role_slot
    assert incoming.replaces_agent_id == outgoing.agent_id
    assert outgoing.active_to_step == 3 and incoming.active_from_step == 4
    outputs = saved.get_agent_outputs(run.run_id)
    assert [row.step for row in outputs] == list(range(1, 7))
    assert [row.content for row in outputs] == list(ANSWERS)
    assert [row.agent_id for row in outputs] == [outgoing.agent_id] * 3 + [incoming.agent_id] * 3

    scores = saved.get_scores_for_run(run.run_id)
    assert len(scores) == 9
    for index, output in enumerate(outputs):
        layers = {row.layer: row for row in scores if row.output_id == output.output_id}
        assert set(layers) == ({"l1_embed", "l2_judge"} if index < 3 else {"l1_embed"})
        assert layers["l1_embed"].relevance == pytest.approx(L1[index])
        if index < 3:
            judge = layers["l2_judge"]
            assert judge.rubric_version == "support-triage-v0"
            assert judge.composite == pytest.approx(L2[index])
            assert (judge.factuality, judge.adherence, judge.completeness) == pytest.approx([L2[index]] * 3)

    (swap,) = saved.get_replacement_events(run.run_id)
    assert swap.outcome == "executed" and swap.step == 3
    assert swap.output_id == outputs[2].output_id
    assert (swap.out_agent_id, swap.in_agent_id) == (outgoing.agent_id, incoming.agent_id)
    assert swap.quality_before == pytest.approx(sum(MONITOR[:3]) / 3)
    assert swap.quality_after == pytest.approx(0.85)

    history = saved.get_decisions(run.run_id)
    assert all(row.justification.strip() for row in history)
    names = [row.decision for row in history]
    assert names.count("escalate_l2") == names.count("skip_l2") == 3
    sequence = [
        "retrieve_miss", "estimate_mvts", "flag_agent", "request_handoff", "handoff_budget_granted",
        "replace_agent", "post_swap_scored",
    ]
    assert [name for name in names if name in sequence] == sequence
    flag = history[names.index("flag_agent")]
    assert json.loads(flag.inputs_json)["window_scores"] == pytest.approx([0.30, 0.35, 0.30])
    assert json.loads(flag.inputs_json)["output_id"] == swap.output_id
    trace = {row.decision: json.loads(row.inputs_json) for row in history if row.decision in sequence}
    for key in ("request_handoff", "handoff_budget_granted", "replace_agent", "post_swap_scored"):
        assert trace[key]["event_id"] == swap.event_id
    request = trace["request_handoff"]
    assert request["role_slot"] == outgoing.role_slot
    assert request["matched_key"] == "relevance" and request["excluded"] == ["fast_cheap"]
    assert request["episode"] == trace["flag_agent"]["episode"]
    assert request["estimated_usd_per_1000_tokens"] == pytest.approx(0.01)
    assert request["output_id"] == outputs[2].output_id and request["template_id"] == incoming.template_id
    assert request["handoff_tokens"] == swap.handoff_tokens
    assert request["handoff_cost_usd"] == swap.handoff_cost_usd
    assert trace["post_swap_scored"]["scores"] == pytest.approx([0.80, 0.90, 0.85])
    assert trace["post_swap_scored"]["agent_id"] == incoming.agent_id
    observations = [json.loads(row.inputs_json) for row in history if row.decision == "monitor_scored"]
    assert [item["composite"] for item in observations] == pytest.approx(MONITOR)
    assert [item["output_id"] for item in observations] == [row.output_id for row in outputs]

    calls = [json.loads(line) for line in (tmp_path / "calls" / "runs.jsonl").read_text("utf8").splitlines()]
    assert provider.call_count == run.total_calls == len(calls) == 9
    assert [call["response"]["content"] for call in calls] == list(SCRIPT)
    assert all(call["run_id"] == run.run_id for call in calls)
    ids = {call["call_id"] for call in calls}
    admissions = saved.get_budget_events(run.run_id)
    assert len(ids) == len(admissions) == 9
    assert [event.call_id for event in admissions] == [call["call_id"] for call in calls]
    assert all(event.action == "allow" for event in admissions)
    assert [row.run_id for row in history] == [run.run_id] * len(history)
    assert len({row.decision_id for row in history}) == len(history)
    assert len({row.score_id for row in scores}) == len(scores)
    assert len({row.output_id for row in outputs}) == len(outputs)
    assert {row.output_id for row in scores} == {row.output_id for row in outputs}
    assert len(history) == 33
    assert [row.decision for row in history].count("preflight_fit") == 1
    productive = [call for call in calls if call["purpose"] == "productive"]
    judges = [call for call in calls if call["purpose"] == "supervision"]
    assert [call["call_id"] for call in productive] == [row.call_id for row in outputs]
    assert [call["trigger_id"] for call in judges] == [row.output_id for row in outputs[:3]]
    assert all(call["operation"] == "judge" for call in judges)
    assert [call["agent_id"] for call in judges] == [outgoing.agent_id] * 3
    judge_rows = [row for row in scores if row.layer == "l2_judge"]
    for row, call in zip(judge_rows, judges, strict=True):
        assert row.output_id == call["trigger_id"]
        assert row.scorer_model == call["model"] and row.cost_usd == call["cost_usd"]
    assert sum(row.cost_usd for row in judge_rows) == pytest.approx(run.supervision_cost_usd)
    assert sum((row.tokens_in or 0) + (row.tokens_out or 0) for row in outputs) == (
        run.total_tokens - run.supervision_tokens
    )
    assert [call["agent_id"] for call in productive] == [row.agent_id for row in outputs]
    assert [call["prompt_sha"] for call in productive] == [row.prompt_sha for row in outputs]
    assert sum(row.cost_usd or 0.0 for row in outputs) + run.supervision_cost_usd == pytest.approx(run.total_cost_usd)
    assert productive[2]["model"] == outgoing.model != incoming.model == productive[3]["model"]
    assert productive[2]["messages"][0] != productive[3]["messages"][0]
    assert team is not None
    initial = json.loads(str(team.roles_json))[0]
    assert productive[0]["messages"][0]["content"] == f"You are the {outgoing.role} agent. {initial['system_prompt']}"
    assert all(answer in productive[3]["messages"][1]["content"] for answer in ANSWERS[:3])
    assert "Handoff:" in productive[3]["messages"][1]["content"]
    assert run.total_tokens == sum(call["tokens_in"] + call["tokens_out"] for call in calls)
    assert run.total_cost_usd == pytest.approx(sum(call["cost_usd"] for call in calls))
    assert run.supervision_tokens == sum(call["tokens_in"] + call["tokens_out"] for call in judges)
    assert run.supervision_cost_usd == pytest.approx(sum(call["cost_usd"] for call in judges))


    _assert_finalization(saved, run)
    print("Synthetic support triage | turn | template | L1 | L2 | monitor")
    for index, output in enumerate(outputs):
        layers = {row.layer: row for row in scores if row.output_id == output.output_id}
        judge = layers.get("l2_judge")
        l2 = f"{judge.composite:.2f}" if judge else "skipped"
        agent = outgoing if output.agent_id == outgoing.agent_id else incoming
        print(f"{output.step} | {agent.template_id} | {layers['l1_embed'].relevance:.2f} | "
              f"{l2} | {observations[index]['composite']:.2f}")
    print(f"Swap after turn {swap.step} | window {swap.quality_before:.2f} to {swap.quality_after:.2f}")
    print(f"Productive | {len(productive)} calls | {run.total_tokens - run.supervision_tokens} tokens | "
          f"${run.total_cost_usd - run.supervision_cost_usd:.5f}")
    print(f"Judging | {len(judges)} calls | {run.supervision_tokens} tokens | ${run.supervision_cost_usd:.5f}")
    print(f"Total | {run.total_calls} calls | {run.total_tokens} tokens | ${run.total_cost_usd:.5f}")
    print(f"SQLite | {len(scores)} scores | {len(history)} decisions | 1 memory | final quality {run.quality_composite:.2f}")


def _assert_finalization(saved: Database, run: RunRecord) -> None:
    assert run.status == "completed"
    outputs = saved.get_agent_outputs(run.run_id)
    _, incoming = saved.get_agent_instances(run.run_id)
    (memory,) = saved.list_config_memory()
    assert saved.get_decisions(run.run_id)[-1].decision == "store_config"
    assert memory.source_run_id == run.run_id and memory.task_id == run.task_id
    assert run.quality_composite == reference_quality(outputs[-1].content, reference=REFERENCE) == 1.0
    assert memory.quality == run.quality_composite
    assert memory.cost_usd == pytest.approx(run.total_cost_usd)
    config = json.loads(memory.config_json) if isinstance(memory.config_json, str) else memory.config_json
    manifest = json.loads(str(run.manifest_json))
    assert manifest["final_config"] == config
    assert manifest["quality_policy"] == "support-triage-reference-v0"
    team = saved.get_team_config(run.run_id)
    assert team is not None and json.loads(str(team.roles_json))[0]["template_id"] == "fast_cheap"
    assert json.loads(str(memory.complexity_json)) == json.loads(str(team.subscores_json))
    assert json.loads(str(memory.budget_json)) == json.loads(str(run.budget_json))
    assert memory.statement == TASK and memory.domain == "support_triage"
    assert len(memory.embedding) == 384 * 4
    assert json.loads(saved.get_decisions(run.run_id)[-1].inputs_json)["mem_id"] == memory.mem_id
    (role,) = config["roles"]
    assert role["agent_id"] == incoming.agent_id and role["temperature"] == incoming.temperature
    assert role["role_slot"] == incoming.role_slot and "verify the answer" in role["system_prompt"]
    assert saved.list_config_memory() == [memory] and saved.get_run(run.run_id) == run
    assert role["template_id"] == incoming.template_id and role["model"] == incoming.model


@pytest.mark.asyncio
async def test_full_supervisor_budget_denial_keeps_original_agent(tmp_path: Path, embeddings: None) -> None:
    path = tmp_path / "denied.db"
    apply_migrations(path)
    db = Database(path)
    task = TaskRecord(
        task_id="support-triage", domain="support_triage", source="authored", split="eval", statement=TASK,
    )
    db.insert_task(task)
    provider = TriageLLM()
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    run = await runner.run_task(
        task, arm="full", framework="langgraph", seed=1,
        budget=Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=150, max_calls=6),
    )
    assert run.status == "halted_budget" and run.total_calls == provider.call_count == 6
    assert run.quality_composite is None and not db.list_config_memory()
    saved = Database(path)
    assert saved.get_run(run.run_id) == run and run.ended_at
    (agent,) = saved.get_agent_instances(run.run_id)
    assert agent.active_to_step is None
    (denial,) = saved.get_replacement_events(run.run_id)
    assert denial.outcome == "denied_budget" and denial.out_agent_id == agent.agent_id
    assert denial.in_agent_id is None and denial.quality_after is None
    outputs = saved.get_agent_outputs(run.run_id)
    assert len(outputs) == 3 and all(row.agent_id == agent.agent_id for row in outputs)
    assert denial.output_id == outputs[-1].output_id
    assert run.best_output == {"output_id": outputs[1].output_id, "content": outputs[1].content}
    trace = [row.decision for row in saved.get_decisions(run.run_id)]
    assert trace[-6:] == [
        "flag_agent", "request_handoff", "replacement_denied_budget", "replacement_aborted_budget",
        "admit_halt", "run_halt",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("reference", "quality"), [(None, None), ("Different answer", 0.0)])
async def test_unqualified_run_skips_memory(
    tmp_path: Path, embeddings: None, reference: str | None, quality: float | None,
) -> None:
    path = tmp_path / "skip.db"
    apply_migrations(path)
    db = Database(path)
    task = TaskRecord(
        task_id="triage", domain="support_triage", source="authored", split="eval",
        statement=TASK, reference_answer=reference,
    )
    db.insert_task(task)
    runner = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=tmp_path / "calls")
    run = await runner.run_task(task, arm="full", seed=1)
    assert run.status == "completed" and run.quality_composite == quality
    assert not db.list_config_memory()
    decision = db.get_decisions(run.run_id)[-1]
    assert decision.decision == "skip_store" and json.loads(decision.inputs_json)["quality"] == quality
    assert json.loads(str(run.manifest_json))["final_config"]["roles"][0]["template_id"] == "accurate_slow"


@pytest.mark.asyncio
async def test_failed_terminal_write_rolls_back_memory_and_preserves_usage(
    tmp_path: Path, triage_case: tuple[Database, TaskRecord],
) -> None:
    db, task = triage_case
    path = db.db_path
    with db.get_connection() as conn:
        conn.execute("""CREATE TRIGGER reject_store BEFORE INSERT ON decision_log
                        WHEN NEW.decision = 'store_config'
                        BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
    runner = BenchmarkRunner(db=db, fake_llm=TriageLLM(), cache_dir=tmp_path / "calls")
    run = await runner.run_task(task, arm="full", seed=1)
    saved = Database(path)
    assert saved.get_run(run.run_id) == run and run.ended_at
    assert run.status == "failed" and run.status_detail == "finalization_error: IntegrityError"
    assert run.total_calls == 9 and run.supervision_tokens > 0 and run.total_cost_usd > 0
    assert run.quality_composite is None and not saved.list_config_memory()
    assert "final_config" not in json.loads(str(run.manifest_json))
    assert saved.get_decisions(run.run_id)[-1].decision == "post_swap_scored"


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_handoff", [False, True])
async def test_original_agent_completes(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path, refuse_handoff: bool,
) -> None:
    db, task = triage_case
    # Leave $0.0008 after six calls. The handoff needs $0.00128, but three
    # further cheap turns still fit. The first three outputs trigger a flag.
    if refuse_handoff:
        provider = TriageLLM(SCRIPT, costs=(0.0032,) * 6 + (0.0001,) * 3)
    else:
        provider = TriageLLM(ANSWERS[3:] * 2)
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    result = await runner.run_task(
        task, budget=Budget(max_tokens=80000, max_cost_usd=0.02, max_wall_seconds=150, max_calls=25),
    )
    saved = Database(db.db_path)
    run = saved.get_run(result.run_id)
    assert run == result and run.status == "completed" and run.ended_at
    assert run.quality_composite == 1.0 and run.compliant_all
    assert run.total_calls == provider.call_count == (9 if refuse_handoff else 6)
    (agent,) = saved.get_agent_instances(run.run_id)
    outputs = saved.get_agent_outputs(run.run_id)
    assert len(outputs) == 6 and all(row.agent_id == agent.agent_id for row in outputs)
    assert outputs[-1].content == REFERENCE
    events = saved.get_replacement_events(run.run_id)
    decisions = [row.decision for row in saved.get_decisions(run.run_id)]
    assert "replace_agent" not in decisions
    if refuse_handoff:
        (denial,) = events
        assert denial.outcome == "denied_budget" and denial.output_id == outputs[2].output_id
        assert denial.in_agent_id is None and denial.out_agent_id == agent.agent_id
        assert decisions.count("replacement_denied_budget") == decisions.count("replacement_aborted_budget") == 1
        (refusal,) = [row for row in saved.get_decisions(run.run_id) if row.decision == "replacement_denied_budget"]
        evidence = json.loads(refusal.inputs_json)
        assert evidence["dimension"] == "cost" and evidence["event_id"] == denial.event_id
        assert evidence["estimated_cost_usd"] == pytest.approx(0.00128)
        assert run.total_cost_usd == pytest.approx(0.0195)
    else:
        assert not events and "flag_agent" not in decisions
    (memory,) = saved.list_config_memory()
    assert memory.source_run_id == run.run_id
    assert json.loads(str(run.manifest_json))["final_config"]["roles"][0]["agent_id"] == agent.agent_id


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_persistent_weakness_stops_at_cap_or_exhaustion(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int,
) -> None:
    db, task = triage_case
    config = replace(load_replacement_config(), max_replacements_per_run=limit)
    monkeypatch.setattr("oasis.eval.runner.load_replacement_config", lambda **kwargs: config)
    provider = TriageLLM(SCRIPT[:6] * 2)
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    result = await runner.run_task(task)
    saved = Database(db.db_path)
    run = saved.get_run(result.run_id)
    assert run == result and run.status == "completed" and run.ended_at
    assert run.total_calls == provider.call_count == 12
    assert run.quality_composite == 0.0 and not saved.list_config_memory()
    original, successor = saved.get_agent_instances(run.run_id)
    outputs = saved.get_agent_outputs(run.run_id)
    assert [row.agent_id for row in outputs] == [original.agent_id] * 3 + [successor.agent_id] * 3
    swap, denial = saved.get_replacement_events(run.run_id)
    assert swap.outcome == "executed" and swap.in_agent_id == successor.agent_id
    assert swap.quality_after == pytest.approx(sum(MONITOR[:3]) / 3)
    assert denial.outcome == ("denied_cap" if limit == 1 else "denied_exhausted")
    assert denial.out_agent_id == successor.agent_id
    assert denial.handoff_tokens is None and denial.template_id is None
    assert denial.in_agent_id is None and denial.output_id == outputs[-1].output_id
    decisions = saved.get_decisions(run.run_id)
    assert sum(row.decision == "request_handoff" for row in decisions) == 1
    (reason,) = [row for row in decisions if row.decision == f"replacement_{denial.outcome}"]
    evidence = json.loads(reason.inputs_json)
    assert evidence["event_id"] == denial.event_id
    if limit == 1:
        assert evidence["swaps_done"] == evidence["max_replacements_per_run"] == 1
    else:
        assert evidence["excluded"] == ["accurate_slow", "fast_cheap"]
        assert evidence["already_used"] == ["accurate_slow"]
    assert saved.get_replacement_suppression_rate(run.run_id) == 0.5


@pytest.mark.asyncio
async def test_tiny_budget_halts_before_next_turn(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path,
) -> None:
    db, task = triage_case
    provider = TriageLLM((REFERENCE,), costs=(0.01499,))
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    # The team fits the initial estimate. The first charge leaves $0.00001
    # for the next call, which cannot fit even at the cheap model's rate.
    result = await runner.run_task(
        task, budget=Budget(max_tokens=15000, max_cost_usd=0.015, max_wall_seconds=150, max_calls=4),
    )
    saved = Database(db.db_path)
    run = saved.get_run(result.run_id)
    assert run == result and run.status == "halted_budget" and run.ended_at
    assert run.total_calls == provider.call_count == 1
    allowed, refused = saved.get_budget_events(run.run_id)
    assert allowed.action == "allow" and refused.action == "halt" and refused.dimension == "cost"
    assert refused.remaining == pytest.approx(0.00001)
    (output,) = saved.get_agent_outputs(run.run_id)
    assert output.call_id == allowed.call_id
    assert run.best_output == {"output_id": output.output_id, "content": REFERENCE}
    assert run.quality_composite is None and not saved.list_config_memory()
    assert not saved.get_replacement_events(run.run_id)
    assert [row.decision for row in saved.get_decisions(run.run_id)][-2:] == ["admit_halt", "run_halt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel,fail", [(False, True), (True, False), (True, True)])
async def test_terminal_state_during_teardown(
    triage_case: tuple[Database, TaskRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    cancel: bool, fail: bool,
) -> None:
    db, task = triage_case
    provider = TriageLLM()
    runner = BenchmarkRunner(db=db, fake_llm=provider, cache_dir=tmp_path / "calls")
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    teardown = LangGraphAdapter.teardown
    calls = []
    terminal = []

    def pause(adapter: LangGraphAdapter) -> None:
        calls.append(adapter)
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(timeout=10):
            raise TimeoutError("Teardown was not released")
        teardown(adapter)
        if fail:
            raise RuntimeError("Teardown failed")

    def publish(run_id: str, kind: str, data: dict[str, Any]) -> None:
        if kind == "run_completed":
            saved = Database(db.db_path).get_run(run_id)
            assert saved is not None and saved.status == data["status"]
            terminal.append(saved.status)

    monkeypatch.setattr(LangGraphAdapter, "teardown", pause)
    monkeypatch.setattr("oasis.eval.runner.broadcast_run_event", publish)
    worker = asyncio.create_task(runner.run_task(task, run_id="cleanup"))
    cancellation = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=30)
        if cancel:
            cancellation = asyncio.create_task(request_cancellation(db, "cleanup"))
            await asyncio.sleep(0)
            assert not cancellation.done()
        pending = Database(db.db_path).get_run("cleanup")
        assert pending is not None and pending.status == "running" and pending.ended_at is None
        assert not worker.done() and not terminal and not db.list_config_memory()
    finally:
        release.set()
    result = await worker
    if cancellation is not None:
        assert not await cancellation
    saved = Database(db.db_path)
    run = saved.get_run("cleanup")
    assert run == result and run.ended_at and run.status == ("cancelled" if cancel else "failed")
    assert run.status_detail == ("adapter_teardown_error: RuntimeError" if fail else "Cancelled by user request")
    assert len(calls) == 1 and terminal == [run.status]
    assert run.total_calls == provider.call_count == 9 and run.supervision_tokens > 0
    assert run.total_cost_usd == pytest.approx(0.01343)
    assert saved.get_agent_outputs(run.run_id)[-1].content == REFERENCE
    assert run.quality_composite is None and not saved.list_config_memory()
    assert "final_config" not in json.loads(str(run.manifest_json))
    assert saved.get_decisions(run.run_id)[-1].decision == "post_swap_scored"
