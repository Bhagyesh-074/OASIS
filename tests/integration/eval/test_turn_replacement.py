"""Step 18 exercises the framework turn contract with an explicit replacement request."""

import json
import sqlite3
from pathlib import Path

import pytest

from oasis.adapters.langgraph_adapter import LangGraphAdapter
from oasis.db.migrate import apply_migrations
from oasis.db.models import (
    AgentInstanceRecord,
    Database,
    ReplacementEventRecord,
    RunRecord,
    TaskRecord,
)
from oasis.db.sinks import (
    SQLiteDecisionSink,
    SQLiteInjectionSink,
    SQLiteMemoryStore,
    SQLiteScoreSink,
)
from oasis.eval.lifecycle import RunControl
from oasis.eval.runner import RunContext
from oasis.eval.turns import TurnSession
from oasis.gateway import FakeLLM, Gateway, JSONLSink
from oasis.rbe.budget import Budget, BudgetState
from oasis.replacement.config import load_replacement_config
from oasis.replacement.engine import ReplacementEngine
from oasis.replacement.events import InMemoryReplacementEventSink
from oasis.replacement.templates import load_template_library
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.xai.decision_log import DecisionLog


def test_replacement_changes_next_gateway_request(tmp_path: Path) -> None:
    path = tmp_path / "turns.db"
    apply_migrations(path)
    db = Database(path)
    task = TaskRecord(
        task_id="triage", domain="support_triage", source="authored", split="eval",
        statement="Triage a checkout outage affecting every customer as P1 with immediate escalation to on-call engineering.",
    )
    db.insert_task(task)
    budget = Budget(max_tokens=80000, max_cost_usd=0.30, max_wall_seconds=150, max_calls=25)
    run = RunRecord(
        run_id="run", task_id=task.task_id, arm="full", framework="langgraph", mode="live",
        budget_json=budget.model_dump(), seed=1, status="running",
    )
    db.create_run(run)
    log = DecisionLog(run.run_id, SQLiteDecisionSink(db, run.run_id))
    state = BudgetState(budget)
    provider = FakeLLM()
    gateway = Gateway(JSONLSink(tmp_path / "calls.jsonl"), provider, decision_log=log, budget_state=state)
    adapter = LangGraphAdapter()
    context = RunContext(
        run=run, task=task, control=RunControl(), budget_state=state, decision_log=log,
        scores=SQLiteScoreSink(db, run.run_id), injections=SQLiteInjectionSink(db, run.run_id),
        memory=SQLiteMemoryStore(db, run.run_id), gateway=gateway, backend_type=FakeLLM, adapter=adapter,
    )
    library = load_template_library()
    initial = library.get("fast_cheap")
    incoming = library.get("accurate_slow")
    agent = AgentInstanceRecord(
        agent_id="first", run_id=run.run_id, role="researcher", role_slot="researcher",
        template_id=initial.template_id, model=initial.model, temperature=initial.temperature, active_from_step=1,
    )
    db.insert_agent_instance(agent)
    turns = TurnSession(context, [agent], [{"role": agent.role}])
    assert initial.system_prompt and incoming.system_prompt
    graph = turns.build(turns_per_role=6)
    engine = ReplacementEngine(
        load_replacement_config(), library, gateway.admission_controller, adapter, InMemoryReplacementEventSink(),
        log, RollingWindow(load_rtpm_config(), log), {agent.agent_id: initial.template_id},
    )
    history = []
    try:
        for event in adapter.run(graph, task.statement):
            if event["agent"] == "supervisor":
                continue
            output = turns.persist(event)
            history.append(output)
            if output.step == 3:
                flag = FlagEvent(agent.agent_id, 0.35, 0.5, 3, {"relevance": 0.27}, "relevance")
                swap = engine.handle_flag(
                    flag, runnable=graph, current_template_id=initial.template_id, step=output.step,
                    output_id=output.output_id, in_agent_id="second", context={"incident": "checkout"},
                    summary="Review the prior triage and page the on-call team.",
                )
                assert swap is not None and swap.outcome == "executed"
                turns.activate(swap, library.get(swap.template_id))
                with pytest.raises(ValueError, match="active turn"):
                    turns.activate(swap, incoming)
                with pytest.raises(RuntimeError, match="inactive agent"):
                    turns.complete_turn(agent.agent_id)
                assert not adapter.swap(graph, agent.agent_id, "stale")
                assert not adapter.swap(graph, "second", "first")
                prior = "\n".join(f"researcher: {row.content}" for row in history)
                provider.script(
                    model=incoming.model, temperature=incoming.temperature,
                    messages=[
                        {"role": "system", "content": f"You are the researcher agent. {incoming.system_prompt}"},
                        {"role": "user", "content": (
                            f"Task:\n{task.statement}\n\nPrior agent outputs:\n{prior}"
                            '\n\nHandoff:\nReview the prior triage and page the on-call team.\n{"incident": "checkout"}'
                        )},
                    ],
                    response={"content": "P1. Page on-call engineering immediately."},
                )
    finally:
        adapter.teardown()

    assert graph.state["task"] == task.statement and graph.state["status"] == "completed"
    assert graph.step_count == 12 and len(graph.swap_history) == 1
    assert graph.swap_history[0]["pre_swap_message_count"] == 6
    assert [row["content"] for row in graph.state["messages"] if row["agent"] != "supervisor"] == [
        row.content for row in history
    ]
    saved = Database(path)
    assert saved.get_agent_outputs(run.run_id) == history
    old, new = saved.get_agent_instances(run.run_id)
    assert old.active_to_step == 3 and new.active_from_step == 4
    assert new.role_slot == old.role_slot and new.replaces_agent_id == old.agent_id
    assert (new.template_id, new.model, new.temperature) == (incoming.template_id, incoming.model, incoming.temperature)
    assert [row.agent_id for row in history] == ["first"] * 3 + ["second"] * 3
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text("utf8").splitlines()]
    assert len(calls) == provider.call_count == gateway.call_count == state.calls == 6
    assert [row["run_id"] for row in calls] == [run.run_id] * 6
    assert [row["agent_id"] for row in calls] == [row.agent_id for row in history]
    assert [row["prompt_sha"] for row in calls] == [row.prompt_sha for row in history]
    assert [row["model"] for row in calls] == [initial.model] * 3 + [incoming.model] * 3
    assert [row["temperature"] for row in calls] == [initial.temperature] * 3 + [incoming.temperature] * 3
    assert initial.system_prompt in calls[2]["messages"][0]["content"]
    assert history[3].content == "P1. Page on-call engineering immediately."
    assert calls[2]["messages"][0] != calls[3]["messages"][0]
    assert incoming.system_prompt in calls[3]["messages"][0]["content"]
    request = calls[3]["messages"][1]["content"]
    assert all(row.content in request for row in history[:3])
    assert graph.state["handoffs"]["second"]["summary"] in request
    assert '{"incident": "checkout"}' in request
    assert state.supervision_tokens == 0 and engine.swaps_done == 1


def test_failed_successor_insert_rolls_back_predecessor(tmp_path: Path) -> None:
    path = tmp_path / "rollback.db"
    apply_migrations(path)
    db = Database(path)
    db.insert_task(TaskRecord(task_id="t", domain="support_triage", source="authored", split="eval", statement="Task"))
    db.create_run(RunRecord(
        run_id="r", task_id="t", arm="full", framework="langgraph", mode="live", seed=1,
        budget_json={}, status="running",
    ))
    old = AgentInstanceRecord(
        run_id="r", agent_id="old", role="worker", role_slot="worker", template_id="fast_cheap",
        model="gpt-4o-mini-2024-07-18", temperature=0.2, active_from_step=1,
    )
    db.insert_agent_instance(old)
    with pytest.raises(sqlite3.IntegrityError):
        db.replace_agent_instance(old.model_copy(update={"replaces_agent_id": "old", "active_from_step": 4}))
    assert Database(path).get_agent_instances("r") == [old]

    successor = old.model_copy(update={
        "agent_id": "new", "replaces_agent_id": "old", "active_from_step": 4, "template_id": "accurate_slow",
    })
    event = ReplacementEventRecord(
        run_id="r", step=3, out_agent_id="old", in_agent_id="new", outcome="executed",
        template_id="accurate_slow", trigger_dimension="relevance", justification="Confirmed replacement",
        output_id="missing",
    )
    with pytest.raises(ValueError, match="outgoing agent"):
        db.replace_agent_instance(successor, event=event)
    assert Database(path).get_agent_instances("r") == [old]
    assert not db.get_replacement_events("r")

    pending = event.model_copy(update={
        "output_id": None, "outcome": "pending", "swap_mode": "boundary",
        "in_agent_id": None, "candidate_agent_id": "new",
    })
    db.insert_replacement_event(pending)
    confirmation = pending.model_copy(update={"outcome": "executed", "in_agent_id": "new"})
    with db.get_connection() as conn:
        conn.execute("""CREATE TRIGGER reject_confirmation BEFORE UPDATE ON replacement_event
            BEGIN SELECT RAISE(ABORT, 'reject confirmation'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="reject confirmation"):
        db.replace_agent_instance(successor, event=confirmation)
    assert Database(path).get_agent_instances("r") == [old]
    assert db.get_replacement_events("r") == [pending]
