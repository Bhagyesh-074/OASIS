"""Integration tests wiring ReplacementEngine with real RBE, RTPM, and Adapters."""

from __future__ import annotations

import pytest

from oasis.adapters.autogen_adapter import AutoGenAdapter
from oasis.adapters.crewai_stub import CrewAIStub
from oasis.adapters.langgraph_adapter import LangGraphAdapter
from oasis.rbe.admission import AdmissionController
from oasis.rbe.budget import Budget, BudgetState
from oasis.replacement.config import load_replacement_config
from oasis.replacement.engine import ReplacementEngine
from oasis.replacement.events import InMemoryReplacementEventSink
from oasis.replacement.handoff import HandoffBuilder
from oasis.replacement.templates import load_template_library
from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.rolling_window import RollingWindow
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified


def _trigger_rtpm_flag(rw: RollingWindow, agent_id: str) -> object:
    flag = None
    for val in (0.2, 0.25, 0.3):
        flag = rw.add(agent_id, val, {"factuality": val, "relevance": 0.9})
    assert flag is not None
    return flag


class TestReplacementIntegration:
    """Real AdmissionController + RollingWindow + DecisionLog + Adapters (FR-17..19)."""

    def test_real_admission_controller_denies_handoff_and_blocks_swap(self) -> None:
        """FR-17 integration: tight Budget forces RBE refusal and blocks LangGraph swap."""
        xai_sink = InMemorySink()
        log = DecisionLog(run_id="run-re-int-deny", sink=xai_sink)
        rw = RollingWindow(RTPMConfig(window_size=3, flag_threshold=0.5), log)
        budget_state = BudgetState(
            Budget(
                max_tokens=50,
                max_cost_usd=0.0005,
                max_wall_seconds=30.0,
                max_calls=10,
            )
        )
        admission = AdmissionController(
            budget_state, run_id="run-re-int-deny", decision_log=log
        )
        adapter = LangGraphAdapter()
        runnable = adapter.build({"roles": ["researcher"]})
        event_sink = InMemoryReplacementEventSink()
        engine = ReplacementEngine(
            load_replacement_config(),
            load_template_library(),
            admission,
            adapter,
            event_sink,
            log,
            rw,
            {"researcher": "fast_cheap"},
            handoff_builder=HandoffBuilder(lambda _d: (250, 0.0025)),
            run_id="run-re-int-deny",
        )

        flag = rw.add("researcher", 0.2, {"factuality": 0.2})
        assert flag is None
        rw.add("researcher", 0.2, {"factuality": 0.2})
        flag = rw.add("researcher", 0.2, {"factuality": 0.2})
        assert flag is not None

        ev = engine.handle_flag(
            flag,
            runnable=runnable,
            current_template_id="fast_cheap",
            step=3,
        )
        assert ev is not None
        assert ev.outcome == "denied_budget"
        assert ev.handoff_tokens == 250
        assert ev.handoff_cost_usd == pytest.approx(0.0025)
        assert engine.swaps_done == 0
        assert len(runnable.swap_history) == 0
        assert budget_state.tokens == 0

        decisions = [(r.component, r.decision) for r in xai_sink.records]
        assert ("RBE", "replacement_denied_budget") in decisions
        assert ("RE", "replacement_aborted_budget") in decisions
        assert_all_justified(xai_sink.records)

    def test_real_langgraph_mid_run_swap_preserves_state_and_records_h4(self) -> None:
        """FR-18 integration: mid-run LangGraph swap preserves state and updates budget."""
        xai_sink = InMemorySink()
        log = DecisionLog(run_id="run-re-int-lg", sink=xai_sink)
        rw = RollingWindow(RTPMConfig(window_size=3, flag_threshold=0.5), log)
        budget_state = BudgetState(
            Budget(
                max_tokens=5000,
                max_cost_usd=1.0,
                max_wall_seconds=60.0,
                max_calls=20,
            )
        )
        admission = AdmissionController(
            budget_state, run_id="run-re-int-lg", decision_log=log
        )
        adapter = LangGraphAdapter()
        runnable = adapter.build({"roles": ["researcher"]})
        runnable.state["messages"].append({"agent": "researcher", "content": "prior work"})
        event_sink = InMemoryReplacementEventSink()
        engine = ReplacementEngine(
            load_replacement_config(),
            load_template_library(),
            admission,
            adapter,
            event_sink,
            log,
            rw,
            {"researcher": "fast_cheap"},
            handoff_builder=HandoffBuilder(lambda _d: (200, 0.002)),
            run_id="run-re-int-lg",
        )

        rw.add("researcher", 0.1, {"factuality": 0.1})
        rw.add("researcher", 0.2, {"factuality": 0.2})
        flag = rw.add("researcher", 0.3, {"factuality": 0.3})
        assert flag is not None

        ev = engine.handle_flag(
            flag,
            runnable=runnable,
            current_template_id="fast_cheap",
            step=3,
            context={"step": 3},
        )
        assert ev is not None
        assert ev.outcome == "executed"
        assert ev.swap_mode == "immediate"
        assert ev.in_agent_id is not None
        # Pre-swap accumulated state preserved
        assert len(runnable.state["messages"]) == 1
        assert runnable.state["handoffs"][ev.in_agent_id]["tokens"] == 200
        assert runnable.supervisor.route_table["researcher"] == ev.in_agent_id
        # Budget consumed and window reset
        assert budget_state.tokens == budget_state.cost_usd == budget_state.calls == 0
        assert budget_state.remaining("max_tokens") == 5000
        assert budget_state.remaining("max_calls") == 20
        assert rw.window_scores("researcher") == []

        # H4 post-swap quality_after populated on window_size scores
        engine.record_post_swap_score(ev.in_agent_id, 0.8)
        engine.record_post_swap_score(ev.in_agent_id, 0.9)
        engine.record_post_swap_score(ev.in_agent_id, 1.0)
        assert event_sink.get(ev.event_id).quality_after == pytest.approx(0.9)
        assert_all_justified(xai_sink.records)

    def test_real_autogen_boundary_swap_and_crewai_unsupported(self) -> None:
        """FR-19 integration: AutoGen queues boundary swap; CrewAI refuses without spending budget."""
        xai_sink = InMemorySink()
        log = DecisionLog(run_id="run-re-int-fr19", sink=xai_sink)
        rw = RollingWindow(RTPMConfig(window_size=3, flag_threshold=0.5), log)
        budget_state = BudgetState(
            Budget(
                max_tokens=5000,
                max_cost_usd=1.0,
                max_wall_seconds=60.0,
                max_calls=20,
            )
        )
        admission = AdmissionController(
            budget_state, run_id="run-re-int-fr19", decision_log=log
        )

        # 1. CrewAIStub: unsupported before requesting budget
        crew_engine = ReplacementEngine(
            load_replacement_config(),
            load_template_library(),
            admission,
            CrewAIStub(),
            InMemoryReplacementEventSink(),
            log,
            rw,
            {"worker": "accurate_slow"},
            run_id="run-re-int-fr19",
        )
        rw.add("worker", 0.1, {"efficiency": 0.1})
        rw.add("worker", 0.2, {"efficiency": 0.2})
        crew_flag = rw.add("worker", 0.3, {"efficiency": 0.3})
        assert crew_flag is not None
        crew_ev = crew_engine.handle_flag(
            crew_flag,
            runnable=object(),
            current_template_id="accurate_slow",
            step=1,
        )
        assert crew_ev is not None
        assert crew_ev.outcome == "unsupported_adapter"
        assert budget_state.tokens == 0

        # 2. AutoGenAdapter: queues boundary swap, PENDING blocks duplicates until confirmed
        ag_adapter = AutoGenAdapter()
        ag_runnable = ag_adapter.build({"roles": ["worker"]})
        ag_sink = InMemoryReplacementEventSink()
        ag_engine = ReplacementEngine(
            load_replacement_config(),
            load_template_library(),
            admission,
            ag_adapter,
            ag_sink,
            log,
            rw,
            {"worker": "accurate_slow"},
            handoff_builder=HandoffBuilder(lambda _d: (120, 0.0012)),
            run_id="run-re-int-fr19",
        )
        ag_ev = ag_engine.handle_flag(
            crew_flag,
            runnable=ag_runnable,
            current_template_id="accurate_slow",
            step=2,
        )
        assert ag_ev is not None
        assert ag_ev.outcome == "pending"
        assert ag_engine.swaps_done == 0
        assert ag_ev.swap_mode == "boundary"
        assert ag_ev.in_agent_id is not None
        assert len(ag_runnable.pending_swaps) == 1
        assert "worker" in ag_engine.pending_slots

        # Duplicate flag while pending writes 'replacement_already_pending' and emits no swap/event/spend
        tokens_before = budget_state.tokens
        events_before = len(ag_sink.events)
        assert (
            ag_engine.handle_flag(
                crew_flag,
                runnable=ag_runnable,
                current_template_id="accurate_slow",
                step=3,
            )
            is None
        )
        assert len(ag_runnable.pending_swaps) == 1
        assert len(ag_sink.events) == events_before
        assert budget_state.tokens == tokens_before
        assert xai_sink.records[-1].component == "RE"
        assert xai_sink.records[-1].decision == "replacement_already_pending"

        # Ending before the next boundary must release the slot exactly once.
        scores = rw.window_scores("worker")
        ag_engine.expire_pending_swaps()
        ag_adapter.teardown()
        ag_engine.expire_pending_swaps()
        assert ag_engine.pending_slots == set()
        assert ag_engine.swaps_done == 0
        assert ag_sink.get(ag_ev.event_id).outcome == "cancelled"
        assert rw.window_scores("worker") == scores
        assert sum(row.decision == "replacement_cancelled" for row in xai_sink.records) == 1
        assert_all_justified(xai_sink.records)
