"""Unit tests for ReplacementEngine contracts, caps, denials, boundary swaps, and H4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from oasis.replacement.config import ReplacementConfig, load_replacement_config
from oasis.replacement.engine import ReplacementEngine
from oasis.replacement.events import InMemoryReplacementEventSink
from oasis.replacement.handoff import HandoffBuilder
from oasis.replacement.templates import (
    AgentTemplate,
    TemplateLibrary,
    load_template_library,
)
from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified


@dataclass(frozen=True)
class FakeCapabilities:
    mid_run_swap: bool
    boundary_swap: bool


class FakeAdapter:
    """Fake framework adapter matching AdapterBase capabilities() + swap() contract."""

    def __init__(
        self,
        *,
        mid_run_swap: bool = True,
        boundary_swap: bool = True,
        swap_result: bool = True,
    ) -> None:
        self._caps = FakeCapabilities(
            mid_run_swap=mid_run_swap, boundary_swap=boundary_swap
        )
        self.swap_result = swap_result
        self.swap_calls: list[dict[str, Any]] = []

    def capabilities(self) -> FakeCapabilities:
        return self._caps

    def swap(
        self,
        runnable: Any,
        out_agent: str,
        in_agent: str,
        handoff: dict[str, Any] | None = None,
    ) -> bool:
        self.swap_calls.append(
            {
                "runnable": runnable,
                "out_agent": out_agent,
                "in_agent": in_agent,
                "handoff": handoff,
            }
        )
        return self.swap_result


class FakeAdmission:
    """Fake RBE negotiator matching AdmissionController.request_handoff_budget."""

    def __init__(self, *, allow: bool = True, decision_log: DecisionLog) -> None:
        self.allow = allow
        self._decision_log = decision_log
        self.requests: list[tuple[int, float]] = []

    def request_handoff_budget(
        self, estimated_tokens: int, estimated_cost_usd: float, *, event_id: str | None = None
    ) -> bool:
        self.requests.append((estimated_tokens, estimated_cost_usd))
        if self.allow:
            self._decision_log.record(
                component="RBE",
                decision="handoff_budget_granted",
                inputs={
                    "estimated_tokens": estimated_tokens,
                    "estimated_cost_usd": estimated_cost_usd,
                },
                justification=f"Granted {estimated_tokens} tokens (${estimated_cost_usd:.4f}) for replacement handoff.",
            )
            return True
        self._decision_log.record(
            component="RBE",
            decision="replacement_denied_budget",
            inputs={
                "estimated_tokens": estimated_tokens,
                "estimated_cost_usd": estimated_cost_usd,
            },
            justification=f"Denied {estimated_tokens} tokens (${estimated_cost_usd:.4f}) for replacement handoff due to insufficient budget.",
        )
        return False


    def release_handoff(self, event_id: str | None) -> None:
        self.released = event_id


def _trigger_flag(
    rw: RollingWindow, agent_id: str = "agent-a", dim: str = "relevance"
) -> FlagEvent:
    flag: FlagEvent | None = None
    for val in (0.2, 0.25, 0.3):
        flag = rw.add(agent_id, val, {dim: val - 0.1, "adherence": 0.9})
    assert flag is not None
    return flag


def _library_with_baseline() -> TemplateLibrary:
    repo_lib = load_template_library()
    return TemplateLibrary(
        {
            "baseline": AgentTemplate(
                template_id="baseline",
                model="gpt-4o-mini-2024-07-18",
                temperature=0.2,
            ),
            "fast_cheap": repo_lib.get("fast_cheap"),
            "accurate_slow": repo_lib.get("accurate_slow"),
        }
    )


def _build_engine(
    *,
    initial_templates: dict[str, str],
    max_replacements: int = 2,
    mid_run_swap: bool = True,
    boundary_swap: bool = True,
    swap_result: bool = True,
    budget_allow: bool = True,
    window_size: int = 3,
    library: TemplateLibrary | None = None,
) -> tuple[
    ReplacementEngine,
    FakeAdmission,
    FakeAdapter,
    InMemoryReplacementEventSink,
    InMemorySink,
    DecisionLog,
    RollingWindow,
]:
    lib: TemplateLibrary = library if library is not None else load_template_library()
    default_cfg = load_replacement_config()
    cfg = ReplacementConfig(
        max_replacements_per_run=max_replacements,
        dimension_to_templates=default_cfg.dimension_to_templates,
    )
    xai_sink = InMemorySink()
    log = DecisionLog(run_id="run-re-unit", sink=xai_sink)
    rw = RollingWindow(RTPMConfig(window_size=window_size, flag_threshold=0.5), log)
    admission = FakeAdmission(allow=budget_allow, decision_log=log)
    adapter = FakeAdapter(
        mid_run_swap=mid_run_swap,
        boundary_swap=boundary_swap,
        swap_result=swap_result,
    )
    event_sink = InMemoryReplacementEventSink()
    handoff_builder = HandoffBuilder(lambda _draft: (150, 0.0015))
    engine = ReplacementEngine(
        cfg,
        lib,
        admission,
        adapter,
        event_sink,
        log,
        rw,
        initial_templates,
        handoff_builder=handoff_builder,
        run_id="run-re-unit",
    )
    return engine, admission, adapter, event_sink, xai_sink, log, rw


class TestReplacementEngine:
    """Core RE workflows: immediate, denied_budget, caps, FR-19, boundary, H4."""

    def test_requires_rolling_window_and_initial_templates_and_current_template_id(
        self,
    ) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        xai_sink = InMemorySink()
        log = DecisionLog(run_id="r", sink=xai_sink)
        rw = RollingWindow(RTPMConfig(window_size=3, flag_threshold=0.5), log)
        with pytest.raises(TypeError, match="rolling_window"):
            ReplacementEngine(  # type: ignore[call-arg]
                cfg,
                lib,
                FakeAdmission(decision_log=log),
                FakeAdapter(),
                InMemoryReplacementEventSink(),
                log,
            )
        with pytest.raises(TypeError, match="initial_templates"):
            ReplacementEngine(  # type: ignore[call-arg]
                cfg,
                lib,
                FakeAdmission(decision_log=log),
                FakeAdapter(),
                InMemoryReplacementEventSink(),
                log,
                rw,
            )
        with pytest.raises(TypeError, match="initial_templates"):
            ReplacementEngine(
                cfg,
                lib,
                FakeAdmission(decision_log=log),
                FakeAdapter(),
                InMemoryReplacementEventSink(),
                log,
                rw,
                None,  # type: ignore[arg-type]
            )

        engine = ReplacementEngine(
            cfg,
            lib,
            FakeAdmission(decision_log=log),
            FakeAdapter(),
            InMemoryReplacementEventSink(),
            log,
            rw,
            {"researcher": "fast_cheap"},
        )
        flag = _trigger_flag(rw, "researcher", "relevance")
        with pytest.raises(TypeError, match="current_template_id"):
            engine.handle_flag(flag, runnable="graph")  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="current_template_id"):
            engine.handle_flag(
                flag,
                runnable="graph",
                current_template_id=None,  # type: ignore[arg-type]
            )

    def test_unknown_agent_id_or_role_slot_raises(self) -> None:
        engine, _, _, _, _, _, rw = _build_engine(
            initial_templates={"researcher": "fast_cheap"}
        )
        unknown_flag = _trigger_flag(rw, "stranger", "relevance")
        with pytest.raises(KeyError, match="Unknown agent_id"):
            engine.handle_flag(
                unknown_flag,
                runnable="graph",
                current_template_id="fast_cheap",
            )

        known_flag = _trigger_flag(rw, "researcher", "relevance")
        with pytest.raises(KeyError, match="Unknown role_slot"):
            engine.handle_flag(
                known_flag,
                runnable="graph",
                current_template_id="fast_cheap",
                role_slot="missing_slot",
            )

        with pytest.raises(KeyError, match="Unknown agent_id"):
            engine.record_post_swap_score("totally-unknown", 0.9)

        # Cross-slot mismatch raises ValueError
        engine2, _, _, _, _, _, rw2 = _build_engine(
            initial_templates={"slot_a": "fast_cheap", "slot_b": "fast_cheap"}
        )
        flag_a = _trigger_flag(rw2, "slot_a", "relevance")
        with pytest.raises(ValueError, match="belongs to role_slot"):
            engine2.handle_flag(
                flag_a,
                runnable="graph",
                current_template_id="fast_cheap",
                role_slot="slot_b",
            )

    @pytest.mark.parametrize(("dimension", "from_fast", "from_accurate"), [
        ("relevance", "accurate_slow", "fast_cheap"),
        ("factuality", "accurate_slow", None),
        ("adherence", "accurate_slow", None),
        ("completeness", "accurate_slow", None),
        ("efficiency", None, "fast_cheap"),
        ("composite", "accurate_slow", "fast_cheap"),
        ("unknown", "accurate_slow", "fast_cheap"),
    ])
    @pytest.mark.parametrize("starting", ["fast_cheap", "accurate_slow"])
    def test_starting_template_transitions(
        self, starting: str, dimension: str, from_fast: str | None, from_accurate: str | None,
    ) -> None:
        engine, admission, adapter, events, sink, _, window = _build_engine(initial_templates={"worker": starting})
        for _ in range(3):
            flag = window.add("worker", 0.2, {dimension: 0.1})
        assert flag is not None
        event = engine.handle_flag(flag, runnable="graph", current_template_id=starting, step=3)
        assert event is not None and events.events == [event]
        expected = from_fast if starting == "fast_cheap" else from_accurate
        assert event.template_id == expected
        if expected is None:
            assert event.outcome == "denied_exhausted" and not admission.requests and not adapter.swap_calls
            assert sink.records[-1].inputs["excluded"] == [starting]
            assert sink.records[-1].inputs["candidates"] == [starting]
            return

        assert event.outcome == "executed" and len(admission.requests) == len(adapter.swap_calls) == 1
        request = next(row for row in sink.records if row.decision == "request_handoff")
        rate = 0.001 if expected == "fast_cheap" else 0.01
        assert request.inputs["estimated_usd_per_1000_tokens"] == pytest.approx(rate)
        assert request.inputs["matched_key"] == ("composite" if dimension == "unknown" else dimension)
        assert request.inputs["excluded"] == [starting]

    def test_stale_agent_and_wrong_template_cannot_bypass_slot_history(self) -> None:
        engine, admission, adapter, _, _, _, window = _build_engine(initial_templates={"worker": "fast_cheap"})
        flag = _trigger_flag(window, "worker")
        with pytest.raises(ValueError, match="active role slot"):
            engine.handle_flag(flag, runnable="graph", current_template_id="accurate_slow")
        with pytest.raises(ValueError, match="already belongs"):
            engine.handle_flag(flag, runnable="graph", current_template_id="fast_cheap", in_agent_id="worker")
        assert not admission.requests and not adapter.swap_calls
        assert engine.handle_flag(flag, runnable="graph", current_template_id="fast_cheap") is not None
        with pytest.raises(ValueError, match="retired"):
            engine.handle_flag(flag, runnable="graph", current_template_id="fast_cheap")
        assert len(admission.requests) == len(adapter.swap_calls) == 1

    def test_immediate_swap_executes_resets_window_and_logs_exact_handoff(self) -> None:
        engine, admission, adapter, events, xai_sink, log, rw = _build_engine(
            initial_templates={"researcher": "fast_cheap"}
        )
        flag = _trigger_flag(rw, "researcher", "relevance")
        assert rw.window_scores("researcher") == [0.2, 0.25, 0.3]

        ev = engine.handle_flag(
            flag,
            runnable="fake-graph",
            current_template_id="fast_cheap",
            step=4,
            context={"msg": 1},
        )
        assert ev is not None
        assert ev.outcome == "executed"
        assert ev.swap_mode == "immediate"
        assert ev.template_id == "accurate_slow"
        assert ev.trigger_dimension == "relevance"
        assert ev.trigger_value == pytest.approx(flag.window_mean)
        assert ev.threshold == flag.threshold
        assert ev.handoff_tokens == 150
        assert ev.handoff_cost_usd == pytest.approx(0.0015)
        assert ev.quality_before == pytest.approx(flag.window_mean)
        assert ev.quality_after is None

        # Exact handoff payload shape passed to adapter.swap
        assert len(adapter.swap_calls) == 1
        sent_handoff = adapter.swap_calls[0]["handoff"]
        assert set(sent_handoff.keys()) == {"tokens", "cost_usd", "context", "summary"}
        assert sent_handoff["tokens"] == 150
        assert sent_handoff["cost_usd"] == pytest.approx(0.0015)

        # RollingWindow reset immediately for outgoing agent; cap incremented
        assert rw.window_scores("researcher") == []
        assert engine.swaps_done == 1
        assert len(admission.requests) == 1
        assert events.events == [ev]

        re_records = [r for r in xai_sink.records if r.component == "RE"]
        assert [r.decision for r in re_records] == ["request_handoff", "replace_agent"]
        assert re_records[0].inputs["event_id"] == ev.event_id
        assert re_records[1].inputs["swap_mode"] == "immediate"
        assert_all_justified(xai_sink.records)
        assert not log.sealed

    def test_refused_handoff_logs_denied_budget_never_swaps_or_retries(self) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"researcher": "fast_cheap"},
            budget_allow=False,
        )
        flag = _trigger_flag(rw, "researcher", "factuality")

        ev_1 = engine.handle_flag(
            flag, runnable="graph", current_template_id="fast_cheap", step=3
        )
        assert ev_1 is not None
        assert ev_1.outcome == "denied_budget"
        assert ev_1.in_agent_id is None
        assert ev_1.swap_mode is None
        assert ev_1.handoff_tokens == 150
        assert ev_1.handoff_cost_usd == pytest.approx(0.0015)
        assert len(adapter.swap_calls) == 0
        assert engine.swaps_done == 0
        assert rw.window_scores("researcher") == [0.2, 0.25, 0.3]

        # Even if budget becomes available, the same episode cannot request again.
        admission.allow = True
        assert rw.add("researcher", 0.1) is None
        assert engine.handle_flag(flag, runnable="graph", current_template_id="fast_cheap", step=4) is None
        assert not adapter.swap_calls and len(admission.requests) == 1
        assert engine.swaps_done == 0 and events.events == [ev_1]
        assert not engine.used_templates

        # Threshold equality ends the episode. Identical weak scores now form a fresh window.
        assert rw.add("researcher", 0.5) is None
        retry = _trigger_flag(rw, "researcher", "factuality")
        assert retry.episode > flag.episode
        assert engine.handle_flag(flag, runnable="graph", current_template_id="fast_cheap", step=8) is None
        ev_2 = engine.handle_flag(retry, runnable="graph", current_template_id="fast_cheap", step=8)
        assert ev_2 is not None and ev_2.outcome == "executed"
        assert ev_2.template_id == ev_1.template_id
        assert len(admission.requests) == 2 and len(adapter.swap_calls) == engine.swaps_done == 1
        assert events.events == [ev_1, ev_2]
        re_records = [r for r in xai_sink.records if r.component == "RE"]
        assert [r.decision for r in re_records] == [
            "request_handoff", "replacement_aborted_budget", "replacement_duplicate_flag",
            "replacement_duplicate_flag", "request_handoff", "replace_agent",
        ]
        assert_all_justified(xai_sink.records)

    def test_cap_and_no_same_template_twice_on_always_failing_agent(self) -> None:
        # High cap + baseline starting template so per-slot template exhaustion hits after 2 swaps
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"slot-1": "baseline"},
            max_replacements=5,
            library=_library_with_baseline(),
        )
        flag_1 = _trigger_flag(rw, "slot-1", "relevance")
        ev_1 = engine.handle_flag(
            flag_1,
            runnable="g",
            current_template_id="baseline",
            step=3,
            role_slot="slot-1",
        )
        assert ev_1 is not None and ev_1.outcome == "executed"
        assert ev_1.template_id == "accurate_slow"

        # Replacement agent in same slot fails -> picks second template (fast_cheap)
        assert ev_1.in_agent_id is not None
        flag_2 = _trigger_flag(rw, ev_1.in_agent_id, "relevance")
        ev_2 = engine.handle_flag(
            flag_2,
            runnable="g",
            current_template_id="accurate_slow",
            step=6,
        )
        assert ev_2 is not None and ev_2.outcome == "executed"
        assert ev_2.template_id == "fast_cheap"
        assert engine.swaps_done == 2

        # Third flag on same slot has NO unused template left -> denied_exhausted (zero swap/budget call)
        assert ev_2.in_agent_id is not None
        flag_3 = _trigger_flag(rw, ev_2.in_agent_id, "relevance")
        ev_3 = engine.handle_flag(
            flag_3,
            runnable="g",
            current_template_id="fast_cheap",
            step=9,
        )
        assert ev_3 is not None and ev_3.outcome == "denied_exhausted"
        assert "no unused template" in ev_3.justification.lower()
        assert len(admission.requests) == 2
        assert len(adapter.swap_calls) == 2
        assert [e.outcome for e in events.events] == [
            "executed",
            "executed",
            "denied_exhausted",
        ]
        assert_all_justified(xai_sink.records)

        # Enforce max_replacements_per_run cap cleanly across multiple slots
        eng2, adm2, adp2, _, _, _, rw2 = _build_engine(
            initial_templates={"slot-a": "accurate_slow", "slot-b": "accurate_slow"},
            max_replacements=1,
        )
        f_a = _trigger_flag(rw2, "slot-a", "efficiency")
        f_b = _trigger_flag(rw2, "slot-b", "efficiency")
        assert (
            eng2.handle_flag(
                f_a, runnable="g", current_template_id="accurate_slow", step=1
            ).outcome  # type: ignore[union-attr]
            == "executed"
        )
        ev_b = eng2.handle_flag(
            f_b, runnable="g", current_template_id="accurate_slow", step=2
        )
        assert ev_b is not None and ev_b.outcome == "denied_cap"
        assert eng2.swaps_done == 1
        assert len(adm2.requests) == 1
        assert len(adp2.swap_calls) == 1

    def test_unsupported_capabilities_checks_before_budget_request(self) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"agent-1": "fast_cheap"},
            mid_run_swap=False,
            boundary_swap=False,
        )
        flag = _trigger_flag(rw, "agent-1", "factuality")
        ev = engine.handle_flag(
            flag, runnable="stub", current_template_id="fast_cheap", step=2
        )

        assert ev is not None
        assert ev.outcome == "unsupported_adapter"
        assert ev.swap_mode is None
        assert len(events.events) == 1
        assert len(admission.requests) == 0
        assert len(adapter.swap_calls) == 0
        re_records = [r for r in xai_sink.records if r.component == "RE"]
        assert [r.decision for r in re_records] == ["replacement_unsupported_adapter"]
        assert_all_justified(xai_sink.records)

    def test_pending_swap_reserves_cap_without_counting_as_executed(self) -> None:
        engine, admission, adapter, events, sink, _, window = _build_engine(
            initial_templates={"a": "fast_cheap", "b": "fast_cheap"}, mid_run_swap=False, max_replacements=1,
        )
        for agent in ("a", "b"):
            flag = _trigger_flag(window, agent)
            engine.handle_flag(flag, runnable="graph", current_template_id="fast_cheap")
        assert [event.outcome for event in events.events] == ["pending", "denied_cap"]
        assert engine.swaps_done == 0 and engine.pending_slots == {"a"}
        assert len(admission.requests) == len(adapter.swap_calls) == 1
        assert sink.records[-1].inputs["pending_count"] == 1

    def test_boundary_path_pending_guard_and_confirm_boundary_swap(self) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"worker-slot": "fast_cheap"},
            mid_run_swap=False,
            boundary_swap=True,
        )
        flag_1 = _trigger_flag(rw, "worker-slot", "relevance")

        ev_1 = engine.handle_flag(
            flag_1,
            runnable="ag-runnable",
            current_template_id="fast_cheap",
            step=3,
            role_slot="worker-slot",
        )
        assert ev_1 is not None
        assert ev_1.outcome == "pending"
        assert ev_1.swap_mode == "boundary"
        assert ev_1.in_agent_id is not None
        assert engine.swaps_done == 0
        assert "worker-slot" in engine.pending_slots
        # Outgoing agent window must NOT reset until confirm_boundary_swap
        assert rw.window_scores("worker-slot") == [0.2, 0.25, 0.3]

        # Second flag while PENDING writes only 'replacement_already_pending', zero events/budget/swap
        events_before = len(events.events)
        budget_before = len(admission.requests)
        swaps_before = len(adapter.swap_calls)
        res_dup = engine.handle_flag(
            flag_1,
            runnable="ag-runnable",
            current_template_id="fast_cheap",
            step=4,
            role_slot="worker-slot",
        )
        assert res_dup is None
        assert len(events.events) == events_before
        assert len(admission.requests) == budget_before
        assert len(adapter.swap_calls) == swaps_before

        re_decisions = [r.decision for r in xai_sink.records if r.component == "RE"]
        assert re_decisions == ["request_handoff", "replacement_pending", "replacement_already_pending"]

        # Confirm boundary swap -> clears PENDING, resets outgoing agent window, starts H4 tracker
        engine.confirm_boundary_swap("worker-slot", ev_1.in_agent_id)
        assert engine.swaps_done == 1
        assert events.get(ev_1.event_id).outcome == "executed"
        assert engine.pending_slots == set()
        assert rw.window_scores("worker-slot") == []

        # Post-swap H4 quality_after set only once window_size=3 outputs arrive
        assert engine.record_post_swap_score(ev_1.in_agent_id, 0.7) is None
        assert engine.record_post_swap_score(ev_1.in_agent_id, 0.8) is None
        assert events.get(ev_1.event_id).quality_after is None
        post_mean = engine.record_post_swap_score(ev_1.in_agent_id, 0.9)
        assert post_mean == pytest.approx(0.8)
        assert events.get(ev_1.event_id).quality_after == pytest.approx(0.8)
        assert_all_justified(xai_sink.records)

    def test_post_grant_swap_failure_releases_budget_without_retry(self) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"agent-z": "fast_cheap"},
            mid_run_swap=True,
            boundary_swap=True,
            swap_result=False,
        )
        flag = _trigger_flag(rw, "agent-z", "factuality")

        ev = engine.handle_flag(
            flag,
            runnable="torn-down-runnable",
            current_template_id="fast_cheap",
            step=5,
        )
        assert ev is not None
        assert ev.outcome == "unsupported_adapter"
        assert ev.swap_mode is None
        assert ev.in_agent_id is None
        assert ev.handoff_tokens == 150
        assert ev.handoff_cost_usd == pytest.approx(0.0015)
        assert "granted and released" in ev.justification
        assert admission.released == ev.event_id
        assert events.events == [ev]
        assert engine.swaps_done == 0
        assert engine.used_templates == {}
        assert rw.window_scores("agent-z") == [0.2, 0.25, 0.3]
        assert len(admission.requests) == 1
        assert len(adapter.swap_calls) == 1
        re_records = [r for r in xai_sink.records if r.component == "RE"]
        assert [r.decision for r in re_records] == ["request_handoff", "replacement_unsupported_adapter"]
        assert re_records[1].inputs["budget_already_granted"] is True
        assert_all_justified(xai_sink.records)

    def test_h4_quality_after_populated_only_at_window_size(self) -> None:
        engine, _, _, events, _, _, rw = _build_engine(
            initial_templates={"agent-q": "accurate_slow"},
            window_size=3,
        )
        flag = _trigger_flag(rw, "agent-q", "efficiency")
        ev = engine.handle_flag(
            flag, runnable="g", current_template_id="accurate_slow", step=3
        )
        assert ev is not None and ev.in_agent_id is not None

        assert engine.record_post_swap_score(ev.in_agent_id, 0.6) is None
        assert events.get(ev.event_id).quality_after is None
        assert engine.record_post_swap_score(ev.in_agent_id, 0.8) is None
        assert events.get(ev.event_id).quality_after is None
        mean = engine.record_post_swap_score(ev.in_agent_id, 1.0)
        assert mean == pytest.approx(0.8)
        assert engine.record_post_swap_score(ev.in_agent_id, 0.1) is None
        assert events.get(ev.event_id).quality_after == pytest.approx(0.8)

    def test_factuality_breach_on_agent_already_on_accurate_slow_returns_denied_exhausted(
        self,
    ) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"researcher": "accurate_slow"},
            max_replacements=2,
        )
        flag = _trigger_flag(rw, "researcher", "factuality")
        ev = engine.handle_flag(
            flag,
            runnable="graph",
            current_template_id="accurate_slow",
            step=3,
        )

        assert ev is not None
        assert ev.outcome == "denied_exhausted"
        assert ev.in_agent_id is None
        assert ev.swap_mode is None
        assert "accurate_slow" in ev.justification
        assert "excluding" in ev.justification.lower()
        assert len(admission.requests) == 0
        assert len(adapter.swap_calls) == 0
        assert engine.swaps_done == 0
        assert events.events == [ev]
        re_records = [r for r in xai_sink.records if r.component == "RE"]
        assert [r.decision for r in re_records] == ["replacement_denied_exhausted"]
        assert re_records[0].inputs["current_template_id"] == "accurate_slow"
        assert_all_justified(xai_sink.records)

    def test_never_reverts_to_role_slot_starting_template_across_swaps(self) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"researcher": "accurate_slow"},
            max_replacements=5,
        )
        # Flag 1 (relevance -> [accurate_slow, fast_cheap]): skips accurate_slow, picks fast_cheap
        flag_1 = _trigger_flag(rw, "researcher", "relevance")
        ev_1 = engine.handle_flag(
            flag_1,
            runnable="graph",
            current_template_id="accurate_slow",
            step=3,
            role_slot="researcher",
        )
        assert ev_1 is not None and ev_1.outcome == "executed"
        assert ev_1.template_id == "fast_cheap"
        assert ev_1.in_agent_id is not None

        # Flag 2 on the replacement agent (now running fast_cheap, slot started on accurate_slow):
        # must NEVER revert to accurate_slow nor reuse fast_cheap -> denied_exhausted
        flag_2 = _trigger_flag(rw, ev_1.in_agent_id, "relevance")
        ev_2 = engine.handle_flag(
            flag_2,
            runnable="graph",
            current_template_id="fast_cheap",
            step=6,
        )
        assert ev_2 is not None and ev_2.outcome == "denied_exhausted"
        assert "accurate_slow" in ev_2.justification
        assert "fast_cheap" in ev_2.justification
        assert engine.swaps_done == 1
        assert len(admission.requests) == 1
        assert len(adapter.swap_calls) == 1
        assert len(events.events) == 2
        assert_all_justified(xai_sink.records)

    def test_adversarial_always_failing_agent_respects_cap_over_repeated_flags(
        self,
    ) -> None:
        engine, admission, adapter, events, xai_sink, _, rw = _build_engine(
            initial_templates={"worker-slot": "baseline", "other-slot": "baseline"},
            max_replacements=2,
            library=_library_with_baseline(),
        )
        outcomes: list[str] = []
        current_agent = "worker-slot"
        current_tid = "baseline"
        for idx in range(5):
            if idx == 3:
                assert rw.add(current_agent, 0.8, {"relevance": 0.8}) is None
            target_agent = "other-slot" if idx == 4 else current_agent
            target_tid = "baseline" if idx == 4 else current_tid
            flag = _trigger_flag(rw, target_agent, "relevance")
            ev = engine.handle_flag(
                flag,
                runnable="graph",
                current_template_id=target_tid,
                step=(idx + 1) * 3,
                role_slot="other-slot" if idx == 4 else "worker-slot",
            )
            assert ev is not None
            outcomes.append(ev.outcome)
            if ev.outcome == "executed" and ev.in_agent_id is not None:
                current_agent = ev.in_agent_id
                assert ev.template_id is not None
                current_tid = ev.template_id

        assert outcomes == [
            "executed",
            "executed",
            "denied_cap",
            "denied_cap",
            "denied_cap",
        ]
        assert engine.swaps_done == 2
        assert len(admission.requests) == 2
        assert len(adapter.swap_calls) == 2
        assert len(events.events) == 5
        assert_all_justified(xai_sink.records)
