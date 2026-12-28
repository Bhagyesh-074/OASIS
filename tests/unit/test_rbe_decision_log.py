"""Unit tests for RBE decision logging via oasis.xai.DecisionLog (FR-24).

Offline, deterministic, no network, no live model.
Verifies that every RBE decision path writes an oasis.xai.DecisionRecord
with component='RBE' and non-empty justification, with no hidden global state,
and that the deprecated rbe.decision_log_client shim emits DeprecationWarning
while delegating to oasis.xai.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import Gateway
from oasis.rbe.admission import (
    AdmissionController,
    AdmissionVerdict,
    check_kill_switch,
    check_spend_ceiling,
    handle_halt,
)
from oasis.rbe.budget import Budget, BudgetState
from oasis.rbe.decision_log_client import (
    DecisionLogClient,
    clear_decision_log,
    get_decision_log,
    log_decision,
)
from oasis.rbe.reducer import BudgetInfeasibleError, TeamReducer
from oasis.xai.decision_log import (
    DecisionLog,
    DecisionRecord,
    InMemorySink,
    assert_all_justified,
)


def _make_xai_log(run_id: str = "r1") -> tuple[DecisionLog, InMemorySink]:
    """Build a deterministic DecisionLog backed by InMemorySink."""
    sink = InMemorySink()
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"dec-{counter:04d}"

    log = DecisionLog(
        run_id=run_id,
        sink=sink,
        clock=lambda: "2026-10-01T00:00:00+00:00",
        id_factory=next_id,
    )
    return log, sink


class TestRBEDecisionPathsThroughXAI:
    """Every RBE decision path writes to the injected oasis.xai.DecisionLog."""

    def test_admission_verdicts_all_logged_to_xai(self) -> None:
        """ALLOW, DOWNGRADE, TRUNCATE, and HALT each write a justified RBE record."""
        log, sink = _make_xai_log()

        # 1. ALLOW
        b_allow = Budget(
            max_tokens=10_000, max_cost_usd=1.0, max_wall_seconds=60.0, max_calls=10
        )
        c_allow = AdmissionController(BudgetState(b_allow), run_id="r1", decision_log=log)
        v_allow = c_allow.check({
            "model": "gpt-4o-2024-08-06",
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert v_allow == AdmissionVerdict.ALLOW

        # 2. DOWNGRADE (projected cost > 70% of remaining cost)
        b_down = Budget(
            max_tokens=10_000, max_cost_usd=0.01, max_wall_seconds=60.0, max_calls=10
        )
        c_down = AdmissionController(BudgetState(b_down), run_id="r1", decision_log=log)
        v_down = c_down.check({
            "model": "gpt-4o-2024-08-06",
            "messages": [{"role": "user", "content": "hello"}],
            "projected_tokens": 100,
            "projected_cost_usd": 0.008,
        })
        assert v_down == AdmissionVerdict.DOWNGRADE

        # 3. TRUNCATE (projected tokens > 80% of remaining tokens)
        b_trunc = Budget(
            max_tokens=1000, max_cost_usd=1.0, max_wall_seconds=60.0, max_calls=10
        )
        c_trunc = AdmissionController(BudgetState(b_trunc), run_id="r1", decision_log=log)
        v_trunc = c_trunc.check({
            "model": "gpt-4o-2024-08-06",
            "messages": [{"role": "user", "content": "hello"}],
            "projected_tokens": 850,
            "projected_cost_usd": 0.001,
        })
        assert v_trunc == AdmissionVerdict.TRUNCATE

        # 4. HALT
        b_halt = Budget(
            max_tokens=100, max_cost_usd=0.01, max_wall_seconds=10.0, max_calls=1
        )
        s_halt = BudgetState(b_halt)
        s_halt.record(tokens=100, cost_usd=0.01, calls=1)
        c_halt = AdmissionController(s_halt, run_id="r1", decision_log=log)
        v_halt = c_halt.check({
            "model": "gpt-4o-2024-08-06",
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert v_halt == AdmissionVerdict.HALT

        assert [r.decision for r in sink.records] == [
            "admit_allow",
            "admit_downgrade",
            "admit_truncate",
            "admit_halt",
        ]
        assert all(isinstance(r, DecisionRecord) for r in sink.records)
        assert all(r.component == "RBE" for r in sink.records)
        assert_all_justified(sink.records)

    def test_handoff_grant_and_deny_logged_to_xai(self) -> None:
        """Both handoff_budget_granted and replacement_denied_budget write via xai."""
        log, sink = _make_xai_log()
        budget = Budget(
            max_tokens=500, max_cost_usd=0.05, max_wall_seconds=60.0, max_calls=10
        )
        state = BudgetState(budget)
        controller = AdmissionController(state, run_id="r1", decision_log=log)

        assert controller.request_handoff_budget(400, 0.04) is True
        assert controller.request_handoff_budget(400, 0.04) is False

        assert [r.decision for r in sink.records] == [
            "handoff_budget_granted",
            "replacement_denied_budget",
        ]
        assert all(r.component == "RBE" for r in sink.records)
        assert_all_justified(sink.records)

    def test_reducer_merge_and_infeasible_logged_to_xai(self) -> None:
        """TeamReducer logs every merge step and infeasible failure through xai."""
        log, sink = _make_xai_log()
        team = [
            {"role": "researcher", "est_tokens": 10_000, "est_cost_usd": 0.10},
            {"role": "analyst", "est_tokens": 10_000, "est_cost_usd": 0.10},
            {"role": "coder", "est_tokens": 10_000, "est_cost_usd": 0.10},
        ]
        # Force 2 merges (30k -> 25k -> 20k)
        tight_budget = Budget(
            max_tokens=21_000, max_cost_usd=1.0, max_wall_seconds=500.0, max_calls=20
        )
        reducer = TeamReducer(decision_log=log)
        reduced, _ = reducer.reduce(team, tight_budget)
        assert len(reduced) == 1

        # Infeasible budget triggers reduce_infeasible
        impossible = Budget(
            max_tokens=1_000, max_cost_usd=1.0, max_wall_seconds=60.0, max_calls=20
        )
        with pytest.raises(BudgetInfeasibleError):
            reducer.reduce(team, impossible)

        decisions = [r.decision for r in sink.records]
        assert decisions.count("reduce_merge") >= 2
        assert decisions[-1] == "reduce_infeasible"
        assert all(r.component == "RBE" for r in sink.records)
        assert_all_justified(sink.records)

    def test_reducer_rejects_per_call_decision_log_override(self) -> None:
        """A reduction cannot switch to a different decision history."""
        ctor_log, ctor_sink = _make_xai_log("ctor")
        call_log, call_sink = _make_xai_log("call")
        reducer = TeamReducer(decision_log=ctor_log)

        team = [
            {"role": "researcher", "est_tokens": 10_000, "est_cost_usd": 0.10},
            {"role": "analyst", "est_tokens": 10_000, "est_cost_usd": 0.10},
        ]
        budget = Budget(
            max_tokens=16_000, max_cost_usd=1.0, max_wall_seconds=500.0, max_calls=20
        )
        with pytest.raises(ValueError, match="same decision log"):
            reducer.reduce(team, budget, decision_log=call_log)
        assert not call_sink.records and not ctor_sink.records
        reducer.reduce(team, budget, decision_log=ctor_log)
        assert ctor_sink.records[0].decision == "reduce_merge"

    def test_halt_and_ceiling_helpers_logged_to_xai(self) -> None:
        """handle_halt, check_kill_switch, and check_spend_ceiling log via xai."""
        log, sink = _make_xai_log()

        res = handle_halt(
            outputs=[{"content": "partial", "score": 0.7}],
            run_id="r1",
            decision_log=log,
        )
        assert res["status"] == "halted_budget"

        assert check_kill_switch(300.0, 250.0, decision_log=log) is True
        assert check_spend_ceiling(250.0, 250.0, decision_log=log) is True

        assert [r.decision for r in sink.records] == [
            "run_halt",
            "global_kill_switch_halt",
            "spend_ceiling_reached",
        ]
        assert all(r.component == "RBE" for r in sink.records)
        assert_all_justified(sink.records)

    def test_fakellm_gateway_with_injected_controller_logs_to_xai(
        self, tmp_path: Path
    ) -> None:
        """End-to-end offline FakeLLM + Gateway + injected AdmissionController logs via xai."""
        log, sink = _make_xai_log("run-gw-1")
        budget = Budget(
            max_tokens=1000, max_cost_usd=0.01, max_wall_seconds=10.0, max_calls=1
        )
        state = BudgetState(budget)
        controller = AdmissionController(state, run_id="run-gw-1", decision_log=log)

        fake = FakeLLM()
        model = "gpt-4o-2024-08-06"
        msgs = [{"role": "user", "content": "step 1"}]
        fake.script(
            model=model,
            messages=msgs,
            response={
                "content": "ok",
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                "cost_usd": 0.0001,
            },
        )
        gw = Gateway(
            sink=JSONLSink(tmp_path / "calls.jsonl"),
            llm=fake,
            budget_state=state,
            admission_controller=controller,
            return_on_halt=True,
            run_id="run-gw-1",
            decision_log=log,
        )
        gw.call(model=model, messages=msgs)
        gw.call(model=model, messages=[{"role": "user", "content": "step 2"}])

        assert [r.decision for r in sink.records] == ["admit_allow", "admit_halt", "run_halt"]
        assert all(r.component == "RBE" for r in sink.records)
        assert_all_justified(sink.records)

    def test_no_hidden_global_state_between_instances(self) -> None:
        """Separate controllers with separate logs do not cross-contaminate or touch the shim."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            clear_decision_log()

        log_a, sink_a = _make_xai_log("run-a")
        log_b, sink_b = _make_xai_log("run-b")
        budget = Budget(
            max_tokens=10_000, max_cost_usd=1.0, max_wall_seconds=60.0, max_calls=10
        )

        ctrl_a = AdmissionController(BudgetState(budget), run_id="run-a", decision_log=log_a)
        ctrl_b = AdmissionController(BudgetState(budget), run_id="run-b", decision_log=log_b)

        ctrl_a.check({"model": "gpt-4o-2024-08-06", "messages": [{"role": "user", "content": "a"}]})
        assert len(sink_a.records) == 1
        assert len(sink_b.records) == 0

        ctrl_b.check({"model": "gpt-4o-2024-08-06", "messages": [{"role": "user", "content": "b"}]})
        assert len(sink_a.records) == 1
        assert len(sink_b.records) == 1

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert len(get_decision_log()) == 0


class TestDeprecatedShim:
    """rbe.decision_log_client emits DeprecationWarning and delegates to oasis.xai."""

    def test_log_decision_emits_deprecation_warning_and_writes_xai_record(self) -> None:
        """log_decision emits DeprecationWarning pointing to oasis.xai and writes a DecisionRecord."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            clear_decision_log()

        try:
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                rec = log_decision(
                    component="RBE",
                    decision="legacy_call",
                    inputs={"k": 1},
                    justification="Legacy caller check",
                    run_id="run-legacy",
                )
            assert isinstance(rec, DecisionRecord)
            assert rec.component == "RBE"

            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                records = get_decision_log()
            assert len(records) == 1
            assert records[0] == rec
            assert_all_justified(records)
        finally:
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                clear_decision_log()

    def test_decision_log_client_emits_deprecation_warning_and_delegates(self) -> None:
        """DecisionLogClient emits DeprecationWarning and validates via oasis.xai."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            clear_decision_log()

        try:
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                client = DecisionLogClient()
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                rec = client.log(
                    component="RBE",
                    decision="client_call",
                    inputs={"x": 2},
                    justification="Legacy client check",
                    run_id="run-client",
                )
            assert isinstance(rec, DecisionRecord)
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                assert client.flush() == [rec]
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                client.clear()
            with pytest.warns(DeprecationWarning, match=r"oasis\.xai\.decision_log"):
                assert client.flush() == []
        finally:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                clear_decision_log()

    def test_shim_still_rejects_empty_justification(self) -> None:
        """Shim does not suppress oasis.xai validation on blank justification."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            clear_decision_log()
            with pytest.raises(ValueError, match="justification"):
                log_decision(
                    component="RBE",
                    run_id="run-legacy",
                    decision="bad",
                    inputs={},
                    justification="",
                )
            assert len(get_decision_log()) == 0
