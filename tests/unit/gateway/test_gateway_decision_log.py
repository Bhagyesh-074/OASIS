"""Unit tests for Gateway run-level DecisionLog wiring (FR-24).

All tests are offline and deterministic using FakeLLM — no network, no API keys.
Verifies:
- One run-level DecisionLog passed to Gateway captures every RBE admission verdict
  (allow, downgrade, truncate, halt), handle_halt (run_halt), NFR-5 unpinned model
  rejection, plus direct check_kill_switch / check_spend_ceiling calls sharing it.
- Zero records leak into the deprecated rbe.decision_log_client shim.
- Sealing the run's DecisionLog blocks subsequent Gateway.call invocations with
  RuntimeError before any model execution or bypass can occur.
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from oasis.gateway.fake_llm import FakeLLM, FakeLLMCallError, FakeLLMError
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import (
    Gateway,
    UnpinnedModelError,
    post_call_hook,
    pre_call_hook,
)
from oasis.rbe.admission import check_kill_switch, check_spend_ceiling
from oasis.rbe.budget import Budget, BudgetState
from oasis.rbe.decision_log_client import clear_decision_log, get_decision_log
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified

MODEL = "gpt-4o-2024-08-06"
DOWNGRADED_MODEL = "gpt-4o-mini-2024-07-18"


class TestGatewayDecisionLog:
    """Verify Gateway holds and passes one run-level DecisionLog (FR-24)."""

    def test_requires_decision_log_constructor_arg(self, tmp_path: Path) -> None:
        """Gateway must reject construction without an explicit decision_log."""
        sink = JSONLSink(tmp_path / "missing_log.jsonl")
        with pytest.raises(TypeError, match="decision_log"):
            Gateway(sink=sink, llm=FakeLLM())  # type: ignore[call-arg]

    def test_all_verdicts_halt_unpinned_and_ceiling_land_in_shared_sink(
        self, tmp_path: Path
    ) -> None:
        """Every decision path writes component='RBE' with non-empty justification to shared sink."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            clear_decision_log()

        run_id = "run-gw-shared-1"
        xai_sink = InMemorySink()
        decision_log = DecisionLog(run_id=run_id, sink=xai_sink)

        # 1. allow -> 2. downgrade -> 3. halt (+ run_halt) using BudgetState + Gateway
        # Default short prompt projects ~110 tokens and $0.0011 on gpt-4o-2024-08-06.
        # Set cost=0.0020 so call 1 allows (0.0011 <= 70% of 0.0020 = 0.0014) and consumes
        # $0.0007 -> leaving $0.0013 so call 2 downgrades (0.0011 > 70% of 0.0013 = 0.00091),
        # and max_calls=2 so call 3 halts and triggers handle_halt.
        budget_allow_dg_halt = Budget(
            max_tokens=10_000,
            max_cost_usd=0.0020,
            max_wall_seconds=60.0,
            max_calls=2,
        )
        state_1 = BudgetState(budget_allow_dg_halt)
        msgs = [{"role": "user", "content": "hello"}]
        fake_1 = FakeLLM()
        fake_1.script(
            model=MODEL,
            messages=msgs,
            response={
                "content": "allowed response",
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                "cost_usd": 0.0007,
            },
        )
        fake_1.script(
            model=DOWNGRADED_MODEL,
            messages=msgs,
            response={
                "content": "downgraded response",
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                "cost_usd": 0.0001,
            },
        )

        gw_1 = Gateway(
            sink=JSONLSink(tmp_path / "gw1.jsonl"),
            llm=fake_1,
            budget_state=state_1,
            return_on_halt=True,
            run_id=run_id,
            decision_log=decision_log,
        )
        assert gw_1.decision_log is decision_log

        r_allow = gw_1.call(model=MODEL, messages=msgs, outputs_so_far=[])
        assert r_allow["_verdict"] == "allow"

        r_downgrade = gw_1.call(
            model=MODEL,
            messages=msgs,
            outputs_so_far=[{"content": r_allow["content"]}],
        )
        assert r_downgrade["_verdict"] == "downgrade"

        r_halt = gw_1.call(
            model=MODEL,
            messages=msgs,
            outputs_so_far=[{"content": r_allow["content"]}],
        )
        assert r_halt["status"] == "halted_budget"

        # Separate Gateway sharing the SAME run DecisionLog to exercise TRUNCATE:
        # 110 projected tokens > 80% of 130 remaining tokens (= 104), while cost is ample.
        state_trunc = BudgetState(
            Budget(
                max_tokens=130,
                max_cost_usd=1.0,
                max_wall_seconds=60.0,
                max_calls=5,
            )
        )
        fake_2 = FakeLLM()
        fake_2.script(
            model=MODEL,
            messages=msgs,
            response={
                "content": "truncated response",
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                "cost_usd": 0.0001,
            },
        )
        gw_2 = Gateway(
            sink=JSONLSink(tmp_path / "gw2.jsonl"),
            llm=fake_2,
            budget_state=state_trunc,
            run_id=run_id,
            decision_log=decision_log,
        )
        r_trunc = gw_2.call(model=MODEL, messages=msgs)
        assert r_trunc["_verdict"] == "truncate"

        # Unpinned model rejection (NFR-5) through Gateway also writes to DecisionLog
        with pytest.raises(UnpinnedModelError, match="NFR-5"):
            gw_1.call(model="gpt-4o-latest", messages=msgs)

        # Direct runner/API calls to check_spend_ceiling and check_kill_switch with shared log
        assert check_spend_ceiling(10.0, 10.0, decision_log=decision_log, run_id=run_id)
        assert check_kill_switch(12.0, 10.0, decision_log=decision_log, run_id=run_id)

        records = xai_sink.records
        decisions = [r.decision for r in records]
        assert decisions == [
            "admit_allow",
            "admit_downgrade",
            "admit_halt",
            "run_halt",
            "admit_truncate",
            "reject_unpinned_model",
            "spend_ceiling_reached",
            "global_kill_switch_halt",
        ]
        assert all(r.run_id == run_id for r in records)
        assert all(r.component == "RBE" for r in records)
        assert_all_justified(records)

        # Nothing landed in the deprecated global shim log
        with pytest.warns(DeprecationWarning):
            assert get_decision_log() == []
        # Sealing does NOT happen inside Gateway
        assert not decision_log.sealed

    def test_gateway_call_after_seal_raises_and_blocks_execution(
        self, tmp_path: Path
    ) -> None:
        """Calling Gateway.call after decision_log.seal() raises RuntimeError without bypassing."""
        xai_sink = InMemorySink()
        decision_log = DecisionLog(run_id="run-seal-test", sink=xai_sink)
        state = BudgetState(
            Budget(
                max_tokens=10_000,
                max_cost_usd=1.0,
                max_wall_seconds=60.0,
                max_calls=5,
            )
        )
        fake = FakeLLM()
        msgs = [{"role": "user", "content": "hello"}]
        fake.script(
            model=MODEL,
            messages=msgs,
            response={
                "content": "before seal",
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                "cost_usd": 0.0001,
            },
        )
        jsonl_path = tmp_path / "seal_calls.jsonl"
        gw = Gateway(
            sink=JSONLSink(jsonl_path),
            llm=fake,
            budget_state=state,
            run_id="run-seal-test",
            decision_log=decision_log,
        )

        # Before sealing, normal call works and records 1 decision
        res = gw.call(model=MODEL, messages=msgs)
        assert res["content"] == "before seal"
        assert gw.call_count == 1
        assert len(xai_sink.records) == 1

        # Caller (run lifecycle owner) seals the log on completion
        decision_log.seal()
        assert decision_log.sealed

        # Subsequent Gateway.call raises RuntimeError and never hits FakeLLM or JSONLSink
        with pytest.raises(RuntimeError, match="sealed"):
            gw.call(model=MODEL, messages=msgs)

        # Unpinned model after seal also raises RuntimeError before logging/execution
        with pytest.raises(RuntimeError, match="sealed"):
            gw.call(model="gpt-4o-latest", messages=msgs)

        # No bypass: FakeLLM call count, Gateway call_count, JSONLSink, and BudgetState unchanged
        assert gw.call_count == 1
        assert fake.call_count == 1
        assert state.calls == 1
        assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 1
        assert len(xai_sink.records) == 1

    def test_reject_split_history_and_conflicting_run_id(self, tmp_path: Path) -> None:
        from oasis.rbe.admission import AdmissionController

        log = DecisionLog("run-a", InMemorySink())
        other = DecisionLog("run-a", InMemorySink())
        budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=5)
        controller = AdmissionController(BudgetState(budget), decision_log=other)
        sink = JSONLSink(tmp_path / "calls.jsonl")
        fake = FakeLLM()
        with pytest.raises(ValueError, match="same decision log"):
            Gateway(sink=sink, llm=fake, decision_log=log, admission_controller=controller)
        gw = Gateway(sink=sink, llm=fake, decision_log=log, budget_state=BudgetState(budget))
        with pytest.raises(ValueError, match="Run ID"):
            gw.call(model=MODEL, messages=[], run_id="run-b")
        assert fake.call_count == 0 and gw.call_count == 0

    def test_pre_call_hook_forwards_optional_decision_log(self) -> None:
        """Standalone pre_call_hook forwards injected decision_log to AdmissionController."""
        xai_sink = InMemorySink()
        decision_log = DecisionLog(run_id="run-hook-fwd", sink=xai_sink)
        state = BudgetState(
            Budget(
                max_tokens=10_000,
                max_cost_usd=1.0,
                max_wall_seconds=60.0,
                max_calls=5,
            )
        )
        verdict = pre_call_hook(
            {"model": MODEL, "messages": [{"role": "user", "content": "ping"}]},
            run_budget_state=state,
            decision_log=decision_log,
        )
        assert verdict.verdict == "allow"
        assert len(xai_sink.records) == 1
        assert xai_sink.records[0].decision == "admit_allow"
        assert_all_justified(xai_sink.records)


def test_nested_admission_controller_cannot_split_history() -> None:
    from oasis.rbe.admission import AdmissionController

    sink_a, sink_b = InMemorySink(), InMemorySink()
    log_a, log_b = DecisionLog("A", sink_a), DecisionLog("B", sink_b)
    budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=5)
    controller = AdmissionController(BudgetState(budget), decision_log=log_b)
    state = controller.budget_state
    request = {"model": MODEL, "messages": [], "call_id": "call"}
    with pytest.raises(ValueError, match="same decision log"):
        pre_call_hook(request, state, admission_controller=controller, decision_log=log_a)
    assert not controller.events and not sink_a.records and not sink_b.records
    pre_call_hook(request, state, admission_controller=controller, decision_log=log_b)
    assert [r.inputs["call_id"] for r in sink_b.records] == ["call"]


def test_unlogged_controller_rejected_before_dispatch(tmp_path: Path) -> None:
    fake = FakeLLM()
    log = DecisionLog("run", InMemorySink())
    controller = SimpleNamespace(check=lambda request: "allow")
    with pytest.raises(TypeError, match="AdmissionController"):
        Gateway(
            sink=JSONLSink(tmp_path / "calls.jsonl"), llm=fake,
            decision_log=log, admission_controller=controller,
        )
    assert fake.call_count == 0


def test_standalone_callback_cannot_replace_budget() -> None:
    sink = InMemorySink()
    state = SimpleNamespace(check_admission=lambda request: "halt")
    with pytest.raises(ValueError, match="BudgetState"):
        pre_call_hook({"model": MODEL}, state, decision_log=DecisionLog("A", sink))
    assert not sink.records


def test_post_call_rejects_missing_or_conflicting_run_id(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    sink = JSONLSink(path)
    gateway = Gateway(
        sink=sink, decision_log=DecisionLog("A", InMemorySink()),
        budget_state=BudgetState(Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=5)),
    )
    with pytest.raises(ValueError, match="run ID"):
        post_call_hook({"model": MODEL}, {}, sink=sink)
    with pytest.raises(ValueError, match="Run ID"):
        gateway.post_call_hook({"model": MODEL, "run_id": "B"}, {})
    with pytest.raises(ValueError, match="awaiting settlement"):
        gateway.post_call_hook({"model": MODEL}, {})
    assert not path.exists()


def test_reject_conflicting_budget_states(tmp_path: Path) -> None:
    from oasis.rbe.admission import AdmissionController

    budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=5)
    log = DecisionLog("A", InMemorySink())
    controller = AdmissionController(BudgetState(budget), decision_log=log)
    other = BudgetState(budget)
    with pytest.raises(ValueError, match="budget state"):
        Gateway(sink=JSONLSink(tmp_path / "calls.jsonl"), decision_log=log,
                admission_controller=controller, budget_state=other)
    with pytest.raises(ValueError, match="budget state"):
        pre_call_hook({"model": MODEL}, other, decision_log=log, admission_controller=controller)
    assert not controller.events and other.calls == 0


def test_no_budget_or_callback_bypass(tmp_path: Path) -> None:
    fake = FakeLLM()
    sink = JSONLSink(tmp_path / "calls.jsonl")
    log = DecisionLog("run", InMemorySink())
    with pytest.raises(ValueError, match="BudgetState"):
        Gateway(sink, fake, decision_log=log)
    with pytest.raises(ValueError, match="Custom admission"):
        Gateway(sink, fake, decision_log=log, admission_fn=lambda _: "allow")
    with pytest.raises(ValueError, match="BudgetState"):
        pre_call_hook({"model": MODEL})
    assert fake.call_count == 0


def test_retry_gets_new_admission_and_only_returned_usage_is_charged(tmp_path: Path) -> None:
    fake = FakeLLM()
    messages = [{"role": "user", "content": "Try again"}]
    fake.script(model=MODEL, messages=messages, response=FakeLLMError(error_type="timeout"))
    history = InMemorySink()
    state = BudgetState(Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=5))
    path = tmp_path / "retry.jsonl"
    gateway = Gateway(JSONLSink(path), fake, decision_log=DecisionLog("run", history), budget_state=state)
    with pytest.raises(FakeLLMCallError):
        gateway.call(model=MODEL, messages=messages)
    assert state.calls == state.tokens == state.cost_usd == 0
    failed = gateway.admission_controller.events[0]["call_id"]
    fake.script(model=MODEL, messages=messages, response={"content": "OK", "cost_usd": 0.001})
    response = gateway.call(model=MODEL, messages=messages, retry_of_call_id=failed)
    assert [row.decision for row in history.records] == ["admit_allow", "call_failed", "admit_allow"]
    assert history.records[-1].inputs["retry_of_call_id"] == failed
    assert response["_accounting"]["call_id"] != failed
    assert gateway.call_count == len(gateway.admission_controller.events) == 2
    assert state.calls == 1 and state.cost_usd == 0.001
    assert json.loads(path.read_text("utf8"))["retry_of_call_id"] == failed
    with pytest.raises(ValueError, match="awaiting settlement"):
        gateway.post_call_hook({"model": MODEL, "call_id": response["_accounting"]["call_id"]}, response)
    assert state.calls == 1


def test_unpinned_downgrade_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from oasis.rbe.admission import DOWNGRADE_MODEL_MAP

    monkeypatch.setitem(DOWNGRADE_MODEL_MAP, MODEL, "gpt-4o-mini")
    fake = FakeLLM()
    state = BudgetState(Budget(max_tokens=10000, max_cost_usd=0.0013, max_wall_seconds=60, max_calls=5))
    gateway = Gateway(
        JSONLSink(tmp_path / "calls.jsonl"), fake, decision_log=DecisionLog("run", InMemorySink()),
        budget_state=state, return_on_halt=True,
    )
    result = gateway.call(model=MODEL, messages=[])
    assert result["status"] == "halted_budget"
    assert "No pinned downgrade" in result["halt_reason"]
    assert fake.call_count == state.calls == state.tokens == state.cost_usd == 0


def test_concurrent_calls_share_last_budget_slot(tmp_path: Path) -> None:
    fake = FakeLLM()
    state = BudgetState(Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=1))
    gateway = Gateway(
        JSONLSink(tmp_path / "calls.jsonl"), fake, decision_log=DecisionLog("run", InMemorySink()),
        budget_state=state, return_on_halt=True,
    )
    start = Barrier(2)

    def call() -> dict:
        start.wait(timeout=10)
        return gateway.call(model=MODEL, messages=[])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result() for future in (pool.submit(call), pool.submit(call))]
    assert sum(r.get("status") == "halted_budget" for r in results) == 1
    assert state.calls == fake.call_count == len(gateway.accounting_log) == 1
    assert [event["action"] for event in gateway.admission_controller.events] == ["allow", "halt"]


def test_handoff_reservation_is_replaced_by_actual_supervision_usage(tmp_path: Path) -> None:
    state = BudgetState(Budget(max_tokens=1000, max_cost_usd=1, max_wall_seconds=60, max_calls=1))
    gateway = Gateway(
        JSONLSink(tmp_path / "handoff.jsonl"), FakeLLM(), decision_log=DecisionLog("run", InMemorySink()),
        budget_state=state, return_on_halt=True,
    )
    controller = gateway.admission_controller
    assert controller.request_handoff_budget(500, 0.05, event_id="swap")
    messages = [{"role": "user", "content": "Summarize"}]
    blocked = gateway.call_supervision("judge", model=MODEL, messages=messages, trigger_id="score")
    assert blocked["status"] == "halted_budget"
    assert state.calls == 0
    result = gateway.call_supervision("handoff", model=MODEL, messages=messages, trigger_id="swap")
    usage = result["_accounting"]
    controller.release_handoff("swap")
    assert state.calls == 1
    assert state.tokens == state.supervision_tokens == usage["tokens_in"] + usage["tokens_out"]
    assert state.cost_usd == state.supervision_cost_usd == usage["cost_usd"]
    assert state.remaining("max_tokens") == 1000 - state.tokens
    assert state.productive_tokens == 0
    assert len(gateway.accounting_log) == 1
