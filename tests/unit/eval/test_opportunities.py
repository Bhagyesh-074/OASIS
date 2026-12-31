"""Unit tests for paired sampling identities, pairing reports and provider seed controls (Step 40)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.db.spend import SpendLedger
from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.injector import Injector
from oasis.eval.injection.sink import InMemoryInjectionSink
from oasis.eval.injection.taxonomy import FailureType, Severity
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import Gateway
from oasis.gateway.live import LiveBackend
from oasis.opportunities import (
    MAX_PROVIDER_SEED,
    VERSION,
    Opportunity,
    pair_opportunities,
    random_flag,
)
from oasis.rbe.budget import Budget, BudgetState
from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.escalation import should_escalate
from oasis.xai.decision_log import DecisionLog, InMemorySink


def _injection_config() -> InjectionConfig:
    return InjectionConfig(
        enabled=True,
        rate=0.5,
        types=(FailureType.NUMERIC_PERTURB, FailureType.TOPICAL_DRIFT),
        severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: 1.0},
        min_tokens=5,
        min_truncation_chars=20,
        citation_patterns={"doi": True, "url": True, "author_year": True},
    )


class TestOpportunityPrimitives:
    def test_validation_rejects_invalid_identities_and_probabilities(self) -> None:
        with pytest.raises(ValueError, match="integer seed"):
            Opportunity(True, "t1", "worker", 1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="positive turn ordinal"):
            Opportunity(1, "t1", "worker", 0)
        with pytest.raises(ValueError, match="Task and role"):
            Opportunity(1, " ", "worker", 1)
        with pytest.raises(ValueError, match="Task and role"):
            Opportunity(1, "t1", "", 1)
        opp = Opportunity(1, "t1", "worker", 1)
        with pytest.raises(ValueError, match="sampling stream"):
            opp.draw(" ")
        for bad in (True, False, -0.01, 1.01, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="probability"):
                random_flag(opp, bad)

    def test_draws_are_deterministic_bounded_and_stream_independent(self) -> None:
        opp = Opportunity(1, "task_01", "worker", 3)
        assert json.loads(opp.key) == [VERSION, 1, "task_01", "worker", 3]
        assert opp.draw("audit") == opp.draw("audit")
        assert 0.0 <= opp.draw("audit") < 1.0
        assert 0 <= opp.provider_seed("productive") <= MAX_PROVIDER_SEED
        assert opp.provider_seed("productive") != opp.provider_seed("judge")
        draws = {
            opp.draw(stream)
            for stream in (
                "audit",
                "injection:attempt",
                "injection:type",
                "injection:severity",
                "injection:mutation",
                "reference:random_flag",
            )
        }
        assert len(draws) == 6
        assert opp.rng("audit").random() == opp.rng("audit").random()


class TestMatchedSamplingInvariance:
    def test_changing_earlier_l1_score_leaves_later_audit_draws_invariant(self) -> None:
        cfg = RTPMConfig(escalation_floor=0.5, audit_fraction=0.5)
        opps = [Opportunity(15, "task_a", "triage", i) for i in range(1, 5)]
        scores_a = [0.8, 0.7, 0.9, 0.6]
        scores_b = [0.1, 0.7, 0.9, 0.6]

        sink_a = InMemorySink()
        sink_b = InMemorySink()
        log_a = DecisionLog("run-a", sink_a)
        log_b = DecisionLog("run-b", sink_b)

        res_a = [should_escalate(s, cfg, opp, log_a) for s, opp in zip(scores_a, opps, strict=True)]
        res_b = [should_escalate(s, cfg, opp, log_b) for s, opp in zip(scores_b, opps, strict=True)]

        assert res_a[0].reason == "none" or res_a[0].reason == "audit_sample"
        assert res_b[0].reason == "below_floor"
        assert [r.audit_draw for r in res_a] == [r.audit_draw for r in res_b]
        assert res_a[1:] == res_b[1:]
        assert sink_a.records[0].inputs["audit_eligible"] is True
        assert sink_b.records[0].inputs["audit_eligible"] is False
        assert sink_a.records[0].inputs["opportunity"] == opps[0].key

    def test_injector_draws_are_invariant_to_run_id_and_prior_calls(self) -> None:
        cfg = _injection_config()
        text = "The observed latency is 4.2 seconds across 10 nodes in this run."
        target = Opportunity(7, "task_q", "analyst", 2)
        earlier = Opportunity(7, "task_q", "analyst", 1)

        inj1 = Injector(cfg, InMemoryInjectionSink(), ["Unrelated baking advice about dough."])
        inj2 = Injector(cfg, InMemoryInjectionSink(), ["Unrelated baking advice about dough."])

        # Extra prior call on inj2 must not disturb target's draw.
        inj2.maybe_inject(
            text, opportunity=earlier, run_id="run-x", agent_id="a1", step=0, substitution_pool=[],
        )
        r1 = inj1.maybe_inject(
            text, opportunity=target, run_id="run-1", agent_id="a1", step=1, substitution_pool=[],
        )
        r2 = inj2.maybe_inject(
            text, opportunity=target, run_id="run-2", agent_id="a2", step=4, substitution_pool=[],
        )

        assert r1.opportunity == r2.opportunity == target
        assert r1.attempt_draw == r2.attempt_draw
        assert r1.status == r2.status
        assert r1.text == r2.text
        if r1.record is not None and r2.record is not None:
            assert r1.record.run_id == "run-1" and r2.record.run_id == "run-2"
            assert r1.record.inj_id != r2.record.inj_id

    def test_injector_rejects_mismatched_scope_and_reports_ineligible_status(self) -> None:
        cfg = replace(_injection_config(), rate=1.0)
        opp = Opportunity(1, "t1", "worker", 1)
        inj = Injector(cfg, InMemoryInjectionSink(), ["Baking sourdough bread requires flour."])
        with pytest.raises(ValueError, match="disagrees"):
            inj.maybe_inject(
                "One two three four five six",
                opportunity=opp,
                scope_key="wrong",
                run_id="r1",
                agent_id="a1",
                step=0,
                substitution_pool=[],
            )
        short = inj.maybe_inject(
            "Too short", opportunity=opp, run_id="r1", agent_id="a1", step=0, substitution_pool=[],
        )
        assert short.status == "too_short" and short.record is None
        disabled = Injector(
            replace(cfg, enabled=False),
            InMemoryInjectionSink(),
            ["Baking sourdough bread requires flour."],
        ).maybe_inject(
            "One two three four five six",
            opportunity=opp,
            run_id="r1",
            agent_id="a1",
            step=0,
            substitution_pool=[],
        )
        assert disabled.status == "disabled" and disabled.record is None


class TestOpportunityPairingReport:
    def test_reports_matched_unmatched_and_ineligible_separately(self) -> None:
        o1, o2, o3, o4, o5 = (Opportunity(1, "t", "r", i) for i in range(1, 6))
        report = pair_opportunities(
            {o1: True, o2: False, o3: True, o4: False},
            {o1: True, o2: True, o5: False},
        )
        assert report.matched == (o1,)
        assert report.unmatched_left == (o3, o4)
        assert report.unmatched_right == (o5,)
        assert report.ineligible_left == (o2, o4)
        assert report.ineligible_right == (o5,)
        assert report.summary() == {
            "matched": 1,
            "unmatched_left": 2,
            "unmatched_right": 1,
            "ineligible_left": 2,
            "ineligible_right": 1,
        }

    def test_rejects_non_bool_eligibility_and_bad_keys(self) -> None:
        opp = Opportunity(1, "t", "r", 1)
        with pytest.raises(TypeError, match="Expected bool eligibility"):
            pair_opportunities({opp: "false"}, {opp: True})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="Expected Opportunity key"):
            pair_opportunities({"not-an-opp": True}, {})  # type: ignore[dict-item]


class TestProviderSeedControls:
    def test_gateway_records_unsupported_seed_and_rejects_invalid_seed(self, tmp_path: Path) -> None:
        budget = Budget(max_tokens=10000, max_cost_usd=1.0, max_wall_seconds=30.0, max_calls=5)
        log = DecisionLog("run-seed", InMemorySink())
        jsonl_path = tmp_path / "calls.jsonl"
        gw = Gateway(
            sink=JSONLSink(jsonl_path),
            llm=FakeLLM(),
            decision_log=log,
            budget_state=BudgetState(budget),
        )
        resp = gw.call(
            model="gpt-4o-mini-2024-07-18",
            messages=[{"role": "user", "content": "hi"}],
            seed=12345,
        )
        expected = {
            "requested": 12345,
            "supported": False,
            "applied": False,
            "reason": "prompt_hash_stub",
        }
        assert resp["_accounting"]["seed_control"] == expected
        stored = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
        assert stored["seed_control"] == expected

        for bad in (True, -1, MAX_PROVIDER_SEED + 1, "42"):
            with pytest.raises(ValueError, match="Provider seed"):
                gw.call(
                    model="gpt-4o-mini-2024-07-18",
                    messages=[{"role": "user", "content": "hi"}],
                    seed=bad,  # type: ignore[arg-type]
                )

        # Non-FakeLLM, non-LiveBackend stub reports backend_unsupported.
        class CustomBackend:
            def complete(
                self, model: str, messages: list[dict[str, Any]],
                temperature: float = 0.0, tool_schema: list[dict[str, Any]] | None = None,
            ) -> dict[str, Any]:
                return {
                    "content": "ok",
                    "model": model,
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    "cost_usd": 0.0,
                    "latency_ms": 1.0,
                }

        gw2 = Gateway(
            sink=JSONLSink(tmp_path / "custom.jsonl"),
            llm=CustomBackend(),
            decision_log=DecisionLog("run-custom", InMemorySink()),
            budget_state=BudgetState(budget),
        )
        resp2 = gw2.call(
            model="gpt-4o-mini-2024-07-18",
            messages=[{"role": "user", "content": "hi"}],
            seed=7,
        )
        assert resp2["_accounting"]["seed_control"] == {
            "requested": 7,
            "supported": False,
            "applied": False,
            "reason": "backend_unsupported",
        }

    def test_live_backend_forwards_supported_seed_and_omits_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("OASIS_MODE", "live")
        monkeypatch.setenv("OASIS_LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
        monkeypatch.setenv("OASIS_SPEND_CEILING_USD", "10")
        monkeypatch.setenv("OASIS_PER_RUN_MAX_COST_USD", "1")
        monkeypatch.setenv("OASIS_LIVE_MAX_OUTPUT_TOKENS", "64")
        monkeypatch.setenv("OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS", "1.0")

        db_path = tmp_path / "live.db"
        apply_migrations(db_path)
        db = Database(db_path)
        budget = Budget(max_tokens=10000, max_cost_usd=1.0, max_wall_seconds=30.0, max_calls=5)
        db.insert_task(TaskRecord(
            task_id="t-live", domain="support_triage", split="eval", source="authored", statement="hi",
        ))
        db.create_run(RunRecord(
            run_id="r-live", task_id="t-live", arm="vanilla_fixed", seed=1, framework="langgraph",
            mode="live", budget_json=budget.model_dump(), status="running",
        ))
        ledger = SpendLedger(db, 10.0)
        captured: list[dict[str, Any]] = []

        def fake_completion(**kwargs: Any) -> Any:
            captured.append(kwargs)
            return SimpleNamespace(
                model=kwargs["model"],
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3),
            )

        fake_litellm = SimpleNamespace(completion=fake_completion, completion_cost=lambda **_: 0.0)
        monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

        gw = Gateway(
            sink=JSONLSink(tmp_path / "live.jsonl"),
            llm=LiveBackend(ledger),
            decision_log=DecisionLog("r-live", InMemorySink()),
            budget_state=BudgetState(budget),
            spend=ledger,
        )
        r1 = gw.call(
            model="gpt-4o-mini-2024-07-18",
            messages=[{"role": "user", "content": "hello"}],
            seed=9876,
        )
        r2 = gw.call(
            model="gpt-4o-mini-2024-07-18",
            messages=[{"role": "user", "content": "hello"}],
            seed=None,
        )

        assert captured[0]["seed"] == 9876
        assert "seed" not in captured[1]
        assert r1["_accounting"]["seed_control"] == {
            "requested": 9876,
            "supported": True,
            "applied": True,
            "reason": "provider_best_effort",
        }
        assert r2["_accounting"]["seed_control"] == {
            "requested": None,
            "supported": True,
            "applied": False,
            "reason": "not_requested",
        }
