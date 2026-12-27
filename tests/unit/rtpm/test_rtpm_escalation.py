"""Unit tests for L1-to-L2 escalation routing and FR-24 decision logging (FR-12)."""

from __future__ import annotations

import random

import pytest

from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.escalation import should_escalate
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified


def _make_log(run_id: str = "run-esc-1") -> tuple[DecisionLog, InMemorySink]:
    sink = InMemorySink()
    return DecisionLog(run_id=run_id, sink=sink), sink


class TestEscalationPolicy:
    """Routing rules for should_escalate (FR-12, FR-24)."""

    @pytest.mark.parametrize("score", [0.0, 0.25, 0.4999])
    def test_below_floor_always_escalates_even_with_zero_audit_fraction(
        self, score: float
    ) -> None:
        cfg = RTPMConfig(escalation_floor=0.5, audit_fraction=0.0)
        log, sink = _make_log()
        decision = should_escalate(score, cfg, random.Random(42), log)

        assert decision.escalate is True
        assert decision.reason == "below_floor"
        assert len(sink.records) == 1
        rec = sink.records[0]
        assert rec.component == "RTPM"
        assert rec.decision == "escalate_l2"
        assert rec.inputs["reason"] == "below_floor"
        assert f"{score:.4f}" in rec.justification
        assert f"{cfg.escalation_floor:.4f}" in rec.justification
        assert_all_justified(sink.records)

    def test_audit_fraction_zero_never_escalates_at_or_above_floor(self) -> None:
        cfg = RTPMConfig(escalation_floor=0.5, audit_fraction=0.0)
        log, sink = _make_log()
        rng = random.Random(123)

        for score in [0.5, 0.65, 0.9, 1.0] * 10:
            res = should_escalate(score, cfg, rng, log)
            assert res.escalate is False
            assert res.reason == "none"

        assert all(r.decision == "skip_l2" for r in sink.records)
        assert all(r.component == "RTPM" for r in sink.records)
        assert_all_justified(sink.records)

    def test_audit_fraction_one_always_escalates_above_floor_as_audit_sample(
        self,
    ) -> None:
        cfg = RTPMConfig(escalation_floor=0.5, audit_fraction=1.0)
        log, sink = _make_log()
        rng = random.Random(99)

        for score in [0.5, 0.75, 1.0]:
            res = should_escalate(score, cfg, rng, log)
            assert res.escalate is True
            assert res.reason == "audit_sample"
            assert res.audit_draw is not None

        assert all(r.decision == "escalate_l2" for r in sink.records)
        assert_all_justified(sink.records)

    def test_same_seed_gives_identical_escalation_sequence(self) -> None:
        cfg = RTPMConfig(escalation_floor=0.5, audit_fraction=0.3)
        scores = [0.5, 0.6, 0.7, 0.8, 0.9, 0.55, 0.72, 0.88] * 3

        rng_1 = random.Random(2026)
        rng_2 = random.Random(2026)
        log_1, sink_1 = _make_log("run-1")
        log_2, sink_2 = _make_log("run-2")

        seq_1 = [should_escalate(s, cfg, rng_1, log_1) for s in scores]
        seq_2 = [should_escalate(s, cfg, rng_2, log_2) for s in scores]

        assert seq_1 == seq_2
        assert any(d.reason == "audit_sample" for d in seq_1)
        assert any(d.reason == "none" for d in seq_1)
        assert [r.decision for r in sink_1.records] == [
            r.decision for r in sink_2.records
        ]
        assert_all_justified(sink_1.records + sink_2.records)
        assert not log_1.sealed
        assert not log_2.sealed

    def test_sealed_decision_log_raises_runtime_error(self) -> None:
        cfg = RTPMConfig(escalation_floor=0.5, audit_fraction=0.1)
        log, _ = _make_log()
        log.seal()
        with pytest.raises(RuntimeError, match="sealed"):
            should_escalate(0.3, cfg, random.Random(1), log)

    @pytest.mark.parametrize("bad_score", [-0.1, 1.1, float("nan"), float("inf")])
    def test_rejects_invalid_l1_score(self, bad_score: float) -> None:
        cfg = RTPMConfig()
        log, sink = _make_log()
        with pytest.raises(ValueError, match="l1_score"):
            should_escalate(bad_score, cfg, random.Random(1), log)
        assert len(sink.records) == 0
