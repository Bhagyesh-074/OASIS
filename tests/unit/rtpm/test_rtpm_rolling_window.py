"""Unit tests for RollingWindow sustained-underperformance flagging (FR-14, FR-24)."""

from __future__ import annotations

import pytest

from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified


def _make_window(
    window_size: int = 3,
    threshold: float = 0.5,
) -> tuple[RollingWindow, InMemorySink, DecisionLog]:
    cfg = RTPMConfig(window_size=window_size, flag_threshold=threshold)
    sink = InMemorySink()
    log = DecisionLog(run_id="run-rw-1", sink=sink)
    return RollingWindow(cfg, log), sink, log


class TestRollingWindowFlagging:
    """Synthetic sequence invariants for RollingWindow (FR-14)."""

    def test_window_not_full_never_flags(self) -> None:
        rw, sink, _ = _make_window(window_size=3, threshold=0.5)
        assert rw.add("agent-1", 0.1, {"factuality": 0.1}) is None
        assert rw.add("agent-1", 0.2, {"factuality": 0.2}) is None
        assert len(sink.records) == 0

    def test_single_dip_does_not_flag(self) -> None:
        rw, sink, _ = _make_window(window_size=3, threshold=0.5)
        scores = [0.85, 0.10, 0.80, 0.90, 0.20, 0.75]
        events = [rw.add("agent-1", s, {"relevance": s}) for s in scores]
        assert all(ev is None for ev in events)
        assert len(sink.records) == 0

    def test_exact_threshold_does_not_trigger_breach(self) -> None:
        rw, sink, _ = _make_window(window_size=3, threshold=0.5)
        events = [rw.add("agent-1", 0.5, {"adherence": 0.5}) for _ in range(4)]
        assert all(ev is None for ev in events)
        assert len(sink.records) == 0

    def test_sustained_breach_flags_exactly_once_at_window_fill(self) -> None:
        rw, sink, _ = _make_window(window_size=3, threshold=0.5)
        sequence = [0.7, 0.4, 0.3, 0.2, 0.1]
        # Window reaches [0.4, 0.3, 0.2] at index 3 (4th call) and stays breached at index 4.
        events = [
            rw.add("agent-1", val, {"factuality": val, "relevance": val + 0.2})
            for val in sequence
        ]

        assert events[0] is None
        assert events[1] is None
        assert events[2] is None  # window is [0.7, 0.4, 0.3] -> 0.7 is not < 0.5
        flag = events[3]
        assert isinstance(flag, FlagEvent)
        assert events[4] is None  # already flagged during this unbroken breach

        assert flag.agent_id == "agent-1"
        assert flag.window_mean == pytest.approx((0.4 + 0.3 + 0.2) / 3.0)
        assert flag.threshold == 0.5
        assert flag.window_size == 3
        assert flag.breached_dimension == "factuality"
        assert flag.dimension_means["factuality"] == pytest.approx(
            (0.4 + 0.3 + 0.2) / 3.0
        )

        assert len(sink.records) == 1
        rec = sink.records[0]
        assert rec.component == "RTPM"
        assert rec.decision == "flag_agent"
        assert rec.inputs["agent_id"] == "agent-1"
        assert rec.inputs["breached_dimension"] == "factuality"
        assert_all_justified(sink.records)

    def test_recovery_prevents_flag_and_rearms_future_breach(self) -> None:
        rw, sink, _ = _make_window(window_size=3, threshold=0.5)
        # Two low + recovery + two low -> never flags
        for s in [0.2, 0.2, 0.6, 0.2, 0.2]:
            assert rw.add("agent-1", s) is None
        assert len(sink.records) == 0

        # Third low after recovery triggers breach -> flags once
        flag_1 = rw.add("agent-1", 0.2)
        assert flag_1 is not None

        # Recover cleanly, then fail 3 more times -> flags a second time cleanly
        assert rw.add("agent-1", 0.8) is None
        assert rw.add("agent-1", 0.1) is None
        assert rw.add("agent-1", 0.1) is None
        flag_2 = rw.add("agent-1", 0.1)
        assert flag_2 is not None
        assert len(sink.records) == 2

    def test_reset_clears_single_agent_only(self) -> None:
        rw, _, _ = _make_window(window_size=3, threshold=0.5)
        rw.add("agent-a", 0.2)
        rw.add("agent-a", 0.2)
        rw.add("agent-b", 0.2)
        rw.add("agent-b", 0.2)

        rw.reset("agent-a")
        assert rw.window_scores("agent-a") == []
        assert rw.window_scores("agent-b") == [0.2, 0.2]

        # agent-a needs a fresh 3-sample window; agent-b flags immediately on its 3rd sample
        assert rw.add("agent-a", 0.2) is None
        flag_b = rw.add("agent-b", 0.2)
        assert flag_b is not None
        assert flag_b.agent_id == "agent-b"

    def test_breached_dimension_uses_lowest_present_window_mean(self) -> None:
        rw, _, _ = _make_window(window_size=3, threshold=0.5)
        rw.add(
            "agent-x",
            0.3,
            {"relevance": 0.9, "factuality": 0.1, "adherence": 0.4, "completeness": None},
        )
        rw.add(
            "agent-x",
            0.3,
            {"relevance": 0.8, "factuality": 0.2, "adherence": 0.3},
        )
        flag = rw.add(
            "agent-x",
            0.3,
            {"relevance": 0.7, "factuality": 0.3, "adherence": 0.25},
        )

        assert flag is not None
        assert flag.dimension_means == {
            "adherence": pytest.approx((0.4 + 0.3 + 0.25) / 3.0),
            "factuality": pytest.approx((0.1 + 0.2 + 0.3) / 3.0),
            "relevance": pytest.approx((0.9 + 0.8 + 0.7) / 3.0),
        }
        assert flag.breached_dimension == "factuality"
