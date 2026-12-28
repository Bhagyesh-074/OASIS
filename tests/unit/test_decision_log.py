"""Unit tests for xai.decision_log (FR-24).

Offline, deterministic, no network, no live model.
Tests cover: record creation, validation rejections, seal behaviour,
the assert_all_justified invariant helper, and InMemorySink correctness.
"""

from __future__ import annotations

from typing import Any

import pytest

from oasis.xai.decision_log import (
    VALID_COMPONENTS,
    DecisionLog,
    DecisionRecord,
    DecisionSink,
    InMemorySink,
    assert_all_justified,
)

# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------
_COUNTER: int = 0


def _fake_clock() -> str:
    """Return a fixed ISO timestamp for deterministic tests."""
    return "2026-10-01T00:00:00+00:00"


def _fake_id_factory() -> str:
    """Return sequential IDs for deterministic tests."""
    global _COUNTER
    _COUNTER += 1
    return f"decision-{_COUNTER:04d}"


@pytest.fixture(autouse=True)
def _reset_counter() -> None:
    """Reset the global counter before each test."""
    global _COUNTER
    _COUNTER = 0


def _make_log(
    run_id: str = "run-001",
    sink: InMemorySink | None = None,
) -> tuple[DecisionLog, InMemorySink]:
    """Create a DecisionLog with deterministic clock and ID factory."""
    s = sink or InMemorySink()
    log = DecisionLog(
        run_id=run_id,
        sink=s,
        clock=_fake_clock,
        id_factory=_fake_id_factory,
    )
    return log, s


# ---------------------------------------------------------------------------
# DecisionRecord
# ---------------------------------------------------------------------------
class TestDecisionRecord:
    """Tests for the DecisionRecord frozen dataclass."""

    def test_frozen(self) -> None:
        """Mutation of a frozen record must raise."""
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="RBE",
            decision="admit_allow",
            inputs={"key": "value"},
            justification="Budget sufficient",
            created_at="2026-10-01T00:00:00+00:00",
        )
        with pytest.raises(AttributeError):
            rec.component = "TCE"  # type: ignore[misc]

    def test_inputs_json_sorted_keys(self) -> None:
        """inputs_json serialises with sorted keys for determinism."""
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="TCE",
            decision="estimate",
            inputs={"z_key": 2, "a_key": 1},
            justification="Computed estimate",
            created_at="2026-10-01T00:00:00+00:00",
        )
        assert rec.inputs_json == '{"a_key": 1, "z_key": 2}'

    def test_inputs_json_empty_dict(self) -> None:
        """Empty inputs serialise to '{}'."""
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="CM",
            decision="retrieve",
            inputs={},
            justification="Cold start",
            created_at="2026-10-01T00:00:00+00:00",
        )
        assert rec.inputs_json == "{}"


# ---------------------------------------------------------------------------
# InMemorySink
# ---------------------------------------------------------------------------
class TestInMemorySink:
    """Tests for the InMemorySink implementation."""

    def test_implements_protocol(self) -> None:
        """InMemorySink satisfies the DecisionSink runtime protocol check."""
        assert isinstance(InMemorySink(), DecisionSink)

    def test_write_and_read(self) -> None:
        """Written records are retrievable via .records."""
        sink = InMemorySink()
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="RTPM",
            decision="flag_agent",
            inputs={},
            justification="Window breach",
            created_at="2026-10-01T00:00:00+00:00",
        )
        sink.write(rec)
        assert len(sink.records) == 1
        assert sink.records[0] == rec
        assert sink.records[0] is not rec

    def test_records_returns_copy(self) -> None:
        """Mutating the returned list does not affect the internal buffer."""
        sink = InMemorySink()
        records = sink.records
        records.append(None)  # type: ignore[arg-type]
        assert len(sink.records) == 0

    def test_clear(self) -> None:
        """clear() empties the internal buffer."""
        sink = InMemorySink()
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="RE",
            decision="swap",
            inputs={},
            justification="Agent flagged",
            created_at="2026-10-01T00:00:00+00:00",
        )
        sink.write(rec)
        sink.clear()
        assert len(sink.records) == 0

    def test_multiple_writes_preserve_order(self) -> None:
        """Records are returned in insertion order."""
        sink = InMemorySink()
        for i in range(5):
            sink.write(
                DecisionRecord(
                    decision_id=f"d{i}",
                    run_id="r1",
                    component="RBE",
                    decision=f"step_{i}",
                    inputs={},
                    justification=f"Step {i}",
                    created_at="2026-10-01T00:00:00+00:00",
                )
            )
        assert [r.decision_id for r in sink.records] == [
            "d0",
            "d1",
            "d2",
            "d3",
            "d4",
        ]


# ---------------------------------------------------------------------------
# DecisionLog.record — happy path
# ---------------------------------------------------------------------------
class TestDecisionLogRecord:
    """Tests for DecisionLog.record success cases."""

    def test_record_returns_decision_record(self) -> None:
        """record() returns a fully populated DecisionRecord."""
        log, _sink = _make_log()
        rec = log.record(
            component="RBE",
            decision="admit_allow",
            inputs={"projected_cost": 0.5},
            justification="Budget has capacity",
        )
        assert isinstance(rec, DecisionRecord)
        assert rec.component == "RBE"
        assert rec.decision == "admit_allow"
        assert rec.justification == "Budget has capacity"
        assert rec.run_id == "run-001"
        assert rec.created_at == "2026-10-01T00:00:00+00:00"

    def test_record_written_to_sink(self) -> None:
        """record() writes the returned record to the sink."""
        log, sink = _make_log()
        rec = log.record(
            component="TCE",
            decision="estimate",
            inputs={"task_id": "t1"},
            justification="Complexity computed",
        )
        assert len(sink.records) == 1
        assert sink.records[0] == rec
        assert sink.records[0] is not rec

    def test_all_valid_components_accepted(self) -> None:
        """Every component in VALID_COMPONENTS is accepted."""
        log, sink = _make_log()
        for comp in sorted(VALID_COMPONENTS):
            rec = log.record(
                component=comp,
                decision="test_decision",
                inputs={},
                justification=f"Testing {comp}",
            )
            assert rec.component == comp
        assert len(sink.records) == len(VALID_COMPONENTS)

    def test_decision_name_is_free_string(self) -> None:
        """Decision names are not from a fixed vocabulary."""
        log, _sink = _make_log()
        rec = log.record(
            component="RTPM",
            decision="my_custom_decision_name_123",
            inputs={},
            justification="Custom decision",
        )
        assert rec.decision == "my_custom_decision_name_123"

    def test_sequential_ids_from_factory(self) -> None:
        """IDs come from the injected id_factory."""
        log, _sink = _make_log()
        r1 = log.record("RBE", "d1", {}, "j1")
        r2 = log.record("RBE", "d2", {}, "j2")
        assert r1.decision_id == "decision-0001"
        assert r2.decision_id == "decision-0002"

    def test_inputs_dict_is_copied(self) -> None:
        """Caller mutation of the inputs dict does not affect the record."""
        log, _sink = _make_log()
        inputs: dict[str, Any] = {"key": "original"}
        rec = log.record("RBE", "test", inputs, "justification text")
        inputs["key"] = "mutated"
        assert rec.inputs["key"] == "original"

    def test_nested_inputs_accepted(self) -> None:
        """Nested dicts and lists in inputs are accepted if JSON-serialisable."""
        log, _sink = _make_log()
        rec = log.record(
            component="TCE",
            decision="estimate",
            inputs={"nested": {"list": [1, 2, 3], "flag": True}},
            justification="Nested inputs",
        )
        assert rec.inputs["nested"]["list"] == [1, 2, 3]

    def test_run_id_propagated(self) -> None:
        """The run_id passed to DecisionLog appears on every record."""
        log, _sink = _make_log(run_id="run-xyz")
        rec = log.record("ASL", "spawn", {}, "Team built")
        assert rec.run_id == "run-xyz"


# ---------------------------------------------------------------------------
# DecisionLog.record — validation rejections
# ---------------------------------------------------------------------------
class TestDecisionLogValidation:
    """Tests for DecisionLog.record validation (write-nothing on rejection)."""

    def test_reject_empty_justification(self) -> None:
        """Empty-string justification is rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises(ValueError, match="justification"):
            log.record("RBE", "test", {}, "")
        assert len(sink.records) == 0

    def test_reject_whitespace_justification(self) -> None:
        """Whitespace-only justification is rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises(ValueError, match="justification"):
            log.record("RBE", "test", {}, "   \t\n  ")
        assert len(sink.records) == 0

    def test_reject_none_justification(self) -> None:
        """None justification is rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises((ValueError, TypeError)):
            log.record("RBE", "test", {}, None)  # type: ignore[arg-type]
        assert len(sink.records) == 0

    def test_reject_unknown_component(self) -> None:
        """Unknown component name is rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises(ValueError, match="Unknown component"):
            log.record("UNKNOWN", "test", {}, "valid justification")
        assert len(sink.records) == 0

    def test_reject_empty_component(self) -> None:
        """Empty component string is rejected."""
        log, sink = _make_log()
        with pytest.raises(ValueError, match="Unknown component"):
            log.record("", "test", {}, "valid justification")
        assert len(sink.records) == 0

    def test_reject_blank_decision_name(self) -> None:
        """Blank decision name is rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises(ValueError, match="[Dd]ecision name"):
            log.record("RBE", "", {}, "valid justification")
        assert len(sink.records) == 0

    def test_reject_whitespace_decision_name(self) -> None:
        """Whitespace-only decision name is rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises(ValueError, match="[Dd]ecision name"):
            log.record("RBE", "   ", {}, "valid justification")
        assert len(sink.records) == 0

    def test_reject_non_serialisable_inputs_object(self) -> None:
        """Non-JSON-serialisable inputs are rejected; nothing is written."""
        log, sink = _make_log()
        with pytest.raises(TypeError, match="[Ss]eriali"):
            log.record("RBE", "test", {"bad": object()}, "valid justification")
        assert len(sink.records) == 0

    def test_reject_non_serialisable_inputs_inf(self) -> None:
        """float('inf') in inputs is rejected as non-JSON-compliant."""
        log, sink = _make_log()
        with pytest.raises(TypeError, match="[Ss]eriali"):
            log.record(
                "RBE", "test", {"bad": float("inf")}, "valid justification"
            )
        assert len(sink.records) == 0

    def test_reject_does_not_write_partial(self) -> None:
        """A rejected record does not leave a partial write in the sink."""
        log, sink = _make_log()
        # First: valid record
        log.record("RBE", "good", {}, "justified")
        assert len(sink.records) == 1

        # Second: invalid (blank justification) — should not increment
        with pytest.raises(ValueError):
            log.record("RBE", "bad", {}, "")
        assert len(sink.records) == 1


# ---------------------------------------------------------------------------
# DecisionLog.seal
# ---------------------------------------------------------------------------
class TestDecisionLogSeal:
    """Tests for DecisionLog.seal behaviour."""

    def test_record_after_seal_raises(self) -> None:
        """Recording after seal raises RuntimeError."""
        log, _sink = _make_log()
        log.record("RBE", "test", {}, "before seal")
        log.seal()
        with pytest.raises(RuntimeError, match="sealed"):
            log.record("RBE", "test", {}, "after seal")

    def test_seal_is_idempotent(self) -> None:
        """Calling seal() twice does not raise."""
        log, _sink = _make_log()
        log.seal()
        log.seal()
        assert log.sealed is True

    def test_sealed_property_initially_false(self) -> None:
        """A new DecisionLog is not sealed."""
        log, _sink = _make_log()
        assert log.sealed is False

    def test_sealed_property_after_seal(self) -> None:
        """sealed is True after seal()."""
        log, _sink = _make_log()
        log.seal()
        assert log.sealed is True

    def test_seal_preserves_existing_records(self) -> None:
        """Sealing does not discard records already written."""
        log, sink = _make_log()
        log.record("RBE", "d1", {}, "justified")
        log.record("TCE", "d2", {}, "also justified")
        log.seal()
        assert len(sink.records) == 2


# ---------------------------------------------------------------------------
# assert_all_justified — FR-24 invariant helper
# ---------------------------------------------------------------------------
class TestAssertAllJustified:
    """Tests for the FR-24 invariant helper."""

    def test_passes_with_justified_records(self) -> None:
        """No assertion when all records have non-empty justifications."""
        log, sink = _make_log()
        log.record("RBE", "d1", {}, "justified 1")
        log.record("TCE", "d2", {}, "justified 2")
        assert_all_justified(sink.records)  # should not raise

    def test_passes_with_empty_sequence(self) -> None:
        """No assertion on an empty record sequence."""
        assert_all_justified([])  # should not raise

    def test_fails_on_empty_justification(self) -> None:
        """Empty-string justification trips the assertion."""
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="RBE",
            decision="test",
            inputs={},
            justification="",
            created_at="2026-10-01T00:00:00+00:00",
        )
        with pytest.raises(AssertionError, match="FR-24"):
            assert_all_justified([rec])

    def test_fails_on_whitespace_justification(self) -> None:
        """Whitespace-only justification trips the assertion."""
        rec = DecisionRecord(
            decision_id="d1",
            run_id="r1",
            component="RBE",
            decision="test",
            inputs={},
            justification="   \t  ",
            created_at="2026-10-01T00:00:00+00:00",
        )
        with pytest.raises(AssertionError, match="FR-24"):
            assert_all_justified([rec])

    def test_identifies_offending_record(self) -> None:
        """The assertion message includes the offending decision_id."""
        rec = DecisionRecord(
            decision_id="offender-99",
            run_id="r1",
            component="RE",
            decision="swap",
            inputs={},
            justification="",
            created_at="2026-10-01T00:00:00+00:00",
        )
        with pytest.raises(AssertionError, match="offender-99"):
            assert_all_justified([rec])

    def test_first_violation_raises(self) -> None:
        """Assertion fires on the first bad record even if others are fine."""
        good = DecisionRecord(
            decision_id="good-1",
            run_id="r1",
            component="RBE",
            decision="allow",
            inputs={},
            justification="Fine",
            created_at="2026-10-01T00:00:00+00:00",
        )
        bad = DecisionRecord(
            decision_id="bad-1",
            run_id="r1",
            component="RBE",
            decision="allow",
            inputs={},
            justification="",
            created_at="2026-10-01T00:00:00+00:00",
        )
        with pytest.raises(AssertionError, match="bad-1"):
            assert_all_justified([good, bad])


# ---------------------------------------------------------------------------
# VALID_COMPONENTS
# ---------------------------------------------------------------------------
class TestValidComponents:
    """Sanity checks for the component set."""

    def test_expected_members(self) -> None:
        """VALID_COMPONENTS matches the DATABASE.md CHECK constraint."""
        assert VALID_COMPONENTS == {"CM", "TCE", "RBE", "ASL", "RTPM", "RE"}

    def test_frozen(self) -> None:
        """VALID_COMPONENTS is immutable."""
        assert isinstance(VALID_COMPONENTS, frozenset)


def test_nested_snapshots_survive_mutations_after_sealing() -> None:
    log, sink = _make_log()
    inputs = {"nested": [{"value": 1}]}
    record = log.record("TCE", "estimate_mvts", inputs, "One subtask")
    before = sink.records
    log.seal()
    inputs["nested"][0]["value"] = 2
    record.inputs["nested"][0]["value"] = 3
    before[0].inputs["nested"][0]["value"] = 4
    assert sink.records[0].inputs == {"nested": [{"value": 1}]}


@pytest.mark.parametrize("run_id", ["", "  "])
def test_reject_blank_run_identity(run_id: str) -> None:
    with pytest.raises(ValueError, match="run ID"):
        DecisionLog(run_id, InMemorySink())


def test_buffered_sink_owns_its_snapshot_after_sealing() -> None:
    class Buffer:
        def __init__(self) -> None:
            self.pending: list[DecisionRecord] = []

        def write(self, record: DecisionRecord) -> None:
            self.pending.append(record)

    sink = Buffer()
    log = DecisionLog("run", sink)
    result = log.record("RBE", "admit_allow", {"nested": [1]}, "Fits the budget.")
    log.seal()
    result.inputs["nested"].append(2)
    assert sink.pending[0].inputs == {"nested": [1]}
