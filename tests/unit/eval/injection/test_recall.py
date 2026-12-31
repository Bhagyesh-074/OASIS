"""Unit tests for ground-truth supervisory recall computation (FR-28, ADR-014)."""

from __future__ import annotations

import inspect

import pytest

import oasis.eval.injection.recall as recall_module
from oasis.eval.injection.recall import (
    RecallCell,
    RecallTable,
    compute_recall_table,
)
from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity


class TestRecallTableStructure:
    """Verifies that RecallTable enforces disaggregated reporting per ADR-014."""

    def test_all_18_cells_present_even_when_injections_is_empty(self) -> None:
        table = compute_recall_table(injections=[], detections={})
        assert isinstance(table, RecallTable)
        assert table.total_injections == 0
        assert table.overall_recall_any is None
        assert len(table.cells) == 18

        for ft in FailureType:
            for sev in Severity:
                assert (ft, sev) in table.cells
                cell = table.cells[(ft, sev)]
                assert isinstance(cell, RecallCell)
                assert cell.n == 0
                assert cell.recall_any is None
                assert cell.recall_by_layer["l1_embed"] is None
                assert cell.recall_by_layer["l2_judge"] is None
                assert cell.recall_by_layer["l3_verifier"] is None

    def test_hand_built_recall_calculation(self) -> None:
        # Create 3 injections:
        # 1. numeric_perturb / subtle -> detected by l1_embed
        # 2. numeric_perturb / subtle -> detected by l2_judge and l3_verifier
        # 3. numeric_perturb / subtle -> NOT detected
        # 4. topical_drift / gross   -> detected by l1_embed
        inj1 = InjectedFailure(
            inj_id="inj_01",
            run_id="run_1",
            agent_id="ag",
            step=1,
            failure_type=FailureType.NUMERIC_PERTURB,
            severity=Severity.SUBTLE,
        )
        inj2 = InjectedFailure(
            inj_id="inj_02",
            run_id="run_1",
            agent_id="ag",
            step=2,
            failure_type=FailureType.NUMERIC_PERTURB,
            severity=Severity.SUBTLE,
        )
        inj3 = InjectedFailure(
            inj_id="inj_03",
            run_id="run_1",
            agent_id="ag",
            step=3,
            failure_type=FailureType.NUMERIC_PERTURB,
            severity=Severity.SUBTLE,
        )
        inj4 = InjectedFailure(
            inj_id="inj_04",
            run_id="run_1",
            agent_id="ag",
            step=4,
            failure_type=FailureType.TOPICAL_DRIFT,
            severity=Severity.GROSS,
        )

        detections = {
            "inj_01": {"l1_embed": True, "l2_judge": False, "l3_verifier": False},
            "inj_02": {"l1_embed": False, "l2_judge": True, "l3_verifier": True},
            "inj_03": {"l1_embed": False, "l2_judge": False, "l3_verifier": False},
            "inj_04": {"l1_embed": True, "l2_judge": False, "l3_verifier": False},
        }

        table = compute_recall_table(
            injections=[inj1, inj2, inj3, inj4],
            detections=detections,
        )

        assert table.total_injections == 4
        # Any detected: inj_01, inj_02, inj_04 -> 3 / 4 = 0.75
        assert table.overall_recall_any == pytest.approx(0.75)

        # Check (numeric_perturb, subtle): n = 3
        cell_num_sub = table.cells[(FailureType.NUMERIC_PERTURB, Severity.SUBTLE)]
        assert cell_num_sub.n == 3
        assert cell_num_sub.recall_by_layer["l1_embed"] == pytest.approx(1 / 3)
        assert cell_num_sub.recall_by_layer["l2_judge"] == pytest.approx(1 / 3)
        assert cell_num_sub.recall_by_layer["l3_verifier"] == pytest.approx(1 / 3)
        assert cell_num_sub.recall_any == pytest.approx(2 / 3)

        # Check (topical_drift, gross): n = 1
        cell_drift_gross = table.cells[(FailureType.TOPICAL_DRIFT, Severity.GROSS)]
        assert cell_drift_gross.n == 1
        assert cell_drift_gross.recall_by_layer["l1_embed"] == pytest.approx(1.0)
        assert cell_drift_gross.recall_by_layer["l2_judge"] == pytest.approx(0.0)
        assert cell_drift_gross.recall_by_layer["l3_verifier"] == pytest.approx(0.0)
        assert cell_drift_gross.recall_any == pytest.approx(1.0)

        # Check empty cell: n = 0, recall = None (never 0.0)
        cell_empty = table.cells[(FailureType.SILENT_TRUNCATION, Severity.MODERATE)]
        assert cell_empty.n == 0
        assert cell_empty.recall_any is None
        assert cell_empty.recall_by_layer["l1_embed"] is None

    def test_no_scalar_aggregate_recall_function_exposed(self) -> None:
        """Requirement: The module must NOT expose any function that returns a single aggregate number."""
        public_callables = [
            name
            for name, obj in inspect.getmembers(recall_module, inspect.isfunction)
            if not name.startswith("_") and obj.__module__ == recall_module.__name__
        ]
        # Only compute_recall_table should be exposed
        assert public_callables == ["compute_recall_table"]
        # Assert no aggregate or scalar functions in __all__ if present
        for name in getattr(recall_module, "__all__", []):
            assert "scalar" not in name.lower()
            assert "aggregate" not in name.lower()

    @pytest.mark.parametrize("bad_value", ["false", "true", 0, 1, None])
    def test_rejects_non_boolean_detection_values(self, bad_value: object) -> None:
        inj = InjectedFailure(
            inj_id="inj_bad",
            run_id="run_1",
            agent_id="ag",
            step=1,
            failure_type=FailureType.NUMERIC_PERTURB,
            severity=Severity.SUBTLE,
        )
        with pytest.raises(TypeError, match="must be bool"):
            compute_recall_table(
                injections=[inj],
                detections={"inj_bad": {"l1_embed": bad_value, "l2_judge": False, "l3_verifier": False}},  # type: ignore[dict-item]
            )

    def test_rejects_missing_labels_missing_layer_unknown_layer_and_duplicates(self) -> None:
        inj = InjectedFailure(
            inj_id="inj_01",
            run_id="run_1",
            agent_id="ag",
            step=1,
            failure_type=FailureType.NUMERIC_PERTURB,
            severity=Severity.SUBTLE,
        )
        with pytest.raises(ValueError, match="Missing detection labels"):
            compute_recall_table(injections=[inj], detections={})
        with pytest.raises(ValueError, match="Missing detection observation"):
            compute_recall_table(
                injections=[inj],
                detections={"inj_01": {"l1_embed": True, "l2_judge": False}},
            )
        with pytest.raises(ValueError, match="Unknown detection layers"):
            compute_recall_table(
                injections=[inj],
                detections={"inj_01": {"l1_embed": True, "l2_judge": False, "l3_verifier": False, "bogus": True}},
            )
        with pytest.raises(ValueError, match="Duplicate inj_id"):
            compute_recall_table(
                injections=[inj, inj],
                detections={"inj_01": {"l1_embed": True, "l2_judge": False, "l3_verifier": False}},
            )
        with pytest.raises(ValueError, match="Unknown injection IDs"):
            compute_recall_table(
                injections=[inj],
                detections={
                    "inj_01": {"l1_embed": True, "l2_judge": False, "l3_verifier": False},
                    "inj_typo": {"l1_embed": False, "l2_judge": False, "l3_verifier": False},
                },
            )
        with pytest.raises(TypeError, match="Sequence of InjectedFailure"):
            compute_recall_table(injections="bad", detections={})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Mapping from inj_id"):
            compute_recall_table(injections=[], detections=["bad"])  # type: ignore[arg-type]
