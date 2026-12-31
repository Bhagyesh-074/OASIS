"""Ground-truth supervisory recall computation disaggregated by taxonomy and severity (FR-28, ADR-014).

Per ADR-014 and docs/TESTING.md:
"Detection recall per failure type is COUNT(detected=1) / COUNT(*) grouped by
failure_type and severity — reported disaggregated, never as a single aggregate,
because a single number would be an artifact of the injection mix."

This module is a pure function and exposes NO top-level scalar aggregate metric function.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity

__all__ = [
    "RecallCell",
    "RecallTable",
    "compute_recall_table",
]

VALID_DETECTION_LAYERS: tuple[str, ...] = ("l1_embed", "l2_judge", "l3_verifier")


@dataclass(frozen=True)
class RecallCell:
    """Disaggregated recall statistics for one (failure_type, severity) cell.

    Parameters
    ----------
    failure_type:
        The failure taxonomy type.
    severity:
        The severity level.
    n:
        Total number of ground-truth injections in this cell (always displayed).
    recall_by_layer:
        Mapping of layer names ("l1_embed", "l2_judge", "l3_verifier") to recall float.
        If n == 0, each layer recall is None (never 0.0).
    recall_any:
        Fraction of injections in this cell detected by at least one layer.
        If n == 0, recall_any is None (never 0.0).
    """

    failure_type: FailureType
    severity: Severity
    n: int
    recall_by_layer: dict[str, float | None]
    recall_any: float | None


@dataclass(frozen=True)
class RecallTable:
    """Full 18-cell recall breakdown across all failure types and severities.

    Parameters
    ----------
    cells:
        Dictionary of cells keyed by (FailureType, Severity). All 18 pairs are always present.
    total_injections:
        Total ground-truth injected failures across all cells.
    overall_recall_any:
        Overall any-layer recall across all cells, or None if total_injections == 0.
        (Retained strictly as a table-level attribute, not as an aggregate function).
    """

    cells: dict[tuple[FailureType, Severity], RecallCell]
    total_injections: int
    overall_recall_any: float | None


def compute_recall_table(
    injections: Sequence[InjectedFailure],
    detections: Mapping[str, Mapping[str, bool]],
) -> RecallTable:
    """Compute disaggregated supervisory recall across all types and severities.

    Parameters
    ----------
    injections:
        Sequence of ground-truth InjectedFailure records.
    detections:
        Mapping from inj_id to a dictionary mapping layer names ("l1_embed",
        "l2_judge", "l3_verifier") to detection booleans.

    Returns
    -------
    RecallTable
        Complete table containing all 18 (FailureType, Severity) cells with
        sample counts and disaggregated layer recall.
    """
    if not isinstance(injections, Sequence) or isinstance(injections, (str, bytes)):
        raise TypeError(
            f"injections must be a Sequence of InjectedFailure, got {type(injections).__name__}"
        )
    if not isinstance(detections, Mapping):
        raise TypeError(
            f"detections must be a Mapping from inj_id to layer detections, got {type(detections).__name__}"
        )

    # Group injections by (failure_type, severity) with strict label validation.
    grouped: dict[tuple[FailureType, Severity], list[InjectedFailure]] = {
        (ft, sev): [] for ft in FailureType for sev in Severity
    }
    seen_ids: set[str] = set()
    validated: dict[str, dict[str, bool]] = {}
    for inj in injections:
        if not isinstance(inj, InjectedFailure):
            raise TypeError(
                f"injections entries must be InjectedFailure, got {type(inj).__name__}"
            )
        if inj.inj_id in seen_ids:
            raise ValueError(f"Duplicate inj_id {inj.inj_id!r} in injections")
        seen_ids.add(inj.inj_id)
        if inj.inj_id not in detections:
            raise ValueError(f"Missing detection labels for inj_id {inj.inj_id!r}")
        entry = detections[inj.inj_id]
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"Detection entry for {inj.inj_id!r} must be a Mapping, got {type(entry).__name__}"
            )
        unknown_layers = set(entry) - set(VALID_DETECTION_LAYERS)
        if unknown_layers:
            raise ValueError(
                f"Unknown detection layers for {inj.inj_id!r}: {sorted(unknown_layers)}"
            )
        row: dict[str, bool] = {}
        for layer in VALID_DETECTION_LAYERS:
            if layer not in entry:
                raise ValueError(
                    f"Missing detection observation for ({inj.inj_id!r}, {layer!r})"
                )
            value = entry[layer]
            if type(value) is not bool:
                raise TypeError(
                    f"Detection value for ({inj.inj_id!r}, {layer!r}) must be bool, "
                    f"got {type(value).__name__} ({value!r})"
                )
            row[layer] = value
        validated[inj.inj_id] = row
        grouped[(inj.failure_type, inj.severity)].append(inj)

    extra_ids = set(detections) - seen_ids
    if extra_ids:
        raise ValueError(f"Unknown injection IDs in detections: {sorted(extra_ids)}")

    cells: dict[tuple[FailureType, Severity], RecallCell] = {}
    total_detected_any = 0

    for (ft, sev), cell_injections in grouped.items():
        n = len(cell_injections)
        if n == 0:
            cells[(ft, sev)] = RecallCell(
                failure_type=ft,
                severity=sev,
                n=0,
                recall_by_layer={layer: None for layer in VALID_DETECTION_LAYERS},
                recall_any=None,
            )
            continue

        layer_recalls: dict[str, float | None] = {}
        for layer in VALID_DETECTION_LAYERS:
            count = sum(1 for inj in cell_injections if validated[inj.inj_id][layer])
            layer_recalls[layer] = count / n

        detected_any_cell = sum(
            1
            for inj in cell_injections
            if any(validated[inj.inj_id][layer] for layer in VALID_DETECTION_LAYERS)
        )
        total_detected_any += detected_any_cell

        cells[(ft, sev)] = RecallCell(
            failure_type=ft,
            severity=sev,
            n=n,
            recall_by_layer=layer_recalls,
            recall_any=detected_any_cell / n,
        )

    total_injections = len(injections)
    overall_any = (
        (total_detected_any / total_injections) if total_injections > 0 else None
    )

    return RecallTable(
        cells=cells,
        total_injections=total_injections,
        overall_recall_any=overall_any,
    )
