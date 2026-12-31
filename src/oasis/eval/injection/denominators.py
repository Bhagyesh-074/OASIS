"""Stratified denominator integrity and mutation funnel accounting (Step 42, ADR-014)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from oasis.db.models import Database, InjectedFailureRecord
from oasis.eval.injection.detection import MatchResult
from oasis.eval.injection.injector import InjectionResult
from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity

ObservationStatus = Literal["detected", "missed", "unevaluated", "inapplicable", "failed"]
LayerName = Literal["l1_embed", "l2_judge", "l3_verifier", "flag", "reference"]
DBLayerName = Literal["l1_embed", "l2_judge", "l3_verifier"]
VALID_OBSERVATIONS: Final[frozenset[str]] = frozenset({
    "detected",
    "missed",
    "unevaluated",
    "inapplicable",
    "failed",
})
DB_LAYERS: Final[tuple[DBLayerName, ...]] = (
    "l1_embed",
    "l2_judge",
    "l3_verifier",
)
VALID_LAYERS: Final[tuple[LayerName, ...]] = (
    "l1_embed",
    "l2_judge",
    "l3_verifier",
    "flag",
    "reference",
)


def _require_non_negative_int(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class MutationFunnel:
    """Accounting of outputs from boundary entry through eligible, attempted and succeeded mutations."""

    total_outputs: int
    disabled: int
    not_sampled: int
    gated_min_tokens: int
    no_applicable_type: int
    mutation_unavailable: int
    succeeded: int

    def __post_init__(self) -> None:
        for field_name in (
            "total_outputs",
            "disabled",
            "not_sampled",
            "gated_min_tokens",
            "no_applicable_type",
            "mutation_unavailable",
            "succeeded",
        ):
            _require_non_negative_int(field_name, getattr(self, field_name))
        parts = (
            self.disabled
            + self.not_sampled
            + self.gated_min_tokens
            + self.no_applicable_type
            + self.mutation_unavailable
            + self.succeeded
        )
        if parts != self.total_outputs:
            raise ValueError(
                f"Mutation funnel counts ({parts}) do not sum to total_outputs ({self.total_outputs})"
            )

    @property
    def attempted(self) -> int:
        return self.gated_min_tokens + self.no_applicable_type + self.mutation_unavailable + self.succeeded

    @property
    def eligible(self) -> int:
        """Outputs that passed sampling, length gating and had an applicable mutation."""
        return self.mutation_unavailable + self.succeeded

    @property
    def success_rate(self) -> float | None:
        return (self.succeeded / self.eligible) if self.eligible > 0 else None

    @classmethod
    def from_results(cls, results: Sequence[InjectionResult]) -> MutationFunnel:
        if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
            raise TypeError("results must be a Sequence of InjectionResult")
        counts = {
            "disabled": 0,
            "not_sampled": 0,
            "too_short": 0,
            "no_applicable_type": 0,
            "mutation_unavailable": 0,
            "injected": 0,
        }
        for res in results:
            if not isinstance(res, InjectionResult):
                raise TypeError(f"Expected InjectionResult, got {type(res).__name__}")
            if res.status not in counts:
                raise ValueError(f"Unknown InjectionResult status {res.status!r}")
            counts[res.status] += 1
        return cls(
            total_outputs=len(results),
            disabled=counts["disabled"],
            not_sampled=counts["not_sampled"],
            gated_min_tokens=counts["too_short"],
            no_applicable_type=counts["no_applicable_type"],
            mutation_unavailable=counts["mutation_unavailable"],
            succeeded=counts["injected"],
        )


@dataclass(frozen=True)
class LayerCounts:
    """Exact outcome breakdown keeping missing, inapplicable and failed checks separate."""

    detected: int = 0
    missed: int = 0
    unevaluated: int = 0
    inapplicable: int = 0
    failed: int = 0

    def __post_init__(self) -> None:
        for name in VALID_OBSERVATIONS:
            _require_non_negative_int(name, getattr(self, name))

    @property
    def total(self) -> int:
        return self.detected + self.missed + self.unevaluated + self.inapplicable + self.failed

    @property
    def evaluated(self) -> int:
        return self.detected + self.missed

    @property
    def recall(self) -> float | None:
        """Evaluated recall only; None when no valid evaluated observations exist."""
        return (self.detected / self.evaluated) if self.evaluated > 0 else None

    @property
    def lower_bound_recall(self) -> float | None:
        """Conservative recall counting unevaluated and failed checks as misses."""
        denom = self.detected + self.missed + self.unevaluated + self.failed
        return (self.detected / denom) if denom > 0 else None

    def with_observation(self, status: ObservationStatus) -> LayerCounts:
        if status not in VALID_OBSERVATIONS:
            raise ValueError(f"Invalid observation status {status!r}")
        kwargs = {name: getattr(self, name) for name in VALID_OBSERVATIONS}
        kwargs[status] += 1
        return LayerCounts(**kwargs)

    def add(self, other: LayerCounts) -> LayerCounts:
        return LayerCounts(
            detected=self.detected + other.detected,
            missed=self.missed + other.missed,
            unevaluated=self.unevaluated + other.unevaluated,
            inapplicable=self.inapplicable + other.inapplicable,
            failed=self.failed + other.failed,
        )


@dataclass(frozen=True)
class DetectionObservation:
    """One validated, stratified detection observation."""

    job_id: str
    detector: str
    layer: str
    inj_id: str
    failure_type: FailureType
    severity: Severity
    observation: ObservationStatus

    def __post_init__(self) -> None:
        if not self.job_id.strip() or not self.detector.strip() or not self.inj_id.strip():
            raise ValueError("job_id, detector and inj_id must be non-blank strings")
        if self.layer not in VALID_LAYERS:
            raise ValueError(f"Unknown layer {self.layer!r}")
        if not isinstance(self.failure_type, FailureType):
            raise TypeError(f"failure_type must be FailureType, got {type(self.failure_type).__name__}")
        if not isinstance(self.severity, Severity):
            raise TypeError(f"severity must be Severity, got {type(self.severity).__name__}")
        if type(self.observation) is not str or self.observation not in VALID_OBSERVATIONS:
            raise ValueError(
                f"observation must be one of {sorted(VALID_OBSERVATIONS)}, got {self.observation!r}"
            )


@dataclass(frozen=True)
class StratifiedCell:
    """One (job, detector, layer, failure_type, severity) cell with full denominator counts."""

    job_id: str
    detector: str
    layer: str
    failure_type: FailureType
    severity: Severity
    n_injections: int
    counts: LayerCounts

    @property
    def recall(self) -> float | None:
        return self.counts.recall

    @property
    def lower_bound_recall(self) -> float | None:
        return self.counts.lower_bound_recall


@dataclass(frozen=True)
class DenominatorReport:
    """Complete 18-cell stratified tables per (job, detector, layer) plus optional overall summary."""

    cells: dict[tuple[str, str, str, FailureType, Severity], StratifiedCell]
    overall_by_stratum: dict[tuple[str, str, str], LayerCounts]
    funnel: MutationFunnel | None = None

    def as_dict(self) -> dict[str, Any]:
        def _counts(c: LayerCounts) -> dict[str, Any]:
            return {
                "detected": c.detected,
                "missed": c.missed,
                "unevaluated": c.unevaluated,
                "inapplicable": c.inapplicable,
                "failed": c.failed,
                "total": c.total,
                "recall": c.recall,
                "lower_bound_recall": c.lower_bound_recall,
            }

        return {
            "cells": [
                {
                    "job_id": cell.job_id,
                    "detector": cell.detector,
                    "layer": cell.layer,
                    "failure_type": cell.failure_type.value,
                    "severity": cell.severity.value,
                    "n_injections": cell.n_injections,
                    "counts": _counts(cell.counts),
                }
                for cell in self.cells.values()
            ],
            "overall_by_stratum": [
                {"job_id": j, "detector": d, "layer": layer, "counts": _counts(cnt)}
                for (j, d, layer), cnt in self.overall_by_stratum.items()
            ],
            "funnel": (
                {
                    "total_outputs": self.funnel.total_outputs,
                    "disabled": self.funnel.disabled,
                    "not_sampled": self.funnel.not_sampled,
                    "gated_min_tokens": self.funnel.gated_min_tokens,
                    "no_applicable_type": self.funnel.no_applicable_type,
                    "mutation_unavailable": self.funnel.mutation_unavailable,
                    "succeeded": self.funnel.succeeded,
                }
                if self.funnel is not None
                else None
            ),
        }


def export_denominator_report(
    path: Path,
    report: DenominatorReport,
    *,
    job_id: str,
    mode: str,
    provenance_class: str,
    input_ids: Sequence[str],
    seeds: Sequence[int],
    attempt_ids: Sequence[str],
    cache_info: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a stratified denominator report together with its bound manifest."""
    from oasis.eval.manifest import (
        build_result_manifest,
        write_json_atomic,
        write_result_manifest,
    )

    manifest = build_result_manifest(
        result_kind="detection_report",
        job_id=job_id,
        mode=mode,
        provenance_class=provenance_class,  # type: ignore[arg-type]
        input_ids=input_ids,
        seeds=seeds,
        attempt_ids=attempt_ids,
        cache_info=cache_info,
        strict=False,
    )
    write_json_atomic(path, report.as_dict())
    return write_result_manifest(path, manifest)


def build_denominator_report(
    observations: Sequence[DetectionObservation],
    *,
    strata: Sequence[tuple[str, str, str]] = (),
    funnel: MutationFunnel | None = None,
) -> DenominatorReport:
    """Build 18-cell tables per (job, detector, layer) with strict denominator integrity."""
    if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes)):
        raise TypeError("observations must be a Sequence of DetectionObservation")
    seen: set[tuple[str, str, str, str]] = set()
    stratum_set: set[tuple[str, str, str]] = set()
    for job_id, detector, layer in strata:
        if not job_id.strip() or not detector.strip() or layer not in VALID_LAYERS:
            raise ValueError(f"Invalid stratum {(job_id, detector, layer)!r}")
        stratum_set.add((job_id, detector, layer))
    bucket: dict[tuple[str, str, str, FailureType, Severity], LayerCounts] = {}
    for obs in observations:
        if not isinstance(obs, DetectionObservation):
            raise TypeError(f"Expected DetectionObservation, got {type(obs).__name__}")
        dedup_key = (obs.job_id, obs.detector, obs.layer, obs.inj_id)
        if dedup_key in seen:
            raise ValueError(f"Duplicate observation for {dedup_key}")
        seen.add(dedup_key)
        stratum = (obs.job_id, obs.detector, obs.layer)
        stratum_set.add(stratum)
        cell_key = (obs.job_id, obs.detector, obs.layer, obs.failure_type, obs.severity)
        bucket[cell_key] = bucket.get(cell_key, LayerCounts()).with_observation(obs.observation)

    cells: dict[tuple[str, str, str, FailureType, Severity], StratifiedCell] = {}
    overall: dict[tuple[str, str, str], LayerCounts] = {}
    for stratum in sorted(stratum_set):
        job_id, detector, layer = stratum
        agg = LayerCounts()
        for ft in FailureType:
            for sev in Severity:
                key = (job_id, detector, layer, ft, sev)
                counts = bucket.get(key, LayerCounts())
                cells[key] = StratifiedCell(
                    job_id=job_id,
                    detector=detector,
                    layer=layer,
                    failure_type=ft,
                    severity=sev,
                    n_injections=counts.total,
                    counts=counts,
                )
                agg = agg.add(counts)
        overall[stratum] = agg
    return DenominatorReport(cells=cells, overall_by_stratum=overall, funnel=funnel)


def observations_from_db(
    db: Database,
    *,
    job_id: str,
    detector: str = "oasis",
    include_superseded: bool = False,
) -> list[DetectionObservation]:
    """Load persisted detection rows for a job; fail closed on missing labels or duplicate attempts."""
    if not job_id.strip() or not detector.strip():
        raise ValueError("job_id and detector must be non-blank")
    from oasis.eval.manifest import manifest_provenance, require_homogeneous_provenance

    job_runs = [run for run in db.list_runs() if run.job_id == job_id]
    superseded = {run.retry_of_run_id for run in job_runs if run.retry_of_run_id is not None}
    selected = job_runs if include_superseded else [run for run in job_runs if run.run_id not in superseded]
    require_homogeneous_provenance(
        [manifest_provenance(run.manifest) for run in selected],
        context=f"detection job {job_id!r}",
    )
    if not include_superseded:
        seen_cells: set[tuple[str, str, int, str]] = set()
        for run in selected:
            cell = (run.task_id, run.arm, run.seed, run.framework)
            if cell in seen_cells:
                raise ValueError(f"Duplicate active attempts for {cell} in job {job_id!r}")
            seen_cells.add(cell)

    out: list[DetectionObservation] = []
    for run in selected:
        for inj in db.get_injected_failures(run.run_id):
            dets = {row.layer: row.observation for row in db.get_detections(inj.inj_id)}
            missing = [layer for layer in DB_LAYERS if layer not in dets]
            if missing:
                raise ValueError(
                    f"Missing persisted detection observations for {inj.inj_id!r}: {missing}"
                )
            for layer in DB_LAYERS:
                out.append(DetectionObservation(
                    job_id=job_id,
                    detector=detector,
                    layer=layer,
                    inj_id=inj.inj_id,
                    failure_type=FailureType(inj.failure_type),
                    severity=Severity(inj.severity),
                    observation=dets[layer],
                ))
    return out


def observations_from_match(
    ground_truth: Sequence[InjectedFailure | InjectedFailureRecord],
    result: MatchResult,
    *,
    job_id: str,
    detector: str = "oasis",
) -> list[DetectionObservation]:
    """Convert a Step 41 MatchResult into stratified observations across layers, flags and references."""
    if not job_id.strip() or not detector.strip():
        raise ValueError("job_id and detector must be non-blank")
    out: list[DetectionObservation] = []
    for inj in ground_truth:
        ft = FailureType(inj.failure_type)
        sev = Severity(inj.severity)
        if inj.inj_id not in result.details:
            raise ValueError(f"Missing match details for {inj.inj_id!r}")
        if inj.inj_id not in result.flag_matches:
            raise ValueError(f"Missing flag match for {inj.inj_id!r}")
        layer_map = result.details[inj.inj_id]
        for layer in DB_LAYERS:
            if layer not in layer_map:
                raise ValueError(f"Missing layer match for ({inj.inj_id!r}, {layer!r})")
            out.append(DetectionObservation(
                job_id=job_id, detector=detector, layer=layer,
                inj_id=inj.inj_id, failure_type=ft, severity=sev,
                observation=layer_map[layer].observation,
            ))
        out.append(DetectionObservation(
            job_id=job_id, detector=detector, layer="flag",
            inj_id=inj.inj_id, failure_type=ft, severity=sev,
            observation="detected" if result.flag_matches[inj.inj_id] is not None else "missed",
        ))
        for ref_name, ref_layer in (("random_flag", "reference"), ("drift_only", "l1_embed")):
            if ref_name not in result.reference_outcomes:
                continue
            hit = inj.inj_id in result.reference_outcomes[ref_name].hits
            out.append(DetectionObservation(
                job_id=job_id, detector=ref_name, layer=ref_layer,
                inj_id=inj.inj_id, failure_type=ft, severity=sev,
                observation="detected" if hit else "missed",
            ))
    return out
