"""Typed L3 evidence shared by domain verifiers and the monitoring boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from typing import Final, Literal

import ulid
from pydantic import BaseModel, ConfigDict, Field, model_validator

from oasis.db.models import ScoreRecord as StoredScore
from oasis.db.models import TaskRecord
from oasis.rtpm.scores import ScoreRecord

NUMERIC_VERSION: Final = "numeric-consistency-v1"
CITATION_VERSION: Final = "citation-resolve-v1"
CODE_VERSION: Final = "pytest-verifier-v1"


class Evidence(BaseModel):
    """Keep the verifier's raw result in the existing L3 details column."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)
    applicable: Literal[True] = True
    task_id: str
    verifier: str
    version: str | None
    outcome: str
    reason: str
    valid: bool

    @model_validator(mode="after")
    def check_metadata(self) -> Evidence:
        if not all(value.strip() for value in (self.task_id, self.verifier, self.outcome, self.reason)):
            raise ValueError("L3 evidence requires a task, verifier, outcome and reason")
        if self.version is not None and not self.version.strip():
            raise ValueError("Blank verifier version")
        if self.valid != (self.grade is not None):
            raise ValueError("L3 validity disagrees with the raw outcome")
        return self

    @property
    def grade(self) -> float | None:
        return None

    def record(self, output_id: str) -> ScoreRecord:
        return ScoreRecord(
            score_id=str(ulid.ULID()), output_id=output_id, layer="l3_verifier",
            composite=self.grade, rubric_version=self.version, details_json=self.model_dump(),
        )


class Equation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    expression: str
    claimed: str
    computed: str
    consistent: bool


class NumericEvidence(Evidence):
    verifier: Literal["numeric_consistency"] = "numeric_consistency"
    version: Literal["numeric-consistency-v1"] = NUMERIC_VERSION
    outcome: Literal["correct", "wrong", "malformed", "ambiguous", "unsupported", "abstained", "invalid_reference"]
    expected_value: str | None
    tolerance: str | None
    expected_unit: str | None
    extracted_value: str | None
    answer_unit: str | None
    absolute_error: str | None
    matches_expected: bool | None
    arithmetic_consistent: bool | None
    final_matches_calculation: bool | None
    equations: list[Equation]

    @property
    def grade(self) -> float | None:
        if self.outcome not in ("correct", "wrong"):
            return None
        if not all((self.expected_value, self.tolerance, self.extracted_value, self.absolute_error)):
            raise ValueError("Missing numeric evidence")
        if self.matches_expected is None:
            raise ValueError("Missing target comparison")
        assert self.expected_value and self.extracted_value and self.tolerance and self.absolute_error
        try:
            tolerance = Fraction(self.tolerance)
            answer = Fraction(self.extracted_value)
            error = abs(Fraction(self.expected_value) - answer)
            if tolerance < 0 or Fraction(self.absolute_error) != error or self.matches_expected != (error <= tolerance):
                raise ValueError("Numeric comparison contradicts its values")
            for item in self.equations:
                delta = abs(Fraction(item.claimed) - Fraction(item.computed))
                if item.consistent != (delta <= tolerance):
                    raise ValueError("Equation result contradicts its values")
            if self.equations and self.final_matches_calculation != (
                abs(Fraction(self.equations[-1].claimed) - answer) <= tolerance
            ):
                raise ValueError("Final comparison contradicts the last calculation")
        except ZeroDivisionError as exc:
            raise ValueError("Invalid evidence fraction") from exc
        if self.equations:
            if self.arithmetic_consistent != all(item.consistent for item in self.equations):
                raise ValueError("Arithmetic result disagrees with the recorded equations")
            if self.final_matches_calculation is None:
                raise ValueError("Missing calculation comparison")
        elif self.arithmetic_consistent is not None or self.final_matches_calculation is not None:
            raise ValueError("Calculation results require equations")
        correct = self.matches_expected and self.arithmetic_consistent is not False and self.final_matches_calculation is not False
        if correct != (self.outcome == "correct"):
            raise ValueError("Numeric outcome contradicts the comparisons")
        return float(correct)


class Citation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    citation: str
    id: str | None
    resolution: Literal["resolved", "fabricated", "not_found", "unreachable", "offline_miss"]
    supports: bool | None
    status_code: int | None = None
    body_sha256: str | None = None


CitationOutcome = Literal[
    "supported", "missing", "fabricated", "not_found", "unreachable", "offline_miss",
    "irrelevant", "incomplete", "wrong_answer", "invalid_reference", "unsupported",
]


class CitationEvidence(Evidence):
    verifier: Literal["citation_resolve"] = "citation_resolve"
    version: Literal["citation-resolve-v1"] = CITATION_VERSION
    outcome: CitationOutcome
    citation_present: bool | None
    citations: list[Citation]
    answer_matches: bool | None
    all_resolved: bool | None
    support_complete: bool | None
    required_ids: list[str]
    missing_ids: list[str]

    @property
    def grade(self) -> float | None:
        if self.outcome in ("invalid_reference", "unsupported"):
            return None
        if not self.required_ids or self.answer_matches is None or self.citation_present != bool(self.citations):
            raise ValueError("Incomplete citation evidence")
        resolved = bool(self.citations) and all(c.resolution == "resolved" for c in self.citations)
        matched = {c.id for c in self.citations if c.supports}
        missing = set(self.required_ids) - matched
        if self.all_resolved != resolved or set(self.missing_ids) != missing or self.support_complete != (not missing):
            raise ValueError("Citation coverage disagrees with its records")
        for citation in self.citations:
            if citation.resolution == "resolved":
                if citation.id is None or citation.supports != (citation.id in self.required_ids):
                    raise ValueError("Citation support contradicts the designated evidence")
            elif citation.supports:
                raise ValueError("Unresolved citations cannot support an answer")
        if self.outcome in ("unreachable", "offline_miss"):
            if not any(c.resolution == self.outcome for c in self.citations):
                raise ValueError("Missing unavailable citation")
            return None
        if self.outcome not in ("fabricated", "not_found") and any(
            c.resolution in ("unreachable", "offline_miss") for c in self.citations
        ):
            raise ValueError("An unavailable citation cannot receive a numeric grade")
        supported = resolved and not missing and self.answer_matches and all(c.supports for c in self.citations)
        if supported != (self.outcome == "supported"):
            raise ValueError("Citation outcome contradicts its records")
        return float(supported)


class CodeEvidence(Evidence):
    verifier: Literal["pytest"] = "pytest"
    version: Literal["pytest-verifier-v1"] = CODE_VERSION
    outcome: Literal["passed", "failed", "timeout", "output_limit", "infrastructure_error", "invalid_input"]
    source: str
    request_sha256: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    image_id: str | None
    wall_seconds: int = Field(gt=0)
    memory_bytes: int = Field(gt=0)
    output_limit_bytes: int = Field(gt=0)
    output_bytes: int = Field(ge=0)

    @property
    def grade(self) -> float | None:
        if self.outcome not in ("passed", "failed"):
            return None
        if not self.image_id or not self.request_sha256 or self.output_bytes > self.output_limit_bytes:
            raise ValueError("Missing sandbox identity, request hash or bounded output")
        return float(self.outcome == "passed")


class UnavailableEvidence(Evidence):
    outcome: Literal["unavailable"] = "unavailable"
    valid: Literal[False] = False
    version: None = None


class ExtensionEvidence(Evidence):
    """Preserve registered custom verifiers with a supplied grade and raw metadata."""

    model_config = ConfigDict(strict=True, extra="allow", frozen=True)
    outcome: Literal["graded", "abstained"]
    raw_grade: float | None = Field(ge=0, le=1)

    @property
    def grade(self) -> float | None:
        if (self.outcome == "graded") != (self.raw_grade is not None):
            raise ValueError("Custom outcome disagrees with the supplied grade")
        return self.raw_grade


BUILTINS: dict[str, type[Evidence]] = {
    "numeric_consistency": NumericEvidence,
    "citation_resolve": CitationEvidence,
    "pytest": CodeEvidence,
}


def validate_l3(row: ScoreRecord | StoredScore, task: TaskRecord | None = None) -> Evidence:
    """Reconstruct the typed evidence at the scoring boundary, including after readback."""
    details = row.details_json
    if row.layer != "l3_verifier" or not isinstance(details, dict):
        raise ValueError("Expected an L3 evidence record")
    if any(getattr(row, key) is not None for key in ("relevance", "adherence", "factuality", "completeness", "efficiency")):
        raise ValueError("L3 evidence cannot supply L1 or L2 grades")
    if not {"applicable", "task_id", "verifier", "version", "outcome", "reason", "valid"} <= details.keys():
        raise ValueError("Incomplete L3 metadata")
    if not isinstance(details.get("verifier"), str):
        raise TypeError("Missing verifier identity")
    model = BUILTINS.get(details["verifier"], ExtensionEvidence)
    if details.get("outcome") == "unavailable":
        model = UnavailableEvidence
    evidence = model.model_validate(details)
    if task is not None and (evidence.task_id != task.task_id or evidence.verifier != task.verifier_type):
        raise ValueError("L3 evidence does not match the declared task verifier")
    if isinstance(evidence, CodeEvidence) and task is not None and evidence.source != task.source:
        raise ValueError("L3 evidence does not match the declared dataset")
    if row.rubric_version != evidence.version or row.composite != evidence.grade:
        raise ValueError("L3 version or grade disagrees with its evidence")
    return evidence


def prepare_l3(row: ScoreRecord, task: TaskRecord, output_id: str) -> ScoreRecord:
    """Adapt legacy injected verifiers only at the live boundary."""
    if row.output_id != output_id or row.layer != "l3_verifier":
        raise ValueError("Wrong L3 output or layer")
    if task.verifier_type not in BUILTINS and row.details_json:
        details = dict(row.details_json)
        details.setdefault("verifier", task.verifier_type)
        details.setdefault("task_id", task.task_id)
        details.setdefault("version", row.rubric_version)
        details.setdefault("outcome", "graded" if row.composite is not None else "abstained")
        details.setdefault("reason", "The registered verifier returned this result.")
        details.setdefault("valid", row.composite is not None)
        details.setdefault("raw_grade", row.composite)
        row = replace(row, details_json=ExtensionEvidence.model_validate(details).model_dump())
    validate_l3(row, task)
    json.dumps(row.details_json, allow_nan=False)
    return row
