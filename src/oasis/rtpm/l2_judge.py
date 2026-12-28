"""Provisional support-triage rubric for offline tests (FR-12)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from oasis.rtpm.scores import ScoreRecord

RUBRIC_VERSION = "support-triage-v0"
DIMENSIONS = ("factuality", "adherence", "completeness")
GRADES = frozenset(Decimal(i) / 10 for i in range(11))


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"Duplicate judge field {name}")
        fields[name] = value
    return fields


@dataclass(frozen=True)
class JudgeGrades:
    factuality: float
    adherence: float
    completeness: float

    def __post_init__(self) -> None:
        for name in DIMENSIONS:
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1 or Decimal(str(value)) not in GRADES:
                raise ValueError(f"Invalid {name} grade for {RUBRIC_VERSION}")

    @property
    def composite(self) -> float:
        return (self.factuality + self.adherence + self.completeness) / 3

    def record(self, *, score_id: str, output_id: str, model: str, cost_usd: float) -> ScoreRecord:
        return ScoreRecord(
            score_id=score_id, output_id=output_id, layer="l2_judge",
            factuality=self.factuality, adherence=self.adherence, completeness=self.completeness,
            composite=self.composite, rubric_version=RUBRIC_VERSION, scorer_model=model, cost_usd=cost_usd,
        )


def parse_judgment(response: str | None) -> JudgeGrades:
    """Read one complete response. Check exact decimal grades before float conversion."""
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Missing judge response")
    try:
        fields = json.loads(response, object_pairs_hook=_unique_fields, parse_float=Decimal, parse_int=Decimal)
    except (json.JSONDecodeError, InvalidOperation, RecursionError) as exc:
        raise ValueError("Malformed judge response") from exc
    if not isinstance(fields, dict) or fields.keys() != set(DIMENSIONS):
        raise ValueError("Expected exactly factuality, adherence and completeness")
    for name in DIMENSIONS:
        value = fields[name]
        if not isinstance(value, Decimal) or not value.is_finite() or value not in GRADES:
            raise ValueError(f"Invalid {name} grade for {RUBRIC_VERSION}")
    return JudgeGrades(float(fields["factuality"]), float(fields["adherence"]), float(fields["completeness"]))
