"""Blinded adjudication and preregistered agreement calculations for r3."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from oasis.db.models import JudgeValidationRecord
from oasis.eval.judge_validation import LabelForm, Sample
from oasis.rtpm.rubric_r3 import DOMAINS, Grades, load_rubric

Gate = Literal["supported", "qualified", "descriptive_only"]


@dataclass(frozen=True)
class Agreement:
    count: int
    raw: float
    kappa: float | None


def agreement(pairs: Sequence[tuple[int, int]]) -> Agreement:
    """Unweighted Cohen's kappa on the three ordinal categories."""
    if not pairs or any(a not in (0, 1, 2) or b not in (0, 1, 2) for a, b in pairs):
        raise ValueError("Expected paired category labels from 0 through 2")
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    n = len(pairs)
    matches = sum(a == b for a, b in pairs)
    chance = sum(left[i] * right[i] for i in range(3))
    kappa = None if chance == n * n else (n * matches - chance) / (n * n - chance)
    return Agreement(n, matches / n, kappa)


def interpretation(kappa: float | None) -> Gate:
    limits = load_rubric().agreement
    if kappa is None or kappa < limits.qualified_at:
        return "descriptive_only"
    if kappa < limits.supported_at:
        return "qualified"
    return "supported"


def _submitted(packet: Sequence[LabelForm], labels: Sequence[LabelForm]) -> dict[str, Grades]:
    expected = {form.case_id: form for form in packet}
    grades: dict[str, Grades] = {}
    for form in labels:
        original = expected.get(form.case_id)
        if original is None or original.stimulus != form.stimulus or form.case_id in grades:
            raise ValueError("A blinded case was changed, duplicated or added")
        if form.grades is None:
            raise ValueError("An independent label is missing")
        grades[form.case_id] = form.grades
    if grades.keys() != expected.keys():
        raise ValueError("An independent packet is incomplete")
    return grades


def reviewer_packet(
    sample: Sample, human_a: Sequence[LabelForm], human_b: Sequence[LabelForm],
) -> tuple[LabelForm, ...]:
    """The reviewer receives only the original stimuli for disagreements on any dimension."""
    a = _submitted(sample.packet_a, human_a)
    b = _submitted(sample.packet_b, human_b)
    return tuple(form for form in sample.packet_a if a[form.case_id] != b[form.case_id])


@dataclass(frozen=True)
class Disagreement:
    case_id: str
    domain: str
    human_a: Grades
    human_b: Grades
    judge: Grades
    adjudicated: Grades


@dataclass(frozen=True)
class DomainReport:
    human_human: Agreement
    judge_a: Agreement
    judge_b: Agreement
    gate: Gate
    examples: tuple[Disagreement, ...]


@dataclass(frozen=True)
class ValidationReport:
    human_human: Agreement
    domains: dict[str, DomainReport]
    records: tuple[JudgeValidationRecord, ...]
    adjudicated: dict[str, Grades]

    @property
    def gate(self) -> Gate:
        values = [self.human_human.kappa]
        for domain in self.domains.values():
            values.extend([domain.human_human.kappa, domain.judge_a.kappa, domain.judge_b.kappa])
        return _gate(values)


def _gate(values: list[float | None]) -> Gate:
    if any(value is None for value in values):
        return "descriptive_only"
    return interpretation(min(value for value in values if value is not None))


def evaluate(
    sample: Sample, human_a: Sequence[LabelForm], human_b: Sequence[LabelForm], review: Sequence[LabelForm],
) -> ValidationReport:
    """Keep both original ratings for agreement. Adjudication never changes the gate."""
    rubric = load_rubric()
    a = _submitted(sample.packet_a, human_a)
    b = _submitted(sample.packet_b, human_b)
    if a.keys() != sample.crosswalk.keys() or b.keys() != a.keys() or len(a) != 150:
        raise ValueError("The validation crosswalk must cover the entire frozen sample")
    for form in (*sample.packet_a, *sample.packet_b):
        if form.stimulus != sample.crosswalk[form.case_id].stimulus:
            raise ValueError("The packet differs from the private crosswalk")
    disputed = [form for form in sample.packet_a if a[form.case_id] != b[form.case_id]]
    review_grades = _submitted(disputed, review)
    adjudicated = {**a, **review_grades}
    records: list[JudgeValidationRecord] = []
    reports: dict[str, DomainReport] = {}
    for domain in DOMAINS:
        ids = sorted(key for key, item in sample.crosswalk.items() if item.stimulus.domain == domain)
        if len(ids) != 30 or Counter(sample.crosswalk[key].judge.band for key in ids) != {
            band: rubric.sampling.per_domain_per_stratum for band in rubric.sampling.bands
        }:
            raise ValueError("The sample does not match the frozen domain and score strata")
        hh = agreement([(a[key].category, b[key].category) for key in ids])
        ja = agreement([(sample.crosswalk[key].judge.category, a[key].category) for key in ids])
        jb = agreement([(sample.crosswalk[key].judge.category, b[key].category) for key in ids])
        values = [hh.kappa, ja.kappa, jb.kappa]
        gate = _gate(values)
        examples = []
        for key in ids:
            item = sample.crosswalk[key]
            if not (a[key] == b[key] == item.judge):
                examples.append(Disagreement(key, domain, a[key], b[key], item.judge, adjudicated[key]))
            records.append(JudgeValidationRecord(
                output_id=item.output_id, domain=domain, label_type="ordinal",
                human_a_id=rubric.roles.human_a, human_b_id=rubric.roles.human_b,
                human_a=float(a[key].category), human_b=float(b[key].category),
                judge_score=float(item.judge.category), judge_model=item.judge_model,
                rubric_version=rubric.rubric_version,
                labels_json={"human_a": a[key].category, "human_b": b[key].category, "judge": item.judge.category},
            ))
        reports[domain] = DomainReport(hh, ja, jb, gate, tuple(examples))
    return ValidationReport(agreement([(a[key].category, b[key].category) for key in a]), reports,
                            tuple(records), adjudicated)
