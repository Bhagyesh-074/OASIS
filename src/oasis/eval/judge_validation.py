"""Private sampling and public labeling forms for the r3 judge-validation study."""

from __future__ import annotations

import hashlib
import secrets
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import Field

from oasis.bench.manifest import compute_statement_sha256, task_entry
from oasis.bench.models import TaskRecord as BenchmarkTask
from oasis.bench.population import frozen_manifest
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.gateway.litellm_hooks import is_pinned_model
from oasis.rtpm.rubric_r3 import (
    DOMAINS,
    RUBRIC_SHA256,
    Band,
    FrozenModel,
    Grades,
    Stimulus,
    load_rubric,
)

FORM_VERSION: Final = "r3-blind-v1"


class Candidate(FrozenModel):
    """Private validation input. No candidate object is serialized into a label form."""

    output_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    stimulus: Stimulus
    judge: Grades
    judge_model: str = Field(min_length=1)
    rubric_sha256: str

    @classmethod
    def from_output(
        cls, task: TaskRecord, output: AgentOutputRecord, judge: Grades, judge_model: str,
    ) -> Candidate:
        if output.purpose != "productive" or task.split != "calibration" or not task.reference_answer:
            raise ValueError("Validation requires a productive calibration output and a reference")
        record = BenchmarkTask.model_validate(task.model_dump())
        if task_entry(record) not in frozen_manifest().tasks:
            raise ValueError("Task differs from the approved population")
        return cls(
            task_id=task.task_id, output_id=output.output_id, judge=judge, judge_model=judge_model,
            rubric_sha256=RUBRIC_SHA256,
            stimulus=Stimulus(domain=record.domain, task=record.statement, reference=task.reference_answer,
                              answer=output.content),
        )


class LabelForm(FrozenModel):
    """Allowlisted fields only. Case IDs have no semantic relationship to the output."""

    form_version: Literal["r3-blind-v1"] = FORM_VERSION
    rubric_version: Literal["r3"] = "r3"
    case_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    stimulus: Stimulus
    grades: Grades | None = None
    note: str = ""


@dataclass(frozen=True)
class Sample:
    """Keep the private crosswalk and the two packets in separate storage."""

    crosswalk: dict[str, Candidate]
    packet_a: tuple[LabelForm, ...]
    packet_b: tuple[LabelForm, ...]


def _rank(seed: int, output_id: str) -> bytes:
    return hashlib.sha256(f"r3:{seed}:{output_id}".encode()).digest()


def draw_sample(
    candidates: Sequence[Candidate], *, development_ids: set[str], development_stimuli: Sequence[Stimulus],
) -> Sample:
    """Draw one complete batch without replacement or borrowing from another stratum."""
    rubric = load_rubric()
    study = rubric.sampling
    calibration = {entry.task_id: entry for entry in frozen_manifest().tasks if entry.split == "calibration"}
    dev_content = {item.model_dump_json() for item in development_stimuli}
    seen: set[str] = set()
    seen_content: set[str] = set()
    strata: dict[tuple[str, Band], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        if candidate.rubric_sha256 != RUBRIC_SHA256 or not candidate.judge_model.strip():
            raise ValueError("The candidate lacks the frozen rubric hash or judge identity")
        entry = calibration.get(candidate.task_id)
        stimulus = candidate.stimulus
        if (
            entry is None or entry.domain != stimulus.domain
            or compute_statement_sha256(stimulus.task) != entry.statement_sha256
        ):
            raise ValueError("Only approved calibration tasks may enter validation")
        if candidate.output_id in development_ids or stimulus.model_dump_json() in dev_content:
            raise ValueError("Development and validation examples must be disjoint")
        if candidate.output_id in seen or stimulus.model_dump_json() in seen_content:
            raise ValueError("Duplicate validation output")
        seen.add(candidate.output_id)
        seen_content.add(stimulus.model_dump_json())
        strata[(stimulus.domain, candidate.judge.band)].append(candidate)
    models = {candidate.judge_model for candidate in candidates}
    if len(models) != 1 or not is_pinned_model(next(iter(models))):
        raise ValueError("Validation must use a single pinned judge")
    selected: list[Candidate] = []
    for domain in DOMAINS:
        for band in study.bands:
            group = strata[(domain, band)]
            if len(group) < study.per_domain_per_stratum:
                raise ValueError(f"Insufficient validation outputs in {domain}/{band}")
            selected.extend(sorted(
                group, key=lambda item: (_rank(study.seed, item.output_id), item.output_id),
            )[:study.per_domain_per_stratum])
    crosswalk = {secrets.token_hex(16): item for item in selected}
    if len(crosswalk) != 150:
        raise ValueError("Blinded case IDs must be unique")
    forms = [LabelForm(case_id=case_id, stimulus=item.stimulus) for case_id, item in crosswalk.items()]
    rng = secrets.SystemRandom()
    return Sample(crosswalk, tuple(rng.sample(forms, len(forms))), tuple(rng.sample(forms, len(forms))))
