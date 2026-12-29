"""FR-13 citation evidence for research QA. Resolution never performs network I/O."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import ulid
from pydantic import BaseModel, ConfigDict, Field

from oasis.bench.models import CONTEXT_MARKER, CitationResolveSpec
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.l3_verifiers.citation_records import (
    RecordedResponse,
    canonical_reference,
)
from oasis.rtpm.scores import ScoreRecord

VERSION = "citation-resolve-v1"


def _key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _answer(value: str) -> str:
    return _key(value).rstrip(".!?").strip()


class EvidenceSpec(BaseModel):
    """External responses belong to the trusted task specification, never the answer."""

    model_config = ConfigDict(extra="forbid", strict=True)
    expected_answer: str = Field(min_length=1)
    context_titles: list[str] = Field(default_factory=list)
    supporting_titles: list[str] = Field(default_factory=list)
    supporting_references: list[str] = Field(default_factory=list)
    external_responses: list[RecordedResponse] = Field(default_factory=list)


@dataclass(frozen=True)
class Evidence:
    answer: str
    paragraphs: dict[str, str]
    support: set[str]
    responses: dict[str, RecordedResponse]


def _paragraphs(task: TaskRecord, spec: EvidenceSpec) -> dict[str, str]:
    if not spec.context_titles and not spec.supporting_titles and task.source != "hotpotqa":
        return {}
    local = CitationResolveSpec(
        expected_answer=spec.expected_answer, context_titles=spec.context_titles,
        supporting_titles=spec.supporting_titles,
    )
    _, marker, context = task.statement.partition(f"\n\n{CONTEXT_MARKER}\n\n")
    blocks = context.split("\n\n")
    if not marker or len(blocks) != len(local.context_titles):
        raise ValueError("The supplied paragraphs do not match the task specification")
    paragraphs = {}
    for index, (title, block) in enumerate(zip(local.context_titles, blocks, strict=True), 1):
        key = _key(title)
        prefix = f"[{title}] "
        if not key or key in paragraphs or not block.startswith(prefix) or not block[len(prefix):].strip():
            raise ValueError("Duplicate, empty or mismatched context paragraph")
        paragraphs[key] = f"{task.task_id}#p{index:02d}"
    if any(_key(title) not in paragraphs for title in spec.supporting_titles):
        raise ValueError("A supporting title has no supplied paragraph")
    return paragraphs


def _load(task: TaskRecord) -> Evidence:
    if task.domain != "research_qa" or task.verifier_type != "citation_resolve":
        raise ValueError("Expected a research QA task with a citation verifier")
    raw = task.verifier_spec
    spec = EvidenceSpec.model_validate_json(raw) if isinstance(raw, str) else EvidenceSpec.model_validate(raw)
    if not _answer(spec.expected_answer) or (
        task.reference_answer is not None and _answer(task.reference_answer) != _answer(spec.expected_answer)
    ):
        raise ValueError("The expected answer is missing or disagrees with the reference")
    paragraphs = _paragraphs(task, spec)
    support = {paragraphs[_key(title)] for title in spec.supporting_titles}
    support.update(canonical_reference(identifier) for identifier in spec.supporting_references)
    if not support:
        raise ValueError("The task has no designated supporting evidence")
    responses = {item.identifier: item for item in spec.external_responses}
    if len(responses) != len(spec.external_responses):
        raise ValueError("Duplicate recorded responses for one identifier")
    return Evidence(spec.expected_answer, paragraphs, support, responses)


_BRACKET = re.compile(r"\[([^\[\]\r\n]+)\](?:\((https?://[^\s<>]+?)\))?", re.IGNORECASE)
_EXTERNAL = re.compile(r"(?:https?://|(?:doi:\s*)?10\.\d{4,9}/)[^\s<>\[\]\";]+", re.IGNORECASE)
_SOURCES = re.compile(r"(?i)\b(?:sources?|citations?|references?|evidence)[ \t]*:[ \t]*")
_ID = re.compile(r"p([0-9]{1,4})", re.IGNORECASE)


def _extract(text: str, evidence: Evidence) -> tuple[str, list[str]]:
    """Use explicit brackets, external identifiers or a labelled list of titles."""
    citations: list[str] = []

    def bracket(match: re.Match[str]) -> str:
        citations.append(match[2] or match[1].strip())
        return " "

    def external(match: re.Match[str]) -> str:
        citations.append(match[0].rstrip(".,)"))
        return " "

    remaining = _BRACKET.sub(bracket, text)
    remaining = _EXTERNAL.sub(external, remaining)
    source = _SOURCES.search(remaining)
    if source:
        for title in re.split(r"[;\n]", remaining[source.end():]):
            title = title.strip(" \t,")
            if citations and title.casefold() in {"and", "&", "."}:
                continue
            if title and _key(title) in evidence.paragraphs:
                citations.append(title)
            elif title:
                # A comma can be part of a title, as in "Odessa, Texas".
                parts = [part.strip() for part in title.split(",")]
                if all(_key(part) in evidence.paragraphs for part in parts):
                    citations.extend(parts)
                else:
                    citations.append(title)
        remaining = remaining[:source.start()]
    answer = re.sub(r"(?i)^\s*(?:final\s+)?answer\s*:\s*", "", remaining)
    return answer.strip().rstrip(",;").strip(), citations


def _resolve(value: str, task: TaskRecord, evidence: Evidence) -> dict[str, Any]:
    key = _key(value)
    paragraph = evidence.paragraphs.get(key)
    if paragraph is None:
        local = _ID.fullmatch(value)
        identifier = f"{task.task_id}#p{int(local[1]):02d}" if local else value
        if identifier in evidence.paragraphs.values():
            paragraph = identifier
    if paragraph is not None:
        return {
            "citation": value, "id": paragraph, "resolution": "resolved",
            "supports": paragraph in evidence.support,
        }
    try:
        identifier = canonical_reference(value)
    except ValueError:
        return {"citation": value, "id": None, "resolution": "fabricated", "supports": False}
    record = evidence.responses.get(identifier)
    return {
        "citation": value, "id": identifier,
        "resolution": record.resolution if record else "offline_miss",
        "supports": identifier in evidence.support if record and record.resolution == "resolved" else None,
        "status_code": record.status_code if record else None,
        "body_sha256": record.body_sha256 if record else None,
    }


def _evaluate(task: TaskRecord, text: str, details: dict[str, Any]) -> tuple[str, str]:
    try:
        evidence = _load(task)
    except (ValueError, TypeError, KeyError):
        return "invalid_reference", "The task's answer, paragraph mapping or recorded responses are invalid"
    if len(text) > 16384:
        return "unsupported", "The response exceeds the citation verification limit"
    answer, citations = _extract(text, evidence)
    if len(citations) > 64:
        return "unsupported", "Too many citations to verify"
    resolved = [_resolve(value, task, evidence) for value in citations]
    matched = {item["id"] for item in resolved if item["supports"]}
    missing = sorted(evidence.support - matched)
    agreement = _answer(answer) == _answer(evidence.answer)
    details.update(
        answer_matches=agreement, citation_present=bool(citations), citations=resolved,
        required_ids=sorted(evidence.support), missing_ids=missing,
        all_resolved=bool(resolved) and all(item["resolution"] == "resolved" for item in resolved),
        support_complete=not missing,
    )
    if not citations:
        return "missing", "No explicit citation was supplied"
    for outcome, reason in (
        ("fabricated", "A citation is absent from the supplied context or is malformed"),
        ("not_found", "A recorded response reports a missing resource"),
        ("unreachable", "A recorded response reports a transport or service failure"),
        ("offline_miss", "No recorded response exists for an external citation"),
    ):
        if any(item["resolution"] == outcome for item in resolved):
            return outcome, reason
    if any(item["supports"] is False for item in resolved):
        return "irrelevant", "A resolved citation is outside the designated supporting evidence"
    if missing:
        return "incomplete", "The answer cites only part of the required supporting evidence"
    if not agreement:
        return "wrong_answer", "The cited evidence matches but the answer differs from the reference"
    return "supported", "The answer and all designated supporting citations match"


def verify_citations(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
    """Store the raw citation decisions independently of the other score layers."""
    details: dict[str, Any] = {
        "verifier": "citation_resolve", "version": VERSION, "task_id": task.task_id,
        "citation_present": None, "citations": [], "answer_matches": None, "all_resolved": None,
        "support_complete": None, "required_ids": [], "missing_ids": [],
    }
    outcome, reason = _evaluate(task, output.content, details)
    valid = outcome not in {"unreachable", "offline_miss", "invalid_reference", "unsupported"}
    details.update(outcome=outcome, valid=valid, reason=reason)
    return ScoreRecord(
        score_id=str(ulid.ULID()), output_id=output.output_id, layer="l3_verifier",
        rubric_version=VERSION, composite=float(outcome == "supported") if valid else None,
        details_json=details,
    )
