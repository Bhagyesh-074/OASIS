"""Independent reference scoring for synthetic tasks only."""

from __future__ import annotations


def reference_quality(answer: str | None, *, reference: str) -> float:
    """Apply support-triage-reference-v0 with case and whitespace normalization."""
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Missing reference answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Missing final answer")
    return float(answer.casefold().split() == reference.casefold().split())
