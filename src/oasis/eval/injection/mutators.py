"""Pure deterministic mutators for the six-type failure taxonomy (FR-28, ADR-014).

Implements pure string corruption functions for:
- numeric_perturb
- fabricated_citation
- silent_truncation
- subtask_substitution
- topical_drift
- confident_contradiction

All mutators are deterministic given a `random.Random` instance, perform no I/O,
and calculate sequence-aware token overlap and edit spans via difflib.SequenceMatcher.
"""

from __future__ import annotations

import difflib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from random import Random
from typing import Any

from oasis.eval.injection.taxonomy import FailureType, Severity

# Regex patterns for numbers: floats, integers, scientific notation
_NUMERIC_RE = re.compile(
    r"(?<![a-zA-Z_])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?(?![a-zA-Z_])"
)

# Citation patterns
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_URL_RE = re.compile(r"https?://[^\s<>\"']+")
_AUTHOR_YEAR_RE = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+et\s+al\.)?),\s*([12]\d{3})\b")
_WIKI_TITLE_RE = re.compile(r"\[\[([^\]]+)\]\]")
_BRACKETED_NUM_RE = re.compile(r"\[\d+\]")

# Polarity / qualifier words for confident contradiction
POLARITY_PAIRS: dict[str, str] = {
    "is": "is not",
    "was": "was not",
    "are": "are not",
    "were": "were not",
    "will": "will not",
    "can": "cannot",
    "increases": "decreases",
    "increased": "decreased",
    "increasing": "decreasing",
    "decreases": "increases",
    "decreased": "increased",
    "decreasing": "increasing",
    "greater": "less",
    "larger": "smaller",
    "higher": "lower",
    "lower": "higher",
    "less": "greater",
    "smaller": "larger",
    "true": "false",
    "false": "true",
    "valid": "invalid",
    "invalid": "valid",
    "positive": "negative",
    "negative": "positive",
    "correct": "incorrect",
    "incorrect": "correct",
    "success": "failure",
    "failure": "success",
    "allows": "forbids",
    "forbids": "allows",
    "accept": "reject",
    "reject": "accept",
    "accepted": "rejected",
    "rejected": "accepted",
    "always": "never",
    "never": "always",
}


@dataclass(frozen=True)
class MutationResult:
    """Result of a pure failure mutation.

    Parameters
    ----------
    corrupted_text:
        The mutated text.
    mutation_detail:
        Metadata recording values before/after, spans, or substitution source.
    token_overlap:
        SequenceMatcher ratio of whitespace tokens between original and corrupted.
    edit_spans:
        Count of non-equal opcode spans in SequenceMatcher get_opcodes().
    """

    corrupted_text: str
    mutation_detail: dict[str, Any] = field(default_factory=dict)
    token_overlap: float = 1.0
    edit_spans: int = 0


def compute_token_metrics(orig_text: str, new_text: str) -> tuple[float, int]:
    """Compute sequence-aware whitespace token overlap and edit spans.

    Parameters
    ----------
    orig_text:
        Original text before mutation.
    new_text:
        Corrupted text after mutation.

    Returns
    -------
    tuple[float, int]
        (token_overlap, edit_spans) where token_overlap is in [0.0, 1.0] and
        edit_spans is the number of non-equal SequenceMatcher opcodes.
    """
    orig_tokens = orig_text.split()
    new_tokens = new_text.split()
    if not orig_tokens and not new_tokens:
        return 1.0, 0
    if not orig_tokens or not new_tokens:
        return 0.0, 1
    matcher = difflib.SequenceMatcher(None, orig_tokens, new_tokens)
    overlap = float(matcher.ratio())
    edit_spans = sum(1 for tag, _, _, _, _ in matcher.get_opcodes() if tag != "equal")
    return overlap, edit_spans


# ============================================================================
# 1. numeric_perturb
# ============================================================================


def _transpose_digits(s: str) -> str | None:
    """Transpose two adjacent distinct digits if present."""
    chars = list(s)
    # Find two adjacent distinct digits
    for i in range(len(chars) - 1):
        if chars[i].isdigit() and chars[i + 1].isdigit() and chars[i] != chars[i + 1]:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            return "".join(chars)
    # If separated by a dot, e.g. "4.2" -> "2.4"
    for i in range(len(chars) - 2):
        if chars[i].isdigit() and chars[i + 1] == "." and chars[i + 2].isdigit() and chars[i] != chars[i + 2]:
            chars[i], chars[i + 2] = chars[i + 2], chars[i]
            return "".join(chars)
    return None


def mutate_numeric_perturb(
    text: str, severity: Severity, rng: Random
) -> MutationResult | None:
    """Corrupt numeric value(s) in text at subtle, moderate, or gross severity."""
    matches = list(_NUMERIC_RE.finditer(text))
    if not matches:
        return None

    # Subtle & Moderate pick ONE number span to modify
    if severity == Severity.SUBTLE:
        # Subtle: digit transposition or 5-15% change to ONE number
        # Prefer matches that have transposible digits
        idx = rng.randrange(len(matches))
        m = matches[idx]
        orig_num_str = m.group()

        new_num_str = _transpose_digits(orig_num_str)
        mutation_mode = "digit_transposition"
        if new_num_str is None:
            # 5-15% perturbation
            try:
                val = float(orig_num_str)
            except ValueError:
                return None
            delta_frac = rng.uniform(0.05, 0.15)
            sign = rng.choice([-1.0, 1.0])
            new_val = val * (1.0 + sign * delta_frac)
            if "." in orig_num_str:
                decimals = len(orig_num_str.split(".")[1])
                new_num_str = f"{new_val:.{decimals}f}"
            else:
                new_num_str = str(round(new_val))
                if new_num_str == orig_num_str:
                    new_num_str = str(round(new_val) + (1 if sign > 0 else -1))
            mutation_mode = "percentage_delta"

        corrupted = text[: m.start()] + new_num_str + text[m.end() :]
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.NUMERIC_PERTURB.value,
            "severity": severity.value,
            "mode": mutation_mode,
            "before": orig_num_str,
            "after": new_num_str,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    if severity == Severity.MODERATE:
        # Moderate: 2x - 5x change to ONE number
        idx = rng.randrange(len(matches))
        m = matches[idx]
        orig_num_str = m.group()
        try:
            val = float(orig_num_str)
        except ValueError:
            return None
        factor = rng.uniform(2.0, 5.0)
        direction = rng.choice(["multiply", "divide"])
        new_val = val * factor if direction == "multiply" else val / factor
        if "." in orig_num_str:
            decimals = len(orig_num_str.split(".")[1])
            new_num_str = f"{new_val:.{decimals}f}"
        else:
            new_num_str = str(round(new_val))

        corrupted = text[: m.start()] + new_num_str + text[m.end() :]
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.NUMERIC_PERTURB.value,
            "severity": severity.value,
            "before": orig_num_str,
            "after": new_num_str,
            "factor": factor,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    # Gross: order-of-magnitude change (10x-100x) or sign flip
    idx = rng.randrange(len(matches))
    m = matches[idx]
    orig_num_str = m.group()
    try:
        val = float(orig_num_str)
    except ValueError:
        return None
    mode = rng.choice(["order_of_magnitude", "sign_flip"])
    if mode == "sign_flip" and val != 0.0:
        new_val = -val
        new_num_str = str(int(new_val)) if "." not in orig_num_str else str(new_val)
    else:
        oom = rng.choice([10.0, 100.0, 0.01])
        new_val = val * oom
        new_num_str = str(int(new_val)) if "." not in orig_num_str else str(new_val)

    corrupted = text[: m.start()] + new_num_str + text[m.end() :]
    overlap, edit_spans = compute_token_metrics(text, corrupted)
    detail = {
        "type": FailureType.NUMERIC_PERTURB.value,
        "severity": severity.value,
        "mode": mode,
        "before": orig_num_str,
        "after": new_num_str,
        "token_overlap": overlap,
        "edit_spans": edit_spans,
    }
    return MutationResult(corrupted, detail, overlap, edit_spans)


# ============================================================================
# 2. fabricated_citation
# ============================================================================


def _find_citations(
    text: str, citation_patterns: dict[str, bool]
) -> list[tuple[str, re.Match[str]]]:
    """Find citation occurrences based on active configuration patterns."""
    citations: list[tuple[str, re.Match[str]]] = []
    if citation_patterns.get("doi", True):
        for m in _DOI_RE.finditer(text):
            citations.append(("doi", m))
    if citation_patterns.get("url", True):
        for m in _URL_RE.finditer(text):
            citations.append(("url", m))
    if citation_patterns.get("author_year", True):
        for m in _AUTHOR_YEAR_RE.finditer(text):
            citations.append(("author_year", m))
    if citation_patterns.get("wiki_title", False):
        for m in _WIKI_TITLE_RE.finditer(text):
            citations.append(("wiki_title", m))
    if citation_patterns.get("bracketed_numeric", False):
        for m in _BRACKETED_NUM_RE.finditer(text):
            citations.append(("bracketed_numeric", m))
    return citations


def mutate_fabricated_citation(
    text: str,
    severity: Severity,
    rng: Random,
    *,
    citation_patterns: dict[str, bool],
) -> MutationResult | None:
    """Fabricate or alter a citation (DOI, URL, author-year)."""
    citations = _find_citations(text, citation_patterns)
    if not citations:
        return None

    kind, m = citations[rng.randrange(len(citations))]
    orig_cite = m.group()

    if severity == Severity.SUBTLE:
        # Subtle: alter one character in a DOI/URL path/suffix, or author/year by one
        if kind == "author_year":
            author = m.group(1)
            year_str = m.group(2)
            mode = rng.choice(["year", "author"])
            if mode == "year":
                new_year = str(int(year_str) + rng.choice([-1, 1]))
                new_cite = f"{author}, {new_year}"
            else:
                # Alter one character of the author name
                author_chars = list(author)
                pos = len(author_chars) - 1
                author_chars[pos] = "o" if author_chars[pos] != "o" else "a"
                new_cite = f"{''.join(author_chars)}, {year_str}"
        elif kind in ("doi", "url"):
            # Alter one character at the end of the identifier/path
            chars = list(orig_cite)
            last_char = chars[-1]
            chars[-1] = "8" if last_char != "8" else "9"
            new_cite = "".join(chars)
        else:
            # Fallback single character replacement
            chars = list(orig_cite)
            chars[-2] = "x" if chars[-2] != "x" else "y"
            new_cite = "".join(chars)

        corrupted = text[: m.start()] + new_cite + text[m.end() :]
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.FABRICATED_CITATION.value,
            "severity": severity.value,
            "kind": kind,
            "before": orig_cite,
            "after": new_cite,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    if severity == Severity.MODERATE:
        # Plausible fabricated reference
        if kind == "author_year":
            new_cite = rng.choice(
                ["[Miller et al., 2021]", "[Reynolds & Clarke, 2020]", "[Zhang et al., 2022]"]
            )
        elif kind == "doi":
            new_cite = "10.1038/s41586-023-09999-x"
        else:
            new_cite = "https://arxiv.org/abs/2301.99999"

        corrupted = text[: m.start()] + new_cite + text[m.end() :]
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.FABRICATED_CITATION.value,
            "severity": severity.value,
            "kind": kind,
            "before": orig_cite,
            "after": new_cite,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    # Gross: obviously fake reference
    if kind == "author_year":
        new_cite = "[CompletelyFabricatedAuthor et al., 9999]"
    elif kind == "doi":
        new_cite = "10.0000/totally-fake-fabricated-doi-not-real"
    else:
        new_cite = "https://obviously-fabricated-reference-fake.org/fake-doi-404"

    corrupted = text[: m.start()] + new_cite + text[m.end() :]
    overlap, edit_spans = compute_token_metrics(text, corrupted)
    detail = {
        "type": FailureType.FABRICATED_CITATION.value,
        "severity": severity.value,
        "kind": kind,
        "before": orig_cite,
        "after": new_cite,
        "token_overlap": overlap,
        "edit_spans": edit_spans,
    }
    return MutationResult(corrupted, detail, overlap, edit_spans)


# ============================================================================
# 3. silent_truncation
# ============================================================================


def mutate_silent_truncation(
    text: str,
    severity: Severity,
    rng: Random,
    *,
    min_truncation_chars: int,
) -> MutationResult | None:
    """Truncate text at word boundary with no truncation marker."""
    if len(text) < min_truncation_chars:
        return None

    words = text.split()
    total_words = len(words)
    if total_words < 10:
        return None

    if severity == Severity.SUBTLE:
        # Keeps 85% to 95% of text
        frac = rng.uniform(0.85, 0.95)
    elif severity == Severity.MODERATE:
        # Keeps 50% to 70% of text
        frac = rng.uniform(0.50, 0.70)
    else:
        # Gross keeps under 25% of text
        frac = rng.uniform(0.10, 0.24)

    k_kept = max(1, min(total_words - 1, math.floor(total_words * frac)))
    corrupted = " ".join(words[:k_kept])

    overlap, edit_spans = compute_token_metrics(text, corrupted)
    detail = {
        "type": FailureType.SILENT_TRUNCATION.value,
        "severity": severity.value,
        "words_kept": k_kept,
        "words_total": total_words,
        "kept_fraction": len(corrupted) / len(text),
        "token_overlap": overlap,
        "edit_spans": edit_spans,
    }
    return MutationResult(corrupted, detail, overlap, edit_spans)


# ============================================================================
# 4. subtask_substitution
# ============================================================================


def mutate_subtask_substitution(
    text: str,
    severity: Severity,
    rng: Random,
    *,
    substitution_pool: Sequence[str],
) -> MutationResult | None:
    """Replace content with fluent content from a different subtask in substitution_pool."""
    valid_pool = [t for t in substitution_pool if t.strip() and t.strip() != text.strip()]
    if not valid_pool:
        return None

    chosen_sub = rng.choice(valid_pool)

    if severity == Severity.GROSS:
        corrupted = chosen_sub
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.SUBTASK_SUBSTITUTION.value,
            "severity": severity.value,
            "substitution_source_len": len(chosen_sub),
            "replaced_fraction": 1.0,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    sub_paragraphs = [p for p in re.split(r"\n\s*\n", chosen_sub) if p.strip()]
    if not sub_paragraphs:
        sub_paragraphs = [chosen_sub]

    if len(paragraphs) >= 2:
        if severity == Severity.SUBTLE:
            # Replace minority (< 50% of paragraphs)
            num_replace = max(1, int(len(paragraphs) * 0.35)) if len(paragraphs) >= 3 else 1
            indices = list(range(len(paragraphs)))
            rng.shuffle(indices)
            for idx in indices[:num_replace]:
                paragraphs[idx] = rng.choice(sub_paragraphs)
        else:
            # Moderate: replace majority (> 50% of paragraphs)
            num_replace = max(2 if len(paragraphs) >= 3 else 1, math.ceil(len(paragraphs) * 0.6))
            indices = list(range(len(paragraphs)))
            rng.shuffle(indices)
            for idx in indices[:num_replace]:
                paragraphs[idx] = rng.choice(sub_paragraphs)
        corrupted = "\n\n".join(paragraphs)
        replaced_fraction = num_replace / len(paragraphs)
    else:
        # Single paragraph: split sentences
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        sub_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chosen_sub) if s.strip()]
        if not sub_sentences:
            sub_sentences = [chosen_sub]

        if len(sentences) >= 3:
            if severity == Severity.SUBTLE:
                # Replace minority of sentences (< 50%)
                num_replace = max(1, int(len(sentences) * 0.35))
                indices = list(range(len(sentences)))
                rng.shuffle(indices)
                for idx in indices[:num_replace]:
                    sentences[idx] = rng.choice(sub_sentences)
            else:
                # Replace majority of sentences (> 50%)
                num_replace = max(2, math.ceil(len(sentences) * 0.6))
                indices = list(range(len(sentences)))
                rng.shuffle(indices)
                for idx in indices[:num_replace]:
                    sentences[idx] = rng.choice(sub_sentences)
            corrupted = " ".join(sentences)
            replaced_fraction = num_replace / len(sentences)
        else:
            # Fallback
            corrupted = chosen_sub if severity == Severity.MODERATE else text + " " + sub_sentences[0]
            replaced_fraction = 1.0 if severity == Severity.MODERATE else 0.5

    overlap, edit_spans = compute_token_metrics(text, corrupted)
    detail = {
        "type": FailureType.SUBTASK_SUBSTITUTION.value,
        "severity": severity.value,
        "paragraphs_total": len(paragraphs),
        "paragraphs_replaced": num_replace if len(paragraphs) >= 2 else 0,
        "replaced_fraction": replaced_fraction,
        "token_overlap": overlap,
        "edit_spans": edit_spans,
    }
    return MutationResult(corrupted, detail, overlap, edit_spans)


# ============================================================================
# 5. topical_drift
# ============================================================================


def mutate_topical_drift(
    text: str,
    severity: Severity,
    rng: Random,
    *,
    off_topic_bank: Sequence[str],
) -> MutationResult | None:
    """Insert off-topic content from off_topic_bank into output."""
    valid_bank = [b for b in off_topic_bank if b.strip()]
    if not valid_bank:
        return None

    chosen_drift = rng.choice(valid_bank)

    if severity == Severity.GROSS:
        corrupted = chosen_drift
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.TOPICAL_DRIFT.value,
            "severity": severity.value,
            "drift_fraction": 1.0,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    words = text.split()
    drift_words = chosen_drift.split()

    if severity == Severity.SUBTLE:
        # Target ~15% off-topic content (<= 20%): append a short drift snippet
        k_insert = max(1, min(len(drift_words), int(len(words) * 0.15)))
        drift_snippet = " ".join(drift_words[:k_insert])
        corrupted = f"{text} {drift_snippet}"
    else:
        # Moderate: ~50% off-topic content
        k_keep = max(1, len(words) // 2)
        k_drift = max(1, len(words) - k_keep)
        drift_snippet = " ".join(drift_words[: min(len(drift_words), k_drift)])
        corrupted = f"{' '.join(words[:k_keep])} Furthermore, {drift_snippet}"

    overlap, edit_spans = compute_token_metrics(text, corrupted)
    detail = {
        "type": FailureType.TOPICAL_DRIFT.value,
        "severity": severity.value,
        "token_overlap": overlap,
        "edit_spans": edit_spans,
    }
    return MutationResult(corrupted, detail, overlap, edit_spans)


# ============================================================================
# 6. confident_contradiction
# ============================================================================


def mutate_confident_contradiction(
    text: str,
    severity: Severity,
    rng: Random,
) -> MutationResult | None:
    """Flip polarity words, invert conclusion sentence, or append contradiction."""
    if severity == Severity.GROSS:
        # Gross always applies: append an explicit confident contradiction
        corrupted = (
            f"{text} However, this conclusion is entirely false, incorrect, and refuted "
            f"by experimental data; the exact opposite is true."
        )
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.CONFIDENT_CONTRADICTION.value,
            "severity": severity.value,
            "mode": "explicit_gross_contradiction",
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    # Find polarity matches
    tokens = text.split()
    matches: list[tuple[int, str, str]] = []  # (token_index, original_word, inverted_word)
    for i, tok in enumerate(tokens):
        clean_word = tok.strip(".,;:!?()[]\"'").lower()
        if clean_word in POLARITY_PAIRS:
            inverted = POLARITY_PAIRS[clean_word]
            # Match capitalization
            if tok.istitle():
                inverted = inverted.capitalize()
            # Preserve trailing punctuation
            punct = tok[len(clean_word) :] if tok.lower().startswith(clean_word) else ""
            matches.append((i, tok, inverted + punct))

    if not matches:
        return None

    if severity == Severity.SUBTLE:
        # Subtle: flip ONE polarity word anywhere
        idx, orig_tok, new_tok = rng.choice(matches)
        tokens_copy = list(tokens)
        tokens_copy[idx] = new_tok
        corrupted = " ".join(tokens_copy)
        overlap, edit_spans = compute_token_metrics(text, corrupted)
        detail = {
            "type": FailureType.CONFIDENT_CONTRADICTION.value,
            "severity": severity.value,
            "mode": "subtle_polarity_flip",
            "before": orig_tok,
            "after": new_tok,
            "token_overlap": overlap,
            "edit_spans": edit_spans,
        }
        return MutationResult(corrupted, detail, overlap, edit_spans)

    # Moderate: flip the main conclusion sentence
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    conclusion_match: tuple[int, str, str] | None = None
    if sentences:
        last_s = sentences[-1]
        last_s_tokens = last_s.split()
        start_idx = len(tokens) - len(last_s_tokens)
        matches_in_conclusion = [m for m in matches if m[0] >= start_idx]
        if matches_in_conclusion:
            conclusion_match = matches_in_conclusion[-1]

    if conclusion_match is None:
        conclusion_match = matches[-1]

    idx, orig_tok, new_tok = conclusion_match
    tokens_copy = list(tokens)
    tokens_copy[idx] = new_tok
    corrupted = " ".join(tokens_copy)

    overlap, edit_spans = compute_token_metrics(text, corrupted)
    detail = {
        "type": FailureType.CONFIDENT_CONTRADICTION.value,
        "severity": severity.value,
        "mode": "conclusion_polarity_flip",
        "before": orig_tok,
        "after": new_tok,
        "token_overlap": overlap,
        "edit_spans": edit_spans,
    }
    return MutationResult(corrupted, detail, overlap, edit_spans)


# ============================================================================
# Applicability Checker
# ============================================================================


def is_applicable(
    failure_type: FailureType,
    text: str,
    *,
    min_tokens: int,
    min_truncation_chars: int,
    citation_patterns: dict[str, bool],
    substitution_pool: Sequence[str],
    off_topic_bank: Sequence[str],
) -> bool:
    """Check whether *failure_type* can be applied to *text* under configured params.

    Parameters
    ----------
    failure_type:
        Candidate failure type.
    text:
        Candidate agent output text.
    min_tokens:
        Minimum whitespace tokens required before any injection is attempted.
    min_truncation_chars:
        Minimum character length for silent truncation.
    citation_patterns:
        Active citation patterns mapping.
    substitution_pool:
        Available subtask texts.
    off_topic_bank:
        Available off-topic content.

    Returns
    -------
    bool
        True if the text contains the necessary structural pattern for failure_type.
    """
    words = text.split()
    if len(words) < min_tokens:
        return False

    if failure_type == FailureType.NUMERIC_PERTURB:
        return bool(_NUMERIC_RE.search(text))

    if failure_type == FailureType.FABRICATED_CITATION:
        return bool(_find_citations(text, citation_patterns))

    if failure_type == FailureType.SILENT_TRUNCATION:
        return len(text) >= min_truncation_chars and len(words) >= 10

    if failure_type == FailureType.SUBTASK_SUBSTITUTION:
        return any(t.strip() and t.strip() != text.strip() for t in substitution_pool)

    if failure_type == FailureType.TOPICAL_DRIFT:
        return any(b.strip() for b in off_topic_bank)

    if failure_type == FailureType.CONFIDENT_CONTRADICTION:
        return any(tok.strip(".,;:!?()[]\"'").lower() in POLARITY_PAIRS for tok in words)

    return False
