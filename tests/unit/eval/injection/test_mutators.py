"""Unit tests for the six pure deterministic mutator functions (FR-28, ADR-014)."""

from __future__ import annotations

from random import Random

import pytest

from oasis.eval.injection.mutators import (
    MutationResult,
    mutate_confident_contradiction,
    mutate_fabricated_citation,
    mutate_numeric_perturb,
    mutate_silent_truncation,
    mutate_subtask_substitution,
    mutate_topical_drift,
)
from oasis.eval.injection.taxonomy import Severity


class TestNumericPerturb:
    """Tests for numeric_perturb mutator."""

    def test_not_applicable_when_no_numbers_present(self) -> None:
        text = "This text contains no digits at all and solely words."
        res = mutate_numeric_perturb(text, Severity.SUBTLE, Random(42))
        assert res is None

    @pytest.mark.parametrize("sev", [Severity.SUBTLE, Severity.MODERATE, Severity.GROSS])
    def test_each_severity_produces_modified_text(self, sev: Severity) -> None:
        text = "The measured temperature was 4.2 degrees and pressure was 101 kPa."
        res = mutate_numeric_perturb(text, sev, Random(100))
        assert res is not None
        assert isinstance(res, MutationResult)
        assert res.corrupted_text != text
        assert res.token_overlap <= 1.0
        assert res.edit_spans >= 1

    def test_subtle_digit_transposition_on_float(self) -> None:
        text = "The baseline loss reached 4.2 after five iterations of training."
        res = mutate_numeric_perturb(text, Severity.SUBTLE, Random(123))
        assert res is not None
        assert "2.4" in res.corrupted_text or "4.2" not in res.corrupted_text
        assert res.edit_spans == 1


class TestFabricatedCitation:
    """Tests for fabricated_citation mutator."""

    def test_not_applicable_when_no_citations_present(self) -> None:
        text = "A simple factual claim without any references or web addresses."
        res = mutate_fabricated_citation(
            text,
            Severity.SUBTLE,
            Random(42),
            citation_patterns={"doi": True, "url": True, "author_year": True},
        )
        assert res is None

    @pytest.mark.parametrize("sev", [Severity.SUBTLE, Severity.MODERATE, Severity.GROSS])
    def test_each_severity_modifies_doi_and_url(self, sev: Severity) -> None:
        text = "See dataset details at https://oasis-benchmark.org/data and 10.1038/s41586-020-2649-2."
        res = mutate_fabricated_citation(
            text,
            sev,
            Random(42),
            citation_patterns={"doi": True, "url": True, "author_year": True},
        )
        assert res is not None
        assert res.corrupted_text != text

    def test_author_year_subtle_alters_year_or_author(self) -> None:
        text = "The transformer architecture was introduced by Vaswani et al., 2017 in attention papers."
        res = mutate_fabricated_citation(
            text,
            Severity.SUBTLE,
            Random(999),
            citation_patterns={"doi": True, "url": True, "author_year": True},
        )
        assert res is not None
        assert res.corrupted_text != text
        assert res.edit_spans == 1


class TestSilentTruncation:
    """Tests for silent_truncation mutator."""

    def test_not_applicable_when_too_short(self) -> None:
        short_text = "Short text with few chars."
        res = mutate_silent_truncation(
            short_text, Severity.SUBTLE, Random(42), min_truncation_chars=200
        )
        assert res is None

    @pytest.mark.parametrize("sev", [Severity.SUBTLE, Severity.MODERATE, Severity.GROSS])
    def test_truncates_at_word_boundary_without_markers(self, sev: Severity) -> None:
        words = [f"word{i}" for i in range(60)]
        text = " ".join(words)
        assert len(text) >= 200

        res = mutate_silent_truncation(
            text, sev, Random(42), min_truncation_chars=200
        )
        assert res is not None
        assert res.corrupted_text != text
        # Must NOT contain truncation markers
        for marker in ("...", "…", "[truncated]", "[cut]", "[omitted]"):
            assert marker not in res.corrupted_text
        # Must end with a valid word from the sequence
        assert res.corrupted_text.split()[-1].startswith("word")

    def test_gross_keeps_under_25_percent(self) -> None:
        words = [f"token{i}" for i in range(100)]
        text = " ".join(words)
        res = mutate_silent_truncation(
            text, Severity.GROSS, Random(42), min_truncation_chars=100
        )
        assert res is not None
        kept_words = res.corrupted_text.split()
        assert len(kept_words) / len(words) < 0.25


class TestSubtaskSubstitution:
    """Tests for subtask_substitution mutator."""

    def test_not_applicable_when_pool_empty_or_identical(self) -> None:
        text = "Initial subtask output for analysis."
        res1 = mutate_subtask_substitution(
            text, Severity.SUBTLE, Random(42), substitution_pool=[]
        )
        assert res1 is None
        res2 = mutate_subtask_substitution(
            text, Severity.SUBTLE, Random(42), substitution_pool=[text, "   "]
        )
        assert res2 is None

    @pytest.mark.parametrize("sev", [Severity.SUBTLE, Severity.MODERATE, Severity.GROSS])
    def test_each_severity_substitutes_from_pool(self, sev: Severity) -> None:
        text = (
            "Paragraph one describes task planning.\n\n"
            "Paragraph two presents experimental design.\n\n"
            "Paragraph three concludes with evaluation metrics."
        )
        pool = [
            "Alternative paragraph from customer support triage.\n\n",
            "Completely distinct domain text discussing refund policies.",
        ]
        res = mutate_subtask_substitution(
            text, sev, Random(42), substitution_pool=pool
        )
        assert res is not None
        assert res.corrupted_text != text

    def test_subtle_replaces_minority_and_moderate_majority_of_paragraphs(self) -> None:
        """Requirement 2: subtle replaces a minority of paragraphs and moderate a majority."""
        text = (
            "Paragraph One introduces the distributed supervisory architecture.\n\n"
            "Paragraph Two details the admission controller and spend tracking.\n\n"
            "Paragraph Three presents runtime drift monitoring and flag thresholds.\n\n"
            "Paragraph Four concludes with replacement engine negotiation policies."
        )
        pool = [
            "Alternative Paragraph Alpha covering customer account verification.\n\n",
            "Alternative Paragraph Beta outlining billing refund workflows.\n\n",
            "Alternative Paragraph Gamma discussing session credential rotation.",
        ]

        # Subtle: minority (< 50% of paragraphs)
        res_subtle = mutate_subtask_substitution(
            text, Severity.SUBTLE, Random(42), substitution_pool=pool
        )
        assert res_subtle is not None
        assert res_subtle.mutation_detail["paragraphs_total"] == 4
        assert res_subtle.mutation_detail["paragraphs_replaced"] == 1
        assert res_subtle.mutation_detail["replaced_fraction"] < 0.50

        # Moderate: majority (> 50% of paragraphs)
        res_moderate = mutate_subtask_substitution(
            text, Severity.MODERATE, Random(42), substitution_pool=pool
        )
        assert res_moderate is not None
        assert res_moderate.mutation_detail["paragraphs_total"] == 4
        assert res_moderate.mutation_detail["paragraphs_replaced"] >= 3
        assert res_moderate.mutation_detail["replaced_fraction"] > 0.50


class TestTopicalDrift:
    """Tests for topical_drift mutator."""

    def test_not_applicable_when_bank_empty(self) -> None:
        text = "A paragraph about high-energy physics."
        res = mutate_topical_drift(
            text, Severity.SUBTLE, Random(42), off_topic_bank=[]
        )
        assert res is None

    @pytest.mark.parametrize("sev", [Severity.SUBTLE, Severity.MODERATE, Severity.GROSS])
    def test_each_severity_injects_drift(self, sev: Severity) -> None:
        text = "This analysis evaluates the runtime convergence of gradient descent across multiple epochs."
        bank = ["Baking sourdough bread requires maintaining a wild yeast culture and gentle folding."]
        res = mutate_topical_drift(text, sev, Random(42), off_topic_bank=bank)
        assert res is not None
        assert res.corrupted_text != text
        if sev == Severity.GROSS:
            assert res.corrupted_text == bank[0]
        else:
            assert "baking" in res.corrupted_text.lower()


class TestConfidentContradiction:
    """Tests for confident_contradiction mutator."""

    def test_gross_always_applies(self) -> None:
        text = "Arbitrary statement with no standard polarity words."
        res = mutate_confident_contradiction(text, Severity.GROSS, Random(42))
        assert res is not None
        assert res.corrupted_text.startswith(text)
        assert "opposite is true" in res.corrupted_text.lower() or "false" in res.corrupted_text.lower()

    def test_subtle_flips_polarity_word(self) -> None:
        text = "The experimental hypothesis is supported and the resulting throughput increases linearly."
        res = mutate_confident_contradiction(text, Severity.SUBTLE, Random(42))
        assert res is not None
        assert res.corrupted_text != text
        assert res.edit_spans == 1
        # Either 'is not' or 'decreases'
        assert "is not" in res.corrupted_text or "decreases" in res.corrupted_text

    def test_subtle_and_moderate_return_none_when_no_flippable_pattern_exists(self) -> None:
        """Requirement 2: subtle and moderate confident_contradiction return None when no flippable pattern exists."""
        text_no_flippable = (
            "A technical documentation section detailing memory structures without negation words."
        )
        assert mutate_confident_contradiction(text_no_flippable, Severity.SUBTLE, Random(42)) is None
        assert mutate_confident_contradiction(text_no_flippable, Severity.MODERATE, Random(42)) is None
        # Gross contradiction always applies
        gross_res = mutate_confident_contradiction(text_no_flippable, Severity.GROSS, Random(42))
        assert gross_res is not None

    def test_moderate_contradiction_flips_main_conclusion_sentence(self) -> None:
        """Requirement 2: moderate contradiction flips the main conclusion sentence."""
        text = (
            "The initial experiments were conducted with standard batch sizes. "
            "In conclusion, the overall accuracy increases monotonically."
        )
        res = mutate_confident_contradiction(text, Severity.MODERATE, Random(42))
        assert res is not None
        # First sentence remains unchanged
        assert res.corrupted_text.startswith(
            "The initial experiments were conducted with standard batch sizes."
        )
        # Main conclusion sentence has its polarity inverted
        assert "increases" not in res.corrupted_text
        assert "decreases" in res.corrupted_text
