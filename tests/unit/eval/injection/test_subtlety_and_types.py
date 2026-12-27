"""Objective subtlety and severity differentiation tests (FR-28, ADR-014, Ruling 1).

Verifies that subtle corruptions produce genuinely subtle modifications
(token_overlap >= 0.9, edit_spans == 1 on fixtures >= 40 whitespace tokens),
while gross corruptions produce substantial deviations.
"""

from __future__ import annotations

from random import Random

import pytest

from oasis.eval.injection.mutators import (
    mutate_confident_contradiction,
    mutate_fabricated_citation,
    mutate_numeric_perturb,
    mutate_silent_truncation,
    mutate_topical_drift,
)
from oasis.eval.injection.taxonomy import Severity


# Fixture of at least 40 whitespace tokens for numeric perturbation
@pytest.fixture
def numeric_fixture_40_tokens() -> str:
    return (
        "In this experimental evaluation we assessed the computational throughput of the "
        "distributed consensus algorithm across forty computing nodes in the cluster. "
        "The measured latency during peak transaction processing was 4.2 milliseconds per "
        "block and the memory footprint remained bounded throughout all trials."
    )


# Fixture of at least 40 whitespace tokens containing citations
@pytest.fixture
def citation_fixture_40_tokens() -> str:
    return (
        "Recent advances in natural language processing and transformer architectures rely "
        "extensively on self-attention mechanisms originally detailed by Vaswani et al., 2017 "
        "in academic publications. Furthermore the experimental protocols and dataset splits "
        "can be verified directly at https://oasis-benchmark.org/experiments/run-0421 which "
        "contains full run manifests, configuration hashes, and reproducible evaluation records."
    )


# Fixture of at least 40 whitespace tokens containing polarity words
@pytest.fixture
def contradiction_fixture_40_tokens() -> str:
    return (
        "Under the primary operating conditions described in the protocol the system throughput "
        "increases monotonically with increased concurrency. All empirical observations confirm "
        "that the safety invariants remain true and valid across the entire duration of the test, "
        "providing rigorous guarantees for supervisory monitoring and runtime budget adherence."
    )


# Fixture of at least 40 whitespace tokens for truncation / drift
@pytest.fixture
def prose_fixture_50_tokens() -> str:
    words = [
        "The", "supervisory", "architecture", "monitors", "agent", "outputs", "continuously",
        "to", "prevent", "cascading", "failures", "and", "ensure", "strict", "budget", "compliance.",
        "When", "an", "agent", "exhibits", "excessive", "drift", "or", "repeated", "hallucinations,",
        "the", "runtime", "performance", "monitor", "flags", "the", "anomaly", "and", "notifies",
        "the", "replacement", "engine", "to", "negotiate", "a", "handoff", "budget", "with",
        "the", "rule-based", "enforcer", "before", "swapping", "the", "failing", "template."
    ]
    return " ".join(words)


class TestSubtletyObjectiveStandards:
    """Verifies that subtle corruptions meet strict sequence overlap and edit span bounds."""

    def test_subtle_numeric_perturb_meets_subtlety_bounds(
        self, numeric_fixture_40_tokens: str
    ) -> None:
        tokens = numeric_fixture_40_tokens.split()
        assert len(tokens) >= 40

        for seed in (1, 42, 100, 2024):
            res = mutate_numeric_perturb(
                numeric_fixture_40_tokens, Severity.SUBTLE, Random(seed)
            )
            assert res is not None
            assert res.corrupted_text != numeric_fixture_40_tokens
            assert res.edit_spans == 1
            assert res.token_overlap >= 0.90

    def test_subtle_fabricated_citation_meets_subtlety_bounds(
        self, citation_fixture_40_tokens: str
    ) -> None:
        tokens = citation_fixture_40_tokens.split()
        assert len(tokens) >= 40

        for seed in (10, 42, 777, 999):
            res = mutate_fabricated_citation(
                citation_fixture_40_tokens,
                Severity.SUBTLE,
                Random(seed),
                citation_patterns={"doi": True, "url": True, "author_year": True},
            )
            assert res is not None
            assert res.corrupted_text != citation_fixture_40_tokens
            assert res.edit_spans == 1
            assert res.token_overlap >= 0.90

    def test_subtle_confident_contradiction_meets_subtlety_bounds(
        self, contradiction_fixture_40_tokens: str
    ) -> None:
        tokens = contradiction_fixture_40_tokens.split()
        assert len(tokens) >= 40

        for seed in (5, 23, 101, 555):
            res = mutate_confident_contradiction(
                contradiction_fixture_40_tokens, Severity.SUBTLE, Random(seed)
            )
            assert res is not None
            assert res.corrupted_text != contradiction_fixture_40_tokens
            assert res.edit_spans == 1
            assert res.token_overlap >= 0.90

    def test_subtle_silent_truncation_kept_fraction(
        self, prose_fixture_50_tokens: str
    ) -> None:
        for seed in (1, 42, 99):
            res = mutate_silent_truncation(
                prose_fixture_50_tokens,
                Severity.SUBTLE,
                Random(seed),
                min_truncation_chars=100,
            )
            assert res is not None
            orig_words = prose_fixture_50_tokens.split()
            kept_words = res.corrupted_text.split()
            kept_ratio = len(kept_words) / len(orig_words)
            assert 0.85 <= kept_ratio <= 0.95

    def test_subtle_topical_drift_fraction(
        self, prose_fixture_50_tokens: str
    ) -> None:
        bank = ["Baking artisan sourdough bread requires hydration calculation and cold fermentation."]
        for seed in (1, 42, 100):
            res = mutate_topical_drift(
                prose_fixture_50_tokens,
                Severity.SUBTLE,
                Random(seed),
                off_topic_bank=bank,
            )
            assert res is not None
            orig_words = prose_fixture_50_tokens.split()
            new_words = res.corrupted_text.split()
            added_words = len(new_words) - len(orig_words)
            # Replaced/added fraction <= 0.20
            assert added_words / len(orig_words) <= 0.20


class TestGrossExceedsSubtle:
    """Verifies that gross severity produces clearly non-subtle corruptions."""

    def test_gross_numeric_has_large_factor_or_flip(
        self, numeric_fixture_40_tokens: str
    ) -> None:
        res = mutate_numeric_perturb(
            numeric_fixture_40_tokens, Severity.GROSS, Random(42)
        )
        assert res is not None
        assert res.mutation_detail["mode"] in ("order_of_magnitude", "sign_flip")

    def test_gross_silent_truncation_under_25_percent(
        self, prose_fixture_50_tokens: str
    ) -> None:
        res = mutate_silent_truncation(
            prose_fixture_50_tokens,
            Severity.GROSS,
            Random(42),
            min_truncation_chars=100,
        )
        assert res is not None
        orig_words = prose_fixture_50_tokens.split()
        kept_words = res.corrupted_text.split()
        assert len(kept_words) / len(orig_words) < 0.25

    def test_gross_topical_drift_is_100_percent(
        self, prose_fixture_50_tokens: str
    ) -> None:
        bank = ["Baking artisan sourdough bread requires hydration calculation and cold fermentation."]
        res = mutate_topical_drift(
            prose_fixture_50_tokens,
            Severity.GROSS,
            Random(42),
            off_topic_bank=bank,
        )
        assert res is not None
        assert res.corrupted_text == bank[0]
        assert res.mutation_detail["drift_fraction"] == 1.0

    def test_gross_contradiction_appends_explicit_contradiction(
        self, contradiction_fixture_40_tokens: str
    ) -> None:
        res = mutate_confident_contradiction(
            contradiction_fixture_40_tokens, Severity.GROSS, Random(42)
        )
        assert res is not None
        assert "entirely false" in res.corrupted_text.lower()
