"""Step 66 claim traceability and placeholder-scrub integrity tests."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_claim_traceability_covers_all_requirements_adrs_hypotheses_and_real_paths() -> None:
    doc = (REPO_ROOT / "docs" / "CLAIM_TRACEABILITY.md").read_text(encoding="utf-8")

    for i in range(1, 31):
        assert f"**FR-{i}**" in doc, f"Missing FR-{i} in CLAIM_TRACEABILITY.md"
    for i in range(1, 8):
        assert f"**NFR-{i}**" in doc, f"Missing NFR-{i} in CLAIM_TRACEABILITY.md"
    for i in range(1, 18):
        assert f"**ADR-{i:03d}**" in doc, f"Missing ADR-{i:03d} in CLAIM_TRACEABILITY.md"
    for i in range(1, 7):
        assert f"**H{i}**" in doc, f"Missing H{i} in CLAIM_TRACEABILITY.md"

    # FR-10 must be explicitly marked optional / deferred.
    fr10_line = next(line for line in doc.splitlines() if "**FR-10**" in line)
    assert "Optional" in fr10_line

    # Every referenced test file path must exist on disk.
    cited_tests = sorted(set(re.findall(r"tests/[A-Za-z0-9_/.-]+\.py", doc)))
    assert len(cited_tests) >= 30
    missing = [path for path in cited_tests if not (REPO_ROOT / path).exists()]
    assert not missing, f"Missing cited test file(s): {missing}"


def test_paper_draft_has_no_fabricated_placeholder_numbers() -> None:
    forbidden = (
        "0.882",
        "57.9%",
        "79.7%",
        "0.68",
        "50 ms budget",
        "3.4 ms",
        "Unconstrained Baseline",
        "RTPM Only",
    )
    for rel in (
        "paper/sections/05_evaluation_results.md",
        "paper/sections/06_discussion_conclusion.md",
        "paper/tables/table2_ablation_matrix.tex",
        "paper/tables/table3_failure_recall.tex",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Found unverified placeholder {token!r} in {rel}"
