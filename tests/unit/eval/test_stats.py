"""Unit tests for statistics module: bootstrap CI, Wilcoxon, effect sizes, and Holm correction (FR-29)."""

from __future__ import annotations

import numpy as np
import pytest

from oasis.eval.stats import (
    bootstrap_ci,
    compute_factorial_interactions,
    compute_metrics_summary,
    compute_paired_comparison,
    compute_recall_by_type_and_severity,
    holm_bonferroni,
    prepare_analysis_population,
    rank_biserial_effect_size,
    wilcoxon_paired_test,
)
from oasis.eval.study_design import DESIGN


class TestBootstrapCI:
    """Validate bootstrap confidence interval calculation."""

    def test_constant_array_returns_constant(self) -> None:
        """Bootstrap on invariant array returns the exact value."""
        data = [5.0] * 20
        pt, low, high = bootstrap_ci(data, n_resamples=500)
        assert pt == 5.0
        assert low == 5.0
        assert high == 5.0

    def test_empty_and_single_element(self) -> None:
        """Handle edge cases of empty and single-element inputs."""
        assert bootstrap_ci([]) == (0.0, 0.0, 0.0)
        assert bootstrap_ci([42.0]) == (42.0, 42.0, 42.0)

    def test_symmetric_interval(self) -> None:
        """Point estimate lies within the 95% bootstrap confidence interval."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        pt, low, high = bootstrap_ci(data, stat_fn=np.median, confidence=0.95, n_resamples=1000, seed=123)
        assert pt == 5.0
        assert low <= pt <= high
        assert low >= 1.0
        assert high <= 9.0

    def test_invalid_bootstrap_parameters_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="confidence"):
            bootstrap_ci([1.0, 2.0], confidence=1.0)
        with pytest.raises(ValueError, match="n_resamples"):
            bootstrap_ci([1.0, 2.0], n_resamples=0)


class TestWilcoxonPaired:
    """Validate paired Wilcoxon signed-rank testing."""

    def test_identical_samples_returns_p_value_one(self) -> None:
        """Zero difference returns null p-value of 1.0."""
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        b = [1.0, 2.0, 3.0, 4.0, 5.0]
        _, p = wilcoxon_paired_test(a, b)
        assert p == 1.0

    def test_strictly_dominant_sample_is_significant(self) -> None:
        """Large consistent positive differences yield p < 0.05."""
        a = [10.0, 12.0, 15.0, 14.0, 18.0, 20.0, 22.0, 25.0]
        b = [1.0, 2.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0]
        _, p = wilcoxon_paired_test(a, b)
        assert p < 0.05

    def test_length_mismatch_raises_error(self) -> None:
        """Sample length mismatch raises ValueError."""
        with pytest.raises(ValueError):
            wilcoxon_paired_test([1.0, 2.0], [1.0])

    def test_invalid_alternative_is_not_silently_reported_as_nonsignificant(self) -> None:
        with pytest.raises(ValueError, match="alternative"):
            wilcoxon_paired_test([2.0, 3.0], [1.0, 1.0], alternative="invalid")


class TestRankBiserialEffectSize:
    """Validate rank-biserial effect size correlation."""

    def test_maximal_positive_effect(self) -> None:
        """When all differences are strictly positive, r = +1.0."""
        a = [5.0, 6.0, 7.0, 8.0]
        b = [1.0, 2.0, 3.0, 4.0]
        r = rank_biserial_effect_size(a, b)
        assert r == 1.0

    def test_maximal_negative_effect(self) -> None:
        """When all differences are strictly negative, r = -1.0."""
        a = [1.0, 2.0, 3.0, 4.0]
        b = [5.0, 6.0, 7.0, 8.0]
        r = rank_biserial_effect_size(a, b)
        assert r == -1.0

    def test_zero_effect_on_identical(self) -> None:
        """Zero differences yield r = 0.0."""
        a = [3.0, 3.0, 3.0]
        b = [3.0, 3.0, 3.0]
        r = rank_biserial_effect_size(a, b)
        assert r == 0.0


class TestHolmBonferroni:
    """Validate family-wise error rate correction."""

    def test_known_analytical_case(self) -> None:
        """Test with analytically hand-computed Holm adjustments.

        Raw: p1=0.01, p2=0.04, p3=0.03
        Sorted:
          0.01 * 3 = 0.03
          0.03 * 2 = 0.06
          0.04 * 1 = 0.04 -> max(0.06, 0.04) = 0.06
        Returned in original order: [0.03, 0.06, 0.06]
        """
        raw = [0.01, 0.04, 0.03]
        adj = holm_bonferroni(raw)
        assert pytest.approx(adj[0], rel=1e-5) == 0.03
        assert pytest.approx(adj[1], rel=1e-5) == 0.06
        assert pytest.approx(adj[2], rel=1e-5) == 0.06

    def test_caps_at_one(self) -> None:
        """Adjusted p-values cannot exceed 1.0."""
        raw = [0.8, 0.9]
        adj = holm_bonferroni(raw)
        assert all(p <= 1.0 for p in adj)

    def test_invalid_p_values_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="p-values"):
            holm_bonferroni([0.05, 1.2])


class TestMetricsSummaryAndRecall:
    """Validate aggregate summary generation."""

    def test_compute_recall_by_type_and_severity(self) -> None:
        """Recall disaggregated by (failure_type, severity)."""
        records = [
            {"failure_type": "topical_drift", "severity": "subtle", "detected": 1},
            {"failure_type": "topical_drift", "severity": "subtle", "detected": 0},
            {"failure_type": "numeric_perturb", "severity": "gross", "detected": 1},
        ]
        recall = compute_recall_by_type_and_severity(records)
        assert recall["topical_drift"]["subtle"] == 0.5
        assert recall["numeric_perturb"]["gross"] == 1.0

    def test_detection_records_require_all_fields(self) -> None:
        with pytest.raises(ValueError, match="failure_type"):
            compute_recall_by_type_and_severity([{"detected": True}])

    def test_compute_metrics_summary(self) -> None:
        """Full metrics table generation with cross-arm comparison."""
        runs = [
            # Arm: vanilla_fixed
            {
                "arm": "vanilla_fixed",
                "task_id": "t1",
                "seed": 1,
                "quality_composite": 0.75,
                "total_cost_usd": 0.40,
                "total_tokens": 10000,
                "wall_ms": 1200,
                "supervision_tokens": 1000,
                "compliant_all": 1,
                "replacements": 0,
                "replacements_denied": 0,
            },
            {
                "arm": "vanilla_fixed",
                "task_id": "t2",
                "seed": 1,
                "quality_composite": 0.80,
                "total_cost_usd": 0.50,
                "total_tokens": 12000,
                "wall_ms": 1500,
                "supervision_tokens": 1200,
                "compliant_all": 1,
                "replacements": 0,
                "replacements_denied": 0,
            },
            # Arm: full
            {
                "arm": "full",
                "task_id": "t1",
                "seed": 1,
                "quality_composite": 0.88,
                "total_cost_usd": 0.35,
                "total_tokens": 8500,
                "wall_ms": 1100,
                "supervision_tokens": 900,
                "compliant_all": 1,
                "replacements": 1,
                "replacements_denied": 1,
            },
            {
                "arm": "full",
                "task_id": "t2",
                "seed": 1,
                "quality_composite": 0.92,
                "total_cost_usd": 0.38,
                "total_tokens": 9000,
                "wall_ms": 1250,
                "supervision_tokens": 1000,
                "compliant_all": 1,
                "replacements": 1,
                "replacements_denied": 0,
            },
        ]

        summary = compute_metrics_summary(runs, reference_arm="vanilla_fixed", n_resamples=500)
        assert "arms" in summary
        assert "vanilla_fixed" in summary["arms"]
        assert "full" in summary["arms"]

        full_stats = summary["arms"]["full"]
        assert full_stats["quality"]["median"] == 0.9
        assert full_stats["compliance_rate"] == 1.0
        assert full_stats["replacements"] == 2
        assert full_stats["replacements_denied"] == 1
        assert full_stats["replacement_suppression_rate"] == pytest.approx(1 / 3, rel=1e-2)
        assert full_stats["wilcoxon_p_value"] is not None

    def test_missing_quality_is_not_reported_as_zero(self) -> None:
        """Unscored runs must not become fabricated zero-quality observations."""
        runs = [
            {
                "arm": "vanilla_fixed",
                "task_id": "t1",
                "seed": 1,
                "quality_composite": None,
                "total_cost_usd": 0.1,
                "total_tokens": 100,
                "wall_ms": 10,
                "compliant_all": 1,
            },
            {
                "arm": "single_agent",
                "task_id": "t1",
                "seed": 1,
                "quality_composite": None,
                "total_cost_usd": 0.05,
                "total_tokens": 50,
                "wall_ms": 8,
                "compliant_all": 1,
            },
        ]

        summary = compute_metrics_summary(runs, n_resamples=20)

        assert summary["arms"]["vanilla_fixed"]["quality"] == {
            "median": None,
            "ci_95": [None, None],
        }
        single_agent = summary["arms"]["single_agent"]
        assert single_agent["quality"]["median"] is None
        assert single_agent["wilcoxon_p_value"] is None
        assert single_agent["effect_size"] is None
        assert single_agent["holm_adjusted_p_value"] is None

    def test_duplicate_task_seed_pairs_are_rejected(self) -> None:
        duplicate = {
            "arm": "full",
            "task_id": "t1",
            "seed": 1,
            "quality_composite": 0.8,
            "total_cost_usd": 0.1,
            "total_tokens": 10,
            "wall_ms": 10,
            "compliant_all": 1,
        }
        runs = [
            {**duplicate, "arm": "vanilla_fixed", "quality_composite": 0.7},
            duplicate,
            {**duplicate, "run_id": "duplicate", "quality_composite": 0.9},
        ]
        with pytest.raises(ValueError, match="duplicate task/seed"):
            compute_metrics_summary(runs, n_resamples=20)

    def test_repeated_measures_aggregate_seeds_within_task_and_disclose_denominators(self) -> None:
        """Three seeds per task collapse to one task median before paired inference."""
        runs = []
        # t1: vanilla seeds [0.5, 0.6, 0.9] -> median 0.6; full seeds [0.7, 0.8, 0.9] -> median 0.8 (diff +0.2)
        # t2: vanilla seeds [0.4, 0.5, 0.6] -> median 0.5; full seeds [0.5, 0.5, 0.5] -> median 0.5 (diff 0.0, tie)
        # t3: vanilla seeds [0.3, 0.4] (missing seed 3 -> incomplete); full has 3 seeds
        # t4: vanilla failed (excluded from quality, preserved in denominators)
        data = [
            ("vanilla_fixed", "t1", 1, 0.5, "completed"),
            ("vanilla_fixed", "t1", 2, 0.6, "completed"),
            ("vanilla_fixed", "t1", 3, 0.9, "completed"),
            ("full", "t1", 1, 0.7, "completed"),
            ("full", "t1", 2, 0.8, "completed"),
            ("full", "t1", 3, 0.9, "completed"),
            ("vanilla_fixed", "t2", 1, 0.4, "completed"),
            ("vanilla_fixed", "t2", 2, 0.5, "completed"),
            ("vanilla_fixed", "t2", 3, 0.6, "completed"),
            ("full", "t2", 1, 0.5, "completed"),
            ("full", "t2", 2, 0.5, "completed"),
            ("full", "t2", 3, 0.5, "completed"),
            ("vanilla_fixed", "t3", 1, 0.3, "completed"),
            ("vanilla_fixed", "t3", 2, 0.4, "completed"),
            ("full", "t3", 1, 0.8, "completed"),
            ("full", "t3", 2, 0.8, "completed"),
            ("full", "t3", 3, 0.8, "completed"),
            ("vanilla_fixed", "t4", 1, 0.99, "failed"),
        ]
        for arm, tid, seed, q, status in data:
            runs.append({
                "arm": arm,
                "task_id": tid,
                "seed": seed,
                "status": status,
                "quality_composite": q,
                "total_cost_usd": 0.1,
                "total_tokens": 0,
                "wall_ms": 10,
                "supervision_tokens": 0,
                "compliant_all": 1 if status == "completed" else 0,
                "replacements": 0,
                "replacements_denied_budget": 0,
                "replacements_denied_other": 2,
            })

        summary = compute_metrics_summary(
            runs, reference_arm="vanilla_fixed", expected_seeds=(1, 2, 3), n_resamples=200, seed=7,
        )
        assert summary["analysis_unit"] == "task"
        full = summary["arms"]["full"]
        vanilla = summary["arms"]["vanilla_fixed"]

        # Task-paired counts reflect tasks (2 complete pairs: t1 and t2), NOT 6 seed rows.
        assert full["denominators"]["complete_pairs"] == 2
        assert full["denominators"]["incomplete_pairs"] == 1  # t3 complete only in full
        assert full["denominators"]["ties"] == 1  # t2 diff == 0.0
        assert full["denominators"]["nonzero_pairs"] == 1  # t1 diff == +0.2
        assert vanilla["denominators"]["failed_runs"] == 1
        assert vanilla["denominators"]["completed_runs"] == 8
        assert vanilla["denominators"]["quality_tasks"] == {"complete_tasks": 2, "incomplete_tasks": 2}
        # Zero-token supervision share and zero-opportunity suppression rate stay undefined (None).
        assert full["supervision_share"] == {"median": None, "ci_95": [None, None]}
        assert full["replacement_suppression_rate"] is None
        assert full["replacements_denied_other"] == 18
        assert full["effect_unit"] == "rank_biserial"
        assert summary["comparisons"]["quality_composite"]["full"]["unit"] == "quality_points"
        assert summary["comparisons"]["quality_composite"]["full"]["median_diff"] == pytest.approx(0.1)

    def test_paired_comparison_handles_empty_pairs_and_ties(self) -> None:
        empty = compute_paired_comparison({"t1": 0.5}, {"t2": 0.7}, unit="quality_points")
        assert empty["complete_pairs"] == 0
        assert empty["incomplete_pairs"] == 2
        assert empty["median_diff"] is None
        assert empty["wilcoxon_p_value"] is None
        assert empty["effect_size"] is None

        tied = compute_paired_comparison(
            {"t1": 0.5, "t2": 0.8, "t3": 0.7},
            {"t1": 0.5, "t2": 0.6, "t3": 0.7},
            unit="quality_points",
            n_resamples=200,
        )
        assert tied["complete_pairs"] == 3
        assert tied["ties"] == 2
        assert tied["nonzero_pairs"] == 1
        assert tied["effect_size"] == 1.0

    def test_factorial_interactions_known_answers_and_separate_holm_families(self) -> None:
        """Known additive + SxB interaction across 6 tasks with Holm correction."""
        runs = []
        for idx in range(1, 7):
            tid = f"t{idx}"
            for arm, cfg in DESIGN.factorial.items():
                s, b, i = (float(flag) for flag in cfg.switches)
                # Pure SxB interaction of +0.20 (+0.20 per task), zero SxI, BxI, SxBxI.
                q = 0.40 + 0.05 * s + 0.05 * b + 0.05 * i + 0.20 * (s * b)
                runs.append({
                    "arm": arm,
                    "task_id": tid,
                    "seed": 1,
                    "status": "completed",
                    "quality_composite": q,
                    "total_cost_usd": 0.10 + 0.02 * s,
                    "total_tokens": 1000 + 100 * b,
                    "wall_ms": 500,
                    "supervision_tokens": 100 if i else 0,
                    "compliant_all": 1,
                })
        # Add one incomplete task missing 'full' so denominators disclose incomplete_tasks == 1.
        runs.append({
            "arm": "vanilla_fixed",
            "task_id": "t_incomplete",
            "seed": 1,
            "status": "completed",
            "quality_composite": 0.50,
            "total_cost_usd": 0.10,
            "total_tokens": 1000,
            "wall_ms": 500,
            "supervision_tokens": 0,
            "compliant_all": 1,
        })

        result = compute_factorial_interactions(
            runs, metric="quality_composite", n_resamples=200, seed=7,
        )
        assert result["unit"] == "quality_points"
        assert result["complete_tasks"] == 6
        assert result["incomplete_tasks"] == 1
        contrasts = result["contrasts"]
        assert contrasts["sizing_x_adaptation"]["median_contrast"] == pytest.approx(0.20)
        assert contrasts["sizing_x_adaptation"]["effect_size"] == 1.0
        assert contrasts["sizing_x_adaptation"]["holm_adjusted_p_value"] is not None
        assert contrasts["sizing_x_intervention"]["median_contrast"] == pytest.approx(0.0)
        assert contrasts["adaptation_x_intervention"]["median_contrast"] == pytest.approx(0.0)
        assert contrasts["sizing_x_adaptation_x_intervention"]["median_contrast"] == pytest.approx(0.0)

        # Full summary computes separate Holm families for quality, cost, tokens, and interactions.
        summary = compute_metrics_summary(runs, n_resamples=200, seed=7)
        assert set(summary["interactions"]) == {"quality_composite", "total_cost_usd", "total_tokens"}
        assert summary["comparisons"]["total_cost_usd"]["full"]["unit"] == "usd"
        assert summary["comparisons"]["total_tokens"]["full"]["unit"] == "tokens"

        # Adding an exploratory arm must NOT alter Holm-adjusted p-values for factorial arms.
        with_exploratory = list(runs)
        for idx in range(1, 7):
            with_exploratory.append({
                "arm": "single_agent",
                "task_id": f"t{idx}",
                "seed": 1,
                "status": "completed",
                "quality_composite": 0.01,
                "total_cost_usd": 0.01,
                "total_tokens": 100,
                "wall_ms": 50,
                "supervision_tokens": 0,
                "compliant_all": 1,
            })
        summary_with_exp = compute_metrics_summary(with_exploratory, n_resamples=200, seed=7)
        for farm in DESIGN.factorial:
            if farm == "vanilla_fixed":
                continue
            assert (
                summary_with_exp["arms"][farm]["holm_adjusted_p_value"]
                == summary["arms"][farm]["holm_adjusted_p_value"]
            )
        assert summary_with_exp["arms"]["single_agent"]["holm_adjusted_p_value"] is not None

    def test_prepare_analysis_population_preserves_failures_halts_and_collapses_retries(
        self, tmp_path,
    ) -> None:
        from oasis.db.migrate import apply_migrations
        from oasis.db.models import (
            AgentInstanceRecord,
            Database,
            ReplacementEventRecord,
            RunRecord,
            TaskRecord,
        )

        db_path = tmp_path / "stats_pop.db"
        apply_migrations(db_path)
        db = Database(db_path)
        task = TaskRecord(
            task_id="pop-t1", domain="support_triage", source="authored",
            statement="Triage incident.", split="eval",
        )
        db.insert_task(task)
        # First attempt failed, retry completed -> kept as 1 cell with retried_attempts=1.
        r_fail = RunRecord(
            run_id="r-fail", task_id="pop-t1", job_id="j-pop", arm="full", seed=1,
            framework="langgraph", mode="live", status="failed", total_cost_usd=0.02,
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 10, "max_calls": 5},
        )
        r_ok = RunRecord(
            run_id="r-ok", task_id="pop-t1", job_id="j-pop", arm="full", seed=1,
            retry_of_run_id="r-fail", framework="langgraph", mode="live", status="completed",
            quality_composite=0.85, total_cost_usd=0.05, total_tokens=1000, supervision_tokens=100,
            wall_ms=100, compliant_all=1,
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 10, "max_calls": 5},
        )
        r_halt = RunRecord(
            run_id="r-halt", task_id="pop-t1", job_id="j-pop", arm="vanilla_fixed", seed=1,
            framework="langgraph", mode="live", status="halted_budget",
            quality_composite=0.99,  # Must NOT enter quality_composite for non-completed run.
            total_cost_usd=0.02, total_tokens=500, supervision_tokens=0, wall_ms=50, compliant_all=0,
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 10, "max_calls": 5},
        )
        for rec in (r_fail, r_ok, r_halt):
            db.create_run(rec)
        agent = AgentInstanceRecord(
            agent_id="a1", run_id="r-ok", role="researcher", template_id="fast_cheap",
            model="gpt-4o-mini-2024-07-18", temperature=0.0, active_from_step=1,
        )
        db.insert_agent_instance(agent)
        # Budget denial counts toward suppression; cap denial is tracked separately.
        db.insert_replacement_event(
            ReplacementEventRecord(
                event_id="e-bud", run_id="r-ok", step=3, out_agent_id="a1",
                outcome="denied_budget", trigger_dimension="composite", justification="over budget",
            )
        )
        db.insert_replacement_event(
            ReplacementEventRecord(
                event_id="e-cap", run_id="r-ok", step=4, out_agent_id="a1",
                outcome="denied_cap", trigger_dimension="composite", justification="swap cap reached",
            )
        )

        pop = prepare_analysis_population(db, job_id="j-pop")
        assert len(pop) == 2
        full_row = next(row for row in pop if row["arm"] == "full")
        assert full_row["first_attempt_status"] == "failed"
        assert full_row["cumulative_cost_usd"] == pytest.approx(0.07)
        summary = compute_metrics_summary(pop, reference_arm="vanilla_fixed", n_resamples=200)
        assert summary["arms"]["full"]["denominators"]["retried_attempts"] == 1
        assert summary["arms"]["full"]["replacement_suppression_rate"] == 1.0
        assert summary["arms"]["full"]["replacements_denied_other"] == 1
        assert summary["arms"]["vanilla_fixed"]["denominators"]["halted_runs"] == 1
        assert summary["arms"]["vanilla_fixed"]["quality"]["median"] is None
