"""OASIS Evaluation, statistical analysis, and benchmark runner package."""

from typing import TYPE_CHECKING, Any

from oasis.eval.stats import (
    bootstrap_ci,
    compute_metrics_summary,
    compute_recall_by_type_and_severity,
    holm_bonferroni,
    rank_biserial_effect_size,
    wilcoxon_paired_test,
)

__all__ = [
    "BenchmarkRunner",
    "bootstrap_ci",
    "compute_metrics_summary",
    "compute_recall_by_type_and_severity",
    "holm_bonferroni",
    "load_budget_profile",
    "rank_biserial_effect_size",
    "wilcoxon_paired_test",
]

if TYPE_CHECKING:
    from oasis.eval.runner import BenchmarkRunner, load_budget_profile


def __getattr__(name: str) -> Any:
    """Allow API schemas to import the study registry before the runner imports API routes."""
    if name in ("BenchmarkRunner", "load_budget_profile"):
        from oasis.eval import runner

        return getattr(runner, name)
    raise AttributeError(name)
