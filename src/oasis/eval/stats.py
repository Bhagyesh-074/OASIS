"""Statistical protocol and significance testing module (FR-29, TESTING.md).

Implements:
- 10,000-resample percentile bootstrap 95% confidence intervals.
- Paired Wilcoxon signed-rank tests across tasks against a reference arm.
- Rank-biserial effect sizes for paired non-parametric differences.
- Holm-Bonferroni step-down correction for family-wise multiple testing.
- Disaggregated failure detection recall by failure_type and severity.
- Aggregate metrics summary table generator for benchmark jobs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from oasis.eval.manifest import manifest_provenance, require_homogeneous_provenance
from oasis.eval.study_design import DESIGN, Factor

if TYPE_CHECKING:
    from oasis.db.models import Database

FACTORIAL_CONTRASTS: tuple[tuple[str, tuple[Factor, ...]], ...] = (
    ("sizing_x_adaptation", ("sizing", "adaptation")),
    ("sizing_x_intervention", ("sizing", "intervention")),
    ("adaptation_x_intervention", ("adaptation", "intervention")),
    ("sizing_x_adaptation_x_intervention", ("sizing", "adaptation", "intervention")),
)

METRIC_UNITS: dict[str, str] = {
    "quality_composite": "quality_points",
    "total_cost_usd": "usd",
    "total_tokens": "tokens",
    "wall_ms": "ms",
}


def bootstrap_ci(
    data: Sequence[float] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.median,
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap point estimate and confidence interval.

    Parameters
    ----------
    data:
        1D sequence of numerical observations.
    stat_fn:
        Statistic function applied to each resample (default: np.median).
    confidence:
        Confidence level in (0, 1) (default: 0.95 for 95% CI).
    n_resamples:
        Number of bootstrap iterations (default: 10,000 per TESTING.md).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple[float, float, float]
        (point_estimate, ci_lower, ci_upper)
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Bootstrap observations must be one-dimensional")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if np.isinf(arr).any():
        raise ValueError("Bootstrap observations must not contain infinity")
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    if len(arr) == 1:
        val = float(arr[0])
        return val, val, val

    point_est = float(stat_fn(arr))

    # All identical values case
    if np.all(arr == arr[0]):
        return point_est, point_est, point_est

    rng = np.random.default_rng(seed)
    # Generate bootstrap replicates efficiently with vectorized sampling
    resamples = rng.choice(arr, size=(n_resamples, len(arr)), replace=True)
    resample_stats = np.apply_along_axis(stat_fn, 1, resamples)
    if not np.isfinite(resample_stats).all():
        raise ValueError("stat_fn must return finite values for bootstrap samples")

    alpha = 1.0 - confidence
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    ci_lower = float(np.percentile(resample_stats, lower_pct))
    ci_upper = float(np.percentile(resample_stats, upper_pct))

    return point_est, ci_lower, ci_upper


def wilcoxon_paired_test(
    sample_a: Sequence[float] | np.ndarray,
    sample_b: Sequence[float] | np.ndarray,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Compute paired Wilcoxon signed-rank test across tasks.

    Parameters
    ----------
    sample_a, sample_b:
        Paired observation vectors of equal length.
    alternative:
        'two-sided', 'greater', or 'less'.

    Returns
    -------
    tuple[float, float]
        (statistic, p_value)
    """
    arr_a = np.asarray(sample_a, dtype=float)
    arr_b = np.asarray(sample_b, dtype=float)

    if len(arr_a) != len(arr_b):
        raise ValueError(
            f"Paired samples must have identical length: {len(arr_a)} != {len(arr_b)}"
        )
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("Paired samples must be one-dimensional")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported Wilcoxon alternative: {alternative!r}")
    if np.isinf(arr_a).any() or np.isinf(arr_b).any():
        raise ValueError("Paired samples must not contain infinity")

    # Filter out pairs with NaNs
    valid = ~(np.isnan(arr_a) | np.isnan(arr_b))
    a_valid = arr_a[valid]
    b_valid = arr_b[valid]

    diffs = a_valid - b_valid
    non_zero = diffs[diffs != 0]

    # If no non-zero differences or fewer than 2 pairs, difference is null
    if len(non_zero) == 0:
        return 0.0, 1.0

    res = stats.wilcoxon(a_valid, b_valid, alternative=alternative)
    return float(res.statistic), float(res.pvalue)


def rank_biserial_effect_size(
    sample_a: Sequence[float] | np.ndarray,
    sample_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute rank-biserial correlation effect size for paired samples.

    Effect size: r = (W+ - W-) / (W+ + W-) in [-1.0, 1.0].
    """
    arr_a = np.asarray(sample_a, dtype=float)
    arr_b = np.asarray(sample_b, dtype=float)

    if len(arr_a) != len(arr_b):
        raise ValueError("Samples must have equal length for paired effect size")
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("Paired samples must be one-dimensional")
    if np.isinf(arr_a).any() or np.isinf(arr_b).any():
        raise ValueError("Paired samples must not contain infinity")

    valid = ~(np.isnan(arr_a) | np.isnan(arr_b))
    diffs = arr_a[valid] - arr_b[valid]
    non_zero = diffs[diffs != 0]
    if len(non_zero) == 0:
        return 0.0

    abs_diffs = np.abs(non_zero)
    ranks = stats.rankdata(abs_diffs)

    w_plus = float(np.sum(ranks[non_zero > 0]))
    w_minus = float(np.sum(ranks[non_zero < 0]))
    total = w_plus + w_minus

    if total == 0:
        return 0.0
    return (w_plus - w_minus) / total


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values.

    Preserves original sequence ordering in output.
    """
    m = len(p_values)
    if m == 0:
        return []
    if any(not np.isfinite(p) or p < 0.0 or p > 1.0 for p in p_values):
        raise ValueError("p-values must be finite values between 0 and 1")
    if m == 1:
        return [float(p_values[0])]

    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted: list[tuple[int, float]] = []

    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        multiplier = m - rank
        raw_adj = min(1.0, p_val * multiplier)
        adj_val = max(running_max, raw_adj)
        running_max = adj_val
        adjusted.append((orig_idx, min(1.0, adj_val)))

    # Restore original ordering
    adjusted.sort(key=lambda x: x[0])
    return [adj[1] for adj in adjusted]


def compute_recall_by_type_and_severity(
    records: Sequence[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute detection recall disaggregated by failure_type and severity.

    TESTING.md: 'Recall is always reported per failure type and severity,
    never aggregated alone'.
    """
    if not records:
        return {}

    df = pd.DataFrame(records)
    if (
        "failure_type" not in df.columns
        or "severity" not in df.columns
        or "detected" not in df.columns
    ):
        raise ValueError("Each detection record needs failure_type, severity, and detected")
    if not df["detected"].isin([True, False, 0, 1]).all():
        raise ValueError("detected values must be boolean or 0/1")

    grouped = (
        df.groupby(["failure_type", "severity"])["detected"]
        .agg(["sum", "count"])
        .reset_index()
    )
    result: dict[str, dict[str, float]] = {}

    for _, row in grouped.iterrows():
        ftype = str(row["failure_type"])
        sev = str(row["severity"])
        recall = float(row["sum"]) / float(row["count"]) if row["count"] > 0 else 0.0

        if ftype not in result:
            result[ftype] = {}
        result[ftype][sev] = round(recall, 4)

    return result


def _ci_summary(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int,
    seed: int,
    decimals: int,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"median": None, "ci_95": [None, None], "n": 0}
    med, low, high = bootstrap_ci(arr, stat_fn=np.median, n_resamples=n_resamples, seed=seed)
    return {
        "median": round(med, decimals),
        "ci_95": [round(low, decimals), round(high, decimals)],
        "n": len(arr),
    }


def prepare_analysis_population(
    db: Database,
    *,
    job_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build the single analysis population shared by API, CLI, and figures.

    Preserves completed, halted, failed, and cancelled runs while collapsing
    retry chains to the first valid completion (or latest terminal attempt if
    none completed) per (job_id, task_id, arm, seed, framework, oracle_k,
    condition). Active queued/running attempts are excluded.
    """
    runs = sorted(db.list_runs(job_id=job_id), key=lambda r: (r.started_at or "", r.run_id))
    grouped: dict[tuple[Any, ...], list[Any]] = {}
    for run in runs:
        if run.status in ("queued", "running"):
            continue
        cond = run.memory_scope.condition if run.memory_scope is not None else "cold"
        cell_key = (
            run.job_id,
            run.task_id,
            run.arm,
            run.seed,
            run.framework,
            run.oracle_k,
            cond,
        )
        grouped.setdefault(cell_key, []).append(run)

    population: list[dict[str, Any]] = []
    for attempts in grouped.values():
        completed = [r for r in attempts if r.status == "completed"]
        selected = completed[0] if completed else attempts[-1]
        budget_dict = (
            json.loads(selected.budget_json)
            if isinstance(selected.budget_json, str)
            else selected.budget_json
        )
        replacements = db.get_replacement_events(selected.run_id)
        exec_swaps = sum(1 for ev in replacements if ev.outcome == "executed")
        denied_budget = sum(1 for ev in replacements if ev.outcome == "denied_budget")
        denied_other = sum(
            1 for ev in replacements if ev.outcome in ("denied_cap", "denied_exhausted", "unsupported_adapter")
        )
        pending_swaps = sum(1 for ev in replacements if ev.outcome == "pending")
        cancelled_swaps = sum(1 for ev in replacements if ev.outcome == "cancelled")

        population.append({
            "run_id": selected.run_id,
            "task_id": selected.task_id,
            "job_id": selected.job_id,
            "arm": selected.arm,
            "seed": selected.seed,
            "framework": selected.framework,
            "status": selected.status,
            "quality_composite": selected.quality_composite if selected.status == "completed" else None,
            "total_cost_usd": selected.total_cost_usd,
            "total_tokens": selected.total_tokens,
            "wall_ms": selected.wall_ms,
            "supervision_tokens": selected.supervision_tokens,
            "supervision_cost_usd": selected.supervision_cost_usd,
            "compliant_all": selected.compliant_all or 0,
            "replacements": exec_swaps,
            "replacements_denied": denied_budget,
            "replacements_denied_budget": denied_budget,
            "replacements_denied_other": denied_other,
            "replacements_pending": pending_swaps,
            "replacements_cancelled": cancelled_swaps,
            "retried_attempts": sum(1 for r in attempts if r.retry_of_run_id is not None),
            "first_attempt_status": attempts[0].status,
            "cumulative_cost_usd": sum(float(r.total_cost_usd) for r in attempts),
            "provenance_class": manifest_provenance(selected.manifest),
            "budget": budget_dict,
        })

    return population


def aggregate_task_medians(
    runs: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    expected_seeds: Sequence[int] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, int]]]:
    """Aggregate repeated seed measurements within (arm, task_id) via median.

    Rejects duplicate (arm, task_id, seed) observations. When ``expected_seeds``
    is provided, only tasks with finite values across every expected seed enter
    the returned map; incomplete tasks are counted under ``missing_counts``.
    """
    seen_keys: set[tuple[str, str, int]] = set()
    by_arm_task: dict[str, dict[str, dict[int, float]]] = {}
    all_tasks_by_arm: dict[str, set[str]] = {}
    req_seeds = set(expected_seeds) if expected_seeds is not None else None

    for row in runs:
        arm = str(row["arm"])
        task_id = str(row["task_id"])
        seed = row["seed"]
        if type(seed) is not int:
            raise TypeError(f"seed must be an integer, got {seed!r}")
        key = (arm, task_id, seed)
        if key in seen_keys:
            raise ValueError(f"Arm {arm!r} contains duplicate task/seed observations ({task_id!r}, {seed})")
        seen_keys.add(key)
        all_tasks_by_arm.setdefault(arm, set()).add(task_id)

        if metric == "quality_composite" and row.get("status", "completed") != "completed":
            continue
        raw = row.get(metric)
        if raw is None or isinstance(raw, bool):
            continue
        value = float(raw)
        if not math.isfinite(value):
            continue
        if req_seeds is not None and seed not in req_seeds:
            continue
        by_arm_task.setdefault(arm, {}).setdefault(task_id, {})[seed] = value

    medians: dict[str, dict[str, float]] = {}
    missing_counts: dict[str, dict[str, int]] = {}

    for arm, tasks in sorted(all_tasks_by_arm.items()):
        arm_medians: dict[str, float] = {}
        incomplete = 0
        for tid in sorted(tasks):
            seed_map = by_arm_task.get(arm, {}).get(tid, {})
            if not seed_map:
                incomplete += 1
                continue
            if req_seeds is not None and set(seed_map.keys()) != req_seeds:
                incomplete += 1
                continue
            arm_medians[tid] = float(np.median(list(seed_map.values())))
        medians[arm] = arm_medians
        missing_counts[arm] = {"complete_tasks": len(arm_medians), "incomplete_tasks": incomplete}

    return medians, missing_counts


def compute_paired_comparison(
    arm_values: Mapping[str, float],
    ref_values: Mapping[str, float],
    *,
    unit: str,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Task-paired median difference, 95% bootstrap CI, Wilcoxon test, and effect size."""
    shared = sorted(set(arm_values) & set(ref_values))
    all_tasks = sorted(set(arm_values) | set(ref_values))
    incomplete = len(all_tasks) - len(shared)
    if not shared:
        return {
            "unit": unit,
            "complete_pairs": 0,
            "incomplete_pairs": incomplete,
            "ties": 0,
            "nonzero_pairs": 0,
            "median_diff": None,
            "diff_ci_95": [None, None],
            "wilcoxon_statistic": None,
            "wilcoxon_p_value": None,
            "effect_size": None,
            "effect_unit": "rank_biserial",
        }

    a = np.array([arm_values[tid] for tid in shared], dtype=float)
    b = np.array([ref_values[tid] for tid in shared], dtype=float)
    diffs = a - b
    ties = int(np.sum(diffs == 0.0))
    nonzero = int(len(diffs) - ties)
    med_diff, ci_low, ci_high = bootstrap_ci(
        diffs, stat_fn=np.median, n_resamples=n_resamples, seed=seed,
    )
    stat_val, p_val = wilcoxon_paired_test(a, b)
    effect = rank_biserial_effect_size(a, b)
    return {
        "unit": unit,
        "complete_pairs": len(shared),
        "incomplete_pairs": incomplete,
        "ties": ties,
        "nonzero_pairs": nonzero,
        "median_diff": round(med_diff, 6),
        "diff_ci_95": [round(ci_low, 6), round(ci_high, 6)],
        "wilcoxon_statistic": round(stat_val, 6),
        "wilcoxon_p_value": round(p_val, 6),
        "effect_size": round(effect, 4),
        "effect_unit": "rank_biserial",
    }


def compute_factorial_interactions(
    runs: Sequence[Mapping[str, Any]],
    *,
    metric: str = "quality_composite",
    expected_seeds: Sequence[int] | None = None,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute the four planned factorial interaction contrasts across tasks.

    Requires all eight factorial cell medians per task, uses DESIGN.interaction,
    and applies Holm-Bonferroni correction across the four contrasts as one family.
    """
    unit = METRIC_UNITS.get(metric, metric)
    medians, _ = aggregate_task_medians(runs, metric=metric, expected_seeds=expected_seeds)
    factorial_arms = tuple(DESIGN.factorial.keys())
    all_tasks = sorted({tid for arm in factorial_arms for tid in medians.get(arm, {})})
    complete_tasks = [
        tid for tid in all_tasks if all(tid in medians.get(arm, {}) for arm in factorial_arms)
    ]
    incomplete_tasks = len(all_tasks) - len(complete_tasks)

    contrasts: dict[str, dict[str, Any]] = {}
    raw_p: list[tuple[str, float]] = []
    zeros = np.zeros(len(complete_tasks), dtype=float)

    for name, factors in FACTORIAL_CONTRASTS:
        if not complete_tasks:
            contrasts[name] = {
                "factors": list(factors),
                "unit": unit,
                "complete_tasks": 0,
                "incomplete_tasks": incomplete_tasks,
                "ties": 0,
                "nonzero_pairs": 0,
                "median_contrast": None,
                "ci_95": [None, None],
                "wilcoxon_p_value": None,
                "holm_adjusted_p_value": None,
                "effect_size": None,
                "effect_unit": "rank_biserial",
            }
            continue
        vals = np.array(
            [
                DESIGN.interaction({arm: medians[arm][tid] for arm in factorial_arms}, factors)
                for tid in complete_tasks
            ],
            dtype=float,
        )
        ties = int(np.sum(vals == 0.0))
        nonzero = int(len(vals) - ties)
        med, low, high = bootstrap_ci(vals, stat_fn=np.median, n_resamples=n_resamples, seed=seed)
        _, p_val = wilcoxon_paired_test(vals, zeros)
        effect = rank_biserial_effect_size(vals, zeros)
        contrasts[name] = {
            "factors": list(factors),
            "unit": unit,
            "complete_tasks": len(complete_tasks),
            "incomplete_tasks": incomplete_tasks,
            "ties": ties,
            "nonzero_pairs": nonzero,
            "median_contrast": round(med, 6),
            "ci_95": [round(low, 6), round(high, 6)],
            "wilcoxon_p_value": round(p_val, 6),
            "holm_adjusted_p_value": None,
            "effect_size": round(effect, 4),
            "effect_unit": "rank_biserial",
        }
        raw_p.append((name, p_val))

    if raw_p:
        adj_p = holm_bonferroni([p for _, p in raw_p])
        for (name, _), adj in zip(raw_p, adj_p, strict=True):
            contrasts[name]["holm_adjusted_p_value"] = round(adj, 6)

    return {
        "metric": metric,
        "unit": unit,
        "complete_tasks": len(complete_tasks),
        "incomplete_tasks": incomplete_tasks,
        "contrasts": contrasts,
    }


def compute_metrics_summary(
    runs: Sequence[Mapping[str, Any]],
    reference_arm: str = "vanilla_fixed",
    n_resamples: int = 10000,
    *,
    expected_seeds: Sequence[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute task-paired aggregate metrics table shared by API, CLI, and figures.

    Aggregates repeated seeds within (arm, task_id) via median before pairing
    tasks against ``reference_arm``. Preserves failures and halts in
    denominators, keeps undefined rates/medians as None, and applies separate
    Holm-Bonferroni families across quality, cost, tokens, and interactions.
    """
    if not runs:
        return {
            "analysis_unit": "task",
            "provenance_class": None,
            "arms": {},
            "reference_arm": reference_arm,
            "interactions": {},
        }

    present_prov = any("provenance_class" in row for row in runs)
    resolved_prov = (
        require_homogeneous_provenance(
            [row.get("provenance_class") for row in runs],
            context="metrics summary",
        )
        if present_prov
        else None
    )

    df = pd.DataFrame(runs)
    if "arm" not in df.columns:
        return {
            "analysis_unit": "task",
            "provenance_class": resolved_prov,
            "arms": {},
            "reference_arm": reference_arm,
            "interactions": {},
        }

    has_task_seed = "task_id" in df.columns and "seed" in df.columns
    if has_task_seed:
        for arm in sorted(df["arm"].unique().tolist()):
            arm_df = df[df["arm"] == arm]
            if arm_df.duplicated(["task_id", "seed"]).any():
                raise ValueError(f"Arm {arm!r} contains duplicate task/seed observations")

    task_medians: dict[str, dict[str, dict[str, float]]] = {}
    task_missing: dict[str, dict[str, dict[str, int]]] = {}
    if has_task_seed:
        for metric in ("quality_composite", "total_cost_usd", "total_tokens", "wall_ms"):
            if metric in df.columns:
                task_medians[metric], task_missing[metric] = aggregate_task_medians(
                    runs, metric=metric, expected_seeds=expected_seeds,
                )

    arms = sorted(df["arm"].unique().tolist())
    summary: dict[str, Any] = {
        "analysis_unit": "task",
        "provenance_class": resolved_prov,
        "reference_arm": reference_arm,
        "arms": {},
        "comparisons": {"quality_composite": {}, "total_cost_usd": {}, "total_tokens": {}},
        "interactions": {},
    }

    factorial_set = set(DESIGN.factorial.keys())
    holm_families: dict[str, list[tuple[str, float]]] = {
        "quality_composite": [],
        "total_cost_usd": [],
        "total_tokens": [],
    }
    exploratory_holm_families: dict[str, list[tuple[str, float]]] = {
        "quality_composite": [],
        "total_cost_usd": [],
        "total_tokens": [],
    }

    for arm in arms:
        arm_df = df[df["arm"] == arm]
        total_runs = len(arm_df)
        statuses = (
            arm_df["status"].fillna("completed")
            if "status" in arm_df.columns
            else pd.Series(["completed"] * total_runs)
        )
        completed_runs = int((statuses == "completed").sum())
        halted_runs = int((statuses == "halted_budget").sum())
        failed_runs = int((statuses == "failed").sum())
        cancelled_runs = int((statuses == "cancelled").sum())

        def _endpoint_vals(metric: str, _arm: str = arm, _df: pd.DataFrame = arm_df) -> np.ndarray:
            if has_task_seed and metric in task_medians:
                return np.array(list(task_medians[metric].get(_arm, {}).values()), dtype=float)
            if metric not in _df.columns:
                return np.array([], dtype=float)
            if metric == "quality_composite" and "status" in _df.columns:
                return np.asarray(_df.loc[_df["status"] == "completed", metric].dropna(), dtype=float)
            return np.asarray(_df[metric].dropna(), dtype=float)

        q_summary = _ci_summary(_endpoint_vals("quality_composite"), n_resamples=n_resamples, seed=seed, decimals=4)
        c_summary = _ci_summary(_endpoint_vals("total_cost_usd"), n_resamples=n_resamples, seed=seed, decimals=4)
        t_summary = _ci_summary(_endpoint_vals("total_tokens"), n_resamples=n_resamples, seed=seed, decimals=1)
        w_summary = _ci_summary(_endpoint_vals("wall_ms"), n_resamples=n_resamples, seed=seed, decimals=1)

        # Supervision share excludes zero-token runs (never divide by 1 as a fake denominator).
        if "supervision_tokens" in arm_df.columns and "total_tokens" in arm_df.columns:
            pos_tokens = arm_df[arm_df["total_tokens"] > 0]
            sup_vals = (pos_tokens["supervision_tokens"] / pos_tokens["total_tokens"]).dropna().to_numpy(dtype=float)
        else:
            sup_vals = np.array([], dtype=float)
        sup_summary = _ci_summary(sup_vals, n_resamples=n_resamples, seed=seed, decimals=4)

        compliant_count = int(arm_df["compliant_all"].sum()) if "compliant_all" in arm_df.columns else 0
        compliance_rate = compliant_count / total_runs if total_runs > 0 else None

        replacements = int(arm_df["replacements"].sum()) if "replacements" in arm_df.columns else 0
        denied_col = (
            "replacements_denied_budget"
            if "replacements_denied_budget" in arm_df.columns
            else "replacements_denied"
        )
        denials = int(arm_df[denied_col].sum()) if denied_col in arm_df.columns else 0
        denied_other = (
            int(arm_df["replacements_denied_other"].sum())
            if "replacements_denied_other" in arm_df.columns
            else 0
        )
        total_attempts = replacements + denials
        suppression_rate: float | None = (
            round(denials / total_attempts, 4) if total_attempts > 0 else None
        )

        p_val: float | None = None
        effect_size: float | None = None
        q_comp: dict[str, Any] | None = None
        if has_task_seed and reference_arm in arms and arm != reference_arm:
            for metric in ("quality_composite", "total_cost_usd", "total_tokens"):
                if metric not in task_medians:
                    continue
                comp = compute_paired_comparison(
                    task_medians[metric].get(arm, {}),
                    task_medians[metric].get(reference_arm, {}),
                    unit=METRIC_UNITS[metric],
                    n_resamples=n_resamples,
                    seed=seed,
                )
                summary["comparisons"][metric][arm] = comp
                if comp["wilcoxon_p_value"] is not None:
                    target_family = (
                        holm_families[metric]
                        if arm in factorial_set
                        else exploratory_holm_families[metric]
                    )
                    target_family.append((arm, float(comp["wilcoxon_p_value"])))
                if metric == "quality_composite":
                    q_comp = comp
                    p_val = comp["wilcoxon_p_value"]
                    effect_size = comp["effect_size"]

        summary["arms"][arm] = {
            "total_runs": total_runs,
            "denominators": {
                "scheduled_runs": total_runs,
                "completed_runs": completed_runs,
                "halted_runs": halted_runs,
                "failed_runs": failed_runs,
                "cancelled_runs": cancelled_runs,
                "retried_attempts": (
                    int(arm_df["retried_attempts"].sum())
                    if "retried_attempts" in arm_df.columns
                    else 0
                ),
                "complete_pairs": q_comp["complete_pairs"] if q_comp is not None else 0,
                "incomplete_pairs": q_comp["incomplete_pairs"] if q_comp is not None else 0,
                "ties": q_comp["ties"] if q_comp is not None else 0,
                "nonzero_pairs": q_comp["nonzero_pairs"] if q_comp is not None else 0,
                "quality_tasks": task_missing.get("quality_composite", {}).get(arm, {}),
            },
            "quality": {"median": q_summary["median"], "ci_95": q_summary["ci_95"]},
            "cost_usd": {"median": c_summary["median"], "ci_95": c_summary["ci_95"]},
            "tokens": {"median": t_summary["median"], "ci_95": t_summary["ci_95"]},
            "wall_ms": {"median": w_summary["median"], "ci_95": w_summary["ci_95"]},
            "supervision_share": {"median": sup_summary["median"], "ci_95": sup_summary["ci_95"]},
            "compliance_rate": round(compliance_rate, 4) if compliance_rate is not None else None,
            "replacements": replacements,
            "replacements_denied": denials,
            "replacements_denied_other": denied_other,
            "replacement_suppression_rate": suppression_rate,
            "median_quality_diff": q_comp["median_diff"] if q_comp is not None else None,
            "wilcoxon_p_value": round(p_val, 6) if p_val is not None else None,
            "effect_size": round(effect_size, 4) if effect_size is not None else None,
            "effect_unit": "rank_biserial" if effect_size is not None else None,
            "holm_adjusted_p_value": None,
        }

    # Separate Holm-Bonferroni correction families for factorial vs exploratory arms,
    # and separately across quality, cost, and tokens (EXPERIMENT_DESIGN.md).
    for families in (holm_families, exploratory_holm_families):
        for metric, entries in families.items():
            if not entries:
                continue
            adj_p = holm_bonferroni([p for _, p in entries])
            for (arm, _), adj in zip(entries, adj_p, strict=True):
                rounded = round(adj, 6)
                summary["comparisons"][metric][arm]["holm_adjusted_p_value"] = rounded
                if metric == "quality_composite":
                    summary["arms"][arm]["holm_adjusted_p_value"] = rounded

    if has_task_seed and set(DESIGN.factorial).issubset(set(arms)):
        for metric in ("quality_composite", "total_cost_usd", "total_tokens"):
            if metric in df.columns:
                summary["interactions"][metric] = compute_factorial_interactions(
                    runs, metric=metric, expected_seeds=expected_seeds,
                    n_resamples=n_resamples, seed=seed,
                )

    return summary
