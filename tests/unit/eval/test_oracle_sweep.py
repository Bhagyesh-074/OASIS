"""Unit tests for oracle sweep algorithms, types, storage, and statistics.

Covers:
- compute_oracle_k hand-computed cases (ties, exact tolerance, even/odd seeds, incomplete tasks)
- JsonlStore round trip with truncated lines & InMemoryStore
- Pearson and Spearman correlation helpers (hand-computed, ties, constant series, < 3 points)
- Estimator evaluation (clamping, exact match rate, size and quality regret)
- Configuration validation (k in 1..5, positive seeds, tolerances)
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from oasis.eval.oracle_sweep import (
    H1_RELATIVE_QUALITY_THRESHOLD,
    ORACLE_TOLERANCE,
    InMemoryStore,
    JsonlStore,
    OracleResult,
    OracleSweepConfig,
    RunResult,
    TaskRef,
    compute_oracle_k,
    evaluate_estimator,
    load_oracle_sweep_config,
    pearson_correlation,
    spearman_correlation,
    summarise,
)

# ============================================================================
# compute_oracle_k Tests
# ============================================================================


def test_compute_oracle_k_standard() -> None:
    """Hand-computed standard case where oracle_k is smaller than best k."""
    results_by_k = {
        1: [0.60, 0.62, 0.64],  # median = 0.62
        2: [0.75, 0.77, 0.76],  # median = 0.76
        3: [0.81, 0.80, 0.82],  # median = 0.81
        4: [0.82, 0.83, 0.81],  # median = 0.82 (best)
        5: [0.81, 0.82, 0.83],  # median = 0.82
    }
    # Tolerance 0.03 -> threshold = 0.82 - 0.03 = 0.79
    # k=3 median is 0.81 >= 0.79, so oracle_k = 3
    res = compute_oracle_k(results_by_k, tolerance=0.03)
    assert res is not None
    assert res.best_median == pytest.approx(0.82)
    assert res.oracle_k == 3
    assert res.medians[1] == pytest.approx(0.62)
    assert res.medians[3] == pytest.approx(0.81)


def test_compute_oracle_k_tie() -> None:
    """When multiple k achieve the identical best quality, smallest k is chosen."""
    results_by_k = {
        1: [0.70, 0.70, 0.70],  # median = 0.70
        2: [0.90, 0.90, 0.90],  # median = 0.90 (tie for best)
        3: [0.85, 0.85, 0.85],  # median = 0.85
        4: [0.90, 0.90, 0.90],  # median = 0.90 (tie for best)
        5: [0.88, 0.88, 0.88],  # median = 0.88
    }
    # With tolerance 0.01, threshold = 0.89. Smallest k meeting it is k=2.
    res = compute_oracle_k(results_by_k, tolerance=0.01)
    assert res is not None
    assert res.oracle_k == 2
    assert res.best_median == pytest.approx(0.90)


def test_compute_oracle_k_exact_tolerance() -> None:
    """A median exactly at best_median - tolerance is inclusive and selected."""
    results_by_k = {
        1: [0.77, 0.77, 0.77],  # median = 0.77 (exactly 0.80 - 0.03)
        2: [0.76, 0.76, 0.76],  # median = 0.76
        3: [0.80, 0.80, 0.80],  # median = 0.80 (best)
    }
    # tolerance = 0.03 -> 0.80 - 0.03 = 0.77. Inclusive epsilon allows k=1.
    res = compute_oracle_k(results_by_k, tolerance=0.03)
    assert res is not None
    assert res.oracle_k == 1
    assert res.best_median == pytest.approx(0.80)


def test_compute_oracle_k_even_seeds() -> None:
    """Even number of seeds takes the mean of the two middle elements."""
    results_by_k = {
        1: [0.70, 0.90],  # median = (0.70 + 0.90) / 2 = 0.80
        2: [0.82, 0.88],  # median = 0.85 (best)
    }
    # tolerance = 0.04 -> threshold = 0.81 -> k=1 (0.80) does not qualify -> k=2
    res_tight = compute_oracle_k(results_by_k, tolerance=0.04, expected_seeds=2)
    assert res_tight is not None
    assert res_tight.oracle_k == 2

    # tolerance = 0.05 -> threshold = 0.80 -> k=1 qualifies
    res_loose = compute_oracle_k(results_by_k, tolerance=0.05, expected_seeds=2)
    assert res_loose is not None
    assert res_loose.oracle_k == 1


def test_compute_oracle_k_odd_seeds() -> None:
    """Odd number of seeds takes the exact middle element."""
    results_by_k = {
        1: [0.50, 0.75, 0.90],  # median = 0.75
        2: [0.80, 0.85, 0.90],  # median = 0.85
    }
    res = compute_oracle_k(results_by_k, tolerance=0.05, expected_seeds=3)
    assert res is not None
    assert res.best_median == pytest.approx(0.85)
    assert res.oracle_k == 2


def test_compute_oracle_k_incomplete_task() -> None:
    """Tasks with fewer seeds than expected or missing configured k return None."""
    # Fewer seeds than expected
    results_incomplete_seeds = {
        1: [0.8, 0.8, 0.8],
        2: [0.85, 0.85],  # only 2 seeds, expected 3
    }
    assert (
        compute_oracle_k(results_incomplete_seeds, tolerance=0.03, expected_seeds=3)
        is None
    )

    # Missing a configured k
    results_missing_k = {
        1: [0.8, 0.8, 0.8],
        2: [0.85, 0.85, 0.85],
    }
    assert (
        compute_oracle_k(
            results_missing_k,
            tolerance=0.03,
            expected_seeds=3,
            k_values=[1, 2, 3, 4, 5],
        )
        is None
    )

    # Empty results
    assert compute_oracle_k({}, tolerance=0.03) is None


# ============================================================================
# SweepStore Tests
# ============================================================================


def test_in_memory_store_operations() -> None:
    """InMemoryStore records runs and returns existing keys."""
    store = InMemoryStore()
    assert store.existing_keys() == set()

    res = RunResult(quality=0.85, cost_usd=0.002, tokens=150, wall_ms=250)
    store.save("task_01", 1, 1, res)

    assert store.existing_keys() == {("task_01", 1, 1)}
    loaded = store.load_all()
    assert loaded[("task_01", 1, 1)] == res


def test_jsonl_store_roundtrip_with_truncated_line(tmp_path: Path) -> None:
    """JsonlStore correctly writes LF rows and skips a truncated/corrupted last line."""
    log_file = tmp_path / "sweep.jsonl"
    store = JsonlStore(log_file)

    r1 = RunResult(quality=0.75, cost_usd=0.01, tokens=500, wall_ms=1000)
    r2 = RunResult(quality=0.85, cost_usd=0.02, tokens=750, wall_ms=1500)

    store.save("task_01", 1, 1, r1)
    store.save("task_01", 2, 1, r2)

    # Simulate an interrupted partial append (truncated line)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write('{"task_id": "task_02", "k": 1, "seed": 1, "quality": 0.90, "co\n')

    # Load back: should recover r1 and r2 and skip the broken line
    loaded = store.load_all()
    assert len(loaded) == 2
    assert loaded[("task_01", 1, 1)] == r1
    assert loaded[("task_01", 2, 1)] == r2
    assert store.existing_keys() == {("task_01", 1, 1), ("task_01", 2, 1)}


# ============================================================================
# Statistics & Correlation Helpers Tests
# ============================================================================


def test_pearson_correlation_known_values() -> None:
    """Test Pearson correlation against perfect positive, negative, and hand-computed."""
    x = [1.0, 2.0, 3.0]
    y = [2.0, 4.0, 6.0]
    assert pearson_correlation(x, y) == pytest.approx(1.0)

    y_inv = [6.0, 4.0, 2.0]
    assert pearson_correlation(x, y_inv) == pytest.approx(-1.0)


def test_pearson_correlation_constant_and_small() -> None:
    """Pearson correlation returns None (not NaN) for constant series or < 3 points."""
    # Constant series (variance is zero)
    assert pearson_correlation([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) is None
    assert pearson_correlation([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None

    # Fewer than 3 points
    assert pearson_correlation([1.0, 2.0], [2.0, 4.0]) is None
    assert pearson_correlation([], []) is None


def test_spearman_correlation_with_ties() -> None:
    """Spearman correlation uses fractional average ranks for tied values."""
    # x has a tie at 2.0: ranks should be [1.0, 2.5, 2.5, 4.0]
    # y: [1.0, 2.0, 3.0, 4.0]
    # Hand-computed: cov = 4.5, var_x = 4.5, var_y = 5.0 -> 4.5 / sqrt(22.5) ≈ 0.9486833
    x = [1.0, 2.0, 2.0, 3.0]
    y = [1.0, 2.0, 3.0, 4.0]
    res = spearman_correlation(x, y)
    assert res is not None
    expected = 4.5 / math.sqrt(4.5 * 5.0)
    assert res == pytest.approx(expected, rel=1e-5)


def test_spearman_correlation_constant_and_small() -> None:
    """Spearman returns None for constant series or < 3 points."""
    assert spearman_correlation([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]) is None
    assert spearman_correlation([1.0, 2.0], [2.0, 3.0]) is None


# ============================================================================
# Estimator Evaluation & Regret Tests (ADR-011)
# ============================================================================


def test_evaluate_estimator_clamping_and_regret() -> None:
    """Test clamping to max configured k, size regret, quality regret, and exact match."""
    oracle = {
        "t1": OracleResult(
            oracle_k=3,
            best_median=0.90,
            medians={1: 0.60, 2: 0.80, 3: 0.88, 4: 0.90, 5: 0.90},
        ),
        "t2": OracleResult(
            oracle_k=5,
            best_median=0.85,
            medians={1: 0.50, 2: 0.60, 3: 0.70, 4: 0.80, 5: 0.85},
        ),
        "t3": OracleResult(
            oracle_k=2,
            best_median=0.80,
            medians={1: 0.70, 2: 0.80, 3: 0.80, 4: 0.80, 5: 0.80},
        ),
    }

    # Predicted MVTS: t1 predicts 6 (exceeds max 5), t2 predicts 5, t3 predicts 1
    predicted = {"t1": 6, "t2": 5, "t3": 1}

    report = evaluate_estimator(predicted, oracle, max_k=5)

    # Clamping: t1 (6 -> 5) is clamped. Total clamped = 1
    assert report.clamped_count == 1
    assert report.task_count == 3

    # Clamped predictions: t1: 5, t2: 5, t3: 1
    # Oracle k:            t1: 3, t2: 5, t3: 2
    # Size regrets:        (5-3)=2, (5-5)=0, (1-2)=-1 -> mean = (2 + 0 - 1) / 3 = 1/3
    assert report.mean_size_regret == pytest.approx(1.0 / 3.0)

    # Quality regrets:
    # t1: best=0.90, median at k=5 is 0.90 -> regret = 0.0
    # t2: best=0.85, median at k=5 is 0.85 -> regret = 0.0
    # t3: best=0.80, median at k=1 is 0.70 -> regret = 0.10
    # Mean quality regret: (0 + 0 + 0.10) / 3 = 0.10 / 3
    assert report.mean_quality_regret == pytest.approx(0.10 / 3.0)

    # Exact match: t2 matches (5 == 5). Rate = 1/3
    assert report.exact_match_rate == pytest.approx(1.0 / 3.0)
    assert report.mean_signed_bias == pytest.approx(1.0 / 3.0)
    assert report.mean_abs_size_error == pytest.approx(1.0)
    assert report.raw_mean_signed_bias == pytest.approx(2.0 / 3.0)
    assert report.raw_mean_abs_size_error == pytest.approx(4.0 / 3.0)
    assert report.clamped_low_count == 0
    assert report.clamped_high_count == 1
    assert report.out_of_range_predictions == {"t1": 6}
    assert report.missing_median_tasks == ()
    assert report.oracle_tolerance == ORACLE_TOLERANCE
    assert ORACLE_TOLERANCE != pytest.approx(1.0 - H1_RELATIVE_QUALITY_THRESHOLD)

    # Properties
    assert report.pearson_correlation == report.pearson
    assert report.spearman_correlation == report.spearman


def test_summarise_rejects_wrong_extra_seeds_extra_k_and_mixed_configs(tmp_path: Path) -> None:
    cfg = OracleSweepConfig(k_values=[1, 2], seeds=[1, 2, 3], tolerance=0.03)
    task = [TaskRef(task_id="t1", split="eval")]

    # Seeds 1, 2, 99 must be rejected when 1, 2, 3 are required.
    wrong = InMemoryStore()
    for k in (1, 2):
        for s in (1, 2, 99):
            wrong.save("t1", k, s, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    with pytest.raises(ValueError, match="Unexpected seed 99"):
        summarise(wrong, task, cfg)

    # Extra seed 4 must not silently alter a median.
    extra = InMemoryStore()
    for k in (1, 2):
        for s in (1, 2, 3, 4):
            extra.save("t1", k, s, RunResult(0.9 if s == 4 else 0.5, 0.01, 100, 10, config_id="cfg-a"))
    with pytest.raises(ValueError, match="Unexpected seed 4"):
        summarise(extra, task, cfg)
    with pytest.raises(ValueError, match="Unexpected extra seeds"):
        compute_oracle_k({1: [0.5, 0.5, 0.5, 0.9]}, tolerance=0.03, expected_seeds=3)

    # Extra k must be rejected.
    extra_k = InMemoryStore()
    for k in (1, 2, 3):
        for s in (1, 2, 3):
            extra_k.save("t1", k, s, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    with pytest.raises(ValueError, match="Unexpected team size k=3"):
        summarise(extra_k, task, cfg)

    # Mixed configurations (including config_id vs None) must be rejected.
    mixed = JsonlStore(tmp_path / "mixed.jsonl")
    mixed.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    mixed.save("t1", 1, 2, RunResult(0.8, 0.01, 100, 10, config_id="cfg-b"))
    mixed.save("t1", 1, 3, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    for s in (1, 2, 3):
        mixed.save("t1", 2, s, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    with pytest.raises(ValueError, match="Mixed configurations"):
        summarise(mixed, task, cfg)

    # Identical config_id round-trips through JsonlStore cleanly.
    clean = JsonlStore(tmp_path / "clean.jsonl")
    for k in (1, 2):
        for s in (1, 2, 3):
            clean.save("t1", k, s, RunResult(0.8 if k == 1 else 0.82, 0.01, 100, 10, config_id="cfg-a"))
    summary = summarise(clean, task, cfg)
    assert summary["t1"].oracle_k == 1 and summary.incomplete == []

    # Duplicate TaskRef in summarise() raises instead of duplicating incomplete.
    with pytest.raises(ValueError, match="Duplicate task_id"):
        summarise(clean, [TaskRef("t1", "eval"), TaskRef("t1", "eval")], cfg)

    # Mixed None vs non-None config_id raises.
    mixed_none = InMemoryStore()
    mixed_none.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id=None))
    mixed_none.save("t1", 1, 2, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    with pytest.raises(ValueError, match="Mixed configurations"):
        summarise(mixed_none, task, cfg)

    # Overwriting a key with a different config_id fails in both InMemoryStore and JsonlStore.
    mem_conflict = InMemoryStore()
    mem_conflict.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    with pytest.raises(ValueError, match="Mixed configurations"):
        mem_conflict.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id="cfg-b"))

    jsonl_conflict = JsonlStore(tmp_path / "conflict.jsonl")
    jsonl_conflict.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    jsonl_conflict.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id="cfg-b"))
    with pytest.raises(ValueError, match="Mixed configurations"):
        jsonl_conflict.load_all()

    # Valid-JSON corrupt record (NaN quality) fails closed instead of being skipped.
    corrupt_path = tmp_path / "corrupt.jsonl"
    corrupt_path.write_text(
        '{"task_id":"t1","k":1,"seed":1,"quality":NaN,"cost_usd":0.01,"tokens":10,"wall_ms":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite number"):
        JsonlStore(corrupt_path).load_all()

    # compute_oracle_k rejects extra k when k_values is provided.
    with pytest.raises(ValueError, match="Unexpected k values"):
        compute_oracle_k(
            {1: [0.8, 0.8, 0.8], 2: [0.8, 0.8, 0.8], 3: [0.9, 0.9, 0.9]},
            tolerance=0.03,
            expected_seeds=3,
            k_values=[1, 2],
        )

    # compute_oracle_k rejects NaN/negative tolerance and non-positive/bool expected_seeds.
    with pytest.raises(ValueError, match="tolerance"):
        compute_oracle_k({1: [0.8, 0.8, 0.8]}, tolerance=float("nan"), expected_seeds=3)
    with pytest.raises(ValueError, match="tolerance"):
        compute_oracle_k({1: [0.8, 0.8, 0.8]}, tolerance=-0.01, expected_seeds=3)
    with pytest.raises(ValueError, match="expected_seeds"):
        compute_oracle_k({1: [0.8]}, tolerance=0.03, expected_seeds=0)
    with pytest.raises(ValueError, match="expected_seeds"):
        compute_oracle_k({1: [0.8]}, tolerance=0.03, expected_seeds=True)

    # Missing seed on a present task stays in summary.incomplete.
    missing_seed = InMemoryStore()
    for s in (1, 2, 3):
        missing_seed.save("t1", 1, s, RunResult(0.8, 0.01, 100, 10, config_id="cfg-a"))
    for s in (1, 2):
        missing_seed.save("t1", 2, s, RunResult(0.85, 0.01, 100, 10, config_id="cfg-a"))
    incomplete_summary = summarise(missing_seed, task, cfg)
    assert "t1" not in incomplete_summary
    assert incomplete_summary.incomplete == ["t1"]

    # Mixed None vs literal "None" config_id formats unambiguously via repr.
    mixed_repr = InMemoryStore()
    mixed_repr.save("t1", 1, 1, RunResult(0.8, 0.01, 100, 10, config_id=None))
    mixed_repr.save("t1", 1, 2, RunResult(0.8, 0.01, 100, 10, config_id="None"))
    with pytest.raises(ValueError, match=r"\[.*'None'.*None.*\]|\[.*None.*'None'.*\]"):
        summarise(mixed_repr, task, cfg)


def test_jsonl_store_and_run_result_reject_bad_types_and_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cost_usd"):
        RunResult(0.8, float("nan"), 10, 1)
    with pytest.raises(ValueError, match="cost_usd"):
        RunResult(0.8, -0.01, 10, 1)
    with pytest.raises(ValueError, match="tokens"):
        RunResult(0.8, 0.01, True, 1)
    with pytest.raises(ValueError, match="tokens"):
        RunResult(0.8, 0.01, -1, 1)
    with pytest.raises(ValueError, match="wall_ms"):
        RunResult(0.8, 0.01, 10, False)
    with pytest.raises(ValueError, match="wall_ms"):
        RunResult(0.8, 0.01, 10, -5)
    with pytest.raises(ValueError, match="config_id"):
        RunResult(0.8, 0.01, 10, 1, config_id="   ")

    bad_rows = [
        ("[1, 2, 3]\n", TypeError, "JSON object"),
        (
            '{"task_id":"t1","k":1,"seed":1,"quality":true,"cost_usd":0.01,"tokens":10,"wall_ms":1}\n',
            TypeError,
            "quality",
        ),
        (
            '{"task_id":"t1","k":true,"seed":1,"quality":0.8,"cost_usd":0.01,"tokens":10,"wall_ms":1}\n',
            TypeError,
            "k must be",
        ),
        (
            '{"task_id":"t1","k":1,"seed":1.9,"quality":0.8,"cost_usd":0.01,"tokens":10,"wall_ms":1}\n',
            TypeError,
            "seed must be",
        ),
        (
            '{"task_id":"t1","k":1,"seed":1,"quality":0.8,"cost_usd":false,"tokens":10,"wall_ms":1}\n',
            TypeError,
            "cost_usd",
        ),
        (
            '{"task_id":"t1","k":1,"seed":1,"quality":0.8,"cost_usd":0.01,"tokens":true,"wall_ms":1}\n',
            TypeError,
            "tokens",
        ),
        (
            '{"task_id":"t1","k":1,"seed":1,"quality":0.8,"cost_usd":0.01,"tokens":10,"wall_ms":true}\n',
            TypeError,
            "wall_ms",
        ),
    ]
    for idx, (line, exc_type, match) in enumerate(bad_rows):
        bad_path = tmp_path / f"bad_{idx}.jsonl"
        bad_path.write_text(line, encoding="utf-8")
        with pytest.raises(exc_type, match=match):
            JsonlStore(bad_path).load_all()


def test_out_of_range_prediction_does_not_count_as_exact_match() -> None:
    oracle = {"t1": OracleResult(oracle_k=5, best_median=0.90, medians={5: 0.90})}
    report = evaluate_estimator({"t1": 6}, oracle, max_k=5)
    assert report.clamped_high_count == 1
    assert report.out_of_range_predictions == {"t1": 6}
    assert report.exact_match_rate == pytest.approx(0.0)


def test_evaluate_estimator_empty_join_opposite_errors_missing_medians_and_low_clamp() -> None:
    oracle = {
        "t1": OracleResult(oracle_k=3, best_median=0.90, medians={1: 0.50, 3: 0.90, 5: 0.90}),
        "t2": OracleResult(oracle_k=3, best_median=0.90, medians={1: 0.50, 3: 0.90, 5: 0.90}),
    }
    # Empty join keeps every metric undefined (None), never 0.0.
    empty = evaluate_estimator({"other": 2}, oracle)
    assert empty.task_count == 0
    assert empty.mean_size_regret is None
    assert empty.mean_signed_bias is None
    assert empty.mean_abs_size_error is None
    assert empty.mean_quality_regret is None
    assert empty.exact_match_rate is None

    # Opposite errors (-2 and +2) cancel in signed bias but NOT in absolute size error.
    opp = evaluate_estimator({"t1": 1, "t2": 5}, oracle)
    assert opp.mean_signed_bias == pytest.approx(0.0)
    assert opp.mean_abs_size_error == pytest.approx(2.0)
    assert opp.exact_match_rate == pytest.approx(0.0)

    # Out-of-range low (0) and high (7) predictions are both clamped and reported;
    # missing median at k=2 stays undefined instead of becoming 0.0.
    missing_med = evaluate_estimator(
        {"t1": 0, "t2": 7},
        {
            "t1": OracleResult(oracle_k=3, best_median=0.90, medians={3: 0.90}),
            "t2": OracleResult(oracle_k=3, best_median=0.90, medians={3: 0.90}),
        },
        max_k=5,
    )
    assert missing_med.clamped_low_count == 1
    assert missing_med.clamped_high_count == 1
    assert missing_med.clamped_count == 2
    assert missing_med.out_of_range_predictions == {"t1": 0, "t2": 7}
    assert missing_med.missing_median_tasks == ("t1", "t2")
    assert missing_med.mean_quality_regret is None

    # Explicit medians mapping is authoritative (no silent fallback to orc.medians),
    # and partial missing medians average only present entries.
    partial_med = evaluate_estimator(
        {"t1": 2, "t2": 2},
        {
            "t1": OracleResult(oracle_k=3, best_median=0.90, medians={2: 0.80, 3: 0.90}),
            "t2": OracleResult(oracle_k=3, best_median=0.90, medians={2: 0.50, 3: 0.90}),
        },
        medians={"t1": {2: 0.85}, "t2": {3: 0.90}},
        max_k=5,
    )
    assert partial_med.missing_median_tasks == ("t2",)
    assert partial_med.mean_quality_regret == pytest.approx(0.05)


# ============================================================================
# Configuration Validation Tests (FR-3, NFR-3)
# ============================================================================


def test_oracle_sweep_config_validation() -> None:
    """Config enforces k between 1 and 5, positive seeds, and valid numeric bounds."""
    # Valid default config
    cfg = OracleSweepConfig()
    assert cfg.k_values == [1, 2, 3, 4, 5]
    assert cfg.seeds == [1, 2, 3]
    assert cfg.tolerance == 0.03

    # k outside 1..5 raises ValueError per SQLite DB check constraint
    with pytest.raises(ValueError, match="k must be between 1 and 5"):
        OracleSweepConfig(k_values=[1, 2, 6])

    # Empty k_values
    with pytest.raises(ValueError, match="k_values must not be empty"):
        OracleSweepConfig(k_values=[])

    # Non-positive seed
    with pytest.raises(ValueError, match="seeds must be positive"):
        OracleSweepConfig(seeds=[0, 1])

    # Duplicate seeds/k rejected
    with pytest.raises(ValueError, match="duplicates"):
        OracleSweepConfig(seeds=[1, 1, 2])
    with pytest.raises(ValueError, match="duplicates"):
        OracleSweepConfig(k_values=[1, 1, 2])

    # Negative, NaN and bool tolerance
    with pytest.raises(ValueError):
        OracleSweepConfig(tolerance=-0.01)
    with pytest.raises(ValueError, match="tolerance"):
        OracleSweepConfig(tolerance=float("nan"))
    with pytest.raises(ValueError):
        OracleSweepConfig(tolerance=True)
    # bool rejected in k_values and seeds (strict Pydantic rejects too)
    with pytest.raises(ValueError):
        OracleSweepConfig(k_values=[True])
    with pytest.raises(ValueError):
        OracleSweepConfig(seeds=[True])


def test_load_oracle_sweep_config_file(tmp_path: Path) -> None:
    """Config loads accurately from YAML file."""
    yaml_path = tmp_path / "custom_sweep.yaml"
    yaml_path.write_text(
        "k_values: [1, 2, 3]\nseeds: [10, 20]\ntolerance: 0.05\ntranche_size: 5\nconcurrency: 2\nmax_retries: 1\n",
        encoding="utf-8",
    )
    loaded = load_oracle_sweep_config(yaml_path)
    assert loaded.k_values == [1, 2, 3]
    assert loaded.seeds == [10, 20]
    assert loaded.tolerance == 0.05
    assert loaded.tranche_size == 5
    assert loaded.concurrency == 2
    assert loaded.max_retries == 1
