"""Step 51 performance protocol tests: 50 repeats, decomposition, NFR-1, and H6 separation."""

from __future__ import annotations

import math
import tracemalloc
from pathlib import Path

import pytest

from oasis.eval.manifest import (
    ManifestValidationError,
    ProvenanceMixingError,
    validate_result_file,
)
from oasis.eval.overhead import (
    DEFAULT_TOLERANCE_MS,
    H6_TOKEN_SHARE_LIMIT,
    NFR1_COMPUTE_LIMIT_MS,
    OverheadSample,
    decompose_overhead,
    evaluate_token_share_hypothesis,
    export_overhead_report,
    host_profile,
    run_overhead_protocol,
    summarise_samples,
)


def test_50_repeat_overhead_protocol_and_export(tmp_path: Path) -> None:
    report = run_overhead_protocol(repeats=50, warmup=2, tolerance_ms=DEFAULT_TOLERANCE_MS)
    assert report["protocol"] == "step51-overhead-v1"
    assert report["provenance_class"] == "synthetic"
    assert report["nfr1_limit_ms"] == NFR1_COMPUTE_LIMIT_MS
    assert report["tolerance_ms"] == DEFAULT_TOLERANCE_MS

    prof = report["host_profile"]
    assert prof["python_version"]
    assert prof["platform"]
    assert isinstance(prof["cpu_count"], int) and prof["cpu_count"] >= 1

    for name in ("baseline", "worst_case_full"):
        sc = report["scenarios"][name]
        assert sc["repeats"] == 50
        assert len(sc["samples"]) == 50
        assert sc["passes_with_tolerance"] is True, (
            f"{name} median supervisor_compute_ms={sc['median_supervisor_compute_ms']} "
            f">= {NFR1_COMPUTE_LIMIT_MS} + {DEFAULT_TOLERANCE_MS}"
        )
        for metric_key in (
            "supervisor_compute_ms",
            "productive_latency_ms",
            "judge_latency_ms",
            "bookkeeping_ms",
            "end_to_end_wall_ms",
            "cpu_time_ms",
            "peak_memory_bytes",
            "supervision_tokens",
            "total_tokens",
        ):
            m = sc["metrics"][metric_key]
            assert m["n"] == 50
            assert len(m["raw"]) == 50
            assert math.isfinite(m["median"]) and m["median"] >= 0.0

    # Synthetic benchmark must never claim a live H6 token-share verdict, and reports real sample count.
    assert report["tracemalloc_mode"] == "isolated"
    assert report["h6_token_share"]["live_eligible"] is False
    assert report["h6_token_share"]["status"] == "not_evaluated_non_live"
    assert report["h6_token_share"]["scheduled_count"] == 100
    assert report["h6_token_share"]["passes_limit"] is None

    # Export binds a validated Step 47 manifest sidecar and rejects invalid provenance_class.
    with pytest.raises(ManifestValidationError):
        export_overhead_report(tmp_path / "bad.json", {"provenance_class": "bogus"}, job_id="bad")
    out_path = tmp_path / "overhead_report.json"
    export_overhead_report(out_path, report, job_id="step51-test")
    manifest = validate_result_file(
        out_path, expected_kind="api_export", expected_job_id="step51-test", expected_provenance="synthetic",
    )
    assert manifest["provenance_class"] == "synthetic"


def test_decompose_overhead_separates_provider_judge_and_bookkeeping() -> None:
    sample = decompose_overhead(
        repeat=0,
        scenario="worst_case_full",
        accounting_log=[
            {"purpose": "productive", "latency_ms": 120.0, "tokens_in": 400, "tokens_out": 100},
            {"purpose": "supervision", "latency_ms": 80.0, "tokens_in": 80, "tokens_out": 20},
        ],
        end_to_end_wall_ms=245.0,
        bookkeeping_ms=5.0,
        cpu_time_ms=12.0,
        peak_memory_bytes=4096,
    )
    assert sample.productive_latency_ms == 120.0
    assert sample.judge_latency_ms == 80.0
    assert sample.bookkeeping_ms == 5.0
    assert sample.supervisor_compute_ms == 40.0
    assert sample.raw_residual_ms == 40.0
    assert sample.supervision_tokens == 100
    assert sample.total_tokens == 600
    assert sample.supervision_share == pytest.approx(100 / 600, rel=1e-4)

    # Rejects bool/float token counts and mixed scenarios.
    with pytest.raises(ValueError, match="non-negative integers"):
        decompose_overhead(
            repeat=0, scenario="baseline",
            accounting_log=[{"purpose": "productive", "latency_ms": 1.0, "tokens_in": True, "tokens_out": 0}],
            end_to_end_wall_ms=1.0, bookkeeping_ms=0.0, cpu_time_ms=0.0, peak_memory_bytes=0,
        )
    with pytest.raises(ValueError, match="Invalid call latency_ms"):
        decompose_overhead(
            repeat=0, scenario="baseline",
            accounting_log=[{"purpose": "productive", "latency_ms": True, "tokens_in": 1, "tokens_out": 0}],
            end_to_end_wall_ms=1.0, bookkeeping_ms=0.0, cpu_time_ms=0.0, peak_memory_bytes=0,
        )
    with pytest.raises(ValueError, match="Invalid call purpose"):
        decompose_overhead(
            repeat=0, scenario="baseline",
            accounting_log=[{"purpose": None, "latency_ms": 1.0, "tokens_in": 1, "tokens_out": 0}],
            end_to_end_wall_ms=1.0, bookkeeping_ms=0.0, cpu_time_ms=0.0, peak_memory_bytes=0,
        )
    with pytest.raises(ValueError, match="raw_residual_ms must be finite"):
        OverheadSample(
            repeat=0, scenario="baseline", supervisor_compute_ms=0.0, raw_residual_ms=True,
            productive_latency_ms=0.0, judge_latency_ms=0.0, bookkeeping_ms=0.0,
            end_to_end_wall_ms=0.0, cpu_time_ms=0.0, peak_memory_bytes=0,
            supervision_tokens=0, total_tokens=0, supervision_share=None,
        )

    other = decompose_overhead(
        repeat=1, scenario="baseline", accounting_log=[],
        end_to_end_wall_ms=1.0, bookkeeping_ms=0.0, cpu_time_ms=0.0, peak_memory_bytes=0,
    )
    with pytest.raises(ValueError, match="Cannot mix overhead scenarios"):
        summarise_samples([sample, other])


def test_h6_token_share_enforces_live_only_and_zero_token_undefined() -> None:
    # Mixed provenance rejected.
    with pytest.raises(ProvenanceMixingError):
        evaluate_token_share_hypothesis([
            {"provenance_class": "live", "total_tokens": 1000, "supervision_tokens": 100},
            {"provenance_class": "synthetic", "total_tokens": 1000, "supervision_tokens": 100},
        ])

    # Non-live classes refused.
    for cls in ("synthetic", "replay", "historical_placeholder"):
        res = evaluate_token_share_hypothesis([
            {"provenance_class": cls, "total_tokens": 1000, "supervision_tokens": 50},
        ])
        assert res["live_eligible"] is False
        assert res["passes_limit"] is None

    # Homogeneous live runs exclude zero-token/unmeasured runs and disclose counts.
    live_ok = evaluate_token_share_hypothesis([
        {"provenance_class": "live", "total_tokens": 1000, "supervision_tokens": 100},
        {"provenance_class": "live", "total_tokens": 2000, "supervision_tokens": 240},
        {"provenance_class": "live", "total_tokens": 0, "supervision_tokens": 0},
    ])
    assert live_ok["live_eligible"] is True
    assert live_ok["scheduled_count"] == 3
    assert live_ok["eligible_count"] == 2
    assert live_ok["undefined_count"] == 1
    assert live_ok["median_supervision_share"] == pytest.approx(0.11, rel=1e-4)
    assert live_ok["passes_limit"] is True

    # Nested manifest and manifest_json provenance are honoured; conflicts fail closed.
    nested_syn = evaluate_token_share_hypothesis([
        {"manifest": {"provenance_class": "synthetic"}, "total_tokens": 1000, "supervision_tokens": 50},
        {"manifest_json": {"provenance_class": "synthetic"}, "total_tokens": 1000, "supervision_tokens": 50},
    ])
    assert nested_syn["provenance_class"] == "synthetic"
    assert nested_syn["status"] == "not_evaluated_non_live"

    nested_live = evaluate_token_share_hypothesis([
        {"manifest_json": {"provenance_class": "live"}, "total_tokens": 1000, "supervision_tokens": 100},
    ])
    assert nested_live["status"] == "evaluated"
    assert nested_live["passes_limit"] is True

    with pytest.raises(ProvenanceMixingError):
        evaluate_token_share_hypothesis([
            {"provenance_class": "live", "manifest_json": {"provenance_class": "synthetic"}, "total_tokens": 100, "supervision_tokens": 10},
        ])
    with pytest.raises(ManifestValidationError):
        evaluate_token_share_hypothesis([
            {"manifest": "invalid", "total_tokens": 100, "supervision_tokens": 10},
        ])

    # Median >= 15% fails H6.
    live_fail = evaluate_token_share_hypothesis([
        {"provenance_class": "live", "total_tokens": 1000, "supervision_tokens": 200},
    ], limit=H6_TOKEN_SHARE_LIMIT)
    assert live_fail["passes_limit"] is False

    # Host profile always returns a dict with python_version.
    assert "python_version" in host_profile()


def test_overhead_protocol_preserves_caller_tracemalloc_peak() -> None:
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        sentinel = bytearray(4 * 1024 * 1024)
        _, prior_peak = tracemalloc.get_traced_memory()
        del sentinel
        report = run_overhead_protocol(repeats=1, warmup=0)
        assert report["tracemalloc_mode"] == "shared_delta"
        assert tracemalloc.is_tracing() is True
        _, after_peak = tracemalloc.get_traced_memory()
        assert after_peak >= prior_peak
    finally:
        if started_here:
            tracemalloc.stop()
