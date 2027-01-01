"""Integration tests for Step 52: offline rehearsal pipeline and multi-arm replay."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database
from oasis.eval.jobs import JobSpec, run_job
from oasis.eval.manifest import validate_result_file
from oasis.eval.rehearsal import build_rehearsal_tasks, run_offline_rehearsal
from oasis.eval.runner import BenchmarkRunner


@pytest.mark.asyncio
async def test_offline_rehearsal_pipeline_all_paths_and_ambiguous_replay(tmp_path: Path) -> None:
    """Fast PR-CI test covering all 8 factorial arms (incl. rtpm_re & tce_rtpm_re),
    zero-network source-scoped replay, oracle, injection, memory, retry, invariants, and manifests.
    The full 5-task x 3-seed (120 primary + 75 oracle) rehearsal runs via release-rehearsal.yml.
    """
    out_dir = tmp_path / "rehearsal"
    try:
        summary = await run_offline_rehearsal(
            out_dir,
            arm_set="factorial8",
            seeds=(1,),
            task_count=2,
            oracle_k_values=(1, 2),
        )
    finally:
        gc.collect()

    assert summary["protocol"] == "step52-offline-rehearsal-v1"
    assert summary["arm_set"] == "factorial8"
    assert summary["provenance_class"] == "synthetic"
    assert summary["study_eligible"] is False
    assert summary["primary_cells"] == 16
    assert summary["primary_completed"] == 16
    assert summary["replay_cells"] == 16
    assert summary["replay_completed"] == 16
    assert summary["replay_network_calls"] == 0
    assert summary["totals_match"] is True
    assert summary["oracle_cells"] == 4
    assert summary["detection_cells"] == 2
    assert summary["detection_observations"] > 0
    assert summary["memory_cells"] == 4
    assert summary["retry"] == {
        "scheduled": 2,
        "succeeded": 1,
        "failed": 1,
        "retried": 2,
        "attempts": 4,
    }
    assert summary["secret_findings"] == 0
    assert set(summary["invariants"]) == {
        "matrix",
        "replay",
        "oracle",
        "detection",
        "memory",
        "retry",
    }
    assert set(summary["repeat_commands"]) == {
        "full_rehearsal",
        "matrix_and_replay",
        "oracle_job",
        "detection_job",
        "memory_job",
        "retry_job",
        "invariant_suite",
        "replay_purity",
    }

    for filename, kind, job_id, prov in (
        ("rehearsal_summary.json", "api_export", "rehearsal-summary", "synthetic"),
        ("matrix_summary.json", "matrix_summary", "rehearsal-matrix-factorial8", "synthetic"),
        ("replay_matrix_summary.json", "matrix_summary", "rehearsal-matrix-factorial8", "replay"),
        ("oracle_report.json", "oracle_sweep", "rehearsal-oracle", "synthetic"),
        ("detection_report.json", "detection_report", "rehearsal-detection", "synthetic"),
    ):
        target = out_dir / filename
        assert target.exists(), f"Missing rehearsal artifact: {filename}"
        manifest = validate_result_file(
            target,
            expected_kind=kind,
            expected_job_id=job_id,
            expected_provenance=prov,
        )
        assert manifest["provenance_class"] == prov

    rec_sum = json.loads((out_dir / "matrix_summary.json").read_text(encoding="utf-8"))
    rep_sum = json.loads((out_dir / "replay_matrix_summary.json").read_text(encoding="utf-8"))
    assert rec_sum["provenance_class"] == "synthetic"
    assert rep_sum["provenance_class"] == "replay"
    assert set(rec_sum["arms"]) == set(rep_sum["arms"])
    assert len(rec_sum["arms"]) == 8


@pytest.mark.asyncio
async def test_replay_source_run_id_validation(tmp_path: Path) -> None:
    db_file = tmp_path / "val.db"
    apply_migrations(db_file)
    db = Database(db_file)
    tasks = build_rehearsal_tasks(2)
    db.insert_tasks(tasks)

    live_runner = BenchmarkRunner(db=db, mode="live", cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="only valid in replay mode"):
        await live_runner.run_task(
            tasks[0], arm="vanilla_fixed", seed=1, replay_source_run_id="src-1",
        )
    spec = JobSpec(
        job_id="val-job",
        kind="matrix",
        task_ids=(tasks[0].task_id,),
        arms=("vanilla_fixed",),
        seeds=(1,),
    )
    with pytest.raises(ValueError, match="only valid in replay mode"):
        await run_job(
            live_runner,
            [tasks[0]],
            spec,
            replay_source_runs={(tasks[0].task_id, "vanilla_fixed", 1, "cold"): "src-1"},
        )

    replay_runner = BenchmarkRunner(db=db, mode="replay", cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="non-blank"):
        await replay_runner.run_task(
            tasks[0], arm="vanilla_fixed", seed=1, replay_source_run_id="   ",
        )
    with pytest.raises(ValueError, match="non-blank"):
        await run_job(
            replay_runner,
            [tasks[0]],
            spec,
            replay_source_runs={(tasks[0].task_id, "vanilla_fixed", 1, "cold"): " "},
        )
