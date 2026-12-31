"""Unit and writer-integration tests for Step 47 result manifests and provenance guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.eval.injection.denominators import (
    DetectionObservation,
    build_denominator_report,
    export_denominator_report,
)
from oasis.eval.injection.taxonomy import FailureType, Severity
from oasis.eval.jobs import JobSpec, run_job
from oasis.eval.manifest import (
    SCHEMA_VERSION,
    ManifestValidationError,
    ProvenanceMixingError,
    build_result_manifest,
    capture_environment,
    classify_provenance,
    manifest_path_for,
    manifest_provenance,
    manifest_resume_issues,
    require_homogeneous_provenance,
    validate_result_bundle,
    validate_result_file,
    validate_result_manifest,
    write_json_atomic,
    write_result_manifest,
)
from oasis.eval.oracle_sweep import JsonlStore, RunResult
from oasis.eval.runner import BenchmarkRunner
from oasis.eval.stats import compute_metrics_summary, prepare_analysis_population
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget


def test_capture_environment_includes_git_state_scorers_and_config_hash() -> None:
    env = capture_environment(strict=False)
    for key in (
        "git_commit",
        "git_dirty",
        "git_status_sha256",
        "python_version",
        "library_versions",
        "uv_lock_sha256",
        "model_identifiers",
        "config_sha256",
        "scorer_versions",
        "config_hash",
        "design_version",
        "opportunity_version",
    ):
        assert key in env
    assert isinstance(env["scorer_versions"], dict)
    assert "final_policy" in env["scorer_versions"]
    assert "rubric_sha256" in env["scorer_versions"]
    assert "detection_version" in env["scorer_versions"]
    assert isinstance(env["config_hash"], str) and len(env["config_hash"]) == 64


def test_provenance_classification_and_mixing_guards() -> None:
    assert classify_provenance("live") == "live"
    assert classify_provenance("replay") == "replay"
    assert classify_provenance("live", using_fake_llm=True) == "synthetic"
    assert classify_provenance("replay", using_fake_llm=True) == "synthetic"
    assert classify_provenance("live", is_historical=True) == "historical_placeholder"
    assert manifest_provenance({}) == "historical_placeholder"

    with pytest.raises(ManifestValidationError, match="Unsupported execution mode"):
        classify_provenance("mock")
    with pytest.raises(ManifestValidationError, match="Invalid provenance_class"):
        manifest_provenance({"provenance_class": "fake"})

    assert require_homogeneous_provenance([]) is None
    assert require_homogeneous_provenance(["synthetic", "synthetic"]) == "synthetic"
    assert require_homogeneous_provenance(["live", "live"]) == "live"
    assert require_homogeneous_provenance(["replay", "replay"]) == "replay"
    assert require_homogeneous_provenance([None, "historical_placeholder"]) == "historical_placeholder"

    for a, b in (
        ("synthetic", "live"),
        ("synthetic", "replay"),
        ("live", "replay"),
        ("historical_placeholder", "live"),
        ("historical_placeholder", "synthetic"),
        (None, "replay"),
    ):
        with pytest.raises(ProvenanceMixingError, match="Cannot mix provenance classes"):
            require_homogeneous_provenance([a, b])


def test_manifest_resume_issues_flags_every_incompatibility() -> None:
    base: dict[str, Any] = {
        "provenance_class": "live",
        "mode": "live",
        "framework": "langgraph",
        "git_commit": "abc123",
        "git_dirty": False,
        "config_sha256": {"config/a.yaml": "111"},
        "config_hash": "hash-1",
        "scorer_versions": {"final_policy": "v1"},
        "design_version": "d1",
        "opportunity_version": "o1",
        "model_identifiers": {"configured": {"OASIS_MODEL_DEFAULT": "gpt-4o-mini-2024-07-18"}},
        "prompts": {"task_statement_sha256": "task-sha-1"},
    }
    assert manifest_resume_issues(base, dict(base)) == []

    # Missing task_statement_sha256 on previous fails closed when expected carries one.
    no_task_sha = dict(base, prompts={})
    assert any("task_statement_sha256 mismatch" in item for item in manifest_resume_issues(no_task_sha, base))

    mutated = dict(base)
    mutated["provenance_class"] = "synthetic"
    mutated["git_dirty"] = True
    mutated["config_hash"] = "hash-2"
    mutated["scorer_versions"] = {"final_policy": "v2"}
    mutated["model_identifiers"] = {"configured": {"OASIS_MODEL_DEFAULT": "gpt-4o-2024-11-20"}}
    mutated["prompts"] = {"task_statement_sha256": "task-sha-2"}
    issues = manifest_resume_issues(base, mutated)
    joined = "\n".join(issues)
    for expected in (
        "provenance_class mismatch",
        "git_dirty mismatch",
        "config_hash mismatch",
        "scorer_versions mismatch",
        "configured models mismatch",
        "task_statement_sha256 mismatch",
    ):
        assert expected in joined


def test_validator_rejects_orphans_tampering_and_schema_mismatches(tmp_path: Path) -> None:
    result_path = tmp_path / "summary.json"
    write_json_atomic(result_path, {"ok": True})

    # Orphaned result file (no manifest).
    with pytest.raises(ManifestValidationError, match="Orphaned result file"):
        validate_result_file(result_path)

    manifest = build_result_manifest(
        result_kind="matrix_summary",
        job_id="job-1",
        mode="replay",
        provenance_class="replay",
        input_ids=["t1"],
        seeds=[1],
        attempt_ids=["r1"],
        prompts={"t1": "abc"},
        agent_temperatures={"planner": 0.2},
        strict=False,
    )
    mpath = write_result_manifest(result_path, manifest)
    assert mpath == manifest_path_for(result_path)
    loaded = validate_result_file(
        result_path,
        expected_kind="matrix_summary",
        expected_job_id="job-1",
        expected_provenance="replay",
    )
    assert loaded["schema_version"] == SCHEMA_VERSION

    # Wrong expectations.
    with pytest.raises(ManifestValidationError, match="result_kind mismatch"):
        validate_result_file(result_path, expected_kind="oracle_sweep")
    with pytest.raises(ManifestValidationError, match="job_id mismatch"):
        validate_result_file(result_path, expected_job_id="other-job")
    with pytest.raises(ProvenanceMixingError, match="provenance_class mismatch"):
        validate_result_file(result_path, expected_provenance="live")

    # Tampered config_hash / non-finite temperature rejected.
    bad_hash = dict(loaded, config_hash="0" * 64)
    with pytest.raises(ManifestValidationError, match="config_hash mismatch"):
        validate_result_manifest(bad_hash)
    bad_temp = dict(loaded, agent_temperatures={"planner": True})
    with pytest.raises(ManifestValidationError, match="agent_temperatures"):
        validate_result_manifest(bad_temp)
    bad_git = dict(loaded, git_dirty=True, git_status_sha256=None)
    with pytest.raises(ManifestValidationError, match="git_status_sha256"):
        validate_result_manifest(bad_git)
    bad_cache = dict(loaded, cache_identity={"cache_file": "x.jsonl", "exists": True, "sha256": None, "size_bytes": 0})
    with pytest.raises(ManifestValidationError, match="cache_identity"):
        validate_result_manifest(bad_cache)
    bad_git_commit = dict(loaded, git_commit=123)
    with pytest.raises(ManifestValidationError, match="git_commit"):
        validate_result_manifest(bad_git_commit)
    bad_libs = dict(loaded, library_versions={"oasis": 42})
    with pytest.raises(ManifestValidationError, match="library_versions"):
        validate_result_manifest(bad_libs)
    bad_design = dict(loaded, design_version=" ")
    with pytest.raises(ManifestValidationError, match="design_version"):
        validate_result_manifest(bad_design)
    bad_rf = dict(loaded, result_file="../evil.json")
    with pytest.raises(ManifestValidationError, match="plain basename"):
        validate_result_manifest(bad_rf)

    # Tampered result bytes rejected.
    write_json_atomic(result_path, {"ok": False})
    with pytest.raises(ManifestValidationError, match="result_sha256 mismatch"):
        validate_result_file(result_path)

    # Orphaned manifest (result deleted) rejected.
    result_path.unlink()
    with pytest.raises(ManifestValidationError, match="Orphaned manifest"):
        validate_result_file(result_path)


def test_writers_and_bundle_reject_cross_provenance_pooling(tmp_path: Path) -> None:
    # 1. Oracle JSONL store writer
    oracle_path = tmp_path / "oracle.jsonl"
    store = JsonlStore(oracle_path, job_id="sweep-1", mode="live", provenance_class="synthetic")
    store.save("t1", 1, 1, RunResult(quality=0.8, cost_usd=0.01, tokens=100, wall_ms=50, config_id="cid-1"))
    validate_result_file(
        oracle_path, expected_kind="oracle_sweep", expected_job_id="sweep-1", expected_provenance="synthetic",
    )
    # Re-opening a manifested JsonlStore rejects a different config_id or provenance_class.
    reopened_diff_cid = JsonlStore(oracle_path, job_id="sweep-1", mode="live", provenance_class="synthetic")
    with pytest.raises(ValueError, match="Mixed configurations"):
        reopened_diff_cid.save(
            "t2", 1, 1, RunResult(quality=0.9, cost_usd=0.02, tokens=100, wall_ms=50, config_id="cid-2"),
        )
    reopened_diff_prov = JsonlStore(oracle_path, job_id="sweep-1", mode="live", provenance_class="live")
    with pytest.raises(ProvenanceMixingError, match="provenance_class mismatch"):
        reopened_diff_prov.save(
            "t2", 1, 1, RunResult(quality=0.9, cost_usd=0.02, tokens=100, wall_ms=50, config_id="cid-1"),
        )

    # Unmanifested orphan JSONL is rejected by validator.
    orphan_jsonl = tmp_path / "orphan.jsonl"
    orphan_jsonl.write_text('{"task_id":"t1","k":1,"seed":1,"quality":0.8,"cost_usd":0.01,"tokens":10,"wall_ms":5}\n', encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="Orphaned result file"):
        validate_result_file(orphan_jsonl, expected_kind="oracle_sweep")

    # 2. Detection denominator report writer
    det_path = tmp_path / "denominators.json"
    report = build_denominator_report([
        DetectionObservation(
            job_id="det-1", detector="oasis", layer="l1_embed", inj_id="i1",
            failure_type=FailureType.TOPICAL_DRIFT, severity=Severity.GROSS, observation="detected",
        ),
    ])
    export_denominator_report(
        det_path, report, job_id="det-1", mode="replay", provenance_class="replay",
        input_ids=["t1"], seeds=[1], attempt_ids=["r1"],
    )
    validate_result_file(
        det_path, expected_kind="detection_report", expected_job_id="det-1", expected_provenance="replay",
    )

    # Homogeneous bundle succeeds; mixed synthetic + replay bundle fails closed.
    validate_result_bundle([(oracle_path, None)], expected_provenance="synthetic")
    with pytest.raises(ProvenanceMixingError, match="Cannot mix provenance classes"):
        validate_result_bundle([(oracle_path, None), (det_path, None)])


def test_stats_and_population_block_mixed_provenance(tmp_path: Path) -> None:
    db_file = tmp_path / "prov.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="t-prov", domain="support_triage", source="authored",
        statement="Triage request.", reference_answer="Fake response.", split="eval",
    )
    db.insert_task(task)
    # Legacy unmarked run (historical_placeholder) + synthetic run must not pool.
    db.create_run(RunRecord(
        run_id="legacy-1", task_id="t-prov", job_id="mixed", arm="vanilla_fixed", seed=1,
        framework="langgraph", mode="live", status="completed", quality_composite=0.5,
        budget_json={}, manifest_json={},
    ))
    db.create_run(RunRecord(
        run_id="synth-1", task_id="t-prov", job_id="mixed", arm="vanilla_fixed", seed=2,
        framework="langgraph", mode="live", status="completed", quality_composite=0.7,
        budget_json={}, manifest_json={"provenance_class": "synthetic"},
    ))
    pop = prepare_analysis_population(db, job_id="mixed")
    assert {row["provenance_class"] for row in pop} == {"historical_placeholder", "synthetic"}
    with pytest.raises(ProvenanceMixingError, match="Cannot mix provenance classes"):
        compute_metrics_summary(pop)

    # Uniform class succeeds and exposes provenance_class.
    uniform = [row for row in pop if row["provenance_class"] == "synthetic"]
    summary = compute_metrics_summary(uniform)
    assert summary["provenance_class"] == "synthetic"

    # Mixed explicit rows rejected directly (e.g. live + replay, or missing key + live).
    with pytest.raises(ProvenanceMixingError, match="Cannot mix provenance classes"):
        compute_metrics_summary([
            {"arm": "vanilla_fixed", "task_id": "t1", "seed": 1, "status": "completed",
             "quality_composite": 0.5, "total_cost_usd": 0.01, "total_tokens": 10, "wall_ms": 5,
             "provenance_class": "live"},
            {"arm": "vanilla_fixed", "task_id": "t2", "seed": 1, "status": "completed",
             "quality_composite": 0.6, "total_cost_usd": 0.01, "total_tokens": 10, "wall_ms": 5,
             "provenance_class": "replay"},
        ])
    with pytest.raises(ProvenanceMixingError, match="Cannot mix provenance classes"):
        compute_metrics_summary([
            {"arm": "vanilla_fixed", "task_id": "t1", "seed": 1, "status": "completed",
             "quality_composite": 0.5, "total_cost_usd": 0.01, "total_tokens": 10, "wall_ms": 5,
             "provenance_class": "live"},
            {"arm": "vanilla_fixed", "task_id": "t2", "seed": 1, "status": "completed",
             "quality_composite": 0.6, "total_cost_usd": 0.01, "total_tokens": 10, "wall_ms": 5},
        ])


@pytest.mark.asyncio
async def test_runner_and_job_ledger_emit_validated_manifests_and_block_cross_class_retry(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "runner_manifest.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="t-man-1", domain="support_triage", source="authored",
        statement="Triage checkout timeout.", reference_answer="Fake response.", split="eval",
    )
    db.insert_task(task)
    runner = BenchmarkRunner(
        db=db, concurrency=1, mode="live", cache_dir=tmp_path / "cache", fake_llm=FakeLLM(),
    )
    budget = Budget(max_tokens=100000, max_cost_usd=1.0, max_wall_seconds=120.0, max_calls=40)
    spec = JobSpec(job_id="job-man", kind="matrix", task_ids=("t-man-1",), arms=("vanilla_fixed",), seeds=(1,))
    ledger_path = tmp_path / "job_ledger.json"

    ledger = await run_job(runner, [task], spec, budget=budget, progress_path=ledger_path)
    assert len(ledger.succeeded) == 1
    manifest = validate_result_file(
        ledger_path, expected_kind="job_ledger", expected_job_id="job-man", expected_provenance="synthetic",
    )
    assert manifest["job_kind"] == "matrix"
    assert manifest["cache_identity"] is not None

    # Persisted run carries full provenance, prompts, temperatures, scorer_versions, cache_identity.
    run = db.get_run(ledger.attempts[0].run_id)
    assert run is not None
    rm = run.manifest
    assert rm["provenance_class"] == "synthetic"
    assert rm["input_ids"] == ["t-man-1"]
    assert "task_statement_sha256" in rm["prompts"]
    assert rm["agent_temperatures"]
    assert rm["scorer_versions"]["final_policy"]
    assert rm["config_hash"]
    assert rm["cache_identity"]["exists"] is True
    assert rm["cache_identity"]["sha256"]

    # Recorded replay cache sidecar validates cleanly too.
    cache_file = tmp_path / "cache" / "job-man.jsonl"
    validate_result_file(
        cache_file, expected_kind="replay_cache", expected_job_id="job-man", expected_provenance="synthetic",
    )

    # Tampered ledger file rejected.
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw["retried"] = 99
    write_json_atomic(ledger_path, raw)
    with pytest.raises(ManifestValidationError, match="result_sha256 mismatch"):
        validate_result_file(ledger_path, expected_kind="job_ledger")

    # Retrying a run recorded with another provenance_class fails closed.
    other_manifest = {k: v for k, v in rm.items() if k not in ("job_config_id", "job_kind")}
    other_manifest["provenance_class"] = "live"
    other = RunRecord(
        run_id="live-prior", task_id="t-man-1", job_id="retry-guard", arm="vanilla_fixed", seed=1,
        framework="langgraph", mode="live", status="failed", budget_json=budget.model_dump(),
        manifest_json=other_manifest,
    )
    db.create_run(other)
    with pytest.raises(ValueError, match="Retry manifest incompatible"):
        await runner.run_task(
            task, arm="vanilla_fixed", seed=1, budget=budget, framework="langgraph",
            job_id="retry-guard", retry_of_run_id="live-prior", study=True,
        )


def test_git_state_change_invalidates_job_and_oracle_config_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    from oasis.eval.jobs import job_config_id
    from oasis.eval.oracle_sweep import OracleSweepConfig, oracle_sweep_config_id

    budget = Budget(max_tokens=100000, max_cost_usd=1.0, max_wall_seconds=120.0, max_calls=40)
    spec = JobSpec(job_id="git-guard", kind="matrix", task_ids=("t1",), arms=("vanilla_fixed",), seeds=(1,))
    cfg = OracleSweepConfig(k_values=[1], seeds=[1])

    state = {"commit": "aaa111", "dirty": False, "status": ""}
    monkeypatch.setattr(
        "oasis.eval.manifest._capture_git_state",
        lambda *, strict: {
            "git_commit": state["commit"],
            "git_dirty": state["dirty"],
            "git_status_sha256": state["status"],
        },
    )
    job_a = job_config_id(spec, budget=budget, mode="live", provenance_class="synthetic")
    orc_a = oracle_sweep_config_id("git-guard", cfg, budget=budget, framework="langgraph", mode="live", provenance_class="synthetic")

    state["dirty"] = True
    state["status"] = "dirty-sha"
    assert job_config_id(spec, budget=budget, mode="live", provenance_class="synthetic") != job_a
    assert oracle_sweep_config_id("git-guard", cfg, budget=budget, framework="langgraph", mode="live", provenance_class="synthetic") != orc_a

    state["commit"] = "bbb222"
    state["dirty"] = False
    state["status"] = ""
    assert job_config_id(spec, budget=budget, mode="live", provenance_class="synthetic") != job_a
    assert oracle_sweep_config_id("git-guard", cfg, budget=budget, framework="langgraph", mode="live", provenance_class="synthetic") != orc_a


def test_detection_observations_and_api_reject_mixed_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from oasis.api import routes_bench
    from oasis.eval.injection.denominators import observations_from_db

    db_file = tmp_path / "api_det.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="t-mix", domain="support_triage", source="authored",
        statement="Triage.", reference_answer="Ref.", split="eval",
    )
    db.insert_task(task)
    db.create_run(RunRecord(
        run_id="r-live", task_id="t-mix", job_id="mix-job", arm="vanilla_fixed", seed=1,
        framework="langgraph", mode="live", status="completed", quality_composite=0.5,
        budget_json={}, manifest_json={"provenance_class": "live"},
    ))
    db.create_run(RunRecord(
        run_id="r-synth", task_id="t-mix", job_id="mix-job", arm="vanilla_fixed", seed=2,
        framework="langgraph", mode="live", status="completed", quality_composite=0.6,
        budget_json={}, manifest_json={"provenance_class": "synthetic"},
    ))

    with pytest.raises(ProvenanceMixingError, match="Cannot mix provenance classes"):
        observations_from_db(db, job_id="mix-job")

    app = FastAPI()
    app.include_router(routes_bench.router)
    monkeypatch.setattr(routes_bench, "Database", lambda: db)
    resp = TestClient(app).get("/v1/metrics/summary?job_id=mix-job")
    assert resp.status_code == 422
    assert "provenance" in resp.text.lower()
