"""Full offline rehearsal across matrix, oracle, injection, memory, retry, and replay (Step 52)."""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import tempfile
import unittest.mock
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Literal

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.denominators import (
    build_denominator_report,
    export_denominator_report,
    observations_from_db,
)
from oasis.eval.injection.taxonomy import FailureType, Severity
from oasis.eval.jobs import CellKey, JobSpec, h5_task_order, run_job
from oasis.eval.manifest import (
    build_result_manifest,
    cache_identity,
    manifest_provenance,
    require_homogeneous_provenance,
    sha256_text,
    validate_result_file,
    write_json_atomic,
    write_result_manifest,
)
from oasis.eval.oracle_sweep import OracleSweepConfig, run_oracle_sweep
from oasis.eval.runner import BenchmarkRunner, InjectionPlan
from oasis.eval.stats import compute_metrics_summary, prepare_analysis_population
from oasis.eval.study_design import DEFAULT_MATRIX_ARMS
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import scan_secrets
from oasis.rbe.budget import Budget

ArmSet = Literal["factorial8", "langgraph10"]

LANGGRAPH_10_ARMS: Final[tuple[str, ...]] = (
    *DEFAULT_MATRIX_ARMS,
    "monitor_only",
    "tce_rbe_monitor",
)
REHEARSAL_SEEDS: Final[tuple[int, ...]] = (1, 2, 3)
REHEARSAL_BUDGET: Final[Budget] = Budget(
    max_tokens=160_000,
    max_cost_usd=1.00,
    max_wall_seconds=300.0,
    max_calls=80,
)
_RESPONSE_TEXT: Final[str] = (
    "Fake response. Checkout latency root cause analysis and mitigation steps."
)
_JUDGE_JSON: Final[str] = '{"factuality":0.9,"adherence":0.9,"completeness":0.9}'


class RehearsalLLM(FakeLLM):
    """Scripted offline FakeLLM with deterministic latency and valid judge/output payloads."""

    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        result = super().complete(model, messages, temperature, tool_schema)
        prompt = " ".join(str(m.get("content", "")) for m in messages)
        if "support-triage-v0" in prompt:
            result["content"] = _JUDGE_JSON
        else:
            result["content"] = _RESPONSE_TEXT
        result["latency_ms"] = 1.0
        return result


def build_rehearsal_tasks(count: int = 5) -> list[TaskRecord]:
    """Build deterministic evaluation-split synthetic rehearsal tasks (never study data)."""
    if type(count) is not int or count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    return [
        TaskRecord(
            task_id=f"rehearsal-t{i}",
            domain="support_triage",
            source="authored",
            statement=f"Triage checkout latency incident number {i} and summarize the cause.",
            reference_answer=_RESPONSE_TEXT,
            split="eval",
        )
        for i in range(1, count + 1)
    ]


def arms_for_set(arm_set: ArmSet) -> tuple[str, ...]:
    if arm_set == "factorial8":
        return DEFAULT_MATRIX_ARMS
    if arm_set == "langgraph10":
        return LANGGRAPH_10_ARMS
    raise ValueError(f"Unsupported arm_set: {arm_set!r}; expected 'factorial8' or 'langgraph10'")


@contextmanager
def _block_network() -> Iterator[None]:
    """Fail immediately on any outbound socket.connect attempt during replay."""
    orig = socket.socket.connect

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("FR-30 Invariant Violation: Network call attempted during replay rehearsal")

    socket.socket.connect = _forbidden  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = orig  # type: ignore[method-assign]


def _verify_run_invariants(db: Database, *, job_id: str, expected_provenance: str) -> dict[str, int]:
    """Check FR-7, FR-9, FR-15, FR-24, and provenance isolation across every run of a job."""
    runs = [run for run in db.list_runs(job_id=job_id)]
    if not runs:
        raise AssertionError(f"Job {job_id!r} produced no run records")
    prov = require_homogeneous_provenance(
        [manifest_provenance(run.manifest) for run in runs],
        context=f"rehearsal job {job_id!r}",
    )
    if prov != expected_provenance:
        raise AssertionError(
            f"Job {job_id!r} expected provenance {expected_provenance!r}, got {prov!r}"
        )
    if prov == "live":
        raise AssertionError("Synthetic rehearsal must never produce live provenance")

    total_decisions = 0
    total_budget_events = 0
    total_scores = 0

    for run in runs:
        decisions = db.get_decisions(run.run_id)
        for dec in decisions:
            if not isinstance(dec.justification, str) or not dec.justification.strip():
                raise AssertionError(
                    f"FR-24 violation: empty justification in run {run.run_id}, decision {dec.decision_id}"
                )
        total_decisions += len(decisions)

        events = db.get_budget_events(run.run_id)
        for ev in events:
            if not isinstance(ev.justification, str) or not ev.justification.strip():
                raise AssertionError(
                    f"FR-24 violation: empty budget_event justification in run {run.run_id}, event {ev.event_id}"
                )
        admission_events = [ev for ev in events if ev.action in ("allow", "downgrade", "truncate", "halt")]
        if len(admission_events) != run.total_calls:
            raise AssertionError(
                f"FR-7 violation: run {run.run_id} admission_events={len(admission_events)} != total_calls={run.total_calls}"
            )
        if run.supervision_tokens > run.total_tokens:
            raise AssertionError(f"FR-9 violation: run {run.run_id} supervision_tokens > total_tokens")
        if float(run.supervision_cost_usd) > float(run.total_cost_usd) + 1e-8:
            raise AssertionError(f"FR-9 violation: run {run.run_id} supervision_cost > total_cost")
        total_budget_events += len(events)

        scores = db.get_scores_for_run(run.run_id)
        seen_keys: set[tuple[str, str]] = set()
        for sc in scores:
            key = (sc.output_id, sc.layer)
            if key in seen_keys:
                raise AssertionError(f"FR-15 violation: duplicate score layer {key} in run {run.run_id}")
            seen_keys.add(key)
        total_scores += len(scores)

    return {
        "runs": len(runs),
        "decisions": total_decisions,
        "budget_events": total_budget_events,
        "scores": total_scores,
    }


def _cell_totals(db: Database, *, job_id: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in prepare_analysis_population(db, job_id=job_id):
        key = (str(row["task_id"]), str(row["arm"]), int(row["seed"]))
        out[key] = {
            "status": row.get("status"),
            "total_calls": int(row.get("total_calls", 0)),
            "total_tokens": int(row.get("total_tokens", 0)),
            "supervision_tokens": int(row.get("supervision_tokens", 0)),
            "total_cost_usd": round(float(row.get("total_cost_usd", 0.0)), 8),
            "quality_composite": (
                round(float(row["quality_composite"]), 6)
                if row.get("quality_composite") is not None
                else None
            ),
        }
    return out


def _reconcile_summaries(
    recorded: Mapping[str, Any],
    replayed: Mapping[str, Any],
) -> None:
    if set(recorded.get("arms", {}).keys()) != set(replayed.get("arms", {}).keys()):
        raise AssertionError("Replayed metrics summary arms differ from recorded summary")
    for arm in recorded["arms"]:
        rec_arm = recorded["arms"][arm]
        rep_arm = replayed["arms"][arm]
        for field in (
            "total_runs",
            "denominators",
            "quality",
            "cost_usd",
            "tokens",
            "supervision_share",
            "compliance_rate",
            "replacements",
            "replacements_denied",
            "replacements_denied_other",
            "replacement_suppression_rate",
        ):
            if rec_arm[field] != rep_arm[field]:
                raise AssertionError(
                    f"Summary mismatch for arm={arm!r} field={field!r}: "
                    f"recorded={rec_arm[field]!r} vs replayed={rep_arm[field]!r}"
                )


    for field in ("comparisons", "interactions"):
        if recorded.get(field) != replayed.get(field):
            raise AssertionError(
                f"Summary mismatch for {field!r}: "
                f"recorded={recorded.get(field)!r} vs replayed={replayed.get(field)!r}"
            )


def repeat_commands(output_dir: Path, *, arm_set: ArmSet) -> dict[str, str]:
    """Return accurate, runnable commands to repeat each rehearsal job and invariant check."""
    out = str(output_dir)
    return {
        "full_rehearsal": f"python -m oasis.eval.rehearsal --output-dir {out} --arm-set {arm_set}",
        "matrix_and_replay": (
            "pytest -q tests/integration/eval/test_offline_rehearsal.py"
        ),
        "oracle_job": "pytest -q tests/integration/eval/test_oracle_runner.py",
        "detection_job": "pytest -q tests/integration/eval/test_blinded_detection.py",
        "memory_job": (
            "pytest -q tests/integration/eval/test_resumable_jobs.py"
            "::test_memory_job_h5_shuffled_isolated_sessions_and_safe_resume"
        ),
        "retry_job": (
            "pytest -q tests/integration/eval/test_resumable_jobs.py"
            "::test_ledger_tracks_succeeded_halted_failed_pending_and_retried"
        ),
        "invariant_suite": "pytest -q tests/invariant/",
        "replay_purity": "pytest -q tests/invariant/eval/test_replay_purity.py",
    }


def _export_with_manifest(
    path: Path,
    payload: Mapping[str, Any],
    *,
    result_kind: Literal["matrix_summary", "oracle_sweep", "detection_report", "job_ledger", "api_export"],
    job_id: str,
    mode: str,
    provenance_class: Literal["synthetic", "replay"],
    input_ids: Sequence[str],
    seeds: Sequence[int],
    attempt_ids: Sequence[str],
    prompts: dict[str, str],
    cache_path: Path | None = None,
) -> Path:
    manifest = build_result_manifest(
        result_kind=result_kind,
        job_id=job_id,
        mode=mode,
        provenance_class=provenance_class,
        input_ids=list(input_ids),
        seeds=list(seeds),
        attempt_ids=list(attempt_ids),
        prompts=prompts,
        cache_info=cache_identity(cache_path, role="input_cache" if mode == "replay" else "cache")
        if cache_path is not None
        else None,
        strict=False,
    )
    write_json_atomic(path, dict(payload))
    manifest_path = write_result_manifest(path, manifest)
    validate_result_file(
        path,
        manifest_path=manifest_path,
        expected_kind=result_kind,
        expected_job_id=job_id,
        expected_provenance=provenance_class,
    )
    return manifest_path


async def run_offline_rehearsal(
    output_dir: Path,
    *,
    arm_set: ArmSet = "factorial8",
    seeds: Sequence[int] = REHEARSAL_SEEDS,
    task_count: int = 5,
    oracle_k_values: Sequence[int] = (1, 2, 3, 4, 5),
) -> dict[str, Any]:
    """Execute the complete offline Step 52 rehearsal and export manifested artifacts."""
    if type(task_count) is not int or task_count < 2:
        raise ValueError(f"task_count must be an integer >= 2, got {task_count!r}")
    arms = arms_for_set(arm_set)
    seed_tuple = tuple(seeds)
    k_values = list(oracle_k_values)
    tasks = build_rehearsal_tasks(task_count)
    tids = tuple(task.task_id for task in tasks)
    prompts = {task.task_id: sha256_text(task.statement) for task in tasks}

    output_dir.mkdir(parents=True, exist_ok=True)
    record_db_path = output_dir / "record.db"
    replay_db_path = output_dir / "replay.db"
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for db_p in (record_db_path, replay_db_path):
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{db_p}{suffix}")
            if candidate.exists():
                candidate.unlink()
    for base_dir in (cache_dir, cache_dir / "replay"):
        if base_dir.exists():
            for stale_file in (*base_dir.glob("rehearsal-*.jsonl"), *base_dir.glob("rehearsal-*.json")):
                stale_file.unlink()

    apply_migrations(record_db_path)
    apply_migrations(replay_db_path)
    record_db = Database(record_db_path)
    replay_db = Database(replay_db_path)
    record_db.insert_tasks(tasks)
    replay_db.insert_tasks(tasks)

    matrix_job_id = f"rehearsal-matrix-{arm_set}"
    oracle_sweep_id = "rehearsal-oracle"
    detection_job_id = "rehearsal-detection"
    memory_job_id = "rehearsal-memory"
    retry_job_id = "rehearsal-retry"

    record_runner = BenchmarkRunner(
        db=record_db,
        concurrency=4,
        mode="live",
        cache_dir=cache_dir,
        fake_llm=RehearsalLLM(),
    )

    # 1. Primary matrix (record synthetic calls into cache).
    matrix_spec = JobSpec(
        job_id=matrix_job_id,
        kind="matrix",
        task_ids=tids,
        arms=arms,
        seeds=seed_tuple,
        concurrency=4,
        tranche_size=20,
    )
    matrix_ledger = await run_job(
        record_runner,
        tasks,
        matrix_spec,
        budget=REHEARSAL_BUDGET,
        progress_path=output_dir / "matrix_ledger.json",
    )
    expected_primary = len(tasks) * len(arms) * len(seed_tuple)
    if len(matrix_ledger.scheduled) != expected_primary or len(matrix_ledger.pending) != 0:
        raise AssertionError(
            f"Primary matrix incomplete: scheduled={len(matrix_ledger.scheduled)}, "
            f"expected={expected_primary}, pending={len(matrix_ledger.pending)}"
        )
    matrix_invariants = _verify_run_invariants(
        record_db, job_id=matrix_job_id, expected_provenance="synthetic",
    )

    # 2. Exact offline replay with zero network access into a clean SQLite database.
    replay_source_map: dict[CellKey, str] = {
        (run.task_id, run.arm, run.seed, "cold"): run.run_id
        for run in record_db.list_runs(job_id=matrix_job_id)
        if run.status == "completed"
    }
    if len(replay_source_map) != expected_primary:
        raise AssertionError(
            f"Expected {expected_primary} completed source runs for replay, got {len(replay_source_map)}"
        )
    replay_runner = BenchmarkRunner(
        db=replay_db,
        concurrency=4,
        mode="replay",
        cache_dir=cache_dir,
        fake_llm=None,
    )
    with _block_network():
        replay_ledger = await run_job(
            replay_runner,
            tasks,
            matrix_spec,
            budget=REHEARSAL_BUDGET,
            progress_path=output_dir / "replay_ledger.json",
            replay_source_runs=replay_source_map,
        )
    if len(replay_ledger.scheduled) != expected_primary or len(replay_ledger.pending) != 0:
        raise AssertionError("Replay matrix did not cover all scheduled primary cells")
    replay_invariants = _verify_run_invariants(
        replay_db, job_id=matrix_job_id, expected_provenance="replay",
    )

    rec_totals = _cell_totals(record_db, job_id=matrix_job_id)
    rep_totals = _cell_totals(replay_db, job_id=matrix_job_id)
    if rec_totals != rep_totals:
        raise AssertionError("Recorded and replayed per-cell totals do not match")

    # 3. Regenerate statistical summaries (tables) from both databases and reconcile.
    rec_summary = compute_metrics_summary(
        prepare_analysis_population(record_db, job_id=matrix_job_id),
        expected_seeds=seed_tuple,
        n_resamples=200,
    )
    rep_summary = compute_metrics_summary(
        prepare_analysis_population(replay_db, job_id=matrix_job_id),
        expected_seeds=seed_tuple,
        n_resamples=200,
    )
    _reconcile_summaries(rec_summary, rep_summary)
    if rec_summary.get("provenance_class") != "synthetic":
        raise AssertionError("Recorded summary lost synthetic provenance")
    if rep_summary.get("provenance_class") != "replay":
        raise AssertionError("Replayed summary lost replay provenance")

    matrix_cache = cache_dir / f"{matrix_job_id}.jsonl"
    _export_with_manifest(
        output_dir / "matrix_summary.json",
        rec_summary,
        result_kind="matrix_summary",
        job_id=matrix_job_id,
        mode="live",
        provenance_class="synthetic",
        input_ids=tids,
        seeds=seed_tuple,
        attempt_ids=[a.run_id for a in matrix_ledger.attempts],
        prompts=prompts,
        cache_path=matrix_cache,
    )
    _export_with_manifest(
        output_dir / "replay_matrix_summary.json",
        rep_summary,
        result_kind="matrix_summary",
        job_id=matrix_job_id,
        mode="replay",
        provenance_class="replay",
        input_ids=tids,
        seeds=seed_tuple,
        attempt_ids=[a.run_id for a in replay_ledger.attempts],
        prompts=prompts,
        cache_path=matrix_cache,
    )

    # 4. Oracle sweep: tasks x oracle_k_values x seeds (5 x 5 x 3 = 75 cells by default).
    oracle_cfg = OracleSweepConfig(
        k_values=k_values,
        seeds=list(seed_tuple),
        tranche_size=25,
        concurrency=4,
    )
    oracle_outcome = await run_oracle_sweep(
        record_runner,
        tasks,
        oracle_cfg,
        sweep_id=oracle_sweep_id,
        budget=REHEARSAL_BUDGET,
    )
    expected_oracle = len(tasks) * len(k_values) * len(seed_tuple)
    oracle_runs = record_db.list_runs(job_id=oracle_sweep_id)
    if len(oracle_runs) != expected_oracle:
        raise AssertionError(
            f"Oracle sweep produced {len(oracle_runs)} runs, expected {expected_oracle}"
        )
    if any(r.status != "completed" or r.quality_composite is None for r in oracle_runs):
        raise AssertionError("Oracle sweep contains incomplete or unscored runs")
    oracle_invariants = _verify_run_invariants(
        record_db, job_id=oracle_sweep_id, expected_provenance="synthetic",
    )
    _export_with_manifest(
        output_dir / "oracle_report.json",
        {
            "sweep_id": oracle_outcome.sweep_id,
            "config_id": oracle_outcome.config_id,
            "cells": len(oracle_runs),
            "infeasible_count": len(oracle_outcome.infeasible),
            "provenance_class": "synthetic",
        },
        result_kind="oracle_sweep",
        job_id=oracle_sweep_id,
        mode="live",
        provenance_class="synthetic",
        input_ids=tids,
        seeds=seed_tuple,
        attempt_ids=[r.run_id for r in oracle_runs],
        prompts=prompts,
        cache_path=cache_dir / f"{oracle_sweep_id}.jsonl",
    )

    # 5. Injection / detection job (monitor_only, stratified denominators).
    inj_plan = InjectionPlan(
        config=InjectionConfig(
            enabled=True,
            rate=1.0,
            types=(FailureType.SILENT_TRUNCATION,),
            severity_weights={Severity.SUBTLE: 0.0, Severity.MODERATE: 0.0, Severity.GROSS: 1.0},
            min_tokens=1,
            min_truncation_chars=1,
            citation_patterns={"doi": True},
            sha256="rehearsal-injection-sha",
        ),
        off_topic_bank=("Unrelated gardening essay about pruning roses.",),
    )
    det_spec = JobSpec(
        job_id=detection_job_id,
        kind="detection",
        task_ids=tids,
        arms=("monitor_only",),
        seeds=seed_tuple,
        concurrency=4,
        tranche_size=15,
    )
    det_ledger = await run_job(
        record_runner,
        tasks,
        det_spec,
        budget=REHEARSAL_BUDGET,
        injection=inj_plan,
        progress_path=output_dir / "detection_ledger.json",
    )
    det_invariants = _verify_run_invariants(
        record_db, job_id=detection_job_id, expected_provenance="synthetic",
    )
    det_obs = observations_from_db(record_db, job_id=detection_job_id)
    det_report = build_denominator_report(det_obs)
    if (
        len(det_report.overall_by_stratum) != 3
        or len(det_report.cells) != 54
        or sum(cell.n_injections for cell in det_report.cells.values()) != len(det_obs)
    ):
        raise AssertionError(
            f"Detection report structure mismatch: strata={len(det_report.overall_by_stratum)}, "
            f"cells={len(det_report.cells)}, sum_n={sum(c.n_injections for c in det_report.cells.values())}, "
            f"obs={len(det_obs)}"
        )
    export_denominator_report(
        output_dir / "detection_report.json",
        det_report,
        job_id=detection_job_id,
        mode="live",
        provenance_class="synthetic",
        input_ids=tids,
        seeds=seed_tuple,
        attempt_ids=[a.run_id for a in det_ledger.attempts],
        cache_info=cache_identity(cache_dir / f"{detection_job_id}.jsonl", role="cache"),
    )
    validate_result_file(
        output_dir / "detection_report.json",
        expected_kind="detection_report",
        expected_job_id=detection_job_id,
        expected_provenance="synthetic",
    )

    # 6. Memory job (H5 deterministic shuffled order, isolated cold/warm sessions).
    mem_spec = JobSpec(
        job_id=memory_job_id,
        kind="memory",
        task_ids=tids,
        arms=("full",),
        seeds=(seed_tuple[0],),
        memory_conditions=("cold", "warm"),
        concurrency=1,
    )
    mem_ledger = await run_job(
        record_runner,
        tasks,
        mem_spec,
        budget=REHEARSAL_BUDGET,
        progress_path=output_dir / "memory_ledger.json",
    )
    if len(mem_ledger.scheduled) != len(tasks) * 2 or len(mem_ledger.pending) != 0:
        raise AssertionError("Memory rehearsal did not complete cold + warm sessions")
    mem_invariants = _verify_run_invariants(
        record_db, job_id=memory_job_id, expected_provenance="synthetic",
    )
    expected_h5_order = h5_task_order(tids, seed_tuple[0])
    mem_runs = record_db.list_runs(job_id=memory_job_id)
    mem_sessions = {(r.memory_scope.condition, r.memory_scope.session_id) for r in mem_runs if r.memory_scope}
    if len(mem_sessions) != 2 or {cond for cond, _ in mem_sessions} != {"cold", "warm"}:
        raise AssertionError(f"Memory rehearsal sessions not isolated: {sorted(mem_sessions)}")
    for r in mem_runs:
        sc = r.memory_scope
        if sc is None or sc.task_order != expected_h5_order or sc.task_order[sc.position] != r.task_id:
            raise AssertionError(f"Memory run {r.run_id} violated H5 task order/position")

    # 7. Failed retry path (one transient failure recovered on retry, one permanent failure).
    from oasis.eval.condition_audit import audit_condition as original_audit

    retry_tasks = tasks[:2]
    retry_spec = JobSpec(
        job_id=retry_job_id,
        kind="matrix",
        task_ids=tuple(t.task_id for t in retry_tasks),
        arms=("vanilla_fixed",),
        seeds=(seed_tuple[0],),
        concurrency=1,
        max_retries=1,
    )
    retried_once = False

    def _audit_with_rehearsal_failures(audit_db: Database, run: RunRecord, *, calls: int) -> None:
        nonlocal retried_once
        if run.task_id == retry_tasks[0].task_id and not retried_once:
            retried_once = True
            raise ValueError("rehearsal transient audit failure")
        if run.task_id == retry_tasks[1].task_id:
            raise ValueError("rehearsal permanent audit failure")
        original_audit(audit_db, run, calls=calls)

    with unittest.mock.patch(
        "oasis.eval.runner.audit_condition", side_effect=_audit_with_rehearsal_failures,
    ):
        retry_ledger = await run_job(
            record_runner,
            retry_tasks,
            retry_spec,
            budget=REHEARSAL_BUDGET,
            progress_path=output_dir / "retry_ledger.json",
        )
    if retry_ledger.retried != 2 or len(retry_ledger.succeeded) != 1 or len(retry_ledger.failed) != 1:
        raise AssertionError(
            f"Retry rehearsal unexpected outcome: retried={retry_ledger.retried}, "
            f"succeeded={len(retry_ledger.succeeded)}, failed={len(retry_ledger.failed)}"
        )
    t1_attempts = [a for a in retry_ledger.attempts if a.cell_key[0] == retry_tasks[0].task_id]
    t2_attempts = [a for a in retry_ledger.attempts if a.cell_key[0] == retry_tasks[1].task_id]
    if (
        [a.status for a in t1_attempts] != ["failed", "completed"]
        or t1_attempts[1].retry_of_run_id != t1_attempts[0].run_id
        or [a.status for a in t2_attempts] != ["failed", "failed"]
        or t2_attempts[1].retry_of_run_id != t2_attempts[0].run_id
    ):
        raise AssertionError("Retry attempt linkage or status sequence mismatch")
    retry_invariants = _verify_run_invariants(
        record_db, job_id=retry_job_id, expected_provenance="synthetic",
    )

    # 8. Secret scan across all recorded/replayed JSONL files.
    secret_findings: list[dict[str, Any]] = []
    for jsonl_file in sorted(cache_dir.rglob("*.jsonl")):
        findings = scan_secrets(jsonl_file)
        if findings:
            secret_findings.append({"file": str(jsonl_file), "findings": findings})
    if secret_findings:
        raise AssertionError(f"Secret scan failed on rehearsal caches: {secret_findings}")

    summary: dict[str, Any] = {
        "protocol": "step52-offline-rehearsal-v1",
        "arm_set": arm_set,
        "arms": list(arms),
        "tasks": list(tids),
        "seeds": list(seed_tuple),
        "provenance_class": "synthetic",
        "study_eligible": False,
        "primary_cells": expected_primary,
        "primary_completed": len(matrix_ledger.succeeded),
        "replay_cells": len(replay_ledger.scheduled),
        "replay_completed": len(replay_ledger.succeeded),
        "replay_network_calls": 0,
        "totals_match": True,
        "oracle_cells": len(oracle_runs),
        "detection_cells": len(det_ledger.scheduled),
        "detection_observations": len(det_obs),
        "memory_cells": len(mem_ledger.scheduled),
        "memory_h5_order_seed1": list(h5_task_order(tids, seed_tuple[0])),
        "retry": {
            "scheduled": len(retry_ledger.scheduled),
            "succeeded": len(retry_ledger.succeeded),
            "failed": len(retry_ledger.failed),
            "retried": retry_ledger.retried,
            "attempts": len(retry_ledger.attempts),
        },
        "invariants": {
            "matrix": matrix_invariants,
            "replay": replay_invariants,
            "oracle": oracle_invariants,
            "detection": det_invariants,
            "memory": mem_invariants,
            "retry": retry_invariants,
        },
        "secret_findings": 0,
        "repeat_commands": repeat_commands(output_dir, arm_set=arm_set),
    }
    _export_with_manifest(
        output_dir / "rehearsal_summary.json",
        summary,
        result_kind="api_export",
        job_id="rehearsal-summary",
        mode="replay",
        provenance_class="synthetic",
        input_ids=tids,
        seeds=seed_tuple,
        attempt_ids=[matrix_job_id, oracle_sweep_id, detection_job_id, memory_job_id, retry_job_id],
        prompts=prompts,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline Step 52 OASIS rehearsal")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--arm-set", choices=["factorial8", "langgraph10"], default="factorial8")
    args = parser.parse_args()
    if args.output_dir is not None:
        result = asyncio.run(run_offline_rehearsal(args.output_dir, arm_set=args.arm_set))
    else:
        with tempfile.TemporaryDirectory(prefix="oasis_rehearsal_") as tmp:
            result = asyncio.run(run_offline_rehearsal(Path(tmp), arm_set=args.arm_set))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
