"""Resumable matrix, detection, and memory jobs with an atomic attempt ledger (Step 45)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import ulid
from pydantic import BaseModel, ConfigDict, Field, model_validator

from oasis.cm.scope import MemoryScope
from oasis.eval.injection.detection import load_detection_config
from oasis.eval.manifest import (
    build_result_manifest,
    cache_identity,
    classify_provenance,
    manifest_provenance,
    sha256_text,
    write_json_atomic,
    write_result_manifest,
)
from oasis.eval.study_design import ARMS, DESIGN, validate_framework

if TYPE_CHECKING:
    from oasis.db.models import Database, RunRecord, TaskRecord
    from oasis.eval.runner import BenchmarkRunner, InjectionPlan
    from oasis.rbe.budget import Budget

JobKind = Literal["matrix", "detection", "memory"]
MemoryCondition = Literal["cold", "warm"]
CellKey = tuple[str, str, int, MemoryCondition]


def h5_task_order(task_ids: Sequence[str], seed: int) -> tuple[str, ...]:
    """Return the prespecified H5 permutation ordered by SHA-256('h5:<seed>:<task_id>')."""
    if type(seed) is not int or seed < 1:
        raise ValueError(f"seed must be a positive integer, got {seed!r}")
    ordered = list(task_ids)
    if not ordered:
        raise ValueError("task_ids must not be empty")
    if len(set(ordered)) != len(ordered):
        raise ValueError("task_ids must be unique")
    return tuple(
        sorted(
            ordered,
            key=lambda tid: (
                hashlib.sha256(f"h5:{seed}:{tid}".encode()).hexdigest(),
                tid,
            ),
        )
    )


def session_id_for(job_id: str, seed: int, arm: str, condition: MemoryCondition) -> str:
    """Deterministic memory session ID isolated by job, seed, arm, and condition."""
    return f"{job_id}:{arm}:s{seed}:{condition}"


class JobSpec(BaseModel):
    """Validated specification for a resumable evaluation job."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    job_id: str = Field(min_length=1)
    kind: JobKind
    task_ids: tuple[str, ...]
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    framework: Literal["langgraph", "autogen"] = "langgraph"
    estimator: Literal["heuristic", "llm_planner"] = "heuristic"
    memory_conditions: tuple[MemoryCondition, ...] = ("cold",)
    concurrency: int = Field(default=4, ge=1)
    tranche_size: int = Field(default=10, ge=1)
    max_retries: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def check_spec(self) -> JobSpec:
        if not self.job_id.strip():
            raise ValueError("job_id must not be blank")
        if not self.task_ids or any(not tid.strip() for tid in self.task_ids):
            raise ValueError("task_ids must contain non-blank IDs")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be unique")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be non-empty and unique")
        if "oracle" in self.arms:
            raise ValueError("Use run_oracle_sweep for the oracle arm")
        unknown = [arm for arm in self.arms if arm not in ARMS]
        if unknown:
            raise ValueError(f"Unsupported benchmark arm(s): {unknown}")
        for arm in self.arms:
            validate_framework(arm, self.framework)
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(s < 1 for s in self.seeds):
            raise ValueError("seeds must be non-empty, unique positive integers")
        if not self.memory_conditions or len(set(self.memory_conditions)) != len(self.memory_conditions):
            raise ValueError("memory_conditions must be non-empty and unique")
        if self.kind == "detection":
            if self.arms != ("monitor_only",):
                raise ValueError("Detection jobs require arms=('monitor_only',)")
            if self.memory_conditions != ("cold",):
                raise ValueError("Detection jobs must use cold memory only")
            if self.estimator != "heuristic":
                raise ValueError("Detection jobs require the heuristic estimator")
        elif self.kind == "memory":
            if self.arms != ("full",):
                raise ValueError("Memory jobs require arms=('full',)")
            if self.estimator != "heuristic":
                raise ValueError("Memory jobs require the heuristic estimator")
        else:
            if "warm" in self.memory_conditions:
                raise ValueError("Primary matrix jobs must use cold memory only")
            if self.estimator == "llm_planner" and self.arms != ("tce_only",):
                raise ValueError("The planner comparison requires a separate tce_only job")
        return self


@dataclass(frozen=True)
class JobCell:
    """One scheduled cell in a job with its deterministic memory scope."""

    task_id: str
    arm: str
    seed: int
    condition: MemoryCondition
    position: int = 0
    task_order: tuple[str, ...] = ()

    @property
    def key(self) -> CellKey:
        return (self.task_id, self.arm, self.seed, self.condition)


@dataclass(frozen=True)
class AttemptEntry:
    """Persisted attempt belonging to one scheduled job cell."""

    run_id: str
    cell_key: CellKey
    status: str
    retry_of_run_id: str | None
    status_detail: str | None


@dataclass(frozen=True)
class JobLedger:
    """Reconciled status of every scheduled cell and persisted attempt."""

    job_id: str
    kind: JobKind
    config_id: str
    scheduled: tuple[CellKey, ...]
    succeeded: tuple[CellKey, ...]
    halted: tuple[CellKey, ...]
    failed: tuple[CellKey, ...]
    pending: tuple[CellKey, ...]
    retried: int
    stopped_reason: str | None
    attempts: tuple[AttemptEntry, ...]

    def __post_init__(self) -> None:
        sched = set(self.scheduled)
        if len(sched) != len(self.scheduled):
            raise ValueError("JobLedger scheduled cells must be unique")
        groups = [set(self.succeeded), set(self.halted), set(self.failed), set(self.pending)]
        union: set[CellKey] = set()
        for group in groups:
            if union & group:
                raise ValueError("JobLedger cell categories must be disjoint")
            union |= group
        if union != sched:
            raise ValueError("JobLedger categories must exactly partition scheduled cells")

    def as_dict(self) -> dict[str, Any]:
        def _fmt(keys: tuple[CellKey, ...]) -> list[dict[str, Any]]:
            return [
                {"task_id": tid, "arm": arm, "seed": seed, "condition": cond}
                for tid, arm, seed, cond in keys
            ]

        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "config_id": self.config_id,
            "counts": {
                "scheduled": len(self.scheduled),
                "succeeded": len(self.succeeded),
                "halted": len(self.halted),
                "failed": len(self.failed),
                "pending": len(self.pending),
                "retried": self.retried,
                "attempts": len(self.attempts),
            },
            "stopped_reason": self.stopped_reason,
            "succeeded": _fmt(self.succeeded),
            "halted": _fmt(self.halted),
            "failed": _fmt(self.failed),
            "pending": _fmt(self.pending),
            "attempts": [
                {
                    "run_id": entry.run_id,
                    "task_id": entry.cell_key[0],
                    "arm": entry.cell_key[1],
                    "seed": entry.cell_key[2],
                    "condition": entry.cell_key[3],
                    "status": entry.status,
                    "retry_of_run_id": entry.retry_of_run_id,
                    "status_detail": entry.status_detail,
                }
                for entry in self.attempts
            ],
        }


def job_config_id(
    spec: JobSpec,
    *,
    budget: Budget,
    mode: str,
    injection: InjectionPlan | None = None,
    provenance_class: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 identity over the full job manifest."""
    from oasis.eval.final_scoring import POLICY
    from oasis.eval.manifest import capture_environment

    env = capture_environment(strict=False)
    resolved_prov = provenance_class or classify_provenance(mode)
    payload: dict[str, Any] = {
        "spec": spec.model_dump(mode="json"),
        "budget": budget.model_dump(),
        "mode": mode,
        "provenance_class": resolved_prov,
        "git_commit": env["git_commit"],
        "git_dirty": env["git_dirty"],
        "git_status_sha256": env["git_status_sha256"],
        "design_version": DESIGN.version,
        "score_policy": POLICY,
        "turns_per_slot": DESIGN.turns_per_slot,
        "configured_models": env["model_identifiers"]["configured"],
        "config_sha256": env["config_sha256"],
        "scorer_versions": env["scorer_versions"],
        "config_hash": env["config_hash"],
    }
    if spec.kind == "detection":
        if injection is None or not injection.config.enabled:
            raise ValueError("Detection jobs require an enabled InjectionPlan")
        cfg = injection.config
        payload["injection"] = {
            "sha256": cfg.sha256,
            "rate": cfg.rate,
            "types": [t.value for t in cfg.types],
            "severity_weights": {k.value: v for k, v in sorted(cfg.severity_weights.items(), key=lambda kv: kv[0].value)},
            "min_tokens": cfg.min_tokens,
            "min_truncation_chars": cfg.min_truncation_chars,
            "off_topic_bank_sha256": hashlib.sha256(
                json.dumps(list(injection.off_topic_bank)).encode()
            ).hexdigest(),
            "substitution_pool_sha256": hashlib.sha256(
                json.dumps(list(injection.substitution_pool)).encode()
            ).hexdigest(),
            "detection_version": load_detection_config().version,
        }
    elif injection is not None and injection.config.enabled:
        raise ValueError(f"{spec.kind} jobs forbid failure injection")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def schedule_cells(spec: JobSpec) -> tuple[JobCell, ...]:
    """Build the deterministic schedule of cells for a matrix, detection, or memory job."""
    if spec.kind == "memory":
        cells: list[JobCell] = []
        for seed in sorted(spec.seeds):
            order = h5_task_order(spec.task_ids, seed)
            for condition in spec.memory_conditions:
                for pos, tid in enumerate(order):
                    cells.append(
                        JobCell(
                            task_id=tid,
                            arm="full",
                            seed=seed,
                            condition=condition,
                            position=pos,
                            task_order=order,
                        )
                    )
        return tuple(cells)

    ordered: list[JobCell] = []
    for tid in sorted(spec.task_ids):
        for arm in spec.arms:
            for seed in sorted(spec.seeds):
                ordered.append(JobCell(task_id=tid, arm=arm, seed=seed, condition="cold"))
    return tuple(ordered)


def _cell_key_from_run(run: RunRecord) -> CellKey:
    scope = run.memory_scope
    condition: MemoryCondition = scope.condition if scope is not None else "cold"
    return (run.task_id, run.arm, run.seed, condition)


def _validate_and_read_runs(
    db: Database,
    spec: JobSpec,
    config_id: str,
    mode: str,
    cells: tuple[JobCell, ...],
    *,
    provenance_class: str | None = None,
    allow_active: bool = False,
) -> tuple[list[RunRecord], dict[CellKey, RunRecord], dict[CellKey, list[RunRecord]]]:
    cells_by_key = {cell.key: cell for cell in cells}
    expected_injection = spec.kind == "detection"
    expected_prov = provenance_class or classify_provenance(mode)
    raw_runs = sorted(db.list_runs(job_id=spec.job_id), key=lambda r: (r.started_at or "", r.run_id))
    by_cell: dict[CellKey, list[RunRecord]] = {}
    latest_finished: dict[CellKey, RunRecord] = {}

    for run in raw_runs:
        manifest = run.manifest
        if manifest.get("job_config_id") != config_id or manifest.get("job_kind") != spec.kind:
            raise ValueError(
                f"Job manifest mismatch for run {run.run_id!r} in job {spec.job_id!r}"
            )
        run_prov = manifest_provenance(manifest)
        if run_prov != expected_prov:
            raise ValueError(
                f"Job manifest mismatch for run {run.run_id!r} in job {spec.job_id!r}: "
                f"provenance_class {run_prov!r} != {expected_prov!r}"
            )
        if run.oracle_k is not None:
            raise ValueError(
                f"Oracle run {run.run_id!r} cannot be mixed into {spec.kind} job {spec.job_id!r}"
            )
        if run.framework != spec.framework or run.mode != mode:
            raise ValueError(
                f"Job framework/mode mismatch for run {run.run_id!r} in job {spec.job_id!r}"
            )
        if bool(manifest.get("injection_enabled", False)) != expected_injection:
            raise ValueError(
                f"Injection contamination detected for run {run.run_id!r} in {spec.kind} job {spec.job_id!r}"
            )
        key = _cell_key_from_run(run)
        expected_cell = cells_by_key.get(key)
        if expected_cell is None:
            raise ValueError(
                f"Run {run.run_id!r} with cell {key} is outside job {spec.job_id!r} schedule"
            )
        if expected_cell.arm == "full":
            expected_scope = MemoryScope(
                session_id=session_id_for(spec.job_id, expected_cell.seed, expected_cell.arm, expected_cell.condition),
                condition=expected_cell.condition,
                position=expected_cell.position,
                task_order=expected_cell.task_order,
            )
            if run.memory_scope != expected_scope:
                raise ValueError(
                    f"Memory scope mismatch for run {run.run_id!r} in job {spec.job_id!r}"
                )
        if run.status in ("queued", "running"):
            if not allow_active:
                raise ValueError(
                    f"Job {spec.job_id!r} has active attempt {run.run_id!r} ({run.status})"
                )
            continue
        by_cell.setdefault(key, []).append(run)
        latest_finished[key] = run

    return raw_runs, latest_finished, by_cell


def build_job_ledger(
    db: Database,
    spec: JobSpec,
    config_id: str,
    mode: str,
    *,
    provenance_class: str | None = None,
    stopped_reason: str | None = None,
    allow_active: bool = False,
) -> JobLedger:
    """Reconcile scheduled cells and every persisted attempt in SQLite."""
    cells = schedule_cells(spec)
    raw_runs, latest_finished, by_cell = _validate_and_read_runs(
        db, spec, config_id, mode, cells, provenance_class=provenance_class, allow_active=allow_active,
    )
    succeeded: list[CellKey] = []
    halted: list[CellKey] = []
    failed: list[CellKey] = []
    pending: list[CellKey] = []
    retried = 0
    attempts: list[AttemptEntry] = []

    for run in raw_runs:
        if run.retry_of_run_id is not None:
            retried += 1
        attempts.append(
            AttemptEntry(
                run_id=run.run_id,
                cell_key=_cell_key_from_run(run),
                status=run.status,
                retry_of_run_id=run.retry_of_run_id,
                status_detail=run.status_detail,
            )
        )

    for cell in cells:
        history = by_cell.get(cell.key, [])
        if any(run.status == "completed" for run in history):
            succeeded.append(cell.key)
        elif cell.key in latest_finished:
            status = latest_finished[cell.key].status
            if status == "halted_budget":
                halted.append(cell.key)
            else:
                failed.append(cell.key)
        else:
            pending.append(cell.key)

    return JobLedger(
        job_id=spec.job_id,
        kind=spec.kind,
        config_id=config_id,
        scheduled=tuple(cell.key for cell in cells),
        succeeded=tuple(succeeded),
        halted=tuple(halted),
        failed=tuple(failed),
        pending=tuple(pending),
        retried=retried,
        stopped_reason=stopped_reason,
        attempts=tuple(attempts),
    )


def write_ledger_atomic(
    path: Path,
    ledger: JobLedger,
    *,
    manifest: dict[str, Any] | None = None,
) -> None:
    """Atomically write the job ledger JSON file and optional bound manifest sidecar."""
    write_json_atomic(path, ledger.as_dict())
    if manifest is not None:
        write_result_manifest(path, manifest)


async def run_job(
    runner: BenchmarkRunner,
    tasks: Sequence[TaskRecord],
    spec: JobSpec,
    *,
    budget: Budget | None = None,
    injection: InjectionPlan | None = None,
    progress_path: Path | None = None,
    cancel_event: asyncio.Event | None = None,
    replay_source_runs: Mapping[CellKey, str] | None = None,
) -> JobLedger:
    """Execute or safely resume a matrix, detection, or memory job."""
    from oasis.bench.population import evaluation_tasks
    from oasis.eval.runner import load_budget_profile
    from oasis.gateway.live import LiveSettings

    if replay_source_runs is not None:
        if runner.mode != "replay":
            raise ValueError("replay_source_runs is only valid in replay mode")
        for src_id in replay_source_runs.values():
            if not isinstance(src_id, str) or not src_id.strip():
                raise ValueError("replay_source_runs values must be non-blank run IDs")
    if runner.mode == "live" and runner.fake_llm is None:
        LiveSettings.load()
    task_list = list(tasks)
    if len({task.task_id for task in task_list}) != len(task_list):
        raise ValueError("Job tasks must have unique task IDs")
    if {task.task_id for task in task_list} != set(spec.task_ids):
        raise ValueError("Provided tasks do not match spec.task_ids")
    if any(task.split != "eval" for task in task_list):
        raise ValueError("Job accepts evaluation-split tasks only (FR-3)")
    approved = evaluation_tasks(runner.db, task_list)
    by_id = {task.task_id: task for task in approved}
    run_budget = budget or load_budget_profile("moderate")
    provenance_class = classify_provenance(runner.mode, using_fake_llm=runner.fake_llm is not None)
    config_id = job_config_id(
        spec, budget=run_budget, mode=runner.mode, injection=injection,
        provenance_class=provenance_class,
    )
    cells = schedule_cells(spec)

    # Validate existing attempts up front before dispatching any new work.
    _, latest_finished, by_cell = _validate_and_read_runs(
        runner.db, spec, config_id, runner.mode, cells,
        provenance_class=provenance_class, allow_active=False,
    )
    completed_keys = {
        key for key, history in by_cell.items() if any(run.status == "completed" for run in history)
    }
    remaining = [cell for cell in cells if cell.key not in completed_keys]

    semaphore = asyncio.Semaphore(spec.concurrency)
    state_lock = asyncio.Lock()
    replay_session_id = str(ulid.ULID()) if runner.mode == "replay" else None
    stopped_reason: str | None = None
    prompt_hashes = {task.task_id: sha256_text(task.statement) for task in approved}
    cache_path = runner.cache_dir / f"{spec.job_id}.jsonl"

    def _ledger_manifest(ledger: JobLedger) -> dict[str, Any]:
        return build_result_manifest(
            result_kind="job_ledger",
            job_id=spec.job_id,
            mode=runner.mode,
            provenance_class=provenance_class,
            input_ids=list(spec.task_ids),
            seeds=list(spec.seeds),
            attempt_ids=[entry.run_id for entry in ledger.attempts],
            prompts=prompt_hashes,
            cache_info=cache_identity(cache_path, role="input_cache" if runner.mode == "replay" else "cache"),
            extra={"job_kind": spec.kind, "job_config_id": config_id},
            strict=False,
        )

    def _checkpoint(reason: str | None = None, *, allow_active: bool = True) -> JobLedger:
        ledger = build_job_ledger(
            runner.db, spec, config_id, runner.mode,
            provenance_class=provenance_class,
            stopped_reason=reason, allow_active=allow_active,
        )
        if progress_path is not None:
            write_ledger_atomic(progress_path, ledger, manifest=_ledger_manifest(ledger))
        return ledger

    def _memory_scope(cell: JobCell) -> MemoryScope | None:
        if cell.arm != "full":
            return None
        return MemoryScope(
            session_id=session_id_for(spec.job_id, cell.seed, cell.arm, cell.condition),
            condition=cell.condition,
            position=cell.position,
            task_order=cell.task_order,
        )

    async def execute_cell(cell: JobCell) -> None:
        nonlocal stopped_reason
        if stopped_reason is not None:
            return
        if cancel_event is not None and cancel_event.is_set():
            stopped_reason = "cancelled"
            return
        if runner.spend.snapshot().blocked:
            stopped_reason = "spend_ceiling_reached"
            return

        async with semaphore:
            attempt = 0
            while attempt <= spec.max_retries:
                if stopped_reason is not None:
                    return
                if cancel_event is not None and cancel_event.is_set():
                    stopped_reason = "cancelled"
                    return
                if runner.spend.snapshot().blocked:
                    stopped_reason = "spend_ceiling_reached"
                    return
                run_id = str(ulid.ULID())
                async with state_lock:
                    prev = latest_finished.get(cell.key)
                    retry_of = prev.run_id if prev is not None else None
                try:
                    run = await runner.run_task(
                        by_id[cell.task_id],
                        arm=cell.arm,
                        seed=cell.seed,
                        budget=run_budget,
                        framework=spec.framework,
                        job_id=spec.job_id,
                        run_id=run_id,
                        retry_of_run_id=retry_of,
                        replay_session_id=replay_session_id,
                        replay_source_run_id=(
                            replay_source_runs.get(cell.key)
                            if replay_source_runs is not None
                            else None
                        ),
                        estimator=spec.estimator,
                        memory_scope=_memory_scope(cell),
                        study=True,
                        injection=injection if spec.kind == "detection" else None,
                        job_config_id=config_id,
                        job_kind=spec.kind,
                    )
                    async with state_lock:
                        latest_finished[cell.key] = run
                        _checkpoint(stopped_reason, allow_active=True)
                    if run.status in ("completed", "halted_budget", "cancelled"):
                        if run.status == "cancelled":
                            stopped_reason = "cancelled"
                        return
                except asyncio.CancelledError:
                    stopped_reason = "cancelled"
                    recorded = runner.db.get_run(run_id)
                    if recorded is not None and recorded.status not in ("queued", "running"):
                        async with state_lock:
                            latest_finished[cell.key] = recorded
                    async with state_lock:
                        _checkpoint("cancelled", allow_active=True)
                    raise
                except Exception:  # noqa: BLE001 — failed attempts remain persisted in SQLite.
                    recorded = runner.db.get_run(run_id)
                    if recorded is not None and recorded.status not in ("queued", "running"):
                        async with state_lock:
                            latest_finished[cell.key] = recorded
                    async with state_lock:
                        _checkpoint(stopped_reason, allow_active=True)
                attempt += 1

    try:
        if spec.kind == "memory":
            # Each (seed, condition) session runs strictly in H5 order so later tasks see only earlier completions.
            streams: dict[tuple[int, MemoryCondition], list[JobCell]] = {}
            for cell in remaining:
                streams.setdefault((cell.seed, cell.condition), []).append(cell)

            async def run_stream(stream_cells: list[JobCell]) -> None:
                for cell in stream_cells:
                    if stopped_reason is not None:
                        return
                    await execute_cell(cell)

            await asyncio.gather(*(run_stream(stream) for stream in streams.values()))
        else:
            for idx in range(0, len(remaining), spec.tranche_size):
                if cancel_event is not None and cancel_event.is_set():
                    stopped_reason = "cancelled"
                    break
                if runner.spend.snapshot().blocked:
                    stopped_reason = "spend_ceiling_reached"
                    break
                tranche = remaining[idx : idx + spec.tranche_size]
                await asyncio.gather(*(execute_cell(cell) for cell in tranche))
                if stopped_reason is not None:
                    break
    finally:
        if progress_path is not None:
            ledger = build_job_ledger(
                runner.db, spec, config_id, runner.mode,
                provenance_class=provenance_class,
                stopped_reason=stopped_reason, allow_active=True,
            )
            write_ledger_atomic(progress_path, ledger, manifest=_ledger_manifest(ledger))

    return build_job_ledger(
        runner.db, spec, config_id, runner.mode,
        provenance_class=provenance_class,
        stopped_reason=stopped_reason, allow_active=False,
    )
