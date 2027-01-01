"""Run lifecycle, streaming events (SSE), XAI decisions, and cancellation (API_SPEC.md)."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import ulid
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import StreamingResponse

from oasis.api.schemas import (
    BudgetModel,
    CancelRunResponse,
    DecisionListResponse,
    DecisionRecordResponse,
    RoleConfigModel,
    RunComplianceModel,
    RunCreateRequest,
    RunCreateResponse,
    RunDetailResponse,
    RunQualityModel,
    RunTotalsModel,
    TeamConfigModel,
)
from oasis.api.spend import require_capacity
from oasis.db.models import Database, ReplacementEventRecord, RunRecord, TaskRecord
from oasis.eval.lifecycle import RunConflict
from oasis.eval.manifest import run_manifest
from oasis.replacement.events import ReplacementEvent

router = APIRouter(tags=["Runs"])
logger = logging.getLogger(__name__)

# In-memory pub/sub queues for live SSE broadcasting: run_id -> list of asyncio.Queue
_RUN_EVENT_SUBSCRIBERS: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)


def broadcast_run_event(run_id: str, event_type: str, data: dict[str, Any]) -> None:
    """Broadcast an execution event to all active SSE subscribers."""
    payload = {"event": event_type, "data": data}
    queues = _RUN_EVENT_SUBSCRIBERS.get(run_id, [])
    for q in queues:
        q.put_nowait(payload)


async def _execute_single_run(run_id: str, request: RunCreateRequest) -> None:
    """Execute a queued run in the background using the benchmark runner."""
    db = Database()
    run = db.get_run(run_id)
    if run is None or run.status != "queued":
        return

    task = db.get_task(run.task_id)
    if task is None:
        detail = f"Task {run.task_id!r} no longer exists"
    else:
        if (
            (request.task_id is not None and request.task_id != run.task_id)
            or (request.statement is not None and request.statement != task.statement)
            or (request.domain is not None and request.domain != task.domain)
        ):
            logger.error("Ignoring conflicting task for reserved run %s", run_id)
            return
        try:
            from oasis.eval.runner import BenchmarkRunner
            from oasis.rbe.budget import Budget

            runner = BenchmarkRunner(db=db, mode=request.mode)
            await runner.run_task(
                task,
                arm=request.arm,
                use_memory=request.use_memory, estimator=request.estimator, memory_scope=request.memory_scope,
                seed=request.seed,
                budget=Budget(**request.budget.model_dump()),
                framework=request.framework,
                run_id=run_id,
            )
            return
        except RunConflict:
            return
        except NotImplementedError as exc:
            logger.info("Run %s rejected by runner: %s", run_id, exc)
            detail = str(exc)
        except Exception as exc:  # noqa: BLE001 — report failures before the runner takes ownership.
            logger.error("Run %s failed in background (%s)", run_id, type(exc).__name__)
            detail = f"execution_error: {type(exc).__name__}"

    if db.update_run_status(run_id, "failed", status_detail=detail, queued_only=True):
        broadcast_run_event(run_id, "run_completed", {"run_id": run_id, "status": "failed"})


@router.post("/v1/runs", status_code=202, response_model=RunCreateResponse)
def create_run(
    req: RunCreateRequest,
    background_tasks: BackgroundTasks,
) -> RunCreateResponse:
    """Start or enqueue a run. Returns immediately with 202 Accepted (API_SPEC.md)."""
    db = Database()

    require_capacity(db, req.mode)
    if req.framework == "crewai":
        raise HTTPException(
            status_code=422,
            detail={
                "code": "adapter_unsupported",
                "message": "The crewai framework adapter is not supported for execution.",
            },
        )

    # Resolve or create task record
    task_id = req.task_id
    if task_id is not None and not task_id.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": "validation_error", "message": "task_id must not be blank"},
        )
    if req.statement is not None and not req.statement.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": "validation_error", "message": "statement must not be blank"},
        )
    if not task_id:
        if not req.statement or not req.domain:
            raise HTTPException(
                status_code=422,
                detail={"code": "validation_error", "message": "Either task_id or (statement + domain) must be provided"},
            )
        task_id = f"custom_{ulid.ULID()}"
        task_rec = TaskRecord(
            task_id=task_id,
            domain=req.domain,
            source="authored",
            statement=req.statement,
            split="eval",
        )
        db.insert_task(task_rec)
    else:
        # Check task existence
        existing_task = db.get_task(task_id)
        if not existing_task:
            if req.statement and req.domain:
                db.insert_task(
                    TaskRecord(
                        task_id=task_id,
                        domain=req.domain,
                        source="authored",
                        statement=req.statement,
                        split="eval",
                    )
                )
            else:
                raise HTTPException(
                    status_code=404,
                    detail={"code": "unknown_task", "message": f"Task '{task_id}' not found"},
                )
        elif (
            (req.statement is not None and req.statement != existing_task.statement)
            or (req.domain is not None and req.domain != existing_task.domain)
        ):
            raise HTTPException(
                status_code=422,
                detail={"code": "validation_error", "message": "Task content conflicts with the stored task"},
            )

    run_id = str(ulid.ULID())
    budget_dict = req.budget.model_dump()

    run_rec = RunRecord(
        run_id=run_id,
        task_id=task_id,
        arm=req.arm,
        seed=req.seed,
        framework=req.framework,
        mode=req.mode,
        budget_json=budget_dict,
        status="queued",
        started_at=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    try:
        run_rec.manifest_json = run_manifest(
            run_rec, use_memory=req.use_memory, estimator=req.estimator, memory_scope=req.memory_scope,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "validation_error", "message": str(exc)}) from exc
    db.create_run(run_rec)
    background_tasks.add_task(_execute_single_run, run_id, req)

    return RunCreateResponse(
        run_id=run_id,
        status="queued",
        events_url=f"/v1/runs/{run_id}/events",
    )


def _build_run_detail(db: Database, run: RunRecord) -> RunDetailResponse:
    """Serialize a persisted RunRecord without fabricating missing outputs or judge metadata."""
    run_id = run.run_id
    valid_statuses = ("queued", "running", "completed", "halted_budget", "failed", "cancelled")
    if run.status not in valid_statuses:
        raise HTTPException(
            status_code=500,
            detail={"code": "internal_error", "message": f"Invalid stored run status: {run.status!r}"},
        )

    tc = db.get_team_config(run_id)
    task = db.get_task(run.task_id)
    replacements = db.get_replacement_events(run_id)
    executed_swaps = sum(1 for r in replacements if r.outcome == "executed")
    denied_swaps = sum(1 for r in replacements if r.denied)

    scores = db.get_scores_for_run(run_id)
    l3_vals = [s.composite for s in scores if s.layer == "l3_verifier" and s.composite is not None]
    l2_vals = [s.composite for s in scores if s.layer == "l2_judge" and s.composite is not None]
    final_eval = run.manifest.get("final_evaluation")
    judge_model: str | None = None
    rubric_version: str | None = None
    if isinstance(final_eval, dict):
        if isinstance(final_eval.get("model"), str):
            judge_model = final_eval["model"]
        if final_eval.get("scorer") == "r3":
            rubric_version = "r3"
    for s in reversed(scores):
        if s.layer == "l2_judge" and rubric_version is None and s.rubric_version:
            rubric_version = s.rubric_version

    budget_dict = (
        json.loads(run.budget_json)
        if isinstance(run.budget_json, str)
        else run.budget_json
    )

    max_tokens = budget_dict.get("max_tokens", float("inf"))
    max_cost = budget_dict.get("max_cost_usd", float("inf"))
    max_wall = budget_dict.get("max_wall_seconds", float("inf"))
    max_calls = budget_dict.get("max_calls", float("inf"))

    tokens_ok = run.total_tokens <= max_tokens
    cost_ok = run.total_cost_usd <= max_cost
    wall_sec = (run.wall_ms or 0) / 1000.0
    wall_ok = wall_sec <= max_wall
    calls_ok = run.total_calls <= max_calls
    all_ok = tokens_ok and cost_ok and wall_ok and calls_ok

    sup_share = (
        (run.supervision_tokens / run.total_tokens)
        if run.total_tokens > 0
        else 0.0
    )

    team_config_model: TeamConfigModel | None = None
    if tc:
        roles_data = (
            json.loads(tc.roles_json)
            if isinstance(tc.roles_json, str)
            else tc.roles_json
        )
        tc_justification = ""
        for dec in db.get_decisions(run_id):
            if dec.decision in ("estimate_mvts", "retrieve_seed_hit"):
                tc_justification = dec.justification
                break
        team_config_model = TeamConfigModel(
            config_id=tc.config_id,
            team_size=tc.team_size,
            origin=tc.origin,  # type: ignore[arg-type]
            topology=tc.topology,  # type: ignore[arg-type]
            roles=[RoleConfigModel(**r) for r in roles_data],
            justification=tc_justification,
        )

    artifact_rel = f"artifacts/{run.run_id}.md"
    final_output_ref = (
        artifact_rel
        if run.status == "completed" and Path(artifact_rel).exists()
        else None
    )

    return RunDetailResponse(
        run_id=run.run_id,
        task_id=run.task_id,
        attempt_id=run.attempt_id,
        job_id=run.job_id,
        retry_of_run_id=run.retry_of_run_id,
        oracle_k=run.oracle_k,
        replay_session_id=run.replay_session_id,
        task_statement=task.statement if task else None,
        status=run.status,  # type: ignore[arg-type]
        status_detail=run.status_detail,
        arm=run.arm,
        seed=run.seed,
        framework=run.framework,
        config=team_config_model,
        budget=(
            BudgetModel.model_validate(budget_dict)
            if all(
                key in budget_dict
                for key in (
                    "max_tokens",
                    "max_cost_usd",
                    "max_wall_seconds",
                    "max_calls",
                )
            )
            else None
        ),
        totals=RunTotalsModel(
            tokens=run.total_tokens,
            cost_usd=round(run.total_cost_usd, 4),
            wall_seconds=round(wall_sec, 2),
            calls=run.total_calls,
            supervision_tokens=run.supervision_tokens,
            supervision_share=round(sup_share, 4),
        ),
        compliance=RunComplianceModel(
            tokens=tokens_ok,
            cost=cost_ok,
            wall=wall_ok,
            calls=calls_ok,
            all=all_ok,
        ),
        quality=RunQualityModel(
            composite=run.quality_composite,
            l3_verifier=l3_vals[-1] if l3_vals else None,
            l2_judge=l2_vals[-1] if l2_vals else None,
            judge_model=judge_model,
            rubric_version=rubric_version,
        ),
        replacements=executed_swaps,
        replacements_denied=denied_swaps,
        replacements_pending=sum(1 for r in replacements if r.outcome == "pending"),
        final_output_ref=final_output_ref,
        best_output=run.best_output,
    )


@router.get("/v1/runs", response_model=list[RunDetailResponse])
def list_runs_history(
    job_id: str | None = Query(None, description="Filter by benchmark job ID"),
    arm: str | None = Query(None, description="Filter by ablation arm"),
    status: str | None = Query(None, description="Filter by run status"),
    limit: int = Query(100, ge=1, le=500, description="Max runs to return"),
) -> list[RunDetailResponse]:
    """List persisted run history ordered newest-first from SQLite."""
    valid_statuses = {"queued", "running", "completed", "halted_budget", "failed", "cancelled"}
    if status is not None and status not in valid_statuses:
        raise HTTPException(
            status_code=422,
            detail={"code": "validation_error", "message": f"Invalid status filter: {status!r}"},
        )
    db = Database()
    runs = db.list_runs(job_id=job_id, arm=arm)
    if status is not None:
        runs = [r for r in runs if r.status == status]
    return [_build_run_detail(db, run) for run in runs[:limit]]


@router.get("/v1/runs/{run_id}", response_model=RunDetailResponse)
def get_run(run_id: str) -> RunDetailResponse:
    """Get full state and metrics for a run (API_SPEC.md)."""
    db = Database()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(
            status_code=404,
            detail={"code": "run_not_found", "message": f"Run '{run_id}' not found"},
        )
    return _build_run_detail(db, run)


@router.get("/v1/runs/{run_id}/decisions", response_model=DecisionListResponse)
def get_run_decisions(run_id: str) -> DecisionListResponse:
    """Retrieve full XAI decision trail for a run (FR-24, API_SPEC.md)."""
    db = Database()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(
            status_code=404,
            detail={"code": "run_not_found", "message": f"Run '{run_id}' not found"},
        )

    records = db.get_decisions(run_id)
    decisions = []
    for r in records:
        inputs_dict = (
            json.loads(r.inputs_json)
            if isinstance(r.inputs_json, str)
            else r.inputs_json
        )
        decisions.append(
            DecisionRecordResponse(
                decision_id=r.decision_id,
                ts=r.created_at,
                component=r.component,
                decision=r.decision,
                inputs=inputs_dict if isinstance(inputs_dict, dict) else {},
                justification=r.justification,
            )
        )

    return DecisionListResponse(decisions=decisions)


@router.post("/v1/runs/{run_id}/cancel", response_model=CancelRunResponse)
async def cancel_run(run_id: str) -> CancelRunResponse:
    """Return the committed result, including for a repeated or late request."""
    from oasis.eval.lifecycle import request_cancellation

    db = Database()
    committed = await request_cancellation(db, run_id)
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "run_not_found", "message": f"Run '{run_id}' not found"},
        )
    if committed:
        broadcast_run_event(run_id, "run_completed", {"run_id": run_id, "status": run.status})
    return CancelRunResponse.model_validate({"run_id": run_id, "status": run.status})


def replacement_message(record: ReplacementEventRecord) -> tuple[str, dict[str, Any]]:
    """Use the same event names and fields for live delivery and saved history."""
    name = "replacement_denied" if record.denied else "replacement"
    data = record.model_dump(mode="json")
    data["decision"] = "replacement_denied_budget" if record.outcome == "denied_budget" else None
    data["reason"] = {
        "denied_budget": "budget", "denied_cap": "cap",
        "denied_exhausted": "template_exhausted", "unsupported_adapter": "unsupported_adapter",
    }.get(record.outcome)
    return name, data


class ReplacementEventWriter:
    """Persist and publish the same representation used for reconnects."""

    def __init__(self, db: Database, *, apply: Callable[[ReplacementEvent], None] | None = None) -> None:
        self.db = db
        self.apply = apply
        self._pending: dict[str, ReplacementEvent] = {}

    def _publish(self, event_id: str) -> None:
        record = self.db.get_replacement_event(event_id)
        name, data = replacement_message(record)
        broadcast_run_event(record.run_id, name, data)

    def write(self, event: ReplacementEvent) -> None:
        if event.outcome == "executed" and self.apply is not None:
            self.apply(event)
        else:
            self.db.insert_replacement_event(ReplacementEventRecord.model_validate(event))
            if event.outcome == "pending":
                self._pending[event.event_id] = event
        self._publish(event.event_id)

    def confirm(self, event_id: str) -> None:
        if self.apply is None:
            self.db.resolve_pending_replacement(event_id, applied=True)
        else:
            self.apply(replace(self._pending[event_id], outcome="executed"))
        self._pending.pop(event_id, None)
        self._publish(event_id)

    def cancel(self, event_id: str) -> None:
        self.db.resolve_pending_replacement(event_id, applied=False)
        self._pending.pop(event_id, None)
        self._publish(event_id)

    def set_quality_after(self, event_id: str, value: float) -> None:
        self.db.set_replacement_quality_after(event_id, value)
        self._publish(event_id)


@router.get("/v1/runs/{run_id}/events")
async def stream_run_events(run_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) stream for real-time run monitoring (FR-25)."""
    db = Database()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(
            status_code=404,
            detail={"code": "run_not_found", "message": f"Run '{run_id}' not found"},
        )

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    _RUN_EVENT_SUBSCRIBERS[run_id].append(queue)

    async def event_generator() -> AsyncGenerator[str, None]:
        def _event_id(evt_name: str, data: dict[str, Any]) -> str | None:
            if evt_name == "budget_event" and data.get("event_id"):
                return f"budget:{data['event_id']}"
            if evt_name == "score_computed" and data.get("score_id"):
                return f"score:{data['score_id']}"
            if evt_name in ("replacement", "replacement_denied") and data.get("event_id"):
                return f"replacement:{data['event_id']}:{data.get('outcome', '')}:{data.get('quality_after', '')}"
            if evt_name == "run_completed":
                return f"run:{run_id}:completed:{data.get('status', '')}"
            return None

        def _format_sse(evt_name: str, data: dict[str, Any], eid: str | None) -> str:
            suffix = f"\nid: {eid}" if eid else ""
            return f"event: {evt_name}\ndata: {json.dumps(data)}{suffix}\n\n"

        seen_ids: set[str] = set()
        try:
            # Ground truth and blinded labels stay in evaluation storage.
            for budget_event in db.get_budget_events(run_id):
                payload = json.loads(budget_event.model_dump_json())
                eid = _event_id("budget_event", payload)
                if eid:
                    seen_ids.add(eid)
                yield _format_sse("budget_event", payload, eid)

            for score in db.get_scores_for_run(run_id):
                payload = {"run_id": run_id, **score.model_dump(mode="json")}
                eid = _event_id("score_computed", payload)
                if eid:
                    seen_ids.add(eid)
                yield _format_sse("score_computed", payload, eid)

            for record in db.get_replacement_events(run_id):
                event, payload = replacement_message(record)
                eid = _event_id(event, payload)
                if eid:
                    seen_ids.add(eid)
                yield _format_sse(event, payload, eid)

            # If already completed or cancelled, send termination event immediately
            current_run = db.get_run(run_id)
            if current_run and current_run.status in ("completed", "halted_budget", "failed", "cancelled"):
                payload = {"run_id": run_id, "status": current_run.status}
                yield _format_sse("run_completed", payload, _event_id("run_completed", payload))
                return

            # 2. Stream live events as they arrive
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    evt_name = msg.get("event", "message")
                    evt_data = dict(msg.get("data", {}))
                    eid = _event_id(evt_name, evt_data)
                    if eid and eid in seen_ids:
                        continue
                    if eid:
                        seen_ids.add(eid)
                    yield _format_sse(evt_name, evt_data, eid)
                    if evt_name == "run_completed":
                        break
                except TimeoutError:
                    # Keep-alive heartbeat comment
                    yield ": keep-alive\n\n"
        finally:
            if queue in _RUN_EVENT_SUBSCRIBERS[run_id]:
                _RUN_EVENT_SUBSCRIBERS[run_id].remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
