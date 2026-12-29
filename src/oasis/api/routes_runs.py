"""Run lifecycle, streaming events (SSE), XAI decisions, and cancellation (API_SPEC.md)."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from typing import Any

import ulid
from fastapi import APIRouter, BackgroundTasks, HTTPException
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

    # Check global spend ceiling (NFR-3)
    ceiling = float(os.environ.get("OASIS_SPEND_CEILING_USD", "250.0"))
    if db.get_cumulative_spend() >= ceiling:
        raise HTTPException(
            status_code=429,
            detail={"code": "global_spend_limit", "message": "Global API spend ceiling reached"},
        )

    # Resolve or create task record
    task_id = req.task_id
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

    # Retrieve associated records
    tc = db.get_team_config(run_id)
    task = db.get_task(run.task_id)
    replacements = db.get_replacement_events(run_id)
    executed_swaps = sum(1 for r in replacements if r.outcome == "executed")
    denied_swaps = sum(1 for r in replacements if r.denied)

    # Parse budget
    budget_dict = (
        json.loads(run.budget_json)
        if isinstance(run.budget_json, str)
        else run.budget_json
    )

    # Compliance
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
        team_config_model = TeamConfigModel(
            config_id=tc.config_id,
            team_size=tc.team_size,
            origin=tc.origin,  # type: ignore[arg-type]
            topology=tc.topology,  # type: ignore[arg-type]
            roles=[RoleConfigModel(**r) for r in roles_data],
            justification="",
        )

    status_literal = (
        run.status
        if run.status in ("queued", "running", "completed", "halted_budget", "failed", "cancelled")
        else "completed"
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
        status=status_literal,  # type: ignore[arg-type]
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
        ),
        replacements=executed_swaps,
        replacements_denied=denied_swaps,
        replacements_pending=sum(1 for r in replacements if r.outcome == "pending"),
        final_output_ref=None if run.status == "halted_budget" else f"artifacts/{run.run_id}.md",
        best_output=run.best_output,
    )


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
        try:
            # Ground truth and blinded labels stay in evaluation storage.
            for budget_event in db.get_budget_events(run_id):
                yield f"event: budget_event\ndata: {budget_event.model_dump_json()}\n\n"

            for score in db.get_scores_for_run(run_id):
                payload = {"run_id": run_id, **score.model_dump(mode="json")}
                yield f"event: score_computed\ndata: {json.dumps(payload)}\n\n"

            for record in db.get_replacement_events(run_id):
                event, payload = replacement_message(record)
                yield f"event: {event}\ndata: {json.dumps(payload)}\n\n"

            # If already completed or cancelled, send termination event immediately
            current_run = db.get_run(run_id)
            if current_run and current_run.status in ("completed", "halted_budget", "failed", "cancelled"):
                yield f"event: run_completed\ndata: {json.dumps({'run_id': run_id, 'status': current_run.status})}\n\n"
                return

            # 2. Stream live events as they arrive
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    evt_name = msg.get("event", "message")
                    evt_data = json.dumps(msg.get("data", {}))
                    yield f"event: {evt_name}\ndata: {evt_data}\n\n"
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
