"""Estimation and team planning routes: /v1/estimate and /v1/plan (API_SPEC.md)."""

from __future__ import annotations

from typing import Any, Literal

import ulid
from fastapi import APIRouter, HTTPException

from oasis.api.schemas import (
    DecisionRecordResponse,
    EnforcementProjectionModel,
    EnforcementResultModel,
    EstimateRequest,
    EstimateResponse,
    MemoryHitModel,
    PlanRequest,
    PlanResponse,
    ReductionRecordModel,
    RoleConfigModel,
    TeamConfigModel,
)
from oasis.api.spend import require_capacity
from oasis.cm import ConfigMemory, IncompatibleEmbeddingError, load_cm_config
from oasis.db.models import Database
from oasis.db.sinks import SQLiteMemoryStore
from oasis.rbe.budget import Budget
from oasis.rbe.reducer import BudgetInfeasibleError, TeamReducer
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.tce import estimate, load_complexity_config
from oasis.tce.roles import roles_for_size, roles_from_memory
from oasis.xai.decision_log import DecisionLog, InMemorySink

router = APIRouter(tags=["Estimation & Planning"])


@router.post("/v1/estimate", response_model=EstimateResponse)
def estimate_complexity(req: EstimateRequest) -> EstimateResponse:
    """Compute a standalone estimate without creating a run."""
    if req.estimator == "llm_planner":
        raise HTTPException(
            status_code=422,
            detail={"code": "validation_error", "message": "Use a budgeted /v1/runs request for llm_planner."},
        )
    result = estimate(req.statement, domain=req.domain)
    return EstimateResponse.model_validate(result.model_dump())


@router.post("/v1/plan", response_model=PlanResponse)
def plan_team(req: PlanRequest) -> PlanResponse:
    """Memory lookup, estimation, and pre-execution budget reduction (FR-6, API_SPEC.md)."""
    db = Database()

    require_capacity(db)
    if req.framework == "crewai":
        raise HTTPException(
            status_code=422,
            detail={
                "code": "adapter_unsupported",
                "message": "The crewai framework adapter is not supported for execution.",
            },
        )

    config_id = str(ulid.ULID())
    history = InMemorySink()
    preview_log = DecisionLog(config_id, history)
    complexity = load_complexity_config()
    encoder = MiniLMEmbedder(complexity.sbert_model)
    memory_hit: MemoryHitModel | None = None
    seed_config: dict[str, Any] | None = None
    if req.use_memory:
        task = None
        if req.memory_run_id:
            run = db.get_run(req.memory_run_id)
            task = db.get_task(run.task_id) if run else None
            if task is None or (task.statement, task.domain) != (req.statement, req.domain):
                raise HTTPException(
                    status_code=422, detail={"code": "validation_error", "message": "Memory run must match the task."},
                )
        store = SQLiteMemoryStore(db, req.memory_run_id or config_id)
        memory = ConfigMemory(load_cm_config(), store, encoder, preview_log)
        try:
            retrieval = memory.retrieve(
                req.statement, domain=req.domain, exclude_run_ids=set(), exclude_task_ids=set(),
                task_id=task.task_id if task else None,
            )
        except IncompatibleEmbeddingError as exc:
            raise HTTPException(
                status_code=422, detail={"code": "incompatible_embedding", "message": str(exc)},
            ) from exc
        if retrieval.seed is not None:
            best = retrieval.neighbours[0]
            memory_hit = MemoryHitModel(
                mem_id=best.mem_id, similarity=best.similarity, prior_quality=best.prior_quality,
            )
            seed_config = retrieval.seed

    # 2. Team Generation (either from memory or TCE estimate)
    roles: list[dict[str, Any]] = []
    origin: Literal["estimator", "memory", "baseline", "oracle"] = (
        "memory" if seed_config is not None else "estimator"
    )

    if seed_config is not None:
        try:
            roles = roles_from_memory(seed_config)
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=422, detail={"code": "invalid_memory_seed", "message": str(exc)},
            ) from exc
        justification = f"Seeded from memory ({memory_hit.mem_id if memory_hit else ''})"
    else:
        result = estimate(
            req.statement, domain=req.domain, config=complexity, embedder=encoder, decision_log=preview_log,
        )
        mvts, justification = result.mvts, result.justification
        roles = roles_for_size(mvts)

    # 3. RBE Pre-Execution Reduction (FR-6)
    rbe_budget = Budget(
        max_tokens=req.budget.max_tokens,
        max_cost_usd=req.budget.max_cost_usd,
        max_wall_seconds=req.budget.max_wall_seconds,
        max_calls=req.budget.max_calls,
    )
    reducer = TeamReducer(decision_log=preview_log)

    try:
        reduced_team, reduction_log = reducer.reduce(roles, rbe_budget)
    except BudgetInfeasibleError as err:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "budget_infeasible",
                "message": str(err),
                "details": {"binding": err.binding_constraint},
            },
        ) from err

    # 4. Assemble Final Response
    reductions: list[ReductionRecordModel] = []
    for r in reduction_log:
        reductions.append(
            ReductionRecordModel(
                from_size=r["from_size"],
                to_size=r["to_size"],
                binding=r["binding_constraint"],
                merged=r["merged_roles"],
                justification=r["justification"],
            )
        )

    projected = reducer.project_cost(reduced_team, rbe_budget)
    projection = EnforcementProjectionModel(
        tokens=int(projected["max_tokens"]),
        cost_usd=projected["max_cost_usd"],
        wall_seconds=projected["max_wall_seconds"],
        calls=int(projected["max_calls"]),
    )

    enforcement_result = EnforcementResultModel(
        feasible=True,
        reductions=reductions,
        projection=projection,
    )

    final_roles = [RoleConfigModel(**r) for r in reduced_team]
    config_model = TeamConfigModel(
        config_id=config_id,
        team_size=len(reduced_team),
        origin=origin,
        topology="hub_and_spoke",
        roles=final_roles,
        justification=justification,
    )

    preview_log.seal()
    return PlanResponse(
        decisions=[
            DecisionRecordResponse(
                decision_id=row.decision_id, ts=row.created_at, component=row.component,
                decision=row.decision, inputs=row.inputs, justification=row.justification,
            )
            for row in history.records
        ],
        config=config_model,
        memory_hit=memory_hit,
        enforcement=enforcement_result,
    )
