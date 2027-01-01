"""Pydantic schemas and serialization models for OASIS REST API (API_SPEC.md).

Conventions:
- All identifiers are ULIDs.
- All timestamps are UTC RFC 3339.
- Error envelope follows single pattern: {"error": {"code": ..., "message": ..., "details": ...}}.
- Budget strictly accepts exactly four dimensions: max_tokens, max_cost_usd, max_wall_seconds, max_calls (FR-5).
"""

from __future__ import annotations

import datetime
import math
from typing import Any, Literal

import ulid
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from oasis.cm.scope import MemoryScope
from oasis.eval.study_design import ARMS, DEFAULT_MATRIX_ARMS

# =====================================================================
# Error Envelope
# =====================================================================


class ErrorDetail(BaseModel):
    """Detailed error object."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    """Single unified error envelope across all endpoints (API_SPEC.md)."""

    error: ErrorDetail


# =====================================================================
# Budget & Team Configuration
# =====================================================================


class BudgetModel(BaseModel):
    """Budget over exactly four dimensions (FR-5, ADR-002).

    extra='forbid' ensures GPU, RAM, or unknown dimensions are strictly rejected.
    """

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(gt=0, description="Max total tokens")
    max_cost_usd: float = Field(gt=0.0, allow_inf_nan=False, description="Max dollar cost")
    max_wall_seconds: float = Field(gt=0.0, allow_inf_nan=False, description="Max wall-clock seconds")
    max_calls: int = Field(gt=0, description="Max provider calls")

    @field_validator("max_tokens", "max_calls", mode="before")
    @classmethod
    def reject_bool_and_non_int(cls, value: object) -> int:
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected a positive integer, got {value!r}")
        return value

    @field_validator("max_cost_usd", "max_wall_seconds", mode="before")
    @classmethod
    def reject_bool_and_non_finite_float(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"Expected a finite positive number, got {value!r}")
        return float(value)


class RoleConfigModel(BaseModel):
    """Specification of an agent role in a team configuration."""

    role: str
    template_id: str = "fast_cheap"
    model: str = "gpt-4o-mini-2024-07-18"
    temperature: float = 0.2
    est_tokens: int = 1000
    est_cost_usd: float = 0.001
    est_wall_seconds: float = 5.0
    est_calls: int = 1


class TeamConfigModel(BaseModel):
    """Team configuration returned by plan/estimator."""

    config_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    team_size: int
    origin: Literal["estimator", "memory", "baseline", "oracle"] = "estimator"
    topology: Literal["linear", "hub_and_spoke", "parallel", "ag2_captainagent"] = "hub_and_spoke"
    roles: list[RoleConfigModel] = Field(default_factory=list)
    justification: str = ""


# =====================================================================
# Estimation and Planning
# =====================================================================


class EstimateRequest(BaseModel):
    """Request for complexity estimation (POST /v1/estimate)."""

    statement: str
    domain: Literal[
        "code_generation",
        "research_qa",
        "quant_analysis",
        "support_triage",
        "content_generation",
    ]
    estimator: Literal["heuristic", "llm_planner"] = "heuristic"

    @field_validator("statement")
    @classmethod
    def statement_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("statement must not be blank")
        return value


class EstimateResponse(BaseModel):
    """Response from complexity estimation (POST /v1/estimate)."""

    mvts: int
    subscores: dict[str, float]
    weights: dict[str, float]
    contributions: dict[str, float]
    subtasks: list[str] = Field(default_factory=list)
    justification: str
    latency_ms: float = 0.0


class PlanRequest(BaseModel):
    """Request for team planning with memory & pre-execution enforcement."""

    statement: str
    domain: Literal[
        "code_generation",
        "research_qa",
        "quant_analysis",
        "support_triage",
        "content_generation",
    ]
    budget: BudgetModel
    use_memory: bool = True
    memory_run_id: str | None = None
    framework: Literal["langgraph", "autogen", "crewai"] = "langgraph"
    pareto: bool = False

    @field_validator("statement")
    @classmethod
    def plan_statement_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("statement must not be blank")
        return value


class MemoryHitModel(BaseModel):
    """Matched record from Configuration Memory."""

    mem_id: str
    similarity: float
    prior_quality: float


class ReductionRecordModel(BaseModel):
    """Record of role merge/prune forced by a budget dimension."""

    from_size: int
    to_size: int
    binding: Literal["tokens", "cost", "wall", "calls"]
    merged: list[str]
    justification: str


class EnforcementProjectionModel(BaseModel):
    """Cost/resource projection after enforcement."""

    tokens: int
    cost_usd: float
    wall_seconds: float
    calls: int


class EnforcementResultModel(BaseModel):
    """Result of RBE pre-execution reduction."""

    feasible: bool
    reductions: list[ReductionRecordModel] = Field(default_factory=list)
    projection: EnforcementProjectionModel


class PlanResponse(BaseModel):
    """Response from POST /v1/plan."""

    config: TeamConfigModel
    memory_hit: MemoryHitModel | None = None
    enforcement: EnforcementResultModel
    budget_frontier: list[dict[str, Any]] | None = None
    decisions: list[DecisionRecordResponse] = Field(default_factory=list)


# =====================================================================
# Runs
# =====================================================================

VALID_ARMS = (*ARMS, "oracle")


class InjectionConfigModel(BaseModel):
    """Configuration for failure injection (FR-28)."""

    enabled: bool = False
    rate: float = 0.0
    types: list[str] = Field(default_factory=list)


class RunCreateRequest(BaseModel):
    """Request to initiate a run (POST /v1/runs)."""

    budget: BudgetModel
    task_id: str | None = None
    statement: str | None = None
    domain: (
        Literal[
            "code_generation",
            "research_qa",
            "quant_analysis",
            "support_triage",
            "content_generation",
        ]
        | None
    ) = None
    arm: str = "full"
    estimator: Literal["heuristic", "llm_planner"] = "heuristic"
    use_memory: bool = False
    memory_scope: MemoryScope | None = None
    framework: Literal["langgraph", "autogen", "crewai"] = "langgraph"
    seed: int = 1
    mode: Literal["live", "replay"] = "replay"
    injection: InjectionConfigModel = Field(default_factory=InjectionConfigModel)

    @field_validator("memory_scope")
    @classmethod
    def check_memory_scope(cls, value: MemoryScope | None, info: ValidationInfo) -> MemoryScope | None:
        if value is not None and not (info.data.get("use_memory") or info.data.get("arm") == "full"):
            raise ValueError("A memory scope requires memory lookup")
        return value

    @field_validator("estimator")
    @classmethod
    def check_estimator_arm(cls, value: str, info: ValidationInfo) -> str:
        if value == "llm_planner" and info.data.get("arm") in ARMS and not ARMS[info.data["arm"]].sizing:
            raise ValueError("The planner requires a TCE arm")
        return value

    @field_validator("use_memory")
    @classmethod
    def check_memory_arm(cls, value: bool, info: ValidationInfo) -> bool:
        if value and info.data.get("arm") not in ("tce_rbe", "full"):
            raise ValueError("Memory lookup requires the tce_rbe or full arm")
        return value

    @field_validator("statement", "task_id")
    @classmethod
    def optional_text_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Field must not be blank")
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def validate_seed(cls, value: object) -> int:
        if type(value) is not int or value < 1:
            raise ValueError(f"seed must be a positive integer, got {value!r}")
        return value

    @field_validator("injection")
    @classmethod
    def reject_unsupported_injection(cls, value: InjectionConfigModel) -> InjectionConfigModel:
        if value.enabled:
            raise ValueError("Failure injection is not supported on /v1/runs; use the evaluation job runner")
        return value

    @field_validator("arm")
    @classmethod
    def validate_arm(cls, v: str) -> str:
        if v not in VALID_ARMS:
            raise ValueError(f"Invalid arm: {v}. Must be one of {VALID_ARMS}")
        if v == "oracle":
            raise ValueError("The oracle arm must be executed through run_oracle_sweep")
        return v


class RunCreateResponse(BaseModel):
    """Immediate 202 Accepted response for run creation."""

    run_id: str
    status: Literal["queued", "running"] = "queued"
    events_url: str


class RunTotalsModel(BaseModel):
    """Final run resource consumption totals."""

    tokens: int = 0
    cost_usd: float = 0.0
    wall_seconds: float = 0.0
    calls: int = 0
    supervision_tokens: int = 0
    supervision_share: float = 0.0


class RunComplianceModel(BaseModel):
    """Compliance boolean flags against declared budget dimensions."""

    tokens: bool = True
    cost: bool = True
    wall: bool = True
    calls: bool = True
    all: bool = True


class RunQualityModel(BaseModel):
    """Multi-layer quality evaluations."""

    composite: float | None = None
    l3_verifier: float | None = None
    l2_judge: float | None = None
    judge_model: str | None = None
    rubric_version: str | None = None


class RunDetailResponse(BaseModel):
    """Detailed run state (GET /v1/runs/{id})."""

    run_id: str
    attempt_id: str
    job_id: str | None = None
    retry_of_run_id: str | None = None
    oracle_k: int | None = None
    replay_session_id: str | None = None
    task_id: str | None = None
    task_statement: str | None = None
    status: Literal[
        "queued", "running", "completed", "halted_budget", "failed", "cancelled"
    ]
    status_detail: str | None = None
    arm: str
    seed: int
    framework: str
    config: TeamConfigModel | None = None
    budget: BudgetModel | None = None
    totals: RunTotalsModel
    compliance: RunComplianceModel
    quality: RunQualityModel
    replacements: int = 0
    replacements_denied: int = 0
    replacements_pending: int = 0
    final_output_ref: str | None = None
    best_output: dict[str, str] | None = None


class DecisionRecordResponse(BaseModel):
    """Single decision log entry in GET /v1/runs/{id}/decisions."""

    decision_id: str
    ts: str
    component: str
    decision: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    justification: str


class DecisionListResponse(BaseModel):
    """Full decision list response for a run."""

    decisions: list[DecisionRecordResponse]


class CancelRunResponse(BaseModel):
    """Response after cancelling a run."""

    run_id: str
    status: Literal["cancelled", "failed", "completed", "halted_budget"] = "cancelled"


# =====================================================================
# Memory, Templates, Benchmark & Ops
# =====================================================================


class MemorySearchItem(BaseModel):
    """Memory search result item."""

    mem_id: str
    domain: str
    statement: str
    similarity: float
    prior_quality: float
    prior_cost_usd: float
    config: dict[str, Any]


class TemplateItem(BaseModel):
    """Agent template specification from Agent Template Library."""

    template_id: str
    model: str
    temperature: float
    system_prompt_hash: str = ""
    mean_historical_cost: float | None = None


class BenchmarkJobRequest(BaseModel):
    """Launch benchmark matrix job (POST /v1/benchmark/jobs)."""

    name: str
    task_split: Literal["eval"] = "eval"
    memory_condition: Literal["cold", "warm"] = "cold"
    arms: list[str] = Field(default_factory=lambda: list(DEFAULT_MATRIX_ARMS), min_length=1)
    framework: Literal["langgraph", "autogen"] = "langgraph"
    estimator: Literal["heuristic", "llm_planner"] = "heuristic"
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1)
    budget_profile: Literal["tight", "moderate", "generous"] = "moderate"
    concurrency: int = Field(default=8, ge=1)
    mode: Literal["live", "replay"] = "replay"

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name must not be blank")
        return value

    @field_validator("seeds", mode="before")
    @classmethod
    def validate_seeds(cls, value: object) -> list[int]:
        if not isinstance(value, list) or not value:
            raise ValueError("seeds must be a non-empty list of positive integers")
        for item in value:
            if type(item) is not int or item < 1:
                raise ValueError(f"seeds must contain positive integers, got {item!r}")
        if len(set(value)) != len(value):
            raise ValueError("seeds must not contain duplicates")
        return value

    @field_validator("arms")
    @classmethod
    def validate_arms(cls, value: list[str]) -> list[str]:
        supported_names = set(VALID_ARMS[:-1])
        unknown = set(value) - supported_names
        if unknown:
            raise ValueError(f"Invalid benchmark arm(s): {sorted(unknown)}")
        return value


class BenchmarkJobResponse(BaseModel):
    """Job creation acknowledgement."""

    job_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    name: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    status_detail: str | None = None
    total_runs: int
    completed_runs: int = 0
    failed_runs: int = 0
    spend_usd: float = 0.0
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


class HealthResponse(BaseModel):
    """Health readiness check (/healthz)."""

    status: Literal["ok", "degraded", "down"]
    components: dict[str, bool]
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


class VersionResponse(BaseModel):
    """Version metadata (/v1/version)."""

    version: str = "0.1.0"
    git_commit: str
    config_hashes: dict[str, str]
    pinned_models: dict[str, str]


class SpendResponse(BaseModel):
    """Cumulative spend against global ceiling (/v1/spend)."""

    cumulative_spend_usd: float
    reserved_usd: float = 0.0
    ceiling_usd: float
    kill_multiplier: float
    kill_ceiling_usd: float
    ceiling_exceeded: bool
