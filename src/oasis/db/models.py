"""Typed accessors and repository over the SQLite schema in docs/DATABASE.md.

Implements the following tables:
task, run, team_config, agent_instance, agent_output, score, budget_event,
replacement_event, config_memory, decision_log, injected_failure, oracle_sweep,
judge_validation, injection_detection.

Operational constraints (docs/DATABASE.md):
- WAL mode, foreign_keys=ON, busy_timeout=5000.
- Serialized writes via a threading lock / queue for safe multi-worker execution.
- Score layers (L1, L2, L3) are never collapsed before storage (FR-15).
- Every decision has a non-empty justification string (FR-24).
"""

from __future__ import annotations

import datetime
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import ulid
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    Json,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)

from oasis.cm.scope import MemoryScope
from oasis.db.migrate import get_db_path, init_connection

# =====================================================================
# Typed Records (Pydantic models)
# =====================================================================


class TaskRecord(BaseModel):
    """Benchmark task definition (docs/DATABASE.md)."""

    model_config = ConfigDict(from_attributes=True)

    task_id: str
    domain: str
    source: str
    statement: str
    split: str
    source_ref: str | None = None
    reference_answer: str | None = None
    verifier_type: str | None = None
    verifier_spec: str | dict[str, Any] | None = None
    complexity_label: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


class RunRecord(BaseModel):
    """Run tracking record (docs/DATABASE.md)."""

    model_config = ConfigDict(from_attributes=True)

    run_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    task_id: str
    arm: str
    seed: int
    framework: str
    mode: str
    budget_json: str | dict[str, Any]
    status: str = "queued"
    job_id: str | None = None
    attempt_id: str = Field(default_factory=lambda: str(ulid.ULID()), min_length=1)
    retry_of_run_id: str | None = None
    oracle_k: int | None = Field(default=None, ge=1, le=5, strict=True)
    replay_session_id: str | None = None
    status_detail: str | None = None
    best_output: dict[str, str] | None = None
    started_at: str | None = None
    ended_at: str | None = None
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_calls: int = 0
    wall_ms: int | None = None
    supervision_tokens: int = 0
    supervision_cost_usd: float = 0.0
    orchestration_ms: int | None = None
    quality_composite: float | None = None
    compliant_all: int | None = None
    manifest_json: str | dict[str, Any] = "{}"

    @property
    def manifest(self) -> dict[str, Any]:
        if isinstance(self.manifest_json, str):
            return dict(json.loads(self.manifest_json))
        return self.manifest_json

    @property
    def memory_scope(self) -> MemoryScope | None:
        scope = self.manifest.get("memory_scope")
        return MemoryScope.model_validate(scope) if scope is not None else None

    @model_validator(mode="after")
    def check_identity(self) -> RunRecord:
        if self.oracle_k is not None and self.arm != "oracle":
            raise ValueError("oracle_k requires the oracle arm")
        if self.mode == "replay" and self.replay_session_id is None:
            self.replay_session_id = self.run_id
        if self.mode != "replay" and self.replay_session_id is not None:
            raise ValueError("replay_session_id requires replay mode")
        if self.retry_of_run_id == self.run_id:
            raise ValueError("A run cannot retry itself")
        return self


class TeamConfigRecord(BaseModel):
    """Configured team composition for a run."""

    model_config = ConfigDict(from_attributes=True)

    config_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    run_id: str
    team_size: int
    origin: str
    topology: str
    roles_json: str | list[dict[str, Any]]
    mvts_proposed: int | None = None
    subscores_json: str | dict[str, Any] | None = None
    memory_mem_id: str | None = None
    memory_similarity: float | None = None


class AgentInstanceRecord(BaseModel):
    """Active or swapped agent in a run."""

    model_config = ConfigDict(from_attributes=True)

    agent_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    run_id: str
    role: str
    role_slot: str | None = None
    template_id: str
    model: str
    temperature: float
    active_from_step: int
    active_to_step: int | None = None
    replaces_agent_id: str | None = None


class AgentOutputRecord(BaseModel):
    """Output message produced by an agent."""

    model_config = ConfigDict(from_attributes=True)

    output_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    run_id: str
    agent_id: str
    step: int
    content: str
    content_sha: str
    prompt_sha: str
    call_id: str | None = None
    purpose: str = "productive"
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None


class ScoreRecord(BaseModel):
    """Multi-layer evaluation score (L1/L2/L3 stored separately per FR-15)."""

    model_config = ConfigDict(from_attributes=True)

    score_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    output_id: str
    layer: str
    details_json: dict[str, Any] | Json[dict[str, Any]] | None = None
    relevance: float | None = None
    factuality: float | None = None
    adherence: float | None = None
    completeness: float | None = None
    efficiency: float | None = None
    composite: float | None = None
    scorer_model: str | None = None
    rubric_version: str | None = None
    cost_usd: float = 0.0
    computed_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


class BudgetEventRecord(BaseModel):
    """Runtime budget admission or reduction event."""

    model_config = ConfigDict(from_attributes=True)

    event_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    run_id: str
    dimension: str
    action: str
    call_id: str | None = None
    justification: str
    step: int | None = None
    projected: float | None = None
    remaining: float | None = None
    model_before: str | None = None
    model_after: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


class ReplacementEventRecord(BaseModel):
    """Agent replacement execution or denial event."""

    model_config = ConfigDict(from_attributes=True)

    event_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    run_id: str
    step: int
    out_agent_id: str
    outcome: Literal[
        "pending", "executed", "cancelled", "denied_budget", "denied_cap", "denied_exhausted", "unsupported_adapter",
    ]
    trigger_dimension: str
    justification: str
    in_agent_id: str | None = None
    output_id: str | None = None
    template_id: str | None = None
    candidate_agent_id: str | None = None
    swap_mode: Literal["immediate", "boundary"] | None = None
    trigger_value: float | None = None
    threshold: float | None = None
    window_size: int | None = None
    handoff_tokens: int | None = None
    handoff_cost_usd: float | None = None
    quality_before: float | None = None
    quality_after: float | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )

    @model_validator(mode="after")
    def map_candidate(self) -> ReplacementEventRecord:
        if self.outcome == "pending" and self.in_agent_id:
            if self.candidate_agent_id and self.candidate_agent_id != self.in_agent_id:
                raise ValueError("Conflicting replacement candidates")
            self.candidate_agent_id = self.in_agent_id
            self.in_agent_id = None
        if self.outcome != "executed" and self.in_agent_id is not None:
            raise ValueError("Only applied swaps have an incoming agent")
        if self.outcome == "pending" and (not self.candidate_agent_id or self.swap_mode != "boundary"):
            raise ValueError("A pending request needs a boundary candidate")
        return self

    @property
    def denied(self) -> bool:
        return self.outcome in ("denied_budget", "denied_cap", "denied_exhausted", "unsupported_adapter")


class ConfigMemoryRecord(BaseModel):
    """Stored validated configuration in Configuration Memory."""

    model_config = ConfigDict(from_attributes=True)

    mem_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    source_run_id: str
    task_id: str
    domain: str
    statement: str
    embedding: bytes
    embed_model: str
    complexity_json: str | dict[str, Any]
    budget_json: str | dict[str, Any]
    config_json: str | dict[str, Any]
    quality: float
    cost_usd: float
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


class DecisionLogRecord(BaseModel):
    """XAI Audit decision record (FR-24). Non-empty justification strictly required."""

    model_config = ConfigDict(from_attributes=True)

    decision_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    component: str
    decision: str
    inputs_json: str | dict[str, Any]
    justification: str
    run_id: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )


@dataclass
class TerminalWrites:
    """Run-owned writes staged until the terminal status transition wins."""

    decision: DecisionLogRecord | None = None
    memory: ConfigMemoryRecord | None = None


class InjectedFailureRecord(BaseModel):
    """Ground truth for injected failure detection (FR-28)."""

    model_config = ConfigDict(from_attributes=True)

    inj_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    run_id: str
    agent_id: str
    step: int
    failure_type: str
    severity: str
    output_id: str | None = None
    detected: int = 0
    detected_at_step: int | None = None
    detected_by_layer: str | None = None
    scope_key: str | None = None
    original_sha256: str | None = None
    corrupted_sha256: str | None = None
    mutation_detail: dict[str, Any] | Json[dict[str, Any]] | None = None
    token_overlap: float | None = None


class DetectionRecord(BaseModel):
    inj_id: str
    layer: Literal["l1_embed", "l2_judge", "l3_verifier"]
    observation: Literal["detected", "missed", "unevaluated", "inapplicable", "failed"]
    step: int | None = Field(default=None, ge=0)


class OracleSweepRecord(BaseModel):
    """Oracle team-size sweep point (ADR-011)."""

    model_config = ConfigDict(from_attributes=True)

    task_id: str
    k: int
    seed: int
    sweep_id: str = "legacy"
    run_id: str | None = None
    quality: float
    cost_usd: float
    tokens: int | None = None
    wall_ms: int | None = None


class JudgeValidationRecord(BaseModel):
    """Human-judge validation point for Cohen's kappa (ADR-013)."""

    model_config = ConfigDict(from_attributes=True)

    jv_id: str = Field(default_factory=lambda: str(ulid.ULID()))
    output_id: str
    domain: str
    human_a: float
    human_b: float
    human_a_id: str
    human_b_id: str
    judge_score: float
    judge_model: str
    rubric_version: str
    label_type: Literal["legacy_numeric", "binary", "ordinal", "continuous"] = "legacy_numeric"
    labels_json: dict[str, StrictBool | StrictInt | StrictFloat] | Json[dict[str, StrictBool | StrictInt | StrictFloat]] | None = None

    labelled_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )

    @model_validator(mode="after")
    def validate_labels(self) -> JudgeValidationRecord:
        if self.label_type == "legacy_numeric" and self.labels_json is None:
            return self
        if self.labels_json is None or set(self.labels_json) != {"human_a", "human_b", "judge"}:
            raise ValueError("Expected two human labels and a judge label")
        expected = {"binary": bool, "ordinal": int, "continuous": float, "legacy_numeric": float}
        if any(type(v) is not expected[self.label_type] for v in self.labels_json.values()):
            raise ValueError("Label values must match label_type")
        if [float(self.labels_json[k]) for k in ("human_a", "human_b", "judge")] != [
            self.human_a, self.human_b, self.judge_score
        ]:
            raise ValueError("Label values disagree with stored scores")
        return self


# =====================================================================
# Database Repository & Writer Management
# =====================================================================


def _to_json_str(val: Any) -> str:
    """Normalize dict, list, or string to JSON string."""
    if isinstance(val, (dict, list)):
        return json.dumps(val)
    return str(val)


class Database:
    """Thread-safe SQLite repository with WAL mode and serialized writes."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = get_db_path(db_path)
        self._write_lock = threading.Lock()

    def get_connection(self) -> sqlite3.Connection:
        """Create a new SQLite connection with foreign keys and WAL mode."""
        return init_connection(self.db_path)

    # -----------------------------------------------------------------
    # Tasks
    # -----------------------------------------------------------------

    def insert_task(self, task: TaskRecord) -> None:
        """Insert a benchmark task without replacing its history."""
        with self._write_lock, self.get_connection() as conn:
            self._insert_task(conn, task)

    def insert_tasks(self, tasks: list[TaskRecord]) -> int:
        """Install a batch atomically. Identical rows may be imported again."""
        inserted = 0
        with self._write_lock, self.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for task in tasks:
                row = conn.execute("SELECT * FROM task WHERE task_id = ?", (task.task_id,)).fetchone()
                if row is None:
                    self._insert_task(conn, task)
                    inserted += 1
                elif TaskRecord(**dict(row)) != task:
                    raise ValueError(f"Stored task conflicts with import: {task.task_id}")
        return inserted

    @staticmethod
    def _insert_task(conn: sqlite3.Connection, task: TaskRecord) -> None:
        conn.execute(
            """
            INSERT INTO task (
                task_id, domain, source, source_ref, statement, reference_answer,
                verifier_type, verifier_spec, complexity_label, split, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                task.task_id,
                task.domain,
                task.source,
                task.source_ref,
                task.statement,
                task.reference_answer,
                task.verifier_type,
                _to_json_str(task.verifier_spec) if task.verifier_spec else None,
                task.complexity_label,
                task.split,
                task.created_at,
            ),
        )

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Fetch task by ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM task WHERE task_id = ?;", (task_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return TaskRecord(**dict(row))

    def list_tasks(
        self, domain: str | None = None, split: str | None = None
    ) -> list[TaskRecord]:
        """List tasks with optional domain and split filters."""
        query = "SELECT * FROM task WHERE 1=1"
        params: list[Any] = []
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        if split:
            query += " AND split = ?"
            params.append(split)
        query += " ORDER BY task_id ASC;"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(params))
            return [TaskRecord(**dict(row)) for row in cursor.fetchall()]

    # -----------------------------------------------------------------
    # Runs
    # -----------------------------------------------------------------

    def create_run(self, run: RunRecord) -> None:
        """Record a new run."""
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO run (
                    run_id, task_id, job_id, arm, seed, framework, mode,
                    budget_json, status, status_detail, started_at, ended_at,
                    total_tokens, total_cost_usd, total_calls, wall_ms,
                    supervision_tokens, supervision_cost_usd, orchestration_ms,
                    quality_composite, compliant_all, manifest_json,
                    attempt_id, retry_of_run_id, oracle_k, replay_session_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run.run_id,
                    run.task_id,
                    run.job_id,
                    run.arm,
                    run.seed,
                    run.framework,
                    run.mode,
                    _to_json_str(run.budget_json),
                    run.status,
                    run.status_detail,
                    run.started_at,
                    run.ended_at,
                    run.total_tokens,
                    run.total_cost_usd,
                    run.total_calls,
                    run.wall_ms,
                    run.supervision_tokens,
                    run.supervision_cost_usd,
                    run.orchestration_ms,
                    run.quality_composite,
                    run.compliant_all,
                    _to_json_str(run.manifest_json),
                    run.attempt_id,
                    run.retry_of_run_id,
                    run.oracle_k,
                    run.replay_session_id,
                ),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        """Fetch run by ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM run WHERE run_id = ?;", (run_id,))
            row = cursor.fetchone()
            if not row:
                return None
            run = RunRecord(**dict(row))
            if run.status == "halted_budget":
                # Resolve the immutable halt decision against the original output.
                best = conn.execute(
                    """
                    SELECT o.output_id, o.content FROM decision_log d
                    JOIN agent_output o ON o.run_id = d.run_id
                        AND o.output_id = json_extract(d.inputs_json, '$.best_output_id')
                    WHERE d.run_id = ? AND d.component = 'RBE' AND d.decision = 'run_halt'
                    ORDER BY d.rowid DESC LIMIT 1
                    """,
                    (run_id,),
                ).fetchone()
                if best is not None:
                    run.best_output = dict(best)
            return run

    def update_run_status(
        self,
        run_id: str,
        status: str,
        status_detail: str | None = None,
        ended_at: str | None = None,
        manifest: dict[str, Any] | None = None,
        *,
        queued_only: bool = False,
        started_at: str | None = None,
    ) -> bool:
        """Advance an open run. A stale queue worker must never finish a running attempt."""
        if status not in ("running", "completed", "cancelled", "halted_budget", "failed"):
            raise ValueError(f"Invalid run transition to {status!r}")
        if status == "running":
            started_at = started_at or datetime.datetime.now(datetime.UTC).isoformat()
        elif ended_at is None:
            ended_at = datetime.datetime.now(datetime.UTC).isoformat()
        with self._write_lock, self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE run
                SET status = ?,
                    status_detail = COALESCE(?, status_detail),
                    started_at = COALESCE(started_at, ?),
                    ended_at = COALESCE(?, ended_at),
                    manifest_json = COALESCE(?, manifest_json)
                WHERE run_id = ? AND status IN ('queued', 'running')
                    AND (status = 'queued' OR NOT ?);
                """,
                (
                    status, status_detail, started_at, ended_at,
                    json.dumps(manifest) if manifest is not None else None,
                    run_id, queued_only or status == "running",
                ),
            )
            return cursor.rowcount == 1

    def finalize_run(
        self,
        run_id: str,
        *,
        totals: dict[str, Any],
        compliant_all: bool,
        quality_composite: float | None = None,
        status: str = "completed",
        status_detail: str | None = None,
        wall_ms: int | None = None,
        orchestration_ms: int | None = None,
        observed_models: set[str] | None = None,
        terminal: TerminalWrites | None = None,
        final_config: dict[str, Any] | None = None,
        quality_policy: str | None = None,
        final_evaluation: dict[str, Any] | None = None,
        detection_summary: dict[str, Any] | None = None,
        manifest_update: dict[str, Any] | None = None,
    ) -> bool:
        """Commit final totals once and report whether this caller won the transition."""
        if status not in ("completed", "cancelled", "halted_budget", "failed"):
            raise ValueError(f"Invalid terminal status {status!r}")
        now_utc = datetime.datetime.now(datetime.UTC).isoformat()
        with self._write_lock, self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE run
                SET status = ?,
                    status_detail = ?,
                    ended_at = ?,
                    total_tokens = ?,
                    total_cost_usd = ?,
                    total_calls = ?,
                    wall_ms = ?,
                    supervision_tokens = ?,
                    supervision_cost_usd = ?,
                    orchestration_ms = ?,
                    quality_composite = ?,
                    compliant_all = ?,
                    manifest_json = CASE WHEN ? THEN manifest_json
                        ELSE json_set(
                            manifest_json, '$.model_identifiers.observed', json(?),
                            '$.agent_temperatures', json((
                                SELECT json_group_object(agent_id, temperature)
                                FROM agent_instance WHERE run_id = run.run_id
                            ))
                        ) END
                WHERE run_id = ? AND status IN ('queued', 'running');
                """,
                (
                    status,
                    status_detail,
                    now_utc,
                    totals.get("tokens", 0),
                    totals.get("cost_usd", 0.0),
                    totals.get("calls", 0),
                    wall_ms,
                    totals.get("supervision_tokens", 0),
                    totals.get("supervision_cost_usd", 0.0),
                    orchestration_ms,
                    quality_composite,
                    1 if compliant_all else 0,
                    observed_models is None,
                    json.dumps(sorted(observed_models or ())),
                    run_id,
                ),
            )
            if cursor.rowcount != 1:
                return False
            if final_evaluation is not None:
                conn.execute(
                    "UPDATE run SET manifest_json = json_set(manifest_json, '$.final_evaluation', json(?)) "
                    "WHERE run_id = ?",
                    (json.dumps(final_evaluation, allow_nan=False), run_id),
                )
            if detection_summary is not None:
                conn.execute(
                    "UPDATE run SET manifest_json = json_set(manifest_json, '$.detection_summary', json(?)) "
                    "WHERE run_id = ?",
                    (json.dumps(detection_summary, allow_nan=False), run_id),
                )
            if manifest_update:
                allowed = frozenset({"prompts", "cache_identity"})
                for key, value in manifest_update.items():
                    if key not in allowed:
                        raise ValueError(f"Invalid manifest_update key: {key!r}")
                    conn.execute(
                        f"UPDATE run SET manifest_json = json_set(manifest_json, '$.{key}', json(?)) "
                        "WHERE run_id = ?",
                        (json.dumps(value, allow_nan=False), run_id),
                    )
            if final_config is not None or quality_policy is not None:
                conn.execute(
                    """UPDATE run SET manifest_json = json_set(
                           manifest_json, '$.final_config', json(?), '$.quality_policy', ?)
                       WHERE run_id = ?""",
                    (json.dumps(final_config, allow_nan=False), quality_policy, run_id),
                )
            if terminal is not None:
                decision = terminal.decision
                memory = terminal.memory
                if decision is None or decision.run_id != run_id or decision.component != "CM":
                    raise ValueError("Expected a terminal memory decision for this run")
                if decision.decision != ("store_config" if memory is not None else "skip_store"):
                    raise ValueError("Memory decision disagrees with the staged entry")
                if memory is not None:
                    inputs = json.loads(decision.inputs_json) if isinstance(decision.inputs_json, str) else decision.inputs_json
                    if inputs.get("mem_id") != memory.mem_id or inputs.get("source_run_id") != run_id:
                        raise ValueError("Memory decision must identify the staged entry")
                    if (
                        status != "completed" or not compliant_all or memory.source_run_id != run_id
                        or memory.quality != quality_composite or memory.cost_usd != totals.get("cost_usd")
                        or memory.config_json != final_config
                    ):
                        raise ValueError("Memory must match the qualifying completed run")
                    self._insert_config_memory(conn, memory, validate_embedding=True)
                self._insert_decision(conn, decision)
            return True

    def list_runs(
        self, job_id: str | None = None, arm: str | None = None
    ) -> list[RunRecord]:
        """List runs with optional job_id and arm filters."""
        query = "SELECT * FROM run WHERE 1=1"
        params: list[Any] = []
        if job_id:
            query += " AND job_id = ?"
            params.append(job_id)
        if arm:
            query += " AND arm = ?"
            params.append(arm)
        else:
            query += " AND arm != 'final_evaluation'"
        query += " ORDER BY started_at DESC, run_id DESC;"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(params))
            return [RunRecord(**dict(row)) for row in cursor.fetchall()]

    def template_mean_costs(self) -> dict[str, float]:
        """Return observed mean run cost per template_id from completed runs."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT a.template_id, AVG(r.total_cost_usd) AS mean_cost
                FROM (
                    SELECT DISTINCT run_id, template_id
                    FROM agent_instance
                    WHERE template_id IS NOT NULL
                ) a
                JOIN run r ON r.run_id = a.run_id
                WHERE r.status = 'completed'
                GROUP BY a.template_id;
                """
            )
            return {str(row["template_id"]): float(row["mean_cost"]) for row in cursor.fetchall()}

    # -----------------------------------------------------------------
    # Team Configuration & Agent Instances
    # -----------------------------------------------------------------

    def insert_team_config(self, config: TeamConfigRecord) -> None:
        """Insert team configuration record."""
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO team_config (
                    config_id, run_id, team_size, origin, topology, roles_json,
                    mvts_proposed, subscores_json, memory_mem_id, memory_similarity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    config.config_id,
                    config.run_id,
                    config.team_size,
                    config.origin,
                    config.topology,
                    _to_json_str(config.roles_json),
                    config.mvts_proposed,
                    _to_json_str(config.subscores_json)
                    if config.subscores_json
                    else None,
                    config.memory_mem_id,
                    config.memory_similarity,
                ),
            )

    def get_team_config(self, run_id: str) -> TeamConfigRecord | None:
        """Fetch team configuration for a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM team_config WHERE run_id = ?;", (run_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return TeamConfigRecord(**dict(row))

    def insert_agent_instance(self, agent: AgentInstanceRecord) -> None:
        """Insert agent instance record."""
        with self._write_lock, self.get_connection() as conn:
            self._insert_agent(conn, agent)

    @staticmethod
    def _insert_agent(conn: sqlite3.Connection, agent: AgentInstanceRecord) -> None:
        conn.execute(
            """
            INSERT INTO agent_instance (
                agent_id, run_id, role, template_id, model, temperature,
                active_from_step, active_to_step, replaces_agent_id,
                role_slot
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                agent.agent_id,
                agent.run_id,
                agent.role,
                agent.template_id,
                agent.model,
                agent.temperature,
                agent.active_from_step,
                agent.active_to_step,
                agent.replaces_agent_id,
                agent.role_slot,
            ),
        )

    def replace_agent_instance(
        self, successor: AgentInstanceRecord, *, event: ReplacementEventRecord | None = None,
    ) -> None:
        """Commit the agent transition and its applied event together."""
        if event is not None and (
            event.outcome != "executed" or event.run_id != successor.run_id
            or event.out_agent_id != successor.replaces_agent_id or event.in_agent_id != successor.agent_id
            or event.step >= successor.active_from_step or event.template_id != successor.template_id
            or (event.swap_mode != "boundary" and event.step + 1 != successor.active_from_step)
            or not event.justification.strip()
        ):
            raise ValueError("Replacement event does not match the successor")
        if not successor.replaces_agent_id or not successor.role_slot or successor.active_from_step < 2:
            raise ValueError("Replacement requires a predecessor, slot and next step")
        with self._write_lock, self.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                """UPDATE agent_instance SET active_to_step = ?
                   WHERE run_id = ? AND agent_id = ? AND role_slot = ? AND role = ?
                   AND active_to_step IS NULL AND active_from_step < ?
                   AND EXISTS (SELECT 1 FROM run WHERE run_id = ? AND status = 'running')""",
                (successor.active_from_step - 1, successor.run_id, successor.replaces_agent_id,
                 successor.role_slot, successor.role, successor.active_from_step, successor.run_id),
            )
            if updated.rowcount != 1:
                raise ValueError("No matching active predecessor for replacement")
            self._insert_agent(conn, successor)
            if event is not None and event.swap_mode == "boundary":
                confirmed = conn.execute(
                    """UPDATE replacement_event SET outcome = 'executed', in_agent_id = candidate_agent_id,
                        justification = justification || ' Confirmed at the task boundary.'
                        WHERE event_id = ? AND run_id = ? AND outcome = 'pending' AND swap_mode = 'boundary'
                        AND out_agent_id = ? AND candidate_agent_id = ? AND template_id = ? AND step = ?""",
                    (event.event_id, event.run_id, event.out_agent_id, event.in_agent_id, event.template_id, event.step),
                )
                if confirmed.rowcount != 1:
                    raise ValueError("Expected the matching pending boundary request")
            elif event is not None:
                self._insert_replacement_event(conn, event)

    def deactivate_agent_instance(self, agent_id: str, active_to_step: int) -> None:
        """Mark an agent instance as deactivated at step."""
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                "UPDATE agent_instance SET active_to_step = ? WHERE agent_id = ?;",
                (active_to_step, agent_id),
            )

    def get_agent_instances(self, run_id: str) -> list[AgentInstanceRecord]:
        """List all agent instances for a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM agent_instance WHERE run_id = ? ORDER BY active_from_step ASC;",
                (run_id,),
            )
            return [AgentInstanceRecord(**dict(row)) for row in cursor.fetchall()]

    # -----------------------------------------------------------------
    # Outputs and Separate Score Layers (FR-15)
    # -----------------------------------------------------------------

    def insert_agent_output(self, output: AgentOutputRecord) -> None:
        """Record an agent's output."""
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_output (
                    output_id, run_id, agent_id, step, content, content_sha,
                    prompt_sha, purpose, tokens_in, tokens_out, cost_usd, latency_ms,
                    call_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    output.output_id,
                    output.run_id,
                    output.agent_id,
                    output.step,
                    output.content,
                    output.content_sha,
                    output.prompt_sha,
                    output.purpose,
                    output.tokens_in,
                    output.tokens_out,
                    output.cost_usd,
                    output.latency_ms,
                    output.call_id,
                ),
            )

    def insert_output_with_injection(
        self,
        output: AgentOutputRecord,
        inj: InjectedFailureRecord | None = None,
    ) -> None:
        """Persist visible productive output and any ground-truth injection atomically."""
        if inj is not None and (inj.run_id != output.run_id or inj.output_id != output.output_id):
            raise ValueError("Injected failure must match the persisted output and run")
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_output (
                    output_id, run_id, agent_id, step, content, content_sha,
                    prompt_sha, purpose, tokens_in, tokens_out, cost_usd, latency_ms,
                    call_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    output.output_id,
                    output.run_id,
                    output.agent_id,
                    output.step,
                    output.content,
                    output.content_sha,
                    output.prompt_sha,
                    output.purpose,
                    output.tokens_in,
                    output.tokens_out,
                    output.cost_usd,
                    output.latency_ms,
                    output.call_id,
                ),
            )
            if inj is not None:
                conn.execute(
                    """
                    INSERT INTO injected_failure (
                        inj_id, run_id, output_id, agent_id, step, failure_type,
                        severity, detected, detected_at_step, detected_by_layer,
                        scope_key, original_sha256, corrupted_sha256, mutation_detail, token_overlap
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        inj.inj_id,
                        inj.run_id,
                        inj.output_id,
                        inj.agent_id,
                        inj.step,
                        inj.failure_type,
                        inj.severity,
                        1 if inj.detected else 0,
                        inj.detected_at_step,
                        inj.detected_by_layer,
                        inj.scope_key,
                        inj.original_sha256,
                        inj.corrupted_sha256,
                        _to_json_str(inj.mutation_detail) if inj.mutation_detail is not None else None,
                        inj.token_overlap,
                    ),
                )

    def get_agent_outputs(self, run_id: str) -> list[AgentOutputRecord]:
        """Fetch all outputs for a run ordered by step."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM agent_output WHERE run_id = ? ORDER BY step ASC;",
                (run_id,),
            )
            return [AgentOutputRecord(**dict(row)) for row in cursor.fetchall()]

    def insert_score(self, score: ScoreRecord, *, run_id: str | None = None) -> None:
        """Insert a score layer. Never collapses layers (FR-15)."""
        with self._write_lock, self.get_connection() as conn:
            if run_id is not None:
                conn.execute("BEGIN IMMEDIATE")
                owner = conn.execute(
                    "SELECT run_id FROM agent_output WHERE output_id = ?", (score.output_id,)
                ).fetchone()
                if owner is None or owner[0] != run_id:
                    raise ValueError("Score output must belong to the sink run")
            conn.execute(
                """
                INSERT INTO score (
                    score_id, output_id, layer, relevance, factuality, adherence,
                    completeness, efficiency, composite, scorer_model, rubric_version,
                    cost_usd, computed_at,
                    details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    score.score_id,
                    score.output_id,
                    score.layer,
                    score.relevance,
                    score.factuality,
                    score.adherence,
                    score.completeness,
                    score.efficiency,
                    score.composite,
                    score.scorer_model,
                    score.rubric_version,
                    score.cost_usd,
                    score.computed_at,
                    _to_json_str(score.details_json) if score.details_json is not None else None,
                ),
            )

    def get_scores_for_output(self, output_id: str) -> list[ScoreRecord]:
        """Get all separate score layer records for a given output."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM score WHERE output_id = ?;", (output_id,))
            return [ScoreRecord(**dict(row)) for row in cursor.fetchall()]

    def get_scores_for_run(self, run_id: str) -> list[ScoreRecord]:
        """Get all score records across all outputs of a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.* FROM score s
                JOIN agent_output o ON s.output_id = o.output_id
                WHERE o.run_id = ?
                ORDER BY o.step ASC, s.layer ASC, s.score_id ASC;
                """,
                (run_id,),
            )
            return [ScoreRecord(**dict(row)) for row in cursor.fetchall()]

    # -----------------------------------------------------------------
    # Budget Events & Replacements
    # -----------------------------------------------------------------

    def insert_budget_event(self, event: BudgetEventRecord) -> None:
        """Record an admission check or reduction event."""
        if not event.justification or not event.justification.strip():
            raise ValueError("FR-24 Invariant: justification string cannot be empty")
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO budget_event (
                    event_id, run_id, step, dimension, action, projected, remaining,
                    model_before, model_after, justification, created_at,
                    call_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.step,
                    event.dimension,
                    event.action,
                    event.projected,
                    event.remaining,
                    event.model_before,
                    event.model_after,
                    event.justification,
                    event.created_at,
                    event.call_id,
                ),
            )

    def get_budget_events(self, run_id: str) -> list[BudgetEventRecord]:
        """Get all budget events for a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM budget_event WHERE run_id = ? ORDER BY created_at ASC, event_id ASC;",
                (run_id,),
            )
            return [BudgetEventRecord(**dict(row)) for row in cursor.fetchall()]

    def insert_replacement_event(self, event: ReplacementEventRecord) -> None:
        """Persist the domain event, keeping pending candidates outside the active roster."""
        if not event.justification or not event.justification.strip():
            raise ValueError("FR-24 Invariant: justification string cannot be empty")
        with self._write_lock, self.get_connection() as conn:
            self._insert_replacement_event(conn, event)

    @staticmethod
    def _insert_replacement_event(conn: sqlite3.Connection, event: ReplacementEventRecord) -> None:
        owner = conn.execute("SELECT run_id FROM agent_instance WHERE agent_id = ?", (event.out_agent_id,)).fetchone()
        if owner is None or owner[0] != event.run_id:
            raise ValueError("Replacement must reference an agent in the same run")
        if event.output_id is not None:
            output = conn.execute(
                "SELECT run_id, agent_id FROM agent_output WHERE output_id = ?", (event.output_id,)
            ).fetchone()
            if output is None or tuple(output) != (event.run_id, event.out_agent_id):
                raise ValueError("Replacement must reference the outgoing agent's output")
        if event.outcome == "executed":
            incoming = conn.execute(
                "SELECT run_id FROM agent_instance WHERE agent_id = ?", (event.in_agent_id,)
            ).fetchone()
            if incoming is None or incoming[0] != event.run_id:
                raise ValueError("Applied replacement requires a successor in the same run")
        conn.execute(
            """
            INSERT INTO replacement_event (
                event_id, run_id, step, out_agent_id, in_agent_id, outcome,
                trigger_dimension, trigger_value, threshold, window_size,
                handoff_tokens, handoff_cost_usd, quality_before, quality_after,
                justification, created_at,
                template_id, swap_mode, candidate_agent_id, output_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event.event_id,
                event.run_id,
                event.step,
                event.out_agent_id,
                event.in_agent_id,
                event.outcome,
                event.trigger_dimension,
                event.trigger_value,
                event.threshold,
                event.window_size,
                event.handoff_tokens,
                event.handoff_cost_usd,
                event.quality_before,
                event.quality_after,
                event.justification,
                event.created_at,
                event.template_id,
                event.swap_mode,
                event.candidate_agent_id,
                event.output_id,
            ),
        )


    def set_replacement_quality_after(self, event_id: str, value: float) -> None:
        with self._write_lock, self.get_connection() as conn:
            cursor = conn.execute(
                """UPDATE replacement_event SET quality_after = ?
                   WHERE event_id = ? AND outcome = 'executed' AND quality_after IS NULL""",
                (value, event_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Expected an applied swap without a follow-up score")

    def resolve_pending_replacement(self, event_id: str, *, applied: bool) -> None:
        """Resolve a boundary request once, after the successor exists in the same run."""
        with self._write_lock, self.get_connection() as conn:
            cursor = conn.execute(
                """UPDATE replacement_event SET outcome = ?,
                    justification = justification || CASE WHEN ? THEN ' Confirmed at the task boundary.'
                        ELSE ' The run ended before the queued replacement was confirmed.' END,
                    in_agent_id = CASE WHEN ? THEN candidate_agent_id END
                    WHERE event_id = ? AND outcome = 'pending'
                    AND (NOT ? OR EXISTS (
                        SELECT 1 FROM agent_instance a
                        WHERE a.agent_id = candidate_agent_id AND a.run_id = replacement_event.run_id
                    ))""",
                ("executed" if applied else "cancelled", applied, applied, event_id, applied),
            )
            if cursor.rowcount != 1:
                raise ValueError("Expected a pending replacement and a registered successor")

    def get_replacement_event(self, event_id: str) -> ReplacementEventRecord:
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM replacement_event WHERE event_id = ?", (event_id,)).fetchone()
            if row is None:
                raise KeyError(event_id)
            return ReplacementEventRecord(**dict(row))

    def get_replacement_events(self, run_id: str) -> list[ReplacementEventRecord]:
        """Get all replacement events for a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM replacement_event WHERE run_id = ? ORDER BY step ASC, event_id ASC;",
                (run_id,),
            )
            return [ReplacementEventRecord(**dict(row)) for row in cursor.fetchall()]

    # -----------------------------------------------------------------
    # Decision Log (FR-24)
    # -----------------------------------------------------------------

    def insert_decision(self, decision: DecisionLogRecord) -> None:
        """Insert an automated decision record (FR-24)."""
        if not decision.justification or not decision.justification.strip():
            raise ValueError("FR-24 Invariant: justification string cannot be empty")
        with self._write_lock, self.get_connection() as conn:
            self._insert_decision(conn, decision)

    @staticmethod
    def _insert_decision(conn: sqlite3.Connection, decision: DecisionLogRecord) -> None:
        conn.execute(
            """
            INSERT INTO decision_log (
                decision_id, run_id, component, decision, inputs_json,
                justification, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                decision.decision_id,
                decision.run_id,
                decision.component,
                decision.decision,
                _to_json_str(decision.inputs_json),
                decision.justification,
                decision.created_at,
            ),
        )

    def get_decisions(self, run_id: str) -> list[DecisionLogRecord]:
        """Get the full XAI decision trail for a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM decision_log WHERE run_id = ? ORDER BY created_at ASC, rowid ASC;",
                (run_id,),
            )
            return [DecisionLogRecord(**dict(row)) for row in cursor.fetchall()]

    # -----------------------------------------------------------------
    # Configuration Memory (FR-21..FR-23)
    # -----------------------------------------------------------------

    def insert_config_memory(self, memory: ConfigMemoryRecord, *, validate_embedding: bool = False) -> None:
        """Store validated configuration into memory."""
        with self._write_lock, self.get_connection() as conn:
            if validate_embedding:
                conn.execute("BEGIN IMMEDIATE")
            self._insert_config_memory(conn, memory, validate_embedding=validate_embedding)

    @staticmethod
    def _insert_config_memory(conn: sqlite3.Connection, memory: ConfigMemoryRecord, *, validate_embedding: bool) -> None:
        if validate_embedding:
            # Validate against the same visible history inside the write transaction.
            for prior in Database._memory_candidates(conn, memory.source_run_id):
                if prior.embed_model != memory.embed_model or len(prior.embedding) != len(memory.embedding):
                    raise ValueError("Memory embedding model and dimension must match the store")
        source = conn.execute(
            "SELECT r.task_id, t.domain FROM run r JOIN task t ON t.task_id = r.task_id WHERE r.run_id = ?",
            (memory.source_run_id,),
        ).fetchone()
        if source is not None and source[1] != memory.domain:
            raise ValueError("Memory domain must match its source task")
        if source is None or source[0] != memory.task_id:
            raise ValueError("Memory task must match its source run")
        conn.execute(
            """
            INSERT INTO config_memory (
                mem_id, source_run_id, domain, statement, embedding,
                embed_model, complexity_json, budget_json, config_json,
                quality, cost_usd, created_at,
                task_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                memory.mem_id,
                memory.source_run_id,
                memory.domain,
                memory.statement,
                memory.embedding,
                memory.embed_model,
                _to_json_str(memory.complexity_json),
                _to_json_str(memory.budget_json),
                _to_json_str(memory.config_json),
                memory.quality,
                memory.cost_usd,
                memory.created_at,
                memory.task_id,
            ),
        )

    def memory_candidates(self, run_id: str) -> list[ConfigMemoryRecord]:
        """Read eligible sources for the persisted run before decoding any vectors."""
        with self.get_connection() as conn:
            return self._memory_candidates(conn, run_id)

    @staticmethod
    def _memory_candidates(conn: sqlite3.Connection, run_id: str) -> list[ConfigMemoryRecord]:
        current = conn.execute(
            """SELECT r.*, t.domain AS task_domain FROM run r JOIN task t ON t.task_id = r.task_id
               WHERE r.run_id = ? AND t.split = 'eval' AND r.mode = 'live'""",
            (run_id,),
        ).fetchone()
        if current is None:
            return []
        run = RunRecord(**dict(current))
        scope = run.memory_scope
        manifest = run.manifest
        if (
            scope is None or scope.condition != "warm" or not scope.permits_task(run.task_id, run_id)
            or not manifest.get("use_memory") or scope.position == 0 or not run.started_at
        ):
            return []
        started = datetime.datetime.fromisoformat(run.started_at)
        budget = json.loads(_to_json_str(run.budget_json))
        candidates = conn.execute(
            """SELECT m.*, r.manifest_json AS source_manifest, r.budget_json AS source_budget,
                      r.ended_at AS source_end
               FROM config_memory m
               JOIN run r ON r.run_id = m.source_run_id AND r.task_id = m.task_id
               JOIN task t ON t.task_id = m.task_id AND t.domain = m.domain
               WHERE m.retired = 0 AND r.status = 'completed' AND r.compliant_all = 1
                 AND r.mode = 'live' AND t.split = 'eval' AND r.arm = ? AND r.framework = ?
                 AND r.ended_at IS NOT NULL AND m.statement = t.statement AND m.domain = ?
                 AND r.seed = ? AND r.job_id IS ? AND r.run_id != ? AND m.task_id != ?
                 AND json_extract(r.manifest_json, '$.memory_scope.session_id') = ?
                 AND json_extract(r.manifest_json, '$.memory_scope.condition') = 'warm'
                 AND json_extract(r.manifest_json, '$.memory_scope.position') < ?
                 AND NOT EXISTS (SELECT 1 FROM injected_failure i WHERE i.run_id = r.run_id)""",
            (run.arm, run.framework, current["task_domain"], run.seed, run.job_id, run_id, run.task_id,
             scope.session_id, scope.position),
        )
        eligible = []
        for row in candidates:
            if datetime.datetime.fromisoformat(row["source_end"]) > started:
                continue
            prior = json.loads(row["source_manifest"])
            source = MemoryScope.model_validate(prior["memory_scope"])
            if not scope.permits_source(source, row["task_id"], row["source_run_id"]):
                continue
            if not prior.get("use_memory") or prior.get("estimator") != manifest.get("estimator"):
                continue
            if json.loads(row["source_budget"]) != budget:
                continue
            eligible.append(ConfigMemoryRecord(**dict(row)))
        return eligible


    def list_config_memory(
        self, domain: str | None = None, exclude_run_id: str | None = None
    ) -> list[ConfigMemoryRecord]:
        """Retrieve memory entries, optionally filtering by domain or excluding a run."""
        query = "SELECT * FROM config_memory WHERE retired = 0"
        params: list[Any] = []
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        if exclude_run_id:
            query += " AND source_run_id != ?"
            params.append(exclude_run_id)

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(params))
            return [ConfigMemoryRecord(**dict(row)) for row in cursor.fetchall()]

    def delete_config_memory(self, *, source_run_id: str | None = None) -> int:
        """Reset retrieval while retaining the provenance of earlier team configurations."""
        query = "UPDATE config_memory SET retired = 1 WHERE retired = 0"
        params: tuple[str, ...] = ()
        if source_run_id is not None:
            query += " AND source_run_id = ?"
            params = (source_run_id,)
        with self._write_lock, self.get_connection() as conn:
            return conn.execute(query, params).rowcount

    # -----------------------------------------------------------------
    # Injected Failures (FR-28) & Oracle Sweep (ADR-011)
    # -----------------------------------------------------------------

    def insert_injected_failure(self, inj: InjectedFailureRecord) -> None:
        """Record an injected failure ground truth item."""
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO injected_failure (
                    inj_id, run_id, output_id, agent_id, step, failure_type,
                    severity, detected, detected_at_step, detected_by_layer,
                    scope_key, original_sha256, corrupted_sha256, mutation_detail, token_overlap
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    inj.inj_id,
                    inj.run_id,
                    inj.output_id,
                    inj.agent_id,
                    inj.step,
                    inj.failure_type,
                    inj.severity,
                    inj.detected,
                    inj.detected_at_step,
                    inj.detected_by_layer,
                    inj.scope_key,
                    inj.original_sha256,
                    inj.corrupted_sha256,
                    _to_json_str(inj.mutation_detail) if inj.mutation_detail is not None else None,
                    inj.token_overlap,
                ),
            )

    def update_injected_failure_detection(
        self,
        inj_id: str,
        detected: bool,
        detected_at_step: int,
        detected_by_layer: Literal["l1_embed", "l2_judge", "l3_verifier"],
    ) -> None:
        """Record one evaluated layer and preserve the first positive detection."""
        if type(detected) is not bool:
            raise TypeError("detected must be a boolean")
        self.insert_detection(DetectionRecord(
            inj_id=inj_id, layer=detected_by_layer,
            observation="detected" if detected else "missed", step=detected_at_step,
        ))

    def insert_detection(self, record: DetectionRecord) -> None:
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                "INSERT INTO injection_detection (inj_id, layer, observation, step) VALUES (?, ?, ?, ?)",
                (record.inj_id, record.layer, record.observation, record.step),
            )
            if record.observation == "detected":
                conn.execute(
                    """UPDATE injected_failure SET detected = 1, detected_at_step = ?, detected_by_layer = ?
                    WHERE inj_id = ? AND detected = 0""",
                    (record.step, record.layer, record.inj_id),
                )

    def get_detections(self, inj_id: str) -> list[DetectionRecord]:
        with self.get_connection() as conn:
            rows = conn.execute("SELECT * FROM injection_detection WHERE inj_id = ? ORDER BY layer", (inj_id,))
            return [DetectionRecord(**dict(row)) for row in rows]

    def get_injected_failures(self, run_id: str) -> list[InjectedFailureRecord]:
        """Fetch all injected failures for a run."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM injected_failure WHERE run_id = ? ORDER BY step ASC;",
                (run_id,),
            )
            return [InjectedFailureRecord(**dict(row)) for row in cursor.fetchall()]

    def insert_oracle_sweep(self, sweep: OracleSweepRecord) -> None:
        """Insert oracle sweep ground-truth point."""
        with self._write_lock, self.get_connection() as conn:
            if sweep.run_id is not None:
                row = conn.execute(
                    "SELECT task_id, oracle_k, seed, job_id FROM run WHERE run_id = ?", (sweep.run_id,)
                ).fetchone()
                if row is None or tuple(row) != (sweep.task_id, sweep.k, sweep.seed, sweep.sweep_id):
                    raise ValueError("Oracle point must match the run and sweep")
            conn.execute(
                """
                INSERT INTO oracle_sweep (
                    task_id, k, seed, quality, cost_usd, tokens, wall_ms,
                    run_id, sweep_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    sweep.task_id,
                    sweep.k,
                    sweep.seed,
                    sweep.quality,
                    sweep.cost_usd,
                    sweep.tokens,
                    sweep.wall_ms,
                    sweep.run_id,
                    sweep.sweep_id,
                ),
            )

    def get_oracle_sweep(self, sweep_id: str) -> list[OracleSweepRecord]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM oracle_sweep WHERE sweep_id = ? ORDER BY task_id, k, seed, run_id", (sweep_id,)
            )
            return [OracleSweepRecord(**dict(row)) for row in rows]

    def get_judge_validations(self, output_id: str) -> list[JudgeValidationRecord]:
        with self.get_connection() as conn:
            rows = conn.execute("SELECT * FROM judge_validation WHERE output_id = ?", (output_id,))
            return [JudgeValidationRecord(**dict(row)) for row in rows]

    def insert_judge_validation(self, jv: JudgeValidationRecord) -> None:
        """Insert human-judge validation score."""
        with self._write_lock, self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO judge_validation (
                    jv_id, output_id, domain, human_a, human_b,
                    human_a_id, human_b_id, judge_score, judge_model,
                    rubric_version, labelled_at,
                    label_type, labels_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    jv.jv_id,
                    jv.output_id,
                    jv.domain,
                    jv.human_a,
                    jv.human_b,
                    jv.human_a_id,
                    jv.human_b_id,
                    jv.judge_score,
                    jv.judge_model,
                    jv.rubric_version,
                    jv.labelled_at,
                    jv.label_type,
                    _to_json_str(jv.labels_json) if jv.labels_json is not None else None,
                ),
            )

    # -----------------------------------------------------------------
    # Global Spend Guard (NFR-3) & Aggregate Metrics
    # -----------------------------------------------------------------

    def get_cumulative_spend(self) -> float:
        """Read actual live charges, including calls on unfinished runs."""
        from oasis.db.spend import SCALE, SpendLedger

        return SpendLedger(self).snapshot().actual / SCALE

    def get_detection_recall(self) -> dict[tuple[str, str], float]:
        """Compute detection recall disaggregated by failure_type and severity.

        Never collapsed into a single aggregate (TESTING.md detection recall validity).
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT failure_type, severity,
                       CAST(SUM(detected) AS FLOAT) / COUNT(*) as recall
                FROM injected_failure
                GROUP BY failure_type, severity;
                """
            )
            return {(row[0], row[1]): float(row[2]) for row in cursor.fetchall()}

    def get_replacement_suppression_rate(self, run_id: str | None = None) -> float:
        """Compute replacement suppression rate: denied events / total replacement attempts."""
        query = "SELECT outcome FROM replacement_event WHERE 1=1"
        params: list[Any] = []
        if run_id:
            query += " AND run_id = ?"
            params.append(run_id)

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(params))
            outcomes = [row[0] for row in cursor.fetchall() if row[0] not in ("pending", "cancelled")]
            if not outcomes:
                return 0.0
            denied_count = sum(1 for o in outcomes if o.startswith("denied") or o == "unsupported_adapter")
            return denied_count / len(outcomes)
