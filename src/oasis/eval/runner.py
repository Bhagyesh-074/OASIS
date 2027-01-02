"""Async benchmark runner and matrix execution harness (FR-26, FR-30, NFR-1, NFR-3).

Operational constraints:
- Bounded concurrency via asyncio.Semaphore (default 8 per DEPLOYMENT.md).
- Global API spend ceiling checked after every tranche (NFR-3).
- Live mode uses LiteLLM; replay mode reads the recorded JSONL cache.
- FakeLLM is used only when explicitly injected by tests.
- Arms depending on unavailable components fail explicitly.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import ulid
import yaml

from oasis.adapters.autogen_adapter import AutoGenAdapter
from oasis.adapters.base import AdapterBase
from oasis.adapters.captainagent import CaptainSession, resolve_captain_model
from oasis.adapters.crewai_stub import CrewAIStub
from oasis.adapters.langgraph_adapter import LangGraphAdapter
from oasis.api.routes_runs import ReplacementEventWriter, broadcast_run_event
from oasis.bench.models import TaskRecord as BenchmarkTask
from oasis.bench.population import evaluation_tasks
from oasis.cm import (
    CompletedRun,
    ConfigMemory,
    IncompatibleEmbeddingError,
    MemoryScope,
    Neighbour,
    load_cm_config,
)
from oasis.db.models import (
    AgentInstanceRecord,
    BudgetEventRecord,
    Database,
    RunRecord,
    TaskRecord,
    TeamConfigRecord,
    TerminalWrites,
)
from oasis.db.sinks import (
    SQLiteDecisionSink,
    SQLiteInjectionSink,
    SQLiteMemoryStore,
    SQLiteScoreSink,
)
from oasis.db.spend import SCALE, SpendLedger
from oasis.eval.condition_audit import audit_condition
from oasis.eval.final_scoring import POLICY, benchmark_task, evaluate, judge_answer
from oasis.eval.fixture_quality import reference_quality
from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.detection import (
    capture_run_observations,
    load_detection_config,
    match_detections,
    persist_match_result,
)
from oasis.eval.injection.injector import Injector
from oasis.eval.injection.sink import InMemoryInjectionSink
from oasis.eval.lifecycle import RunCancelled, RunConflict, RunControl, own_run
from oasis.eval.manifest import (
    build_result_manifest,
    cache_identity,
    capture_scorer_versions,
    classify_provenance,
    manifest_resume_issues,
    run_manifest,
    sha256_text,
    write_result_manifest,
)
from oasis.eval.monitor import OutputMonitor, Verifier
from oasis.eval.study_design import (
    ARMS,
    DEFAULT_MATRIX_ARMS,
    DESIGN,
    Arm,
    validate_framework,
)
from oasis.eval.turns import TurnSession
from oasis.gateway._hash import hash_request
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink, sanitize_exception
from oasis.gateway.litellm_hooks import Gateway, GatewayHaltError
from oasis.gateway.live import LiveBackend as _LiteLLMBackend
from oasis.gateway.live import LiveSettings
from oasis.opportunities import Opportunity
from oasis.rbe.admission import AdmissionController
from oasis.rbe.budget import Budget, BudgetState
from oasis.rbe.reducer import BudgetInfeasibleError, TeamReducer
from oasis.replacement.config import load_replacement_config
from oasis.replacement.engine import ReplacementEngine
from oasis.replacement.events import ReplacementEvent
from oasis.replacement.templates import TemplateLibrary, load_template_library
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.rtpm.l3_verifiers.citation_resolve import verify_citations
from oasis.rtpm.l3_verifiers.numeric_consistency import verify_numeric_consistency
from oasis.rtpm.l3_verifiers.pytest_verifier import verify_pytest
from oasis.tce import Estimate, estimate_with_planner, load_complexity_config
from oasis.tce import estimate as estimate_complexity
from oasis.tce.roles import roles_for_size, roles_from_memory
from oasis.xai.decision_log import DecisionLog

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "config"

_ORACLE_SWITCHES = Arm(sizing=False, adaptation=False, monitoring=False, replacement=False)
_UNAVAILABLE_ARMS: dict[str, str] = {}
_CACHE_WRITE_LOCK = Lock()
logger = logging.getLogger(__name__)


class ReplayCacheMissError(RuntimeError):
    """Raised when replay mode cannot find a call in the recorded cache."""


class _SynchronizedJSONLSink(JSONLSink):
    """Serialize appends when concurrent runs share a job cache file."""

    def write(self, **kwargs: Any) -> None:
        with _CACHE_WRITE_LOCK:
            super().write(**kwargs)


class _ReplayLLMBackend:
    """Serve recorded responses in exact write order without network access."""

    def __init__(
        self,
        sink: JSONLSink,
        *,
        run_id: str | None = None,
        source_run_id: str | None = None,
    ) -> None:
        self._sink = sink
        self._run_id = run_id
        self._source_run_id = source_run_id
        self._cursors: dict[str, int] = {}

    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        prompt_sha = hash_request(model, messages, temperature, tool_schema)
        try:
            records = self._sink.lookup_sequence(
                prompt_sha, run_id=self._source_run_id or self._run_id,
            )
        except LookupError as exc:
            raise ReplayCacheMissError(sanitize_exception(exc)) from exc
        if not records:
            raise ReplayCacheMissError(
                f"No cached response for prompt hash {prompt_sha}"
            )
        idx = self._cursors.get(prompt_sha, 0)
        if idx >= len(records):
            raise ReplayCacheMissError(
                f"Exhausted {len(records)} cached response(s) for prompt hash "
                f"{prompt_sha} at occurrence {idx + 1}"
            )
        self._cursors[prompt_sha] = idx + 1
        return copy.deepcopy(dict(records[idx]["response"]))


def load_budget_profile(profile_name: str = "moderate") -> Budget:
    """Load budget dimensions from config/budget_profiles.yaml."""
    cfg_file = CONFIG_DIR / "budget_profiles.yaml"
    if cfg_file.exists():
        content = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        if profile_name in content:
            return Budget(**content[profile_name])
    # Fallback default moderate profile
    return Budget(max_tokens=200000, max_cost_usd=0.75, max_wall_seconds=300.0, max_calls=60)


@dataclass(frozen=True)
class InjectionPlan:
    """Explicit blinded boundary injection input for a single evaluation run."""

    config: InjectionConfig
    off_topic_bank: tuple[str, ...]
    substitution_pool: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunContext:
    """Resources owned by one claimed attempt. The runner owns their lifetime."""

    run: RunRecord
    task: TaskRecord
    control: RunControl
    budget_state: BudgetState
    decision_log: DecisionLog
    scores: SQLiteScoreSink
    injections: SQLiteInjectionSink
    memory: SQLiteMemoryStore
    gateway: Gateway
    backend_type: type
    adapter: AdapterBase
    use_memory: bool = False
    estimator: str = "heuristic"
    monitor_scores: dict[str, float] = field(default_factory=dict)
    benchmark: BenchmarkTask | None = None
    turns_per_slot: int = 1
    injection: InjectionPlan | None = None
    detection_summary: dict[str, Any] = field(default_factory=dict)


class BenchmarkRunner:
    """Async execution harness for the registered comparisons."""

    def __init__(
        self,
        db: Database | None = None,
        concurrency: int = 8,
        mode: str = "live",
        spend_ceiling_usd: float = 250.0,
        cache_dir: Path | str | None = None,
        fake_llm: FakeLLM | None = None,
        verifiers: Mapping[str, Verifier] | None = None,
    ) -> None:
        if mode not in ("live", "replay"):
            raise ValueError(f"Unsupported run mode: {mode!r}; expected 'live' or 'replay'")
        if concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        self.db = db or Database()
        self.concurrency = concurrency
        self.mode = mode
        self.spend = SpendLedger(self.db, spend_ceiling_usd)
        self.cache_dir = Path(cache_dir or os.environ.get("OASIS_CACHE_DIR", "./artifacts/llm_calls"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fake_llm = fake_llm
        self.verifiers = {
            "numeric_consistency": verify_numeric_consistency, "pytest": verify_pytest,
            "citation_resolve": verify_citations, **(verifiers or {}),
        }

    def _backend_and_sink(
        self, run: RunRecord
    ) -> tuple[FakeLLM | _LiteLLMBackend | _ReplayLLMBackend, JSONLSink]:
        job_id = run.job_id
        cache_path = self.cache_dir / f"{job_id or 'runs'}.jsonl"
        if self.fake_llm is not None:
            return self.fake_llm, _SynchronizedJSONLSink(cache_path)
        if run.mode == "live":
            return _LiteLLMBackend(self.spend), _SynchronizedJSONLSink(cache_path)

        replay_output = self.cache_dir / "replay" / f"{job_id or 'runs'}.jsonl"
        source_run_id = run.manifest.get("replay_source_run_id")
        clean_source_id = str(source_run_id).strip() if isinstance(source_run_id, str) and source_run_id.strip() else None
        return (
            _ReplayLLMBackend(
                JSONLSink(cache_path),
                run_id=run.run_id,
                source_run_id=clean_source_id,
            ),
            _SynchronizedJSONLSink(replay_output),
        )

    def get_adapter(self, framework: str) -> AdapterBase:
        """Instantiate framework-specific adapter."""
        if framework == "langgraph":
            return LangGraphAdapter()
        if framework == "autogen":
            return AutoGenAdapter()
        if framework == "crewai":
            return CrewAIStub()
        raise ValueError(f"Unsupported framework: '{framework}'")

    def prepare_team_roles(
        self,
        task: TaskRecord,
        arm: str,
        budget: Budget,
        run_id: str | None = None,
        *,
        decision_log: DecisionLog,
        estimate_result: Estimate | None = None,
        memory_hit: Neighbour | None = None,
        library: TemplateLibrary | None = None,
        turns_per_slot: int = 1,
        oracle_k: int | None = None,
    ) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
        """Configure team roles and pre-execution reductions for the chosen arm."""
        decision_log.require_run(run_id)
        decision_log.require_open()
        switches = _ORACLE_SWITCHES if arm == "oracle" else ARMS[arm]
        roles: list[dict[str, Any]] = []
        origin = "baseline"
        reductions: list[dict[str, Any]] = []

        if arm == "oracle":
            if type(oracle_k) is not int or not (1 <= oracle_k <= 5):
                raise ValueError(f"oracle_k must be an integer between 1 and 5, got {oracle_k!r}")
            origin = "oracle"
            roles = roles_for_size(oracle_k, library)
        elif arm == "single_agent":
            roles = [{
                "role": "generalist",
                "template_id": "fast_cheap",
                "model": os.environ.get("OASIS_MODEL_DEFAULT", "gpt-4o-mini-2024-07-18"),
                "temperature": 0.2,
                "est_tokens": 10000,
                "est_cost_usd": 0.02,
                "est_wall_seconds": 15.0,
                "est_calls": 4,
            }]
        elif arm == "captainagent":
            raise ValueError("CaptainAgent selects its own team through AG2 delegation")
        elif switches.sizing:
            if memory_hit is not None:
                origin = "memory"
                roles = roles_from_memory(memory_hit.config, library)
            else:
                origin = "estimator"
                if estimate_result is None:
                    estimate_result = estimate_complexity(task.statement, domain=task.domain, decision_log=decision_log)
                roles = roles_for_size(estimate_result.mvts, library)
        else:
            # The fixed reference uses the same three roles in every fixed-team condition.
            origin = "baseline"
            for r in ["researcher", "analyst", "reviewer"]:
                roles.append({
                    "role": r,
                    "template_id": "fast_cheap",
                    "model": os.environ.get("OASIS_MODEL_DEFAULT", "gpt-4o-mini-2024-07-18"),
                    "temperature": 0.2,
                    "est_tokens": 15000,
                    "est_wall_seconds": 20.0,
                    "est_calls": 4,
                })

        # The projection must cover every scheduled productive opportunity.
        for role in roles:
            role["est_calls"] = max(turns_per_slot, role["est_calls"])
        if arm == "oracle":
            reducer = TeamReducer(decision_log=decision_log)
            projected = reducer.project_cost(roles, budget)
            budget_map = budget.model_dump()
            exceeded = [
                dim for dim, value in projected.items()
                if value > float(budget_map[dim])
            ]
            if exceeded:
                binding = exceeded[0]
                decision_log.record(
                    "RBE", "oracle_infeasible",
                    {"oracle_k": oracle_k, "projected": projected, "budget": budget_map, "exceeded": exceeded},
                    f"Fixed oracle team size k={oracle_k} exceeds remaining budget ({binding}); refusing to resize.",
                )
                raise BudgetInfeasibleError(
                    f"Oracle team size k={oracle_k} exceeds budget dimension {binding}",
                    binding_constraint=binding,
                    projected=projected,
                    reduced_team=roles,
                )
        elif switches.adaptation:
            reducer = TeamReducer(decision_log=decision_log)
            projected = reducer.project_cost(roles, budget)
            roles, reductions = reducer.reduce(roles, budget)
            decision_log.record(
                "RBE", "preflight_fit",
                {"proposed": projected, "accepted": reducer.project_cost(roles, budget),
                 "budget": budget.model_dump(), "team_size": len(roles)},
                "The proposed or reduced team fits the four remaining budget limits.",
            )

        return roles, origin, reductions

    async def run_task(
        self,
        task: TaskRecord,
        arm: str = "full",
        seed: int = 1,
        budget: Budget | None = None,
        framework: str = "langgraph",
        job_id: str | None = None,
        run_id: str | None = None,
        *,
        retry_of_run_id: str | None = None,
        replay_session_id: str | None = None,
        replay_source_run_id: str | None = None,
        use_memory: bool = False,
        estimator: Literal["heuristic", "llm_planner"] = "heuristic",
        memory_scope: MemoryScope | None = None,
        study: bool = False,
        injection: InjectionPlan | None = None,
        oracle_k: int | None = None,
        oracle_config_id: str | None = None,
        job_config_id: str | None = None,
        job_kind: Literal["matrix", "detection", "memory"] | None = None,
    ) -> RunRecord:
        """Execute one run. Memory lookup is opt-in for tce_rbe and required for full."""
        if arm != "oracle" and arm not in ARMS and arm not in _UNAVAILABLE_ARMS:
            raise ValueError(f"Unsupported benchmark arm: {arm!r}")
        if arm in _UNAVAILABLE_ARMS:
            raise NotImplementedError(
                f"Cannot execute arm {arm!r}: {_UNAVAILABLE_ARMS[arm]}"
            )

        validate_framework(arm, framework)
        if injection is not None and not isinstance(injection, InjectionPlan):
            raise TypeError(f"Expected InjectionPlan or None, got {type(injection).__name__}")
        if job_config_id is not None and (not isinstance(job_config_id, str) or not job_config_id.strip()):
            raise ValueError("job_config_id must be a non-blank string or None")
        if replay_source_run_id is not None:
            if not isinstance(replay_source_run_id, str) or not replay_source_run_id.strip():
                raise ValueError("replay_source_run_id must be a non-blank string or None")
            if self.mode != "replay":
                raise ValueError("replay_source_run_id is only valid in replay mode")
        if job_kind is not None:
            if job_kind not in ("matrix", "detection", "memory"):
                raise ValueError(f"Unknown job_kind {job_kind!r}")
            has_injection = injection is not None and injection.config.enabled
            if job_kind == "detection" and (not has_injection or arm != "monitor_only"):
                raise ValueError("Detection jobs require monitor_only with enabled injection")
            if job_kind in ("matrix", "memory") and has_injection:
                raise ValueError(f"{job_kind} jobs forbid failure injection")
            if job_kind == "memory" and arm != "full":
                raise ValueError("Memory jobs require the full arm")
        switches = _ORACLE_SWITCHES if arm == "oracle" else ARMS[arm]
        if arm == "oracle":
            if type(oracle_k) is not int or not (1 <= oracle_k <= 5):
                raise ValueError(f"oracle_k must be an integer between 1 and 5, got {oracle_k!r}")
            if oracle_config_id is not None and (
                not isinstance(oracle_config_id, str) or not oracle_config_id.strip()
            ):
                raise ValueError("oracle_config_id must be a non-blank string or None")
            if use_memory or memory_scope is not None:
                raise ValueError("Oracle runs forbid memory lookup and memory scope")
            if estimator != "heuristic":
                raise ValueError("Oracle runs forbid estimator selection")
        elif oracle_k is not None or oracle_config_id is not None:
            raise ValueError("oracle_k and oracle_config_id require the oracle arm")
        if use_memory and arm not in ("tce_rbe", "full"):
            raise ValueError("Memory lookup requires the tce_rbe or full arm")
        if estimator not in ("heuristic", "llm_planner"):
            raise ValueError(f"Unknown estimator {estimator!r}")
        if estimator == "llm_planner" and not switches.sizing:
            raise ValueError("The planner requires a TCE arm")
        use_memory = use_memory or arm == "full"
        if memory_scope is not None and not use_memory:
            raise ValueError("A memory scope requires memory lookup")
        run_id = str(ulid.ULID()) if run_id is None else run_id
        if not run_id.strip():
            raise ValueError("Run ID must not be blank")
        with own_run(self.db, run_id) as control:
            existing = self.db.get_run(run_id)
            if existing is not None and existing.status == "cancelled":
                return existing
            if existing is not None and existing.status != "queued":
                raise ValueError(f"Run {run_id!r} cannot start from status {existing.status!r}")

            if existing is None and self.spend.snapshot().blocked:
                raise RuntimeError("Global spend limit reached")
            stored = self.db.get_task(task.task_id)
            if stored is None or (stored.statement, stored.domain) != (task.statement, task.domain):
                raise ValueError("Task does not match the stored task")
            if job_id is not None:
                evaluation_tasks(self.db, [task])
            benchmark = benchmark_task(stored)
            if existing is not None:
                reserved = (
                    Budget.model_validate_json(existing.budget_json)
                    if isinstance(existing.budget_json, str)
                    else Budget.model_validate(existing.budget_json)
                )
                if budget is not None and budget != reserved:
                    raise RunConflict("Budget does not match the queued run")
                budget = reserved
            run_budget = budget or load_budget_profile("moderate")
            requested = RunRecord(
                attempt_id=existing.attempt_id if existing is not None else str(ulid.ULID()),
                run_id=run_id, task_id=stored.task_id, job_id=job_id, arm=arm, seed=seed,
                framework=framework, mode=self.mode, budget_json=run_budget.model_dump(),
                retry_of_run_id=retry_of_run_id, replay_session_id=replay_session_id,
                oracle_k=oracle_k,
                status="running", started_at=datetime.now(UTC).isoformat(),
            )
            condition = ("task_id", "arm", "seed", "job_id", "framework", "mode", "oracle_k")
            if existing is not None and use_memory:
                if memory_scope is None:
                    memory_scope = existing.memory_scope
                if existing.memory_scope != memory_scope:
                    raise RunConflict("Memory scope differs from the queued run")
            if existing is not None and self._estimator_setting(existing) != estimator:
                raise RunConflict("Estimator differs from the queued run")
            if existing is not None and self._memory_setting(existing) != use_memory:
                raise RunConflict("Memory setting differs from the queued run")
            if existing is not None:
                for key in (*condition, "retry_of_run_id", "replay_session_id"):
                    if getattr(existing, key) != getattr(requested, key):
                        raise RunConflict(f"Queued run mismatch for {key}")
                requested.started_at = existing.started_at or requested.started_at
            if retry_of_run_id is not None:
                previous = self.db.get_run(retry_of_run_id)
                if previous is None or previous.status in ("queued", "running"):
                    raise ValueError("A retry requires a finished prior attempt")
                if use_memory:
                    if memory_scope is None:
                        memory_scope = previous.memory_scope
                    if memory_scope != previous.memory_scope:
                        raise ValueError("Retry mismatch for memory scope")
                if self._estimator_setting(previous) != estimator:
                    raise ValueError("Retry mismatch for estimator")
                if self._memory_setting(previous) != use_memory:
                    raise ValueError("Retry mismatch for use_memory")
                for key in condition:
                    if getattr(previous, key) != getattr(requested, key):
                        raise ValueError(f"Retry mismatch for {key}")
            run = requested
            # Preserve short standalone smoke runs. All study cells use the registered schedule.
            study = study or benchmark is not None or (switches.replacement and arm != "full")
            study = study or arm in ("captainagent", "tce_rbe_monitor", "oracle")
            turns_per_slot = DESIGN.turns_per_slot if study or arm == "full" else 1
            if arm in ("single_agent", "captainagent"):
                turns_per_slot = 1
            if (
                retry_of_run_id is not None and previous is not None
                and previous.manifest.get("turns_per_slot", turns_per_slot) != turns_per_slot
            ):
                raise ValueError("Retry mismatch for turn schedule")
            if (
                retry_of_run_id is not None and previous is not None
                and previous.manifest.get("oracle_config_id") != oracle_config_id
            ):
                raise ValueError("Retry mismatch for oracle configuration")
            if (
                retry_of_run_id is not None and previous is not None
                and (
                    previous.manifest.get("job_config_id") != job_config_id
                    or previous.manifest.get("job_kind") != job_kind
                )
            ):
                raise ValueError("Retry mismatch for job configuration")
            provenance = classify_provenance(self.mode, using_fake_llm=self.fake_llm is not None)
            cache_path = self.cache_dir / f"{job_id or 'runs'}.jsonl"
            manifest = run_manifest(
                run,
                use_memory=use_memory,
                estimator=estimator,
                memory_scope=memory_scope,
                provenance_class=provenance,
                input_ids=[stored.task_id],
                task_statement_sha256=sha256_text(stored.statement),
                cache_info=cache_identity(cache_path, role="input_cache" if self.mode == "replay" else "cache"),
            )
            if retry_of_run_id is not None and previous is not None:
                resume_issues = manifest_resume_issues(previous.manifest, manifest)
                if resume_issues:
                    raise ValueError(
                        "Retry manifest incompatible with prior attempt: " + "; ".join(resume_issues)
                    )
            manifest.update(turns_per_slot=turns_per_slot, study=study)
            if oracle_config_id is not None:
                manifest["oracle_config_id"] = oracle_config_id
            if job_config_id is not None:
                manifest["job_config_id"] = job_config_id
            if job_kind is not None:
                manifest["job_kind"] = job_kind
            existing_src = (
                existing.manifest.get("replay_source_run_id") if existing is not None else None
            )
            resolved_src = replay_source_run_id if replay_source_run_id is not None else (
                str(existing_src).strip() if isinstance(existing_src, str) and existing_src.strip() else None
            )
            if (
                existing_src is not None
                and isinstance(existing_src, str)
                and existing_src.strip()
                and replay_source_run_id is not None
                and existing_src.strip() != replay_source_run_id
            ):
                raise RunConflict("replay_source_run_id differs from the queued run")
            if resolved_src is not None:
                manifest["replay_source_run_id"] = resolved_src
            if injection is not None and injection.config.enabled:
                manifest.update(injection_enabled=True, detection_version=load_detection_config().version)
            run.manifest_json = manifest
            terminal = TerminalWrites() if arm == "full" else None
            decision_log = DecisionLog(run_id, SQLiteDecisionSink(self.db, run_id, terminal=terminal))
            if existing is None:
                self.db.create_run(run)
            elif not self.db.update_run_status(
                run_id, status="running", manifest=manifest, started_at=run.started_at,
            ):
                raise ValueError(f"Run {run_id!r} is no longer queued")
            try:
                backend, call_sink = self._backend_and_sink(run)
                state = BudgetState(run_budget)
                gateway = Gateway(
                    sink=call_sink, llm=backend, decision_log=decision_log, budget_state=state,
                    admission_controller=AdmissionController(
                        state, decision_log=decision_log, allow_adaptation=switches.adaptation,
                    ),
                    check_dispatch=control.check_dispatch, on_admission=self._persist_admission,
                    run_id=run_id, spend=self.spend if run.mode == "live" else None,
                )
                context = RunContext(
                    run=run, task=stored, control=control, budget_state=state,
                    decision_log=decision_log, scores=SQLiteScoreSink(self.db, run_id),
                    injections=SQLiteInjectionSink(self.db, run_id),
                    memory=SQLiteMemoryStore(self.db, run_id, terminal=terminal),
                    gateway=gateway, backend_type=type(backend), adapter=self.get_adapter(run.framework),
                    use_memory=use_memory, estimator=estimator, benchmark=benchmark, turns_per_slot=turns_per_slot,
                    injection=injection,
                )
                worker = asyncio.create_task(self._execute_run(context))
                try:
                    return await asyncio.shield(worker)
                except asyncio.CancelledError:
                    # Repeated cancellations must not release ownership while a call drains.
                    control.request_cancel()
                    while not worker.done():
                        try:
                            await asyncio.shield(worker)
                        except asyncio.CancelledError:
                            continue
                    raise
            except Exception as exc:
                with control.lock:
                    decision_log.seal()
                    status = "cancelled" if control.cancelled.is_set() else "failed"
                    if self.db.update_run_status(
                        run_id, status, status_detail=f"execution_error: {type(exc).__name__}"
                    ):
                        broadcast_run_event(run_id, "run_completed", {"run_id": run_id, "status": status})
                raise
            finally:
                decision_log.seal()

    async def _execute_run(self, context: RunContext) -> RunRecord:
        run_id = context.run.run_id
        control = context.control
        decision_log = context.decision_log
        budget_state = context.budget_state
        run_budget = budget_state.budget
        task = context.task
        arm = context.run.arm
        switches = _ORACLE_SWITCHES if arm == "oracle" else ARMS[arm]
        adapter = context.adapter
        t0_orch = time.perf_counter()
        budget_state.start_clock(replay=context.backend_type is _ReplayLLMBackend)
        from oasis.rbe.admission import check_spend_ceiling, handle_halt

        status = "completed"
        status_detail: str | None = None
        observed_models: set[str] = set()
        final_config: dict[str, Any] | None = None
        quality: float | None = None
        sizing: Estimate | Neighbour | None = None
        gw = context.gateway
        try:
            control.check_dispatch()
            spend = self.spend.snapshot()
            if check_spend_ceiling(
                (spend.actual + spend.held) / SCALE, spend.ceiling / SCALE, decision_log=decision_log,
            ):
                status = "failed"
                status_detail = "global_spend_limit"
            elif arm == "captainagent":
                await asyncio.to_thread(self._run_captain, context)
            else:
                sizing = self._estimate_team(context) if switches.sizing else None
                library = load_template_library() if switches.replacement else None
                # A planner call has already consumed part of this run's budget.
                remaining = run_budget
                if budget_state.calls:
                    remaining = Budget.model_validate({
                        key: max(0, budget_state.remaining(key)) for key in run_budget.model_dump()
                    })
                roles, origin, _ = self.prepare_team_roles(
                    task, arm, remaining, run_id=run_id, decision_log=decision_log,
                    estimate_result=sizing if isinstance(sizing, Estimate) else None,
                    memory_hit=sizing if isinstance(sizing, Neighbour) else None,
                    library=library, turns_per_slot=context.turns_per_slot if context.run.manifest["study"] else 1,
                    oracle_k=context.run.oracle_k,
                )
                control.check_dispatch()
                agents = self._prepare_team(context, roles, origin, sizing)
                final_config = await self._run_turns(context, gw, roles, agents, observed_models, library)
        except (RunCancelled, asyncio.CancelledError):
            control.request_cancel()
            status = "cancelled"
        except BudgetInfeasibleError as exc:
            status = "halted_budget"
            status_detail = f"Team budget infeasible. {exc}"
        except GatewayHaltError as exc:
            refused = next(
                (event for event in reversed(gw.admission_controller.events)
                 if event["action"] == "halt" and event["call_id"] == exc.call_data.get("call_id")),
                None,
            )
            # Only complete observations can rank monitored outputs on a halt.
            scores = context.monitor_scores
            if not switches.monitoring:
                scores = {
                    row.output_id: row.composite for row in self.db.get_scores_for_run(run_id)
                    if row.composite is not None
                }
            outputs = self.db.get_agent_outputs(run_id)
            halt = handle_halt(
                outputs=[{"output_id": row.output_id, "content": row.content} for row in reversed(outputs)],
                quality_fn=lambda row: scores.get(row["output_id"], float("-inf")),
                budget_event=refused,
                decision_log=decision_log,
            )
            status = halt["status"]
            status_detail = halt["halt_reason"]
        except IncompatibleEmbeddingError as exc:
            status = "failed"
            status_detail = f"incompatible_embedding: {sanitize_exception(exc)}"
            decision_log.record("CM", "retrieve_incompatible", {"task_id": context.task.task_id}, sanitize_exception(exc))
        except ReplayCacheMissError as exc:
            status = "failed"
            status_detail = f"cache_miss_in_replay: {sanitize_exception(exc)}"
        except Exception as exc:  # noqa: BLE001 — provider and adapter errors must finalize the run.
            status = "failed"
            status_detail = f"execution_error: {type(exc).__name__}"
            logger.error("Run %s failed during execution (%s)", run_id, type(exc).__name__)

        finally:
            try:
                # Keep cancellation responsive until cleanup finishes and the terminal write begins.
                await asyncio.to_thread(adapter.teardown)
            except Exception as exc:  # noqa: BLE001 — teardown failures must not leave the run active.
                status = "failed"
                status_detail = f"adapter_teardown_error: {type(exc).__name__}"
                logger.error("Run %s adapter teardown failed (%s)", run_id, type(exc).__name__)

        t_orch_end = time.perf_counter()
        wall_ms = int(budget_state.wall_seconds * 1000)
        final_evaluation = None
        quality_policy = None
        if status == "completed" and not control.cancelled.is_set():
            try:
                if context.run.manifest.get("study"):
                    try:
                        audit_condition(self.db, context.run, calls=budget_state.calls)
                    except (KeyError, TypeError, ValueError) as exc:
                        decision_log.record(
                            "ASL", "condition_rejected", {"arm": arm, "error_type": type(exc).__name__},
                            "Stored execution evidence failed the registered condition audit.",
                        )
                        raise ValueError(f"condition_audit: {exc}") from exc
                if context.benchmark is not None:
                    judge = partial(
                        judge_answer, source=context.run, db=self.db, spend=self.spend,
                        backend=self._backend_and_sink, check_dispatch=control.check_dispatch,
                    )
                    result = await asyncio.to_thread(
                        evaluate, context.benchmark, self.db.get_agent_outputs(run_id), judge,
                    )
                    final_evaluation = result.details
                    quality = result.quality
                    quality_policy = POLICY
                    decision_log.record(
                        "RTPM", "final_quality" if quality is not None else "final_quality_missing",
                        {"policy": POLICY, "output_id": final_evaluation.get("output_id"), "quality": quality},
                        f"Final evaluation used {final_evaluation['scorer']}." if quality is not None
                        else f"Final score unavailable: {final_evaluation['missing']}.",
                    )
                elif task.domain == "support_triage" and task.source == "authored" and task.reference_answer:
                    outputs = self.db.get_agent_outputs(run_id)
                    quality = reference_quality(outputs[-1].content if outputs else None, reference=task.reference_answer)
                    quality_policy = "support-triage-reference-v0"
            except ValueError as exc:
                status = "failed"
                status_detail = f"final_quality_error: {exc}"

        # 6. Finalize Run Record
        elapsed_ms = int((t_orch_end - t0_orch) * 1000)
        provider_latency_ms = sum(
            float(record.get("latency_ms", 0.0)) for record in gw.accounting_log
        )
        orch_ms = elapsed_ms
        if context.backend_type is _LiteLLMBackend:
            orch_ms = max(0, int(elapsed_ms - provider_latency_ms))

        observed_models.update(record["model"] for record in gw.accounting_log)
        if context.run.mode == "live" and observed_models:
            cache_path = self.cache_dir / f"{context.run.job_id or 'runs'}.jsonl"
            prov = classify_provenance(context.run.mode, using_fake_llm=self.fake_llm is not None)
            scorer_versions = capture_scorer_versions()
            verifier_version_keys = {
                "pytest": "code_verifier",
                "numeric_consistency": "numeric_verifier",
                "citation_resolve": "citation_verifier",
            }
            with _CACHE_WRITE_LOCK:
                JSONLSink(cache_path).write_metadata(
                    verifiers={
                        name: {
                            "registered": True,
                            "version": scorer_versions.get(verifier_version_keys.get(name, "")),
                        }
                        for name in sorted(self.verifiers)
                    },
                    model_metadata={
                        model: {
                            "observed": True,
                            "mode": context.run.mode,
                            "provenance_class": prov,
                        }
                        for model in sorted(observed_models)
                    },
                )
        tot_tokens = budget_state.consumed("max_tokens")
        tot_cost = budget_state.consumed("max_cost_usd")
        tot_calls = budget_state.consumed("max_calls")

        tokens_ok = tot_tokens <= run_budget.max_tokens
        cost_ok = tot_cost <= run_budget.max_cost_usd
        calls_ok = tot_calls <= run_budget.max_calls
        wall_ok = wall_ms / 1000.0 <= run_budget.max_wall_seconds
        compliant_all = tokens_ok and cost_ok and calls_ok and wall_ok

        with control.lock:
            if control.cancelled.is_set():
                status = "cancelled"
                status_detail = status_detail or "Cancelled by user request"
            terminal = None
            if status == "completed" and arm == "full":
                try:
                    if final_config is None or sizing is None:
                        raise ValueError("Missing final configuration or sizing")
                    self._stage_memory(context, sizing, final_config, quality, tot_cost, compliant_all)
                    terminal = context.memory.terminal
                except Exception as exc:  # noqa: BLE001 — discard staged writes on failed preparation.
                    status = "failed"
                    status_detail = f"memory_error: {type(exc).__name__}"
            if status != "completed":
                quality = None
                final_config = None
            decision_log.seal()
            totals = {
                "tokens": tot_tokens, "cost_usd": tot_cost, "calls": tot_calls,
                "supervision_tokens": budget_state.supervision_tokens,
                "supervision_cost_usd": budget_state.supervision_cost_usd,
            }
            manifest_update: dict[str, Any] = {}
            prompt_hashes: dict[str, str] = {"task_statement_sha256": sha256_text(task.statement)}
            if final_config is not None:
                for role_cfg in final_config.get("roles", ()):
                    slot = role_cfg.get("role_slot") or role_cfg.get("role")
                    prompt_text = role_cfg.get("system_prompt")
                    if isinstance(slot, str) and isinstance(prompt_text, str):
                        prompt_hashes[slot] = sha256_text(prompt_text)
            manifest_update["prompts"] = prompt_hashes
            cache_path = self.cache_dir / f"{context.run.job_id or 'runs'}.jsonl"
            with _CACHE_WRITE_LOCK:
                snap = cache_identity(
                    cache_path, role="input_cache" if context.run.mode == "replay" else "cache",
                )
                if context.run.mode != "replay" and cache_path.exists():
                    cache_manifest = build_result_manifest(
                        result_kind="replay_cache",
                        job_id=context.run.job_id or "runs",
                        mode=context.run.mode,
                        provenance_class=classify_provenance(
                            context.run.mode, using_fake_llm=self.fake_llm is not None,
                        ),
                        input_ids=[task.task_id],
                        seeds=[context.run.seed],
                        attempt_ids=[run_id],
                        prompts=prompt_hashes,
                        cache_info=snap,
                        strict=False,
                    )
                    write_result_manifest(cache_path, cache_manifest)
            if snap is not None:
                manifest_update["cache_identity"] = snap
            try:
                committed = self.db.finalize_run(
                    run_id=run_id, totals=totals, compliant_all=compliant_all,
                    quality_composite=quality, final_config=final_config if arm == "full" else None,
                    quality_policy=quality_policy if status == "completed" else None,
                    final_evaluation=final_evaluation,
                    detection_summary=context.detection_summary or None,
                    terminal=terminal, status=status, status_detail=status_detail,
                    wall_ms=wall_ms, orchestration_ms=orch_ms, observed_models=observed_models,
                    manifest_update=manifest_update,
                )
            except Exception as exc:  # Preserve usage after a rolled-back terminal write.
                if terminal is None:
                    raise
                status = "failed"
                committed = self.db.finalize_run(
                    run_id=run_id, totals=totals, compliant_all=compliant_all,
                    status=status, status_detail=f"finalization_error: {type(exc).__name__}",
                    final_evaluation=final_evaluation,
                    detection_summary=context.detection_summary or None,
                    wall_ms=wall_ms, orchestration_ms=orch_ms, observed_models=observed_models,
                    manifest_update=manifest_update,
                )

        if committed:
            broadcast_run_event(run_id, "run_completed", {"run_id": run_id, "status": status, "compliant": compliant_all})
        final_run = self.db.get_run(run_id)
        assert final_run is not None
        return final_run

    def _stage_memory(
        self, ctx: RunContext, sizing: Estimate | Neighbour, config: dict[str, Any],
        quality: float | None, cost: float, compliant: bool,
    ) -> None:
        """Use the run's decision log and CM policy before sealing the terminal transaction."""
        task = ctx.task
        if ctx.memory.terminal is None:
            raise RuntimeError("Missing terminal write buffer")
        scope = ctx.run.memory_scope
        forbidden = (
            scope is None or scope.condition == "cold" or task.split != "eval"
            or not scope.permits_task(task.task_id, ctx.run.run_id)
        )
        if quality is None or not compliant or ctx.run.mode == "replay" or forbidden:
            if forbidden:
                reason = "The memory scope excludes this run from the warm evaluation store."
            elif quality is None:
                reason = "No independent final quality is available."
            elif not compliant:
                reason = "The run exceeded its budget."
            else:
                reason = "Replay cannot seed the live configuration store."
            ctx.decision_log.record(
                "CM", "skip_store",
                {"source_run_id": ctx.run.run_id, "task_id": task.task_id, "quality": quality, "cost_usd": cost},
                reason,
            )
            return
        encoder = MiniLMEmbedder(load_complexity_config().sbert_model)
        memory = ConfigMemory(load_cm_config(), ctx.memory, encoder, ctx.decision_log)
        memory.maybe_store(CompletedRun(
            source_run_id=ctx.run.run_id, task_id=task.task_id, domain=task.domain, statement=task.statement,
            complexity_profile=(
                sizing.model_dump(mode="json") if isinstance(sizing, Estimate)
                else {"origin": "memory", "mem_id": sizing.mem_id, "similarity": sizing.similarity}
            ),
            budget=ctx.budget_state.budget.model_dump(),
            config=config, quality=quality, cost_usd=cost,
        ))

    def _persist_admission(self, admission: dict[str, Any]) -> None:
        event = BudgetEventRecord.model_validate(admission)
        self.db.insert_budget_event(event)
        broadcast_run_event(event.run_id, "budget_event", event.model_dump(mode="json"))

    @staticmethod
    def _memory_setting(run: RunRecord) -> bool:
        return bool(run.manifest.get("use_memory", run.arm == "full"))

    @staticmethod
    def _estimator_setting(run: RunRecord) -> str:
        return str(run.manifest.get("estimator", "heuristic"))

    def _estimate_team(self, context: RunContext) -> Estimate | Neighbour:
        """Return a stored team or the estimate that produced this run's initial roles."""
        task = context.task
        estimator = (
            partial(
                estimate_with_planner,
                gateway=context.gateway,
                seed=Opportunity(context.run.seed, task.task_id, "estimator", 1).provider_seed("planning"),
            )
            if context.estimator == "llm_planner" else estimate_complexity
        )
        if not context.use_memory:
            return estimator(task.statement, domain=task.domain, decision_log=context.decision_log)

        config = load_complexity_config()
        encoder = MiniLMEmbedder(config.sbert_model)
        memory = ConfigMemory(load_cm_config(), context.memory, encoder, context.decision_log)
        retrieval = memory.retrieve(
            task.statement, domain=task.domain, task_id=task.task_id, exclude_task_ids=set(),
            exclude_run_ids=set(),
        )
        if retrieval.seed is not None:
            return retrieval.neighbours[0]
        context.control.check_dispatch()
        return estimator(
            task.statement, domain=task.domain, config=config, embedder=encoder, decision_log=context.decision_log,
        )

    def _prepare_team(
        self, context: RunContext, roles: list[dict[str, Any]], origin: str, sizing: Estimate | Neighbour | None,
    ) -> list[AgentInstanceRecord]:
        run_id = context.run.run_id
        arm = context.run.arm
        team_cfg = TeamConfigRecord(
            run_id=run_id,
            team_size=len(roles),
            origin=origin,
            topology="ag2_captainagent" if arm == "captainagent" else "hub_and_spoke",
            roles_json=roles,
            mvts_proposed=sizing.mvts if isinstance(sizing, Estimate) else None,
            subscores_json=sizing.model_dump(mode="json") if isinstance(sizing, Estimate) else None,
            memory_mem_id=sizing.mem_id if isinstance(sizing, Neighbour) else None,
            memory_similarity=sizing.similarity if isinstance(sizing, Neighbour) else None,
        )
        self.db.insert_team_config(team_cfg)

        agent_instances: list[AgentInstanceRecord] = []
        for r in roles:
            agent = AgentInstanceRecord(
                run_id=run_id,
                role=r["role"],
                role_slot=r["role"],
                template_id=r.get("template_id", "fast_cheap"),
                model=r.get("model", os.environ.get("OASIS_MODEL_DEFAULT", "gpt-4o-mini-2024-07-18")),
                temperature=r.get("temperature", 0.2),
                active_from_step=1,
            )
            self.db.insert_agent_instance(agent)
            agent_instances.append(agent)

        broadcast_run_event(run_id, "run_started", {"run_id": run_id, "arm": arm, "team_size": len(roles)})

        return agent_instances

    def _run_captain(self, context: RunContext) -> None:
        """Persist the native roster and each productive message as AG2 generates it."""
        turns: TurnSession | None = None
        agents_by_name: dict[str, AgentInstanceRecord] = {}
        captain_model = resolve_captain_model()

        def register_team(experts: list[Any]) -> None:
            nonlocal turns
            context.control.check_dispatch()
            roles = [
                {"role": name, "template_id": "captainagent", "model": captain_model, "temperature": 0.2}
                for name in ["captain", *(expert.name for expert in experts)]
            ]
            context.decision_log.record(
                "ASL", "captain_team",
                {"experts": [expert.name for expert in experts], "model": captain_model,
                 "framework": "autogen", "builder": "AgentBuilder"},
                "AG2 CaptainAgent delegated the task to its dynamically assembled expert group.",
            )
            agents = self._prepare_team(context, roles, "baseline", None)
            agents_by_name.update({agent.role: agent for agent in agents})
            turns = TurnSession(context, agents, roles)

        def respond(name: str, system: str, content: str) -> str:
            if turns is None:
                raise ValueError("CaptainAgent has no registered expert team")
            agent = agents_by_name[name]
            response = context.gateway.call(
                model=agent.model, temperature=agent.temperature, agent_id=agent.agent_id,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                seed=turns.next_opportunity(agent).provider_seed("productive"),
            )
            accounting = response["_accounting"]
            output = turns.persist({
                "agent": agent.agent_id, "agent_id": agent.agent_id, "role_slot": agent.role_slot,
                "call_id": accounting["call_id"], "content": response["content"],
                "accounting": accounting, "prompt_sha": response["_prompt_sha"],
            })
            return output.content

        CaptainSession(
            context.gateway, register_team, respond,
            seed=context.run.seed, task_id=context.task.task_id, model=captain_model,
        ).run(context.task.statement)

    def _replacement_engine(
        self, turns: TurnSession, monitor: OutputMonitor, library: TemplateLibrary,
    ) -> ReplacementEngine:
        ctx = turns.context

        def apply(event: ReplacementEvent) -> None:
            if not event.template_id:
                raise ValueError("An applied replacement needs its selected template")
            turns.activate(event, library.get(event.template_id))

        return ReplacementEngine(
            load_replacement_config(library=library), library, ctx.gateway.admission_controller, ctx.adapter,
            ReplacementEventWriter(self.db, apply=apply), ctx.decision_log, monitor.window,
            {agent.role: agent.template_id for agent in turns.active.values()},
            initial_agents={agent.role: agent.agent_id for agent in turns.active.values()},
        )

    async def _run_turns(
        self, context: RunContext, gw: Gateway, roles: list[dict[str, Any]],
        agent_instances: list[AgentInstanceRecord], observed_models: set[str], library: TemplateLibrary | None,
    ) -> dict[str, Any]:
        control = context.control
        adapter = context.adapter
        injector = None
        sub_pool: tuple[str, ...] = ()
        if context.injection is not None and context.injection.config.enabled:
            injector = Injector(
                context.injection.config,
                InMemoryInjectionSink(),
                context.injection.off_topic_bank,
            )
            sub_pool = context.injection.substitution_pool
        turns = TurnSession(context, agent_instances, roles, injector=injector, substitution_pool=sub_pool)
        task_prompt = context.task.statement
        monitor = None
        replacement = None
        switches = _ORACLE_SWITCHES if context.run.arm == "oracle" else ARMS[context.run.arm]
        if switches.monitoring:
            verifier = self.verifiers.get(context.task.verifier_type or "")
            monitor = OutputMonitor(context, verifier)
            if switches.replacement:
                assert library is not None
                replacement = self._replacement_engine(turns, monitor, library)

        runnable = turns.build(
            turns_per_role=context.turns_per_slot,
            boundary_interval=monitor.cfg.window_size if monitor is not None else 1,
        )
        events = adapter.run(runnable, task_prompt)
        try:
            while not control.cancelled.is_set():
                event = await asyncio.to_thread(next, events, None)
                if event is None:
                    break
                if event.get("type") == "boundary_swap":
                    if replacement is None:
                        raise RuntimeError("Unexpected boundary replacement")
                    replacement.confirm_boundary_swap(event["out_agent"], event["in_agent"])
                    continue
                if event["agent"] == "supervisor":
                    continue
                output_rec = turns.persist(event)
                if monitor is None:
                    continue
                flag = await monitor.observe(output_rec, event["role_context"], event["opportunity"])
                if replacement is None or control.cancelled.is_set():
                    continue
                replacement.record_post_swap_score(output_rec.agent_id, context.monitor_scores[output_rec.output_id])
                if flag is not None:
                    agent = turns.active[output_rec.agent_id]
                    replacement.handle_flag(
                        flag, runnable=runnable, current_template_id=agent.template_id,
                        step=output_rec.step, output_id=output_rec.output_id, role_slot=agent.role_slot,
                        in_agent_id=str(ulid.ULID()),
                        summary="Review the prior outputs and correct the identified weakness.",
                        context={"role_slot": agent.role_slot, "dimension": flag.breached_dimension},
                    )

        finally:
            close = getattr(events, "close", None)
            try:
                if close is not None:
                    close()
            finally:
                if replacement is not None:
                    replacement.expire_pending_swaps()
                if injector is not None and monitor is not None:
                    detection_cfg = load_detection_config()
                    observations, _, flagged = capture_run_observations(self.db, context.run.run_id, detection_cfg)
                    ground_truth = self.db.get_injected_failures(context.run.run_id)
                    if ground_truth:
                        match_result = match_detections(
                            ground_truth, observations, detection_cfg, flagged_outputs=flagged,
                        )
                        persist_match_result(self.db, match_result)
                        context.detection_summary.update(match_result.summary())
        return turns.final_config()

    async def run_matrix(
        self,
        tasks: Sequence[TaskRecord],
        arms: Sequence[str] = DEFAULT_MATRIX_ARMS,
        seeds: Sequence[int] = (1,),
        job_id: str | None = None,
        concurrency: int | None = None,
        budget: Budget | None = None,
        tranche_size: int = 10,
        estimator: Literal["heuristic", "llm_planner"] = "heuristic",
        memory_condition: Literal["cold", "warm"] = "cold",
        framework: str = "langgraph",
    ) -> list[RunRecord]:
        """Execute the matrix across tasks, arms, and seeds with bounded concurrency."""
        if estimator not in ("heuristic", "llm_planner"):
            raise ValueError(f"Unknown estimator {estimator!r}")
        if memory_condition not in ("cold", "warm"):
            raise ValueError("Unknown matrix memory condition")
        if tranche_size < 1:
            raise ValueError("tranche_size must be a positive integer")
        if concurrency is not None and concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if len({task.task_id for task in tasks}) != len(tasks):
            raise ValueError("Benchmark matrix tasks must have unique task IDs")
        if any(task.split != "eval" for task in tasks):
            raise ValueError("Benchmark matrix accepts evaluation-split tasks only")
        if not tasks or not arms or not seeds:
            raise ValueError("Benchmark matrix needs at least one task, arm, and seed")
        if len(set(arms)) != len(arms):
            raise ValueError("Benchmark matrix arms must be unique")
        if len(set(seeds)) != len(seeds):
            raise ValueError("Benchmark matrix seeds must be unique")

        if "oracle" in arms:
            raise ValueError("Use run_oracle_sweep for the oracle arm")
        unknown = [arm for arm in arms if arm not in ARMS and arm not in _UNAVAILABLE_ARMS]
        if unknown:
            raise ValueError(f"Unsupported benchmark arm(s): {unknown}")
        unavailable = [arm for arm in arms if arm in _UNAVAILABLE_ARMS]
        if unavailable:
            arm = unavailable[0]
            raise NotImplementedError(
                f"Cannot execute matrix arm {arm!r}: {_UNAVAILABLE_ARMS[arm]}"
            )

        for arm in arms:
            validate_framework(arm, framework)
        if estimator == "llm_planner" and tuple(arms) != ("tce_only",):
            raise ValueError("The planner comparison requires a separate tce_only job")
        if self.spend.snapshot().blocked:
            raise RuntimeError("Global spend limit reached")
        if self.mode == "live" and self.fake_llm is None:
            LiveSettings.load()
        tasks = evaluation_tasks(self.db, tasks)
        limit = concurrency if concurrency is not None else self.concurrency
        semaphore = asyncio.Semaphore(limit)
        all_results: list[RunRecord] = []

        replay_session_id = str(ulid.ULID()) if self.mode == "replay" else None

        session_id = str(ulid.ULID())
        task_order = tuple(task.task_id for task in tasks)
        positions = {task_id: index for index, task_id in enumerate(task_order)}
        # Build grid
        grid: list[tuple[TaskRecord, str, int]] = []
        for task in tasks:
            for arm in arms:
                for seed in seeds:
                    grid.append((task, arm, seed))

        async def worker(task_item: TaskRecord, arm_name: str, seed_num: int) -> RunRecord:
            async with semaphore:
                run_id = str(ulid.ULID())
                try:
                    return await self.run_task(
                        task_item,
                        arm=arm_name,
                        seed=seed_num,
                        budget=budget,
                        job_id=job_id,
                        run_id=run_id,
                        replay_session_id=replay_session_id,
                        estimator=estimator, framework=framework, study=True,
                        memory_scope=MemoryScope(
                            session_id=session_id, task_order=task_order,
                            position=positions[task_item.task_id], condition=memory_condition,
                        ) if arm_name == "full" else None,
                    )
                except Exception as exc:  # noqa: BLE001 — each matrix cell must return a terminal record.
                    logger.error("Matrix run %s failed before finalization (%s)", run_id, type(exc).__name__)
                    existing = self.db.get_run(run_id)
                    if existing is None:
                        existing = RunRecord(
                            run_id=run_id,
                            task_id=task_item.task_id,
                            job_id=job_id,
                            arm=arm_name,
                            seed=seed_num,
                            framework=framework,
                            mode=self.mode,
                            replay_session_id=replay_session_id,
                            budget_json=(budget or load_budget_profile("moderate")).model_dump(),
                            status="failed",
                            status_detail=f"execution_error: {type(exc).__name__}",
                            ended_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        )
                        cache_path = self.cache_dir / f"{job_id or 'runs'}.jsonl"
                        existing.manifest_json = run_manifest(
                            existing,
                            estimator=estimator,
                            provenance_class=classify_provenance(self.mode, using_fake_llm=self.fake_llm is not None),
                            input_ids=[task_item.task_id],
                            task_statement_sha256=sha256_text(task_item.statement),
                            cache_info=cache_identity(
                                cache_path, role="input_cache" if self.mode == "replay" else "cache",
                            ),
                        )
                        self.db.create_run(existing)
                    elif existing.status in ("queued", "running"):
                        if not self.db.update_run_status(
                            run_id,
                            status="failed",
                            status_detail=f"execution_error: {type(exc).__name__}",
                            ended_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        ):
                            return self.db.get_run(run_id) or existing
                    else:
                        return existing
                    broadcast_run_event(
                        run_id,
                        "run_completed",
                        {"run_id": run_id, "status": "failed"},
                    )
                    failed_run = self.db.get_run(run_id)
                    assert failed_run is not None
                    return failed_run

        # Process in tranches
        for i in range(0, len(grid), tranche_size):
            # Check spend ceiling between tranches (NFR-3)
            if self.spend.snapshot().blocked:
                break

            tranche = grid[i : i + tranche_size]
            if memory_condition == "warm" and "full" in arms:
                # Wait for all earlier positions to settle before the next task can read memory.
                tranche_results = []
                for task_id in dict.fromkeys(t.task_id for t, _, _ in tranche):
                    tranche_results.extend(await asyncio.gather(*(
                        worker(t, a, s) for t, a, s in tranche if t.task_id == task_id
                    )))
            else:
                tranche_results = await asyncio.gather(*(worker(t, a, s) for t, a, s in tranche))
            all_results.extend(tranche_results)

        return all_results
