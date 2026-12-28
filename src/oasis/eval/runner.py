"""Async benchmark runner and matrix execution harness (FR-26, FR-30, NFR-1, NFR-3).

Supports the following currently executable ablation arms:
1. vanilla_fixed
2. single_agent
3. tce_only
4. rbe_only
5. tce_rbe
6. monitor_only

Operational constraints:
- Bounded concurrency via asyncio.Semaphore (default 8 per DEPLOYMENT.md).
- Global API spend ceiling checked after every tranche (NFR-3).
- Live mode uses LiteLLM; replay mode reads the recorded JSONL cache.
- FakeLLM is used only when explicitly injected by tests.
- Arms depending on unavailable components fail explicitly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import ulid
import yaml

from oasis.adapters.autogen_adapter import AutoGenAdapter
from oasis.adapters.base import AdapterBase
from oasis.adapters.crewai_stub import CrewAIStub
from oasis.adapters.langgraph_adapter import LangGraphAdapter
from oasis.api.routes_runs import broadcast_run_event
from oasis.cm import ConfigMemory, load_cm_config
from oasis.db.models import (
    AgentInstanceRecord,
    AgentOutputRecord,
    BudgetEventRecord,
    Database,
    RunRecord,
    TaskRecord,
    TeamConfigRecord,
)
from oasis.db.sinks import (
    SQLiteDecisionSink,
    SQLiteInjectionSink,
    SQLiteMemoryStore,
    SQLiteScoreSink,
)
from oasis.eval.lifecycle import RunCancelled, RunConflict, RunControl, own_run
from oasis.eval.manifest import run_manifest
from oasis.eval.monitor import OutputMonitor, Verifier
from oasis.gateway._hash import hash_request
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import Gateway, GatewayHaltError
from oasis.rbe.budget import Budget, BudgetState
from oasis.rbe.reducer import BudgetInfeasibleError, TeamReducer
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.tce import Estimate, load_complexity_config
from oasis.tce import estimate as estimate_complexity
from oasis.tce.roles import roles_for_size
from oasis.xai.decision_log import DecisionLog

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "config"

DEFAULT_MATRIX_ARMS = (
    "vanilla_fixed",
    "single_agent",
    "tce_only",
    "rbe_only",
    "tce_rbe",
)
_EXECUTABLE_ARMS = frozenset({
    *DEFAULT_MATRIX_ARMS,
    "monitor_only",
})
_UNAVAILABLE_ARMS = {
    "captainagent": "the CaptainAgent baseline adapter is not implemented",
    "full": "the RTPM and replacement pipelines are not implemented",
    "oracle": "the oracle team-size sweep is not implemented",
}
_CACHE_WRITE_LOCK = Lock()
logger = logging.getLogger(__name__)


class MemorySeedUnavailable(RuntimeError):
    """A matching team requires the memory-hit execution path."""


class ReplayCacheMissError(RuntimeError):
    """Raised when replay mode cannot find a call in the recorded cache."""


class _SynchronizedJSONLSink(JSONLSink):
    """Serialize appends when concurrent runs share a job cache file."""

    def write(self, **kwargs: Any) -> None:
        with _CACHE_WRITE_LOCK:
            super().write(**kwargs)


class _LiteLLMBackend:
    """Adapt LiteLLM's response object to the gateway response contract."""

    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        import litellm

        started = time.perf_counter()
        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=temperature,
            tools=tool_schema,
            num_retries=0,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        choice = response.choices[0]
        content = choice.message.content
        if not isinstance(content, str):
            raise TypeError("LiteLLM returned a non-text response; OASIS expects text output")

        usage = response.usage
        prompt_tokens = int(usage.prompt_tokens or 0)
        completion_tokens = int(usage.completion_tokens or 0)
        return {
            "content": content,
            "model": response.model or model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": int(usage.total_tokens or prompt_tokens + completion_tokens),
            },
            "cost_usd": float(litellm.completion_cost(completion_response=response)),
            "latency_ms": elapsed_ms,
        }


class _ReplayLLMBackend:
    """Serve responses from the recorded JSONL cache without network access."""

    def __init__(self, sink: JSONLSink) -> None:
        self._sink = sink

    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        prompt_sha = hash_request(model, messages, temperature, tool_schema)
        record = self._sink.lookup_full(prompt_sha)
        if record is None:
            raise ReplayCacheMissError(
                f"No cached response for prompt hash {prompt_sha}"
            )
        return dict(record["response"])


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
    monitor_scores: dict[str, float] = field(default_factory=dict)


class BenchmarkRunner:
    """Async execution harness for the 8-arm ablation matrix."""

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
        self.spend_ceiling_usd = float(os.environ.get("OASIS_SPEND_CEILING_USD", spend_ceiling_usd))
        self.cache_dir = Path(cache_dir or os.environ.get("OASIS_CACHE_DIR", "./artifacts/llm_calls"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fake_llm = fake_llm
        self.verifiers = dict(verifiers or {})

    def _backend_and_sink(
        self, run: RunRecord
    ) -> tuple[FakeLLM | _LiteLLMBackend | _ReplayLLMBackend, JSONLSink]:
        job_id = run.job_id
        cache_path = self.cache_dir / f"{job_id or 'runs'}.jsonl"
        if self.fake_llm is not None:
            return self.fake_llm, _SynchronizedJSONLSink(cache_path)
        if run.mode == "live":
            return _LiteLLMBackend(), _SynchronizedJSONLSink(cache_path)

        replay_output = self.cache_dir / "replay" / f"{job_id or 'runs'}.jsonl"
        return _ReplayLLMBackend(JSONLSink(cache_path)), _SynchronizedJSONLSink(replay_output)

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
    ) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
        """Configure team roles and pre-execution reductions for the chosen arm."""
        decision_log.require_run(run_id)
        decision_log.require_open()
        roles: list[dict[str, Any]] = []
        origin = "baseline"
        reductions: list[dict[str, Any]] = []

        if arm == "single_agent":
            roles = [{
                "role": "generalist",
                "template_id": "fast_cheap",
                "model": "gpt-4o-mini-2024-07-18",
                "temperature": 0.2,
                "est_tokens": 10000,
                "est_cost_usd": 0.02,
                "est_wall_seconds": 15.0,
                "est_calls": 4,
            }]
        elif arm == "captainagent":
            origin = "baseline"
            roles = [
                {"role": "lead", "template_id": "accurate_slow", "model": "gpt-4o-2024-11-20", "temperature": 0.2, "est_tokens": 15000, "est_cost_usd": 0.04, "est_wall_seconds": 20.0, "est_calls": 5},
            ]
        elif arm in ("tce_only", "tce_rbe", "full"):
            origin = "estimator"
            if estimate_result is None:
                estimate_result = estimate_complexity(task.statement, domain=task.domain, decision_log=decision_log)
            roles = roles_for_size(estimate_result.mvts)
        else:
            # vanilla_fixed, rbe_only, monitor_only (default size 3)
            origin = "baseline"
            for r in ["researcher", "analyst", "reviewer"]:
                roles.append({
                    "role": r,
                    "template_id": "fast_cheap",
                    "model": "gpt-4o-mini-2024-07-18",
                    "temperature": 0.2,
                    "est_tokens": 15000,
                    "est_wall_seconds": 20.0,
                    "est_calls": 4,
                })

        # Apply pre-execution reduction if arm includes RBE pre-execution
        if arm in ("rbe_only", "tce_rbe", "full"):
            reducer = TeamReducer(decision_log=decision_log)
            roles, reductions = reducer.reduce(roles, budget)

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
        use_memory: bool = False,
    ) -> RunRecord:
        """Execute one run. Memory lookup is opt-in for tce_rbe and required for full."""
        if arm not in _EXECUTABLE_ARMS and arm not in _UNAVAILABLE_ARMS:
            raise ValueError(f"Unsupported benchmark arm: {arm!r}")
        if arm in _UNAVAILABLE_ARMS:
            raise NotImplementedError(
                f"Cannot execute arm {arm!r}: {_UNAVAILABLE_ARMS[arm]}"
            )

        if use_memory and arm not in ("tce_rbe", "full"):
            raise ValueError("Memory lookup requires the tce_rbe or full arm")
        use_memory = use_memory or arm == "full"
        run_id = str(ulid.ULID()) if run_id is None else run_id
        if not run_id.strip():
            raise ValueError("Run ID must not be blank")
        with own_run(self.db, run_id) as control:
            existing = self.db.get_run(run_id)
            if existing is not None and existing.status == "cancelled":
                return existing
            if existing is not None and existing.status != "queued":
                raise ValueError(f"Run {run_id!r} cannot start from status {existing.status!r}")

            stored = self.db.get_task(task.task_id)
            if stored is None or (stored.statement, stored.domain) != (task.statement, task.domain):
                raise ValueError("Task does not match the stored task")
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
                status="running", started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            condition = ("task_id", "arm", "seed", "job_id", "framework", "mode", "oracle_k")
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
                if self._memory_setting(previous) != use_memory:
                    raise ValueError("Retry mismatch for use_memory")
                for key in condition:
                    if getattr(previous, key) != getattr(requested, key):
                        raise ValueError(f"Retry mismatch for {key}")
            run = requested
            manifest = run_manifest(run, use_memory=use_memory)
            run.manifest_json = manifest
            decision_log = DecisionLog(run_id, SQLiteDecisionSink(self.db, run_id))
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
                    check_dispatch=control.check_dispatch, on_admission=self._persist_admission,
                    run_id=run_id,
                )
                context = RunContext(
                    run=run, task=stored, control=control, budget_state=state,
                    decision_log=decision_log, scores=SQLiteScoreSink(self.db, run_id),
                    injections=SQLiteInjectionSink(self.db, run_id), memory=SQLiteMemoryStore(self.db, run_id),
                    gateway=gateway, backend_type=type(backend), adapter=self.get_adapter(run.framework),
                    use_memory=use_memory,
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
        adapter = context.adapter
        t0_orch = time.perf_counter()
        budget_state.start_clock(replay=context.backend_type is _ReplayLLMBackend)
        from oasis.rbe.admission import check_spend_ceiling, handle_halt

        status = "completed"
        status_detail: str | None = None
        observed_models: set[str] = set()
        gw = context.gateway
        try:
            control.check_dispatch()
            if check_spend_ceiling(
                self.db.get_cumulative_spend(), self.spend_ceiling_usd, decision_log=decision_log,
            ):
                status = "failed"
                status_detail = "global_spend_limit"
            else:
                sizing = self._estimate_team(context) if arm in ("tce_only", "tce_rbe", "full") else None
                roles, origin, _ = self.prepare_team_roles(
                    task, arm, run_budget, run_id=run_id, decision_log=decision_log, estimate_result=sizing,
                )
                control.check_dispatch()
                agents = self._prepare_team(context, roles, origin, sizing)
                await self._run_turns(context, gw, roles, agents, observed_models)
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
            if arm not in ("monitor_only", "full"):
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
        except MemorySeedUnavailable as exc:
            status = "failed"
            status_detail = str(exc)
        except ReplayCacheMissError as exc:
            status = "failed"
            status_detail = f"cache_miss_in_replay: {exc}"
        except Exception as exc:  # noqa: BLE001 — provider and adapter errors must finalize the run.
            status = "failed"
            status_detail = f"execution_error: {type(exc).__name__}"
            logger.error("Run %s failed during execution (%s)", run_id, type(exc).__name__)

        finally:
            try:
                adapter.teardown()
            except Exception as exc:  # noqa: BLE001 — teardown failures must not leave the run active.
                status = "failed"
                status_detail = f"adapter_teardown_error: {type(exc).__name__}"
                logger.error("Run %s adapter teardown failed (%s)", run_id, type(exc).__name__)

        # 6. Finalize Run Record
        t_orch_end = time.perf_counter()
        elapsed_ms = int((t_orch_end - t0_orch) * 1000)
        provider_latency_ms = sum(
            float(record.get("latency_ms", 0.0)) for record in gw.accounting_log
        )
        wall_ms = int(budget_state.wall_seconds * 1000)
        orch_ms = elapsed_ms
        if context.backend_type is _LiteLLMBackend:
            orch_ms = max(0, int(elapsed_ms - provider_latency_ms))

        observed_models.update(record["model"] for record in gw.accounting_log)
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
            decision_log.seal()
            committed = self.db.finalize_run(
                run_id=run_id,
                totals={
                    "tokens": tot_tokens,
                    "cost_usd": tot_cost,
                    "calls": tot_calls,
                    "supervision_tokens": budget_state.supervision_tokens,
                    "supervision_cost_usd": budget_state.supervision_cost_usd,
                },
                compliant_all=compliant_all,
                quality_composite=None,
                status=status,
                status_detail=status_detail,
                wall_ms=wall_ms,
                orchestration_ms=orch_ms,
                observed_models=observed_models,
            )

        if committed:
            broadcast_run_event(run_id, "run_completed", {"run_id": run_id, "status": status, "compliant": compliant_all})
        final_run = self.db.get_run(run_id)
        assert final_run is not None
        return final_run

    def _persist_admission(self, admission: dict[str, Any]) -> None:
        event = BudgetEventRecord.model_validate(admission)
        self.db.insert_budget_event(event)
        broadcast_run_event(event.run_id, "budget_event", event.model_dump(mode="json"))

    @staticmethod
    def _memory_setting(run: RunRecord) -> bool:
        manifest = json.loads(run.manifest_json) if isinstance(run.manifest_json, str) else run.manifest_json
        return bool(manifest.get("use_memory", run.arm == "full"))

    def _estimate_team(self, context: RunContext) -> Estimate:
        task = context.task
        if not context.use_memory:
            return estimate_complexity(task.statement, domain=task.domain, decision_log=context.decision_log)

        config = load_complexity_config()
        encoder = MiniLMEmbedder(config.sbert_model)
        memory = ConfigMemory(load_cm_config(), context.memory, encoder, context.decision_log)
        retrieval = memory.retrieve(
            task.statement, domain=task.domain, exclude_task_ids={task.task_id},
            exclude_run_ids={context.run.run_id},
        )
        if retrieval.seed is not None:
            raise MemorySeedUnavailable("Memory hit requires stored-team execution")
        context.control.check_dispatch()
        return estimate_complexity(
            task.statement, domain=task.domain, config=config, embedder=encoder, decision_log=context.decision_log,
        )

    def _prepare_team(
        self, context: RunContext, roles: list[dict[str, Any]], origin: str, sizing: Estimate | None,
    ) -> dict[str, str]:
        run_id = context.run.run_id
        arm = context.run.arm
        team_cfg = TeamConfigRecord(
            run_id=run_id,
            team_size=len(roles),
            origin=origin,
            topology="hub_and_spoke",
            roles_json=roles,
            mvts_proposed=sizing.mvts if sizing else None,
            subscores_json=sizing.model_dump(mode="json") if sizing else None,
        )
        self.db.insert_team_config(team_cfg)

        agent_instances: dict[str, str] = {}
        for r in roles:
            ag_id = str(ulid.ULID())
            agent_instances[r["role"]] = ag_id
            self.db.insert_agent_instance(
                AgentInstanceRecord(
                    agent_id=ag_id,
                    run_id=run_id,
                    role=r["role"],
                    role_slot=r["role"],
                    template_id=r.get("template_id", "fast_cheap"),
                    model=r.get("model", "gpt-4o-mini-2024-07-18"),
                    temperature=r.get("temperature", 0.2),
                    active_from_step=1,
                )
            )

        broadcast_run_event(run_id, "run_started", {"run_id": run_id, "arm": arm, "team_size": len(roles)})

        return agent_instances

    async def _run_turns(
        self, context: RunContext, gw: Gateway, roles: list[dict[str, Any]],
        agent_instances: dict[str, str], observed_models: set[str],
    ) -> None:
        control = context.control
        run_id = context.run.run_id
        adapter = context.adapter
        prior_outputs: list[tuple[str, str]] = []
        step = 0
        task_prompt = context.task.statement
        monitor = None
        if context.run.arm in ("monitor_only", "full"):
            verifier = self.verifiers.get(context.task.verifier_type or "")
            monitor = OutputMonitor(context, verifier)

        def complete_turn(role_name: str, subtask: str | None = None) -> dict[str, Any]:
            control.check_dispatch()
            current_ag_id = agent_instances.get(role_name)
            if current_ag_id is None:
                raise RuntimeError(f"Adapter emitted unknown agent role {role_name!r}")

            role_config = next(
                (role for role in roles if role.get("role") == role_name),
                {},
            )
            system_prompt = role_config.get(
                "system_prompt",
                f"You are the {role_name} agent. Work on the task and use prior agent output where helpful.",
            )
            context = "\n\n".join(
                f"{name}: {content}" for name, content in prior_outputs
            )
            user_content = f"Task:\n{task_prompt}"
            if subtask:
                user_content += f"\n\nCurrent subtask:\n{subtask}"
            if context:
                user_content += f"\n\nPrior agent outputs:\n{context}"
            call_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]
            model = role_config.get(
                "model",
                os.environ.get("OASIS_MODEL_DEFAULT", "gpt-4o-mini-2024-07-18"),
            )
            temperature = float(role_config.get("temperature", 0.2))

            response = gw.call(
                model=model, messages=call_messages, temperature=temperature, agent_id=current_ag_id
            )
            observed_models.add(response.get("model") or model)
            return {
                "agent_id": current_ag_id,
                "role_slot": role_name,
                "role_context": system_prompt,
                "call_id": response["_accounting"]["call_id"],
                "content": response.get("content", ""),
                "accounting": response["_accounting"],
                "prompt_sha": response["_prompt_sha"],
            }

        runnable = adapter.build({
            "roles": roles, "topology": "hub_and_spoke", "complete_turn": complete_turn,
        })
        events = adapter.run(runnable, task_prompt)
        try:
            while not control.cancelled.is_set():
                event = await asyncio.to_thread(next, events, None)
                if event is None:
                    break
                role_name = event["agent"]
                if role_name == "supervisor":
                    continue
                current_ag_id = event["agent_id"]
                if agent_instances.get(role_name) != current_ag_id:
                    raise RuntimeError(f"Unexpected agent for role {role_name!r}")
                step += 1
                content = event["content"]
                accounting = event["accounting"]
                if accounting["purpose"] != "productive" or accounting["call_id"] != event["call_id"]:
                    raise RuntimeError("Expected a productive call for the yielded output")
                content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
                prompt_sha = event["prompt_sha"]
                out_id = str(ulid.ULID())

                output_rec = AgentOutputRecord(
                    output_id=out_id,
                    run_id=run_id,
                    agent_id=current_ag_id,
                    step=step,
                    content=content,
                    content_sha=content_sha,
                    prompt_sha=prompt_sha,
                    call_id=event["call_id"],
                    tokens_in=accounting["tokens_in"],
                    tokens_out=accounting["tokens_out"],
                    cost_usd=accounting["cost_usd"],
                    latency_ms=round(accounting["latency_ms"]),
                )
                self.db.insert_agent_output(output_rec)
                if monitor is not None:
                    await monitor.observe(output_rec, event["role_context"])
                prior_outputs.append((role_name, content))

        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()

    async def run_matrix(
        self,
        tasks: Sequence[TaskRecord],
        arms: Sequence[str] = DEFAULT_MATRIX_ARMS,
        seeds: Sequence[int] = (1,),
        job_id: str | None = None,
        concurrency: int | None = None,
        budget: Budget | None = None,
        tranche_size: int = 10,
    ) -> list[RunRecord]:
        """Execute the matrix across tasks, arms, and seeds with bounded concurrency."""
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

        unknown = [arm for arm in arms if arm not in _EXECUTABLE_ARMS and arm not in _UNAVAILABLE_ARMS]
        if unknown:
            raise ValueError(f"Unsupported benchmark arm(s): {unknown}")
        unavailable = [arm for arm in arms if arm in _UNAVAILABLE_ARMS]
        if unavailable:
            arm = unavailable[0]
            raise NotImplementedError(
                f"Cannot execute matrix arm {arm!r}: {_UNAVAILABLE_ARMS[arm]}"
            )

        limit = concurrency if concurrency is not None else self.concurrency
        semaphore = asyncio.Semaphore(limit)
        all_results: list[RunRecord] = []

        replay_session_id = str(ulid.ULID()) if self.mode == "replay" else None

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
                            framework="langgraph",
                            mode=self.mode,
                            replay_session_id=replay_session_id,
                            budget_json=(budget or load_budget_profile("moderate")).model_dump(),
                            status="failed",
                            status_detail=f"execution_error: {type(exc).__name__}",
                            ended_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        )
                        existing.manifest_json = run_manifest(existing)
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
            if self.db.get_cumulative_spend() >= self.spend_ceiling_usd:
                break

            tranche = grid[i : i + tranche_size]
            tasks_coros = [worker(t, a, s) for t, a, s in tranche]
            tranche_results = await asyncio.gather(*tasks_coros)
            all_results.extend(tranche_results)

        return all_results
