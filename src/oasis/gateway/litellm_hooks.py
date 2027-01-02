"""Pre-call hook does admission (RBE); post-call hook does cost/token accounting.

The pre-call hook is invoked before every outbound model call, projects
the call's cost against remaining budget, and returns an admission verdict
from the RBE (allow / downgrade / truncate / halt).  No call may bypass
this check (FR-7).

The post-call hook records token counts and cost, tagged with
purpose=supervision where applicable (FR-9, ADR-006).

The Gateway invokes both hooks directly around the configured backend.

Structural guarantee
--------------------
The :class:`Gateway` class enforces that **every** call flows through
the pre→execute→post sequence.  There is no public path to execute a
call without the pre-call hook running first and the post-call hook
running after.  This is the seam that FR-7's "no call may bypass the
check" requirement hangs on.

The runner supplies an RBE budget state. The corresponding admission
controller owns the verdict record and must share the Gateway's log.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable
from datetime import date
from typing import Any, Literal

from oasis.db.spend import SpendLedger
from oasis.gateway._hash import hash_request
from oasis.gateway.fake_llm import FakeLLM, FakeLLMCallError
from oasis.gateway.jsonl_sink import JSONLSink, sanitize_exception
from oasis.gateway.live import LiveBackend
from oasis.rbe.admission import AdmissionController, handle_halt
from oasis.rbe.budget import BudgetState
from oasis.xai.decision_log import DecisionLog

# ------------------------------------------------------------------
# Admission verdict (matches rbe/admission.py enum values)
# ------------------------------------------------------------------

VERDICT_ALLOW = "allow"
VERDICT_DOWNGRADE = "downgrade"
VERDICT_TRUNCATE = "truncate"
VERDICT_HALT = "halt"

_VALID_VERDICTS = frozenset({VERDICT_ALLOW, VERDICT_DOWNGRADE, VERDICT_TRUNCATE, VERDICT_HALT})


class Verdict(dict[str, Any]):
    """Admission verdict returned by pre_call_hook.

    Behaves both as a dictionary (e.g. ``verdict["verdict"]``) and as a string
    (e.g. ``verdict == "allow"``), with a ``.verdict`` attribute for convenience.
    """

    def __init__(self, verdict: str = VERDICT_ALLOW, **extra: Any) -> None:
        super().__init__(verdict=verdict, **extra)

    @property
    def verdict(self) -> str:
        return str(self.get("verdict", VERDICT_ALLOW))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.get("verdict") == other
        return super().__eq__(other)

    def __str__(self) -> str:
        return str(self.get("verdict", VERDICT_ALLOW))

    def __repr__(self) -> str:
        return f"Verdict({super().__repr__()})"


# ------------------------------------------------------------------
# Model pinning validation (NFR-5)
# ------------------------------------------------------------------


class UnpinnedModelError(ValueError):
    """Raised when an unpinned model identifier or alias is used (NFR-5)."""


def is_pinned_model(model: str) -> bool:
    """Return True if model is a pinned version string, False if unpinned alias (NFR-5)."""
    if not model or not isinstance(model, str) or not model.strip():
        return False
    if "latest" in model.lower():
        return False
    date_match = re.fullmatch(
        r"(?:[a-zA-Z0-9_.-]+/)?[a-zA-Z0-9][a-zA-Z0-9_.-]*-(\d{4}-\d{2}-\d{2}|\d{8})",
        model,
    )
    if date_match is not None:
        try:
            date.fromisoformat(date_match.group(1))
        except ValueError:
            return False
        return True
    # Provider-pinned numbered releases (e.g. gemini/gemini-2.0-flash-001)
    if re.fullmatch(
        r"gemini/[a-zA-Z0-9][a-zA-Z0-9_.-]*-\d{3}",
        model,
    ):
        return True
    # Gemini dated preview tags (e.g. gemini/gemini-2.5-flash-preview-09-2025 or -preview-05-20)
    preview_my = re.fullmatch(
        r"gemini/[a-zA-Z0-9][a-zA-Z0-9_.-]*-preview-(\d{2})-(\d{4})",
        model,
    )
    if preview_my is not None:
        month = int(preview_my.group(1))
        return 1 <= month <= 12
    preview_md = re.fullmatch(
        r"gemini/[a-zA-Z0-9][a-zA-Z0-9_.-]*-preview-(\d{2})-(\d{2})",
        model,
    )
    if preview_md is not None:
        try:
            date(2024, int(preview_md.group(1)), int(preview_md.group(2)))
        except ValueError:
            return False
        return True
    # Google AI Studio GA endpoints use explicit major.minor IDs rather than dated
    # snapshots (dated suffixes return HTTP 404); aliases such as '-latest' remain rejected.
    return (
        re.fullmatch(
            r"gemini/gemini-\d+\.\d+-(?:flash|flash-lite|pro)",
            model,
        )
        is not None
    )


def validate_model_pinning(model: str) -> None:
    """Validate that model is pinned to an explicit version (NFR-5).

    Raises
    ------
    UnpinnedModelError
        If the identifier lacks a valid dated version.
    """
    if not is_pinned_model(model):
        raise UnpinnedModelError(
            f"Model identifier {model!r} is unpinned. "
            f"NFR-5 prohibits aliases such as 'latest'; an explicit pinned version is required."
        )


# ------------------------------------------------------------------
# Global in-memory call counter
# ------------------------------------------------------------------

_CALL_COUNTER: int = 0


def get_call_count() -> int:
    """Return the global in-memory call count across all pre_call_hook invocations."""
    return _CALL_COUNTER


def reset_call_counter() -> None:
    """Reset the global in-memory call counter (useful in tests)."""
    global _CALL_COUNTER
    _CALL_COUNTER = 0


# ------------------------------------------------------------------
# Standalone hook functions
# ------------------------------------------------------------------

def _controller(
    state: BudgetState | None,
    controller: AdmissionController | None,
    log: DecisionLog | None,
) -> AdmissionController:
    if controller is None:
        if not isinstance(state, BudgetState) or log is None:
            raise ValueError("Admission requires a BudgetState and decision log")
        return AdmissionController(state, decision_log=log)
    if type(controller) is not AdmissionController:
        raise TypeError("Budget admission requires an RBE AdmissionController")
    if log is not None and controller.decision_log is not log:
        raise ValueError("Budget admission must share the same decision log")
    if state is not None and controller.budget_state is not state:
        raise ValueError("Budget admission must share the same budget state")
    if not isinstance(controller.budget_state, BudgetState):
        raise TypeError("Budget admission requires a BudgetState")
    return controller


def _seed_control(llm: Any, seed: int | None) -> dict[str, Any]:
    """Report honestly whether the active backend can honor a provider seed."""
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 0x7FFFFFFF):
        raise ValueError("Provider seed must be an integer in [0, 2^31 - 1]")
    if isinstance(llm, LiveBackend):
        if llm.live_settings.provider == "gemini":
            return {
                "requested": seed,
                "supported": False,
                "applied": False,
                "reason": "provider_unsupported",
            }
        return {
            "requested": seed,
            "supported": True,
            "applied": seed is not None,
            "reason": "provider_best_effort" if seed is not None else "not_requested",
        }
    if isinstance(llm, FakeLLM):
        return {
            "requested": seed,
            "supported": False,
            "applied": False,
            "reason": "prompt_hash_stub",
        }
    return {
        "requested": seed,
        "supported": False,
        "applied": False,
        "reason": "backend_unsupported",
    }


def pre_call_hook(
    request: dict[str, Any] | None = None,
    run_budget_state: BudgetState | None = None,
    *,
    call_data: dict[str, Any] | None = None,
    admission_fn: Callable[[dict[str, Any]], Any] | None = None,
    admission_controller: AdmissionController | None = None,
    decision_log: DecisionLog | None = None,
    reserve: Callable[[dict[str, Any], float], str | None] | None = None,
) -> Verdict:
    """Validate the request and admit it through the run's RBE controller."""
    req = request if request is not None else (call_data or {})
    validate_model_pinning(req.get("model", ""))
    if admission_fn is not None:
        raise ValueError("Custom admission callbacks are prohibited")
    controller = _controller(run_budget_state, admission_controller, decision_log)
    controller.decision_log.require_open()
    controller.decision_log.require_run(req.get("run_id"))
    if not req.get("call_id"):
        req["call_id"] = str(uuid.uuid4())
    result = controller.check(req, reserve=reserve)
    event = controller.events[-1]
    global _CALL_COUNTER
    _CALL_COUNTER += 1
    return Verdict(result.value, model_after=event["model_after"])


def post_call_hook(
    request: dict[str, Any] | None = None,
    response: dict[str, Any] | None = None,
    sink: JSONLSink | None = None,
    run_budget_state: Any = None,
    *,
    call_data: dict[str, Any] | None = None,
    response_data: dict[str, Any] | None = None,
    prompt_sha: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Post-call hook — does cost/token accounting and writes to JSONLSink.

    Pulls tokens_in, tokens_out, cost_usd, latency_ms off the response
    (from FakeLLM's shape) and writes the record to jsonl_sink if provided.

    Parameters
    ----------
    request:
        The original call kwargs (model, messages, …).
    response:
        The LLM response including ``usage``, ``cost_usd``, ``latency_ms``.
    sink:
        Optional :class:`~oasis.gateway.jsonl_sink.JSONLSink` to record raw call.
    run_budget_state:
        Optional live budget state to update consumption.
    call_data:
        Alias for request for backwards compatibility.
    response_data:
        Alias for response for backwards compatibility.
    prompt_sha:
        Pre-computed SHA-256 hash. If None, computed from request.

    Returns
    -------
    dict with ``tokens_in``, ``tokens_out``, ``cost_usd``, ``latency_ms``,
    ``model``, ``purpose``, ``prompt_sha``.
    """
    req = request if request is not None else (call_data or {})
    resp = response if response is not None else (response_data or {})

    usage = resp.get("usage", {})
    tokens_in = usage.get("prompt_tokens", 0)
    tokens_out = usage.get("completion_tokens", 0)
    cost_usd = resp.get("cost_usd", 0.0)
    latency_ms = resp.get("latency_ms", 0.0)
    model = req.get("model", "")
    purpose = req.get("purpose", "productive")

    if prompt_sha is None:
        prompt_sha = hash_request(
            model=model,
            messages=req.get("messages", []),
            temperature=req.get("temperature", 0.0),
            tool_schema=req.get("tool_schema"),
        )

    accounting = {
        "prompt_sha": prompt_sha,
        "call_id": req.get("call_id"),
        "operation": req.get("operation"),
        "trigger_id": req.get("trigger_id"),
        "retry_of_call_id": req.get("retry_of_call_id"),
        "model": model,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
        "purpose": purpose,
    }
    if req.get("seed_control") is not None:
        accounting["seed_control"] = req["seed_control"]

    # Update budget state if provided
    budget_state = run_budget_state if run_budget_state is not None else req.get("budget_state")
    if budget_state is not None:
        if hasattr(budget_state, "record"):
            total_tokens = tokens_in + tokens_out
            wall_sec = latency_ms / 1000.0 if latency_ms else 0.0
            try:
                budget_state.record(
                    tokens=total_tokens,
                    cost_usd=cost_usd,
                    wall_seconds=wall_sec,
                    calls=1,
                    purpose=purpose,
                )
            except TypeError:
                budget_state.record(
                    tokens=total_tokens,
                    cost_usd=cost_usd,
                    wall_seconds=wall_sec,
                    calls=1,
                )
        elif hasattr(budget_state, "record_call"):
            budget_state.record_call(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                purpose=purpose,
            )
        elif hasattr(budget_state, "update"):
            budget_state.update(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                purpose=purpose,
            )

    # Write to JSONL sink if provided
    target_sink = sink if sink is not None else (req.get("sink") or kwargs.get("sink"))
    if target_sink is not None:
        run_id = req.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Writing a call requires a non-blank run ID")
        target_sink.write(
            prompt_sha=prompt_sha,
            model=model,
            messages=req.get("messages", []),
            temperature=req.get("temperature", 0.0),
            tool_schema=req.get("tool_schema"),
            response=resp,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            call_id=req.get("call_id"),
            operation=req.get("operation"),
            trigger_id=req.get("trigger_id"),
            retry_of_call_id=req.get("retry_of_call_id"),
            run_id=run_id,
            agent_id=req.get("agent_id", ""),
            purpose=purpose,
            seed_control=req.get("seed_control"),
        )

    return accounting


# ------------------------------------------------------------------
# Gateway — the structural enforcement point
# ------------------------------------------------------------------

class Gateway:
    """LLM call gateway — enforces pre→execute→post on every call.

    This class is the single point through which **all** model traffic
    flows.  It owns:

    - A call counter (incremented exactly once per pre-call hook).
    - A JSONL sink for raw request/response logging (FR-30).
    - Admission checks and the run's shared decision log.

    Parameters
    ----------
    sink:
        A :class:`~oasis.gateway.jsonl_sink.JSONLSink` for recording
        raw call data.
    llm:
        The callable used to execute model calls.  In tests this is
        :class:`~oasis.gateway.fake_llm.FakeLLM`; in production it
        would be the LiteLLM completion function.
    budget_state:
        The shared run budget. An existing RBE controller can supply it instead.
    """

    def __init__(
        self,
        sink: JSONLSink,
        llm: FakeLLM | Any = None,
        *,
        decision_log: DecisionLog,
        admission_fn: Callable[[dict[str, Any]], Any] | None = None,
        admission_controller: AdmissionController | None = None,
        run_id: str | None = None,
        agent_id: str = "",
        purpose: str = "productive",
        budget_state: BudgetState | None = None,
        return_on_halt: bool = False,
        check_dispatch: Callable[[], None] | None = None,
        on_admission: Callable[[dict[str, Any]], None] | None = None,
        spend: SpendLedger | None = None,
    ) -> None:
        self._sink = sink
        self._llm = llm
        self._decision_log = decision_log
        if admission_fn is not None:
            raise ValueError("Custom admission callbacks are prohibited")
        self._run_id = decision_log.require_run(run_id)
        self._agent_id = agent_id
        self._purpose = purpose
        self._return_on_halt = return_on_halt
        self._check_dispatch = check_dispatch
        self._on_admission = on_admission
        self._spend = spend
        if isinstance(llm, LiveBackend) and (spend is None or llm.spend is not spend):
            raise ValueError("Live backend requires the Gateway spend ledger")
        self._admission_controller = _controller(budget_state, admission_controller, decision_log)
        self._budget_state = self._admission_controller.budget_state
        self._failed_calls: set[str] = set()
        self._pending_call: str | None = None

        # Admissions include refusals. Dispatched failures consume an attempt on the durable path.
        self._call_count: int = 0

        # Records every call's accounting for inspection/reconciliation.
        self._accounting_log: list[dict[str, Any]] = []

    @property
    def decision_log(self) -> DecisionLog:
        """Return the run-level decision log injected into this gateway."""
        return self._decision_log

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def call_count(self) -> int:
        """Total number of calls that have passed through pre_call_hook.

        This is the number the FR-7 invariant test compares against the
        budget-event log count.
        """
        return self._call_count

    @property
    def accounting_log(self) -> list[dict[str, Any]]:
        """Chronological list of per-call accounting records."""
        return [record.copy() for record in self._accounting_log]

    @property
    def admission_controller(self) -> AdmissionController:
        """The active admission controller."""
        return self._admission_controller

    # ------------------------------------------------------------------
    # The three seams (pre / execute / post)
    # ------------------------------------------------------------------

    def pre_call_hook(self, request: dict[str, Any]) -> Verdict:
        """Pre-call hook invoked before every outbound call.

        Enforces NFR-5 model pinning before incrementing call counter.
        """
        verdict = pre_call_hook(
            request, admission_controller=self._admission_controller, decision_log=self._decision_log,
            reserve=self._reserve if self._spend is not None else None,
        )
        self._call_count += 1
        if self._on_admission is not None:
            self._on_admission(self._admission_controller.events[-1].copy())
        return verdict

    def _reserve(self, request: dict[str, Any], cost: float) -> str | None:
        assert self._spend is not None
        if isinstance(self._llm, FakeLLM):
            quote = self._llm.quoted_cost(request)
            if quote < 0 or not math.isfinite(quote):
                raise ValueError("Invalid scripted charge")
            cost = max(cost, quote)
        refusal = self._spend.reserve(request, cost, self._budget_state.budget.max_cost_usd)
        if refusal is None:
            request["_reserved"] = True
        return refusal

    def _execute(
        self,
        call_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute the model call via the configured LLM backend.

        Parameters
        ----------
        call_data:
            Must contain ``model`` and ``messages``.

        Returns
        -------
        The LLM response dict (FakeLLM shape: content, model, usage,
        cost_usd, latency_ms).
        """
        if self._llm is None:
            raise RuntimeError("No LLM backend configured on this Gateway")

        if isinstance(self._llm, LiveBackend):
            return self._llm.complete(request=call_data)
        return self._llm.complete(
            model=call_data["model"],
            messages=call_data["messages"],
            temperature=call_data.get("temperature", 0.0),
            tool_schema=call_data.get("tool_schema"),
        )

    def post_call_hook(
        self,
        request: dict[str, Any],
        response: dict[str, Any],
        *,
        prompt_sha: str | None = None,
    ) -> dict[str, Any]:
        """Post-call hook invoked after every completed call.

        Extracts accounting fields, writes to JSONLSink, and records into
        the gateway's accounting log.
        """
        run_id = self._decision_log.require_run(request.get("run_id"))
        if "budget_state" in request and request["budget_state"] is not self._budget_state:
            raise ValueError("Accounting must share the same budget state")
        if self._pending_call is None or request.get("call_id") != self._pending_call:
            raise ValueError("Accounting requires a dispatched call awaiting settlement")
        self._pending_call = None
        accounting = post_call_hook(
            request={**request, "run_id": run_id},
            response=response,
            sink=self._sink,
            run_budget_state=self._budget_state,
            prompt_sha=prompt_sha,
        )
        self._accounting_log.append(accounting)
        return accounting

    # Public API — the ONLY way to make a call
    # ------------------------------------------------------------------

    def call_supervision(
        self,
        operation: Literal["planning", "judge", "handoff", "final_judge"],
        *,
        model: str,
        messages: list[dict[str, Any]],
        trigger_id: str,
        agent_id: str | None = None,
        retry_of_call_id: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Use the productive call budget and link the request to its source."""
        if not trigger_id.strip():
            raise ValueError("Supervision requires a triggering operation ID")
        return self.call(
            model=model, messages=messages, purpose="supervision", operation=operation,
            trigger_id=trigger_id, agent_id=agent_id, retry_of_call_id=retry_of_call_id, seed=seed,
        )

    def call(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
        purpose: str | None = None,
        run_id: str | None = None,
        agent_id: str | None = None,
        return_on_halt: bool | None = None,
        outputs_so_far: list[Any] | None = None,
        retry_of_call_id: str | None = None,
        operation: Literal["planning", "judge", "handoff", "final_judge"] | None = None,
        trigger_id: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Execute a model call through the full pre→execute→post pipeline.

        This is the **only** public entry-point for making LLM calls.
        It guarantees:

        1. Pre-call hook (admission check + call counter increment)
           runs first.
        2. If the verdict is ``halt``, either terminates with status
           ``halted_budget`` returning best output (FR-8) or raises
           ``GatewayHaltError`` (if return_on_halt is False).
        3. The model call executes (with model downgrade or context
           truncation applied if verdict is downgrade/truncate).
        4. Post-call hook (accounting + JSONL write) runs after.

        Parameters
        ----------
        model:
            Exact pinned model identifier (NFR-5).
        messages:
            Full message list.
        temperature:
            Call temperature (default 0.0).
        tool_schema:
            Optional tool/function schemas.
        purpose:
            ``"productive"`` (default) or ``"supervision"`` (FR-9).
        run_id:
            Optional identity check against the gateway’s run log.
        agent_id:
            Override the gateway's default agent_id for this call.
        return_on_halt:
            If True, return status dict with best output on halt instead of
            raising GatewayHaltError (FR-8).
        outputs_so_far:
            Optional list of prior outputs produced so far in the run.

        Returns
        -------
        dict
            The full LLM response, augmented with ``_verdict`` and
            ``_prompt_sha`` metadata keys; or a halted_budget record on halt.

        Raises
        ------
        GatewayHaltError
            If the admission verdict is ``halt`` and return_on_halt is False.
        """
        self._decision_log.require_run(run_id)
        if self._decision_log.sealed:
            raise RuntimeError(
                f"Cannot execute Gateway.call: DecisionLog for run "
                f"{self._run_id!r} is already sealed."
            )

        call_id = str(uuid.uuid4())
        try:
            validate_model_pinning(model)
        except UnpinnedModelError:
            self._decision_log.record(
                component="RBE",
                decision="reject_unpinned_model",
                inputs={"model": model, "run_id": self._run_id, "call_id": call_id},
                justification=(
                    f"Outbound call rejected under NFR-5: model identifier {model!r} "
                    "requires an explicit dated version."
                ),
            )
            raise

        call_purpose = self._purpose if purpose is None else purpose
        if call_purpose not in ("productive", "supervision"):
            raise ValueError(
                f"Invalid purpose {call_purpose!r}; must be 'productive' or 'supervision'"
            )

        if operation is not None and (
            call_purpose != "supervision" or operation not in ("planning", "judge", "handoff", "final_judge")
        ):
            raise ValueError("A supervision operation requires purpose=supervision")
        if retry_of_call_id is not None and retry_of_call_id not in self._failed_calls:
            raise ValueError("Retry must reference a failed call from this Gateway")
        seed_control = _seed_control(self._llm, seed)
        call_data: dict[str, Any] = {
            "model": model,
            "call_id": call_id,
            "retry_of_call_id": retry_of_call_id,
            "operation": operation,
            "trigger_id": trigger_id,
            "messages": list(messages),
            "temperature": temperature,
            "tool_schema": tool_schema,
            "purpose": call_purpose,
            "run_id": run_id or self._run_id,
            "agent_id": agent_id or self._agent_id,
            "seed": seed,
            "seed_control": seed_control,
        }

        if isinstance(self._llm, LiveBackend):
            self._llm.live_settings.project(call_data)
        with self._budget_state.dispatch_lock:
            # Recheck the actual request under the same lock that protects settlement.
            if operation == "handoff" and purpose == "supervision" and trigger_id:
                self._budget_state.release_handoff(trigger_id)
            return self._admit_and_dispatch(call_data, return_on_halt, outputs_so_far)

    def _admit_and_dispatch(
        self, call_data: dict[str, Any], return_on_halt: bool | None, outputs_so_far: list[Any] | None,
    ) -> dict[str, Any]:
        self._decision_log.require_open()
        call_id = call_data["call_id"]
        try:
            verdict = self.pre_call_hook(call_data)
        except BaseException:
            if self._spend and call_data.get("_reserved"):
                self._spend.resolve(call_id, "cancelled")
            raise

        verdict_str = verdict.verdict

        if verdict_str == VERDICT_HALT:
            should_return = (
                return_on_halt if return_on_halt is not None else self._return_on_halt
            )
            if should_return or outputs_so_far is not None:
                last_event = self._admission_controller.events[-1]
                return handle_halt(
                    outputs=outputs_so_far or [],
                    run_id=self._run_id,
                    budget_event=last_event,
                    decision_log=self._decision_log,
                )
            raise GatewayHaltError(
                "Budget exhausted — admission verdict is halt (FR-8)",
                call_data=call_data,
            )

        # Handle DOWNGRADE (swap model) and TRUNCATE (trim messages)
        if verdict_str == VERDICT_DOWNGRADE:
            call_data["model"] = verdict["model_after"]
            validate_model_pinning(call_data["model"])
        elif verdict_str == VERDICT_TRUNCATE:
            msgs = call_data.get("messages", [])
            if len(msgs) > 1:
                truncated_msgs = []
                if msgs[0].get("role") == "system":
                    truncated_msgs.append(msgs[0])
                truncated_msgs.append(msgs[-1])
                call_data["messages"] = truncated_msgs

        # ---- EXECUTE ----
        try:
            prompt_sha = hash_request(
                call_data["model"], call_data["messages"],
                call_data.get("temperature", 0.0), call_data.get("tool_schema"),
            )
            if self._check_dispatch is not None:
                self._check_dispatch()
        except BaseException:
            if self._spend:
                self._spend.resolve(call_id, "cancelled")
            raise
        try:
            response = self._execute(call_data)
        except BaseException as exc:
            if self._spend:
                self._spend.resolve(call_id, "released" if isinstance(exc, FakeLLMCallError) else "uncertain")
                self._budget_state.record(calls=1, purpose=call_data["purpose"])
            self._failed_calls.add(call_id)
            self._decision_log.record(
                "RBE", "call_failed",
                {
                    "call_id": call_id,
                    "error_type": type(exc).__name__,
                    "error_detail": sanitize_exception(exc),
                    "model": call_data["model"],
                    "seed_control": call_data.get("seed_control"),
                },
                f"The backend raised {type(exc).__name__} before returning usage.",
            )
            raise

        # Commit the charge before a cache or output write can fail.
        if self._spend:
            try:
                self._spend.resolve(call_id, "settled", response["cost_usd"])
            except (KeyError, ValueError, TypeError, OverflowError):
                self._spend.resolve(call_id, "uncertain")
                self._budget_state.record(calls=1, purpose=call_data["purpose"])
                raise
        # ---- POST-CALL HOOK ----
        self._pending_call = call_id
        accounting = self.post_call_hook(call_data, response, prompt_sha=prompt_sha)

        # Augment the response with metadata for callers.
        response["_verdict"] = verdict_str
        response["_prompt_sha"] = prompt_sha
        response["_accounting"] = accounting

        return response


class GatewayHaltError(Exception):
    """Raised when the admission verdict is ``halt`` (FR-8).

    The run should terminate with status ``halted_budget`` and return
    the best output produced so far rather than propagating this error.
    """

    def __init__(self, message: str, *, call_data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.call_data = call_data or {}


__all__ = [
    "VERDICT_ALLOW",
    "VERDICT_DOWNGRADE",
    "VERDICT_HALT",
    "VERDICT_TRUNCATE",
    "Gateway",
    "GatewayHaltError",
    "UnpinnedModelError",
    "Verdict",
    "get_call_count",
    "is_pinned_model",
    "post_call_hook",
    "pre_call_hook",
    "reset_call_counter",
    "validate_model_pinning",
]
