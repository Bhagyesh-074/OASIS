"""Replacement Engine orchestrating selection, RBE negotiation, swap, and caps (FR-16..FR-20)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from oasis.replacement.config import ReplacementConfig, validate_templates_exist
from oasis.replacement.events import ReplacementEvent, ReplacementEventSink
from oasis.replacement.handoff import HandoffBuilder, default_handoff_estimator
from oasis.replacement.selector import candidate_key, select_template
from oasis.replacement.templates import TemplateLibrary
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.xai.decision_log import DecisionLog


@runtime_checkable
class AdapterCapabilitiesLike(Protocol):
    """Structural contract matching ``oasis.adapters.base.AdapterCapabilities``."""

    @property
    def mid_run_swap(self) -> bool: ...

    @property
    def boundary_swap(self) -> bool: ...


@runtime_checkable
class SwapAdapter(Protocol):
    """Structural contract matching ``AdapterBase.capabilities`` and ``AdapterBase.swap``."""

    def capabilities(self) -> AdapterCapabilitiesLike:
        """Declare swap capabilities supported by the adapter."""
        ...  # pragma: no cover

    def swap(
        self,
        runnable: Any,
        out_agent: str,
        in_agent: str,
        handoff: dict[str, Any] | None = None,
    ) -> bool:
        """Execute immediate swap or queue boundary swap, returning False if unsupported."""
        ...  # pragma: no cover


@runtime_checkable
class HandoffBudgetNegotiator(Protocol):
    """Structural contract matching ``AdmissionController.request_handoff_budget``."""

    def request_handoff_budget(
        self,
        estimated_tokens: int,
        estimated_cost_usd: float,
        *,
        event_id: str | None = None,
    ) -> bool:
        """Reserve tokens and cost for a context handoff before executing a swap."""
        ...  # pragma: no cover

    def release_handoff(self, event_id: str | None) -> None:
        """Return any unused reservation after the swap attempt."""
        ...  # pragma: no cover


@dataclass(frozen=True)
class _PendingBoundarySwap:
    role_slot: str
    out_agent_id: str
    in_agent_id: str
    event_id: str
    window_size: int
    template_id: str


@dataclass
class _PostSwapTracker:
    event_id: str
    window_size: int
    scores: list[float] = field(default_factory=list)


class ReplacementEngine:
    """Supervises template selection, budget negotiation, adapter swap, and caps.

    Owns FR-16, FR-17, FR-18, FR-19 (routing side), FR-20, and H4 pre/post quality
    window linkage without importing framework adapters or RBE directly (NFR-7).

    Note on interference accounting (ADR-007)
    ----------------------------------------
    Budget refusals are counted strictly from ``ReplacementEvent.outcome == 'denied_budget'``,
    never from ``DecisionLog`` decision names. RBE logs ``'replacement_denied_budget'``
    under ``component='RBE'`` when ``AdmissionController`` rejects a request; RE logs
    ``'replacement_aborted_budget'`` under ``component='RE'`` so every flag outcome
    produces one RE decision-log record without double-counting the denial name.

    Parameters
    ----------
    cfg:
        Validated :class:`~oasis.replacement.config.ReplacementConfig`.
    library:
        Read-only :class:`~oasis.replacement.templates.TemplateLibrary`.
    admission:
        Budget negotiator implementing ``request_handoff_budget(estimated_tokens, estimated_cost_usd)``.
    adapter:
        Framework adapter implementing ``capabilities()`` and ``swap(...)``.
    event_sink:
        Sink persisting :class:`ReplacementEvent` rows and H4 ``quality_after`` updates.
    decision_log:
        Shared run-level :class:`~oasis.xai.decision_log.DecisionLog`. RE never creates
        or seals this log.
    rolling_window:
        Active :class:`~oasis.rtpm.rolling_window.RollingWindow` whose per-agent state is
        reset on executed replacement (immediately for ``mid_run_swap``, or upon
        :meth:`confirm_boundary_swap` for boundary-deferred swaps).
    handoff_builder:
        Optional custom :class:`HandoffBuilder`. Defaults to ``default_handoff_estimator``.
    run_id:
        Run identifier written into emitted :class:`ReplacementEvent` records.
    id_factory:
        Optional zero-arg callable producing deterministic ``event_id`` strings.
    """

    def __init__(
        self,
        cfg: ReplacementConfig,
        library: TemplateLibrary,
        admission: HandoffBudgetNegotiator,
        adapter: SwapAdapter,
        event_sink: ReplacementEventSink,
        decision_log: DecisionLog,
        rolling_window: RollingWindow,
        initial_templates: Mapping[str, str],
        *,
        initial_agents: Mapping[str, str] | None = None,
        handoff_builder: HandoffBuilder | None = None,
        run_id: str | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        validate_templates_exist(cfg, library)
        if not isinstance(initial_templates, Mapping):
            raise TypeError(
                "initial_templates must be a Mapping[str, str], "
                f"got {type(initial_templates).__name__}"
            )
        self._cfg = cfg
        self._library = library
        self._admission = admission
        self._adapter = adapter
        self._event_sink = event_sink
        if rolling_window.decision_log is not decision_log:
            raise ValueError("Replacement and monitoring must share the same decision log")
        self._decision_log = decision_log
        self._rolling_window = rolling_window
        self._handoff_builder = (
            handoff_builder
            if handoff_builder is not None
            else HandoffBuilder(default_handoff_estimator)
        )
        self._run_id = decision_log.require_run(run_id)
        if getattr(admission, "decision_log", decision_log) is not decision_log:
            raise ValueError("Replacement and admission must share the same decision log")
        self._id_factory: Callable[[], str] = id_factory or (lambda: str(uuid.uuid4()))

        self._swaps_done: int = 0
        self._used_templates: dict[str, set[str]] = {}
        self._slot_by_agent: dict[str, str] = {}
        self._initial_template_by_slot: dict[str, str] = {}
        self._active_by_slot: dict[str, tuple[str, str]] = {}
        self._handled_episodes: dict[str, int] = {}
        if initial_agents is not None and initial_agents.keys() != initial_templates.keys():
            raise ValueError("Initial agent IDs must cover the initial role slots")
        for key, tid in initial_templates.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("initial_templates keys must be non-empty role slots")
            if not isinstance(tid, str) or not tid.strip():
                raise ValueError(
                    f"initial_templates[{key!r}] must be a non-empty template ID"
                )
            clean_key = key.strip()
            clean_tid = tid.strip()
            if clean_tid not in library:
                raise ValueError(
                    f"Unknown template ID {clean_tid!r} in initial_templates[{key!r}]"
                )
            self._initial_template_by_slot[clean_key] = clean_tid
            agent_id = initial_agents[key] if initial_agents is not None else clean_key
            if not agent_id.strip() or agent_id in self._slot_by_agent:
                raise ValueError("Initial agent IDs must be non-blank and unique")
            self._slot_by_agent[agent_id] = clean_key
            self._active_by_slot[clean_key] = (agent_id, clean_tid)
        self._pending_by_slot: dict[str, _PendingBoundarySwap] = {}
        self._active_post_swap: dict[str, _PostSwapTracker] = {}

    @property
    def swaps_done(self) -> int:
        """Total number of executed swaps in this run (capped by FR-20)."""
        return self._swaps_done

    @property
    def pending_slots(self) -> set[str]:
        """Set of role slots currently awaiting a boundary swap confirmation."""
        return set(self._pending_by_slot.keys())

    @property
    def used_templates(self) -> dict[str, set[str]]:
        """Shallow copy mapping each role slot to template IDs already applied."""
        return {slot: set(tids) for slot, tids in self._used_templates.items()}

    def _next_in_agent_id(self, role_slot: str, template_id: str) -> str:
        seq = self._swaps_done + 1
        return f"{role_slot}__{template_id}__{seq}"

    def _write_event(
        self,
        *,
        step: int,
        event_id: str,
        output_id: str | None,
        out_agent_id: str,
        in_agent_id: str | None,
        outcome: str,
        flag_event: FlagEvent,
        handoff_tokens: int | None,
        handoff_cost_usd: float | None,
        justification: str,
        template_id: str | None,
        swap_mode: Literal["immediate", "boundary"] | None,
    ) -> ReplacementEvent:
        event = ReplacementEvent(
            event_id=event_id,
            output_id=output_id,
            run_id=self._run_id,
            step=step,
            out_agent_id=out_agent_id,
            in_agent_id=in_agent_id,
            outcome=outcome,
            trigger_dimension=flag_event.breached_dimension,
            trigger_value=flag_event.window_mean,
            threshold=flag_event.threshold,
            window_size=flag_event.window_size,
            handoff_tokens=handoff_tokens,
            handoff_cost_usd=handoff_cost_usd,
            quality_before=flag_event.window_mean,
            quality_after=None,
            justification=justification,
            template_id=template_id,
            swap_mode=swap_mode,
        )
        self._event_sink.write(event)
        self._handled_episodes[out_agent_id] = flag_event.episode
        return event

    def handle_flag(
        self,
        flag_event: FlagEvent,
        *,
        runnable: Any,
        current_template_id: str,
        step: int = 0,
        output_id: str | None = None,
        role_slot: str | None = None,
        context: Any = None,
        summary: str | None = None,
        in_agent_id: str | None = None,
    ) -> ReplacementEvent | None:
        """Process an RTPM :class:`FlagEvent` through cap, selection, capability, budget, and swap.

        Execution order (never skips or reorders):
          0. Pending guard: if *role_slot* is already ``PENDING`` boundary swap
             application, logs ``replacement_already_pending`` and returns ``None``.
          a. Run cap check: ``swaps_done >= max_replacements_per_run`` -> ``denied_cap``.
          b. Template selection: no unused template for *role_slot* -> ``denied_exhausted``.
          c. Adapter capability check (before budget request): neither ``mid_run_swap``
             nor ``boundary_swap`` -> ``unsupported_adapter``.
          d. Handoff build + RBE budget negotiation: refusal -> ``denied_budget``, stop.
          e. ``adapter.swap(...)``: ``False`` after grant -> ``unsupported_adapter``
             (releasing the reservation without retry).
          f. ``True`` -> mark template used, increment ``swaps_done``, write executed
             event, and either reset ``RollingWindow`` immediately (``swap_mode='immediate'``)
             or mark slot ``PENDING`` until :meth:`confirm_boundary_swap` (``swap_mode='boundary'``).

        Raises
        ------
        TypeError
            If *current_template_id* is missing or not a string.
        ValueError
            If *current_template_id* is blank/unknown or conflicts with the slot mapping.
        KeyError
            If ``flag_event.agent_id`` or *role_slot* is unknown to this engine.

        Returns
        -------
        ReplacementEvent | None
            Persisted :class:`ReplacementEvent`, or ``None`` for a duplicate flag or pending swap.
        """
        if not isinstance(current_template_id, str):
            raise TypeError(
                "current_template_id must be a str, "
                f"got {type(current_template_id).__name__}"
            )
        clean_current_tid = current_template_id.strip()
        if not clean_current_tid:
            raise ValueError("current_template_id must not be blank")
        if clean_current_tid not in self._library:
            raise ValueError(
                f"Unknown current_template_id {clean_current_tid!r}; "
                f"not present in TemplateLibrary ({self._library.ids})"
            )

        out_agent_id = flag_event.agent_id
        if role_slot is not None:
            if not isinstance(role_slot, str) or not role_slot.strip():
                raise ValueError("role_slot must not be blank when provided")
            if role_slot not in self._initial_template_by_slot:
                raise KeyError(
                    f"Unknown role_slot {role_slot!r}; "
                    f"known role slots: {sorted(self._initial_template_by_slot)}"
                )
            if out_agent_id not in self._slot_by_agent:
                raise KeyError(
                    f"Unknown agent_id {out_agent_id!r}; "
                    "not declared in initial_templates or created by a prior swap"
                )
            mapped_slot = self._slot_by_agent[out_agent_id]
            if mapped_slot != role_slot:
                raise ValueError(
                    f"Agent {out_agent_id!r} belongs to role_slot {mapped_slot!r}, "
                    f"cannot handle flag under {role_slot!r}"
                )
            effective_slot = role_slot
        else:
            if out_agent_id not in self._slot_by_agent:
                raise KeyError(
                    f"Unknown agent_id {out_agent_id!r}; "
                    f"known agents: {sorted(self._slot_by_agent)}"
                )
            effective_slot = self._slot_by_agent[out_agent_id]

        self._decision_log.require_open()
        # 0. Slot already awaiting deferred boundary swap: log and return None.
        pending = self._pending_by_slot.get(effective_slot)
        if pending is not None:
            self._decision_log.record(
                component="RE",
                decision="replacement_already_pending",
                inputs={
                    "role_slot": effective_slot,
                    "out_agent_id": out_agent_id,
                    "pending_out_agent_id": pending.out_agent_id,
                    "pending_in_agent_id": pending.in_agent_id,
                    "pending_event_id": pending.event_id,
                    "trigger_dimension": flag_event.breached_dimension,
                    "trigger_value": flag_event.window_mean,
                    "threshold": flag_event.threshold,
                },
                justification=(
                    f"Skipped duplicate replacement for role slot {effective_slot!r}: "
                    f"boundary swap from {pending.out_agent_id!r} to {pending.in_agent_id!r} "
                    f"(event_id={pending.event_id!r}) is already PENDING confirmation."
                ),
            )
            return None

        active_id, active_template = self._active_by_slot[effective_slot]
        if out_agent_id != active_id:
            raise ValueError("Cannot replace a retired agent")
        if active_template != clean_current_tid:
            raise ValueError("Current template does not match the active role slot")
        if flag_event.episode <= self._handled_episodes.get(out_agent_id, -1):
            self._decision_log.record(
                component="RE", decision="replacement_duplicate_flag",
                inputs={"role_slot": effective_slot, "out_agent_id": out_agent_id, "episode": flag_event.episode},
                justification="This breach was already handled. Reconsider only after recovery and a new weak window.",
            )
            return None

        # a. Per-run replacement cap check (FR-20).
        event_id = self._id_factory()
        if self._swaps_done + len(self._pending_by_slot) >= self._cfg.max_replacements_per_run:
            justification = (
                f"Replacement denied for agent {out_agent_id!r} (slot {effective_slot!r}): "
                f"run cap reached ({self._swaps_done} confirmed, {len(self._pending_by_slot)} pending, "
                f"limit {self._cfg.max_replacements_per_run}); "
                f"trigger {flag_event.breached_dimension}={flag_event.window_mean:.4f} < {flag_event.threshold:.4f}."
            )
            event = self._write_event(
                step=step,
                event_id=event_id,
                output_id=output_id,
                out_agent_id=out_agent_id,
                in_agent_id=None,
                outcome="denied_cap",
                flag_event=flag_event,
                handoff_tokens=None,
                handoff_cost_usd=None,
                justification=justification,
                template_id=None,
                swap_mode=None,
            )
            self._decision_log.record(
                component="RE",
                decision="replacement_denied_cap",
                inputs={
                    "event_id": event_id,
                    "output_id": output_id,
                    "role_slot": effective_slot,
                    "out_agent_id": out_agent_id,
                    "swaps_done": self._swaps_done,
                    "max_replacements_per_run": self._cfg.max_replacements_per_run,
                    "pending_count": len(self._pending_by_slot),
                    "trigger_dimension": flag_event.breached_dimension,
                    "trigger_value": flag_event.window_mean,
                    "threshold": flag_event.threshold,
                },
                justification=justification,
            )
            return event

        # b. Template selection respecting per-slot non-reuse and outgoing/starting template (FR-16, FR-20).
        starting_tid = self._initial_template_by_slot[effective_slot]
        slot_exclusions: set[str] = set(self._used_templates.get(effective_slot, ()))
        slot_exclusions.add(starting_tid)

        choice = select_template(
            flag_event=flag_event,
            role_slot=effective_slot,
            already_used={effective_slot: slot_exclusions},
            cfg=self._cfg,
            library=self._library,
            current_template_id=clean_current_tid,
        )
        if choice is None:
            used_list = sorted(self._used_templates.get(effective_slot, ()))
            all_excluded = sorted(slot_exclusions | {clean_current_tid})
            justification = (
                f"Replacement denied for agent {out_agent_id!r} (slot {effective_slot!r}): "
                f"no unused template remains for breached dimension {flag_event.breached_dimension!r} "
                f"after excluding current/starting template(s) "
                f"(current={clean_current_tid!r}, starting={starting_tid!r}, "
                f"already_used={used_list}, excluded={all_excluded}, "
                f"value={flag_event.window_mean:.4f} < threshold={flag_event.threshold:.4f})."
            )
            event = self._write_event(
                step=step,
                event_id=event_id,
                output_id=output_id,
                out_agent_id=out_agent_id,
                in_agent_id=None,
                outcome="denied_exhausted",
                flag_event=flag_event,
                handoff_tokens=None,
                handoff_cost_usd=None,
                justification=justification,
                template_id=None,
                swap_mode=None,
            )
            self._decision_log.record(
                component="RE",
                decision="replacement_denied_exhausted",
                inputs={
                    "event_id": event_id,
                    "output_id": output_id,
                    "role_slot": effective_slot,
                    "out_agent_id": out_agent_id,
                    "current_template_id": clean_current_tid,
                    "starting_template_id": starting_tid,
                    "trigger_dimension": flag_event.breached_dimension,
                    "trigger_value": flag_event.window_mean,
                    "threshold": flag_event.threshold,
                    "candidates": list(self._cfg.dimension_to_templates[
                        candidate_key(flag_event.breached_dimension, self._cfg)
                    ]),
                    "already_used": used_list,
                    "excluded": all_excluded,
                },
                justification=justification,
            )
            return event

        # c. Adapter capability check BEFORE requesting budget so unsupported swaps spend zero budget.
        caps = self._adapter.capabilities()
        if not caps.mid_run_swap and not caps.boundary_swap:
            justification = (
                f"Replacement aborted for agent {out_agent_id!r} (template={choice.template_id!r}): "
                f"adapter supports neither mid-run nor boundary swap "
                f"(trigger {flag_event.breached_dimension}={flag_event.window_mean:.4f} < {flag_event.threshold:.4f}); "
                "no handoff budget requested."
            )
            event = self._write_event(
                step=step,
                event_id=event_id,
                output_id=output_id,
                out_agent_id=out_agent_id,
                in_agent_id=None,
                outcome="unsupported_adapter",
                flag_event=flag_event,
                handoff_tokens=None,
                handoff_cost_usd=None,
                justification=justification,
                template_id=choice.template_id,
                swap_mode=None,
            )
            self._decision_log.record(
                component="RE",
                decision="replacement_unsupported_adapter",
                inputs={
                    "event_id": event_id,
                    "output_id": output_id,
                    "role_slot": effective_slot,
                    "out_agent_id": out_agent_id,
                    "template_id": choice.template_id,
                    "mid_run_swap": bool(caps.mid_run_swap),
                    "boundary_swap": bool(caps.boundary_swap),
                    "trigger_dimension": flag_event.breached_dimension,
                    "trigger_value": flag_event.window_mean,
                    "threshold": flag_event.threshold,
                    "budget_requested": False,
                },
                justification=justification,
            )
            return event

        swap_mode: Literal["immediate", "boundary"] = (
            "immediate" if caps.mid_run_swap else "boundary"
        )
        candidate_in_agent = (
            in_agent_id
            if in_agent_id is not None
            else self._next_in_agent_id(effective_slot, choice.template_id)
        )

        if not candidate_in_agent.strip():
            raise ValueError("Replacement agent ID must not be blank")
        if candidate_in_agent in self._slot_by_agent or any(
            pending.in_agent_id == candidate_in_agent for pending in self._pending_by_slot.values()
        ):
            raise ValueError("Replacement agent ID already belongs to this run")

        # d. Build handoff and negotiate handoff budget with RBE (FR-17, ADR-007).
        handoff = self._handoff_builder.build(
            out_agent_id=out_agent_id,
            in_agent_id=candidate_in_agent,
            choice=choice,
            flag_event=flag_event,
            context=context,
            summary=summary,
        )
        self._decision_log.record(
            "RE", "request_handoff",
            {"event_id": event_id, "output_id": output_id, "role_slot": effective_slot,
             "out_agent_id": out_agent_id, "in_agent_id": candidate_in_agent,
             "template_id": choice.template_id, "model": choice.template.model,
             "matched_key": choice.matched_key, "excluded": sorted(slot_exclusions | {clean_current_tid}),
             "estimated_usd_per_1000_tokens": choice.template.estimated_usd_per_1000_tokens,
             "threshold": flag_event.threshold, "episode": flag_event.episode,
             "handoff_tokens": handoff.estimated_tokens, "handoff_cost_usd": handoff.estimated_cost_usd,
             "trigger_dimension": flag_event.breached_dimension, "trigger_value": flag_event.window_mean},
            f"Requested a handoff to {choice.template_id} for {flag_event.breached_dimension} "
            f"below threshold {flag_event.threshold:.4f}.",
        )
        granted = self._admission.request_handoff_budget(
            handoff.estimated_tokens,
            handoff.estimated_cost_usd,
            event_id=event_id,
        )
        if not granted:
            justification = (
                f"Replacement aborted after RBE budget denial for agent {out_agent_id!r} "
                f"(template={choice.template_id!r}): handoff request of {handoff.estimated_tokens} tokens "
                f"(${handoff.estimated_cost_usd:.4f}) refused for trigger "
                f"{flag_event.breached_dimension}={flag_event.window_mean:.4f} < {flag_event.threshold:.4f}; "
                "no retry attempted (ADR-007). A new flag requires recovery and a fresh weak window."
            )
            event = self._write_event(
                step=step,
                event_id=event_id,
                output_id=output_id,
                out_agent_id=out_agent_id,
                in_agent_id=None,
                outcome="denied_budget",
                flag_event=flag_event,
                handoff_tokens=handoff.estimated_tokens,
                handoff_cost_usd=handoff.estimated_cost_usd,
                justification=justification,
                template_id=choice.template_id,
                swap_mode=None,
            )
            # Log distinct RE decision 'replacement_aborted_budget' (never duplicate
            # RBE's 'replacement_denied_budget') so every flag outcome yields one RE row.
            self._decision_log.record(
                component="RE",
                decision="replacement_aborted_budget",
                inputs={
                    "event_id": event_id,
                    "output_id": output_id,
                    "role_slot": effective_slot,
                    "out_agent_id": out_agent_id,
                    "template_id": choice.template_id,
                    "handoff_tokens": handoff.estimated_tokens,
                    "handoff_cost_usd": handoff.estimated_cost_usd,
                    "trigger_dimension": flag_event.breached_dimension,
                    "trigger_value": flag_event.window_mean,
                    "threshold": flag_event.threshold,
                },
                justification=justification,
            )
            return event

        # Boundary adapters need the selected settings when they construct the next speaker.
        payload = handoff.payload
        if swap_mode == "boundary":
            payload = {
                **payload, "template_id": choice.template_id, "model": choice.template.model,
                "system_prompt": choice.template.system_prompt,
            }
        try:
            swapped = self._adapter.swap(
                runnable,
                out_agent_id,
                candidate_in_agent,
                payload,
            )
        finally:
            self._admission.release_handoff(event_id)
        if not swapped:
            justification = (
                f"Adapter swap returned not-supported for agent {out_agent_id!r} -> {candidate_in_agent!r} "
                f"(template={choice.template_id!r}, swap_mode={swap_mode!r}); "
                f"handoff budget of {handoff.estimated_tokens} tokens (${handoff.estimated_cost_usd:.4f}) "
                "was granted and released. The swap does not count toward the cap."
            )
            event = self._write_event(
                step=step,
                event_id=event_id,
                output_id=output_id,
                out_agent_id=out_agent_id,
                in_agent_id=None,
                outcome="unsupported_adapter",
                flag_event=flag_event,
                handoff_tokens=handoff.estimated_tokens,
                handoff_cost_usd=handoff.estimated_cost_usd,
                justification=justification,
                template_id=choice.template_id,
                swap_mode=None,
            )
            self._decision_log.record(
                component="RE",
                decision="replacement_unsupported_adapter",
                inputs={
                    "event_id": event_id,
                    "output_id": output_id,
                    "role_slot": effective_slot,
                    "out_agent_id": out_agent_id,
                    "template_id": choice.template_id,
                    "attempted_swap_mode": swap_mode,
                    "handoff_tokens": handoff.estimated_tokens,
                    "handoff_cost_usd": handoff.estimated_cost_usd,
                    "budget_already_granted": True,
                    "reservation_released": True,
                    "trigger_dimension": flag_event.breached_dimension,
                    "trigger_value": flag_event.window_mean,
                    "threshold": flag_event.threshold,
                },
                justification=justification,
            )
            return event

        if swap_mode == "immediate":
            justification = (
                f"Executed immediate replacement of {out_agent_id!r} with {candidate_in_agent!r} "
                f"(template={choice.template_id!r}, model={choice.template.model!r}) on "
                f"breached {flag_event.breached_dimension!r} ({flag_event.window_mean:.4f} < {flag_event.threshold:.4f}); "
                f"allocated {handoff.estimated_tokens} tokens (${handoff.estimated_cost_usd:.4f})."
            )
        else:
            justification = (
                f"Queued boundary-deferred replacement of {out_agent_id!r} with {candidate_in_agent!r} "
                f"(template={choice.template_id!r}, model={choice.template.model!r}) for next task boundary "
                f"on breached {flag_event.breached_dimension!r} ({flag_event.window_mean:.4f} < {flag_event.threshold:.4f}); "
                f"allocated {handoff.estimated_tokens} tokens (${handoff.estimated_cost_usd:.4f}); slot marked PENDING."
            )

        event = self._write_event(
            step=step,
            event_id=event_id,
            output_id=output_id,
            out_agent_id=out_agent_id,
            in_agent_id=candidate_in_agent,
            outcome="executed" if swap_mode == "immediate" else "pending",
            flag_event=flag_event,
            handoff_tokens=handoff.estimated_tokens,
            handoff_cost_usd=handoff.estimated_cost_usd,
            justification=justification,
            template_id=choice.template_id,
            swap_mode=swap_mode,
        )
        if swap_mode == "immediate":
            self._activate(effective_slot, candidate_in_agent, choice.template_id)
        else:
            # Teardown must see the persisted request even if the decision write fails.
            self._pending_by_slot[effective_slot] = _PendingBoundarySwap(
                role_slot=effective_slot,
                template_id=choice.template_id,
                out_agent_id=out_agent_id,
                in_agent_id=candidate_in_agent,
                event_id=event.event_id,
                window_size=flag_event.window_size,
            )
        self._decision_log.record(
            component="RE",
            decision="replace_agent" if swap_mode == "immediate" else "replacement_pending",
            inputs={
                "event_id": event_id,
                "output_id": output_id,
                "role_slot": effective_slot,
                "out_agent_id": out_agent_id,
                "in_agent_id": candidate_in_agent,
                "template_id": choice.template_id,
                "chosen_model": choice.template.model,
                "swap_mode": swap_mode,
                "trigger_dimension": flag_event.breached_dimension,
                "trigger_value": flag_event.window_mean,
                "threshold": flag_event.threshold,
                "window_size": flag_event.window_size,
                "handoff_tokens": handoff.estimated_tokens,
                "handoff_cost_usd": handoff.estimated_cost_usd,
                "swaps_done": self._swaps_done,
            },
            justification=justification,
        )

        if swap_mode == "immediate":
            self._rolling_window.reset(out_agent_id)
            self._active_post_swap[candidate_in_agent] = _PostSwapTracker(
                event_id=event.event_id,
                window_size=flag_event.window_size,
            )

        return event

    def _activate(self, slot: str, agent_id: str, template_id: str) -> None:
        self._used_templates.setdefault(slot, set()).add(template_id)
        self._swaps_done += 1
        self._slot_by_agent[agent_id] = slot
        self._active_by_slot[slot] = (agent_id, template_id)

    def confirm_boundary_swap(self, out_agent_id: str, in_agent_id: str) -> None:
        """Finalize a boundary-deferred swap once the adapter applies it at a task boundary.

        Clears ``PENDING`` for the role slot, calls
        ``rolling_window.reset(out_agent_id)``, and starts H4 post-swap score
        accumulation for *in_agent_id*.

        Raises
        ------
        KeyError
            If no ``PENDING`` boundary swap matches ``(out_agent_id, in_agent_id)``.
        """
        self._decision_log.require_open()
        matched_slot: str | None = None
        matched_pending: _PendingBoundarySwap | None = None
        for slot, pending in self._pending_by_slot.items():
            if pending.out_agent_id == out_agent_id and pending.in_agent_id == in_agent_id:
                matched_slot = slot
                matched_pending = pending
                break

        if matched_slot is None or matched_pending is None:
            raise KeyError(
                f"No PENDING boundary swap found for out_agent_id={out_agent_id!r}, "
                f"in_agent_id={in_agent_id!r}"
            )

        self._event_sink.confirm(matched_pending.event_id)
        self._activate(matched_slot, in_agent_id, matched_pending.template_id)
        self._pending_by_slot.pop(matched_slot)
        self._decision_log.record(
            component="RE",
            decision="replace_agent",
            inputs={"event_id": matched_pending.event_id, "role_slot": matched_slot,
                    "out_agent_id": out_agent_id, "in_agent_id": in_agent_id, "swap_mode": "boundary"},
            justification=f"The adapter confirmed {in_agent_id} replaced {out_agent_id} at a task boundary.",
        )
        self._rolling_window.reset(out_agent_id)
        self._active_post_swap[in_agent_id] = _PostSwapTracker(
            event_id=matched_pending.event_id,
            window_size=matched_pending.window_size,
        )

    def expire_pending_swaps(self) -> None:
        """Release unapplied requests when execution ends, including cancellation and failure."""
        for slot, pending in list(self._pending_by_slot.items()):
            self._event_sink.cancel(pending.event_id)
            del self._pending_by_slot[slot]
            self._decision_log.record(
                "RE", "replacement_cancelled",
                {"event_id": pending.event_id, "role_slot": slot, "out_agent_id": pending.out_agent_id,
                 "in_agent_id": pending.in_agent_id},
                "The run ended before the adapter confirmed the queued replacement.",
            )

    def record_post_swap_score(
        self, agent_id: str, composite: float
    ) -> float | None:
        """Accumulate post-swap composite scores and write H4 ``quality_after``.

        Calls ``event_sink.set_quality_after(event_id, post_mean)`` once
        ``window_size`` post-swap outputs have been recorded for *agent_id*, then
        stops accumulating for that swap event.

        Returns
        -------
        float | None
            The computed post-swap windowed mean when ``window_size`` outputs are
            reached, otherwise ``None``.
        """
        if isinstance(composite, bool) or not isinstance(composite, (int, float)):
            raise TypeError(
                f"composite must be numeric, got {type(composite).__name__}"
            )
        score = float(composite)
        if not math.isfinite(score):
            raise ValueError(f"composite must be finite; got {score!r}")

        if agent_id not in self._slot_by_agent and agent_id not in self._active_post_swap:
            raise KeyError(
                f"Unknown agent_id {agent_id!r} passed to record_post_swap_score; "
                "must be an initialized slot or replacement agent from this engine"
            )

        tracker = self._active_post_swap.get(agent_id)
        if tracker is None:
            return None

        tracker.scores.append(score)
        if len(tracker.scores) < tracker.window_size:
            return None

        post_mean = sum(tracker.scores) / len(tracker.scores)
        self._event_sink.set_quality_after(tracker.event_id, post_mean)
        self._active_post_swap.pop(agent_id, None)
        self._decision_log.record(
            "RE", "post_swap_scored",
            {"event_id": tracker.event_id, "agent_id": agent_id, "scores": tracker.scores,
             "quality_after": post_mean},
            f"Recorded the mean of {tracker.window_size} incoming observations for the applied replacement.",
        )
        return post_mean
