"""Context handoff payload builder and injected estimator contract (FR-17, ADR-007)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from oasis.replacement.selector import TemplateChoice
from oasis.rtpm.rolling_window import FlagEvent

# Contract for injected handoff cost estimators.
# Takes a draft metadata mapping and returns (estimated_tokens, estimated_cost_usd).
HandoffEstimator = Callable[[dict[str, Any]], tuple[int, float]]

# ASSUMPTION: Default fallback token/cost heuristic mirrors RBE's ~4 chars/token
# plus fixed 100-token handoff framing overhead at $0.00001/token when no
# domain-calibrated estimator is supplied. Replace once calibration measures
# actual handoff token consumption across LangGraph and AutoGen runs.
_DEFAULT_RATE_USD_PER_TOKEN = 0.00001


def default_handoff_estimator(draft: dict[str, Any]) -> tuple[int, float]:
    """Default heuristic handoff estimator (ASSUMPTION — uncalibrated placeholder).

    Parameters
    ----------
    draft:
        Metadata dict containing ``summary`` and ``context``.

    Returns
    -------
    tuple[int, float]
        ``(estimated_tokens, estimated_cost_usd)``.
    """
    summary = str(draft.get("summary", ""))
    ctx = draft.get("context")
    ctx_text = "" if ctx is None else str(ctx)
    total_chars = len(summary) + len(ctx_text)
    estimated_tokens = max(10, total_chars // 4) + 100
    estimated_cost_usd = round(estimated_tokens * _DEFAULT_RATE_USD_PER_TOKEN, 8)
    return estimated_tokens, estimated_cost_usd


@dataclass(frozen=True)
class BuiltHandoff:
    """Validated handoff payload and cost estimate ready for RBE + adapter swap.

    Parameters
    ----------
    payload:
        Exact dictionary contract expected by ``adapter.swap(...)``:
        ``{"tokens": int, "cost_usd": float, "context": Any, "summary": str}``.
    estimated_tokens:
        Token count returned by the injected estimator and passed to RBE.
    estimated_cost_usd:
        Dollar cost returned by the injected estimator and passed to RBE.
    """

    payload: dict[str, Any]
    estimated_tokens: int
    estimated_cost_usd: float


class HandoffBuilder:
    """Builds context-handoff payloads and estimates their cost via an injected estimator.

    ASSUMPTION: Both the default summary text layout and any character-based
    token/cost estimate are uncalibrated placeholders; callers should inject an
    estimator calibrated to actual prompt/state sizes.

    Parameters
    ----------
    estimator:
        Callable receiving handoff metadata and returning
        ``(estimated_tokens, estimated_cost_usd)``.
    """

    def __init__(self, estimator: HandoffEstimator) -> None:
        if not callable(estimator):
            raise TypeError(
                f"estimator must be callable, got {type(estimator).__name__}"
            )
        self._estimator = estimator

    def build(
        self,
        *,
        out_agent_id: str,
        in_agent_id: str,
        choice: TemplateChoice,
        flag_event: FlagEvent,
        context: Any = None,
        summary: str | None = None,
    ) -> BuiltHandoff:
        """Build the handoff payload dict and validate the estimator's output.

        Parameters
        ----------
        out_agent_id:
            Identifier of the outgoing failing agent.
        in_agent_id:
            Identifier of the proposed substitute agent.
        choice:
            Selected :class:`~oasis.replacement.selector.TemplateChoice`.
        flag_event:
            Triggering :class:`~oasis.rtpm.rolling_window.FlagEvent`.
        context:
            Optional accumulated state or domain context passed into the new agent.
        summary:
            Optional human-readable handoff summary. Defaults to a concise
            factual summary naming the outgoing agent, breached dimension, and
            window mean (ASSUMPTION).

        Returns
        -------
        BuiltHandoff
            Payload dict matching ``{"tokens", "cost_usd", "context", "summary"}``
            together with validated ``(estimated_tokens, estimated_cost_usd)``.
        """
        effective_summary = (
            summary
            if summary is not None and summary.strip()
            else (
                f"Handoff from {out_agent_id!r} to {in_agent_id!r} "
                f"(template={choice.template_id!r}, model={choice.template.model!r}): "
                f"breached {flag_event.breached_dimension!r} "
                f"(window_mean={flag_event.window_mean:.4f} < threshold={flag_event.threshold:.4f})."
            )
        )

        draft: dict[str, Any] = {
            "out_agent_id": out_agent_id,
            "in_agent_id": in_agent_id,
            "template_id": choice.template_id,
            "model": choice.template.model,
            "trigger_dimension": flag_event.breached_dimension,
            "summary": effective_summary,
            "context": context,
        }
        tokens_raw, cost_raw = self._estimator(draft)

        if isinstance(tokens_raw, bool) or not isinstance(tokens_raw, int):
            raise TypeError(
                f"Estimator estimated_tokens must be int, got {type(tokens_raw).__name__}"
            )
        if tokens_raw < 0:
            raise ValueError(
                f"Estimator estimated_tokens must be >= 0; got {tokens_raw}"
            )
        if isinstance(cost_raw, bool) or not isinstance(cost_raw, (int, float)):
            raise TypeError(
                f"Estimator estimated_cost_usd must be float, got {type(cost_raw).__name__}"
            )
        cost_usd = float(cost_raw)
        if not math.isfinite(cost_usd) or cost_usd < 0.0:
            raise ValueError(
                f"Estimator estimated_cost_usd must be finite and >= 0; got {cost_usd!r}"
            )

        payload: dict[str, Any] = {
            "tokens": tokens_raw,
            "cost_usd": cost_usd,
            "context": context,
            "summary": effective_summary,
        }
        return BuiltHandoff(
            payload=payload,
            estimated_tokens=tokens_raw,
            estimated_cost_usd=cost_usd,
        )
