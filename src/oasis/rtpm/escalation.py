"""L2 judge escalation policy and audit sampling (FR-12, FR-24)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Literal

from oasis.opportunities import Opportunity
from oasis.rtpm.config import RTPMConfig
from oasis.xai.decision_log import DecisionLog

EscalationReason = Literal["below_floor", "audit_sample", "none"]


@dataclass(frozen=True)
class EscalationDecision:
    """Outcome of the L1-to-L2 escalation decision for a single output (FR-12).

    Parameters
    ----------
    escalate:
        Whether the output must be routed to the L2 judge.
    reason:
        Trigger reason: ``"below_floor"``, ``"audit_sample"``, or ``"none"``.
    l1_score:
        L1 embedding-drift score evaluated against ``escalation_floor``.
    escalation_floor:
        Threshold from configuration used for floor comparison.
    audit_fraction:
        Configured random audit probability for outputs at or above floor.
    audit_draw:
        The matched draw is recorded even when the floor forces escalation.
        Legacy random.Random callers receive None below the floor.
    """

    escalate: bool
    reason: EscalationReason
    l1_score: float
    escalation_floor: float
    audit_fraction: float
    audit_draw: float | None = None


def should_escalate(
    l1_score: float,
    cfg: RTPMConfig,
    rng: random.Random | Opportunity,
    decision_log: DecisionLog,
    *,
    output_id: str | None = None,
) -> EscalationDecision:
    """Decide whether to escalate an output to the L2 judge and log the decision (FR-12, FR-24).

    Outputs strictly below ``cfg.escalation_floor`` always escalate
    (``reason="below_floor"``). Outputs at or above ``cfg.escalation_floor``
    escalate with probability ``cfg.audit_fraction`` using the injected ``rng``
    (``reason="audit_sample"`` or ``"none"``). Every decision is recorded on
    ``decision_log`` with ``component="RTPM"`` and decision ``"escalate_l2"``
    or ``"skip_l2"``. Never creates or seals ``decision_log``.

    Parameters
    ----------
    l1_score:
        L1 embedding-drift score in ``[0.0, 1.0]``.
    cfg:
        Validated :class:`~oasis.rtpm.config.RTPMConfig`.
    rng:
        Stable opportunity for study calls or a seeded random.Random for standalone use.
    decision_log:
        Injected :class:`~oasis.xai.decision_log.DecisionLog` for FR-24 logging.

    Returns
    -------
    EscalationDecision
        Structured escalation decision.

    Raises
    ------
    TypeError
        If *l1_score* is not numeric.
    ValueError
        If *l1_score* is non-finite or outside ``[0.0, 1.0]``.
    RuntimeError
        If *decision_log* is already sealed.
    """
    decision_log.require_open()
    if isinstance(l1_score, bool) or not isinstance(l1_score, (int, float)):
        raise TypeError(f"l1_score must be numeric, got {type(l1_score).__name__}")
    score = float(l1_score)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise ValueError(
            f"l1_score must be finite and within [0.0, 1.0]; got {score!r}"
        )

    floor = cfg.escalation_floor
    audit_fraction = cfg.audit_fraction

    opportunity = rng if isinstance(rng, Opportunity) else None
    if score < floor:
        escalate = True
        reason: EscalationReason = "below_floor"
        decision_name = "escalate_l2"
        audit_draw: float | None = opportunity.draw("audit") if opportunity else None
        justification = (
            f"Escalated output to L2 judge (reason='below_floor'): "
            f"L1 score {score:.4f} is below escalation floor {floor:.4f}."
        )
    else:
        audit_draw = rng.draw("audit") if isinstance(rng, Opportunity) else rng.random()
        if audit_draw < audit_fraction:
            escalate = True
            reason = "audit_sample"
            decision_name = "escalate_l2"
            justification = (
                f"Escalated output to L2 judge (reason='audit_sample'): "
                f"L1 score {score:.4f} met escalation floor {floor:.4f} and "
                f"audit draw {audit_draw:.4f} < audit fraction {audit_fraction:.4f}."
            )
        else:
            escalate = False
            reason = "none"
            decision_name = "skip_l2"
            justification = (
                f"Skipped L2 judge escalation (reason='none'): "
                f"L1 score {score:.4f} met escalation floor {floor:.4f} and "
                f"audit draw {audit_draw:.4f} >= audit fraction {audit_fraction:.4f}."
            )

    inputs: dict[str, Any] = {
        "l1_score": score,
        "escalation_floor": floor,
        "audit_fraction": audit_fraction,
        "escalate": escalate,
        "reason": reason,
    }
    if output_id is not None:
        inputs["output_id"] = output_id
    if opportunity is not None:
        inputs.update(opportunity=opportunity.key, audit_eligible=score >= floor)
    if audit_draw is not None:
        inputs["audit_draw"] = audit_draw

    decision_log.record(
        component="RTPM",
        decision=decision_name,
        inputs=inputs,
        justification=justification,
    )

    return EscalationDecision(
        escalate=escalate,
        reason=reason,
        l1_score=score,
        escalation_floor=floor,
        audit_fraction=audit_fraction,
        audit_draw=audit_draw,
    )
