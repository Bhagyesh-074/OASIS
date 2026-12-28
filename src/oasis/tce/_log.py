"""TCE decisions written to the injected run history (FR-24).
"""

from __future__ import annotations

from typing import Any

from oasis.xai.decision_log import DecisionLog, DecisionRecord


def log_tce_decision(
    decision: str,
    inputs: dict[str, Any],
    justification: str,
    *,
    decision_log: DecisionLog,
) -> DecisionRecord:
    """Log an automated TCE decision to the audit log (FR-24).

    Parameters
    ----------
    decision:
        Action or outcome name (e.g., 'estimate_mvts', 'propose_team_size').
    inputs:
        Context/inputs dictionary (e.g. statement, subscores, weights).
    justification:
        Human-readable explanation string (FR-24: never empty).
    decision_log:
        The caller’s run log.

    Returns
    -------
    DecisionRecord
        The validated decision record appended to the log.
    """
    return decision_log.record(
        component="TCE",
        decision=decision,
        inputs=inputs,
        justification=justification,
    )
