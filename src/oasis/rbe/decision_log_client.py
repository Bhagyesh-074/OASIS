"""Deprecated compatibility shim for decision logging (FR-24).

.. deprecated::
    Use :mod:`oasis.xai.decision_log` (:class:`~oasis.xai.decision_log.DecisionLog`,
    :class:`~oasis.xai.decision_log.InMemorySink`,
    :class:`~oasis.xai.decision_log.DecisionRecord`) directly instead.

This module delegates all writes to :class:`oasis.xai.decision_log.DecisionLog`
and :class:`oasis.xai.decision_log.InMemorySink` so that outside callers
(such as ``gateway/litellm_hooks.py`` and ``tce/_log.py``) continue to work
while emitting a :class:`DeprecationWarning`.
"""

from __future__ import annotations

import warnings
from typing import Any

from oasis.xai.decision_log import (
    VALID_COMPONENTS,
    DecisionLog,
    DecisionRecord,
    InMemorySink,
)

_DEPRECATION_MSG = (
    "oasis.rbe.decision_log_client is deprecated; "
    "use oasis.xai.decision_log (DecisionLog, InMemorySink, DecisionRecord) instead."
)

# Compatibility sink backing legacy get_decision_log() / clear_decision_log() callers.
_SHIM_SINK = InMemorySink()


def _warn_deprecated(stacklevel: int = 3) -> None:
    """Emit a DeprecationWarning pointing callers to oasis.xai.decision_log."""
    warnings.warn(_DEPRECATION_MSG, DeprecationWarning, stacklevel=stacklevel)


def log_decision(
    component: str,
    decision: str,
    inputs: dict[str, Any],
    justification: str,
    run_id: str = "",
) -> DecisionRecord:
    """Log an automated decision via :class:`oasis.xai.decision_log.DecisionLog` (FR-24).

    .. deprecated::
        Inject :class:`oasis.xai.decision_log.DecisionLog` instead.

    Parameters
    ----------
    component:
        Component name — one of ``('CM','TCE','RBE','ASL','RTPM','RE')``.
    decision:
        Action or outcome name (e.g. ``"reduce_merge"``, ``"admit_allow"``).
    inputs:
        JSON-serialisable context/inputs dictionary.
    justification:
        Human-readable explanation (non-empty string).
    run_id:
        Optional run identifier.

    Returns
    -------
    DecisionRecord
        The validated decision record persisted via ``oasis.xai``.
    """
    _warn_deprecated()
    xai_log = DecisionLog(run_id=run_id, sink=_SHIM_SINK)
    try:
        return xai_log.record(
            component=component,
            decision=decision,
            inputs=inputs,
            justification=justification,
        )
    except ValueError as exc:
        # Preserve legacy error substring for existing outside callers/tests
        # (e.g. tests/unit/tce/test_log.py) while still rejecting via oasis.xai.
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError(
                "FR-24 violation: justification must never be empty"
            ) from exc
        raise


def get_decision_log() -> list[DecisionRecord]:
    """Return all decision records logged through the compatibility shim.

    .. deprecated::
        Read from your injected :class:`oasis.xai.decision_log.DecisionSink` instead.
    """
    _warn_deprecated()
    return _SHIM_SINK.records


def clear_decision_log() -> None:
    """Clear the compatibility shim's in-memory buffer.

    .. deprecated::
        Use a fresh :class:`oasis.xai.decision_log.InMemorySink` per test instead.
    """
    _warn_deprecated()
    _SHIM_SINK.clear()


class DecisionLogClient:
    """Deprecated compatibility wrapper around :class:`oasis.xai.decision_log.DecisionLog`.

    .. deprecated::
        Use :class:`oasis.xai.decision_log.DecisionLog` and
        :class:`oasis.xai.decision_log.InMemorySink` directly instead.
    """

    def __init__(self) -> None:
        _warn_deprecated()
        self._sink = InMemorySink()

    def write(self, record: DecisionRecord) -> None:
        """Persist a decision record."""
        _warn_deprecated()
        self._sink.write(record)
        _SHIM_SINK.write(record)

    def log(
        self,
        component: str,
        decision: str,
        inputs: dict[str, Any],
        justification: str,
        run_id: str = "",
    ) -> DecisionRecord:
        """Log a decision via :class:`oasis.xai.decision_log.DecisionLog`."""
        _warn_deprecated()
        xai_log = DecisionLog(run_id=run_id, sink=_SHIM_SINK)
        rec = xai_log.record(
            component=component,
            decision=decision,
            inputs=inputs,
            justification=justification,
        )
        self._sink.write(rec)
        return rec

    def flush(self) -> list[DecisionRecord]:
        """Return all buffered records."""
        _warn_deprecated()
        return self._sink.records

    def clear(self) -> None:
        """Clear client buffer."""
        _warn_deprecated()
        self._sink.clear()


__all__ = [
    "VALID_COMPONENTS",
    "DecisionLogClient",
    "DecisionRecord",
    "clear_decision_log",
    "get_decision_log",
    "log_decision",
]
