"""Rolling-window sustained-underperformance flag logic (FR-14, FR-24)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from oasis.rtpm.config import RTPMConfig
from oasis.xai.decision_log import DecisionLog


@dataclass(frozen=True)
class FlagEvent:
    """Flag emitted when an agent's composite score stays below threshold (FR-14).

    Parameters
    ----------
    agent_id:
        Identifier of the flagged agent instance.
    window_mean:
        Arithmetic mean of composite scores across the full rolling window
        (``trigger_value`` forwarded to Replacement Engine / ``replacement_event``).
    threshold:
        Configured ``flag_threshold`` breached by every sample in the window.
    window_size:
        Configured rolling window length.
    dimension_means:
        Windowed means for each score dimension present across samples in the window.
    breached_dimension:
        Dimension with the lowest windowed mean among dimensions present (ties
        broken deterministically by sorted name; falls back to ``"composite"`` if
        no per-dimension scores were provided).
    """

    agent_id: str
    window_mean: float
    threshold: float
    window_size: int
    dimension_means: dict[str, float]
    breached_dimension: str
    # Monotonic within a run. Equal scores after recovery still form a new episode.
    episode: int = 0


@dataclass(frozen=True)
class _WindowEntry:
    composite: float
    dimensions: dict[str, float]


class RollingWindow:
    """Per-agent rolling performance window for sustained breach detection (FR-14).

    Tracks each ``agent_id`` independently in bounded sliding windows of length
    ``cfg.window_size``. Emits a :class:`FlagEvent` (and logs ``flag_agent`` on the
    injected :class:`DecisionLog`) only when:

    1. The agent's window is full (``len == cfg.window_size``), AND
    2. Every composite score in the window is strictly below ``cfg.flag_threshold``, AND
    3. The current sustained breach episode has not already flagged (edge-triggered:
       subsequent consecutive breaches stay suppressed until recovery with a sample
       ``>= cfg.flag_threshold`` or explicit :meth:`reset`).
    """

    def __init__(self, cfg: RTPMConfig, decision_log: DecisionLog) -> None:
        self._cfg = cfg
        self._decision_log = decision_log
        self._windows: dict[str, deque[_WindowEntry]] = {}
        self._flagged: dict[str, bool] = {}
        self._episode = 0

    @property
    def decision_log(self) -> DecisionLog:
        return self._decision_log

    def add(
        self,
        agent_id: str,
        composite: float,
        dimensions: Mapping[str, float | None] | None = None,
        *,
        output_id: str | None = None,
    ) -> FlagEvent | None:
        """Append one output's composite and dimension scores for *agent_id*.

        Parameters
        ----------
        agent_id:
            Agent instance identifier. Must be non-blank.
        composite:
            Finite composite score for the agent's output.
        dimensions:
            Optional mapping of per-dimension scores (e.g. ``relevance``,
            ``factuality``, ``adherence``, ``completeness``, ``efficiency``).
            Entries with ``None`` values are ignored.

        Returns
        -------
        FlagEvent | None
            A :class:`FlagEvent` when the window transitions into a sustained
            breach, otherwise ``None``.

        Raises
        ------
        TypeError
            If *composite* or any non-``None`` dimension score is not numeric.
        ValueError
            If *agent_id* is blank or any score is non-finite.
        RuntimeError
            If a flag occurs while the injected ``decision_log`` is sealed.
        """
        self._decision_log.require_open()
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must not be blank")
        if isinstance(composite, bool) or not isinstance(composite, (int, float)):
            raise TypeError(
                f"composite must be numeric, got {type(composite).__name__}"
            )
        comp_val = float(composite)
        if not math.isfinite(comp_val):
            raise ValueError(f"composite must be finite; got {comp_val!r}")

        clean_dims: dict[str, float] = {}
        if dimensions is not None:
            for dim_name, raw_score in dimensions.items():
                if raw_score is None:
                    continue
                if isinstance(raw_score, bool) or not isinstance(
                    raw_score, (int, float)
                ):
                    raise TypeError(
                        f"Dimension {dim_name!r} score must be numeric or None, "
                        f"got {type(raw_score).__name__}"
                    )
                fval = float(raw_score)
                if not math.isfinite(fval):
                    raise ValueError(
                        f"Dimension {dim_name!r} score must be finite; got {fval!r}"
                    )
                clean_dims[str(dim_name)] = fval

        window = self._windows.get(agent_id)
        if window is None:
            window = deque(maxlen=self._cfg.window_size)
            self._windows[agent_id] = window

        window.append(_WindowEntry(composite=comp_val, dimensions=clean_dims))

        # Any sample meeting or exceeding threshold ends any active breach episode.
        if comp_val >= self._cfg.flag_threshold:
            self._flagged[agent_id] = False
            return None

        if len(window) < self._cfg.window_size:
            return None

        if not all(entry.composite < self._cfg.flag_threshold for entry in window):
            self._flagged[agent_id] = False
            return None

        if self._flagged.get(agent_id, False):
            return None

        window_scores = [entry.composite for entry in window]
        window_mean = sum(window_scores) / len(window_scores)

        dim_totals: dict[str, list[float]] = {}
        for entry in window:
            for dim_name, dim_score in entry.dimensions.items():
                dim_totals.setdefault(dim_name, []).append(dim_score)

        dimension_means = {
            dim_name: sum(vals) / len(vals)
            for dim_name, vals in sorted(dim_totals.items())
        }
        if dimension_means:
            breached_dimension = min(
                sorted(dimension_means), key=lambda name: dimension_means[name]
            )
        else:
            breached_dimension = "composite"

        inputs: dict[str, Any] = {
            "agent_id": agent_id,
            "window_mean": window_mean,
            "threshold": self._cfg.flag_threshold,
            "window_size": self._cfg.window_size,
            "dimension_means": dimension_means,
            "breached_dimension": breached_dimension,
            "window_scores": window_scores,
            "episode": self._episode + 1,
        }
        if output_id is not None:
            inputs["output_id"] = output_id
        justification = (
            f"Flagged agent {agent_id!r} for sustained underperformance: "
            f"all {self._cfg.window_size} outputs in window scored below threshold "
            f"{self._cfg.flag_threshold:.4f} (window_mean={window_mean:.4f}, "
            f"breached_dimension={breached_dimension!r})."
        )
        self._decision_log.record(
            component="RTPM",
            decision="flag_agent",
            inputs=inputs,
            justification=justification,
        )
        self._flagged[agent_id] = True
        self._episode += 1

        return FlagEvent(
            agent_id=agent_id,
            window_mean=window_mean,
            threshold=self._cfg.flag_threshold,
            window_size=self._cfg.window_size,
            dimension_means=dimension_means,
            breached_dimension=breached_dimension,
            episode=self._episode,
        )

    def reset(self, agent_id: str) -> None:
        """Clear the rolling window and flag state for *agent_id* only."""
        self._windows.pop(agent_id, None)
        self._flagged.pop(agent_id, None)

    def window_scores(self, agent_id: str) -> list[float]:
        """Return a copy of the current composite scores buffered for *agent_id*."""
        window = self._windows.get(agent_id)
        if window is None:
            return []
        return [entry.composite for entry in window]
