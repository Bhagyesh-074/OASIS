"""Run-scoped monitoring of completed productive outputs (ADR-018)."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from typing import TYPE_CHECKING

import ulid

from oasis.api.routes_runs import broadcast_run_event
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.rtpm.escalation import should_escalate
from oasis.rtpm.l1_embed import score_l1
from oasis.rtpm.l2_judge import judge_output
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.rtpm.scores import ScoreRecord
from oasis.rtpm.scoring import monitor_composite
from oasis.tce import load_complexity_config

if TYPE_CHECKING:
    from oasis.eval.runner import RunContext

Verifier = Callable[[TaskRecord, AgentOutputRecord], ScoreRecord]


class OutputMonitor:
    """Use one audit stream and independent agent windows per run."""

    def __init__(self, context: RunContext, verifier: Verifier | None) -> None:
        self.context = context
        self.cfg = load_rtpm_config()
        self.encoder = MiniLMEmbedder(load_complexity_config().sbert_model)
        self.rng = random.Random(context.run.seed)
        self.window = RollingWindow(self.cfg, context.decision_log)
        self.verifier = verifier

    def _store(self, row: ScoreRecord) -> None:
        self.context.scores.write(row)
        broadcast_run_event(self.context.run.run_id, "score_computed", {
            "run_id": self.context.run.run_id, **vars(row),
        })

    async def observe(self, output: AgentOutputRecord, role_context: str) -> FlagEvent | None:
        ctx = self.context
        ctx.scores.check_run(output.run_id)
        ctx.control.check_dispatch()
        relevance = await asyncio.to_thread(
            score_l1, output.content, ctx.task.statement, role_context, self.encoder, self.cfg,
        )
        self._store(ScoreRecord(
            score_id=str(ulid.ULID()), output_id=output.output_id, layer="l1_embed",
            scorer_model=self.encoder.model_name, relevance=relevance, composite=relevance,
        ))
        ctx.control.check_dispatch()
        escalation = should_escalate(
            relevance, self.cfg, self.rng, ctx.decision_log, output_id=output.output_id,
        )
        if escalation.escalate:
            judgment = await asyncio.to_thread(
                judge_output, ctx.gateway, task=ctx.task.statement, output=output.content,
                output_id=output.output_id, agent_id=output.agent_id,
            )
            self._store(judgment)
        ctx.control.check_dispatch()
        if ctx.task.verifier_type is not None:
            if self.verifier is None:
                ctx.decision_log.record(
                    "RTPM", "verifier_unavailable",
                    {"output_id": output.output_id, "verifier_type": ctx.task.verifier_type},
                    "The task requires a verifier with no configured implementation.",
                )
                raise RuntimeError("Required L3 verifier unavailable")
            verified = await asyncio.to_thread(self.verifier, ctx.task, output)
            if verified.output_id != output.output_id or verified.layer != "l3_verifier":
                raise ValueError("Verifier returned the wrong output or layer")
            if verified.composite is None and verified.details_json is not None:
                self._store(verified)
                ctx.decision_log.record(
                    "RTPM", "verifier_abstained",
                    {"output_id": output.output_id, "verifier_type": ctx.task.verifier_type,
                     "score_id": verified.score_id, "outcome": verified.details_json.get("outcome")},
                    "The verifier recorded an unscorable result. The agent window was not updated.",
                )
                raise ValueError("Required L3 verifier abstained")
            if verified.composite is None or not 0 <= verified.composite <= 1:
                ctx.decision_log.record(
                    "RTPM", "verifier_invalid",
                    {"output_id": output.output_id, "verifier_type": ctx.task.verifier_type},
                    "The required verifier did not supply a score in the interval from zero to one.",
                )
                raise ValueError("Missing or invalid L3 result")
            self._store(verified)

        rows = ctx.scores.db.get_scores_for_output(output.output_id)
        score = monitor_composite(
            rows, escalation=escalation, policy=self.cfg.composite_policy,
            verifier_required=ctx.task.verifier_type is not None,
        )
        dimensions = {"relevance": relevance}
        for row in rows:
            for name in ("factuality", "adherence", "completeness", "efficiency"):
                value = getattr(row, name)
                if value is not None:
                    dimensions[name] = value
        with ctx.control.lock:
            if ctx.control.cancelled.is_set():
                return None
            ctx.decision_log.record(
                "RTPM", "monitor_scored",
                {"output_id": output.output_id, "agent_id": output.agent_id, "composite": score,
                 "score_ids": [row.score_id for row in rows], "policy": self.cfg.composite_policy},
                f"Combined {len(rows)} committed layers using {self.cfg.composite_policy} for the agent window.",
            )
            ctx.monitor_scores[output.output_id] = score
            return self.window.add(output.agent_id, score, dimensions, output_id=output.output_id)
