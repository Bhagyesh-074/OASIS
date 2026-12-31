"""Run-scoped monitoring of completed productive outputs (ADR-018)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

import ulid

from oasis.api.routes_runs import broadcast_run_event
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.opportunities import Opportunity
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.rtpm.escalation import should_escalate
from oasis.rtpm.l1_embed import score_l1
from oasis.rtpm.l2_judge import judge_output
from oasis.rtpm.l3_verifiers.evidence import UnavailableEvidence, prepare_l3
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.rtpm.scores import ScoreRecord
from oasis.rtpm.scoring import monitor_composite
from oasis.tce import load_complexity_config

if TYPE_CHECKING:
    from oasis.eval.runner import RunContext

Verifier = Callable[[TaskRecord, AgentOutputRecord], ScoreRecord]


class OutputMonitor:
    """Use matched audit draws and independent agent windows per run."""

    def __init__(self, context: RunContext, verifier: Verifier | None) -> None:
        self.context = context
        self.cfg = load_rtpm_config()
        self.encoder = MiniLMEmbedder(load_complexity_config().sbert_model)
        self.window = RollingWindow(self.cfg, context.decision_log)
        self.verifier = verifier

    def _store(self, row: ScoreRecord) -> None:
        self.context.scores.write(row)
        broadcast_run_event(self.context.run.run_id, "score_computed", {
            "run_id": self.context.run.run_id, **vars(row),
        })

    async def _verify(self, output: AgentOutputRecord, verifier_type: str) -> None:
        ctx = self.context
        trace = {"output_id": output.output_id, "verifier_type": verifier_type}
        if self.verifier is None:
            self._unavailable(output, verifier_type, "No verifier is registered for the declared task.")
            raise RuntimeError("Required L3 verifier unavailable")
        try:
            raw = await asyncio.to_thread(self.verifier, ctx.task, output)
        except (ValueError, TypeError) as exc:
            ctx.decision_log.record(
                "RTPM", "verifier_invalid", trace, "The verifier rejected its evidence or result.",
            )
            raise ValueError("Invalid L3 verifier result") from exc
        except Exception as exc:
            self._unavailable(output, verifier_type, f"The verifier raised {type(exc).__name__}.")
            raise RuntimeError("Required L3 verifier unavailable") from exc
        ctx.control.check_dispatch()
        try:
            if not isinstance(raw, ScoreRecord):
                raise TypeError("Expected a verifier score record")
            verified = prepare_l3(raw, ctx.task, output.output_id)
        except (ValueError, TypeError, RecursionError) as exc:
            ctx.decision_log.record(
                "RTPM", "verifier_invalid", trace, "The L3 evidence failed identity, outcome or grade validation.",
            )
            raise ValueError("Invalid L3 verifier result") from exc
        self._store(verified)
        if verified.composite is None:
            assert verified.details_json is not None
            ctx.decision_log.record(
                "RTPM", "verifier_abstained",
                {**trace, "score_id": verified.score_id, "outcome": verified.details_json["outcome"]},
                verified.details_json["reason"],
            )
            raise ValueError("Required L3 verifier abstained")

    def _unavailable(self, output: AgentOutputRecord, verifier_type: str, reason: str) -> None:
        ctx = self.context
        ctx.control.check_dispatch()
        evidence = UnavailableEvidence(task_id=ctx.task.task_id, verifier=verifier_type, reason=reason)
        row = evidence.record(output.output_id)
        self._store(row)
        ctx.decision_log.record(
            "RTPM", "verifier_unavailable",
            {"output_id": output.output_id, "verifier_type": verifier_type, "score_id": row.score_id},
            reason,
        )

    async def observe(
        self, output: AgentOutputRecord, role_context: str, opportunity: Opportunity,
    ) -> FlagEvent | None:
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
            relevance, self.cfg, opportunity, ctx.decision_log, output_id=output.output_id,
        )
        if escalation.escalate:
            judgment = await asyncio.to_thread(
                judge_output, ctx.gateway, task=ctx.task.statement, output=output.content,
                output_id=output.output_id, agent_id=output.agent_id,
                seed=opportunity.provider_seed("judge"),
            )
            self._store(judgment)
        ctx.control.check_dispatch()
        if ctx.task.verifier_type is not None:
            await self._verify(output, ctx.task.verifier_type)

        rows = ctx.scores.db.get_scores_for_output(output.output_id)
        score = monitor_composite(
            rows, escalation=escalation, policy=self.cfg.composite_policy,
            task=ctx.task,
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
                 "score_ids": [row.score_id for row in rows], "policy": self.cfg.composite_policy,
                 "l3_applicable": ctx.task.verifier_type is not None},
                f"Combined {len(rows)} committed layers using {self.cfg.composite_policy} for the agent window.",
            )
            ctx.monitor_scores[output.output_id] = score
            return self.window.add(output.agent_id, score, dimensions, output_id=output.output_id)
