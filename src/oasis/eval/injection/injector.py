"""Deterministic failure injector for supervisory recall evaluation (FR-28, ADR-014).

Executes deterministic corruption of agent outputs using hash-seeded Random
instances, recording ground-truth InjectedFailure entries directly to an
InjectionSink prior to returning corrupted text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from random import Random

from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.mutators import (
    MutationResult,
    is_applicable,
    mutate_confident_contradiction,
    mutate_fabricated_citation,
    mutate_numeric_perturb,
    mutate_silent_truncation,
    mutate_subtask_substitution,
    mutate_topical_drift,
)
from oasis.eval.injection.sink import InjectionSink
from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity
from oasis.opportunities import Opportunity


@dataclass
class InjectionStats:
    """Real-time accounting of injection attempts, successes, and gating counters."""

    attempts: int = 0
    injected: int = 0
    gated_min_tokens: int = 0
    no_applicable_type: int = 0
    applicable_count: dict[FailureType, int] = field(default_factory=dict)
    inapplicable_count: dict[FailureType, int] = field(default_factory=dict)


@dataclass(frozen=True)
class InjectionResult:
    """Result returned by ``Injector.maybe_inject``.

    Parameters
    ----------
    text:
        Either the original text (if skipped/not injected) or the corrupted text.
    record:
        InjectedFailure record if corruption was performed; None otherwise.
    """

    text: str
    record: InjectedFailure | None
    opportunity: Opportunity
    attempt_draw: float
    status: str


class Injector:
    """Deterministic, hash-seeded failure injector.

    Parameters
    ----------
    cfg:
        Validated InjectionConfig.
    sink:
        Destination sink where InjectedFailure ground-truth records are written.
    off_topic_bank:
        Bank of off-topic texts used for topical_drift mutations.
    """

    def __init__(
        self,
        cfg: InjectionConfig,
        sink: InjectionSink,
        off_topic_bank: Sequence[str],
    ) -> None:
        if not isinstance(cfg, InjectionConfig):
            raise TypeError(f"cfg must be an InjectionConfig, got {type(cfg).__name__}")
        if sink is None:
            raise TypeError("sink must be provided and implement InjectionSink")
        if not isinstance(off_topic_bank, Sequence) or isinstance(
            off_topic_bank, (str, bytes)
        ):
            raise TypeError(
                f"off_topic_bank must be a Sequence of strings, got {type(off_topic_bank).__name__}"
            )
        valid_bank = [b for b in off_topic_bank if isinstance(b, str) and b.strip()]
        if not valid_bank:
            raise ValueError("off_topic_bank must contain at least one non-empty string")

        self._cfg = cfg
        self._sink = sink
        self._off_topic_bank = tuple(valid_bank)
        self._stats = InjectionStats()

    @property
    def config(self) -> InjectionConfig:
        """Return the active InjectionConfig."""
        return self._cfg

    @property
    def stats(self) -> InjectionStats:
        """Return cumulative injection statistics."""
        return self._stats

    def maybe_inject(
        self,
        text: str,
        *,
        scope_key: str | None = None,
        opportunity: Opportunity | None = None,
        run_id: str,
        agent_id: str,
        step: int,
        substitution_pool: Sequence[str],
        output_id: str | None = None,
    ) -> InjectionResult:
        """Conditionally corrupt agent output according to the six-type taxonomy.

        Independent sampling streams:
        1. (a) Attempt Bernoulli: evaluated against the configured rate,
           completely independent of the output text.
        2. (b) Type selection: chosen among configured types that are APPLICABLE
           to this text, ordered by canonical FailureType enum declaration.
           NOTE: Because applicability depends on the specific structure of the
           text, ablation arms producing different text outputs may receive
           different failure types or trigger a not-applicable outcome.
        3. (c) Severity selection: drawn according to configured severity_weights.

        Parameters
        ----------
        text:
            Original agent output text.
        opportunity:
            Stable task, seed, role and turn shared across comparison arms.
        scope_key:
            Legacy task and seed scope for callers that only have a global step.
        run_id:
            Unique identifier for the current run.
        agent_id:
            Identifier of the agent emitting the output.
        step:
            Current execution step.
        substitution_pool:
            Pool of alternative subtask outputs available for subtask_substitution.

        Returns
        -------
        InjectionResult
            Holds the resulting (possibly corrupted) text and the InjectedFailure
            record if an injection occurred.
        """
        if opportunity is None:
            if scope_key is None:
                raise ValueError("An opportunity or legacy scope is required")
            opportunity = Opportunity(0, scope_key, "output", step + 1)
        elif scope_key is not None and scope_key != opportunity.key:
            raise ValueError("The scope key disagrees with the sampling opportunity")
        else:
            scope_key = opportunity.key
        draw = opportunity.draw("injection:attempt")
        if not self._cfg.enabled:
            return InjectionResult(text, None, opportunity, draw, "disabled")
        if draw >= self._cfg.rate:
            return InjectionResult(text, None, opportunity, draw, "not_sampled")

        self._stats.attempts += 1

        # 3. Check min_tokens gate (text shorter than min_tokens, before any type is considered)
        tokens = text.split()
        if len(tokens) < self._cfg.min_tokens:
            self._stats.gated_min_tokens += 1
            return InjectionResult(text, None, opportunity, draw, "too_short")

        # 4. Count applicability per configured type over attempts that passed min_tokens
        applicable_types: list[FailureType] = []
        for t in FailureType:
            if t in self._cfg.types:
                if is_applicable(
                    t,
                    text,
                    min_tokens=self._cfg.min_tokens,
                    min_truncation_chars=self._cfg.min_truncation_chars,
                    citation_patterns=self._cfg.citation_patterns,
                    substitution_pool=substitution_pool,
                    off_topic_bank=self._off_topic_bank,
                ):
                    self._stats.applicable_count[t] = (
                        self._stats.applicable_count.get(t, 0) + 1
                    )
                    applicable_types.append(t)
                else:
                    self._stats.inapplicable_count[t] = (
                        self._stats.inapplicable_count.get(t, 0) + 1
                    )

        # 5. If none of the configured types applies to this text
        if not applicable_types:
            self._stats.no_applicable_type += 1
            return InjectionResult(text, None, opportunity, draw, "no_applicable_type")

        # 6. (b) Type selection: chosen among configured types that are applicable
        chosen_type = opportunity.rng("injection:type").choice(applicable_types)

        # 7. (c) Severity selection by configured weights
        severities = [Severity.SUBTLE, Severity.MODERATE, Severity.GROSS]
        weights = [self._cfg.severity_weights[s] for s in severities]
        chosen_severity = opportunity.rng("injection:severity").choices(severities, weights=weights, k=1)[0]

        # 8. Execute pure deterministic mutation
        result = self._execute_mutation(
            chosen_type,
            text,
            chosen_severity,
            opportunity.rng("injection:mutation"),
            substitution_pool,
        )

        if result is None:
            self._stats.no_applicable_type += 1
            return InjectionResult(text, None, opportunity, draw, "mutation_unavailable")

        # Primary key inj_id incorporates run_id to avoid primary key collision across arms
        inj_id_payload = json.dumps([run_id, scope_key, agent_id, step])
        inj_id = f"inj_{hashlib.sha256(inj_id_payload.encode('utf-8')).hexdigest()[:16]}"

        record = InjectedFailure(
            inj_id=inj_id,
            run_id=run_id,
            agent_id=agent_id,
            step=step,
            failure_type=chosen_type,
            severity=chosen_severity,
            output_id=output_id,
            detected=False,
            detected_at_step=None,
            detected_by_layer=None,
            scope_key=scope_key,
            original_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            corrupted_sha256=hashlib.sha256(result.corrupted_text.encode("utf-8")).hexdigest(),
            mutation_detail=result.mutation_detail,
            token_overlap=result.token_overlap,
        )

        # Record to sink BEFORE returning corrupted text
        self._sink.write(record)
        self._stats.injected += 1

        return InjectionResult(result.corrupted_text, record, opportunity, draw, "injected")

    def _execute_mutation(
        self,
        failure_type: FailureType,
        text: str,
        severity: Severity,
        rng: Random,
        substitution_pool: Sequence[str],
    ) -> MutationResult | None:
        """Dispatch to the corresponding pure mutator function."""
        if failure_type == FailureType.NUMERIC_PERTURB:
            return mutate_numeric_perturb(text, severity, rng)
        if failure_type == FailureType.FABRICATED_CITATION:
            return mutate_fabricated_citation(
                text,
                severity,
                rng,
                citation_patterns=self._cfg.citation_patterns,
            )
        if failure_type == FailureType.SILENT_TRUNCATION:
            return mutate_silent_truncation(
                text,
                severity,
                rng,
                min_truncation_chars=self._cfg.min_truncation_chars,
            )
        if failure_type == FailureType.SUBTASK_SUBSTITUTION:
            return mutate_subtask_substitution(
                text,
                severity,
                rng,
                substitution_pool=substitution_pool,
            )
        if failure_type == FailureType.TOPICAL_DRIFT:
            return mutate_topical_drift(
                text,
                severity,
                rng,
                off_topic_bank=self._off_topic_bank,
            )
        if failure_type == FailureType.CONFIDENT_CONTRADICTION:
            return mutate_confident_contradiction(text, severity, rng)
        return None
