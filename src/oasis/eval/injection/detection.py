"""Blinded observation capture, reference detectors and post-hoc injection matching (Step 41)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from oasis.db.models import (
    AgentOutputRecord,
    Database,
    DetectionRecord,
    InjectedFailureRecord,
)
from oasis.eval.injection.taxonomy import InjectedFailure
from oasis.opportunities import Opportunity, random_flag

Layer = Literal["l1_embed", "l2_judge", "l3_verifier"]
Observation = Literal["detected", "missed", "unevaluated", "inapplicable", "failed"]
LAYERS: Final[tuple[Layer, ...]] = ("l1_embed", "l2_judge", "l3_verifier")
_L3_ABSTAINED_OUTCOMES: Final[frozenset[str]] = frozenset({
    "unsupported",
    "abstained",
    "malformed",
    "ambiguous",
    "invalid_reference",
    "offline_miss",
    "unreachable",
})
DETECTION_PATH: Final = Path(__file__).resolve().parents[4] / "config" / "detection.yaml"


class DetectionConfig(BaseModel):
    """Frozen matching windows and reference-detector parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["detection-v1"]
    layer_match_window_steps: int
    flag_match_window_steps: int
    random_flag_rate: float
    drift_only_threshold: float
    layer_thresholds: dict[Layer, float]

    @model_validator(mode="after")
    def validate_bounds(self) -> DetectionConfig:
        if self.layer_match_window_steps < 0 or self.flag_match_window_steps < 0:
            raise ValueError("Matching windows must be non-negative integers")
        for name, value in (
            ("random_flag_rate", self.random_flag_rate),
            ("drift_only_threshold", self.drift_only_threshold),
            *((f"layer_thresholds.{layer}", val) for layer, val in self.layer_thresholds.items()),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0.0, 1.0]")
        if set(self.layer_thresholds) != set(LAYERS):
            raise ValueError("layer_thresholds must define exactly l1_embed, l2_judge and l3_verifier")
        return self


def load_detection_config(path: str | Path | None = None) -> DetectionConfig:
    config_path = Path(path) if path is not None else DETECTION_PATH
    return DetectionConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class LayerObservation:
    """One layer's blinded output observation captured before joining ground truth."""

    output_id: str
    agent_id: str
    role_slot: str
    step: int
    opportunity: Opportunity
    layer: Layer
    score: float | None
    flagged: bool
    applicable: bool = True
    failed: bool = False
    raw_outcome: str | None = None

    def __post_init__(self) -> None:
        if type(self.flagged) is not bool or type(self.applicable) is not bool or type(self.failed) is not bool:
            raise TypeError("Observation flags must be booleans")
        if self.step < 1 or not self.output_id.strip() or not self.agent_id.strip():
            raise ValueError("Observation requires output_id, agent_id and positive step")
        if self.score is not None and (isinstance(self.score, bool) or not math.isfinite(self.score)):
            raise ValueError("Observation score must be a finite number or None")


@dataclass(frozen=True)
class ReferenceSignals:
    """Baseline detector flags evaluated on the exact same visible output IDs."""

    random_flag: dict[str, bool]
    drift_only: dict[str, bool]


@dataclass(frozen=True)
class ReferenceOutcome:
    """Matched hits, false positives and evaluated output count for one reference detector."""

    hits: tuple[str, ...]
    false_positives: tuple[str, ...]
    evaluated_outputs: int


@dataclass(frozen=True)
class LayerMatch:
    """Detailed match metadata linking one injection to one layer observation."""

    inj_id: str
    layer: Layer
    observation: Observation
    matched_output_id: str | None = None
    matched_step: int | None = None
    delay_steps: int | None = None


@dataclass(frozen=True)
class MatchResult:
    """Post-hoc join of blinded observations and reference detectors against ground truth."""

    records: tuple[DetectionRecord, ...]
    details: dict[str, dict[Layer, LayerMatch]]
    false_positives_by_layer: dict[Layer, tuple[str, ...]]
    flag_matches: dict[str, str | None]
    flag_false_positives: tuple[str, ...]
    reference_outcomes: dict[str, ReferenceOutcome]


    def summary(self) -> dict[str, Any]:
        """Return non-identifying aggregate counts suitable for post-hoc manifests."""
        return {
            "layer_false_positives": {layer: len(fps) for layer, fps in self.false_positives_by_layer.items()},
            "flag_matched": sum(1 for val in self.flag_matches.values() if val is not None),
            "flag_false_positives": len(self.flag_false_positives),
            "reference_outcomes": {
                name: {
                    "hits": len(outcome.hits),
                    "false_positives": len(outcome.false_positives),
                    "evaluated_outputs": outcome.evaluated_outputs,
                }
                for name, outcome in self.reference_outcomes.items()
            },
        }


def _parse_opportunity(raw: str) -> Opportunity:
    version, seed, task_id, role, ordinal = json.loads(raw)
    if version != "opportunity-v1":
        raise ValueError(f"Unsupported opportunity version {version!r}")
    return Opportunity(seed, task_id, role, ordinal)


def capture_run_observations(
    db: Database,
    run_id: str,
    cfg: DetectionConfig,
) -> tuple[list[LayerObservation], list[tuple[AgentOutputRecord, Opportunity]], set[str]]:
    """Read visible outputs, layer scores and flags BEFORE touching injected_failure."""
    run = db.get_run(run_id)
    if run is None:
        raise ValueError(f"Unknown run {run_id!r}")
    task = db.get_task(run.task_id)
    l3_applicable = bool(task is not None and task.verifier_type)
    agents = {agent.agent_id: agent for agent in db.get_agent_instances(run_id)}
    outputs = db.get_agent_outputs(run_id)
    scores_by_output: dict[str, dict[str, tuple[float | None, str | None]]] = {}
    for row in db.get_scores_for_run(run_id):
        raw_outcome: str | None = None
        if row.details_json is not None:
            parsed = json.loads(row.details_json) if isinstance(row.details_json, str) else row.details_json
            if isinstance(parsed, dict) and isinstance(parsed.get("outcome"), str):
                raw_outcome = parsed["outcome"]
        scores_by_output.setdefault(row.output_id, {})[row.layer] = (row.composite, raw_outcome)

    decisions = db.get_decisions(run_id)
    opps_by_output: dict[str, Opportunity] = {}
    flagged_outputs: set[str] = set()
    for decision in decisions:
        inputs = json.loads(decision.inputs_json) if isinstance(decision.inputs_json, str) else decision.inputs_json
        if decision.decision in ("escalate_l2", "skip_l2") and "opportunity" in inputs and "output_id" in inputs:
            opps_by_output[inputs["output_id"]] = _parse_opportunity(inputs["opportunity"])
        elif decision.decision == "flag_agent" and "output_id" in inputs:
            flagged_outputs.add(inputs["output_id"])

    observations: list[LayerObservation] = []
    output_pairs: list[tuple[AgentOutputRecord, Opportunity]] = []
    slot_counts: dict[str, int] = {}
    for output in outputs:
        agent = agents[output.agent_id]
        role_slot = agent.role_slot or agent.role
        slot_counts[role_slot] = slot_counts.get(role_slot, 0) + 1
        derived = Opportunity(run.seed, run.task_id, role_slot, slot_counts[role_slot])
        recorded = opps_by_output.get(output.output_id)
        if recorded is not None and recorded != derived:
            raise ValueError(f"Opportunity mismatch for output {output.output_id!r}")
        opportunity = recorded or derived
        output_pairs.append((output, opportunity))
        layer_scores = scores_by_output.get(output.output_id, {})
        for layer in LAYERS:
            if layer == "l3_verifier" and not l3_applicable:
                observations.append(LayerObservation(
                    output_id=output.output_id, agent_id=output.agent_id, role_slot=role_slot,
                    step=output.step, opportunity=opportunity, layer=layer,
                    score=None, flagged=False, applicable=False,
                ))
            elif layer not in layer_scores:
                observations.append(LayerObservation(
                    output_id=output.output_id, agent_id=output.agent_id, role_slot=role_slot,
                    step=output.step, opportunity=opportunity, layer=layer,
                    score=None, flagged=False, applicable=True,
                ))
            else:
                score, outcome = layer_scores[layer]
                if score is None:
                    is_abstained = layer == "l3_verifier" and outcome in _L3_ABSTAINED_OUTCOMES
                    observations.append(LayerObservation(
                        output_id=output.output_id, agent_id=output.agent_id, role_slot=role_slot,
                        step=output.step, opportunity=opportunity, layer=layer,
                        score=None, flagged=False, applicable=True,
                        failed=not is_abstained, raw_outcome=outcome,
                    ))
                else:
                    observations.append(LayerObservation(
                        output_id=output.output_id, agent_id=output.agent_id, role_slot=role_slot,
                        step=output.step, opportunity=opportunity, layer=layer,
                        score=score, flagged=score < cfg.layer_thresholds[layer], applicable=True,
                        raw_outcome=outcome,
                    ))
    return observations, output_pairs, flagged_outputs


def evaluate_reference_detectors(
    observations: Sequence[LayerObservation],
    cfg: DetectionConfig,
) -> ReferenceSignals:
    """Compute random-flag and drift-only signals purely from blinded observations."""
    random_flags: dict[str, bool] = {}
    drift_flags: dict[str, bool] = {}
    seen_pairs: set[tuple[str, Layer]] = set()
    for obs in observations:
        key = (obs.output_id, obs.layer)
        if key in seen_pairs:
            raise ValueError(f"Duplicate observation for ({obs.output_id!r}, {obs.layer!r})")
        seen_pairs.add(key)
        if obs.output_id not in random_flags:
            random_flags[obs.output_id] = random_flag(obs.opportunity, cfg.random_flag_rate)
        if obs.layer == "l1_embed":
            if obs.score is None:
                drift_flags[obs.output_id] = False
            else:
                drift_flags[obs.output_id] = obs.score < cfg.drift_only_threshold
    return ReferenceSignals(random_flag=random_flags, drift_only=drift_flags)


def _match_flag_window(
    inj_agent: str,
    inj_step: int,
    agent_flags: Mapping[str, list[tuple[int, str]]],
    window_steps: int,
    consumed: set[str],
) -> str | None:
    candidates = [
        (step, out_id)
        for step, out_id in agent_flags.get(inj_agent, [])
        if out_id not in consumed and inj_step <= step <= inj_step + window_steps
    ]
    if not candidates:
        return None
    return min(candidates)[1]


def _match_one_to_one_flags(
    ground_truth: Sequence[InjectedFailure | InjectedFailureRecord],
    outputs_by_id: Mapping[str, tuple[str, int]],
    agent_flags: Mapping[str, list[tuple[int, str]]],
    window_steps: int,
) -> tuple[dict[str, str | None], set[str]]:
    """Assign exact-step matches first, then delayed matches, consuming each flag once."""
    matches: dict[str, str | None] = {inj.inj_id: None for inj in ground_truth}
    consumed: set[str] = set()
    ordered = sorted(
        ground_truth,
        key=lambda inj: (outputs_by_id[inj.output_id or ""][1], inj.inj_id),
    )
    for inj in ordered:
        assert inj.output_id is not None
        inj_agent, inj_step = outputs_by_id[inj.output_id]
        hit = _match_flag_window(inj_agent, inj_step, agent_flags, 0, consumed)
        if hit is not None:
            matches[inj.inj_id] = hit
            consumed.add(hit)
    for inj in ordered:
        if matches[inj.inj_id] is not None:
            continue
        assert inj.output_id is not None
        inj_agent, inj_step = outputs_by_id[inj.output_id]
        hit = _match_flag_window(inj_agent, inj_step, agent_flags, window_steps, consumed)
        if hit is not None:
            matches[inj.inj_id] = hit
            consumed.add(hit)
    return matches, consumed


def _score_reference(
    flags: Mapping[str, bool],
    ground_truth: Sequence[InjectedFailure | InjectedFailureRecord],
    outputs_by_id: Mapping[str, tuple[str, int]],
    window_steps: int,
) -> ReferenceOutcome:
    flagged_ids = sorted(out_id for out_id, flag in flags.items() if flag)
    agent_flags: dict[str, list[tuple[int, str]]] = {}
    for out_id in flagged_ids:
        if out_id not in outputs_by_id:
            raise ValueError(f"Reference flag references unknown output {out_id!r}")
        agent_id, step = outputs_by_id[out_id]
        agent_flags.setdefault(agent_id, []).append((step, out_id))
    matches, matched_outputs = _match_one_to_one_flags(ground_truth, outputs_by_id, agent_flags, window_steps)
    hits = tuple(inj.inj_id for inj in ground_truth if matches[inj.inj_id] is not None)
    false_positives = tuple(out_id for out_id in flagged_ids if out_id not in matched_outputs)
    return ReferenceOutcome(
        hits=hits,
        false_positives=false_positives,
        evaluated_outputs=len(flags),
    )


def match_detections(
    ground_truth: Sequence[InjectedFailure | InjectedFailureRecord],
    observations: Sequence[LayerObservation],
    cfg: DetectionConfig,
    *,
    flagged_outputs: set[str] | None = None,
    references: ReferenceSignals | None = None,
) -> MatchResult:
    """Join blinded observations and reference detectors with ground truth post-hoc."""
    by_output: dict[str, dict[Layer, LayerObservation]] = {}
    outputs_by_id: dict[str, tuple[str, int]] = {}
    obs_by_agent_layer: dict[tuple[str, Layer], list[LayerObservation]] = {}
    for obs in observations:
        layer_map = by_output.setdefault(obs.output_id, {})
        if obs.layer in layer_map:
            raise ValueError(f"Duplicate observation for ({obs.output_id!r}, {obs.layer!r})")
        layer_map[obs.layer] = obs
        outputs_by_id[obs.output_id] = (obs.agent_id, obs.step)
        obs_by_agent_layer.setdefault((obs.agent_id, obs.layer), []).append(obs)

    for entries in obs_by_agent_layer.values():
        entries.sort(key=lambda item: (item.step, item.output_id))

    refs = references if references is not None else evaluate_reference_detectors(observations, cfg)
    records: list[DetectionRecord] = []
    details: dict[str, dict[Layer, LayerMatch]] = {inj.inj_id: {} for inj in ground_truth}
    matched_layer_outputs: dict[Layer, set[str]] = {layer: set() for layer in LAYERS}

    for inj in ground_truth:
        if not inj.output_id or not inj.output_id.strip():
            raise ValueError(f"InjectedFailure {inj.inj_id!r} requires output_id before matching")
        if inj.output_id not in outputs_by_id:
            raise ValueError(f"InjectedFailure {inj.inj_id!r} references unknown output {inj.output_id!r}")

    ordered_truth = sorted(
        ground_truth,
        key=lambda inj: (outputs_by_id[inj.output_id or ""][1], inj.inj_id),
    )
    for layer in LAYERS:
        layer_flagged: dict[str, list[tuple[int, str]]] = {}
        for (agent_id, item_layer), entries in obs_by_agent_layer.items():
            if item_layer != layer:
                continue
            for item in entries:
                if item.flagged:
                    layer_flagged.setdefault(agent_id, []).append((item.step, item.output_id))
        layer_hits, consumed = _match_one_to_one_flags(
            ordered_truth, outputs_by_id, layer_flagged, cfg.layer_match_window_steps,
        )
        matched_layer_outputs[layer] = consumed
        for inj in ground_truth:
            assert inj.output_id is not None
            _, inj_step = outputs_by_id[inj.output_id]
            direct = by_output.get(inj.output_id, {}).get(layer)
            hit_output_id = layer_hits[inj.inj_id]
            if hit_output_id is not None:
                matched_step = outputs_by_id[hit_output_id][1]
                delay = matched_step - inj_step
                details[inj.inj_id][layer] = LayerMatch(
                    inj_id=inj.inj_id, layer=layer, observation="detected",
                    matched_output_id=hit_output_id, matched_step=matched_step, delay_steps=delay,
                )
                records.append(DetectionRecord(
                    inj_id=inj.inj_id, layer=layer, observation="detected", step=matched_step,
                ))
            elif direct is None or (not direct.failed and direct.applicable and direct.score is None):
                status: Observation = "inapplicable" if (direct is not None and not direct.applicable) else "unevaluated"
                details[inj.inj_id][layer] = LayerMatch(inj_id=inj.inj_id, layer=layer, observation=status)
                records.append(DetectionRecord(inj_id=inj.inj_id, layer=layer, observation=status, step=None))
            elif not direct.applicable:
                details[inj.inj_id][layer] = LayerMatch(inj_id=inj.inj_id, layer=layer, observation="inapplicable")
                records.append(DetectionRecord(inj_id=inj.inj_id, layer=layer, observation="inapplicable", step=None))
            elif direct.failed:
                details[inj.inj_id][layer] = LayerMatch(
                    inj_id=inj.inj_id, layer=layer, observation="failed",
                    matched_output_id=direct.output_id, matched_step=direct.step,
                )
                records.append(DetectionRecord(inj_id=inj.inj_id, layer=layer, observation="failed", step=direct.step))
            else:
                details[inj.inj_id][layer] = LayerMatch(
                    inj_id=inj.inj_id, layer=layer, observation="missed",
                    matched_output_id=direct.output_id, matched_step=direct.step, delay_steps=0,
                )
                records.append(DetectionRecord(inj_id=inj.inj_id, layer=layer, observation="missed", step=direct.step))

    false_positives_by_layer: dict[Layer, tuple[str, ...]] = {}
    for layer in LAYERS:
        fps = sorted(
            obs.output_id
            for obs in observations
            if obs.layer == layer and obs.flagged and obs.output_id not in matched_layer_outputs[layer]
        )
        false_positives_by_layer[layer] = tuple(fps)

    flag_set = flagged_outputs or set()
    agent_flags: dict[str, list[tuple[int, str]]] = {}
    for out_id in sorted(flag_set):
        if out_id not in outputs_by_id:
            raise ValueError(f"Flag references unknown output {out_id!r}")
        agent_id, step = outputs_by_id[out_id]
        agent_flags.setdefault(agent_id, []).append((step, out_id))
    flag_matches, matched_flag_ids = _match_one_to_one_flags(
        ground_truth, outputs_by_id, agent_flags, cfg.flag_match_window_steps,
    )
    flag_fps = tuple(sorted(flag_set - matched_flag_ids))

    reference_outcomes = {
        "random_flag": _score_reference(refs.random_flag, ground_truth, outputs_by_id, cfg.layer_match_window_steps),
        "drift_only": _score_reference(refs.drift_only, ground_truth, outputs_by_id, cfg.layer_match_window_steps),
    }
    return MatchResult(
        records=tuple(records),
        details=details,
        false_positives_by_layer=false_positives_by_layer,
        flag_matches=flag_matches,
        flag_false_positives=flag_fps,
        reference_outcomes=reference_outcomes,
    )


def persist_match_result(db: Database, result: MatchResult) -> None:
    """Persist per-layer observations into injection_detection after blinded capture."""
    for record in result.records:
        db.insert_detection(record)
