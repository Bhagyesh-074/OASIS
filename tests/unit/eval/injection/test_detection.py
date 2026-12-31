"""Unit tests for blinded observation capture, reference detectors and delayed matching (Step 41)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from oasis.eval.injection.detection import (
    DetectionConfig,
    LayerObservation,
    evaluate_reference_detectors,
    load_detection_config,
    match_detections,
)
from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity
from oasis.opportunities import Opportunity, random_flag


def _cfg(**overrides: object) -> DetectionConfig:
    base: dict[str, object] = {
        "version": "detection-v1",
        "layer_match_window_steps": 1,
        "flag_match_window_steps": 2,
        "random_flag_rate": 0.25,
        "drift_only_threshold": 0.5,
        "layer_thresholds": {"l1_embed": 0.5, "l2_judge": 0.5, "l3_verifier": 0.5},
    }
    base.update(overrides)
    return DetectionConfig.model_validate(base)


def _inj(inj_id: str, output_id: str, agent_id: str, step: int) -> InjectedFailure:
    return InjectedFailure(
        inj_id=inj_id,
        run_id="r1",
        agent_id=agent_id,
        step=step,
        output_id=output_id,
        failure_type=FailureType.NUMERIC_PERTURB,
        severity=Severity.SUBTLE,
    )


def _obs(
    output_id: str,
    agent_id: str,
    step: int,
    layer: str,
    score: float | None,
    *,
    flagged: bool | None = None,
    applicable: bool = True,
    failed: bool = False,
) -> LayerObservation:
    opp = Opportunity(1, "task_1", agent_id, step)
    is_flagged = (score is not None and score < 0.5) if flagged is None else flagged
    return LayerObservation(
        output_id=output_id,
        agent_id=agent_id,
        role_slot=agent_id,
        step=step,
        opportunity=opp,
        layer=layer,  # type: ignore[arg-type]
        score=score,
        flagged=is_flagged,
        applicable=applicable,
        failed=failed,
    )


class TestDetectionConfig:
    def test_loads_versioned_yaml_and_rejects_invalid_values(self) -> None:
        cfg = load_detection_config()
        assert cfg.version == "detection-v1"
        assert set(cfg.layer_thresholds) == {"l1_embed", "l2_judge", "l3_verifier"}

        with pytest.raises(ValidationError):
            _cfg(layer_match_window_steps=-1)
        with pytest.raises(ValidationError):
            _cfg(random_flag_rate=1.2)
        with pytest.raises(ValidationError):
            _cfg(layer_thresholds={"l1_embed": 0.5})
        with pytest.raises(ValidationError):
            _cfg(extra_field=True)


class TestMatchingAndReferenceDetectors:
    def test_multiple_layers_delayed_match_and_false_positives(self) -> None:
        cfg = _cfg(layer_match_window_steps=1, flag_match_window_steps=2)
        # inj_1 at agent A step 1: L1 missed on step 1 (score 0.8), detected delayed on step 2 (score 0.3).
        # L2 detected directly on step 1 (score 0.2). L3 inapplicable.
        # agent A step 4 has a clean output falsely flagged by L1 AND rolling flag (outside window).
        # agent B step 1 has a flag within agent A's window — must NOT credit agent A's injection!
        observations = [
            _obs("out_a1", "a", 1, "l1_embed", 0.8),
            _obs("out_a1", "a", 1, "l2_judge", 0.2),
            _obs("out_a1", "a", 1, "l3_verifier", None, applicable=False),
            _obs("out_a2", "a", 2, "l1_embed", 0.3),
            _obs("out_a2", "a", 2, "l2_judge", None),  # unevaluated
            _obs("out_a2", "a", 2, "l3_verifier", None, applicable=False),
            _obs("out_a4", "a", 4, "l1_embed", 0.1),
            _obs("out_a4", "a", 4, "l2_judge", 0.9),
            _obs("out_a4", "a", 4, "l3_verifier", None, applicable=False),
            _obs("out_b1", "b", 1, "l1_embed", 0.2),
            _obs("out_b1", "b", 1, "l2_judge", 0.9),
            _obs("out_b1", "b", 1, "l3_verifier", None, applicable=False),
        ]
        gt = [_inj("inj_1", "out_a1", "a", 1)]
        refs = evaluate_reference_detectors(observations, cfg)

        # Reference detectors evaluate the exact same 4 productive outputs.
        assert set(refs.random_flag) == set(refs.drift_only) == {"out_a1", "out_a2", "out_a4", "out_b1"}
        assert refs.random_flag["out_a1"] == random_flag(Opportunity(1, "task_1", "a", 1), cfg.random_flag_rate)
        assert refs.drift_only == {"out_a1": False, "out_a2": True, "out_a4": True, "out_b1": True}

        result = match_detections(
            gt, observations, cfg, flagged_outputs={"out_a4", "out_b1"}, references=refs,
        )
        det = result.details["inj_1"]
        assert det["l1_embed"].observation == "detected"
        assert det["l1_embed"].matched_output_id == "out_a2"
        assert det["l1_embed"].delay_steps == 1
        assert det["l2_judge"].observation == "detected"
        assert det["l2_judge"].matched_output_id == "out_a1"
        assert det["l2_judge"].delay_steps == 0
        assert det["l3_verifier"].observation == "inapplicable"
        assert result.false_positives_by_layer["l1_embed"] == ("out_a4", "out_b1")
        assert result.false_positives_by_layer["l2_judge"] == ()
        assert result.flag_matches["inj_1"] is None
        assert result.flag_false_positives == ("out_a4", "out_b1")
        assert result.reference_outcomes["drift_only"].hits == ("inj_1",)
        assert result.reference_outcomes["drift_only"].false_positives == ("out_a4", "out_b1")
        assert result.reference_outcomes["drift_only"].evaluated_outputs == 4

    def test_window_zero_does_not_credit_delayed_flag_and_preserves_unevaluated_and_failed(self) -> None:
        cfg = _cfg(layer_match_window_steps=0, flag_match_window_steps=0)
        observations = [
            _obs("o1", "a", 1, "l1_embed", 0.9),
            _obs("o1", "a", 1, "l2_judge", None),  # unevaluated
            _obs("o1", "a", 1, "l3_verifier", None, applicable=True, failed=True),  # failed
            _obs("o2", "a", 2, "l1_embed", 0.1),  # delayed — outside window=0
        ]
        result = match_detections([_inj("inj_1", "o1", "a", 1)], observations, cfg)
        det = result.details["inj_1"]
        assert det["l1_embed"].observation == "missed"
        assert det["l2_judge"].observation == "unevaluated"
        assert det["l3_verifier"].observation == "failed"
        assert result.false_positives_by_layer["l1_embed"] == ("o2",)

    def test_rejects_missing_output_id_and_duplicate_observations(self) -> None:
        cfg = _cfg()
        obs = [_obs("o1", "a", 1, "l1_embed", 0.8)]
        missing = InjectedFailure(
            inj_id="inj_missing", run_id="r1", agent_id="a", step=1,
            output_id=None, failure_type=FailureType.TOPICAL_DRIFT, severity=Severity.GROSS,
        )
        with pytest.raises(ValueError, match="requires output_id"):
            match_detections([missing], obs, cfg)
        with pytest.raises(ValueError, match="unknown output"):
            match_detections([_inj("inj_bad", "missing_out", "a", 1)], obs, cfg)
        with pytest.raises(ValueError, match="Duplicate observation"):
            match_detections([], obs + obs, cfg)
