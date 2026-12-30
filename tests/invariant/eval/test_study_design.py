"""Check the registered study independently of the runner's current implementation."""

from itertools import product

import pytest
from pydantic import ValidationError

from oasis.bench.population import frozen_manifest
from oasis.eval.final_scoring import POLICY
from oasis.eval.oracle_sweep import OracleSweepConfig
from oasis.eval.study_design import Design, load_design


def test_registered_population_and_references() -> None:
    design = load_design()
    oracle = OracleSweepConfig()
    assert {name: arm.switches for name, arm in design.factorial.items()} == {
        "vanilla_fixed": (False, False, False),
        "tce_only": (True, False, False),
        "rbe_only": (False, True, False),
        "tce_rbe": (True, True, False),
        "rtpm_re": (False, False, True),
        "tce_rtpm_re": (True, False, True),
        "rbe_rtpm_re": (False, True, True),
        "full": (True, True, True),
    }
    assert design.score_policy == POLICY
    assert design.seeds == oracle.seeds
    assert design.oracle_sizes == oracle.k_values and design.oracle_tolerance == oracle.tolerance
    tasks = [row.task_id for row in frozen_manifest().tasks if row.split == "eval"]
    assert len(set(tasks)) == len(tasks) == 75
    assert len(set(product(tasks, design.seeds, design.factorial))) == 1800
    assert len(set(product(tasks, design.seeds, design.oracle_sizes))) == 1125
    assert design.comparisons == {
        "H1": {"condition": "full", "reference": "vanilla_fixed", "oracle": True, "relative_quality_floor": 0.95},
        "H2": {"condition": "full", "reference": "vanilla_fixed", "compliant_completion_floor": 0.9},
        "H3": {"condition": "monitor_only", "references": ["random_flag", "drift_only"], "recall_floor": 0.7},
        "H4": {"condition": "full", "reference": "tce_rbe_monitor", "follow_up_outputs": 3},
        "H5": {"condition": "full", "reference": "full", "memory": "warm", "reference_memory": "cold", "oracle": True},
        "H6": {"condition": "full", "reference": "vanilla_fixed", "compute_ms_limit": 500, "token_share_limit": 0.15},
    }
    assert design.exploratory["planner"]["arm"] == "tce_only"
    assert design.exploratory["boundary"]["framework"] == "autogen"
    assert design.controls["monitor_only"].monitoring and not design.controls["monitor_only"].replacement


def test_interactions_recover_known_coefficients() -> None:
    design = load_design()
    values = {}
    for name, arm in design.factorial.items():
        s, b, i = arm.switches
        values[name] = 10 + s + 2 * b + 3 * i + 4 * s * b + 5 * s * i + 6 * b * i - 2 * s * b * i
    assert design.interaction(values, ("sizing", "adaptation")) == 3
    assert design.interaction(values, ("sizing", "intervention")) == 4
    assert design.interaction(values, ("adaptation", "intervention")) == 5
    assert design.interaction(values, ("sizing", "adaptation", "intervention")) == -2
    values["rtpm_re"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        design.interaction(values, ("sizing", "adaptation"))
    values.pop("rtpm_re")
    with pytest.raises(ValueError, match="all eight"):
        design.interaction(values, ("sizing", "adaptation"))


@pytest.mark.parametrize("arm", ["rtpm_re", "rbe_rtpm_re", "tce_rtpm_re"])
def test_missing_or_passive_intervention_cannot_fill_a_cell(arm: str) -> None:
    raw = load_design().model_dump()
    raw["factorial"][arm]["replacement"] = False
    with pytest.raises(ValidationError):
        Design.model_validate(raw)


def test_h4_must_hold_monitoring_constant() -> None:
    raw = load_design().model_dump()
    raw["controls"]["tce_rbe_monitor"]["monitoring"] = False
    with pytest.raises(ValidationError, match="H4"):
        Design.model_validate(raw)
