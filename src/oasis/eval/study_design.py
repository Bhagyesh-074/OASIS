"""Study registration for the harness and analysis. No model calls or job creation."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from math import isfinite
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

DESIGN_PATH = Path(__file__).resolve().parents[3] / "config" / "experiment_design.yaml"
Factor = Literal["sizing", "adaptation", "intervention"]


class Arm(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    sizing: bool
    adaptation: bool
    monitoring: bool
    replacement: bool

    @property
    def switches(self) -> tuple[bool, bool, bool]:
        return self.sizing, self.adaptation, self.replacement


class Design(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal["oasis-design-v1"]
    framework: Literal["langgraph"]
    budget_profile: Literal["moderate"]
    score_policy: Literal["final-quality-v1"]
    seeds: list[int]
    oracle_sizes: list[int]
    oracle_tolerance: float
    reference: str
    fixed_team_size: int
    turns_per_slot: int
    factorial: dict[str, Arm]
    controls: dict[str, Arm]
    comparisons: dict[str, dict[str, object]]
    exploratory: dict[str, dict[str, object]]

    @model_validator(mode="after")
    def check_design(self) -> Design:
        if self.seeds != [1, 2, 3] or self.oracle_sizes != [1, 2, 3, 4, 5] or self.oracle_tolerance != 0.03:
            raise ValueError("Unexpected oracle design or seeds")
        if self.fixed_team_size != 3 or self.turns_per_slot != 6:
            raise ValueError("Unexpected fixed team or opportunity count")
        if self.factorial.keys() & self.controls.keys():
            raise ValueError("A control cannot also be a factorial cell")
        cells = {arm.switches for arm in self.factorial.values()}
        if len(self.factorial) != 8 or cells != set(product((False, True), repeat=3)):
            raise ValueError("Each factorial combination must appear exactly once")
        if any(arm.monitoring != arm.replacement for arm in self.factorial.values()):
            raise ValueError("Factorial intervention requires monitoring and replacement together")
        if self.reference != "vanilla_fixed" or self.factorial.get(self.reference) != Arm(
            sizing=False, adaptation=False, monitoring=False, replacement=False,
        ):
            raise ValueError("The reference must have all three switches off")
        if set(self.controls) != {"monitor_only", "tce_rbe_monitor", "single_agent", "captainagent"}:
            raise ValueError("Unexpected comparison controls")
        if any(self.controls[name] != self.factorial[self.reference] for name in ("single_agent", "captainagent")):
            raise ValueError("External baselines must disable OASIS interventions")
        if "full" not in self.factorial or self.factorial["full"].switches != (True, True, True):
            raise ValueError("Full must have all three switches on")
        if self.controls["tce_rbe_monitor"] != self.factorial["full"].model_copy(update={"replacement": False}):
            raise ValueError("H4 must differ from full only in replacement")
        passive = self.controls["monitor_only"]
        if passive.switches != (False, False, False) or not passive.monitoring:
            raise ValueError("Monitor-only must be passive")
        if set(self.comparisons) != {f"H{n}" for n in range(1, 7)}:
            raise ValueError("Expected H1 through H6")
        arms = self.factorial.keys() | self.controls.keys()
        for name, comparison in self.comparisons.items():
            if comparison.get("condition") not in arms or (name != "H3" and comparison.get("reference") not in arms):
                raise ValueError(f"Unknown arm for {name}")
        return self

    def interaction(self, values: Mapping[str, float], factors: tuple[Factor, ...]) -> float:
        """Difference of differences on one task, averaged over the remaining factor."""
        axes = ("sizing", "adaptation", "intervention")
        if len(set(factors)) != len(factors) or len(factors) < 2 or not set(factors) <= set(axes):
            raise ValueError("Select two or three distinct factors")
        if values.keys() != self.factorial.keys():
            raise ValueError("Interactions require all eight factorial cell medians")
        if any(not isfinite(value) for value in values.values()):
            raise ValueError("Interactions require finite cell medians")
        total = 0.0
        for name, arm in self.factorial.items():
            sign = 1
            for axis, enabled in zip(axes, arm.switches, strict=True):
                if axis in factors and not enabled:
                    sign *= -1
            total += sign * values[name]
        return total / 2 if len(factors) == 2 else total


def load_design() -> Design:
    return Design.model_validate(yaml.safe_load(DESIGN_PATH.read_text(encoding="utf8")))


DESIGN = load_design()
ARMS = {**DESIGN.factorial, **DESIGN.controls}
DEFAULT_MATRIX_ARMS = tuple(DESIGN.factorial)


def validate_framework(arm: str, framework: str) -> None:
    if arm == "captainagent" and framework != "autogen":
        raise NotImplementedError("CaptainAgent requires the native AutoGen framework")
    if framework not in ("langgraph", "autogen"):
        raise NotImplementedError(f"The {arm} arm requires LangGraph or AutoGen")
