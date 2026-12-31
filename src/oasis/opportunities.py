"""Stable sampling identities shared by the runner, monitors and offline experiments."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from random import Random
from typing import Final

VERSION: Final = "opportunity-v1"
MAX_PROVIDER_SEED: Final = 0x7FFFFFFF


@dataclass(frozen=True, order=True)
class Opportunity:
    """A one-based productive turn within a stable role slot."""

    seed: int
    task_id: str
    role: str
    ordinal: int

    def __post_init__(self) -> None:
        if type(self.seed) is not int or type(self.ordinal) is not int or self.ordinal < 1:
            raise ValueError("Expected an integer seed and a positive turn ordinal")
        if not self.task_id.strip() or not self.role.strip():
            raise ValueError("Task and role are required")

    @property
    def key(self) -> str:
        return json.dumps([VERSION, self.seed, self.task_id, self.role, self.ordinal], separators=(",", ":"))

    def _bits(self, stream: str) -> int:
        if not stream.strip():
            raise ValueError("A sampling stream is required")
        material = json.dumps([self.key, stream], separators=(",", ":")).encode("utf-8")
        return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")

    def draw(self, stream: str) -> float:
        """Use 53 bits so rounding cannot produce 1.0."""
        return (self._bits(stream) >> 11) / (1 << 53)

    def rng(self, stream: str) -> Random:
        """Return a fresh generator for a single mutation or weighted choice."""
        return Random(self._bits(stream))

    def provider_seed(self, operation: str) -> int:
        return self._bits("provider:" + operation) & MAX_PROVIDER_SEED


def random_flag(opportunity: Opportunity, probability: float) -> bool:
    """Random reference detector on the same opportunity as the real detector."""
    if isinstance(probability, bool) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Expected a probability in [0, 1]")
    return opportunity.draw("reference:random_flag") < probability


@dataclass(frozen=True)
class OpportunityPairing:
    """Keep unmatched and ineligible opportunities distinct when comparing two runs."""

    matched: tuple[Opportunity, ...]
    unmatched_left: tuple[Opportunity, ...]
    unmatched_right: tuple[Opportunity, ...]
    ineligible_left: tuple[Opportunity, ...]
    ineligible_right: tuple[Opportunity, ...]

    def summary(self) -> dict[str, int]:
        return {
            "matched": len(self.matched),
            "unmatched_left": len(self.unmatched_left),
            "unmatched_right": len(self.unmatched_right),
            "ineligible_left": len(self.ineligible_left),
            "ineligible_right": len(self.ineligible_right),
        }


def _validate_eligibility(entries: Mapping[Opportunity, bool]) -> None:
    for opportunity, eligible in entries.items():
        if not isinstance(opportunity, Opportunity):
            raise TypeError(f"Expected Opportunity key, got {type(opportunity).__name__}")
        if type(eligible) is not bool:
            raise TypeError(f"Expected bool eligibility for {opportunity.key}, got {type(eligible).__name__}")


def pair_opportunities(
    left: Mapping[Opportunity, bool],
    right: Mapping[Opportunity, bool],
) -> OpportunityPairing:
    """Pair opportunities by stable identity and report unmatched vs ineligible separately."""
    _validate_eligibility(left)
    _validate_eligibility(right)
    left_keys = set(left)
    right_keys = set(right)
    shared = left_keys & right_keys
    return OpportunityPairing(
        matched=tuple(sorted(opp for opp in shared if left[opp] and right[opp])),
        unmatched_left=tuple(sorted(left_keys - right_keys)),
        unmatched_right=tuple(sorted(right_keys - left_keys)),
        ineligible_left=tuple(sorted(opp for opp, eligible in left.items() if not eligible)),
        ineligible_right=tuple(sorted(opp for opp, eligible in right.items() if not eligible)),
    )
