"""Unit tests for pure dimension-based template selector (FR-16, FR-20)."""

from __future__ import annotations

import pytest

from oasis.replacement.config import load_replacement_config
from oasis.replacement.selector import select_template
from oasis.replacement.templates import load_template_library
from oasis.rtpm.rolling_window import FlagEvent


def _flag(agent_id: str, breached_dimension: str) -> FlagEvent:
    return FlagEvent(
        agent_id=agent_id,
        window_mean=0.25,
        threshold=0.5,
        window_size=3,
        dimension_means={breached_dimension: 0.2},
        breached_dimension=breached_dimension,
    )


class TestTemplateSelector:
    """Dimension mapping, composite fallback, and per-slot non-reuse (FR-16, FR-20)."""

    @pytest.mark.parametrize(
        ("dimension", "expected_tid"),
        [
            ("relevance", "accurate_slow"),
            ("factuality", "accurate_slow"),
            ("adherence", "accurate_slow"),
            ("completeness", "accurate_slow"),
            ("efficiency", "fast_cheap"),
            ("composite", "accurate_slow"),
        ],
    )
    def test_selects_expected_first_template_per_dimension(
        self, dimension: str, expected_tid: str
    ) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        choice = select_template(_flag("agent-1", dimension), "slot-1", set(), cfg, lib)
        assert choice is not None
        assert choice.template_id == expected_tid
        assert choice.breached_dimension == dimension
        assert choice.matched_key == dimension

    def test_unmapped_dimension_falls_back_to_composite(self) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        choice = select_template(
            _flag("agent-1", "unknown_dim"), "slot-1", set(), cfg, lib
        )
        assert choice is not None
        assert choice.template_id == "accurate_slow"
        assert choice.breached_dimension == "unknown_dim"
        assert choice.matched_key == "composite"

    def test_skips_templates_already_used_on_same_role_slot(self) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        already_used = {("slot-a", "accurate_slow")}

        # slot-a skips accurate_slow and selects fast_cheap
        choice_a = select_template(
            _flag("agent-1", "relevance"), "slot-a", already_used, cfg, lib
        )
        assert choice_a is not None
        assert choice_a.template_id == "fast_cheap"

        # slot-b still gets accurate_slow because per-slot history is independent
        choice_b = select_template(
            _flag("agent-2", "relevance"), "slot-b", already_used, cfg, lib
        )
        assert choice_b is not None
        assert choice_b.template_id == "accurate_slow"

    def test_returns_none_when_slot_templates_exhausted(self) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        already_used = {"slot-a": {"accurate_slow", "fast_cheap"}}
        assert (
            select_template(
                _flag("agent-1", "composite"), "slot-a", already_used, cfg, lib
            )
            is None
        )

    def test_excludes_current_template_id_and_picks_next_candidate(self) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        choice = select_template(
            _flag("agent-1", "relevance"),
            "slot-a",
            set(),
            cfg,
            lib,
            current_template_id="accurate_slow",
        )
        assert choice is not None
        assert choice.template_id == "fast_cheap"

    def test_factuality_breach_on_agent_running_accurate_slow_returns_none(
        self,
    ) -> None:
        cfg = load_replacement_config()
        lib = load_template_library()
        assert (
            select_template(
                _flag("agent-1", "factuality"),
                "slot-a",
                set(),
                cfg,
                lib,
                current_template_id="accurate_slow",
            )
            is None
        )
