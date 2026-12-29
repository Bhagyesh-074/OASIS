"""Planner parsing and input validation for the pinned estimator contract."""

import pytest

from oasis.tce import load_complexity_config
from oasis.tce.llm_planner import parse_llm_response


@pytest.mark.parametrize("reply", ["invalid", "[]", '{"mvts": true}', '{"mvts": 2.5}', '{"mvts": 1e400}'])
def test_invalid_size_falls_back_to_instruction(reply: str) -> None:
    cfg = load_complexity_config()
    size, raw, subtasks, reason, fallback = parse_llm_response(reply, "Inspect the logs", cfg)
    assert size == cfg.mvts_range[0] and raw is None
    assert subtasks == ["Inspect the logs"] and reason and fallback


@pytest.mark.parametrize("wrapper", ["Here is the plan. {} End.", "```json\n{}\n```"])
def test_planner_extracts_and_clamps_json(wrapper: str) -> None:
    cfg = load_complexity_config()
    reply = wrapper.format('{"mvts": 99, "subtasks": ["Read", " ", null, "Write"], "rationale": "Two skills"}')
    assert parse_llm_response(reply, "Inspect the logs", cfg) == (
        cfg.mvts_range[1], 99, ["Read", "Write"], "Two skills", False,
    )
