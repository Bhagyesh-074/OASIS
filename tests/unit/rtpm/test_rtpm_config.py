"""Unit tests for RTPM configuration loading, validation, and composite policy."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from oasis.rtpm.config import (
    RTPMConfig,
    composite,
    compute_rtpm_config_hash,
    load_rtpm_config,
)


class TestLoadRTPMConfig:
    """Loading and hashing config/rtpm.yaml (NFR-4)."""

    def test_loads_default_repo_config_and_hash(self) -> None:
        cfg = load_rtpm_config()
        assert cfg.window_size == 3
        assert cfg.flag_threshold == 0.4
        assert cfg.escalation_floor == 0.4
        assert cfg.audit_fraction == 0.1
        assert cfg.task_weight == 0.5
        assert cfg.composite_policy == "mean"
        assert len(cfg.sha256) == 64
        assert cfg.sha256 == compute_rtpm_config_hash()

    def test_crlf_and_lf_produce_identical_sha256(self, tmp_path: Path) -> None:
        body = (
            "window_size: 3\n"
            "flag_threshold: 0.5\n"
            "escalation_floor: 0.5\n"
            "audit_fraction: 0.1\n"
            "task_weight: 0.5\n"
            "composite_policy: mean\n"
        )
        lf_file = tmp_path / "lf.yaml"
        crlf_file = tmp_path / "crlf.yaml"
        lf_file.write_bytes(body.encode("utf-8"))
        crlf_file.write_bytes(body.replace("\n", "\r\n").encode("utf-8"))

        cfg_lf = load_rtpm_config(lf_file)
        cfg_crlf = load_rtpm_config(crlf_file)
        assert cfg_lf.sha256 == cfg_crlf.sha256

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_rtpm_config(tmp_path / "does_not_exist.yaml")

    def test_missing_required_key_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "missing_key.yaml"
        bad.write_text("window_size: 3\nflag_threshold: 0.5\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Missing required"):
            load_rtpm_config(bad)


class TestRTPMConfigValidation:
    """Range and type validation on RTPMConfig."""

    @pytest.mark.parametrize("bad_size", [0, -1, -5])
    def test_rejects_window_size_below_one(self, bad_size: int) -> None:
        with pytest.raises(ValueError, match="window_size"):
            RTPMConfig(window_size=bad_size)

    def test_rejects_bool_window_size(self) -> None:
        with pytest.raises(TypeError, match="window_size"):
            RTPMConfig(window_size=True)

    @pytest.mark.parametrize(
        "field_name",
        ["flag_threshold", "escalation_floor", "audit_fraction", "task_weight"],
    )
    @pytest.mark.parametrize("bad_val", [-0.01, 1.01, math.nan, math.inf, -math.inf])
    def test_rejects_unit_float_outside_range_or_nonfinite(
        self, field_name: str, bad_val: float
    ) -> None:
        kwargs: dict[str, Any] = {field_name: bad_val}
        with pytest.raises(ValueError, match=field_name):
            RTPMConfig(**kwargs)

    def test_rejects_unknown_composite_policy(self) -> None:
        with pytest.raises(ValueError, match="composite_policy"):
            RTPMConfig(composite_policy="median")


class TestComposite:
    """Composite layer aggregation without mutating stored rows (FR-15)."""

    def test_combines_only_present_layers_mean(self) -> None:
        scores = {"l1_embed": 0.4, "l2_judge": None, "l3_verifier": 0.8}
        snapshot = dict(scores)
        assert composite(scores, policy="mean") == pytest.approx(0.6)
        assert scores == snapshot

    def test_combines_only_present_layers_min(self) -> None:
        scores = {"l1_embed": 0.9, "l2_judge": 0.35, "l3_verifier": None}
        assert composite(scores, policy="min") == pytest.approx(0.35)

    def test_accepts_sequence_of_scores(self) -> None:
        assert composite([0.3, 0.7], policy="mean") == pytest.approx(0.5)
        assert composite([0.3, 0.7], policy="min") == pytest.approx(0.3)

    def test_rejects_empty_or_all_none(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            composite({})
        with pytest.raises(ValueError, match="empty"):
            composite({"l1_embed": None, "l2_judge": None})

    def test_rejects_unknown_policy_and_non_finite(self) -> None:
        with pytest.raises(ValueError, match="Unknown composite policy"):
            composite({"l1_embed": 0.5}, policy="max")
        with pytest.raises(ValueError, match="finite"):
            composite({"l1_embed": math.nan}, policy="mean")
