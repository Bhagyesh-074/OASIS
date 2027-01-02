"""Unit tests for CMConfig YAML loading, SHA-256 hashing, and range validation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from oasis.cm.config import CMConfig, compute_cm_config_hash, load_cm_config


class TestLoadCMConfig:
    """Loading and CRLF-normalised hashing of config/cm.yaml (NFR-4)."""

    def test_loads_repo_cm_config_and_sha256(self) -> None:
        cfg = load_cm_config()
        assert cfg.k == 3
        assert cfg.similarity_floor == pytest.approx(0.35)
        assert cfg.write_quality_threshold == pytest.approx(0.7)
        assert len(cfg.sha256) == 64
        assert cfg.sha256 == compute_cm_config_hash()

    def test_crlf_and_lf_produce_identical_sha256(self, tmp_path: Path) -> None:
        body = (
            "k: 3\n"
            "similarity_floor: 0.75\n"
            "write_quality_threshold: 0.7\n"
        )
        lf = tmp_path / "lf.yaml"
        crlf = tmp_path / "crlf.yaml"
        lf.write_bytes(body.encode("utf-8"))
        crlf.write_bytes(body.replace("\n", "\r\n").encode("utf-8"))

        assert load_cm_config(lf).sha256 == load_cm_config(crlf).sha256

    def test_missing_file_and_missing_key_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_cm_config(tmp_path / "absent.yaml")

        incomplete = tmp_path / "bad.yaml"
        incomplete.write_text("k: 3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Missing required"):
            load_cm_config(incomplete)


class TestCMConfigValidation:
    """Range and type checks on CMConfig."""

    @pytest.mark.parametrize("bad_k", [0, -1, -10])
    def test_rejects_k_below_one(self, bad_k: int) -> None:
        with pytest.raises(ValueError, match="k must be >= 1"):
            CMConfig(k=bad_k)

    def test_rejects_bool_k(self) -> None:
        with pytest.raises(TypeError, match="k must be an integer"):
            CMConfig(k=True)

    @pytest.mark.parametrize(
        "field_name", ["similarity_floor", "write_quality_threshold"]
    )
    @pytest.mark.parametrize("bad_val", [-0.1, 1.1, math.nan, math.inf, -math.inf])
    def test_rejects_out_of_range_or_nonfinite_thresholds(
        self, field_name: str, bad_val: float
    ) -> None:
        kwargs: dict[str, float] = {field_name: bad_val}
        with pytest.raises(ValueError, match=field_name):
            CMConfig(**kwargs)  # type: ignore[arg-type]
