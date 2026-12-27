"""Unit tests for failure injection configuration loader and validation (FR-28, NFR-4)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from oasis.eval.injection.config import (
    InjectionConfig,
    compute_injection_config_hash,
    load_injection_config,
)
from oasis.eval.injection.taxonomy import FailureType, Severity


class TestLoadInjectionConfig:
    """Tests for repository config/injection.yaml loading and hashing."""

    def test_loads_repo_injection_config(self) -> None:
        cfg = load_injection_config()
        assert isinstance(cfg, InjectionConfig)
        assert cfg.enabled is False
        assert 0.0 <= cfg.rate <= 1.0
        assert len(cfg.types) == 6
        assert len(cfg.severity_weights) == 3
        assert cfg.min_tokens == 20
        assert cfg.min_truncation_chars == 200
        assert cfg.citation_patterns["doi"] is True
        assert cfg.citation_patterns["url"] is True
        assert cfg.citation_patterns["author_year"] is True
        assert cfg.citation_patterns["wiki_title"] is False
        assert cfg.citation_patterns["bracketed_numeric"] is False
        assert len(cfg.sha256) == 64

    def test_crlf_and_lf_produce_identical_sha256(self, tmp_path: Path) -> None:
        content_lf = (
            "enabled: false\n"
            "rate: 0.15\n"
            "types: [numeric_perturb]\n"
            "severity_weights: {subtle: 1.0, moderate: 1.0, gross: 1.0}\n"
            "min_tokens: 20\n"
            "min_truncation_chars: 100\n"
            "citation_patterns: {doi: true}\n"
        )
        content_crlf = content_lf.replace("\n", "\r\n")

        path_lf = tmp_path / "cfg_lf.yaml"
        path_crlf = tmp_path / "cfg_crlf.yaml"
        path_lf.write_bytes(content_lf.encode("utf-8"))
        path_crlf.write_bytes(content_crlf.encode("utf-8"))

        hash_lf = compute_injection_config_hash(path_lf)
        hash_crlf = compute_injection_config_hash(path_crlf)
        assert hash_lf == hash_crlf
        assert hash_lf == hashlib.sha256(content_lf.encode("utf-8")).hexdigest()

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_injection_config(tmp_path / "nonexistent.yaml")

    def test_missing_required_key_raises(self, tmp_path: Path) -> None:
        incomplete = (
            "enabled: false\n"
            "rate: 0.15\n"
            "types: [numeric_perturb]\n"
        )
        p = tmp_path / "incomplete.yaml"
        p.write_text(incomplete, encoding="utf-8")
        with pytest.raises(ValueError, match="Missing required configuration key"):
            load_injection_config(p)


class TestInjectionConfigValidation:
    """Tests for parameter validation on InjectionConfig and loader."""

    @pytest.mark.parametrize("bad_rate", [-0.01, 1.01, float("nan"), float("inf")])
    def test_rejects_out_of_range_rates(self, bad_rate: float) -> None:
        with pytest.raises(ValueError, match="rate must be finite and within"):
            InjectionConfig(
                enabled=True,
                rate=bad_rate,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: 1.0},
                min_tokens=20,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )

    def test_rejects_bool_rate(self) -> None:
        with pytest.raises(TypeError, match="rate must be a number"):
            InjectionConfig(
                enabled=True,
                rate=True,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: 1.0},
                min_tokens=20,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )

    @pytest.mark.parametrize("bad_min_tokens", [0, -5])
    def test_rejects_non_positive_min_tokens(self, bad_min_tokens: int) -> None:
        with pytest.raises(ValueError, match="min_tokens must be >= 1"):
            InjectionConfig(
                enabled=True,
                rate=0.15,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: 1.0},
                min_tokens=bad_min_tokens,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )

    def test_rejects_bool_min_tokens(self) -> None:
        with pytest.raises(TypeError, match="min_tokens must be an integer"):
            InjectionConfig(
                enabled=True,
                rate=0.15,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: 1.0},
                min_tokens=True,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )

    def test_rejects_unknown_failure_type_in_yaml(self, tmp_path: Path) -> None:
        content = (
            "enabled: true\n"
            "rate: 0.15\n"
            "types: [invalid_type_name]\n"
            "severity_weights: {subtle: 1.0, moderate: 1.0, gross: 1.0}\n"
            "min_tokens: 20\n"
            "min_truncation_chars: 100\n"
            "citation_patterns: {doi: true}\n"
        )
        p = tmp_path / "bad_type.yaml"
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="Unknown failure_type"):
            load_injection_config(p)

    def test_rejects_missing_or_negative_severity_weights(self) -> None:
        with pytest.raises(ValueError, match="Missing severity weight for gross"):
            InjectionConfig(
                enabled=True,
                rate=0.15,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0},  # missing GROSS
                min_tokens=20,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )

        with pytest.raises(ValueError, match="must be finite and non-negative"):
            InjectionConfig(
                enabled=True,
                rate=0.15,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: -0.5},
                min_tokens=20,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )

        with pytest.raises(ValueError, match="Sum of severity_weights must be strictly positive"):
            InjectionConfig(
                enabled=True,
                rate=0.15,
                types=(FailureType.NUMERIC_PERTURB,),
                severity_weights={Severity.SUBTLE: 0.0, Severity.MODERATE: 0.0, Severity.GROSS: 0.0},
                min_tokens=20,
                min_truncation_chars=100,
                citation_patterns={"doi": True},
            )
