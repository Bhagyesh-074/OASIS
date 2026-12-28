"""Unit tests for Agent Template Library and ReplacementConfig loading (FR-16, FR-20, NFR-4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from oasis.replacement.config import (
    REQUIRED_DIMENSIONS,
    ReplacementConfig,
    compute_replacement_config_hash,
    load_replacement_config,
)
from oasis.replacement.templates import TemplateLibrary, load_template_library


class TestTemplateLibrary:
    """Read-only loading of config/templates.yaml."""

    def test_loads_repo_templates_yaml(self) -> None:
        lib = load_template_library()
        assert lib.ids == ["fast_cheap", "accurate_slow"]
        fast = lib.get("fast_cheap")
        acc = lib.get("accurate_slow")
        assert fast.model == "gpt-4o-mini-2024-07-18"
        assert acc.model == "gpt-4o-2024-11-20"
        assert "fast_cheap" in lib
        assert len(lib) == 2

    @pytest.mark.parametrize(("model", "prompt", "message"), [
        ("gpt-4o-latest", "work", "unpinned"),
        ("gpt-4o-2024-11-20", None, "system prompt"),
        ("gpt-4o-2024-11-20", "  ", "system prompt"),
    ])
    def test_rejects_invalid_template(self, model: str, prompt: str | None, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            TemplateLibrary.from_mapping({
                "templates": {"worker": {"model": model, "temperature": 0.2, "system_prompt": prompt}},
            })

    def test_unknown_template_raises_key_error(self) -> None:
        lib = load_template_library()
        with pytest.raises(KeyError):
            lib.get("nonexistent_template")


class TestReplacementConfig:
    """Loading and validation of config/replacement.yaml (FR-16, FR-20, NFR-4)."""

    def test_loads_repo_replacement_config_and_sha256(self) -> None:
        cfg = load_replacement_config()
        assert cfg.max_replacements_per_run == 2
        assert set(cfg.dimension_to_templates.keys()) == REQUIRED_DIMENSIONS
        assert cfg.dimension_to_templates["factuality"] == ("accurate_slow",)
        assert cfg.dimension_to_templates["adherence"] == ("accurate_slow",)
        assert cfg.dimension_to_templates["completeness"] == ("accurate_slow",)
        assert cfg.dimension_to_templates["efficiency"] == ("fast_cheap",)
        assert cfg.dimension_to_templates["relevance"] == ("accurate_slow", "fast_cheap")
        assert cfg.dimension_to_templates["composite"] == ("accurate_slow", "fast_cheap")
        assert len(cfg.sha256) == 64
        assert cfg.sha256 == compute_replacement_config_hash()

    def test_crlf_and_lf_produce_identical_sha256(self, tmp_path: Path) -> None:
        body = (
            "max_replacements_per_run: 2\n"
            "dimension_to_templates:\n"
            "  relevance: [accurate_slow, fast_cheap]\n"
            "  factuality: [accurate_slow]\n"
            "  adherence: [accurate_slow]\n"
            "  completeness: [accurate_slow]\n"
            "  efficiency: [fast_cheap]\n"
            "  composite: [accurate_slow, fast_cheap]\n"
        )
        lf_file = tmp_path / "lf.yaml"
        crlf_file = tmp_path / "crlf.yaml"
        lf_file.write_bytes(body.encode("utf-8"))
        crlf_file.write_bytes(body.replace("\n", "\r\n").encode("utf-8"))

        cfg_lf = load_replacement_config(lf_file)
        cfg_crlf = load_replacement_config(crlf_file)
        assert cfg_lf.sha256 == cfg_crlf.sha256

    def test_rejects_negative_max_replacements_and_bool(self) -> None:
        with pytest.raises(ValueError, match="max_replacements_per_run"):
            ReplacementConfig(max_replacements_per_run=-1)
        with pytest.raises(TypeError, match="max_replacements_per_run"):
            ReplacementConfig(max_replacements_per_run=True)
        # Zero is valid (disables replacements for a run)
        assert ReplacementConfig(max_replacements_per_run=0).max_replacements_per_run == 0

    def test_rejects_unknown_template_id_in_mapping(self, tmp_path: Path) -> None:
        bad_cfg = tmp_path / "bad_replacement.yaml"
        bad_cfg.write_text(
            "max_replacements_per_run: 2\n"
            "dimension_to_templates:\n"
            "  relevance: [missing_tpl]\n"
            "  factuality: [accurate_slow]\n"
            "  adherence: [accurate_slow]\n"
            "  completeness: [accurate_slow]\n"
            "  efficiency: [fast_cheap]\n"
            "  composite: [accurate_slow, fast_cheap]\n",
            encoding="utf-8",
        )
        lib: TemplateLibrary = load_template_library()
        with pytest.raises(ValueError, match="Unknown template ID"):
            load_replacement_config(bad_cfg, library=lib)

    def test_rejects_duplicate_candidates(self) -> None:
        mapping = dict(load_replacement_config().dimension_to_templates)
        mapping["relevance"] = ("fast_cheap", " fast_cheap ")
        with pytest.raises(ValueError, match="Duplicate template"):
            ReplacementConfig(dimension_to_templates=mapping)

    def test_rejects_missing_required_dimension(self) -> None:
        with pytest.raises(ValueError, match="Missing required dimension"):
            ReplacementConfig(
                max_replacements_per_run=2,
                dimension_to_templates={"factuality": ("accurate_slow",)},
            )
