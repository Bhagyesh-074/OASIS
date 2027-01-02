"""Unit tests for pinned env model resolution in CaptainAgent."""

from __future__ import annotations

import pytest

from oasis.adapters.captainagent import MODEL, resolve_captain_model


def test_resolve_captain_model_honors_pinned_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OASIS_MODEL_DEFAULT", raising=False)
    assert resolve_captain_model() == MODEL
    monkeypatch.setenv("OASIS_MODEL_DEFAULT", "   ")
    assert resolve_captain_model() == MODEL
    monkeypatch.setenv("OASIS_MODEL_DEFAULT", "gemini/gemini-3.5-flash-lite")
    assert resolve_captain_model() == "gemini/gemini-3.5-flash-lite"
    monkeypatch.setenv("OASIS_MODEL_DEFAULT", "gemini-latest")
    with pytest.raises(ValueError):
        resolve_captain_model()
