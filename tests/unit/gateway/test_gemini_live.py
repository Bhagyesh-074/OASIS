"""Offline unit tests for fail-closed Gemini live provider support (NFR-3, NFR-5)."""

from __future__ import annotations

import types
from typing import Any
from unittest.mock import MagicMock

import pytest

from oasis.gateway.litellm_hooks import is_pinned_model
from oasis.gateway.live import LiveBackend, LiveSettings


def _set_base_env(monkeypatch: pytest.MonkeyPatch, *, provider: str, key_var: str, price: str) -> None:
    for var in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "OASIS_MODE",
        "OASIS_LLM_PROVIDER",
        "OASIS_SPEND_CEILING_USD",
        "OASIS_PER_RUN_MAX_COST_USD",
        "OASIS_LIVE_MAX_OUTPUT_TOKENS",
        "OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OASIS_MODE", "live")
    monkeypatch.setenv("OASIS_LLM_PROVIDER", provider)
    monkeypatch.setenv(key_var, "placeholder-test-key")
    monkeypatch.setenv("OASIS_SPEND_CEILING_USD", "5.00")
    monkeypatch.setenv("OASIS_PER_RUN_MAX_COST_USD", "0.75")
    monkeypatch.setenv("OASIS_LIVE_MAX_OUTPUT_TOKENS", "1024")
    monkeypatch.setenv("OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS", price)


def test_gemini_model_pinning_accepts_pinned_and_rejects_aliases() -> None:
    for valid in (
        "gemini/gemini-3.8-flash",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-2.5-pro",
        "gemini/gemini-2.0-flash-001",
        "gemini/gemini-2.5-flash-preview-09-2025",
        "gemini/gemini-2.5-flash-preview-05-20",
        "gemini/gemini-2.5-flash-2025-06-17",
    ):
        assert is_pinned_model(valid) is True, valid

    for invalid in (
        "gemini-3.8-flash",
        "gemini/gemini-flash-latest",
        "gemini/gemini-flash-lite-latest",
        "gemini/gemini-pro-latest",
        "gemini/gemini-2.5-flash-preview-13-2025",
        "gemini/gemini-2.5-flash-preview-02-30",
        "gemini-2.0-flash-001",
        "gpt-4o-001",
    ):
        assert is_pinned_model(invalid) is False, invalid


def test_live_settings_fail_closed_for_openai_and_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    # OpenAI still requires positive price and rejects Gemini models.
    _set_base_env(monkeypatch, provider="openai", key_var="OPENAI_API_KEY", price="0")
    with pytest.raises(ValueError, match="Invalid live output or price limit"):
        LiveSettings.load()

    _set_base_env(monkeypatch, provider="openai", key_var="OPENAI_API_KEY", price="10.0")
    oai = LiveSettings.load()
    assert oai.provider == "openai"
    with pytest.raises(ValueError, match="supported pinned text models"):
        oai.project({"model": "gemini/gemini-2.0-flash-001", "messages": [{"role": "user", "content": "hi"}]})

    # Gemini requires GEMINI_API_KEY (not OPENAI_API_KEY), rejects negative price and unpinned/OpenAI models.
    _set_base_env(monkeypatch, provider="gemini", key_var="OPENAI_API_KEY", price="0")
    with pytest.raises(RuntimeError, match="explicit configuration"):
        LiveSettings.load()

    _set_base_env(monkeypatch, provider="gemini", key_var="GEMINI_API_KEY", price="-0.1")
    with pytest.raises(ValueError, match="Invalid live output or price limit"):
        LiveSettings.load()

    _set_base_env(monkeypatch, provider="gemini", key_var="GEMINI_API_KEY", price="0")
    gem_free = LiveSettings.load()
    assert gem_free.provider == "gemini"
    assert gem_free.max_usd_per_million == 0.0

    req: dict[str, Any] = {
        "model": "gemini/gemini-2.0-flash-001",
        "messages": [{"role": "user", "content": "hello"}],
    }
    gem_free.project(req)
    assert req["projected_tokens"] > 1024
    assert req["projected_cost_usd"] == 0.0

    for bad_model in ("gpt-4o-mini-2024-07-18", "gemini-3.8-flash", "gemini/gemini-flash-latest"):
        with pytest.raises(ValueError, match="pinned 'gemini/'"):
            gem_free.project({"model": bad_model, "messages": [{"role": "user", "content": "hi"}]})

    with pytest.raises(ValueError, match="supported pinned text models"):
        gem_free.project({
            "model": "gemini/gemini-2.0-flash-001",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_schema": [{"name": "t"}],
        })


def test_live_backend_gemini_uses_conservative_cost_fallback_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_base_env(monkeypatch, provider="gemini", key_var="GEMINI_API_KEY", price="2.0")
    spend = MagicMock()
    backend = LiveBackend(spend)

    captured_kwargs: dict[str, Any] = {}

    def _fake_completion(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return types.SimpleNamespace(
            model="gemini/gemini-2.0-flash-001",
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="ok"))],
            usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    def _missing_cost(**kwargs: Any) -> float:
        raise ValueError("Model not mapped")

    fake_litellm = types.SimpleNamespace(completion=_fake_completion, completion_cost=_missing_cost)
    monkeypatch.setitem(__import__("sys").modules, "litellm", fake_litellm)

    out = backend.complete(
        request={
            "model": "gemini/gemini-2.0-flash-001",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.2,
            "seed": 7,
        }
    )
    assert captured_kwargs["num_retries"] == 0
    assert captured_kwargs["max_tokens"] == 1024
    assert "seed" not in captured_kwargs
    assert out["content"] == "ok"
    assert out["usage"] == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    # Never silently charges $0 when max_usd_per_million > 0.
    assert out["cost_usd"] == pytest.approx(150 * 2.0 / 1_000_000)
    spend.claim.assert_called_once()


def test_template_library_respects_env_model_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from oasis.gateway.litellm_hooks import UnpinnedModelError
    from oasis.replacement.templates import load_template_library

    monkeypatch.setenv("OASIS_MODEL_CHEAP", "gemini/gemini-3.5-flash-lite")
    monkeypatch.setenv("OASIS_MODEL_STRONG", "gemini/gemini-3.8-flash")
    lib = load_template_library()
    assert lib.get("fast_cheap").model == "gemini/gemini-3.5-flash-lite"
    assert lib.get("accurate_slow").model == "gemini/gemini-3.8-flash"

    monkeypatch.setenv("OASIS_MODEL_CHEAP", "gemini/gemini-flash-latest")
    with pytest.raises(UnpinnedModelError):
        load_template_library()
