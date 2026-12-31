"""Explicit live-provider opt-in and conservative pricing for supported text calls."""

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any

from oasis.db.spend import SpendLedger


@dataclass(frozen=True)
class LiveSettings:
    max_output_tokens: int
    max_usd_per_million: float

    @classmethod
    def load(cls) -> "LiveSettings":
        required = (
            "OPENAI_API_KEY", "OASIS_SPEND_CEILING_USD", "OASIS_PER_RUN_MAX_COST_USD",
            "OASIS_LIVE_MAX_OUTPUT_TOKENS", "OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS",
        )
        if (
            os.environ.get("OASIS_MODE") != "live" or os.environ.get("OASIS_LLM_PROVIDER") != "openai"
            or any(not os.environ.get(key, "").strip() for key in required)
        ):
            raise RuntimeError("Live provider access requires explicit configuration and approved limits")
        tokens = int(os.environ["OASIS_LIVE_MAX_OUTPUT_TOKENS"])
        price = float(os.environ["OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS"])
        if not 1 <= tokens <= 16384 or not math.isfinite(price) or price <= 0:
            raise ValueError("Invalid live output or price limit")
        return cls(tokens, price)

    def project(self, request: dict[str, Any]) -> None:
        if request["model"] not in {
            "gpt-4o-mini-2024-07-18", "gpt-4o-2024-11-20", "gpt-4o-2024-08-06",
        } or request.get("tool_schema"):
            raise ValueError("Live pricing is available only for supported pinned text models")
        messages = request["messages"]
        if any(not isinstance(m.get("content"), str) or set(m) != {"role", "content"} for m in messages):
            raise ValueError("Live requests require plain text messages")
        # Bound text tokens by UTF-8 bytes and allow for the provider's chat framing.
        prompt = len(json.dumps(messages, ensure_ascii=False).encode("utf8")) + 128 + 32 * len(messages)
        tokens = prompt + self.max_output_tokens
        request["projected_tokens"] = tokens
        request["projected_cost_usd"] = tokens * self.max_usd_per_million / 1_000_000

    def authorize(self, ledger: SpendLedger, request: dict[str, Any]) -> None:
        if self != self.load():
            raise RuntimeError("Live configuration changed while the run was active")
        self.project(request)
        ledger.claim(request)


class LiveBackend:
    """Adapt LiteLLM's response object to the gateway response contract."""

    def __init__(self, spend: SpendLedger) -> None:
        self.spend = spend
        self.live_settings = LiveSettings.load()

    def complete(self, *, request: dict[str, Any]) -> dict[str, Any]:
        self.live_settings.authorize(self.spend, request)
        import litellm

        model = request["model"]

        started = time.perf_counter()
        completion_kwargs: dict[str, Any] = {
            "model": model,
            "messages": request["messages"],
            "temperature": request["temperature"],
            "max_tokens": self.live_settings.max_output_tokens,
            "num_retries": 0,
        }
        seed = request.get("seed")
        if seed is not None:
            if type(seed) is not int or not 0 <= seed <= 0x7FFFFFFF:
                raise ValueError("Provider seed must be an integer in [0, 2^31 - 1]")
            completion_kwargs["seed"] = seed
        response = litellm.completion(**completion_kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        choice = response.choices[0]
        content = choice.message.content
        if not isinstance(content, str):
            raise TypeError("LiteLLM returned a non-text response; OASIS expects text output")

        usage = response.usage
        prompt_tokens = int(usage.prompt_tokens)
        completion_tokens = int(usage.completion_tokens)
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("Provider returned invalid usage")
        return {
            "content": content,
            "model": response.model or model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": int(usage.total_tokens or prompt_tokens + completion_tokens),
            },
            "cost_usd": float(litellm.completion_cost(completion_response=response)),
            "latency_ms": elapsed_ms,
        }
