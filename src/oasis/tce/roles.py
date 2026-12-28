"""Shared initial roles for estimated teams and API previews."""

from typing import Any


def roles_for_size(mvts: int) -> list[dict[str, Any]]:
    """Assign one role per proposed agent before budget enforcement."""
    names = ("researcher", "analyst", "planner", "executor", "reviewer", "synthesizer", "editor", "verifier")
    if not 1 <= mvts <= len(names):
        raise ValueError("Estimated team size is outside the supported role range")
    return [
        {
            "role": name,
            "template_id": "fast_cheap",
            "model": "gpt-4o-mini-2024-07-18",
            "temperature": 0.2,
            "est_tokens": 15000,
            "est_wall_seconds": 20.0,
            "est_calls": 4,
        }
        for name in names[:mvts]
    ]
