"""Shared initial roles for estimated teams and API previews."""

from typing import Any

from oasis.replacement.templates import TemplateLibrary, load_template_library


def roles_for_size(mvts: int, library: TemplateLibrary | None = None) -> list[dict[str, Any]]:
    """Assign one role per proposed agent before budget enforcement."""
    names = ("researcher", "analyst", "planner", "executor", "reviewer", "synthesizer", "editor", "verifier")
    if not 1 <= mvts <= len(names):
        raise ValueError("Estimated team size is outside the supported role range")
    template = (library or load_template_library()).get("fast_cheap")
    return [
        {
            "role": name,
            "template_id": template.template_id,
            "model": template.model,
            "temperature": template.temperature,
            "system_prompt": template.system_prompt,
            "est_tokens": 15000,
            "est_wall_seconds": 20.0,
            "est_calls": 4,
        }
        for name in names[:mvts]
    ]
