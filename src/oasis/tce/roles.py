"""Shared initial roles for estimated teams and API previews."""

import math
from typing import Any

from oasis.gateway.litellm_hooks import validate_model_pinning
from oasis.replacement.templates import TemplateLibrary, load_template_library


def _projection() -> dict[str, int | float]:
    return {"est_tokens": 15000, "est_wall_seconds": 20.0, "est_calls": 4}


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
            **_projection(),
        }
        for name in names[:mvts]
    ]


def roles_from_memory(config: dict[str, Any], library: TemplateLibrary | None = None) -> list[dict[str, Any]]:
    """Restore the effective team with fresh role projections and no prior agent identities."""
    stored = config.get("roles")
    if not isinstance(stored, list) or not 1 <= len(stored) <= 8 or config.get("team_size", len(stored)) != len(stored):
        raise ValueError("Stored team has an invalid size or missing roles")
    if config.get("topology", "hub_and_spoke") != "hub_and_spoke":
        raise ValueError("Stored team must use hub_and_spoke topology")
    templates = library or load_template_library()
    roles = []
    seen = set()
    for role in stored:
        if not isinstance(role, dict) or not isinstance(role.get("role"), str):
            raise TypeError("Stored team requires named roles")
        name = role["role"].strip()
        if not name or name in seen or name == "supervisor":
            raise ValueError("Stored roles must be unique and nonblank")
        seen.add(name)
        template_id = role.get("template_id")
        if not isinstance(template_id, str) or template_id not in templates:
            raise ValueError("Stored role has an unknown template")
        template = templates.get(template_id)
        model = role.get("model", template.model)
        validate_model_pinning(model)
        temperature = role.get("temperature", template.temperature)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature):
            raise ValueError("Stored role requires a finite temperature")
        prompt = role.get("system_prompt", template.system_prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Stored role requires a system prompt")
        # A completed run stores the rendered prompt, including the role prefix.
        prompt = prompt.removeprefix(f"You are the {name} agent. ")
        roles.append({
            "role": name, "template_id": template_id, "model": model, "temperature": temperature,
            "system_prompt": prompt, **_projection(),
        })
    return roles
