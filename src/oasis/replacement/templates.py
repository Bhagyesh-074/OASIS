"""Read-only Agent Template Library loader for config/templates.yaml (FR-16)."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from oasis.gateway.litellm_hooks import validate_model_pinning
from oasis.rbe.admission import project_call_cost


@dataclass(frozen=True)
class AgentTemplate:
    """Single substitute agent template entry from ``config/templates.yaml``.

    Parameters
    ----------
    template_id:
        Unique identifier of the template (e.g. ``"fast_cheap"``, ``"accurate_slow"``).
    model:
        Pinned model identifier specified by the template.
    temperature:
        Sampling temperature configured for this template.
    """

    template_id: str
    model: str
    temperature: float
    system_prompt: str | None = None

    @property
    def estimated_usd_per_1000_tokens(self) -> float:
        """Use the admission projection for comparison, separate from handoff pricing."""
        return project_call_cost({"model": self.model, "estimated_tokens": 1000})["cost"]


class TemplateLibrary:
    """Read-only lookup registry over agent templates from ``config/templates.yaml``.

    Parameters
    ----------
    templates:
        Mapping from template ID to :class:`AgentTemplate`.
    """

    def __init__(self, templates: Mapping[str, AgentTemplate]) -> None:
        self._templates: dict[str, AgentTemplate] = dict(templates)

    @property
    def ids(self) -> list[str]:
        """Ordered list of available template IDs."""
        return list(self._templates.keys())

    def get(self, template_id: str) -> AgentTemplate:
        """Return the :class:`AgentTemplate` for *template_id*.

        Raises
        ------
        KeyError
            If *template_id* does not exist in this library.
        """
        return self._templates[template_id]

    def __contains__(self, template_id: object) -> bool:
        return template_id in self._templates

    def __len__(self) -> int:
        return len(self._templates)

    def __iter__(self) -> Iterator[str]:
        return iter(self._templates)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TemplateLibrary:
        """Build a :class:`TemplateLibrary` from a parsed YAML mapping."""
        templates_raw = raw.get("templates")
        if not isinstance(templates_raw, Mapping) or not templates_raw:
            raise ValueError("Template config must define a non-empty 'templates' map")

        parsed: dict[str, AgentTemplate] = {}
        for tid_raw, entry in templates_raw.items():
            if not isinstance(tid_raw, str) or not tid_raw.strip():
                raise ValueError("Template id must be a non-empty string")
            if not isinstance(entry, Mapping):
                raise TypeError(
                    f"Template {tid_raw!r} entry must be a mapping, "
                    f"got {type(entry).__name__}"
                )
            model = entry.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"Template {tid_raw!r} missing non-empty 'model'")
            validate_model_pinning(model.strip())
            temp_raw = entry.get("temperature")
            if isinstance(temp_raw, bool) or not isinstance(temp_raw, (int, float)):
                raise TypeError(
                    f"Template {tid_raw!r} 'temperature' must be numeric, "
                    f"got {type(temp_raw).__name__}"
                )
            temp = float(temp_raw)
            if not math.isfinite(temp):
                raise ValueError(
                    f"Template {tid_raw!r} 'temperature' must be finite; got {temp!r}"
                )
            prompt = entry.get("system_prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Template {tid_raw!r} requires a non-empty system prompt")
            parsed[tid_raw] = AgentTemplate(
                template_id=tid_raw,
                model=model.strip(),
                temperature=temp,
                system_prompt=prompt,
            )

        return cls(parsed)


def _resolve_templates_path(path: str | Path | None = None) -> Path:
    """Resolve the path to ``config/templates.yaml``."""
    if path is not None:
        return Path(path).resolve()
    cwd_path = Path("config/templates.yaml").resolve()
    if cwd_path.is_file():
        return cwd_path
    repo_root = Path(__file__).resolve().parents[3]
    return (repo_root / "config" / "templates.yaml").resolve()


def load_template_library(path: str | Path | None = None) -> TemplateLibrary:
    """Load the Agent Template Library read-only from ``config/templates.yaml``.

    Parameters
    ----------
    path:
        Optional path to ``templates.yaml``. Defaults to repository
        ``config/templates.yaml``.

    Returns
    -------
    TemplateLibrary
        Loaded read-only template registry.

    Raises
    ------
    FileNotFoundError
        If the templates YAML file does not exist.
    TypeError, ValueError
        If YAML parsing or basic template schema structure fails.
    """
    tpl_path = _resolve_templates_path(path)
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Templates config not found at: {tpl_path}")

    raw_bytes = tpl_path.read_bytes()
    try:
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse YAML from {tpl_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise TypeError(
            f"Expected top-level mapping in {tpl_path}, got {type(data).__name__}"
        )

    library = TemplateLibrary.from_mapping(data)
    overrides = {
        "fast_cheap": os.environ.get("OASIS_MODEL_CHEAP", "").strip(),
        "accurate_slow": os.environ.get("OASIS_MODEL_STRONG", "").strip(),
    }
    if not any(overrides.values()):
        return library
    updated: dict[str, AgentTemplate] = {}
    for tid in library:
        tpl = library.get(tid)
        override = overrides.get(tid, "")
        if override:
            validate_model_pinning(override)
            updated[tid] = AgentTemplate(
                template_id=tid,
                model=override,
                temperature=tpl.temperature,
                system_prompt=tpl.system_prompt,
            )
        else:
            updated[tid] = tpl
    return TemplateLibrary(updated)
