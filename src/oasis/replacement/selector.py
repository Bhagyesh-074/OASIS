"""Pure template selection by breached score dimension and role-slot history (FR-16, FR-20)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from oasis.replacement.config import ReplacementConfig
from oasis.replacement.templates import AgentTemplate, TemplateLibrary
from oasis.rtpm.rolling_window import FlagEvent


@dataclass(frozen=True)
class TemplateChoice:
    """Result of selecting an unused substitute template for a flagged role slot.

    Parameters
    ----------
    template_id:
        Selected template identifier from the library.
    template:
        Resolved :class:`AgentTemplate` metadata (pinned model and temperature).
    breached_dimension:
        The breached dimension carried on the triggering :class:`FlagEvent`.
    matched_key:
        Mapping key in ``cfg.dimension_to_templates`` used to pick ``template_id``
        (either ``breached_dimension`` or the ``"composite"`` fallback).
    """

    template_id: str
    template: AgentTemplate
    breached_dimension: str
    matched_key: str


def _used_for_slot(
    already_used: Mapping[str, Iterable[str]] | Iterable[tuple[str, str] | str],
    role_slot: str,
) -> set[str]:
    """Extract the set of template IDs already used for *role_slot*."""
    if isinstance(already_used, Mapping):
        return set(already_used.get(role_slot, ()))

    used: set[str] = set()
    for item in already_used:
        if isinstance(item, tuple):
            slot, tid = item
            if slot == role_slot:
                used.add(tid)
        else:
            used.add(str(item))
    return used


def candidate_key(dimension: str, cfg: ReplacementConfig) -> str:
    """Use the same fallback for selection and exhaustion evidence."""
    return dimension if dimension in cfg.dimension_to_templates else "composite"


def select_template(
    flag_event: FlagEvent,
    role_slot: str,
    already_used: Mapping[str, Iterable[str]] | Iterable[tuple[str, str] | str],
    cfg: ReplacementConfig,
    library: TemplateLibrary,
    current_template_id: str | None = None,
) -> TemplateChoice | None:
    """Select the first unused substitute template matching *flag_event* (FR-16, FR-20).

    Pure function with zero I/O. Uses ``flag_event.breached_dimension`` to look up
    an ordered list of candidate template IDs in ``cfg.dimension_to_templates``,
    falling back to the ``"composite"`` key when the dimension is unmapped. Excludes
    both *already_used* templates for *role_slot* and *current_template_id* (never
    swapping an agent onto the template it already runs), returning ``None`` if no
    candidate remains.

    Parameters
    ----------
    flag_event:
        Triggering :class:`~oasis.rtpm.rolling_window.FlagEvent`.
    role_slot:
        Logical role slot being replaced (FR-20 prevents reusing the same
        template on the same slot).
    already_used:
        Collection tracking previously used replacements — accepts either a
        mapping ``{role_slot: set_of_template_ids}``, pairs ``(role_slot, tid)``,
        or an iterable of template IDs already used for *role_slot*.
    cfg:
        Validated :class:`~oasis.replacement.config.ReplacementConfig`.
    library:
        Loaded :class:`~oasis.replacement.templates.TemplateLibrary`.
    current_template_id:
        Optional template ID currently running on the outgoing agent; excluded
        alongside *already_used* so an agent is never swapped to its current template.

    Returns
    -------
    TemplateChoice | None
        First eligible unused template choice, or ``None`` when no unused
        template remains for *role_slot*.
    """
    dim = flag_event.breached_dimension
    matched_key = candidate_key(dim, cfg)
    candidates = cfg.dimension_to_templates[matched_key]
    excluded = _used_for_slot(already_used, role_slot)
    if current_template_id is not None and current_template_id.strip():
        excluded.add(current_template_id.strip())

    for tid in candidates:
        if tid in excluded:
            continue
        if tid not in library:
            raise KeyError(
                f"Template {tid!r} configured for dimension {matched_key!r} "
                "does not exist in TemplateLibrary"
            )
        return TemplateChoice(
            template_id=tid,
            template=library.get(tid),
            breached_dimension=dim,
            matched_key=matched_key,
        )

    return None
