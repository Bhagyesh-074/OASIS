"""Replacement Engine public exports (FR-16..FR-20, ADR-007)."""

from __future__ import annotations

from oasis.replacement.config import (
    REQUIRED_DIMENSIONS,
    ReplacementConfig,
    compute_replacement_config_hash,
    load_replacement_config,
    validate_templates_exist,
)
from oasis.replacement.engine import (
    AdapterCapabilitiesLike,
    HandoffBudgetNegotiator,
    ReplacementEngine,
    SwapAdapter,
)
from oasis.replacement.events import (
    VALID_OUTCOMES,
    VALID_SWAP_MODES,
    InMemoryReplacementEventSink,
    Outcome,
    ReplacementEvent,
    ReplacementEventSink,
    SwapMode,
)
from oasis.replacement.handoff import (
    BuiltHandoff,
    HandoffBuilder,
    HandoffEstimator,
    default_handoff_estimator,
)
from oasis.replacement.selector import TemplateChoice, select_template
from oasis.replacement.templates import (
    AgentTemplate,
    TemplateLibrary,
    load_template_library,
)

__all__ = [
    "REQUIRED_DIMENSIONS",
    "VALID_OUTCOMES",
    "VALID_SWAP_MODES",
    "AdapterCapabilitiesLike",
    "AgentTemplate",
    "BuiltHandoff",
    "HandoffBudgetNegotiator",
    "HandoffBuilder",
    "HandoffEstimator",
    "InMemoryReplacementEventSink",
    "Outcome",
    "ReplacementConfig",
    "ReplacementEngine",
    "ReplacementEvent",
    "ReplacementEventSink",
    "SwapAdapter",
    "SwapMode",
    "TemplateChoice",
    "TemplateLibrary",
    "compute_replacement_config_hash",
    "default_handoff_estimator",
    "load_replacement_config",
    "load_template_library",
    "select_template",
    "validate_templates_exist",
]
