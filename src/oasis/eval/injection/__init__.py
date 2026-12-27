"""OASIS failure injection harness and ground-truth recall package (FR-28, ADR-014).

Provides:
- FailureType and Severity enums matching the SQLite schema in docs/DATABASE.md.
- InjectedFailure ground-truth record structure.
- Pure deterministic mutators for all six failure taxonomy types.
- Hash-seeded, deterministic Injector with accounting statistics.
- InjectionSink and InMemoryInjectionSink for record persistence.
- compute_recall_table for disaggregated supervisory recall evaluation.
"""

from __future__ import annotations

from oasis.eval.injection.config import (
    InjectionConfig,
    compute_injection_config_hash,
    load_injection_config,
)
from oasis.eval.injection.injector import (
    InjectionResult,
    InjectionStats,
    Injector,
)
from oasis.eval.injection.mutators import (
    MutationResult,
    compute_token_metrics,
    is_applicable,
    mutate_confident_contradiction,
    mutate_fabricated_citation,
    mutate_numeric_perturb,
    mutate_silent_truncation,
    mutate_subtask_substitution,
    mutate_topical_drift,
)
from oasis.eval.injection.recall import (
    RecallCell,
    RecallTable,
    compute_recall_table,
)
from oasis.eval.injection.sink import (
    InjectionSink,
    InMemoryInjectionSink,
)
from oasis.eval.injection.taxonomy import (
    FailureType,
    InjectedFailure,
    Severity,
)

__all__ = [
    "FailureType",
    "InMemoryInjectionSink",
    "InjectedFailure",
    "InjectionConfig",
    "InjectionResult",
    "InjectionSink",
    "InjectionStats",
    "Injector",
    "MutationResult",
    "RecallCell",
    "RecallTable",
    "Severity",
    "compute_injection_config_hash",
    "compute_recall_table",
    "compute_token_metrics",
    "is_applicable",
    "load_injection_config",
    "mutate_confident_contradiction",
    "mutate_fabricated_citation",
    "mutate_numeric_perturb",
    "mutate_silent_truncation",
    "mutate_subtask_substitution",
    "mutate_topical_drift",
]
