"""Configuration Memory public exports (FR-21..FR-23)."""

from __future__ import annotations

from oasis.cm.config import CMConfig, compute_cm_config_hash, load_cm_config
from oasis.cm.retrieval import (
    CompletedRun,
    ConfigMemory,
    IncompatibleEmbeddingError,
    NamedEmbedder,
    Neighbour,
    RetrievalResult,
    cosine_similarity,
)
from oasis.cm.scope import MemoryScope
from oasis.cm.serialization import (
    EMBEDDING_BYTE_SIZE,
    EMBEDDING_DIM,
    pack_embedding,
    unpack_embedding,
)
from oasis.cm.store import InMemoryMemoryStore, MemoryEntry, MemoryStore

__all__ = [
    "EMBEDDING_BYTE_SIZE",
    "EMBEDDING_DIM",
    "CMConfig",
    "CompletedRun",
    "ConfigMemory",
    "InMemoryMemoryStore",
    "IncompatibleEmbeddingError",
    "MemoryEntry",
    "MemoryScope",
    "MemoryStore",
    "NamedEmbedder",
    "Neighbour",
    "RetrievalResult",
    "compute_cm_config_hash",
    "cosine_similarity",
    "load_cm_config",
    "pack_embedding",
    "unpack_embedding",
]
