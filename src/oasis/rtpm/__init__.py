"""Runtime Performance Monitor (RTPM) public exports (FR-11, FR-12, FR-14, FR-15)."""

from __future__ import annotations

from oasis.rtpm.config import (
    RTPMConfig,
    composite,
    compute_rtpm_config_hash,
    load_rtpm_config,
)
from oasis.rtpm.embedder import (
    DEFAULT_EMBED_MODEL,
    EMBED_DIM,
    Embedder,
    MiniLMEmbedder,
)
from oasis.rtpm.escalation import (
    EscalationDecision,
    EscalationReason,
    should_escalate,
)
from oasis.rtpm.l1_embed import cosine_similarity, score_l1
from oasis.rtpm.rolling_window import FlagEvent, RollingWindow
from oasis.rtpm.scores import (
    VALID_SCORE_LAYERS,
    DuplicateLayerScoreError,
    InMemoryScoreSink,
    ScoreLayer,
    ScoreRecord,
    ScoreSink,
)

__all__ = [
    "DEFAULT_EMBED_MODEL",
    "EMBED_DIM",
    "VALID_SCORE_LAYERS",
    "DuplicateLayerScoreError",
    "Embedder",
    "EscalationDecision",
    "EscalationReason",
    "FlagEvent",
    "InMemoryScoreSink",
    "MiniLMEmbedder",
    "RTPMConfig",
    "RollingWindow",
    "ScoreLayer",
    "ScoreRecord",
    "ScoreSink",
    "composite",
    "compute_rtpm_config_hash",
    "cosine_similarity",
    "load_rtpm_config",
    "score_l1",
    "should_escalate",
]
