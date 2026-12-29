"""Configuration Memory storage gating and exact cosine k-NN retrieval (FR-21..FR-23)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from oasis.cm.config import CMConfig
from oasis.cm.store import MemoryEntry, MemoryStore
from oasis.xai.decision_log import DecisionLog


class IncompatibleEmbeddingError(ValueError):
    """The active encoder cannot compare vectors from this store."""


@runtime_checkable
class NamedEmbedder(Protocol):
    """Structural protocol for embedders exposing a pinned ``model_name`` and ``embed()``.

    Satisfied directly by :class:`oasis.rtpm.embedder.MiniLMEmbedder` and offline
    test fakes without modifying ``rtpm/``.
    """

    @property
    def model_name(self) -> str:
        """Pinned model identifier that generated the embeddings (NFR-5)."""
        ...  # pragma: no cover

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Encode *texts* into float vectors."""
        ...  # pragma: no cover


def _validate_pinned_model_name(model_name: Any) -> str:
    """Reject blank model names and unpinned aliases such as 'latest' (NFR-5)."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("embedder.model_name must be a non-empty pinned model string")
    clean = model_name.strip()
    if "latest" in clean.lower():
        raise ValueError(
            f"Unpinned embedder.model_name {clean!r} rejected under NFR-5 "
            "(aliases containing 'latest' are prohibited)"
        )
    return clean


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact pure-Python cosine similarity without assuming unit norm.

    Parameters
    ----------
    vec_a, vec_b:
        Equal-length non-empty sequences of finite floats.

    Returns
    -------
    float
        Exact cosine similarity in ``[-1.0, 1.0]``, or ``0.0`` if either vector
        has zero Euclidean norm.

    Raises
    ------
    ValueError
        If vectors are empty, differ in length, or contain non-finite floats.
    """
    if len(vec_a) == 0:
        raise ValueError("Vectors must be non-empty")
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        )

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for idx, (a, b) in enumerate(zip(vec_a, vec_b, strict=True)):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            raise TypeError(f"vec_a[{idx}] must be numeric, got {type(a).__name__}")
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise TypeError(f"vec_b[{idx}] must be numeric, got {type(b).__name__}")
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise ValueError("Embedding vectors must contain only finite floats")
        dot += fa * fb
        norm_a_sq += fa * fa
        norm_b_sq += fb * fb

    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        return 0.0

    sim = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    return max(-1.0, min(1.0, sim))


@dataclass(frozen=True)
class CompletedRun:
    """Run summary input accepted by :meth:`ConfigMemory.maybe_store` (FR-21)."""

    source_run_id: str
    task_id: str
    domain: str
    statement: str
    complexity_profile: dict[str, Any]
    budget: dict[str, Any]
    config: dict[str, Any]
    quality: float
    cost_usd: float
    mem_id: str | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class Neighbour:
    """Ranked memory neighbour returned in :class:`RetrievalResult` (FR-22)."""

    mem_id: str
    similarity: float
    prior_quality: float
    prior_cost_usd: float
    config: dict[str, Any]
    source_run_id: str
    task_id: str
    statement: str
    domain: str


@dataclass(frozen=True)
class RetrievalResult:
    """Result of exact cosine k-NN retrieval (FR-22, FR-23).

    Parameters
    ----------
    neighbours:
        Top-k ranked neighbours remaining after exclusion filters, even when their
        similarities fall below ``similarity_floor``.
    seed:
        Copy of the top neighbour's stored configuration ONLY when
        ``neighbours[0].similarity >= cfg.similarity_floor``; otherwise ``None``
        (a miss).
    """

    neighbours: list[Neighbour]
    seed: dict[str, Any] | None


def _extract_run_fields(run_result: CompletedRun | Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized fields from a :class:`CompletedRun` or mapping."""
    if isinstance(run_result, CompletedRun):
        return {
            "source_run_id": run_result.source_run_id,
            "task_id": run_result.task_id,
            "domain": run_result.domain,
            "statement": run_result.statement,
            "complexity_profile": run_result.complexity_profile,
            "budget": run_result.budget,
            "config": run_result.config,
            "quality": run_result.quality,
            "cost_usd": run_result.cost_usd,
            "mem_id": run_result.mem_id,
            "created_at": run_result.created_at,
        }
    if isinstance(run_result, Mapping):
        source_run_id = run_result.get("source_run_id") or run_result.get("run_id")
        complexity_profile = run_result.get("complexity_profile")
        if complexity_profile is None:
            complexity_profile = run_result.get("complexity")
        return {
            "source_run_id": source_run_id,
            "task_id": run_result.get("task_id"),
            "domain": run_result.get("domain"),
            "statement": run_result.get("statement"),
            "complexity_profile": complexity_profile,
            "budget": run_result.get("budget"),
            "config": run_result.get("config"),
            "quality": run_result.get("quality"),
            "cost_usd": run_result.get("cost_usd"),
            "mem_id": run_result.get("mem_id"),
            "created_at": run_result.get("created_at"),
        }
    raise TypeError(
        f"run_result must be CompletedRun or Mapping, got {type(run_result).__name__}"
    )


class ConfigMemory:
    """Configuration Memory store and exact cosine k-NN retriever (FR-21..FR-23).

    ASSUMPTIONS documented per project rules:
      - Uncalibrated defaults in ``config/cm.yaml``: ``k=3``,
        ``similarity_floor=0.75``, ``write_quality_threshold=0.7``.
      - Seed selection uses top-1 neighbour's config iff
        ``top_similarity >= cfg.similarity_floor``.
      - Deterministic ranking breaks exact similarity ties by higher
        ``prior_quality``, then lexicographically smaller ``mem_id``.
      - ``retrieve()`` applies no domain filter when ``domain=None``.
      - ``MemoryEntry.task_id`` is added beyond ``docs/DATABASE.md`` to enforce
        H5 same-task exclusion. Run-bound stores enforce it before returning candidates.

    Parameters
    ----------
    cfg:
        Validated :class:`~oasis.cm.config.CMConfig`. Required.
    store:
        :class:`~oasis.cm.store.MemoryStore` backend. Required.
    embedder:
        Injected :class:`NamedEmbedder` exposing ``.model_name`` and ``.embed()``.
        Required; no network or default model loading happens inside CM.
    decision_log:
        Shared run-level :class:`~oasis.xai.decision_log.DecisionLog`. Required; CM
        never creates or seals it.
    id_factory:
        Optional zero-arg ID generator for generated ``mem_id`` values.
    """

    def __init__(
        self,
        cfg: CMConfig,
        store: MemoryStore,
        embedder: NamedEmbedder,
        decision_log: DecisionLog,
        *,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        if not isinstance(cfg, CMConfig):
            raise TypeError(f"cfg must be CMConfig, got {type(cfg).__name__}")
        if store is None:
            raise TypeError("store is required and cannot be None")
        if embedder is None:
            raise TypeError("embedder is required and cannot be None")
        if decision_log is None:
            raise TypeError("decision_log is required and cannot be None")

        raw_model_name = getattr(embedder, "model_name", None)
        if raw_model_name is None and not hasattr(embedder, "model_name"):
            raise TypeError("embedder must expose a 'model_name' attribute")
        self._embed_model = _validate_pinned_model_name(raw_model_name)

        self._cfg = cfg
        self._store = store
        self._embedder = embedder
        self._decision_log = decision_log
        self._id_factory: Callable[[], str] = id_factory or (lambda: str(uuid.uuid4()))

    @property
    def embed_model(self) -> str:
        """Pinned model identifier bound to this Configuration Memory instance."""
        return self._embed_model

    def _validate_vector(self, raw_vec: Sequence[float]) -> list[float]:
        if not raw_vec:
            raise ValueError("Embedder returned an empty vector")
        out: list[float] = []
        for idx, val in enumerate(raw_vec):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(
                    f"Vector element at index {idx} must be numeric, "
                    f"got {type(val).__name__}"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Vector element at index {idx} must be finite; got {fval!r}"
                )
            out.append(fval)
        return out

    def maybe_store(
        self, run_result: CompletedRun | Mapping[str, Any]
    ) -> MemoryEntry | None:
        """Store completed run config iff ``quality >= cfg.write_quality_threshold`` (FR-21).

        Writes exactly one :class:`~oasis.xai.decision_log.DecisionRecord` with
        ``component='CM'`` and decision ``'store_config'`` or ``'skip_store'``.
        """
        self._decision_log.require_open()
        fields = _extract_run_fields(run_result)
        raw_quality = fields["quality"]
        if isinstance(raw_quality, bool) or not isinstance(raw_quality, (int, float)):
            raise TypeError(
                f"quality must be numeric, got {type(raw_quality).__name__}"
            )
        quality = float(raw_quality)
        if not math.isfinite(quality):
            raise ValueError(f"quality must be finite; got {quality!r}")

        raw_cost = fields["cost_usd"]
        if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
            raise TypeError(f"cost_usd must be numeric, got {type(raw_cost).__name__}")
        cost_usd = float(raw_cost)
        if not math.isfinite(cost_usd) or cost_usd < 0.0:
            raise ValueError(f"cost_usd must be finite and >= 0; got {cost_usd!r}")

        statement = fields["statement"]
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("statement must not be blank")

        source_run_id = fields["source_run_id"]
        task_id = fields["task_id"]
        domain = fields["domain"]
        if not isinstance(source_run_id, str) or not source_run_id.strip():
            raise ValueError("source_run_id must not be blank")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must not be blank")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must not be blank")

        if quality < self._cfg.write_quality_threshold:
            justification = (
                f"Skipped storing run {source_run_id!r} (task {task_id!r}, domain={domain!r}): "
                f"quality {quality:.4f} is below write_quality_threshold "
                f"{self._cfg.write_quality_threshold:.4f}."
            )
            self._decision_log.record(
                component="CM",
                decision="skip_store",
                inputs={
                    "source_run_id": source_run_id,
                    "task_id": task_id,
                    "domain": domain,
                    "quality": quality,
                    "write_quality_threshold": self._cfg.write_quality_threshold,
                    "cost_usd": cost_usd,
                },
                justification=justification,
            )
            return None

        vectors = self._embedder.embed([statement])
        if len(vectors) != 1:
            raise ValueError(
                f"Embedder must return 1 vector for 1 statement; got {len(vectors)}"
            )
        embedding = self._validate_vector(vectors[0])

        # Guard store compatibility explicitly regardless of MemoryStore implementation.
        for existing in self._store.all():
            if existing.embed_model != self._embed_model:
                raise ValueError(
                    f"Cannot store entry with embed_model={self._embed_model!r}: "
                    f"existing entry {existing.mem_id!r} uses {existing.embed_model!r}"
                )
            if len(existing.embedding) != len(embedding):
                raise ValueError(
                    f"Cannot store entry of dimension {len(embedding)}: "
                    f"existing entry {existing.mem_id!r} has dimension {len(existing.embedding)}"
                )

        mem_id_raw = fields.get("mem_id")
        mem_id = (
            str(mem_id_raw)
            if isinstance(mem_id_raw, str) and mem_id_raw.strip()
            else self._id_factory()
        )
        created_at_raw = fields.get("created_at")
        entry_kwargs: dict[str, Any] = {
            "mem_id": mem_id,
            "source_run_id": source_run_id,
            "task_id": task_id,
            "domain": domain,
            "statement": statement,
            "embedding": embedding,
            "embed_model": self._embed_model,
            "complexity_profile": fields["complexity_profile"],
            "budget": fields["budget"],
            "config": fields["config"],
            "quality": quality,
            "cost_usd": cost_usd,
        }
        if isinstance(created_at_raw, str) and created_at_raw.strip():
            entry_kwargs["created_at"] = created_at_raw

        entry = MemoryEntry(**entry_kwargs)
        self._store.add(entry)

        justification = (
            f"Stored run {source_run_id!r} (mem_id={entry.mem_id!r}, task={task_id!r}, "
            f"domain={domain!r}) in configuration memory: quality {quality:.4f} >= "
            f"write_quality_threshold {self._cfg.write_quality_threshold:.4f} "
            f"(embed_model={self._embed_model!r}, dim={len(embedding)})."
        )
        self._decision_log.record(
            component="CM",
            decision="store_config",
            inputs={
                "mem_id": entry.mem_id,
                "source_run_id": entry.source_run_id,
                "task_id": entry.task_id,
                "domain": entry.domain,
                "embed_model": entry.embed_model,
                "embedding_dim": len(embedding),
                "quality": quality,
                "write_quality_threshold": self._cfg.write_quality_threshold,
                "cost_usd": cost_usd,
            },
            justification=justification,
        )
        return entry

    def retrieve(
        self,
        statement: str,
        *,
        exclude_run_ids: AbstractSet[str],
        exclude_task_ids: AbstractSet[str],
        domain: str | None = None,
        task_id: str | None = None,
    ) -> RetrievalResult:
        """Run exact cosine k-NN over stored entries after explicit exclusions (FR-22, FR-23).

        ``exclude_run_ids`` and ``exclude_task_ids`` are **required** keyword-only
        arguments so cold-start ablation and H5 leave-one-task-out callers cannot
        omit leakage exclusions silently. These exclusions only narrow the eligible store.
        The current run is always excluded, even for an empty caller set.
        """
        self._decision_log.require_open()
        if not isinstance(exclude_run_ids, AbstractSet):
            raise TypeError(
                "exclude_run_ids must be a set/frozenset, "
                f"got {type(exclude_run_ids).__name__}"
            )
        if not isinstance(exclude_task_ids, AbstractSet):
            raise TypeError(
                "exclude_task_ids must be a set/frozenset, "
                f"got {type(exclude_task_ids).__name__}"
            )
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("statement must not be blank")
        if domain is not None and (not isinstance(domain, str) or not domain.strip()):
            raise ValueError("domain must not be blank when provided")

        q_vecs = self._embedder.embed([statement])
        if len(q_vecs) != 1:
            raise ValueError(
                f"Embedder must return 1 query vector for statement; got {len(q_vecs)}"
            )
        query_vec = self._validate_vector(q_vecs[0])

        all_entries = self._store.all()
        after_exclusions = [
            entry for entry in all_entries
            if entry.source_run_id != self._decision_log.run_id
            and entry.source_run_id not in exclude_run_ids
            and entry.task_id != task_id and entry.task_id not in exclude_task_ids
        ]
        excluded_count = len(all_entries) - len(after_exclusions)
        candidates = [entry for entry in after_exclusions if domain is None or entry.domain == domain]
        for entry in candidates:
            if entry.embed_model != self._embed_model:
                raise IncompatibleEmbeddingError(
                    f"Mixed embedding models during retrieval: stored entry {entry.mem_id!r} "
                    f"uses {entry.embed_model!r}, active embedder uses {self._embed_model!r}"
                )
            if len(entry.embedding) != len(query_vec):
                raise IncompatibleEmbeddingError(
                    f"Embedding dimension mismatch during retrieval: stored entry {entry.mem_id!r} "
                    f"has length {len(entry.embedding)}, query vector has length {len(query_vec)}"
                )

        scored: list[tuple[float, MemoryEntry]] = [
            (cosine_similarity(query_vec, entry.embedding), entry)
            for entry in candidates
        ]
        scored.sort(key=lambda item: (-item[0], -item[1].quality, item[1].mem_id))

        top_pairs = scored[: self._cfg.k]
        neighbours = [
            Neighbour(
                mem_id=entry.mem_id,
                similarity=sim,
                prior_quality=entry.quality,
                prior_cost_usd=entry.cost_usd,
                config=dict(entry.config), source_run_id=entry.source_run_id,
                task_id=entry.task_id, statement=entry.statement, domain=entry.domain,
            )
            for sim, entry in top_pairs
        ]

        if neighbours and neighbours[0].similarity >= self._cfg.similarity_floor:
            seed: dict[str, Any] | None = dict(neighbours[0].config)
            decision_name = "retrieve_seed_hit"
            top_sim: float | None = neighbours[0].similarity
            justification = (
                f"Configuration memory hit: top neighbour {neighbours[0].mem_id!r} scored "
                f"cosine similarity {neighbours[0].similarity:.4f} >= floor "
                f"{self._cfg.similarity_floor:.4f} across {len(candidates)} candidate(s) "
                f"({excluded_count} excluded from store of size {len(all_entries)})."
            )
        else:
            seed = None
            decision_name = "retrieve_miss"
            top_sim = neighbours[0].similarity if neighbours else None
            if top_sim is None:
                justification = (
                    f"Configuration memory miss: 0 eligible candidate(s) remained "
                    f"after excluding {excluded_count} entry/entries from store of size "
                    f"{len(all_entries)} (similarity_floor={self._cfg.similarity_floor:.4f})."
                )
            else:
                justification = (
                    f"Configuration memory miss: best similarity {top_sim:.4f} "
                    f"(neighbour {neighbours[0].mem_id!r}) is below similarity_floor "
                    f"{self._cfg.similarity_floor:.4f} across {len(candidates)} candidate(s) "
                    f"({excluded_count} excluded from store of size {len(all_entries)})."
                )

        self._decision_log.record(
            component="CM",
            decision=decision_name,
            inputs={
                "similarity": top_sim,
                "embed_model": self._embed_model,
                "domain": domain,
                "similarity_floor": self._cfg.similarity_floor,
                "k": self._cfg.k,
                "excluded_count": excluded_count,
                "store_size": len(all_entries),
                "candidate_count": len(candidates),
                "neighbour_count": len(neighbours),
                "task_id": task_id,
                "excluded_task_ids": sorted(exclude_task_ids | ({task_id} if task_id else set())),
                "excluded_run_ids": sorted(exclude_run_ids | {self._decision_log.run_id}),
                "neighbours": [
                    {"mem_id": n.mem_id, "source_run_id": n.source_run_id,
                     "task_id": n.task_id, "similarity": n.similarity} for n in neighbours
                ],
                "selected_mem_id": neighbours[0].mem_id if seed is not None else None,
            },
            justification=justification,
        )

        return RetrievalResult(neighbours=neighbours, seed=seed)
