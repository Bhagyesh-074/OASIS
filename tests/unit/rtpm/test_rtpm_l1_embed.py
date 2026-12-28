"""Unit tests for L1 embedding-drift scoring and Embedder contracts (FR-11)."""

from __future__ import annotations

import builtins
import sys
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import pytest

from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.embedder import Embedder, MiniLMEmbedder, load_encoder
from oasis.rtpm.l1_embed import cosine_similarity, score_l1


class FakeEmbedder:
    """Deterministic fake embedder returning hand-set vectors keyed by text."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vectors[t]) for t in texts]


class TestL1EmbedScore:
    """Pure cosine-drift scoring over hand-set vectors (FR-11)."""

    def test_fake_embedder_satisfies_protocol(self) -> None:
        embedder = FakeEmbedder({"a": [1.0, 0.0]})
        assert isinstance(embedder, Embedder)

    def test_known_similar_beats_known_dissimilar(self) -> None:
        cfg = RTPMConfig(task_weight=0.5)
        embedder = FakeEmbedder(
            {
                "task": [1.0, 0.0, 0.0],
                "role": [0.8, 0.6, 0.0],
                "similar_output": [0.96, 0.28, 0.0],
                "dissimilar_output": [0.0, 0.0, 1.0],
            }
        )

        sim_score = score_l1("similar_output", "task", "role", embedder, cfg)
        dis_score = score_l1("dissimilar_output", "task", "role", embedder, cfg)

        assert 0.0 <= dis_score < sim_score <= 1.0
        assert dis_score == pytest.approx(0.0)
        assert sim_score > 0.9

    @pytest.mark.parametrize(
        ("out_vec", "task_vec", "role_vec", "expected"),
        [
            # Negative cosine vs both contexts clips cleanly to 0.0
            ([-1.0, 0.0], [1.0, 0.0], [1.0, 0.0], 0.0),
            # Mixed negative and positive cosine yields net value clipped in [0, 1]
            ([-0.6, 0.8], [1.0, 0.0], [0.0, 1.0], 0.1),
            # Symmetric negative and positive cancellation yields 0.0
            ([-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], 0.0),
            # Identical alignment stays bounded at 1.0
            ([1.0, 0.0], [1.0, 0.0], [1.0, 0.0], 1.0),
        ],
    )
    def test_output_always_clipped_in_unit_interval(
        self,
        out_vec: Sequence[float],
        task_vec: Sequence[float],
        role_vec: Sequence[float],
        expected: float,
    ) -> None:
        cfg = RTPMConfig(task_weight=0.5)
        embedder = FakeEmbedder(
            {
                "out": list(out_vec),
                "task": list(task_vec),
                "role": list(role_vec),
            }
        )
        score = score_l1("out", "task", "role", embedder, cfg)
        assert 0.0 <= score <= 1.0
        assert score == pytest.approx(expected)

    def test_task_weight_controls_task_vs_role_balance(self) -> None:
        embedder = FakeEmbedder(
            {
                "out": [1.0, 0.0],
                "task": [1.0, 0.0],
                "role": [0.0, 1.0],
            }
        )
        task_only = score_l1(
            "out", "task", "role", embedder, RTPMConfig(task_weight=1.0)
        )
        role_only = score_l1(
            "out", "task", "role", embedder, RTPMConfig(task_weight=0.0)
        )
        balanced = score_l1(
            "out", "task", "role", embedder, RTPMConfig(task_weight=0.75)
        )

        assert task_only == pytest.approx(1.0)
        assert role_only == pytest.approx(0.0)
        assert balanced == pytest.approx(0.75)

    def test_cosine_similarity_rejects_mismatched_or_empty_vectors(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            cosine_similarity([], [])
        with pytest.raises(ValueError, match="equal length"):
            cosine_similarity([1.0, 0.0], [1.0])


class TestMiniLMEmbedderOfflineGuards:
    """Verify lazy loading, NFR-5 pinning, and offline error messages without loading weights."""

    @pytest.fixture(autouse=True)
    def clear_cache(self) -> None:
        load_encoder.cache_clear()

    @pytest.mark.parametrize("bad_model", ["", "   ", "all-MiniLM-latest"])
    def test_rejects_unpinned_or_blank_model_name(self, bad_model: str) -> None:
        with pytest.raises(ValueError, match="model"):
            MiniLMEmbedder(model_name=bad_model)

    def test_missing_sentence_transformers_raises_clear_import_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "sentence_transformers":
                raise ImportError("No module named 'sentence_transformers'")
            return real_import(name, *args, **kwargs)

        embedder = MiniLMEmbedder()
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        monkeypatch.setattr(builtins, "__import__", blocked_import)

        with pytest.raises(ImportError, match="sentence-transformers"):
            embedder.embed(["hello"])

    def test_missing_local_cache_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_mod = ModuleType("sentence_transformers")

        class StubSentenceTransformer:
            def __init__(self, model_name: str, *, revision: str, local_files_only: bool = False) -> None:
                assert local_files_only is True
                assert revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
                raise OSError("Local cache entry not found")

        fake_mod.SentenceTransformer = StubSentenceTransformer  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

        embedder = MiniLMEmbedder()
        with pytest.raises(RuntimeError, match="local_files_only=True"):
            embedder.embed(["hello"])


def test_encoder_cache_distinguishes_model_and_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    from oasis.tce import load_complexity_config
    from oasis.tce.heuristic import compute_skill_clusters, get_sbert_model

    loaded = []

    def load(name: str, *, revision: str | None, local_files_only: bool) -> object:
        assert local_files_only
        loaded.append((name, revision))
        return object()

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", load)
    load_encoder.cache_clear()
    try:
        first = get_sbert_model("fixture/encoder-v1")
        assert first is MiniLMEmbedder("fixture/encoder-v1")._load_model()
        config = load_complexity_config().model_copy(update={"sbert_model": "fixture/encoder-v2"})
        with pytest.raises(ValueError, match="fixture/encoder-v2"):
            compute_skill_clusters(["single"], config=config, embedder=MiniLMEmbedder("fixture/encoder-v1"))
        second = get_sbert_model(config.sbert_model)
        assert second is not first
        assert load_encoder("fixture/encoder-v2", "revision-b") is not second
        assert loaded == [("fixture/encoder-v1", None), ("fixture/encoder-v2", None),
                          ("fixture/encoder-v2", "revision-b")]
    finally:
        load_encoder.cache_clear()
