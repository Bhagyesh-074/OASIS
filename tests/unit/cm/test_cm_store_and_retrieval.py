"""Unit tests for ConfigMemory store gating, exact cosine k-NN, and exclusions (FR-21..23, H5)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from oasis.cm.config import CMConfig
from oasis.cm.retrieval import (
    CompletedRun,
    ConfigMemory,
    NamedEmbedder,
    cosine_similarity,
)
from oasis.cm.store import InMemoryMemoryStore, MemoryEntry, MemoryStore
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified

PINNED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FakeEmbedder:
    """Deterministic compact-vector embedder exposing pinned .model_name."""

    def __init__(
        self,
        vectors: dict[str, list[float]],
        *,
        model_name: str = PINNED_MODEL,
    ) -> None:
        self._vectors = vectors
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vectors[t]) for t in texts]


@dataclass
class BadNoModelEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def _make_cm(
    vectors: dict[str, list[float]],
    *,
    k: int = 3,
    floor: float = 0.75,
    write_thresh: float = 0.7,
    model_name: str = PINNED_MODEL,
    store: MemoryStore | None = None,
) -> tuple[ConfigMemory, MemoryStore, InMemorySink, DecisionLog]:
    cfg = CMConfig(k=k, similarity_floor=floor, write_quality_threshold=write_thresh)
    resolved_store = store if store is not None else InMemoryMemoryStore()
    sink = InMemorySink()
    log = DecisionLog(run_id="run-cm-test", sink=sink)
    cm = ConfigMemory(cfg, resolved_store, FakeEmbedder(vectors, model_name=model_name), log)
    return cm, resolved_store, sink, log


def _run(
    run_id: str,
    task_id: str,
    statement: str,
    quality: float,
    *,
    team_size: int = 2,
    domain: str = "code_generation",
    cost_usd: float = 0.25,
    mem_id: str | None = None,
) -> CompletedRun:
    return CompletedRun(
        source_run_id=run_id,
        task_id=task_id,
        domain=domain,
        statement=statement,
        complexity_profile={"subtasks": 3, "skill_clusters": 2, "dep_density": 0.4},
        budget={"max_tokens": 50000, "max_cost_usd": 0.5, "max_wall_seconds": 120, "max_calls": 30},
        config={"team_size": team_size, "topology": "linear"},
        quality=quality,
        cost_usd=cost_usd,
        mem_id=mem_id,
    )


class TestConfigMemoryConstruction:
    """All dependencies required and NFR-5 embedder validation enforced."""

    def test_fake_embedder_satisfies_named_embedder_protocol(self) -> None:
        assert isinstance(FakeEmbedder({"x": [1.0, 0.0]}), NamedEmbedder)
        assert not isinstance(BadNoModelEmbedder(), NamedEmbedder)

    def test_requires_all_four_constructor_arguments(self) -> None:
        cfg = CMConfig()
        store = InMemoryMemoryStore()
        emb = FakeEmbedder({"x": [1.0, 0.0]})
        log = DecisionLog(run_id="r", sink=InMemorySink())
        with pytest.raises(TypeError):
            ConfigMemory(cfg, store, emb)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            ConfigMemory(cfg, store, None, log)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_model", ["", "   ", "all-MiniLM-latest"])
    def test_rejects_blank_or_unpinned_embedder_model_name(
        self, bad_model: str
    ) -> None:
        with pytest.raises(ValueError, match="model_name"):
            _make_cm({"x": [1.0, 0.0]}, model_name=bad_model)


class TestMaybeStoreFR21:
    """Quality threshold gating and field persistence (FR-21, FR-24)."""

    def test_stores_at_or_above_threshold_and_skips_below(self) -> None:
        cm, store, sink, _ = _make_cm(
            {
                "good_exact": [1.0, 0.0],
                "low_run": [0.0, 1.0],
            },
            write_thresh=0.7,
        )

        # Below threshold -> not stored, logs skip_store
        skipped = cm.maybe_store(_run("run-low", "t-1", "low_run", quality=0.699))
        assert skipped is None
        assert len(store.all()) == 0
        assert sink.records[-1].component == "CM"
        assert sink.records[-1].decision == "skip_store"

        # Exact threshold -> stored with every expected field, logs store_config
        stored = cm.maybe_store(
            _run("run-ok", "t-2", "good_exact", quality=0.7, mem_id="mem-exact")
        )
        assert stored is not None
        assert len(store.all()) == 1
        assert stored.mem_id == "mem-exact"
        assert stored.source_run_id == "run-ok"
        assert stored.task_id == "t-2"
        assert stored.domain == "code_generation"
        assert stored.statement == "good_exact"
        assert stored.embedding == [1.0, 0.0]
        assert stored.embed_model == PINNED_MODEL
        assert stored.complexity_profile == {
            "subtasks": 3,
            "skill_clusters": 2,
            "dep_density": 0.4,
        }
        assert stored.budget["max_tokens"] == 50000
        assert stored.config == {"team_size": 2, "topology": "linear"}
        assert stored.quality == pytest.approx(0.7)
        assert stored.cost_usd == pytest.approx(0.25)
        assert stored.created_at
        assert sink.records[-1].component == "CM"
        assert sink.records[-1].decision == "store_config"
        assert len(sink.records) == 2
        assert_all_justified(sink.records)


class TestRetrieveFR22AndFR23AndH5:
    """Exact cosine k-NN, similarity floor, exclusions, tie-breaks, and H5 leakage."""

    def test_paraphrase_above_floor_returns_seed_and_unrelated_below_floor_lists_neighbours(
        self,
    ) -> None:
        cm, _, sink, _ = _make_cm(
            {
                "stored": [10.0, 0.0, 0.0],  # non-unit vector -> exact cosine invariant
                "paraphrase": [1.8, 0.4, 0.0],  # cos ~ 0.976 >= 0.75
                "unrelated": [0.0, 1.0, 0.0],  # cos = 0.0 < 0.75
            },
            floor=0.75,
        )
        cm.maybe_store(_run("r-1", "t-1", "stored", quality=0.9, team_size=4, mem_id="m-1"))

        hit = cm.retrieve(
            "paraphrase",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert hit.seed == {"team_size": 4, "topology": "linear"}
        assert len(hit.neighbours) == 1
        assert hit.neighbours[0].mem_id == "m-1"
        assert hit.neighbours[0].similarity > 0.9
        assert sink.records[-1].decision == "retrieve_seed_hit"

        miss = cm.retrieve(
            "unrelated",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert miss.seed is None
        assert len(miss.neighbours) == 1
        assert miss.neighbours[0].mem_id == "m-1"
        assert miss.neighbours[0].similarity == pytest.approx(0.0)
        assert sink.records[-1].decision == "retrieve_miss"
        assert_all_justified(sink.records)

    def test_k_limit_ordering_and_deterministic_tie_breaks_and_zero_norm(self) -> None:
        cm, _, _, _ = _make_cm(
            {
                "s1": [1.0, 0.0],
                "s2": [1.0, 0.0],
                "s3": [1.0, 0.0],
                "s4": [0.8, 0.6],
                "zero": [0.0, 0.0],
                "query": [2.0, 0.0],
            },
            k=3,
            floor=0.75,
        )
        # Same similarity (1.0): s3 (q=0.95) beats s2 & s1 (q=0.80); tie broken by mem_id 'm-a' < 'm-b'
        cm.maybe_store(_run("r1", "t1", "s1", quality=0.80, team_size=2, mem_id="m-b"))
        cm.maybe_store(_run("r2", "t2", "s2", quality=0.80, team_size=3, mem_id="m-a"))
        cm.maybe_store(_run("r3", "t3", "s3", quality=0.95, team_size=5, mem_id="m-c"))
        cm.maybe_store(_run("r4", "t4", "s4", quality=0.99, team_size=6, mem_id="m-d"))
        assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

        res = cm.retrieve(
            "query",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert [n.mem_id for n in res.neighbours] == ["m-c", "m-a", "m-b"]
        assert res.seed == {"team_size": 5, "topology": "linear"}

        # Empty store gives clean miss
        empty_cm, _, empty_sink, _ = _make_cm({"query": [1.0, 0.0]})
        empty_res = empty_cm.retrieve(
            "query",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert empty_res.neighbours == []
        assert empty_res.seed is None
        assert empty_sink.records[-1].decision == "retrieve_miss"

    @pytest.mark.parametrize("floor, expected_hit", [(0.75, True), (0.750001, False)])
    def test_exact_top_three_and_inclusive_threshold(self, floor: float, expected_hit: bool) -> None:
        vectors = {"query": [2.0, 0.0], "a": [3.0, 7.0 ** 0.5], "b": [6.0, 8.0],
                   "c": [0.0, 3.0], "d": [-10.0, 0.0]}
        cm, _, sink, _ = _make_cm(vectors, floor=floor)
        for key in ("d", "b", "c", "a"):
            cm.maybe_store(_run(f"run-{key}", key, key, 0.9, mem_id=key))
        result = cm.retrieve("query", exclude_run_ids=set(), exclude_task_ids=set())
        assert [item.mem_id for item in result.neighbours] == ["a", "b", "c"]
        assert [item.similarity for item in result.neighbours] == pytest.approx([0.75, 0.6, 0.0])
        assert (result.seed is not None) == expected_hit
        assert sink.records[-1].decision == ("retrieve_seed_hit" if expected_hit else "retrieve_miss")

    def test_exclusions_required_keyword_args_clear_and_h5_leakage_prevention(self) -> None:
        cm, store, _, _ = _make_cm(
            {
                "task_T_stmt": [1.0, 0.0],
                "task_other_stmt": [0.0, 1.0],
            },
            floor=0.75,
        )
        cm.maybe_store(
            _run("run-T-1", "task-T", "task_T_stmt", quality=0.9, team_size=3, mem_id="m-t1")
        )
        cm.maybe_store(
            _run("run-T-2", "task-T", "task_T_stmt", quality=0.95, team_size=4, mem_id="m-t2")
        )
        cm.maybe_store(
            _run("run-O-1", "task-O", "task_other_stmt", quality=0.85, team_size=2, mem_id="m-o1")
        )

        # Missing required keyword exclusion arguments must raise TypeError
        with pytest.raises(TypeError):
            cm.retrieve("task_T_stmt")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            cm.retrieve("task_T_stmt", exclude_run_ids=frozenset())  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            cm.retrieve("task_T_stmt", exclude_task_ids=frozenset())  # type: ignore[call-arg]

        scoped = cm.retrieve(
            "task_T_stmt", task_id="task-T", exclude_run_ids=set(), exclude_task_ids=set(),
        )
        assert [n.mem_id for n in scoped.neighbours] == ["m-o1"] and scoped.seed is None

        # H5 explicit leakage check:
        # 1) Without task exclusion, same-task memory returns seed
        unexcluded = cm.retrieve(
            "task_T_stmt",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert unexcluded.seed == {"team_size": 4, "topology": "linear"}

        # 2) Excluding single run_id removes that run only (m-t1 still matches)
        run_excl = cm.retrieve(
            "task_T_stmt",
            exclude_run_ids=frozenset({"run-T-2"}),
            exclude_task_ids=frozenset(),
        )
        assert [n.mem_id for n in run_excl.neighbours] == ["m-t1", "m-o1"]
        assert run_excl.seed == {"team_size": 3, "topology": "linear"}

        # 3) Excluding task_id={"task-T"} removes ALL entries of task-T -> no seed!
        task_excl = cm.retrieve(
            "task_T_stmt",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset({"task-T"}),
        )
        assert [n.mem_id for n in task_excl.neighbours] == ["m-o1"]
        assert task_excl.seed is None

        # Excluding the only matching entry in a single-entry store yields miss
        store.clear()
        assert store.all() == []
        cm.maybe_store(
            _run("only-run", "only-task", "task_T_stmt", quality=0.9, mem_id="m-only")
        )
        only_excl = cm.retrieve(
            "task_T_stmt",
            exclude_run_ids=frozenset({"only-run"}),
            exclude_task_ids=frozenset(),
        )
        assert only_excl.neighbours == []
        assert only_excl.seed is None


class TestModelAndDimensionMismatchErrors:
    """Mixed models and mismatched vector dimensions must raise ValueError explicitly."""

    def test_mixed_embed_models_raises_value_error_naming_both_models(self) -> None:
        store = InMemoryMemoryStore()
        cm_a, _, _, _ = _make_cm(
            {"stmt": [1.0, 0.0, 0.0]},
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            store=store,
        )
        cm_a.maybe_store(_run("r1", "t1", "stmt", quality=0.9, mem_id="m-a"))

        # Second ConfigMemory using a different embed_model queries the same store
        cm_b, _, _, _ = _make_cm(
            {"stmt": [1.0, 0.0, 0.0]},
            model_name="BAAI/bge-small-en-v1.5",
            store=store,
        )
        with pytest.raises(ValueError) as exc_info:
            cm_b.retrieve(
                "stmt",
                exclude_run_ids=frozenset(),
                exclude_task_ids=frozenset(),
            )
        msg = str(exc_info.value)
        assert "sentence-transformers/all-MiniLM-L6-v2" in msg
        assert "BAAI/bge-small-en-v1.5" in msg

        # Store also forbids adding mixed-model entries directly
        with pytest.raises(ValueError, match="embed_model"):
            store.add(
                MemoryEntry(
                    mem_id="m-bad",
                    source_run_id="r2",
                    task_id="t2",
                    domain="code_generation",
                    statement="x",
                    embedding=[1.0, 0.0, 0.0],
                    embed_model="BAAI/bge-small-en-v1.5",
                    complexity_profile={},
                    budget={},
                    config={},
                    quality=0.9,
                    cost_usd=0.1,
                )
            )

    def test_vector_dimension_mismatch_raises_value_error(self) -> None:
        store = InMemoryMemoryStore()
        cm_3d, _, _, _ = _make_cm({"stmt": [1.0, 0.0, 0.0]}, store=store)
        cm_3d.maybe_store(_run("r1", "t1", "stmt", quality=0.9, mem_id="m-3d"))

        # Query vector has length 2 != stored length 3 -> must raise ValueError
        cm_2d, _, _, _ = _make_cm({"query": [1.0, 0.0]}, store=store)
        with pytest.raises(ValueError, match="dimension mismatch"):
            cm_2d.retrieve(
                "query",
                exclude_run_ids=frozenset(),
                exclude_task_ids=frozenset(),
            )

        # Store also forbids adding mismatched vector length directly
        with pytest.raises(ValueError, match="dimension mismatch"):
            store.add(
                MemoryEntry(
                    mem_id="m-2d",
                    source_run_id="r2",
                    task_id="t2",
                    domain="code_generation",
                    statement="y",
                    embedding=[1.0, 0.0],
                    embed_model=PINNED_MODEL,
                    complexity_profile={},
                    budget={},
                    config={},
                    quality=0.9,
                    cost_usd=0.1,
                )
            )
