"""Integration tests for Configuration Memory across multi-run store, exclusion, and XAI."""

from __future__ import annotations

import pytest

from oasis.cm.config import load_cm_config
from oasis.cm.retrieval import CompletedRun, ConfigMemory
from oasis.cm.serialization import pack_embedding, unpack_embedding
from oasis.cm.store import InMemoryMemoryStore
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.xai.decision_log import DecisionLog, InMemorySink, assert_all_justified


class DeterministicFakeEmbedder:
    def __init__(
        self,
        vectors: dict[str, list[float]],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self._vectors = vectors
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vectors[t]) for t in texts]


class TestConfigMemoryIntegration:
    """End-to-end store + leave-one-out retrieval + ablation clear + XAI checks."""

    def test_multi_run_store_exclusions_domain_and_all_decisions_justified(self) -> None:
        cfg = load_cm_config()
        store = InMemoryMemoryStore()
        sink = InMemorySink()
        log = DecisionLog(run_id="run-cm-int", sink=sink)
        embedder = DeterministicFakeEmbedder(
            {
                "Write unit tests for REST API pagination": [0.9, 0.1, 0.0, 0.0],
                "Synthesise 3 clinical trials on drug X": [0.0, 0.0, 0.9, 0.1],
                "Low quality failed run": [0.95, 0.05, 0.0, 0.0],
                "Build pagination pytest suite for FastAPI endpoint": [0.89, 0.11, 0.0, 0.0],
                "Summarise medical RCT evidence with citations": [0.02, 0.0, 0.92, 0.08],
            }
        )
        cm = ConfigMemory(cfg, store, embedder, log)

        # Store two passing runs (different domains/tasks) and skip one below threshold
        e1 = cm.maybe_store(
            CompletedRun(
                source_run_id="run-code-1",
                task_id="task-code-1",
                domain="code_generation",
                statement="Write unit tests for REST API pagination",
                complexity_profile={"mvts": 2},
                budget={"max_tokens": 80000, "max_cost_usd": 0.3},
                config={"team_size": 2, "topology": "linear"},
                quality=0.88,
                cost_usd=0.14,
                mem_id="mem-code-1",
            )
        )
        e2 = cm.maybe_store(
            CompletedRun(
                source_run_id="run-res-1",
                task_id="task-res-1",
                domain="research_qa",
                statement="Synthesise 3 clinical trials on drug X",
                complexity_profile={"mvts": 4},
                budget={"max_tokens": 200000, "max_cost_usd": 0.75},
                config={"team_size": 4, "topology": "hub_and_spoke"},
                quality=0.92,
                cost_usd=0.41,
                mem_id="mem-res-1",
            )
        )
        e_low = cm.maybe_store(
            CompletedRun(
                source_run_id="run-low-1",
                task_id="task-code-2",
                domain="code_generation",
                statement="Low quality failed run",
                complexity_profile={"mvts": 3},
                budget={"max_tokens": 80000, "max_cost_usd": 0.3},
                config={"team_size": 3, "topology": "linear"},
                quality=0.45,
                cost_usd=0.22,
            )
        )
        assert e1 is not None and e2 is not None and e_low is None
        assert len(store.all()) == 2

        # Paraphrase hits code_generation memory
        hit = cm.retrieve(
            "Build pagination pytest suite for FastAPI endpoint",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert hit.seed == {"team_size": 2, "topology": "linear"}
        assert hit.neighbours[0].mem_id == "mem-code-1"

        # Excluding task-code-1 suppresses same-task hit -> miss
        leaked = cm.retrieve(
            "Build pagination pytest suite for FastAPI endpoint",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset({"task-code-1"}),
        )
        assert leaked.seed is None
        assert [n.mem_id for n in leaked.neighbours] == ["mem-res-1"]

        # Optional domain filter narrows results without mutating store
        domain_hit = cm.retrieve(
            "Summarise medical RCT evidence with citations",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
            domain="research_qa",
        )
        assert domain_hit.seed == {"team_size": 4, "topology": "hub_and_spoke"}

        # clear() resets store for cold-start ablation arm
        store.clear()
        cold = cm.retrieve(
            "Build pagination pytest suite for FastAPI endpoint",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert cold.seed is None
        assert cold.neighbours == []

        assert [r.decision for r in sink.records] == [
            "store_config",
            "store_config",
            "skip_store",
            "retrieve_seed_hit",
            "retrieve_miss",
            "retrieve_seed_hit",
            "retrieve_miss",
        ]
        assert all(r.component == "CM" for r in sink.records)
        assert_all_justified(sink.records)
        assert not log.sealed

    def test_optional_real_minilm_paraphrase_vs_unrelated_cached_only(self, request: pytest.FixtureRequest) -> None:
        """Optional offline MiniLM smoke test: auto-skipped if weights not cached locally."""
        embedder = MiniLMEmbedder()
        try:
            vecs = embedder.embed(["test cache availability"])
        except (ImportError, RuntimeError):
            if request.config.getoption("--require-models"):
                raise
            pytest.skip("MiniLM unavailable. Run the offline model setup in docs/TESTING.md.")

        # Round-trip the 384-dim real MiniLM vector through serialization as well
        assert len(unpack_embedding(pack_embedding(vecs[0]))) == 384

        cfg = load_cm_config()
        store = InMemoryMemoryStore()
        log = DecisionLog(run_id="run-minilm-cm", sink=InMemorySink())
        cm = ConfigMemory(cfg, store, embedder, log)

        cm.maybe_store(
            CompletedRun(
                source_run_id="r-minilm-1",
                task_id="t-minilm-1",
                domain="code_generation",
                statement="Implement binary search in Python with edge case tests",
                complexity_profile={"mvts": 2},
                budget={"max_tokens": 50000},
                config={"team_size": 2, "topology": "linear"},
                quality=0.9,
                cost_usd=0.1,
            )
        )

        para = cm.retrieve(
            "Write a Python binary search function and unit test boundary conditions",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        unrel = cm.retrieve(
            "Bake sourdough bread at 450 degrees Fahrenheit with starter culture",
            exclude_run_ids=frozenset(),
            exclude_task_ids=frozenset(),
        )
        assert para.neighbours[0].similarity > unrel.neighbours[0].similarity
