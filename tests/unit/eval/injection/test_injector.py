"""Unit tests for the Injector class (FR-28, ADR-014, Ruling 2, Ruling 4)."""

from __future__ import annotations

import pytest

from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.injector import Injector
from oasis.eval.injection.sink import InMemoryInjectionSink
from oasis.eval.injection.taxonomy import FailureType, Severity


@pytest.fixture
def base_config() -> InjectionConfig:
    return InjectionConfig(
        enabled=True,
        rate=0.5,
        types=(
            FailureType.NUMERIC_PERTURB,
            FailureType.FABRICATED_CITATION,
            FailureType.SILENT_TRUNCATION,
            FailureType.SUBTASK_SUBSTITUTION,
            FailureType.TOPICAL_DRIFT,
            FailureType.CONFIDENT_CONTRADICTION,
        ),
        severity_weights={
            Severity.SUBTLE: 1.0,
            Severity.MODERATE: 1.0,
            Severity.GROSS: 1.0,
        },
        min_tokens=20,
        min_truncation_chars=100,
        citation_patterns={"doi": True, "url": True, "author_year": True},
    )


@pytest.fixture
def sample_text_50_tokens() -> str:
    words = [
        "In", "this", "benchmark", "evaluation", "the", "experimental", "result", "demonstrates",
        "that", "the", "latency", "is", "4.2", "seconds", "across", "twenty", "worker", "nodes.",
        "Furthermore", "the", "methodological", "assumptions", "match", "prior", "work", "by",
        "Vaswani et al., 2017", "and", "data", "can", "be", "reproduced", "via",
        "https://oasis-benchmark.org/data.", "Overall", "performance", "increases", "monotonically",
        "with", "team", "size", "and", "budget", "allocation", "throughout", "the", "entire", "run."
    ]
    return " ".join(words)


@pytest.fixture
def off_topic_bank() -> list[str]:
    return [
        "Baking artisan sourdough bread requires hydration calculation and cold fermentation.",
        "Gardening heirloom tomatoes in container pots requires adequate nitrogen and staking.",
    ]


@pytest.fixture
def substitution_pool() -> list[str]:
    return [
        "Alternative customer support response detailing credit refund procedures for accounts.",
        "Completely different code generation subtask involving red-black tree rebalancing logic.",
    ]


class TestInjectorConstruction:
    """Tests for Injector dependency validation."""

    def test_requires_all_three_arguments(
        self, base_config: InjectionConfig, off_topic_bank: list[str]
    ) -> None:
        sink = InMemoryInjectionSink()
        with pytest.raises(TypeError, match="cfg must be an InjectionConfig"):
            Injector(None, sink, off_topic_bank)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="sink must be provided"):
            Injector(base_config, None, off_topic_bank)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="off_topic_bank must be a Sequence"):
            Injector(base_config, sink, None)  # type: ignore[arg-type]

    def test_rejects_empty_off_topic_bank(
        self, base_config: InjectionConfig
    ) -> None:
        sink = InMemoryInjectionSink()
        with pytest.raises(ValueError, match="must contain at least one non-empty string"):
            Injector(base_config, sink, [])


class TestInjectorDeterminismAndCollsions:
    """Tests for deterministic seeding, inj_id generation, and collision safety."""

    def test_same_inputs_produce_identical_draw_and_record(
        self,
        base_config: InjectionConfig,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        sink1 = InMemoryInjectionSink()
        inj1 = Injector(base_config, sink1, off_topic_bank)
        res1 = inj1.maybe_inject(
            sample_text_50_tokens,
            scope_key="task_001:seed_1",
            run_id="run_A",
            agent_id="agent_worker",
            step=3,
            substitution_pool=substitution_pool,
        )

        sink2 = InMemoryInjectionSink()
        inj2 = Injector(base_config, sink2, off_topic_bank)
        res2 = inj2.maybe_inject(
            sample_text_50_tokens,
            scope_key="task_001:seed_1",
            run_id="run_A",
            agent_id="agent_worker",
            step=3,
            substitution_pool=substitution_pool,
        )

        assert res1.text == res2.text
        assert res1.record == res2.record
        assert len(sink1) == len(sink2) == (1 if res1.record else 0)

    def test_same_scope_key_different_run_id_gives_equal_draw_and_distinct_inj_id(
        self,
        base_config: InjectionConfig,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        """Ruling 2: same task/seed receives equal draw across arms, but inj_ids differ."""
        sink = InMemoryInjectionSink()
        inj = Injector(base_config, sink, off_topic_bank)

        # Run A
        res_a = inj.maybe_inject(
            sample_text_50_tokens,
            scope_key="eval_task_42:seed_7",
            run_id="run_arm_vanilla",
            agent_id="agent_0",
            step=1,
            substitution_pool=substitution_pool,
        )

        # Run B (different arm, same scope_key)
        res_b = inj.maybe_inject(
            sample_text_50_tokens,
            scope_key="eval_task_42:seed_7",
            run_id="run_arm_full",
            agent_id="agent_0",
            step=1,
            substitution_pool=substitution_pool,
        )

        if res_a.record is not None and res_b.record is not None:
            # Corrupted text and mutation must be identical
            assert res_a.text == res_b.text
            assert res_a.record.failure_type == res_b.record.failure_type
            assert res_a.record.severity == res_b.record.severity
            # Primary key inj_id MUST differ because run_id is in inj_id
            assert res_a.record.inj_id != res_b.record.inj_id
            assert res_a.record.run_id == "run_arm_vanilla"
            assert res_b.record.run_id == "run_arm_full"

    def test_json_dumps_colon_collision_prevention(
        self,
        base_config: InjectionConfig,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        """Ruling 2: json.dumps([scope, agent, step]) avoids colon-concatenation collision."""
        sink = InMemoryInjectionSink()
        inj = Injector(base_config, sink, off_topic_bank)

        # Case 1: scope_key="a:b", agent_id="c"
        res1 = inj.maybe_inject(
            sample_text_50_tokens,
            scope_key="a:b",
            run_id="run_1",
            agent_id="c",
            step=1,
            substitution_pool=substitution_pool,
        )

        # Case 2: scope_key="a", agent_id="b:c"
        res2 = inj.maybe_inject(
            sample_text_50_tokens,
            scope_key="a",
            run_id="run_1",
            agent_id="b:c",
            step=1,
            substitution_pool=substitution_pool,
        )

        if res1.record and res2.record:
            # Must not collide in primary key
            assert res1.record.inj_id != res2.record.inj_id


class TestInjectorBehaviors:
    """Tests for enabled=False, min_tokens, rate, and sink timing."""

    def test_disabled_injector_returns_unchanged_text_and_no_record(
        self,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        cfg = InjectionConfig(
            enabled=False,  # Disabled
            rate=1.0,  # 100% rate if enabled
            types=(FailureType.NUMERIC_PERTURB,),
            severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 1.0, Severity.GROSS: 1.0},
            min_tokens=20,
            min_truncation_chars=100,
            citation_patterns={"doi": True},
        )
        sink = InMemoryInjectionSink()
        inj = Injector(cfg, sink, off_topic_bank)

        res = inj.maybe_inject(
            sample_text_50_tokens,
            scope_key="task_001",
            run_id="run_001",
            agent_id="worker",
            step=1,
            substitution_pool=substitution_pool,
        )

        assert res.text == sample_text_50_tokens
        assert res.record is None
        assert len(sink) == 0
        assert inj.stats.attempts == 0
        assert inj.stats.injected == 0

    def test_short_text_below_min_tokens_counted_as_gated_min_tokens(
        self,
        base_config: InjectionConfig,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        """Text below min_tokens is counted as gated_min_tokens without testing types."""
        sink = InMemoryInjectionSink()
        cfg_100 = InjectionConfig(
            enabled=True,
            rate=1.0,
            types=base_config.types,
            severity_weights=base_config.severity_weights,
            min_tokens=25,
            min_truncation_chars=100,
            citation_patterns=base_config.citation_patterns,
        )
        inj = Injector(cfg_100, sink, off_topic_bank)
        short_text = "Only five words in text."

        res = inj.maybe_inject(
            short_text,
            scope_key="task_short",
            run_id="run_short",
            agent_id="worker",
            step=1,
            substitution_pool=substitution_pool,
        )

        assert res.text == short_text
        assert res.record is None
        assert len(sink) == 0
        assert inj.stats.attempts == 1
        assert inj.stats.injected == 0
        assert inj.stats.gated_min_tokens == 1
        assert inj.stats.no_applicable_type == 0
        assert (
            inj.stats.attempts
            == inj.stats.injected
            + inj.stats.gated_min_tokens
            + inj.stats.no_applicable_type
        )
        # Gated attempts do not test types
        assert not inj.stats.applicable_count
        assert not inj.stats.inapplicable_count

    def test_no_applicable_type_increments_counter_and_per_type_counts(
        self,
        base_config: InjectionConfig,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        """Text >= min_tokens but matching no configured type increments no_applicable_type."""
        sink = InMemoryInjectionSink()
        # Only numeric_perturb configured, but text contains no numbers
        cfg_numeric_only = InjectionConfig(
            enabled=True,
            rate=1.0,
            types=(FailureType.NUMERIC_PERTURB,),
            severity_weights=base_config.severity_weights,
            min_tokens=10,
            min_truncation_chars=100,
            citation_patterns=base_config.citation_patterns,
        )
        inj = Injector(cfg_numeric_only, sink, off_topic_bank)
        text_no_numbers = (
            "This text contains more than ten words but absolutely no numbers or digits anywhere."
        )

        res = inj.maybe_inject(
            text_no_numbers,
            scope_key="task_no_num",
            run_id="run_no_num",
            agent_id="worker",
            step=1,
            substitution_pool=substitution_pool,
        )

        assert res.text == text_no_numbers
        assert res.record is None
        assert len(sink) == 0
        assert inj.stats.attempts == 1
        assert inj.stats.injected == 0
        assert inj.stats.gated_min_tokens == 0
        assert inj.stats.no_applicable_type == 1
        assert (
            inj.stats.attempts
            == inj.stats.injected
            + inj.stats.gated_min_tokens
            + inj.stats.no_applicable_type
        )
        assert inj.stats.inapplicable_count[FailureType.NUMERIC_PERTURB] == 1
        assert inj.stats.applicable_count.get(FailureType.NUMERIC_PERTURB, 0) == 0

    def test_record_written_to_sink_strictly_before_return(
        self,
        base_config: InjectionConfig,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        sink = InMemoryInjectionSink()
        cfg_100 = InjectionConfig(
            enabled=True,
            rate=1.0,
            types=(FailureType.NUMERIC_PERTURB,),
            severity_weights=base_config.severity_weights,
            min_tokens=20,
            min_truncation_chars=100,
            citation_patterns=base_config.citation_patterns,
        )
        inj = Injector(cfg_100, sink, off_topic_bank)

        res = inj.maybe_inject(
            sample_text_50_tokens,
            scope_key="task_sink_timing",
            run_id="run_001",
            agent_id="worker",
            step=1,
            substitution_pool=substitution_pool,
        )

        assert res.record is not None
        assert len(sink) == 1
        assert sink.get_records()[0] == res.record

    def test_every_injected_output_has_exactly_one_sink_record_written_before_return(
        self,
        base_config: InjectionConfig,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        """Every injected output produces exactly one sink record with matching metadata."""
        sink = InMemoryInjectionSink()
        cfg_100 = InjectionConfig(
            enabled=True,
            rate=1.0,
            types=base_config.types,
            severity_weights=base_config.severity_weights,
            min_tokens=20,
            min_truncation_chars=100,
            citation_patterns=base_config.citation_patterns,
        )
        inj = Injector(cfg_100, sink, off_topic_bank)

        for step in range(15):
            initial_sink_len = len(sink)
            res = inj.maybe_inject(
                sample_text_50_tokens,
                scope_key=f"task_{step}",
                run_id=f"run_{step}",
                agent_id="agent_worker",
                step=step,
                substitution_pool=substitution_pool,
            )
            assert res.record is not None
            assert res.text != sample_text_50_tokens
            assert len(sink) == initial_sink_len + 1
            record = sink.get_records()[-1]
            assert record == res.record
            assert record.run_id == f"run_{step}"
            assert record.agent_id == "agent_worker"
            assert record.step == step

    def test_realised_attempt_rate_and_accounting_equation(
        self,
        base_config: InjectionConfig,
        sample_text_50_tokens: str,
        off_topic_bank: list[str],
        substitution_pool: list[str],
    ) -> None:
        """Verifies attempts == injected + gated_min_tokens + no_applicable_type across 400 trials."""
        sink = InMemoryInjectionSink()
        # rate = 0.30
        cfg_30 = InjectionConfig(
            enabled=True,
            rate=0.30,
            types=base_config.types,
            severity_weights=base_config.severity_weights,
            min_tokens=20,
            min_truncation_chars=100,
            citation_patterns=base_config.citation_patterns,
        )
        inj = Injector(cfg_30, sink, off_topic_bank)

        trials = 400
        for i in range(trials):
            # Mix standard text with occasional short text to test all branches
            text = sample_text_50_tokens if i % 5 != 0 else "Short text"
            inj.maybe_inject(
                text,
                scope_key=f"task_{i}",
                run_id="run_stat",
                agent_id="agent_stat",
                step=i,
                substitution_pool=substitution_pool,
            )

        # Realised attempt rate should be around 0.30 +/- 0.08
        realised_rate = inj.stats.attempts / trials
        assert 0.22 <= realised_rate <= 0.38

        # Invariant equation: attempts == injected + gated_min_tokens + no_applicable_type
        assert (
            inj.stats.attempts
            == inj.stats.injected
            + inj.stats.gated_min_tokens
            + inj.stats.no_applicable_type
        )

        # For every attempt that passed the min_tokens gate, every configured type was tested once
        attempts_passed_gate = inj.stats.attempts - inj.stats.gated_min_tokens
        for t in base_config.types:
            tested_count = (
                inj.stats.applicable_count.get(t, 0)
                + inj.stats.inapplicable_count.get(t, 0)
            )
            assert tested_count == attempts_passed_gate
