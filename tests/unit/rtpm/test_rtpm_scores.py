"""Unit tests for layer-separated score storage and ScoreSink invariants (FR-15)."""

from __future__ import annotations

import pytest

from oasis.rtpm.scores import (
    DuplicateLayerScoreError,
    InMemoryScoreSink,
    ScoreRecord,
    ScoreSink,
)


class TestScoreSeparation:
    """Verify FR-15 invariant: L1, L2, and L3 rows stay separate and unique per output."""

    def test_in_memory_sink_satisfies_protocol(self) -> None:
        sink = InMemoryScoreSink()
        assert isinstance(sink, ScoreSink)

    def test_writes_l1_l2_l3_independently_for_single_output(self) -> None:
        sink = InMemoryScoreSink()
        l1 = ScoreRecord(
            score_id="s-1",
            output_id="out-1",
            layer="l1_embed",
            relevance=0.82,
            composite=0.82,
            scorer_model="sentence-transformers/all-MiniLM-L6-v2",
        )
        l2 = ScoreRecord(
            score_id="s-2",
            output_id="out-1",
            layer="l2_judge",
            factuality=0.75,
            adherence=0.85,
            completeness=0.80,
            composite=0.80,
            scorer_model="gpt-4o-2024-08-06",
            rubric_version="r3",
            cost_usd=0.0012,
        )
        l3 = ScoreRecord(
            score_id="s-3",
            output_id="out-1",
            layer="l3_verifier",
            factuality=1.0,
            composite=1.0,
            scorer_model="pytest_verifier",
        )

        sink.write(l1)
        sink.write(l2)
        sink.write(l3)

        assert len(sink.records) == 3
        per_layer = sink.for_output("out-1")
        assert set(per_layer.keys()) == {"l1_embed", "l2_judge", "l3_verifier"}
        assert per_layer["l1_embed"] == l1
        assert per_layer["l2_judge"] == l2
        assert per_layer["l3_verifier"] == l3

    def test_second_write_for_same_output_and_layer_raises(self) -> None:
        sink = InMemoryScoreSink()
        first = ScoreRecord(
            score_id="s-1",
            output_id="out-dup",
            layer="l1_embed",
            relevance=0.7,
            composite=0.7,
        )
        duplicate = ScoreRecord(
            score_id="s-2",
            output_id="out-dup",
            layer="l1_embed",
            relevance=0.2,
            composite=0.2,
        )

        sink.write(first)
        with pytest.raises(DuplicateLayerScoreError, match="UNIQUE"):
            sink.write(duplicate)

        # Original row remains intact
        assert sink.records == [first]
        assert sink.for_output("out-dup")["l1_embed"] == first

    def test_same_layer_allowed_across_distinct_outputs(self) -> None:
        sink = InMemoryScoreSink()
        r1 = ScoreRecord(score_id="s-1", output_id="out-a", layer="l1_embed", composite=0.9)
        r2 = ScoreRecord(score_id="s-2", output_id="out-b", layer="l1_embed", composite=0.4)
        sink.write(r1)
        sink.write(r2)
        assert len(sink.records) == 2

    @pytest.mark.parametrize("bad_layer", ["composite", "l4", ""])
    def test_rejects_unknown_layer(self, bad_layer: str) -> None:
        with pytest.raises(ValueError, match="Unknown layer"):
            ScoreRecord(score_id="s-1", output_id="out-1", layer=bad_layer)
