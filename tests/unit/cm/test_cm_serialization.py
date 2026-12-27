"""Unit tests for 384-float32 little-endian embedding serialization."""

from __future__ import annotations

import math

import pytest

from oasis.cm.serialization import (
    EMBEDDING_BYTE_SIZE,
    EMBEDDING_DIM,
    pack_embedding,
    unpack_embedding,
)


class TestEmbeddingSerialization:
    """Strict 384-float32 BLOB round-trip and validation (docs/DATABASE.md)."""

    def test_round_trip_preserves_values_within_float32_precision(self) -> None:
        vec = [math.sin(i * 0.1) for i in range(EMBEDDING_DIM)]
        blob = pack_embedding(vec)
        assert isinstance(blob, bytes)
        assert len(blob) == EMBEDDING_BYTE_SIZE

        restored = unpack_embedding(blob)
        assert len(restored) == EMBEDDING_DIM
        assert restored == pytest.approx(vec, rel=1e-6, abs=1e-6)

    @pytest.mark.parametrize("bad_len", [0, 1, 3, 383, 385])
    def test_pack_rejects_wrong_dimension(self, bad_len: int) -> None:
        with pytest.raises(ValueError, match="384"):
            pack_embedding([0.1] * bad_len)

    @pytest.mark.parametrize("bad_bytes", [0, 4, 1532, 1540])
    def test_unpack_rejects_wrong_byte_length(self, bad_bytes: int) -> None:
        with pytest.raises(ValueError, match="1536"):
            unpack_embedding(b"\x00" * bad_bytes)

    def test_pack_rejects_non_finite_and_bool(self) -> None:
        bad_nan = [0.0] * (EMBEDDING_DIM - 1) + [math.nan]
        with pytest.raises(ValueError, match="finite"):
            pack_embedding(bad_nan)

        bad_inf = [0.0] * (EMBEDDING_DIM - 1) + [math.inf]
        with pytest.raises(ValueError, match="finite"):
            pack_embedding(bad_inf)

        bad_bool: list[float] = [0.0] * (EMBEDDING_DIM - 1) + [True]
        with pytest.raises(TypeError, match="numeric"):
            pack_embedding(bad_bool)
