"""Little-endian 384-float32 binary BLOB packing for config_memory embeddings."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

EMBEDDING_DIM = 384
EMBEDDING_BYTE_SIZE = EMBEDDING_DIM * 4  # 1536 bytes (little-endian float32)
_PACK_FORMAT = f"<{EMBEDDING_DIM}f"


def pack_embedding(vec: Sequence[float]) -> bytes:
    """Pack a 384-dimensional float vector into a little-endian float32 BLOB.

    Matches the ``config_memory.embedding`` SQLite BLOB specification in
    ``docs/DATABASE.md`` (384 float32 values) using pure stdlib ``struct``.

    Parameters
    ----------
    vec:
        Sequence of exactly 384 finite floats.

    Returns
    -------
    bytes
        Packed 1536-byte little-endian IEEE 754 float32 representation.

    Raises
    ------
    TypeError
        If *vec* contains non-numeric elements (or booleans).
    ValueError
        If length != 384 or any element is non-finite / overflows float32.
    """
    if len(vec) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-dimensional embedding, got length {len(vec)}"
        )

    values: list[float] = []
    for idx, val in enumerate(vec):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(
                f"Embedding element at index {idx} must be numeric, "
                f"got {type(val).__name__}"
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(
                f"Embedding element at index {idx} must be finite; got {fval!r}"
            )
        values.append(fval)

    try:
        return struct.pack(_PACK_FORMAT, *values)
    except OverflowError as exc:
        raise ValueError(f"Embedding value overflows float32: {exc}") from exc


def unpack_embedding(blob: bytes) -> list[float]:
    """Unpack a little-endian 384-float32 BLOB back into a list of Python floats.

    Parameters
    ----------
    blob:
        Raw bytes of length 1536 (384 little-endian float32 values).

    Returns
    -------
    list[float]
        Unpacked 384-element float list (within float32 rounding precision).

    Raises
    ------
    TypeError
        If *blob* is not bytes-like.
    ValueError
        If byte length != 1536 or unpacked data contains non-finite values.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"Expected bytes-like BLOB, got {type(blob).__name__}"
        )
    if len(blob) != EMBEDDING_BYTE_SIZE:
        raise ValueError(
            f"Expected {EMBEDDING_BYTE_SIZE} bytes ({EMBEDDING_DIM} float32s), "
            f"got {len(blob)} bytes"
        )

    unpacked = [float(x) for x in struct.unpack(_PACK_FORMAT, blob)]
    for idx, fval in enumerate(unpacked):
        if not math.isfinite(fval):
            raise ValueError(
                f"Unpacked embedding element at index {idx} is non-finite: {fval!r}"
            )
    return unpacked
