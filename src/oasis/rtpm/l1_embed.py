"""L1 embedding-drift scoring against task and role context (FR-11)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from oasis.rtpm.config import RTPMConfig
from oasis.rtpm.embedder import Embedder


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact pure-Python cosine similarity between two non-empty vectors.

    Parameters
    ----------
    vec_a, vec_b:
        Equal-length sequences of finite floats.

    Returns
    -------
    float
        Cosine similarity in ``[-1.0, 1.0]`` (or ``0.0`` if either vector has zero
        norm).

    Raises
    ------
    ValueError
        If vectors are empty, differ in length, or contain non-finite floats.
    """
    if len(vec_a) == 0 or len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vectors must be non-empty and equal length; "
            f"got {len(vec_a)} and {len(vec_b)}"
        )

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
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


def score_l1(
    output: str,
    task_context: str,
    role_context: str,
    embedder: Embedder,
    cfg: RTPMConfig,
) -> float:
    """Compute the L1 embedding-drift score in ``[0.0, 1.0]`` (FR-11).

    Computes::

        score = cfg.task_weight * cos(output, task_context)
              + (1.0 - cfg.task_weight) * cos(output, role_context)

    and clips the result to ``[0.0, 1.0]``. Pure given *embedder*; performs no
    gateway or LLM calls.

    Parameters
    ----------
    output:
        Agent output text to evaluate.
    task_context:
        Task problem statement or goal context.
    role_context:
        Agent role prompt/description context.
    embedder:
        Injected :class:`~oasis.rtpm.embedder.Embedder` implementation.
    cfg:
        Validated :class:`~oasis.rtpm.config.RTPMConfig` providing ``task_weight``.

    Returns
    -------
    float
        Clipped L1 similarity score in ``[0.0, 1.0]``.

    Raises
    ------
    ValueError
        If *embedder* does not return exactly three vectors for
        ``[output, task_context, role_context]``, or if vectors are malformed.
    """
    vectors = embedder.embed([output, task_context, role_context])
    if len(vectors) != 3:
        raise ValueError(
            f"Embedder must return 3 vectors for [output, task, role]; "
            f"got {len(vectors)}"
        )

    out_vec, task_vec, role_vec = vectors
    cos_task = cosine_similarity(out_vec, task_vec)
    cos_role = cosine_similarity(out_vec, role_vec)

    weighted = cfg.task_weight * cos_task + (1.0 - cfg.task_weight) * cos_role
    return max(0.0, min(1.0, weighted))
