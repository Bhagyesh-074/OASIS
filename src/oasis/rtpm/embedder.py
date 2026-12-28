"""Text embedding protocol and lazy-loaded all-MiniLM-L6-v2 wrapper (FR-11, NFR-5)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

# Parallel to tce/heuristic.get_sbert_model; consolidate into a shared module once the owners agree.

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBED_DIM = 384


def _validate_pinned_model(model_name: str) -> str:
    """Validate that *model_name* is non-empty and explicitly pinned (NFR-5)."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty pinned model identifier")
    if "latest" in model_name.strip().lower():
        raise ValueError(
            f"Unpinned model identifier {model_name!r} rejected under NFR-5 "
            "(aliases containing 'latest' are prohibited)"
        )
    return model_name.strip()


@runtime_checkable
class Embedder(Protocol):
    """Protocol for text embedders returning unit-norm float vectors (FR-11)."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Encode *texts* into unit-norm float vectors.

        Parameters
        ----------
        texts:
            Input strings to encode.

        Returns
        -------
        list[list[float]]
            One unit-norm float vector per entry in *texts*.
        """
        ...  # pragma: no cover


class MiniLMEmbedder:
    """Lazy-loading offline wrapper for ``sentence-transformers/all-MiniLM-L6-v2``.

    Loads model weights only on demand with ``local_files_only=True`` so runtime
    evaluation and replay never trigger network downloads (FR-30, NFR-5). Converts
    model outputs via ``.tolist()`` so ``oasis.rtpm`` has no direct ``numpy``
    dependency.

    Parameters
    ----------
    model_name:
        Pinned SentenceTransformer model identifier (defaults to
        ``"sentence-transformers/all-MiniLM-L6-v2"``, 384 dimensions).
    """

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self._model_name = _validate_pinned_model(model_name)
        self._model: Any | None = None

    @property
    def model_name(self) -> str:
        """Pinned model identifier configured for this embedder."""
        return self._model_name

    def _load_model(self) -> Any:
        """Lazy-import SentenceTransformer and load cached local weights only."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for MiniLMEmbedder. "
                "Install it with `uv add sentence-transformers` or ensure it is "
                "installed in the active environment."
            ) from exc

        try:
            self._model = SentenceTransformer(
                self._model_name, local_files_only=True,
                revision=MINILM_REVISION if self._model_name == DEFAULT_EMBED_MODEL else None,
            )
        except Exception as exc:
            raise RuntimeError(
                f"MiniLM model {self._model_name!r} is not cached locally and runtime "
                "network downloads are disabled (local_files_only=True). Pre-cache it "
                "offline before running, e.g. with: "
                f"`python -c \"from sentence_transformers import SentenceTransformer; "
                f"SentenceTransformer({self._model_name!r})\"`."
            ) from exc

        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Encode *texts* into normalized 384-dimensional float vectors.

        Parameters
        ----------
        texts:
            Strings to embed.

        Returns
        -------
        list[list[float]]
            List of unit-norm float lists (one per input string).
        """
        if not texts:
            return []

        model = self._load_model()
        encoded = model.encode(list(texts), normalize_embeddings=True)
        rows = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        return [[float(x) for x in row] for row in rows]
