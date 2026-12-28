"""Fetch the pinned test fixture during setup, before offline execution."""

from huggingface_hub import snapshot_download

from oasis.rtpm.embedder import DEFAULT_EMBED_MODEL, MINILM_REVISION


def prepare() -> None:
    snapshot_download(
        repo_id=DEFAULT_EMBED_MODEL,
        revision=MINILM_REVISION,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    )


if __name__ == "__main__":
    prepare()
