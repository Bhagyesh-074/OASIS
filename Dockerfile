# Stage 1: Build virtual environment and pre-download pinned models (offline execution)
FROM python:3.11-slim AS builder
WORKDIR /app
ENV HF_HOME=/app/models/huggingface
RUN pip install --no-cache-dir "uv==0.11.33"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
RUN uv pip install --python /app/.venv/bin/python --no-cache \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
RUN uv run --no-sync python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download(\
repo_id='sentence-transformers/all-MiniLM-L6-v2', \
revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', \
allow_patterns=['*.json', 'vocab.txt', 'model.safetensors'])"

# Stage 2: Runtime image (no dev dependencies, offline-ready)
FROM python:3.11-slim
WORKDIR /app
ENV HF_HOME=/app/models/huggingface \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    OASIS_MODE=replay \
    OASIS_DB_PATH=/app/data/oasis.db \
    OASIS_CACHE_DIR=/app/artifacts/llm_calls \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src"
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/models /app/models
COPY config ./config
COPY src ./src
COPY pyproject.toml uv.lock README.md ./
RUN mkdir -p /app/data /app/artifacts/llm_calls /app/artifacts/db_snapshots
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["sh", "-c", "python -m oasis.db migrate && exec uvicorn oasis.api.app:app --host 0.0.0.0 --port 8000"]
