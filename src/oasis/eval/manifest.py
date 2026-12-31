"""Shared reproducibility metadata for individual runs and aggregate results."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from oasis.cm.scope import MemoryScope
from oasis.db.models import RunRecord
from oasis.eval.study_design import ARMS, DESIGN
from oasis.opportunities import VERSION as OPPORTUNITY_VERSION

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
MODEL_ENV_DEFAULTS = {
    "OASIS_MODEL_DEFAULT": "gpt-4o-mini-2024-07-18",
    "OASIS_MODEL_CHEAP": "gpt-4o-mini-2024-07-18",
    "OASIS_MODEL_STRONG": "gpt-4o-2024-11-20",
    "OASIS_MODEL_JUDGE": "gpt-4o-mini-2024-07-18",
}
MANIFEST_DISTRIBUTIONS = (
    "oasis",
    "ag2",
    "datasets",
    "fastapi",
    "langgraph",
    "litellm",
    "networkx",
    "numpy",
    "pandas",
    "pydantic",
    "python-dotenv",
    "python-ulid",
    "scipy",
    "sentence-transformers",
    "spacy",
    "uvicorn",
)


def capture_environment(*, strict: bool) -> dict[str, Any]:
    """Record missing metadata explicitly when running outside a source checkout."""
    commit = os.environ.get("OASIS_GIT_COMMIT")
    if strict or (REPO_ROOT / ".git").exists():
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    versions: dict[str, str | None] = {}
    for distribution in MANIFEST_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            if strict:
                raise
            versions[distribution] = None
    lock = REPO_ROOT / "uv.lock"
    return {
        "git_commit": commit,
        "python_version": platform.python_version(),
        "library_versions": versions,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if strict or lock.exists() else None,
        "model_identifiers": {
            "configured": {name: os.environ.get(name, default) for name, default in MODEL_ENV_DEFAULTS.items()},
            "observed": [],
        },
        "config_sha256": {
            path.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(CONFIG_DIR.rglob("*.yaml"))
        },
    }


def run_manifest(
    run: RunRecord, *, use_memory: bool = False, estimator: str = "heuristic",
    memory_scope: MemoryScope | None = None,
) -> dict[str, Any]:
    enabled = use_memory or run.arm == "full"
    scope = memory_scope or MemoryScope(session_id=run.run_id)
    if scope.task_order and scope.task_order[scope.position] != run.task_id:
        raise ValueError("Task does not match the declared memory order")
    return {
        "schema_version": 1,
        "memory_scope": scope.model_dump(mode="json") if enabled else None,
        "use_memory": enabled,
        "estimator": estimator,
        "design_version": DESIGN.version,
        "opportunity_version": OPPORTUNITY_VERSION,
        "mechanisms": (
            {"sizing": False, "adaptation": False, "monitoring": False, "replacement": False}
            if run.arm == "oracle"
            else ARMS[run.arm].model_dump() if run.arm in ARMS else None
        ),
        "comparison": "planner" if estimator == "llm_planner" else "standard",
        "budget_json": json.loads(run.budget_json) if isinstance(run.budget_json, str) else run.budget_json,
        "agent_temperatures": {},
        **capture_environment(strict=False),
        **run.model_dump(include={
            "run_id", "attempt_id", "task_id", "job_id", "arm", "seed", "framework", "mode",
            "retry_of_run_id", "oracle_k", "replay_session_id",
        }),
    }
