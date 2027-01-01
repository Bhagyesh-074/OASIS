"""Operational, health, version, spend, and memory endpoints (API_SPEC.md)."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter, HTTPException, Query

from oasis.api.schemas import (
    HealthResponse,
    MemorySearchItem,
    SpendResponse,
    TemplateItem,
    VersionResponse,
)
from oasis.cm import ConfigMemory, IncompatibleEmbeddingError, load_cm_config
from oasis.db.models import Database
from oasis.db.sinks import SQLiteMemoryStore
from oasis.db.spend import SCALE, SpendLedger
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.tce import load_complexity_config
from oasis.xai.decision_log import DecisionLog, InMemorySink

router = APIRouter(tags=["Operations"])

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "config"


def _get_git_commit() -> str:
    """Retrieve git HEAD commit SHA."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _hash_file(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    if not filepath.exists():
        return "missing"
    content = filepath.read_bytes()
    return hashlib.sha256(content).hexdigest()


# ---------------------------------------------------------------------
# GET /healthz
# ---------------------------------------------------------------------


@router.get("/healthz", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Component readiness check including spaCy and SBERT availability."""
    db_ok = False
    try:
        db = Database()
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1;")
            db_ok = cursor.fetchone()[0] == 1
    except (sqlite3.Error, OSError):
        db_ok = False

    spacy_ok = False
    try:
        import spacy

        spacy_ok = spacy.util.is_package("en_core_web_sm")
    except (ImportError, OSError, AttributeError):
        spacy_ok = False

    sbert_ok = False
    try:
        import sentence_transformers  # noqa: F401

        sbert_ok = True
    except (ImportError, OSError, AttributeError):
        sbert_ok = False

    components = {
        "database": db_ok,
        "spacy_model": spacy_ok,
        "sentence_transformers": sbert_ok,
    }

    status: Literal["ok", "degraded", "down"] = (
        "ok" if all(components.values()) else ("degraded" if db_ok else "down")
    )
    return HealthResponse(status=status, components=components)


# ---------------------------------------------------------------------
# GET /v1/version
# ---------------------------------------------------------------------


@router.get("/v1/version", response_model=VersionResponse)
def get_version() -> VersionResponse:
    """Git commit, config hashes, and pinned model strings (NFR-4, NFR-5)."""
    config_hashes = {
        path.relative_to(CONFIG_DIR).as_posix(): _hash_file(path)
        for path in sorted(CONFIG_DIR.rglob("*.yaml"))
    }

    pinned_models = {
        "default": os.environ.get("OASIS_MODEL_DEFAULT", "gpt-4o-mini-2024-07-18"),
        "cheap": os.environ.get("OASIS_MODEL_CHEAP", "gpt-4o-mini-2024-07-18"),
        "strong": os.environ.get("OASIS_MODEL_STRONG", "gpt-4o-2024-11-20"),
        "judge": os.environ.get("OASIS_MODEL_JUDGE", "gpt-4o-mini-2024-07-18"),
    }

    return VersionResponse(
        git_commit=_get_git_commit(),
        config_hashes=config_hashes,
        pinned_models=pinned_models,
    )


# ---------------------------------------------------------------------
# GET /v1/spend
# ---------------------------------------------------------------------


@router.get("/v1/spend", response_model=SpendResponse)
def get_spend() -> SpendResponse:
    """Cumulative spend against global ceiling and kill-switch (NFR-3)."""
    db = Database()
    ledger = SpendLedger(db)
    spend = ledger.snapshot()
    ceiling = spend.ceiling / SCALE
    kill_mult = float(ledger.multiplier)
    kill_ceiling = ceiling * kill_mult

    return SpendResponse(
        cumulative_spend_usd=spend.actual / SCALE,
        reserved_usd=spend.held / SCALE,
        ceiling_usd=ceiling,
        kill_multiplier=kill_mult,
        kill_ceiling_usd=kill_ceiling,
        ceiling_exceeded=spend.blocked,
    )


# ---------------------------------------------------------------------
# Configuration Memory & Templates
# ---------------------------------------------------------------------


@router.get("/v1/memory/search", response_model=list[MemorySearchItem])
def search_memory(
    statement: str = Query(..., description="Query statement"),
    k: int = Query(3, ge=1, le=10),
    exclude_run: str | None = Query(None, description="Exclude run from search"),
    run_id: str | None = Query(None, description="Use this run's recorded memory scope"),
) -> list[MemorySearchItem]:
    """Retrieve semantically similar stored configurations (FR-22, FR-23)."""
    db = Database()
    if not run_id:
        return []
    run = db.get_run(run_id)
    task = db.get_task(run.task_id) if run else None
    if task is None:
        raise HTTPException(status_code=404, detail={"code": "unknown_run", "message": "Unknown memory run."})
    if statement != task.statement:
        raise HTTPException(
            status_code=422, detail={"code": "validation_error", "message": "Memory query must match the run task."},
        )
    cfg = replace(load_cm_config(), k=k)
    encoder = MiniLMEmbedder(load_complexity_config().sbert_model)
    log = DecisionLog(run_id, InMemorySink())
    memory = ConfigMemory(cfg, SQLiteMemoryStore(db, run_id), encoder, log)
    try:
        result = memory.retrieve(
            statement, domain=task.domain, exclude_run_ids={exclude_run} if exclude_run else set(),
            exclude_task_ids=set(), task_id=task.task_id,
        )
    except IncompatibleEmbeddingError as exc:
        raise HTTPException(status_code=422, detail={"code": "incompatible_embedding", "message": str(exc)}) from exc
    return [
        MemorySearchItem(
            mem_id=n.mem_id, domain=n.domain, statement=n.statement, similarity=n.similarity,
            prior_quality=n.prior_quality, prior_cost_usd=n.prior_cost_usd, config=n.config,
        )
        for n in result.neighbours
    ]


@router.delete("/v1/memory")
def delete_memory() -> dict[str, int]:
    """Reset configuration memory store (API_SPEC.md)."""
    db = Database()
    deleted = db.delete_config_memory()
    return {"deleted": deleted}


@router.get("/v1/templates", response_model=list[TemplateItem])
def get_templates() -> list[TemplateItem]:
    """List agent templates in the Agent Template Library."""
    tpl_file = CONFIG_DIR / "templates.yaml"
    if not tpl_file.exists():
        raise HTTPException(status_code=500, detail="templates.yaml not found")

    content = yaml.safe_load(tpl_file.read_text(encoding="utf-8"))
    templates_dict: dict[str, Any] = content.get("templates", {})
    observed_costs = Database().template_mean_costs()

    items: list[TemplateItem] = []
    for tpl_id, tpl_info in templates_dict.items():
        prompt = tpl_info.get("system_prompt")
        prompt_hash = (
            hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
            if prompt is not None and str(prompt)
            else ""
        )
        items.append(
            TemplateItem(
                template_id=tpl_id,
                model=tpl_info.get("model", "gpt-4o-mini-2024-07-18"),
                temperature=tpl_info.get("temperature", 0.2),
                system_prompt_hash=prompt_hash,
                mean_historical_cost=(
                    round(observed_costs[tpl_id], 6) if tpl_id in observed_costs else None
                ),
            )
        )
    return items
