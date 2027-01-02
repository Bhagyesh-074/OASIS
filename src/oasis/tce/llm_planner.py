"""FR-4 planner adapted from e6fb4d1 for the run-owned Gateway and decision log."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from uuid import uuid4

from oasis.cm import NamedEmbedder
from oasis.gateway.litellm_hooks import Gateway
from oasis.tce._log import log_tce_decision
from oasis.tce.config import ComplexityConfig, load_complexity_config
from oasis.tce.heuristic import (
    compute_dependency_density,
    compute_skill_clusters,
    score_subtasks,
    split_statement,
)
from oasis.tce.types import Estimate
from oasis.xai.decision_log import DecisionLog

DEFAULT_MODEL = "gpt-4o-mini-2024-07-18"


def build_planner_messages(statement: str, domain: str | None = None) -> list[dict[str, str]]:
    system_content = (
        "You are a task complexity estimator. Analyze the problem statement and determine "
        "the Minimum Viable Team Size (MVTS), decompose the task into logical candidate subtasks, "
        "and provide a concise rationale.\n"
        "Respond with valid JSON ONLY in this format:\n"
        '{"mvts": <int>, "subtasks": [<str>, ...], "rationale": "<str>"}'
    )
    user_content = (
        f"Domain: {domain}\nProblem Statement:\n{statement}\n\nEstimate complexity and return JSON only."
        if domain
        else f"Problem Statement:\n{statement}\n\nEstimate complexity and return JSON only."
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def parse_llm_response(
    raw_content: str,
    statement: str,
    config: ComplexityConfig,
) -> tuple[int, int | None, list[str], str, bool]:
    """Parse fenced or annotated JSON and fall back to the minimum size on malformed replies."""
    min_mvts, max_mvts = config.mvts_range
    fallback_mvts = min_mvts
    fallback_subtasks = [statement.strip() if statement.strip() else "Execute task"]
    fallback_rationale = "Fallback default due to unparseable LLM output"

    if not isinstance(raw_content, str) or not raw_content:
        return fallback_mvts, None, fallback_subtasks, fallback_rationale, True

    cleaned = raw_content.strip()

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    candidate_json = fence_match.group(1).strip() if fence_match else cleaned

    # Extract the JSON object if surrounding commentary exists
    data: Any = None
    try:
        data = json.loads(candidate_json)
    except (ValueError, RecursionError):
        obj_match = re.search(r"\{[\s\S]*\}", candidate_json)
        if obj_match:
            try:
                data = json.loads(obj_match.group(0))
            except (ValueError, RecursionError):
                data = None

    if not isinstance(data, dict):
        return fallback_mvts, None, fallback_subtasks, fallback_rationale, True

    # Clamp the predicted team size to the configured range.
    raw_mvts_val = data.get("mvts")
    raw_mvts: int | None = None
    fallback_used = False

    if isinstance(raw_mvts_val, (str, int, float)) and not isinstance(raw_mvts_val, bool):
        try:
            if isinstance(raw_mvts_val, float) and not raw_mvts_val.is_integer():
                raise ValueError("Team size must be integral")
            raw_mvts = int(raw_mvts_val)
            clamped_mvts = max(min_mvts, min(max_mvts, raw_mvts))
        except (ValueError, TypeError, OverflowError):
            clamped_mvts = fallback_mvts
            fallback_used = True
    else:
        clamped_mvts = fallback_mvts
        fallback_used = True

    # Extract subtasks
    raw_subtasks = data.get("subtasks")
    subtasks: list[str] = []
    if isinstance(raw_subtasks, list):
        for item in raw_subtasks:
            s = item.strip() if isinstance(item, str) else ""
            if s:
                subtasks.append(s)
    if not subtasks:
        subtasks = fallback_subtasks
        fallback_used = True

    # Extract rationale
    raw_rationale = data.get("rationale")
    if isinstance(raw_rationale, str) and raw_rationale.strip():
        rationale = str(raw_rationale).strip()
    else:
        rationale = "No rationale provided by model" if not fallback_used else fallback_rationale

    return clamped_mvts, raw_mvts, subtasks, rationale, fallback_used


def estimate(
    statement: str,
    domain: str | None = None,
    config: ComplexityConfig | None = None,
    *,
    gateway: Gateway,
    decision_log: DecisionLog | None = None,
    embedder: NamedEmbedder | None = None,
    model: str | None = None,
    seed: int | None = None,
) -> Estimate:
    """Plan once through the caller's budget and log the effective model and call ID."""
    start = time.perf_counter()
    log = decision_log or gateway.decision_log
    if log is not gateway.decision_log:
        raise ValueError("Planner and Gateway must share one decision log")
    log.require_open()
    cfg = config or load_complexity_config()
    if embedder is not None and embedder.model_name != cfg.sbert_model:
        raise ValueError(f"Configured embedding model {cfg.sbert_model!r} differs from {embedder.model_name!r}")
    instruction, context = split_statement(statement, cfg.context_marker)
    trigger_id = str(uuid4())
    response = gateway.call_supervision(
        "planning",
        model=(
            model
            if model is not None
            else (os.environ.get("OASIS_MODEL_CHEAP", "").strip() or DEFAULT_MODEL)
        ),
        messages=build_planner_messages(instruction, domain), trigger_id=trigger_id, seed=seed,
    )
    accounting = response["_accounting"]
    mvts, raw, subtasks, rationale, fallback = parse_llm_response(response.get("content", ""), instruction, cfg)
    subscores, contributions = score_subtasks(
        cfg, len(subtasks), compute_skill_clusters(subtasks, cfg, embedder), compute_dependency_density(subtasks),
    )
    justification = f"Planner proposed MVTS={mvts}. {rationale}"
    if raw is not None and raw != mvts:
        justification += f" The requested size {raw} was limited to the configured range."
    if fallback:
        justification += " Missing or invalid fields used the planner defaults."
    log_tce_decision(
        "estimate_mvts",
        {"estimator": "llm_planner", "trigger_id": trigger_id, "call_id": accounting["call_id"],
         "model": accounting["model"], "domain": domain, "statement": instruction,
         "context_chars_excluded": len(context), "embed_model": cfg.sbert_model,
         "mvts": mvts, "raw_mvts": raw, "fallback_used": fallback,
         "subscores": subscores.model_dump(), "weights": cfg.weights.to_dict(),
         "contributions": contributions.model_dump(), "composite_score": sum(contributions.model_dump().values())},
        justification, decision_log=log,
    )
    return Estimate(
        mvts=mvts, subscores=subscores, weights=cfg.weights.to_dict(), contributions=contributions,
        subtasks=subtasks, justification=justification, latency_ms=(time.perf_counter() - start) * 1000.0,
    )
