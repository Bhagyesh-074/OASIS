"""Calibration-split-only parameter evaluation and config hash freezing (Step 55, FR-3)."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from oasis.bench.population import frozen_manifest
from oasis.db.models import Database, TaskRecord
from oasis.rtpm.embedder import MiniLMEmbedder
from oasis.rtpm.l1_embed import cosine_similarity
from oasis.tce import estimate, load_complexity_config
from oasis.tce.config import ComplexityConfig
from oasis.xai.decision_log import DecisionLog, InMemorySink

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
FROZEN_CONFIG_FILES = (
    "benchmark_manifest.json",
    "budget_profiles.yaml",
    "cm.yaml",
    "complexity.yaml",
    "detection.yaml",
    "injection.yaml",
    "replacement.yaml",
    "rtpm.yaml",
    "rubric_r3.yaml",
    "templates.yaml",
)
_LABEL_RANK = {"low": 1, "medium": 2, "high": 3}
_CM_FLOORS = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
_RTPM_THRESHOLDS = (0.15, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)


def _sha256_normalized(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def config_hashes(config_dir: Path | None = None) -> dict[str, str]:
    """Return CRLF-normalized SHA-256 hashes for active benchmark config files."""
    root = config_dir or CONFIG_DIR
    return {
        name: _sha256_normalized(root / name)
        for name in FROZEN_CONFIG_FILES
        if (root / name).is_file()
    }


def load_calibration_tasks(db: Database) -> list[TaskRecord]:
    """Load strictly frozen calibration-split tasks and reject any eval-split task (FR-3)."""
    manifest = frozen_manifest()
    cal_ids = {entry.task_id for entry in manifest.tasks if entry.split == "calibration"}
    eval_ids = {entry.task_id for entry in manifest.tasks if entry.split == "eval"}
    rows = db.list_tasks(split="calibration")
    selected: list[TaskRecord] = []
    for row in rows:
        if row.split != "calibration" or row.task_id in eval_ids:
            raise ValueError(f"FR-3 violation: eval-split task {row.task_id!r} in calibration")
        if row.task_id in cal_ids:
            selected.append(row)
    selected.sort(key=lambda t: t.task_id)
    if len(selected) != len(cal_ids):
        raise ValueError(
            f"Expected {len(cal_ids)} frozen calibration tasks, found {len(selected)}"
        )
    return selected


def _ordinal_concordance(pairs: list[tuple[int, float]]) -> tuple[int, int]:
    concordant = 0
    total = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            if pairs[i][0] == pairs[j][0]:
                continue
            total += 1
            if pairs[i][1] != pairs[j][1] and (pairs[i][0] > pairs[j][0]) == (
                pairs[i][1] > pairs[j][1]
            ):
                concordant += 1
    return concordant, total


def evaluate_calibration(
    tasks: list[TaskRecord],
    *,
    embedder: MiniLMEmbedder | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate preregistered TCE, CM, and RTPM candidate grids on calibration tasks only."""
    manifest = frozen_manifest()
    cal_ids = {entry.task_id for entry in manifest.tasks if entry.split == "calibration"}
    for task in tasks:
        if task.split != "calibration" or task.task_id not in cal_ids:
            raise ValueError(
                f"FR-3 violation: task {task.task_id!r} is outside the frozen calibration split"
            )

    emb = embedder or MiniLMEmbedder()
    base_tce = load_complexity_config()
    tce_candidates = {
        "current_0.4_0.4_0.2": base_tce,
        "balanced_0.34_0.33_0.33": ComplexityConfig.model_validate({
            **base_tce.model_dump(),
            "weights": {"subtask_count": 0.34, "skill_clusters": 0.33, "dep_density": 0.33},
        }),
        "tighter_thresholds": ComplexityConfig.model_validate({
            **base_tce.model_dump(),
            "thresholds": {1: 0.0, 2: 0.12, 3: 0.24, 4: 0.36, 5: 0.48, 6: 0.60, 7: 0.72, 8: 0.84},
        }),
    }

    tce_results: dict[str, Any] = {}
    for name, cfg in tce_candidates.items():
        mvts_dist: Counter[int] = Counter()
        domain_mvts: dict[str, list[int]] = defaultdict(list)
        labeled: list[tuple[int, float]] = []
        for task in tasks:
            log = DecisionLog("calibration", InMemorySink())
            est = estimate(
                task.statement, domain=task.domain, config=cfg, embedder=emb, decision_log=log,
            )
            score = (
                est.contributions.subtask_count
                + est.contributions.skill_clusters
                + est.contributions.dep_density
            )
            mvts_dist[est.mvts] += 1
            domain_mvts[task.domain].append(est.mvts)
            if task.complexity_label in _LABEL_RANK:
                labeled.append((_LABEL_RANK[task.complexity_label], score))
        conc, total = _ordinal_concordance(labeled)
        tce_results[name] = {
            "mvts_distribution": {str(k): mvts_dist[k] for k in sorted(mvts_dist)},
            "concordant_pairs": conc,
            "comparable_pairs": total,
            "domain_mean_mvts": {
                d: round(sum(v) / len(v), 2) for d, v in sorted(domain_mvts.items())
            },
        }

    stmt_vecs = emb.embed([t.statement for t in tasks])
    same_sims: list[float] = []
    cross_sims: list[float] = []
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            sim = cosine_similarity(stmt_vecs[i], stmt_vecs[j])
            if tasks[i].domain == tasks[j].domain:
                same_sims.append(sim)
            else:
                cross_sims.append(sim)
    cm_grid = [
        {
            "similarity_floor": floor,
            "same_domain_hit_rate": round(
                sum(1 for s in same_sims if s >= floor) / len(same_sims), 3
            ) if same_sims else 0.0,
            "cross_domain_hit_rate": round(
                sum(1 for s in cross_sims if s >= floor) / len(cross_sims), 3
            ) if cross_sims else 0.0,
        }
        for floor in _CM_FLOORS
    ]

    ref_vecs = emb.embed([(t.reference_answer or "")[:1000] for t in tasks])
    clean_rel = [max(0.0, cosine_similarity(stmt_vecs[i], ref_vecs[i])) for i in range(len(tasks))]
    shift = 5 if len(tasks) > 5 else 1
    cross_rel = [
        max(0.0, cosine_similarity(stmt_vecs[i], ref_vecs[(i + shift) % len(tasks)]))
        for i in range(len(tasks))
    ]
    rtpm_grid = [
        {
            "threshold": th,
            "clean_flag_rate": round(sum(1 for s in clean_rel if s < th) / len(clean_rel), 3),
            "cross_detect_rate": round(sum(1 for s in cross_rel if s < th) / len(cross_rel), 3),
        }
        for th in _RTPM_THRESHOLDS
    ]

    return {
        "protocol": "step55-calibration-v1",
        "split": "calibration",
        "task_count": len(tasks),
        "eval_tasks_touched": 0,
        "config_hashes": config_hashes(config_dir),
        "tce_candidates": tce_results,
        "cm_similarity_grid": cm_grid,
        "rtpm_threshold_grid": rtpm_grid,
    }
