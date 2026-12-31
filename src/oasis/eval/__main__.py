"""Command-line interface for OASIS benchmark execution and reproduction."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from oasis.db.models import Database
from oasis.eval.manifest import (
    REPO_ROOT,
    cache_identity,
    classify_provenance,
    manifest_provenance,
    require_homogeneous_provenance,
    sha256_text,
    write_json_atomic,
    write_result_manifest,
)
from oasis.eval.manifest import (
    build_result_manifest as _build_result_manifest,
)
from oasis.eval.runner import BenchmarkRunner
from oasis.eval.stats import compute_metrics_summary, prepare_analysis_population
from oasis.eval.study_design import ARMS, DEFAULT_MATRIX_ARMS


def build_result_manifest(
    *,
    job_id: str,
    mode: str,
    arms: Sequence[str],
    seeds: Sequence[int],
    task_ids: Sequence[str],
    run_ids: Sequence[str],
    planned_cells: int,
    observed_models: Sequence[str],
    provenance_class: str | None = None,
    attempt_ids: Sequence[str] | None = None,
    prompts: dict[str, str] | None = None,
    agent_temperatures: dict[str, float] | None = None,
    cache_info: dict[str, object] | None = None,
) -> dict[str, object]:
    """Capture the code, configuration, model, and dependency versions for a result."""
    resolved_prov = provenance_class or classify_provenance(mode)
    return _build_result_manifest(
        result_kind="matrix_summary",
        job_id=job_id,
        mode=mode,
        provenance_class=resolved_prov,  # type: ignore[arg-type]
        input_ids=task_ids,
        seeds=seeds,
        attempt_ids=attempt_ids if attempt_ids is not None else run_ids,
        observed_models=observed_models,
        prompts=prompts,
        agent_temperatures=agent_temperatures,
        cache_info=cache_info,
        extra={
            "arms": list(arms),
            "task_ids": list(task_ids),
            "run_ids": list(run_ids),
            "planned_cells": planned_cells,
            "recorded_cells": len(run_ids),
        },
        strict=True,
    )


def require_clean_worktree() -> None:
    """Prevent associating results with a commit that does not contain the code run."""
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status.strip():
        raise RuntimeError(
            "Reproduction requires a clean git worktree so the result manifest "
            "identifies the exact code that ran."
        )


async def run_reproduction(
    job_id: str,
    mode: str,
    output_dir: str,
    arms: Sequence[str] = DEFAULT_MATRIX_ARMS,
    seeds: Sequence[int] = (1, 2, 3),
    max_tasks: int | None = None,
    framework: str = "langgraph",
    estimator: Literal["heuristic", "llm_planner"] = "heuristic",
) -> None:
    """Execute a selected ablation matrix using only ingested evaluation tasks."""
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be a positive integer")
    db = Database()
    tasks = db.list_tasks(split="eval")
    if not tasks:
        raise RuntimeError(
            "No evaluation-split tasks found. Ingest the benchmark datasets before "
            "running a reproduction job."
        )
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    if db.list_runs(job_id=job_id):
        raise ValueError(
            f"Job ID {job_id!r} already has runs; choose a new job ID to preserve "
            "the existing results."
        )

    out_path = Path(output_dir)
    summary_file = out_path / f"{job_id}_summary.json"
    manifest_file = out_path / f"{job_id}_manifest.json"
    for path in (summary_file, manifest_file):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing result file: {path}")

    require_clean_worktree()
    out_path.mkdir(parents=True, exist_ok=True)
    runner = BenchmarkRunner(db=db, mode=mode)
    print("=== OASIS Benchmark Reproduction ===")
    print(f"Job ID: {job_id}")
    print(f"Mode:   {mode}")
    print(f"Tasks:  {len(tasks)} evaluation-split task(s)")
    print(f"Arms:   {', '.join(arms)}")
    print("====================================")

    runs = await runner.run_matrix(
        tasks=tasks,
        arms=arms,
        seeds=seeds,
        job_id=job_id,
        framework=framework, estimator=estimator,
    )
    print(f"Matrix execution completed: {len(runs)} run(s) recorded.")

    db_runs = db.list_runs(job_id=job_id)
    if not db_runs:
        raise RuntimeError(
            "The matrix produced no run records; no result files were written."
        )
    provenance_classes = [manifest_provenance(run.manifest) for run in db_runs]
    resolved_prov = require_homogeneous_provenance(
        provenance_classes, context=f"reproduction job {job_id!r}",
    ) or classify_provenance(mode)
    raw_runs = prepare_analysis_population(db, job_id=job_id)
    summary = compute_metrics_summary(raw_runs, expected_seeds=seeds)
    planned_cells = len(tasks) * len(arms) * len(seeds)
    summary["execution"] = {
        "planned_cells": planned_cells,
        "recorded_cells": len(db_runs),
        "complete": len(db_runs) == planned_cells,
        "provenance_class": resolved_prov,
    }

    prompt_hashes = {task.task_id: sha256_text(task.statement) for task in tasks}
    temps: dict[str, float] = {}
    for run in db_runs:
        raw_temps = run.manifest.get("agent_temperatures")
        if isinstance(raw_temps, dict):
            for k, v in raw_temps.items():
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    temps[f"{run.run_id}:{k}"] = float(v)
    cache_dir = getattr(runner, "cache_dir", None)
    cache_path = Path(cache_dir) / f"{job_id}.jsonl" if cache_dir is not None else None
    manifest = build_result_manifest(
        job_id=job_id,
        mode=mode,
        arms=arms,
        seeds=seeds,
        task_ids=[task.task_id for task in tasks],
        run_ids=[run.run_id for run in db_runs],
        attempt_ids=[run.attempt_id or run.run_id for run in db_runs],
        planned_cells=planned_cells,
        observed_models=[
            agent.model
            for run in db_runs
            for agent in db.get_agent_instances(run.run_id)
        ],
        provenance_class=resolved_prov,
        prompts=prompt_hashes,
        agent_temperatures=temps,
        cache_info=cache_identity(cache_path, role="input_cache" if mode == "replay" else "cache"),
    )
    manifest.update(framework=framework, estimator=estimator)
    write_json_atomic(summary_file, summary)
    write_result_manifest(summary_file, manifest, manifest_path=manifest_file)

    print(f"Statistical summary written to: {summary_file}")
    print(f"Result manifest written to: {manifest_file}")
    print(f"Ablation arms evaluated: {list(summary['arms'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OASIS Evaluation & Benchmark Runner")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    reproduce_parser = subparsers.add_parser(
        "reproduce",
        help="Run the implemented ablation arms against ingested evaluation tasks",
    )
    reproduce_parser.add_argument("--job-id", type=str, default="ablation-v3")
    reproduce_parser.add_argument("--mode", choices=["replay", "live"], default="replay")
    reproduce_parser.add_argument("--output-dir", type=str, default="artifacts/results")
    reproduce_parser.add_argument("--framework", choices=["langgraph", "autogen"], default="langgraph")
    reproduce_parser.add_argument("--estimator", choices=["heuristic", "llm_planner"], default="heuristic")
    reproduce_parser.add_argument(
        "--arms",
        nargs="+",
        choices=tuple(ARMS),
        default=list(DEFAULT_MATRIX_ARMS),
        help="Ablation arms to execute (unsupported mechanisms fail explicitly)",
    )
    reproduce_parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="Random seeds for each task/arm cell",
    )
    reproduce_parser.add_argument(
        "--max-tasks",
        type=int,
        help="Limit to the first N evaluation tasks for a smoke run",
    )

    args = parser.parse_args()
    if args.subcommand == "reproduce":
        asyncio.run(
            run_reproduction(
                args.job_id,
                args.mode,
                args.output_dir,
                arms=args.arms,
                seeds=args.seeds,
                max_tasks=args.max_tasks,
                framework=args.framework, estimator=args.estimator,
            )
        )


if __name__ == "__main__":
    main()
