"""Idempotent offline demo fixture seeder (Step 63, V32).

Seeds a small synthetic database and scrubbed JSONL replay cache through the
real BenchmarkRunner so operators can inspect the dashboard without a provider
key. Never marks demo runs as live or study-eligible.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Final

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.manifest import (
    build_result_manifest,
    cache_identity,
    sha256_text,
    write_json_atomic,
    write_result_manifest,
)
from oasis.eval.rehearsal import REHEARSAL_BUDGET, RehearsalLLM
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.jsonl_sink import scan_secrets
from oasis.rbe.budget import Budget

DEMO_JOB_ID: Final[str] = "oasis-offline-demo"
_HALT_BUDGET: Final[Budget] = Budget(
    max_tokens=100,
    max_cost_usd=0.001,
    max_wall_seconds=30.0,
    max_calls=1,
)
_RESPONSE_TEXT: Final[str] = (
    "Fake response. Checkout latency root cause analysis and mitigation steps."
)


def demo_tasks() -> list[TaskRecord]:
    """Return deterministic synthetic demo tasks (never held-out eval data)."""
    return [
        TaskRecord(
            task_id="demo-support-1",
            domain="support_triage",
            source="authored",
            statement="Triage a sudden checkout latency spike and outline the escalation steps.",
            reference_answer=_RESPONSE_TEXT,
            split="eval",
        ),
        TaskRecord(
            task_id="demo-support-2",
            domain="support_triage",
            source="authored",
            statement="Diagnose recurring webhook retries and summarize a rollback checklist.",
            reference_answer=_RESPONSE_TEXT,
            split="eval",
        ),
    ]


async def seed_offline_demo(
    db_path: Path,
    cache_dir: Path,
    *,
    manifest_out: Path | None = None,
) -> dict[str, Any]:
    """Migrate *db_path* and idempotently seed real synthetic demo runs + scrubbed cache."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    apply_migrations(db_path)
    db = Database(db_path)
    from oasis.bench.population import frozen_manifest

    approved_ids = {entry.task_id for entry in frozen_manifest().tasks}
    stored_ids = {row.task_id for row in db.list_tasks()}
    if stored_ids & approved_ids:
        raise RuntimeError(
            f"Refusing to seed synthetic demo tasks into {db_path}: "
            "database contains the frozen benchmark population. Use a dedicated demo DB (e.g. ./data/demo.db)."
        )
    tasks = demo_tasks()
    for task in tasks:
        if db.get_task(task.task_id) is None:
            db.insert_task(task)

    demo_plan: tuple[tuple[str, str, Budget, str], ...] = (
        ("demo-support-1", "full", REHEARSAL_BUDGET, "completed"),
        ("demo-support-2", "rbe_rtpm_re", REHEARSAL_BUDGET, "completed"),
        ("demo-support-2", "vanilla_fixed", _HALT_BUDGET, "halted_budget"),
    )
    by_task = {task.task_id: task for task in tasks}
    existing = db.list_runs(job_id=DEMO_JOB_ID)
    existing_by_cell: dict[tuple[str, str], Any] = {}
    for run in existing:
        existing_by_cell.setdefault((run.task_id, run.arm), run)

    planned_keys = {(tid, arm) for tid, arm, _, _ in demo_plan}
    if planned_keys.issubset(existing_by_cell):
        cache_path = cache_dir / f"{DEMO_JOB_ID}.jsonl"
        findings = scan_secrets(cache_path) if cache_path.exists() else []
        if findings:
            raise AssertionError(f"Secret scan failed on demo cache: {findings}")
        ordered = [existing_by_cell[(tid, arm)] for tid, arm, _, _ in demo_plan]
        return {
            "job_id": DEMO_JOB_ID,
            "seeded": False,
            "runs": len(ordered),
            "statuses": {run.run_id: run.status for run in ordered},
            "arms": [run.arm for run in ordered],
            "provenance_class": "synthetic",
            "study_eligible": False,
            "secret_findings": 0,
        }

    runner = BenchmarkRunner(
        db=db,
        concurrency=1,
        mode="live",
        cache_dir=cache_dir,
        fake_llm=RehearsalLLM(),
    )
    runs = []
    seeded_any = False
    for task_id, arm, budget, expected_status in demo_plan:
        key = (task_id, arm)
        if key in existing_by_cell:
            run = existing_by_cell[key]
        else:
            run = await runner.run_task(
                by_task[task_id],
                arm=arm,
                seed=1,
                budget=budget,
                job_id=DEMO_JOB_ID,
            )
            seeded_any = True
        if run.status != expected_status:
            raise RuntimeError(
                f"Demo run ({task_id}, {arm}) ended with status={run.status!r} "
                f"(detail={run.status_detail!r}), expected {expected_status!r}"
            )
        runs.append(run)

    cache_path = cache_dir / f"{DEMO_JOB_ID}.jsonl"
    findings = scan_secrets(cache_path) if cache_path.exists() else []
    if findings:
        raise AssertionError(f"Secret scan failed on demo cache: {findings}")

    summary: dict[str, Any] = {
        "job_id": DEMO_JOB_ID,
        "seeded": seeded_any,
        "runs": len(runs),
        "statuses": {run.run_id: run.status for run in runs},
        "arms": [run.arm for run in runs],
        "provenance_class": "synthetic",
        "study_eligible": False,
        "secret_findings": 0,
    }
    if manifest_out is not None:
        manifest = build_result_manifest(
            result_kind="api_export",
            job_id=DEMO_JOB_ID,
            mode="replay",
            provenance_class="synthetic",
            input_ids=[task.task_id for task in tasks],
            seeds=[1],
            attempt_ids=[run.run_id for run in runs],
            prompts={task.task_id: sha256_text(task.statement) for task in tasks},
            cache_info=cache_identity(cache_path, role="cache"),
            strict=False,
        )
        write_json_atomic(manifest_out, summary)
        write_result_manifest(manifest_out, manifest)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the idempotent offline OASIS demo")
    parser.add_argument("--db", type=Path, default=Path("./data/oasis.db"))
    parser.add_argument("--cache-dir", type=Path, default=Path("./artifacts/llm_calls"))
    parser.add_argument("--manifest-out", type=Path, default=None)
    args = parser.parse_args()
    result = asyncio.run(
        seed_offline_demo(args.db, args.cache_dir, manifest_out=args.manifest_out)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
