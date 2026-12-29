"""Verify and install the reviewed benchmark population (FR-3, NFR-4)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from oasis.bench.ingest import assert_no_leakage, read_task_records
from oasis.bench.manifest import (
    BenchmarkManifest,
    compute_file_sha256_lf,
    task_entry,
    verify_manifest,
)
from oasis.bench.models import TaskRecord
from oasis.db.models import Database
from oasis.db.models import TaskRecord as StoredTask

CONFIG = Path(__file__).resolve().parents[3] / "config" / "benchmark.yaml"
MANIFEST = CONFIG.with_name("benchmark_manifest.json")
# The sign-off covers the dataset revisions, full file hashes and each task's split.
APPROVED_MANIFEST_SHA256 = "ac8bbc6de2354480584ae5c83e16f7c397fcf2e0d0a5b1c41ac97fdabc92c7b8"


def frozen_manifest() -> BenchmarkManifest:
    if compute_file_sha256_lf(MANIFEST) != APPROVED_MANIFEST_SHA256:
        raise ValueError("The benchmark manifest differs from the approved freeze")
    manifest = BenchmarkManifest.model_validate_json(MANIFEST.read_bytes())
    if compute_file_sha256_lf(CONFIG) != manifest.config_sha256:
        raise ValueError("The benchmark configuration differs from the approved freeze")
    return manifest


def _verify_records(records: list[TaskRecord], manifest: BenchmarkManifest) -> None:
    try:
        assert_no_leakage(records)
    except AssertionError as exc:
        raise ValueError(str(exc)) from exc
    if sorted((task_entry(row) for row in records), key=lambda entry: entry.task_id) != manifest.tasks:
        raise ValueError("The records differ from the frozen population")


def install_records(db: Database, records: list[TaskRecord]) -> int:
    """Validate the entire population before opening a write transaction."""
    _verify_records(records, frozen_manifest())
    return db.insert_tasks([StoredTask.model_validate(row) for row in records])


def install_population(db: Database, path: Path) -> int:
    """Verify the source file and install exactly the records that were checked."""
    frozen_manifest()
    differences = verify_manifest(path, CONFIG, MANIFEST)
    if differences:
        raise ValueError("\n".join(differences))
    return install_records(db, read_task_records(path))


def evaluation_tasks(db: Database, requested: Sequence[StoredTask] | None = None) -> list[StoredTask]:
    """Select only approved evaluation rows when a benchmark is installed.

    A database containing only ad hoc examples can still run smoke tests.
    """
    manifest = frozen_manifest()
    approved = {entry.task_id: entry for entry in manifest.tasks}
    stored = {row.task_id: row for row in db.list_tasks()}
    present = stored.keys() & approved.keys()
    if present:
        records = [TaskRecord.model_validate(stored[key].model_dump()) for key in present]
        _verify_records(records, manifest)
    if requested is None:
        return [row for key, row in stored.items() if row.split == "eval" and (not present or key in approved)]

    for row in requested:
        if row.split != "eval" or stored.get(row.task_id) != row:
            raise ValueError("Matrix tasks must match stored evaluation-split records")
        if present and row.task_id not in approved:
            raise ValueError("Matrix task is outside the frozen population")
    return list(requested)


def main() -> None:
    parser = argparse.ArgumentParser(description="Install the verified OASIS benchmark in SQLite")
    parser.add_argument("--tasks", type=Path, required=True)
    args = parser.parse_args()
    count = install_population(Database(), args.tasks)
    print(f"Verified 75 evaluation and 25 calibration tasks. Inserted {count} new records.")


if __name__ == "__main__":
    main()
