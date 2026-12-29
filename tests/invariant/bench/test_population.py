"""Frozen population integrity and database isolation (FR-3, NFR-4)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oasis.api.app import create_app
from oasis.bench import population
from oasis.bench.ingest import assert_no_leakage, ingest_benchmarks, save_task_records
from oasis.bench.manifest import build_manifest, save_manifest
from oasis.bench.models import TaskRecord
from oasis.bench.population import evaluation_tasks, frozen_manifest, install_population
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database


def test_approved_manifest_has_fixed_splits_and_identities() -> None:
    manifest = frozen_manifest()
    assert len({row.task_id for row in manifest.tasks}) == len(manifest.tasks) == 100
    assert len({(row.source, row.source_ref) for row in manifest.tasks if row.source_ref}) == 60
    assert manifest.counts.split == {"eval": 75, "calibration": 25}
    assert len(manifest.counts.domain) == 5
    for domain in manifest.counts.domain:
        assert sum(row.domain == domain and row.split == "calibration" for row in manifest.tasks) == 5
        assert sum(row.domain == domain and row.split == "eval" for row in manifest.tasks) == 15


@pytest.fixture
def candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Database, Path, list[TaskRecord]]:
    """Use a local candidate to exercise the installation path without network access."""
    path = tmp_path / "tasks.jsonl"
    rows = ingest_benchmarks(use_fixtures=True, output_path=path)
    manifest = save_manifest(build_manifest(path, population.CONFIG), tmp_path / "manifest.json")
    monkeypatch.setattr(population, "MANIFEST", manifest)
    monkeypatch.setattr(population, "APPROVED_MANIFEST_SHA256", population.compute_file_sha256_lf(manifest))
    db = Database(tmp_path / "tasks.db")
    apply_migrations(db.db_path)
    return db, path, rows


def test_install_is_idempotent_and_rejects_conflict_atomically(
    candidate: tuple[Database, Path, list[TaskRecord]],
) -> None:
    db, path, rows = candidate
    conflict = rows[-1].model_copy(update={"statement": "Conflicting statement"})
    db.insert_task(population.StoredTask.model_validate(conflict))
    with pytest.raises(ValueError, match="conflicts"):
        install_population(db, path)
    assert [row.task_id for row in db.list_tasks()] == [conflict.task_id]
    with pytest.raises(ValueError, match="frozen population"):
        evaluation_tasks(db)


def test_reject_forged_split_and_changed_database_content(
    candidate: tuple[Database, Path, list[TaskRecord]],
) -> None:
    db, path, rows = candidate
    assert install_population(db, path) == len(rows)
    assert install_population(db, path) == 0
    selected = evaluation_tasks(db)
    assert {r.task_id for r in selected} == {r.task_id for r in rows if r.split == "eval"}
    calibration = db.list_tasks(split="calibration")[0]
    forged = calibration.model_copy(update={"split": "eval"})
    with pytest.raises(ValueError, match="evaluation-split"):
        evaluation_tasks(db, [forged])
    with db.get_connection() as conn:
        conn.execute("UPDATE task SET split='eval' WHERE task_id=?", (calibration.task_id,))
    with pytest.raises(ValueError, match="frozen population"):
        evaluation_tasks(db)


def test_reject_rewritten_manifest_and_changed_reference(
    candidate: tuple[Database, Path, list[TaskRecord]],
) -> None:
    db, path, rows = candidate
    rows[0] = rows[0].model_copy(update={"reference_answer": "Changed answer"})
    save_task_records(rows, path)
    with pytest.raises(ValueError, match="spec SHA-256"):
        install_population(db, path)
    save_manifest(build_manifest(path, population.CONFIG), population.MANIFEST)
    with pytest.raises(ValueError, match="approved freeze"):
        install_population(db, path)
    assert not db.list_tasks()


def test_duplicate_identity_and_normalized_prompt(
    candidate: tuple[Database, Path, list[TaskRecord]],
) -> None:
    _, _, rows = candidate
    row = next(item for item in rows if item.source_ref)
    with pytest.raises(AssertionError, match="duplicate task ID"):
        assert_no_leakage([row, row])
    with pytest.raises(AssertionError, match="duplicate statement"):
        assert_no_leakage([row, row.model_copy(update={"task_id": "new", "statement": row.statement.swapcase() + "  "})])
    with pytest.raises(AssertionError, match="duplicate source"):
        assert_no_leakage([row, row.model_copy(update={"task_id": "new", "statement": "New content"})])


def test_api_rejects_calibration_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OASIS_DB_PATH", str(tmp_path / "api.db"))
    apply_migrations(tmp_path / "api.db")
    client = TestClient(create_app())
    response = client.post(
        "/v1/benchmark/jobs", json={"name": "invalid", "task_split": "calibration"},
        headers={"X-API-Key": "dev-local-key"},
    )
    assert response.status_code == 422
