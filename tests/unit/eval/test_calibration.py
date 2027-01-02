"""Unit tests for calibration-split-only enforcement and hashing (Step 55, FR-3)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from oasis.bench.population import frozen_manifest
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.calibration import (
    config_hashes,
    evaluate_calibration,
    load_calibration_tasks,
)


class _FakeEmbedder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            length = float(max(len(text), 1))
            out.append([
                text.lower().count("a") / length + 0.1,
                text.lower().count("e") / length + 0.1,
                text.lower().count("i") / length + 0.1,
            ])
        return out


def _make_task(task_id: str, domain: str, split: str) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        domain=domain,
        source="authored",
        statement=f"Task {task_id} in {domain}. Analyze details and provide answer.",
        reference_answer=f"Reference answer for {task_id} in {domain}.",
        split=split,
        created_at=datetime.now(UTC).isoformat(),
    )


def test_load_calibration_tasks_rejects_eval_and_incomplete_splits(tmp_path: Path) -> None:
    db_path = tmp_path / "cal.db"
    apply_migrations(db_path)
    db = Database(db_path)
    manifest = frozen_manifest()
    cal_entries = [e for e in manifest.tasks if e.split == "calibration"]
    eval_entry = next(e for e in manifest.tasks if e.split == "eval")

    with pytest.raises(ValueError, match="Expected 25"):
        load_calibration_tasks(db)

    for entry in cal_entries:
        db.insert_task(_make_task(entry.task_id, entry.domain, "calibration"))
    tasks = load_calibration_tasks(db)
    assert len(tasks) == 25
    assert all(t.split == "calibration" for t in tasks)

    # Inject a forged eval-split task pretending to have split='calibration'.
    db.insert_task(_make_task(eval_entry.task_id, eval_entry.domain, "calibration"))
    with pytest.raises(ValueError, match="FR-3 violation"):
        load_calibration_tasks(db)


def test_evaluate_calibration_rejects_eval_and_emits_hashes(tmp_path: Path) -> None:
    manifest = frozen_manifest()
    cal_entries = [e for e in manifest.tasks if e.split == "calibration"]
    eval_entry = next(e for e in manifest.tasks if e.split == "eval")

    with pytest.raises(ValueError, match="FR-3 violation"):
        evaluate_calibration(
            [_make_task(eval_entry.task_id, eval_entry.domain, "eval")],
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        )

    tasks = [_make_task(e.task_id, e.domain, "calibration") for e in cal_entries]
    report = evaluate_calibration(tasks, embedder=_FakeEmbedder())  # type: ignore[arg-type]
    assert report["split"] == "calibration"
    assert report["task_count"] == 25
    assert report["eval_tasks_touched"] == 0
    assert set(report["tce_candidates"]) == {
        "current_0.4_0.4_0.2",
        "balanced_0.34_0.33_0.33",
        "tighter_thresholds",
    }
    assert len(report["cm_similarity_grid"]) == 6
    assert len(report["rtpm_threshold_grid"]) == 7
    hashes = config_hashes()
    assert hashes == report["config_hashes"]
    assert "cm.yaml" in hashes and "rtpm.yaml" in hashes
    assert all(len(v) == 64 for v in hashes.values())
