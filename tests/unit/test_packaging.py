"""Packaging contract tests for Step 63: Docker, Compose, build contexts, README, and demo seeder."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import yaml

from oasis.db.models import Database
from oasis.demo import DEMO_JOB_ID, seed_offline_demo
from oasis.eval.manifest import validate_result_file
from oasis.rtpm.embedder import MINILM_REVISION

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dockerfiles_and_build_contexts_are_pinned_and_secret_safe() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv==0.11.33" in dockerfile
    assert "uv pip install --python /app/.venv/bin/python" in dockerfile
    assert "en_core_web_sm-3.8.0-py3-none-any.whl" in dockerfile
    assert MINILM_REVISION in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "LITELLM_LOCAL_MODEL_COST_MAP=True" in dockerfile
    assert "python -m oasis.db migrate" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/healthz" in dockerfile

    root_ignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".env", "artifacts/", "data/*.db", "data/*.jsonl", "*.key", "*.pem"):
        assert pattern in root_ignore, f"Missing {pattern!r} in root .dockerignore"

    fe_ignore = REPO_ROOT / "frontend" / ".dockerignore"
    assert fe_ignore.exists(), "frontend/.dockerignore is required to restrict build context"
    fe_text = fe_ignore.read_text(encoding="utf-8")
    for pattern in ("node_modules", "dist", ".env"):
        assert pattern in fe_text, f"Missing {pattern!r} in frontend/.dockerignore"


def test_docker_compose_offline_defaults_and_healthchecks() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    api = compose["services"]["api"]
    dashboard = compose["services"]["dashboard"]

    # Must run without a pre-existing .env file.
    env_files = api["env_file"]
    assert isinstance(env_files, list) and env_files[0]["required"] is False
    assert api["environment"]["HF_HUB_OFFLINE"] == "1"
    assert api["environment"]["TRANSFORMERS_OFFLINE"] == "1"
    assert "OASIS_MODE" in api["environment"]
    assert "healthcheck" in api
    assert "healthcheck" in dashboard
    assert dashboard["depends_on"]["api"]["condition"] == "service_healthy"
    cmd = " ".join(api["command"])
    assert "python -m oasis.db migrate" in cmd
    assert "python -m oasis.demo" in cmd
    assert "uvicorn oasis.api.app:app" in cmd
    assert "demo.db" in api["environment"]["OASIS_DB_PATH"]


def test_readme_commands_reference_real_modules() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "oasis.bench.smoke" not in readme
    assert "docker compose up --build" in readme
    assert "python -m oasis.demo" in readme
    assert "python -m oasis.eval.rehearsal" in readme
    assert "mypy --strict src/oasis" in readme
    assert "docs/PILOT_APPROVAL.md" in readme


@pytest.mark.asyncio
async def test_offline_demo_seeder_is_idempotent_synthetic_and_scrubbed(tmp_path: Path) -> None:
    db_path = tmp_path / "demo.db"
    cache_dir = tmp_path / "cache"
    manifest_path = tmp_path / "demo_summary.json"
    try:
        first = await seed_offline_demo(db_path, cache_dir, manifest_out=manifest_path)
        assert first["seeded"] is True
        assert first["job_id"] == DEMO_JOB_ID
        assert first["runs"] == 3
        assert first["provenance_class"] == "synthetic"
        assert first["study_eligible"] is False
        assert first["secret_findings"] == 0
        assert set(first["arms"]) == {"full", "rbe_rtpm_re", "vanilla_fixed"}
        seeded_db = Database(db_path)
        by_arm = {r.arm: r for r in seeded_db.list_runs(job_id=DEMO_JOB_ID)}
        assert by_arm["full"].status == "completed" and by_arm["full"].total_calls > 0
        assert by_arm["rbe_rtpm_re"].status == "completed" and by_arm["rbe_rtpm_re"].total_calls > 0
        assert by_arm["vanilla_fixed"].status == "halted_budget"
        assert len(seeded_db.get_scores_for_run(by_arm["full"].run_id)) > 0
        assert len(seeded_db.get_scores_for_run(by_arm["rbe_rtpm_re"].run_id)) > 0

        manifest = validate_result_file(
            manifest_path,
            expected_kind="api_export",
            expected_job_id=DEMO_JOB_ID,
            expected_provenance="synthetic",
        )
        assert manifest["provenance_class"] == "synthetic"

        # Second invocation is a clean no-op without duplicating runs.
        second = await seed_offline_demo(db_path, cache_dir)
        assert second["seeded"] is False
        assert second["runs"] == 3
        all_runs = Database(db_path).list_runs(job_id=DEMO_JOB_ID)
        assert len(all_runs) == 3

        # Verify the scrubbed demo cache replays the completed 'full' run with zero network access.
        import socket

        from oasis.db.migrate import apply_migrations
        from oasis.eval.runner import BenchmarkRunner

        src_full = next(r for r in all_runs if r.arm == "full")
        replay_db_path = tmp_path / "replay_demo.db"
        apply_migrations(replay_db_path)
        replay_db = Database(replay_db_path)
        src_task = Database(db_path).get_task(src_full.task_id)
        assert src_task is not None
        replay_db.insert_task(src_task)

        orig_connect = socket.socket.connect

        def _block(*args: object, **kwargs: object) -> None:
            raise RuntimeError("Network blocked during demo replay")

        socket.socket.connect = _block  # type: ignore[method-assign]
        try:
            replay_runner = BenchmarkRunner(
                db=replay_db, concurrency=1, mode="replay", cache_dir=cache_dir, fake_llm=None,
            )
            replayed = await replay_runner.run_task(
                src_task,
                arm="full",
                seed=src_full.seed,
                job_id=DEMO_JOB_ID,
                replay_source_run_id=src_full.run_id,
            )
        finally:
            socket.socket.connect = orig_connect  # type: ignore[method-assign]
        assert replayed.status == "completed"
        assert replayed.total_calls == src_full.total_calls
        assert replayed.total_tokens == src_full.total_tokens
    finally:
        gc.collect()
