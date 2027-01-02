"""Build and verify the reproducible offline OASIS research artifact bundle (Step 65)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database
from oasis.demo import DEMO_JOB_ID, demo_tasks, seed_offline_demo
from oasis.eval.calibration import FROZEN_CONFIG_FILES, config_hashes
from oasis.eval.rehearsal import REHEARSAL_BUDGET
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.jsonl_sink import scan_secrets

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLE_VERSION = "oasis-artifact-v1"
INCLUDED_DOCS = (
    "PILOT_APPROVAL.md",
    "PILOT_REPORT.md",
    "CALIBRATION_REPORT.md",
    "JUDGE_VALIDATION_STATUS.md",
    "EVALUATION_PROTOCOL_V1.md",
    "CLAIM_TRACEABILITY.md",
    "DEMO_GUIDE.md",
    "ARTIFACT_REPRODUCTION.md",
)
_TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".md", ".yaml", ".yml", ".txt", ".sha256"})
_CHECKSUMS_FILE = "CHECKSUMS.sha256"
_MANIFEST_FILE = "artifact_manifest.json"


def _sha256_file(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _iter_bundle_files(bundle_dir: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in bundle_dir.rglob("*")
            if path.is_file() and path.name != _CHECKSUMS_FILE
        ),
        key=lambda p: p.relative_to(bundle_dir).as_posix(),
    )


def _scan_bundle_secrets(bundle_dir: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for path in bundle_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in _TEXT_SUFFIXES:
            for item in scan_secrets(path):
                findings.append({"file": path.relative_to(bundle_dir).as_posix(), **item})
    return findings


def _write_checksums(bundle_dir: Path) -> int:
    lines: list[str] = []
    for path in _iter_bundle_files(bundle_dir):
        rel = path.relative_to(bundle_dir).as_posix()
        lines.append(f"{_sha256_file(path)}  {rel}")
    (bundle_dir / _CHECKSUMS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def build_artifact_bundle(
    output_dir: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Assemble a clean offline artifact bundle with checksums and secret checks."""
    root = repo_root or REPO_ROOT
    config_src = root / "config"
    docs_src = root / "docs"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "config").mkdir(parents=True, exist_ok=True)
    (output_dir / "docs").mkdir(parents=True, exist_ok=True)
    demo_dir = output_dir / "demo"
    cache_dir = demo_dir / "cache"
    demo_dir.mkdir(parents=True, exist_ok=True)

    for name in (*FROZEN_CONFIG_FILES, "protocol_v1_freeze.json"):
        src = config_src / name
        if src.is_file():
            shutil.copy2(src, output_dir / "config" / name)
    for name in INCLUDED_DOCS:
        src = docs_src / name
        if src.is_file():
            shutil.copy2(src, output_dir / "docs" / name)

    demo_summary = asyncio.run(
        seed_offline_demo(
            demo_dir / "demo.db",
            cache_dir,
            manifest_out=demo_dir / "demo_summary.json",
        )
    )
    protocol_path = output_dir / "config" / "protocol_v1_freeze.json"
    protocol_sha = _sha256_file(protocol_path) if protocol_path.is_file() else None
    manifest: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "provenance_class": "synthetic_rehearsal_bundle",
        "study_eligible": False,
        "live_study_status": "deferred_steps_58_62_pending_quota",
        "judge_validation_status": "deferred_no_independent_labelers_verifier_led_fallback",
        "protocol_sha256": protocol_sha,
        "config_hashes": config_hashes(output_dir / "config"),
        "demo_summary": demo_summary,
        "secret_findings": 0,
    }
    (output_dir / _MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    findings = _scan_bundle_secrets(output_dir)
    if findings:
        raise ValueError(f"Secret scan failed on artifact bundle: {len(findings)} finding(s)")
    file_count = _write_checksums(output_dir)
    manifest["checksummed_files"] = file_count
    return manifest


def _verify_offline_replay(bundle_dir: Path, tmp_replay_db: Path) -> dict[str, Any]:
    demo_db = Database(bundle_dir / "demo" / "demo.db")
    full_run = next(
        (r for r in demo_db.list_runs(job_id=DEMO_JOB_ID) if r.arm == "full"),
        None,
    )
    if full_run is None:
        raise ValueError("Demo database is missing the seeded 'full' run")

    apply_migrations(tmp_replay_db)
    replay_db = Database(tmp_replay_db)
    task = next(t for t in demo_tasks() if t.task_id == full_run.task_id)
    replay_db.insert_task(task)
    with tempfile.TemporaryDirectory(prefix="oasis_replay_") as tmp_dir:
        tmp_cache = Path(tmp_dir)
        for cache_file in (bundle_dir / "demo" / "cache").glob("*.jsonl"):
            shutil.copy2(cache_file, tmp_cache / cache_file.name)
        runner = BenchmarkRunner(
            db=replay_db,
            mode="replay",
            cache_dir=tmp_cache,
            concurrency=1,
        )
        loop = asyncio.new_event_loop()
        orig_connect = socket.socket.connect

        def _blocked_connect(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"Unexpected network access during offline replay: {args}")

        socket.socket.connect = _blocked_connect  # type: ignore[method-assign]
        try:
            replayed = loop.run_until_complete(
                runner.run_task(
                    task,
                    arm="full",
                    seed=1,
                    budget=REHEARSAL_BUDGET,
                    framework="langgraph",
                    job_id=DEMO_JOB_ID,
                    replay_source_run_id=full_run.run_id,
                )
            )
        finally:
            socket.socket.connect = orig_connect  # type: ignore[method-assign]
            loop.close()

    matched = (
        replayed.status == full_run.status
        and replayed.total_calls == full_run.total_calls
        and replayed.total_tokens == full_run.total_tokens
    )
    if not matched:
        raise ValueError("Offline replay did not match the bundled seeded 'full' run")
    return {
        "arm": "full",
        "source_run_id": full_run.run_id,
        "status": replayed.status,
        "provenance_class": replayed.manifest.get("provenance_class"),
        "calls": replayed.total_calls,
        "tokens": replayed.total_tokens,
        "matched": matched,
    }


def verify_artifact_bundle(bundle_dir: Path, *, replay_db_path: Path | None = None) -> dict[str, Any]:
    """Verify checksums, secret scan, protocol hashes, and zero-network replay."""
    checksums_path = bundle_dir / _CHECKSUMS_FILE
    manifest_path = bundle_dir / _MANIFEST_FILE
    if not checksums_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Artifact bundle is missing CHECKSUMS.sha256 or artifact_manifest.json")

    expected: dict[str, str] = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        expected[rel] = digest

    actual_files = {p.relative_to(bundle_dir).as_posix() for p in _iter_bundle_files(bundle_dir)}
    if actual_files != set(expected):
        missing = sorted(set(expected) - actual_files)
        extra = sorted(actual_files - set(expected))
        raise ValueError(f"Bundle file mismatch: missing={missing}, extra={extra}")

    for rel, digest in expected.items():
        actual_digest = _sha256_file(bundle_dir / rel)
        if actual_digest != digest:
            raise ValueError(f"Checksum mismatch for {rel}: expected {digest}, got {actual_digest}")

    findings = _scan_bundle_secrets(bundle_dir)
    if findings:
        raise ValueError(f"Secret scan failed on artifact bundle: {len(findings)} finding(s)")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol_path = bundle_dir / "config" / "protocol_v1_freeze.json"
    if manifest.get("protocol_sha256") != _sha256_file(protocol_path):
        raise ValueError("Bundle protocol_sha256 does not match config/protocol_v1_freeze.json")
    if manifest.get("config_hashes") != config_hashes(bundle_dir / "config"):
        raise ValueError("Bundle config_hashes do not match bundled config files")

    replay_result: dict[str, Any] | None = None
    if replay_db_path is not None:
        if replay_db_path.exists():
            replay_db_path.unlink()
        replay_result = _verify_offline_replay(bundle_dir, replay_db_path)

    return {
        "verified": True,
        "files_checked": len(expected),
        "secret_findings": 0,
        "replay": replay_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify the offline OASIS artifact bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay-db", type=Path, default=None)
    args = parser.parse_args()

    built = build_artifact_bundle(args.output)
    result: dict[str, Any] = {"built": built}
    if args.verify:
        result["verification"] = verify_artifact_bundle(
            args.output,
            replay_db_path=args.replay_db or (args.output.parent / "_verify_replay.db"),
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
