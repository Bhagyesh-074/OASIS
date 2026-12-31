"""Shared reproducibility metadata and result-manifest validation (Step 47, V21, G09)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

from oasis.cm.scope import MemoryScope
from oasis.db.models import RunRecord
from oasis.eval.study_design import ARMS, DESIGN
from oasis.opportunities import VERSION as OPPORTUNITY_VERSION

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
SCHEMA_VERSION: Final = 2

ProvenanceClass = Literal["synthetic", "live", "replay", "historical_placeholder"]
PROVENANCE_CLASSES: Final[frozenset[str]] = frozenset({
    "synthetic",
    "live",
    "replay",
    "historical_placeholder",
})
RESULT_KINDS: Final[frozenset[str]] = frozenset({
    "run",
    "matrix_summary",
    "oracle_sweep",
    "job_ledger",
    "detection_report",
    "replay_cache",
    "api_export",
})
MODEL_ENV_DEFAULTS = {
    "OASIS_MODEL_DEFAULT": "gpt-4o-mini-2024-07-18",
    "OASIS_MODEL_CHEAP": "gpt-4o-mini-2024-07-18",
    "OASIS_MODEL_STRONG": "gpt-4o-2024-11-20",
    "OASIS_MODEL_JUDGE": "gpt-4o-mini-2024-07-18",
}
MANIFEST_DISTRIBUTIONS = (
    "oasis",
    "ag2",
    "datasets",
    "fastapi",
    "langgraph",
    "litellm",
    "networkx",
    "numpy",
    "pandas",
    "pydantic",
    "python-dotenv",
    "python-ulid",
    "scipy",
    "sentence-transformers",
    "spacy",
    "uvicorn",
)
_REQUIRED_ENV_KEYS: Final[tuple[str, ...]] = (
    "git_commit",
    "git_dirty",
    "python_version",
    "library_versions",
    "uv_lock_sha256",
    "model_identifiers",
    "config_sha256",
    "scorer_versions",
    "config_hash",
    "design_version",
    "opportunity_version",
)
_REQUIRED_RESULT_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "result_kind",
    "provenance_class",
    "job_id",
    "mode",
    "input_ids",
    "seeds",
    "attempt_ids",
    "prompts",
    "agent_temperatures",
    "cache_identity",
    *_REQUIRED_ENV_KEYS,
)


class ManifestValidationError(ValueError):
    """Raised when a result manifest is missing, malformed, orphaned, or mismatched."""


class ProvenanceMixingError(ManifestValidationError):
    """Raised when results from incompatible provenance classes are pooled or resumed."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_provenance(
    mode: str,
    *,
    using_fake_llm: bool = False,
    is_historical: bool = False,
) -> ProvenanceClass:
    """Classify execution provenance strictly so study classes never mix silently."""
    if is_historical:
        return "historical_placeholder"
    if using_fake_llm:
        return "synthetic"
    if mode == "live":
        return "live"
    if mode == "replay":
        return "replay"
    raise ManifestValidationError(f"Unsupported execution mode for provenance: {mode!r}")


def manifest_provenance(manifest: Mapping[str, Any]) -> ProvenanceClass:
    """Read provenance_class from a run/result manifest; legacy unmarked rows are historical placeholders."""
    raw = manifest.get("provenance_class")
    if raw is None:
        return "historical_placeholder"
    if not isinstance(raw, str) or raw not in PROVENANCE_CLASSES:
        raise ManifestValidationError(f"Invalid provenance_class: {raw!r}")
    return raw  # type: ignore[return-value]


def require_homogeneous_provenance(
    classes: Sequence[ProvenanceClass | str | None],
    *,
    context: str = "results",
) -> ProvenanceClass | None:
    """Reject mixing synthetic, live, replay, or historical_placeholder results."""
    if not classes:
        return None
    normalized: set[ProvenanceClass] = set()
    for item in classes:
        if item is None:
            normalized.add("historical_placeholder")
        elif isinstance(item, str) and item in PROVENANCE_CLASSES:
            normalized.add(item)  # type: ignore[arg-type]
        else:
            raise ManifestValidationError(f"Invalid provenance_class in {context}: {item!r}")
    if len(normalized) > 1:
        ordered = ", ".join(sorted(normalized))
        raise ProvenanceMixingError(
            f"Cannot mix provenance classes in {context}: {ordered}"
        )
    return next(iter(normalized))


def capture_scorer_versions() -> dict[str, str]:
    """Capture pinned versions of every quality scorer and detection rule set."""
    from oasis.eval.final_scoring import JUDGE_MODEL, POLICY
    from oasis.eval.injection.detection import load_detection_config
    from oasis.rtpm.l3_verifiers.evidence import (
        CITATION_VERSION,
        CODE_VERSION,
        NUMERIC_VERSION,
    )
    from oasis.rtpm.rubric_r3 import RUBRIC_SHA256

    return {
        "final_policy": POLICY,
        "judge_model": JUDGE_MODEL,
        "rubric_sha256": RUBRIC_SHA256,
        "code_verifier": CODE_VERSION,
        "numeric_verifier": NUMERIC_VERSION,
        "citation_verifier": CITATION_VERSION,
        "detection_version": load_detection_config().version,
    }


def _capture_git_state(*, strict: bool) -> dict[str, Any]:
    commit = os.environ.get("OASIS_GIT_COMMIT")
    dirty: bool | None = None
    status_sha: str | None = None
    if strict or (REPO_ROOT / ".git").exists():
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        status_text = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout
        dirty = bool(status_text.strip())
        status_sha = sha256_text(status_text)
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_status_sha256": status_sha,
    }


def compute_config_hash(env: Mapping[str, Any]) -> str:
    """Compute a canonical SHA-256 over code-external configuration, models, lock, and scorers."""
    payload = {
        "config_sha256": env.get("config_sha256"),
        "configured_models": (env.get("model_identifiers") or {}).get("configured"),
        "scorer_versions": env.get("scorer_versions"),
        "uv_lock_sha256": env.get("uv_lock_sha256"),
        "design_version": env.get("design_version"),
        "opportunity_version": env.get("opportunity_version"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def cache_identity(path: Path | None, *, role: str = "cache") -> dict[str, Any] | None:
    """Snapshot the identity of a cache file without exposing absolute host paths or secrets."""
    if path is None:
        return None
    exists = path.exists() and path.is_file()
    return {
        "role": role,
        "cache_file": path.name,
        "exists": exists,
        "sha256": sha256_file(path) if exists else None,
        "size_bytes": path.stat().st_size if exists else 0,
    }


def capture_environment(*, strict: bool) -> dict[str, Any]:
    """Record git state, dependency/model/scorer revisions, and config hashes."""
    git_state = _capture_git_state(strict=strict)
    versions: dict[str, str | None] = {}
    for distribution in MANIFEST_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            if strict:
                raise
            versions[distribution] = None
    lock = REPO_ROOT / "uv.lock"
    env: dict[str, Any] = {
        **git_state,
        "python_version": platform.python_version(),
        "library_versions": versions,
        "uv_lock_sha256": sha256_file(lock) if strict or lock.exists() else None,
        "model_identifiers": {
            "configured": {name: os.environ.get(name, default) for name, default in MODEL_ENV_DEFAULTS.items()},
            "observed": [],
        },
        "config_sha256": {
            path.relative_to(REPO_ROOT).as_posix(): sha256_file(path)
            for path in sorted(CONFIG_DIR.rglob("*.yaml"))
        },
        "scorer_versions": capture_scorer_versions(),
        "design_version": DESIGN.version,
        "opportunity_version": OPPORTUNITY_VERSION,
    }
    env["config_hash"] = compute_config_hash(env)
    return env


def run_manifest(
    run: RunRecord,
    *,
    use_memory: bool = False,
    estimator: str = "heuristic",
    memory_scope: MemoryScope | None = None,
    provenance_class: ProvenanceClass | None = None,
    input_ids: Sequence[str] | None = None,
    task_statement_sha256: str | None = None,
    prompts: Mapping[str, str] | None = None,
    agent_temperatures: Mapping[str, float] | None = None,
    cache_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    enabled = use_memory or run.arm == "full"
    scope = memory_scope or MemoryScope(session_id=run.run_id)
    if scope.task_order and scope.task_order[scope.position] != run.task_id:
        raise ValueError("Task does not match the declared memory order")
    resolved_provenance = provenance_class or classify_provenance(run.mode)
    if resolved_provenance not in PROVENANCE_CLASSES:
        raise ManifestValidationError(f"Invalid provenance_class: {resolved_provenance!r}")
    prompt_map = dict(prompts) if prompts is not None else {}
    if task_statement_sha256 is not None:
        prompt_map.setdefault("task_statement_sha256", task_statement_sha256)
    return {
        "schema_version": SCHEMA_VERSION,
        "result_kind": "run",
        "provenance_class": resolved_provenance,
        "memory_scope": scope.model_dump(mode="json") if enabled else None,
        "use_memory": enabled,
        "estimator": estimator,
        "mechanisms": (
            {"sizing": False, "adaptation": False, "monitoring": False, "replacement": False}
            if run.arm == "oracle"
            else ARMS[run.arm].model_dump() if run.arm in ARMS else None
        ),
        "comparison": "planner" if estimator == "llm_planner" else "standard",
        "budget_json": json.loads(run.budget_json) if isinstance(run.budget_json, str) else run.budget_json,
        "input_ids": list(input_ids) if input_ids is not None else [run.task_id],
        "attempt_ids": [run.attempt_id] if run.attempt_id else [run.run_id],
        "seeds": [run.seed],
        "prompts": prompt_map,
        "agent_temperatures": dict(agent_temperatures) if agent_temperatures is not None else {},
        "cache_identity": dict(cache_info) if cache_info is not None else None,
        **capture_environment(strict=False),
        **run.model_dump(include={
            "run_id", "attempt_id", "task_id", "job_id", "arm", "seed", "framework", "mode",
            "retry_of_run_id", "oracle_k", "replay_session_id",
        }),
    }


def manifest_resume_issues(
    previous: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> list[str]:
    """Return every incompatibility preventing ``expected`` from resuming ``previous``."""
    issues: list[str] = []
    prev_prov = manifest_provenance(previous)
    exp_prov = manifest_provenance(expected)
    if prev_prov != exp_prov:
        issues.append(f"provenance_class mismatch: {prev_prov!r} != {exp_prov!r}")
    for key in (
        "mode",
        "framework",
        "git_commit",
        "git_dirty",
        "config_sha256",
        "config_hash",
        "scorer_versions",
        "design_version",
        "opportunity_version",
    ):
        prev_val = previous.get(key)
        exp_val = expected.get(key)
        if prev_val != exp_val:
            issues.append(f"{key} mismatch: {prev_val!r} != {exp_val!r}")
    prev_models = (previous.get("model_identifiers") or {}).get("configured")
    exp_models = (expected.get("model_identifiers") or {}).get("configured")
    if prev_models != exp_models:
        issues.append(f"configured models mismatch: {prev_models!r} != {exp_models!r}")
    prev_task_sha = (previous.get("prompts") or {}).get("task_statement_sha256")
    exp_task_sha = (expected.get("prompts") or {}).get("task_statement_sha256")
    if exp_task_sha is not None and prev_task_sha != exp_task_sha:
        issues.append(f"task_statement_sha256 mismatch: {prev_task_sha!r} != {exp_task_sha!r}")
    return issues


def build_result_manifest(
    *,
    result_kind: str,
    job_id: str,
    mode: str,
    provenance_class: ProvenanceClass,
    input_ids: Sequence[str],
    seeds: Sequence[int],
    attempt_ids: Sequence[str],
    result_path: Path | None = None,
    result_sha256: str | None = None,
    observed_models: Sequence[str] = (),
    prompts: Mapping[str, Any] | None = None,
    agent_temperatures: Mapping[str, Any] | None = None,
    cache_info: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Build a complete, validated manifest for any persisted result file."""
    if result_kind not in RESULT_KINDS:
        raise ManifestValidationError(f"Unknown result_kind: {result_kind!r}")
    if provenance_class not in PROVENANCE_CLASSES:
        raise ManifestValidationError(f"Invalid provenance_class: {provenance_class!r}")
    environment = capture_environment(strict=strict)
    environment["model_identifiers"]["observed"] = sorted(set(observed_models))
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "result_kind": result_kind,
        "provenance_class": provenance_class,
        "job_id": job_id,
        "mode": mode,
        "input_ids": list(input_ids),
        "seeds": list(seeds),
        "attempt_ids": list(attempt_ids),
        "prompts": dict(prompts) if prompts is not None else {},
        "agent_temperatures": dict(agent_temperatures) if agent_temperatures is not None else {},
        "cache_identity": dict(cache_info) if cache_info is not None else None,
        **environment,
    }
    if extra:
        manifest.update(dict(extra))
    if "result_file" in manifest and manifest["result_file"] is not None:
        rf = manifest["result_file"]
        if not _is_non_empty_str(rf) or Path(rf).name != rf or "/" in rf or "\\" in rf:
            raise ManifestValidationError(f"result_file must be a plain basename, got {rf!r}")
    if result_path is not None:
        manifest["result_file"] = result_path.name
        manifest["result_sha256"] = result_sha256 if result_sha256 is not None else sha256_file(result_path)
    elif result_sha256 is not None:
        manifest["result_sha256"] = result_sha256
    validate_result_manifest(manifest, result_path=result_path, expected_kind=result_kind, expected_job_id=job_id)
    return manifest


def manifest_path_for(result_path: Path) -> Path:
    return result_path.with_name(f"{result_path.name}.manifest.json")


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write strict JSON (LF, allow_nan=False) via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_result_manifest(
    result_path: Path,
    manifest: Mapping[str, Any],
    *,
    manifest_path: Path | None = None,
) -> Path:
    """Bind ``manifest`` to ``result_path``'s exact bytes on disk and write atomically."""
    if not result_path.exists() or not result_path.is_file():
        raise ManifestValidationError(f"Cannot write manifest for missing result file: {result_path}")
    bound = dict(manifest)
    bound["result_file"] = result_path.name
    bound["result_sha256"] = sha256_file(result_path)
    validate_result_manifest(bound, result_path=result_path)
    target = manifest_path if manifest_path is not None else manifest_path_for(result_path)
    write_json_atomic(target, bound)
    return target


def _is_non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_result_manifest(
    manifest: Mapping[str, Any],
    *,
    result_path: Path | None = None,
    expected_kind: str | None = None,
    expected_job_id: str | None = None,
    expected_provenance: ProvenanceClass | None = None,
) -> None:
    """Validate manifest completeness, types, provenance class, and optional result-file digest."""
    if not isinstance(manifest, Mapping):
        raise ManifestValidationError("Manifest must be a JSON object")
    missing = [key for key in _REQUIRED_RESULT_KEYS if key not in manifest]
    if missing:
        raise ManifestValidationError(f"Manifest missing required fields: {missing}")

    version = manifest["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ManifestValidationError(f"Unsupported manifest schema_version: {version!r}")

    kind = manifest["result_kind"]
    if not isinstance(kind, str) or kind not in RESULT_KINDS:
        raise ManifestValidationError(f"Invalid result_kind: {kind!r}")
    if expected_kind is not None and kind != expected_kind:
        raise ManifestValidationError(f"result_kind mismatch: expected {expected_kind!r}, got {kind!r}")

    prov = manifest["provenance_class"]
    if not isinstance(prov, str) or prov not in PROVENANCE_CLASSES:
        raise ManifestValidationError(f"Invalid provenance_class: {prov!r}")
    if expected_provenance is not None and prov != expected_provenance:
        raise ProvenanceMixingError(
            f"provenance_class mismatch: expected {expected_provenance!r}, got {prov!r}"
        )

    job_id = manifest["job_id"]
    if not _is_non_empty_str(job_id):
        raise ManifestValidationError(f"job_id must be a non-empty string, got {job_id!r}")
    if expected_job_id is not None and job_id != expected_job_id:
        raise ManifestValidationError(f"job_id mismatch: expected {expected_job_id!r}, got {job_id!r}")

    mode = manifest["mode"]
    if mode not in ("live", "replay"):
        raise ManifestValidationError(f"mode must be 'live' or 'replay', got {mode!r}")

    if manifest["git_commit"] is not None and not _is_non_empty_str(manifest["git_commit"]):
        raise ManifestValidationError(f"git_commit must be a non-empty string or None, got {manifest['git_commit']!r}")
    if manifest["git_dirty"] is not None and type(manifest["git_dirty"]) is not bool:
        raise ManifestValidationError(f"git_dirty must be a bool or None, got {manifest['git_dirty']!r}")
    if type(manifest["git_dirty"]) is bool and not _is_non_empty_str(manifest.get("git_status_sha256")):
        raise ManifestValidationError("git_status_sha256 must be a non-empty string when git_dirty is recorded")
    if not _is_non_empty_str(manifest["python_version"]):
        raise ManifestValidationError("python_version must be a non-empty string")
    if not isinstance(manifest["library_versions"], Mapping) or not all(
        isinstance(k, str) and (v is None or isinstance(v, str))
        for k, v in manifest["library_versions"].items()
    ):
        raise ManifestValidationError("library_versions must map package names to version strings or None")
    for ver_key in ("design_version", "opportunity_version"):
        if not _is_non_empty_str(manifest[ver_key]):
            raise ManifestValidationError(f"{ver_key} must be a non-empty string")
    if not isinstance(manifest["config_sha256"], Mapping) or not all(
        isinstance(k, str) and _is_non_empty_str(v) for k, v in manifest["config_sha256"].items()
    ):
        raise ManifestValidationError("config_sha256 must map config paths to SHA-256 strings")
    if not _is_non_empty_str(manifest["config_hash"]):
        raise ManifestValidationError("config_hash must be a non-empty string")
    expected_config_hash = compute_config_hash(manifest)
    if manifest["config_hash"] != expected_config_hash:
        raise ManifestValidationError(
            f"config_hash mismatch: expected {expected_config_hash!r}, got {manifest['config_hash']!r}"
        )

    models = manifest["model_identifiers"]
    if (
        not isinstance(models, Mapping)
        or not isinstance(models.get("configured"), Mapping)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in models["configured"].items())
        or not isinstance(models.get("observed"), list)
        or not all(isinstance(x, str) for x in models["observed"])
    ):
        raise ManifestValidationError("model_identifiers must define string configured mapping and observed list")
    if not isinstance(manifest["scorer_versions"], Mapping) or not manifest["scorer_versions"] or not all(
        isinstance(k, str) and _is_non_empty_str(v) for k, v in manifest["scorer_versions"].items()
    ):
        raise ManifestValidationError("scorer_versions must be a non-empty string mapping")

    for list_key in ("input_ids", "attempt_ids"):
        val = manifest[list_key]
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            raise ManifestValidationError(f"{list_key} must be a list of strings")
    seeds = manifest["seeds"]
    if not isinstance(seeds, list) or not all(type(x) is int for x in seeds):
        raise ManifestValidationError("seeds must be a list of integers")
    if not isinstance(manifest["prompts"], Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in manifest["prompts"].items()
    ):
        raise ManifestValidationError("prompts must be a mapping of strings to hash strings")
    temps = manifest["agent_temperatures"]
    if not isinstance(temps, Mapping):
        raise ManifestValidationError("agent_temperatures must be a mapping")
    for k, v in temps.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ManifestValidationError(f"Invalid agent_temperatures entry {k!r}: {v!r}")
    cache = manifest["cache_identity"]
    if cache is not None:
        if (
            not isinstance(cache, Mapping)
            or not _is_non_empty_str(cache.get("cache_file"))
            or type(cache.get("exists")) is not bool
        ):
            raise ManifestValidationError("cache_identity must be None or define cache_file and exists")
        if cache["exists"] and (
            not _is_non_empty_str(cache.get("sha256"))
            or type(cache.get("size_bytes")) is not int
            or cache["size_bytes"] < 0
        ):
            raise ManifestValidationError(
                "cache_identity for an existing file must include sha256 and non-negative integer size_bytes"
            )

    if "result_file" in manifest and manifest["result_file"] is not None:
        rf = manifest["result_file"]
        if not _is_non_empty_str(rf) or Path(rf).name != rf or "/" in rf or "\\" in rf:
            raise ManifestValidationError(f"result_file must be a plain basename, got {rf!r}")
    if result_path is not None:
        if not result_path.exists() or not result_path.is_file():
            raise ManifestValidationError(f"Orphaned manifest; result file missing: {result_path}")
        if manifest.get("result_file") != result_path.name:
            raise ManifestValidationError(
                f"result_file mismatch: manifest names {manifest.get('result_file')!r}, got {result_path.name!r}"
            )
        expected_sha = manifest.get("result_sha256")
        if not _is_non_empty_str(expected_sha):
            raise ManifestValidationError("Manifest is missing result_sha256")
        actual_sha = sha256_file(result_path)
        if actual_sha != expected_sha:
            raise ManifestValidationError(
                f"result_sha256 mismatch for {result_path.name}: expected {expected_sha!r}, got {actual_sha!r}"
            )


def validate_result_file(
    result_path: Path,
    *,
    manifest_path: Path | None = None,
    expected_kind: str | None = None,
    expected_job_id: str | None = None,
    expected_provenance: ProvenanceClass | None = None,
) -> dict[str, Any]:
    """Validate that a result file and its manifest exist, parse, and agree."""
    mpath = manifest_path if manifest_path is not None else manifest_path_for(result_path)
    if not result_path.exists() or not result_path.is_file():
        if mpath.exists():
            raise ManifestValidationError(f"Orphaned manifest with missing result file: {mpath}")
        raise ManifestValidationError(f"Missing result file: {result_path}")
    if not mpath.exists() or not mpath.is_file():
        raise ManifestValidationError(f"Orphaned result file missing manifest: {result_path}")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"Invalid manifest JSON at {mpath}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ManifestValidationError(f"Manifest at {mpath} must be a JSON object")
    validate_result_manifest(
        manifest,
        result_path=result_path,
        expected_kind=expected_kind,
        expected_job_id=expected_job_id,
        expected_provenance=expected_provenance,
    )
    return manifest


def validate_result_bundle(
    entries: Sequence[tuple[Path, Path | None]],
    *,
    expected_provenance: ProvenanceClass | None = None,
) -> list[dict[str, Any]]:
    """Validate every result/manifest pair and reject mixed provenance classes."""
    manifests = [
        validate_result_file(
            result_path,
            manifest_path=manifest_path,
            expected_provenance=expected_provenance,
        )
        for result_path, manifest_path in entries
    ]
    require_homogeneous_provenance(
        [m["provenance_class"] for m in manifests],
        context="result bundle",
    )
    return manifests
