"""Oracle team-size sweep, store, analysis, and estimator evaluation.

Key Requirements and Architecture Citations:
- FR-27: Ground-truth Minimum Viable Team Size (MVTS) established by running
  each benchmark task across team sizes k = 1..5.
- ADR-011: Evaluates complexity estimator as a cheap predictor of oracle_k,
  quantified through correlation (Pearson, Spearman) and regret (size, quality).
- FR-3: Data leakage prevention: only 'eval' split tasks are swept; calibration
  split tasks must be rejected with ValueError.
- NFR-3: Strict API spend control via spend_check() ceiling assertions prior to
  each tranche and run.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import statistics
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

if TYPE_CHECKING:
    from oasis.db.models import Database, TaskRecord
    from oasis.eval.runner import BenchmarkRunner
    from oasis.rbe.budget import Budget

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Oracle tolerance (absolute) is distinct from H1's relative 5% quality criterion (ADR-011).
ORACLE_TOLERANCE: Final[float] = 0.03
H1_RELATIVE_QUALITY_THRESHOLD: Final[float] = 0.95

# ============================================================================
# 1. Configuration (FR-27, ADR-011, FR-3, NFR-3)
# ============================================================================


class OracleSweepConfig(BaseModel):
    """Validated configuration for oracle team-size sweep.

    Enforces SQLite DB schema constraints (k BETWEEN 1 AND 5, docs/DATABASE.md).
    No hard-coded values in execution code.
    """

    model_config = ConfigDict(frozen=True)

    k_values: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5])
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 3])
    tolerance: float = Field(default=ORACLE_TOLERANCE, ge=0.0)
    tranche_size: int = Field(default=10, gt=0)
    concurrency: int = Field(default=4, gt=0)
    max_retries: int = Field(default=2, ge=0)

    @field_validator("k_values", mode="before")
    @classmethod
    def validate_k_values(cls, v: object) -> list[int]:
        if not isinstance(v, list):
            # Pydantic v2 wraps ValueError (not TypeError) into ValidationError.
            raise ValueError(f"k_values must be a list of integers, got {type(v).__name__}")  # noqa: TRY004
        if not v:
            raise ValueError("k_values must not be empty")
        if len(set(v)) != len(v):
            raise ValueError("k_values must not contain duplicates")
        for k in v:
            if type(k) is not int or not (1 <= k <= 5):
                raise ValueError(
                    f"k must be between 1 and 5 per database schema constraint, got {k}"
                )
        return sorted(v)

    @field_validator("seeds", mode="before")
    @classmethod
    def validate_seeds(cls, v: object) -> list[int]:
        if not isinstance(v, list):
            # Pydantic v2 wraps ValueError (not TypeError) into ValidationError.
            raise ValueError(f"seeds must be a list of integers, got {type(v).__name__}")  # noqa: TRY004
        if not v:
            raise ValueError("seeds must not be empty")
        if len(set(v)) != len(v):
            raise ValueError("seeds must not contain duplicates")
        for s in v:
            if type(s) is not int or s <= 0:
                raise ValueError(f"seeds must be positive integers, got {s}")
        return sorted(v)

    @field_validator("tolerance", mode="before")
    @classmethod
    def validate_tolerance(cls, v: object) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0.0:
            raise ValueError(f"tolerance must be a finite non-negative number, got {v!r}")
        return float(v)


def load_oracle_sweep_config(path: str | Path | None = None) -> OracleSweepConfig:
    """Load and validate OracleSweepConfig from a YAML file or defaults."""
    target_path = Path(path) if path is not None else Path("config/oracle_sweep.yaml")
    if not target_path.exists():
        if path is not None:
            raise FileNotFoundError(f"Oracle sweep config not found at: {target_path}")
        return OracleSweepConfig()

    with open(target_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return OracleSweepConfig.model_validate(data)


# ============================================================================
# 2. Types matching SQLite Schema (docs/DATABASE.md)
# ============================================================================


@dataclass(frozen=True)
class TaskRef:
    """Reference to a task identifying its id and partition split."""

    task_id: str
    split: str


@dataclass(frozen=True)
class RunResult:
    """Execution metrics for an oracle sweep run matching the oracle_sweep table."""

    quality: float
    cost_usd: float
    tokens: int
    wall_ms: int
    config_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.quality, bool) or not math.isfinite(self.quality):
            raise ValueError(f"quality must be a finite number, got {self.quality!r}")
        if isinstance(self.cost_usd, bool) or not math.isfinite(self.cost_usd) or self.cost_usd < 0.0:
            raise ValueError(f"cost_usd must be a finite non-negative number, got {self.cost_usd!r}")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError(f"tokens must be a non-negative integer, got {self.tokens!r}")
        if type(self.wall_ms) is not int or self.wall_ms < 0:
            raise ValueError(f"wall_ms must be a non-negative integer, got {self.wall_ms!r}")
        if self.config_id is not None and (not isinstance(self.config_id, str) or not self.config_id.strip()):
            raise ValueError("config_id must be a non-blank string or None")


@dataclass(frozen=True)
class OracleResult:
    """Derived ground-truth result for a task across swept team sizes (ADR-011)."""

    oracle_k: int
    best_median: float
    medians: dict[int, float]


# ============================================================================
# 3. Pure Calculation: compute_oracle_k (ADR-011, docs/DATABASE.md)
# ============================================================================


def compute_oracle_k(
    results_by_k: dict[int, list[float]],
    tolerance: float,
    expected_seeds: int | None = None,
    k_values: list[int] | None = None,
) -> OracleResult | None:
    """Compute ground-truth oracle_k for a task over multi-seed sweep results.

    oracle_k is defined in docs/DATABASE.md (Derived quantities) and ADR-011:
    The smallest team size k whose median quality lies within tolerance
    of the best observed median quality across all evaluated k.

    Inclusive boundary comparison with 1e-9 epsilon prevents floating-point noise
    from flipping decision boundaries.

    Returns None if any configured k has fewer results than configured seeds,
    reporting the task as incomplete.
    """
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance!r}")
    if expected_seeds is not None and (type(expected_seeds) is not int or expected_seeds < 1):
        raise ValueError(f"expected_seeds must be a positive integer, got {expected_seeds!r}")
    if not results_by_k:
        return None

    # Check exact completeness against expected k_values if provided
    if k_values is not None:
        expected_k_set = set(k_values)
        if set(results_by_k) - expected_k_set:
            extra_k = sorted(set(results_by_k) - expected_k_set)
            raise ValueError(f"Unexpected k values in oracle sweep: {extra_k}")
        if not expected_k_set <= set(results_by_k):
            return None

    # Determine required seed count per team size k (reject extra seeds so medians cannot shift)
    if expected_seeds is not None:
        required_count = expected_seeds
        for k, qualities in results_by_k.items():
            if len(qualities) > required_count:
                raise ValueError(
                    f"Unexpected extra seeds for k={k}: got {len(qualities)}, expected {required_count}"
                )
            if len(qualities) < required_count:
                return None
    else:
        first_len = len(next(iter(results_by_k.values())))
        if first_len == 0:
            return None
        for qualities in results_by_k.values():
            if len(qualities) != first_len or len(qualities) == 0:
                return None

    for qualities in results_by_k.values():
        for q in qualities:
            if isinstance(q, bool) or not math.isfinite(q):
                raise ValueError(f"quality must be a finite number, got {q!r}")

    # Compute median quality per k over seeds
    medians: dict[int, float] = {
        k: float(statistics.median(qualities))
        for k, qualities in sorted(results_by_k.items())
    }

    best_median = max(medians.values())
    epsilon = 1e-9
    threshold = best_median - tolerance - epsilon

    # Smallest k whose median quality is within tolerance of best median
    for k in sorted(medians.keys()):
        if medians[k] >= threshold:
            return OracleResult(
                oracle_k=k,
                best_median=best_median,
                medians=medians,
            )

    # Fallback to smallest k with best median
    min_k = min(medians.keys())
    return OracleResult(oracle_k=min_k, best_median=best_median, medians=medians)


# ============================================================================
# 4. Storage Protocols & Implementations (InMemoryStore, JsonlStore)
# ============================================================================


class SweepStore(Protocol):
    """Protocol for persisting and loading oracle sweep run results."""

    def existing_keys(self) -> set[tuple[str, int, int]]:
        """Return set of (task_id, k, seed) keys already stored."""
        ...

    def save(self, task_id: str, k: int, seed: int, result: RunResult) -> None:
        """Save a single run result."""
        ...

    def load_all(self) -> dict[tuple[str, int, int], RunResult]:
        """Load all saved run results."""
        ...


class InMemoryStore:
    """In-memory implementation of SweepStore for unit testing."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, int, int], RunResult] = {}

    def existing_keys(self) -> set[tuple[str, int, int]]:
        return set(self._store.keys())

    def save(self, task_id: str, k: int, seed: int, result: RunResult) -> None:
        key = (task_id, k, seed)
        existing = self._store.get(key)
        if existing is not None and existing.config_id != result.config_id:
            raise ValueError(
                f"Mixed configurations for {key}: {existing.config_id!r} vs {result.config_id!r}"
            )
        self._store[key] = result

    def load_all(self) -> dict[tuple[str, int, int], RunResult]:
        return dict(self._store)


class JsonlStore:
    """Append-only JSONL implementation of SweepStore.

    Uses LF newlines, one row per line. Skips truncated lines during reading
    to ensure crash recovery resilience.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        job_id: str | None = None,
        mode: str = "live",
        provenance_class: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.job_id = job_id
        self.mode = mode
        self.provenance_class = provenance_class
        self._config_id: str | None = None

    def write_manifest(
        self,
        *,
        job_id: str | None = None,
        mode: str | None = None,
        provenance_class: str | None = None,
        config_id: str | None = None,
    ) -> Path:
        from oasis.eval.manifest import (
            build_result_manifest,
            cache_identity,
            classify_provenance,
            write_result_manifest,
        )

        resolved_mode = mode if mode is not None else self.mode
        resolved_prov = (
            provenance_class
            if provenance_class is not None
            else (self.provenance_class or classify_provenance(resolved_mode))
        )
        rows = self.load_all()
        task_ids = sorted({tid for tid, _, _ in rows})
        seeds = sorted({seed for _, _, seed in rows})
        manifest = build_result_manifest(
            result_kind="oracle_sweep",
            job_id=job_id or self.job_id or self.path.stem,
            mode=resolved_mode,
            provenance_class=resolved_prov,  # type: ignore[arg-type]
            input_ids=task_ids,
            seeds=seeds,
            attempt_ids=sorted(f"{tid}:k{k}:s{seed}" for tid, k, seed in rows),
            cache_info=cache_identity(self.path, role="oracle_store"),
            extra={"oracle_config_id": config_id, "record_count": len(rows)},
            strict=False,
        )
        return write_result_manifest(self.path, manifest)

    def existing_keys(self) -> set[tuple[str, int, int]]:
        return set(self.load_all().keys())

    def save(self, task_id: str, k: int, seed: int, result: RunResult) -> None:
        if self.provenance_class is not None:
            from oasis.eval.manifest import manifest_path_for, validate_result_file

            expected_job = self.job_id or self.path.stem
            if manifest_path_for(self.path).exists():
                existing_manifest = validate_result_file(
                    self.path,
                    expected_kind="oracle_sweep",
                    expected_job_id=expected_job,
                    expected_provenance=self.provenance_class,  # type: ignore[arg-type]
                )
                prior_cid = existing_manifest.get("oracle_config_id")
                if self._config_id is None:
                    self._config_id = prior_cid
                if prior_cid != result.config_id:
                    raise ValueError(
                        f"Mixed configurations in manifested JsonlStore: {prior_cid!r} vs {result.config_id!r}"
                    )
            if self._config_id is None:
                self._config_id = result.config_id
            elif self._config_id != result.config_id:
                raise ValueError(
                    f"Mixed configurations in manifested JsonlStore: {self._config_id!r} vs {result.config_id!r}"
                )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "task_id": task_id,
            "k": k,
            "seed": seed,
            "quality": result.quality,
            "cost_usd": result.cost_usd,
            "tokens": result.tokens,
            "wall_ms": result.wall_ms,
        }
        if result.config_id is not None:
            payload["config_id"] = result.config_id
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(payload) + "\n")
        if self.provenance_class is not None:
            self.write_manifest(config_id=result.config_id)

    def load_all(self) -> dict[tuple[str, int, int], RunResult]:
        if not self.path.exists():
            return {}

        results: dict[tuple[str, int, int], RunResult] = {}
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    data = json.loads(line_str)
                except json.JSONDecodeError:
                    # Skip truncated partial append lines for crash recovery.
                    continue
                if not isinstance(data, dict):
                    raise TypeError(f"Expected JSON object in oracle sweep store, got {type(data).__name__}")
                task_id = data["task_id"]
                if not isinstance(task_id, str) or not task_id:
                    raise TypeError(f"task_id must be a non-empty string, got {task_id!r}")
                k = data["k"]
                seed = data["seed"]
                if type(k) is not int:
                    raise TypeError(f"k must be an integer, got {k!r}")
                if type(seed) is not int:
                    raise TypeError(f"seed must be an integer, got {seed!r}")
                raw_quality = data["quality"]
                if isinstance(raw_quality, bool) or not isinstance(raw_quality, (int, float)):
                    raise TypeError(f"quality must be a finite number, got {raw_quality!r}")
                raw_cost = data["cost_usd"]
                if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
                    raise TypeError(f"cost_usd must be a finite non-negative number, got {raw_cost!r}")
                raw_tokens = data["tokens"]
                if type(raw_tokens) is not int:
                    raise TypeError(f"tokens must be a non-negative integer, got {raw_tokens!r}")
                raw_wall_ms = data["wall_ms"]
                if type(raw_wall_ms) is not int:
                    raise TypeError(f"wall_ms must be a non-negative integer, got {raw_wall_ms!r}")
                res = RunResult(
                    quality=float(raw_quality),
                    cost_usd=float(raw_cost),
                    tokens=raw_tokens,
                    wall_ms=raw_wall_ms,
                    config_id=data.get("config_id"),
                )
                key = (task_id, k, seed)
                existing = results.get(key)
                if existing is not None and existing.config_id != res.config_id:
                    raise ValueError(
                        f"Mixed configurations for {key}: {existing.config_id!r} vs {res.config_id!r}"
                    )
                results[key] = res

        return results


# ============================================================================
# 5. Sweep Runner: run_sweep (FR-27, FR-3, NFR-3)
# ============================================================================


class NonRetryableSweepError(RuntimeError):
    """Raised when retrying a cell cannot succeed (e.g. infeasible fixed team size)."""


@dataclass
class FailedRun:
    """Representation of an unrecoverable run that exceeded max_retries."""

    task_id: str
    k: int
    seed: int
    error: str = ""

    def __eq__(self, other: object) -> bool:
        if isinstance(other, tuple):
            if len(other) == 3:
                return (self.task_id, self.k, self.seed) == other
            if len(other) == 4:
                return (self.task_id, self.k, self.seed, self.error) == other
        if isinstance(other, FailedRun):
            return (self.task_id, self.k, self.seed, self.error) == (
                other.task_id,
                other.k,
                other.seed,
                other.error,
            )
        return False


@dataclass
class SweepReport:
    """Comprehensive summary report returned by run_sweep."""

    attempted: int = 0
    skipped_existing: int = 0
    completed: int = 0
    retried: int = 0
    failed: list[FailedRun] = field(default_factory=list)
    stopped_reason: str | None = None
    cumulative_cost_usd: float = 0.0


async def run_sweep(
    tasks: Iterable[TaskRef],
    run_fn: Callable[[str, int, int], Awaitable[RunResult]],
    store: SweepStore,
    config: OracleSweepConfig,
    spend_check: Callable[[], bool],
    on_tranche: Callable[[SweepReport], None] | None = None,
) -> SweepReport:
    """Execute the oracle sweep across tasks, team sizes k, and seeds.

    Guarantees:
    - FR-3: Rejects any task whose split != 'eval' with ValueError.
    - Determinism: Iterates tasks in sorted task_id order, then k, then seed.
    - Idempotency & Resumability: Skips keys present in store.existing_keys().
    - Bounded concurrency: asyncio.Semaphore(config.concurrency).
    - NFR-3 Spend safety: Calls spend_check() before each tranche and before each
      run starts. If True, stops cleanly without saving partial results.
    - Retries: Retries failed runs up to config.max_retries. Unrecoverable failures
      are appended to report.failed and never stored in SweepStore.
    - Tranche callbacks: Calls on_tranche(report) after each tranche.
    """
    # Enforce FR-3: Refuse any calibration task
    task_list = list(tasks)
    for t in task_list:
        if t.split != "eval":
            raise ValueError(
                f"Task '{t.task_id}' has split '{t.split}'. Oracle sweep only permits 'eval' split tasks (FR-3)."
            )

    # Sort tasks, k values, and seeds for execution determinism
    sorted_tasks = sorted(task_list, key=lambda x: x.task_id)
    sorted_k = sorted(config.k_values)
    sorted_seeds = sorted(config.seeds)

    existing = store.existing_keys()
    to_run: list[tuple[str, int, int]] = []
    skipped_existing = 0

    for task in sorted_tasks:
        for k in sorted_k:
            for seed in sorted_seeds:
                key = (task.task_id, k, seed)
                if key in existing:
                    skipped_existing += 1
                else:
                    to_run.append(key)

    report = SweepReport(
        attempted=0,
        skipped_existing=skipped_existing,
        completed=0,
        retried=0,
        failed=[],
        stopped_reason=None,
        cumulative_cost_usd=0.0,
    )

    if not to_run:
        return report

    semaphore = asyncio.Semaphore(config.concurrency)
    lock = asyncio.Lock()
    stopped = False

    async def execute_single_run(task_id: str, k: int, seed: int) -> None:
        nonlocal stopped
        if stopped:
            return

        async with semaphore:
            if stopped:
                return

            # Check spend ceiling immediately before run begins
            if spend_check():
                async with lock:
                    stopped = True
                    report.stopped_reason = "spend_ceiling_reached"
                return

            async with lock:
                report.attempted += 1

            success = False
            last_error = ""
            attempt = 0

            while attempt <= config.max_retries:
                try:
                    result = await run_fn(task_id, k, seed)
                    # Successful run: persist to store
                    store.save(task_id, k, seed, result)
                    async with lock:
                        report.completed += 1
                        report.cumulative_cost_usd += result.cost_usd
                    success = True
                    break
                except NonRetryableSweepError as exc:
                    last_error = str(exc)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = str(exc)
                    if attempt < config.max_retries:
                        async with lock:
                            report.retried += 1
                        attempt += 1
                    else:
                        break

            if not success:
                async with lock:
                    report.failed.append(
                        FailedRun(task_id=task_id, k=k, seed=seed, error=last_error)
                    )

    # Process in tranches of config.tranche_size
    tranche_size = config.tranche_size
    for i in range(0, len(to_run), tranche_size):
        # Check spend ceiling before starting new tranche
        if spend_check():
            report.stopped_reason = "spend_ceiling_reached"
            break

        tranche = to_run[i : i + tranche_size]
        await asyncio.gather(
            *(execute_single_run(tid, k_val, s_val) for tid, k_val, s_val in tranche)
        )

        if on_tranche is not None:
            on_tranche(report)

        if stopped:
            break

    return report


# ============================================================================
# 6. Summary: summarise (ADR-011)
# ============================================================================


class SummaryResult(dict[str, OracleResult]):
    """Mapping of complete task_id to OracleResult, with incomplete tasks listed separately.

    Inherits from dict[str, OracleResult] for direct dictionary access and
    compatibility with evaluate_estimator.
    """

    def __init__(
        self, complete: dict[str, OracleResult], incomplete: list[str]
    ) -> None:
        super().__init__(complete)
        self.complete = complete
        self.incomplete = sorted(incomplete)


def summarise(
    store: SweepStore,
    tasks: Iterable[TaskRef],
    config: OracleSweepConfig,
) -> SummaryResult:
    """Summarise store contents into OracleResult per task.

    Fails closed on wrong or extra seeds, unexpected k values, or mixed
    configurations. Tasks missing configured seeds or k values are listed
    separately in result.incomplete.
    """
    task_list = list(tasks)
    seen_task_ids: set[str] = set()
    for task in task_list:
        if task.task_id in seen_task_ids:
            raise ValueError(f"Duplicate task_id {task.task_id!r} in tasks")
        seen_task_ids.add(task.task_id)
    task_ids = seen_task_ids
    expected_ks = set(config.k_values)
    expected_seeds = set(config.seeds)
    all_runs = store.load_all()
    grouped: dict[str, dict[int, dict[int, float]]] = {}
    config_ids: set[str | None] = set()

    for (task_id, k, seed), result in all_runs.items():
        if task_id not in task_ids:
            continue
        config_ids.add(result.config_id)
        if k not in expected_ks:
            raise ValueError(
                f"Unexpected team size k={k} for task {task_id!r}; expected {config.k_values}"
            )
        if seed not in expected_seeds:
            raise ValueError(
                f"Unexpected seed {seed} for task {task_id!r}, k={k}; expected {config.seeds}"
            )
        grouped.setdefault(task_id, {}).setdefault(k, {})[seed] = result.quality

    if len(config_ids) > 1:
        raise ValueError(f"Mixed configurations in oracle sweep store: {sorted(map(repr, config_ids))}")

    complete_map: dict[str, OracleResult] = {}
    incomplete_list: list[str] = []

    for task in task_list:
        by_k = grouped.get(task.task_id, {})
        task_data = {
            k: [by_seed[s] for s in config.seeds if s in by_seed]
            for k, by_seed in sorted(by_k.items())
        }
        res = compute_oracle_k(
            results_by_k=task_data,
            tolerance=config.tolerance,
            expected_seeds=len(config.seeds),
            k_values=config.k_values,
        )
        if res is None:
            incomplete_list.append(task.task_id)
        else:
            complete_map[task.task_id] = res

    return SummaryResult(complete=complete_map, incomplete=incomplete_list)


# ============================================================================
# 7. Estimator Evaluation & Regret Metrics (ADR-011)
# ============================================================================


def pearson_correlation(x: list[float], y: list[float]) -> float | None:
    """Compute Pearson correlation coefficient in pure Python.

    Returns None (never NaN or an exception) if either series is constant,
    has variance < 1e-12, or has fewer than 3 points.
    """
    n = len(x)
    if n != len(y) or n < 3:
        return None

    mean_x = sum(x) / n
    mean_y = sum(y) / n

    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    var_x = sum((xi - mean_x) ** 2 for xi in x)
    var_y = sum((yi - mean_y) ** 2 for yi in y)

    if var_x < 1e-12 or var_y < 1e-12:
        return None

    denom = math.sqrt(var_x * var_y)
    if denom < 1e-12:
        return None

    val = cov / denom
    if math.isnan(val):
        return None
    return float(val)


def _rank_data(values: list[float]) -> list[float]:
    """Compute 1-indexed fractional (average) ranks for ties."""
    n = len(values)
    if n == 0:
        return []

    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0

    while i < n:
        j = i
        while j < n - 1 and math.isclose(
            values[indexed[j + 1]], values[indexed[i]], rel_tol=1e-9, abs_tol=1e-12
        ):
            j += 1
        # Average rank for identical values from rank i+1 to j+1
        avg_rank = (i + j + 2) / 2.0
        for idx in range(i, j + 1):
            ranks[indexed[idx]] = avg_rank
        i = j + 1

    return ranks


def spearman_correlation(x: list[float], y: list[float]) -> float | None:
    """Compute Spearman rank correlation using average ranks for ties.

    Returns None if either series is constant or has fewer than 3 points.
    """
    n = len(x)
    if n != len(y) or n < 3:
        return None

    ranks_x = _rank_data(x)
    ranks_y = _rank_data(y)

    return pearson_correlation(ranks_x, ranks_y)


@dataclass(frozen=True)
class EstimatorReport:
    """Evaluation report comparing predicted MVTS against oracle ground truth (ADR-011).

    Empty joins and missing medians remain None rather than defaulting to 0.0.
    Signed bias (mean_signed_bias / mean_size_regret) and absolute size error
    (mean_abs_size_error) are reported separately so opposite errors cannot cancel
    into an apparent perfect prediction.
    """

    pearson: float | None
    spearman: float | None
    mean_size_regret: float | None
    mean_quality_regret: float | None
    exact_match_rate: float | None
    clamped_count: int
    task_count: int
    mean_abs_size_error: float | None = None
    raw_mean_signed_bias: float | None = None
    raw_mean_abs_size_error: float | None = None
    clamped_low_count: int = 0
    clamped_high_count: int = 0
    out_of_range_predictions: dict[str, int] = field(default_factory=dict)
    missing_median_tasks: tuple[str, ...] = ()
    oracle_tolerance: float | None = ORACLE_TOLERANCE

    @property
    def mean_signed_bias(self) -> float | None:
        return self.mean_size_regret

    @property
    def pearson_correlation(self) -> float | None:
        return self.pearson

    @property
    def spearman_correlation(self) -> float | None:
        return self.spearman


def evaluate_estimator(
    predicted_mvts: dict[str, int],
    oracle: dict[str, OracleResult],
    medians: dict[str, dict[int, float]] | None = None,
    max_k: int | None = None,
    *,
    min_k: int = 1,
    oracle_tolerance: float = ORACLE_TOLERANCE,
) -> EstimatorReport:
    """Evaluate team-size estimator predictions against oracle ground truth.

    Predictions outside [min_k, max_k] (default 1..5) are clamped for quality
    regret lookup and explicitly reported in out_of_range_predictions,
    clamped_low_count and clamped_high_count. Empty joins and missing medians
    stay None (never 0.0).
    """
    if type(min_k) is not int or min_k < 1:
        raise ValueError(f"min_k must be a positive integer, got {min_k!r}")
    if isinstance(oracle_tolerance, bool) or not math.isfinite(oracle_tolerance) or oracle_tolerance < 0.0:
        raise ValueError(f"oracle_tolerance must be finite and non-negative, got {oracle_tolerance!r}")

    eval_tasks = sorted(set(predicted_mvts.keys()) & set(oracle.keys()))
    if not eval_tasks:
        return EstimatorReport(
            pearson=None,
            spearman=None,
            mean_size_regret=None,
            mean_quality_regret=None,
            exact_match_rate=None,
            clamped_count=0,
            task_count=0,
            mean_abs_size_error=None,
            raw_mean_signed_bias=None,
            raw_mean_abs_size_error=None,
            clamped_low_count=0,
            clamped_high_count=0,
            out_of_range_predictions={},
            missing_median_tasks=(),
            oracle_tolerance=oracle_tolerance,
        )

    if max_k is None:
        observed_ks = [k for res in oracle.values() for k in res.medians]
        max_k_val = max(observed_ks) if observed_ks else 5
    else:
        if type(max_k) is not int or max_k < min_k:
            raise ValueError(f"max_k must be an integer >= min_k ({min_k}), got {max_k!r}")
        max_k_val = max_k

    clamped_low = 0
    clamped_high = 0
    out_of_range: dict[str, int] = {}
    missing_medians: list[str] = []
    clamped_preds: list[float] = []
    oracle_ks: list[float] = []
    size_regrets: list[float] = []
    abs_size_errors: list[float] = []
    raw_size_regrets: list[float] = []
    raw_abs_size_errors: list[float] = []
    quality_regrets: list[float] = []
    exact_matches = 0

    for tid in eval_tasks:
        raw_pred = predicted_mvts[tid]
        if type(raw_pred) is not int:
            raise TypeError(f"Predicted team size for {tid!r} must be int, got {type(raw_pred).__name__}")
        if raw_pred < min_k:
            clamped_pred = min_k
            clamped_low += 1
            out_of_range[tid] = raw_pred
        elif raw_pred > max_k_val:
            clamped_pred = max_k_val
            clamped_high += 1
            out_of_range[tid] = raw_pred
        else:
            clamped_pred = raw_pred

        orc = oracle[tid]
        oracle_k = orc.oracle_k

        clamped_preds.append(float(clamped_pred))
        oracle_ks.append(float(oracle_k))

        delta = float(clamped_pred - oracle_k)
        raw_delta = float(raw_pred - oracle_k)
        size_regrets.append(delta)
        abs_size_errors.append(abs(delta))
        raw_size_regrets.append(raw_delta)
        raw_abs_size_errors.append(abs(raw_delta))

        median_at_pred: float | None = None
        source_medians = medians.get(tid) if medians is not None else orc.medians
        if source_medians is not None and clamped_pred in source_medians:
            median_at_pred = source_medians[clamped_pred]

        if median_at_pred is None:
            missing_medians.append(tid)
        elif isinstance(median_at_pred, bool) or not math.isfinite(median_at_pred):
            raise ValueError(f"Median quality for ({tid!r}, k={clamped_pred}) must be finite")
        else:
            quality_regrets.append(max(0.0, orc.best_median - median_at_pred))

        if raw_pred == oracle_k:
            exact_matches += 1

    n = len(eval_tasks)
    return EstimatorReport(
        pearson=pearson_correlation(clamped_preds, oracle_ks),
        spearman=spearman_correlation(clamped_preds, oracle_ks),
        mean_size_regret=sum(size_regrets) / n,
        mean_quality_regret=(sum(quality_regrets) / len(quality_regrets)) if quality_regrets else None,
        exact_match_rate=exact_matches / n,
        clamped_count=clamped_low + clamped_high,
        task_count=n,
        mean_abs_size_error=sum(abs_size_errors) / n,
        raw_mean_signed_bias=sum(raw_size_regrets) / n,
        raw_mean_abs_size_error=sum(raw_abs_size_errors) / n,
        clamped_low_count=clamped_low,
        clamped_high_count=clamped_high,
        out_of_range_predictions=out_of_range,
        missing_median_tasks=tuple(missing_medians),
        oracle_tolerance=oracle_tolerance,
    )


# ============================================================================
# 8. Real Runner Integration & Manifest-Aware SQLite Resume (Step 44)
# ============================================================================


def oracle_sweep_config_id(
    sweep_id: str,
    config: OracleSweepConfig,
    *,
    budget: Budget,
    framework: str,
    mode: str,
    provenance_class: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 identity over the full oracle sweep manifest."""
    from oasis.eval.final_scoring import POLICY
    from oasis.eval.manifest import capture_environment, classify_provenance
    from oasis.eval.study_design import DESIGN

    if not isinstance(sweep_id, str) or not sweep_id.strip():
        raise ValueError("sweep_id must be a non-empty string")
    env = capture_environment(strict=False)
    resolved_prov = provenance_class or classify_provenance(mode)
    payload: dict[str, Any] = {
        "sweep_id": sweep_id,
        "k_values": config.k_values,
        "seeds": config.seeds,
        "tolerance": config.tolerance,
        "framework": framework,
        "mode": mode,
        "provenance_class": resolved_prov,
        "git_commit": env["git_commit"],
        "git_dirty": env["git_dirty"],
        "git_status_sha256": env["git_status_sha256"],
        "budget": budget.model_dump(),
        "design_version": DESIGN.version,
        "score_policy": POLICY,
        "turns_per_slot": DESIGN.turns_per_slot,
        "configured_models": env["model_identifiers"]["configured"],
        "config_sha256": env["config_sha256"],
        "scorer_versions": env["scorer_versions"],
        "config_hash": env["config_hash"],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SQLiteSweepStore:
    """Manifest-verified SQLite SweepStore backed by run + oracle_sweep tables.

    Validates every persisted attempt under ``job_id = sweep_id`` so old,
    mixed, non-oracle, orphan, or currently active runs fail closed on resume
    without deleting rejected or failed attempts.
    """

    def __init__(
        self,
        db: Database,
        sweep_id: str,
        config_id: str,
        config: OracleSweepConfig,
        *,
        framework: str,
        mode: str,
        provenance_class: str | None = None,
    ) -> None:
        from oasis.eval.manifest import classify_provenance

        if not isinstance(sweep_id, str) or not sweep_id.strip():
            raise ValueError("sweep_id must be a non-empty string")
        if not isinstance(config_id, str) or not config_id.strip():
            raise ValueError("config_id must be a non-empty string")
        self.db = db
        self.sweep_id = sweep_id
        self.config_id = config_id
        self.config = config
        self.framework = framework
        self.mode = mode
        self.provenance_class = provenance_class or classify_provenance(mode)

    def _validate_and_index(
        self, *, allow_active: bool = False,
    ) -> tuple[dict[tuple[str, int, int], RunResult], dict[tuple[str, int, int], str]]:
        from oasis.eval.manifest import manifest_provenance
        from oasis.eval.study_design import DESIGN

        expected_ks = set(self.config.k_values)
        expected_seeds = set(self.config.seeds)
        expected_mechanisms = {
            "sizing": False,
            "adaptation": False,
            "monitoring": False,
            "replacement": False,
        }
        runs = self.db.list_runs(job_id=self.sweep_id)
        runs_by_id = {}
        latest_attempt: dict[tuple[str, int, int], str] = {}

        # Sort chronologically so latest_attempt points to the newest finished run per cell.
        for run in sorted(runs, key=lambda r: (r.started_at or "", r.run_id)):
            if run.arm != "oracle":
                raise ValueError(
                    f"Oracle sweep manifest mismatch: job {self.sweep_id!r} contains "
                    f"non-oracle run {run.run_id!r} (arm={run.arm!r})"
                )
            manifest = run.manifest
            if manifest.get("oracle_config_id") != self.config_id:
                raise ValueError(
                    f"Oracle sweep manifest mismatch for run {run.run_id!r}: "
                    f"expected {self.config_id!r}, got {manifest.get('oracle_config_id')!r}"
                )
            run_prov = manifest_provenance(manifest)
            if run_prov != self.provenance_class:
                raise ValueError(
                    f"Oracle sweep manifest mismatch for run {run.run_id!r}: "
                    f"provenance_class {run_prov!r} != {self.provenance_class!r}"
                )
            if (
                manifest.get("mechanisms") != expected_mechanisms
                or manifest.get("use_memory") is not False
                or manifest.get("estimator") != "heuristic"
                or manifest.get("turns_per_slot") != DESIGN.turns_per_slot
            ):
                raise ValueError(
                    f"Oracle sweep manifest mismatch for run {run.run_id!r}: "
                    "non-oracle mechanism, memory, estimator, or turn schedule"
                )
            if run.framework != self.framework or run.mode != self.mode:
                raise ValueError(
                    f"Oracle sweep manifest mismatch for run {run.run_id!r}: "
                    f"framework/mode {run.framework!r}/{run.mode!r} != {self.framework!r}/{self.mode!r}"
                )
            if run.oracle_k not in expected_ks or run.seed not in expected_seeds:
                raise ValueError(
                    f"Oracle sweep manifest mismatch for run {run.run_id!r}: "
                    f"(k={run.oracle_k!r}, seed={run.seed!r}) outside configured grid"
                )
            if run.status in ("queued", "running"):
                if not allow_active:
                    raise ValueError(
                        f"Oracle sweep {self.sweep_id!r} has active attempt {run.run_id!r} ({run.status})"
                    )
                continue
            runs_by_id[run.run_id] = run
            latest_attempt[(run.task_id, run.oracle_k, run.seed)] = run.run_id

        results: dict[tuple[str, int, int], RunResult] = {}
        for row in self.db.get_oracle_sweep(self.sweep_id):
            if row.run_id is None:
                raise ValueError(
                    f"Oracle sweep {self.sweep_id!r} contains unlinked legacy row "
                    f"({row.task_id!r}, k={row.k}, seed={row.seed})"
                )
            linked = runs_by_id.get(row.run_id)
            if linked is None:
                raise ValueError(
                    f"Oracle sweep {self.sweep_id!r} contains orphan row for run {row.run_id!r}"
                )
            if (row.task_id, row.k, row.seed) != (linked.task_id, linked.oracle_k, linked.seed):
                raise ValueError(
                    f"Oracle sweep row identity mismatch for run {row.run_id!r}"
                )
            if linked.status != "completed" or linked.quality_composite is None:
                raise ValueError(
                    f"Oracle sweep row for run {row.run_id!r} is not backed by a completed scored run"
                )
            if not math.isclose(float(row.quality), float(linked.quality_composite), abs_tol=1e-12):
                raise ValueError(
                    f"Oracle sweep quality mismatch for run {row.run_id!r}: "
                    f"{row.quality!r} != {linked.quality_composite!r}"
                )
            if row.tokens is None or row.wall_ms is None:
                raise ValueError(
                    f"Oracle sweep row for run {row.run_id!r} is missing tokens or wall_ms"
                )
            key = (row.task_id, row.k, row.seed)
            if key in results:
                raise ValueError(
                    f"Duplicate completed oracle sweep cell {key} in sweep {self.sweep_id!r}"
                )
            results[key] = RunResult(
                quality=float(row.quality),
                cost_usd=float(row.cost_usd),
                tokens=row.tokens,
                wall_ms=row.wall_ms,
                config_id=self.config_id,
            )

        return results, latest_attempt

    def existing_keys(self) -> set[tuple[str, int, int]]:
        return set(self.load_all().keys())

    def latest_attempts(self) -> dict[tuple[str, int, int], str]:
        _, attempts = self._validate_and_index()
        return attempts

    def save(self, task_id: str, k: int, seed: int, result: RunResult) -> None:
        if result.config_id != self.config_id:
            raise ValueError(
                f"Mixed configurations for ({task_id!r}, {k}, {seed}): "
                f"{self.config_id!r} vs {result.config_id!r}"
            )
        # Sibling workers may be running concurrently in run_oracle_sweep().
        results, _ = self._validate_and_index(allow_active=True)
        if (task_id, k, seed) not in results:
            raise RuntimeError(
                f"Missing persisted oracle_sweep row for ({task_id!r}, k={k}, seed={seed})"
            )

    def load_all(self) -> dict[tuple[str, int, int], RunResult]:
        results, _ = self._validate_and_index()
        return results


@dataclass(frozen=True)
class OracleSweepOutcome:
    """Result bundle returned by run_oracle_sweep."""

    sweep_id: str
    config_id: str
    report: SweepReport
    store: SQLiteSweepStore
    summary: SummaryResult
    infeasible: tuple[tuple[str, int, int, str], ...] = ()


async def run_oracle_sweep(
    runner: BenchmarkRunner,
    tasks: Sequence[TaskRecord],
    config: OracleSweepConfig | None = None,
    *,
    sweep_id: str,
    budget: Budget | None = None,
    framework: str = "langgraph",
    on_tranche: Callable[[SweepReport], None] | None = None,
) -> OracleSweepOutcome:
    """Execute or safely resume the fixed-size oracle sweep through BenchmarkRunner."""
    import ulid

    from oasis.bench.population import evaluation_tasks
    from oasis.db.models import OracleSweepRecord
    from oasis.eval.runner import load_budget_profile
    from oasis.eval.study_design import validate_framework
    from oasis.gateway.live import LiveSettings

    cfg = config or load_oracle_sweep_config()
    if framework not in ("langgraph", "autogen"):
        raise NotImplementedError(f"The oracle arm requires LangGraph or AutoGen, got {framework!r}")
    validate_framework("oracle", framework)
    if runner.mode == "live" and runner.fake_llm is None:
        LiveSettings.load()
    task_list = list(tasks)
    if not task_list:
        raise ValueError("Oracle sweep requires at least one task")
    if len({task.task_id for task in task_list}) != len(task_list):
        raise ValueError("Oracle sweep tasks must have unique task IDs")
    for task in task_list:
        if task.split != "eval":
            raise ValueError(
                f"Task '{task.task_id}' has split '{task.split}'. "
                "Oracle sweep only permits 'eval' split tasks (FR-3)."
            )
    from oasis.eval.manifest import classify_provenance

    approved_tasks = evaluation_tasks(runner.db, task_list)
    by_id = {task.task_id: task for task in approved_tasks}
    run_budget = budget or load_budget_profile("moderate")
    provenance_class = classify_provenance(runner.mode, using_fake_llm=runner.fake_llm is not None)
    config_id = oracle_sweep_config_id(
        sweep_id, cfg, budget=run_budget, framework=framework, mode=runner.mode,
        provenance_class=provenance_class,
    )
    store = SQLiteSweepStore(
        runner.db, sweep_id, config_id, cfg, framework=framework, mode=runner.mode,
        provenance_class=provenance_class,
    )
    # Fail closed before dispatching any work if prior runs belong to another manifest or are active.
    prior_attempts = store.latest_attempts()
    replay_session_id = str(ulid.ULID()) if runner.mode == "replay" else None
    infeasible_cells: list[tuple[str, int, int, str]] = []
    attempt_lock = asyncio.Lock()

    async def run_cell(task_id: str, k: int, seed: int) -> RunResult:
        cell_key = (task_id, k, seed)
        run_id = str(ulid.ULID())
        async with attempt_lock:
            retry_of = prior_attempts.get(cell_key)
        try:
            run = await runner.run_task(
                by_id[task_id],
                arm="oracle",
                seed=seed,
                budget=run_budget,
                framework=framework,
                job_id=sweep_id,
                run_id=run_id,
                retry_of_run_id=retry_of,
                replay_session_id=replay_session_id,
                study=True,
                oracle_k=k,
                oracle_config_id=config_id,
            )
        finally:
            recorded = runner.db.get_run(run_id)
            if recorded is not None and recorded.status not in ("queued", "running"):
                async with attempt_lock:
                    prior_attempts[cell_key] = run_id
        if run.status != "completed":
            detail = run.status_detail or run.status
            if run.status == "halted_budget" and detail.startswith("Team budget infeasible."):
                async with attempt_lock:
                    infeasible_cells.append((task_id, k, seed, detail))
                raise NonRetryableSweepError(
                    f"Oracle cell ({task_id}, k={k}, seed={seed}) infeasible: {detail}"
                )
            raise RuntimeError(
                f"Oracle cell ({task_id}, k={k}, seed={seed}) ended with {run.status}: {detail}"
            )
        if run.quality_composite is None:
            raise RuntimeError(
                f"Oracle cell ({task_id}, k={k}, seed={seed}) completed without final quality"
            )
        result = RunResult(
            quality=float(run.quality_composite),
            cost_usd=float(run.total_cost_usd),
            tokens=int(run.total_tokens),
            wall_ms=int(run.wall_ms or 0),
            config_id=config_id,
        )
        runner.db.insert_oracle_sweep(
            OracleSweepRecord(
                task_id=task_id,
                k=k,
                seed=seed,
                sweep_id=sweep_id,
                run_id=run.run_id,
                quality=result.quality,
                cost_usd=result.cost_usd,
                tokens=result.tokens,
                wall_ms=result.wall_ms,
            )
        )
        return result

    task_refs = [TaskRef(task_id=task.task_id, split=task.split) for task in approved_tasks]
    report = await run_sweep(
        tasks=task_refs,
        run_fn=run_cell,
        store=store,
        config=cfg,
        spend_check=lambda: runner.spend.snapshot().blocked,
        on_tranche=on_tranche,
    )
    summary = summarise(store, task_refs, cfg)
    return OracleSweepOutcome(
        sweep_id=sweep_id,
        config_id=config_id,
        report=report,
        store=store,
        summary=summary,
        infeasible=tuple(infeasible_cells),
    )
