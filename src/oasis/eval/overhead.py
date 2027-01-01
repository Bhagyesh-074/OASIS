"""50-repeat supervisory overhead and resource-use protocol (Step 51, NFR-1, H6, V30)."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

import ulid

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, TaskRecord
from oasis.db.sinks import SQLiteDecisionSink
from oasis.eval.manifest import (
    ManifestValidationError,
    build_result_manifest,
    manifest_provenance,
    require_homogeneous_provenance,
    write_json_atomic,
    write_result_manifest,
)
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import Gateway
from oasis.rbe.admission import AdmissionController
from oasis.rbe.budget import Budget, BudgetState
from oasis.rbe.reducer import TeamReducer
from oasis.replacement.config import load_replacement_config
from oasis.replacement.handoff import default_handoff_estimator
from oasis.replacement.selector import select_template
from oasis.replacement.templates import load_template_library
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.rolling_window import RollingWindow
from oasis.tce import estimate, load_complexity_config
from oasis.tce.roles import roles_for_size
from oasis.xai.decision_log import DecisionLog

NFR1_COMPUTE_LIMIT_MS: Final[float] = 500.0
H6_TOKEN_SHARE_LIMIT: Final[float] = 0.15
DEFAULT_REPEATS: Final[int] = 50
DEFAULT_TOLERANCE_MS: Final[float] = 50.0

Scenario = Literal["baseline", "worst_case_full"]


class _FastDeterministicEmbedder:
    """Offline zero-load embedder isolating per-task supervisory compute from startup weight load."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            row = [0.0] * 8
            for ch_i, ch in enumerate(text):
                row[ch_i % 8] += float((ord(ch) % 31) + 1)
            norm = math.sqrt(sum(v * v for v in row))
            if norm > 0.0:
                vectors.append([v / norm for v in row])
            else:
                vectors.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return vectors


@dataclass(frozen=True)
class OverheadSample:
    """Single measured repeat separating supervisory compute from waits and bookkeeping."""

    repeat: int
    scenario: Scenario
    supervisor_compute_ms: float
    raw_residual_ms: float
    productive_latency_ms: float
    judge_latency_ms: float
    bookkeeping_ms: float
    end_to_end_wall_ms: float
    cpu_time_ms: float
    peak_memory_bytes: int
    supervision_tokens: int
    total_tokens: int
    supervision_share: float | None

    def __post_init__(self) -> None:
        if type(self.repeat) is not int or self.repeat < 0:
            raise ValueError(f"repeat must be a non-negative integer, got {self.repeat!r}")
        for name in (
            "supervisor_compute_ms",
            "productive_latency_ms",
            "judge_latency_ms",
            "bookkeeping_ms",
            "end_to_end_wall_ms",
            "cpu_time_ms",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
        if isinstance(self.raw_residual_ms, bool) or not math.isfinite(self.raw_residual_ms):
            raise ValueError(f"raw_residual_ms must be finite, got {self.raw_residual_ms!r}")
        if type(self.peak_memory_bytes) is not int or self.peak_memory_bytes < 0:
            raise ValueError(f"peak_memory_bytes must be a non-negative int, got {self.peak_memory_bytes!r}")
        if type(self.supervision_tokens) is not int or self.supervision_tokens < 0:
            raise ValueError(f"supervision_tokens must be a non-negative int, got {self.supervision_tokens!r}")
        if type(self.total_tokens) is not int or self.total_tokens < 0:
            raise ValueError(f"total_tokens must be a non-negative int, got {self.total_tokens!r}")
        if self.supervision_tokens > self.total_tokens:
            raise ValueError("supervision_tokens cannot exceed total_tokens")
        if self.supervision_share is not None and (
            isinstance(self.supervision_share, bool)
            or not math.isfinite(self.supervision_share)
            or not 0.0 <= self.supervision_share <= 1.0
        ):
            raise ValueError(f"supervision_share must be in [0, 1] or None, got {self.supervision_share!r}")


def _total_ram_bytes() -> int | None:
    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        try:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except (OSError, AttributeError):
            return None
        return None
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return pages * page_size
        except (OSError, ValueError):
            return None
    return None


def host_profile() -> dict[str, Any]:
    """Capture host CPU, RAM, OS, and Python runtime metadata for NFR-1 reporting."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "total_ram_bytes": _total_ram_bytes(),
    }


def decompose_overhead(
    *,
    repeat: int,
    scenario: Scenario,
    accounting_log: Sequence[Mapping[str, Any]],
    end_to_end_wall_ms: float,
    bookkeeping_ms: float,
    cpu_time_ms: float,
    peak_memory_bytes: int,
) -> OverheadSample:
    """Separate supervisory compute from productive latency, judge latency, and bookkeeping."""
    productive_latency_ms = 0.0
    judge_latency_ms = 0.0
    supervision_tokens = 0
    total_tokens = 0

    for rec in accounting_log:
        purpose = rec.get("purpose", "productive")
        if purpose not in ("productive", "supervision"):
            raise ValueError(f"Invalid call purpose: {purpose!r}; must be 'productive' or 'supervision'")
        raw_lat = rec.get("latency_ms", 0.0)
        if isinstance(raw_lat, bool) or not isinstance(raw_lat, (int, float)) or not math.isfinite(raw_lat) or raw_lat < 0.0:
            raise ValueError(f"Invalid call latency_ms: {raw_lat!r}")
        lat = float(raw_lat)
        raw_in = rec.get("tokens_in", 0)
        raw_out = rec.get("tokens_out", 0)
        if type(raw_in) is not int or type(raw_out) is not int or raw_in < 0 or raw_out < 0:
            raise ValueError(f"Call token counts must be non-negative integers, got ({raw_in!r}, {raw_out!r})")
        tok_in, tok_out = raw_in, raw_out
        call_tokens = tok_in + tok_out
        total_tokens += call_tokens
        if purpose == "supervision":
            judge_latency_ms += lat
            supervision_tokens += call_tokens
        else:
            productive_latency_ms += lat

    raw_residual_ms = end_to_end_wall_ms - productive_latency_ms - judge_latency_ms - bookkeeping_ms
    supervisor_compute_ms = max(0.0, raw_residual_ms)
    share = (supervision_tokens / total_tokens) if total_tokens > 0 else None
    return OverheadSample(
        repeat=repeat,
        scenario=scenario,
        supervisor_compute_ms=round(supervisor_compute_ms, 4),
        raw_residual_ms=round(raw_residual_ms, 4),
        productive_latency_ms=round(productive_latency_ms, 4),
        judge_latency_ms=round(judge_latency_ms, 4),
        bookkeeping_ms=round(bookkeeping_ms, 4),
        end_to_end_wall_ms=round(end_to_end_wall_ms, 4),
        cpu_time_ms=round(cpu_time_ms, 4),
        peak_memory_bytes=peak_memory_bytes,
        supervision_tokens=supervision_tokens,
        total_tokens=total_tokens,
        supervision_share=round(share, 6) if share is not None else None,
    )


def _metric_stats(values: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "n": len(ordered),
        "median": round(float(statistics.median(ordered)), 4),
        "min": round(float(ordered[0]), 4),
        "max": round(float(ordered[-1]), 4),
        "p95": round(float(ordered[p95_idx]), 4),
        "raw": [round(float(v), 4) for v in values],
    }


def summarise_samples(
    samples: Sequence[OverheadSample],
    *,
    limit_ms: float = NFR1_COMPUTE_LIMIT_MS,
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
) -> dict[str, Any]:
    """Summarise raw repeat samples against NFR-1 with documented tolerance."""
    if not samples:
        raise ValueError("At least one overhead sample is required")
    scenarios_seen = {s.scenario for s in samples}
    if len(scenarios_seen) > 1:
        raise ValueError(f"Cannot mix overhead scenarios in one summary: {sorted(scenarios_seen)}")
    if isinstance(limit_ms, bool) or not math.isfinite(limit_ms) or limit_ms <= 0.0:
        raise ValueError(f"limit_ms must be finite and positive, got {limit_ms!r}")
    if isinstance(tolerance_ms, bool) or not math.isfinite(tolerance_ms) or tolerance_ms < 0.0:
        raise ValueError(f"tolerance_ms must be finite and non-negative, got {tolerance_ms!r}")

    sup_ms = [s.supervisor_compute_ms for s in samples]
    median_compute = float(statistics.median(sup_ms))
    shares = [s.supervision_share for s in samples if s.supervision_share is not None]
    return {
        "scenario": samples[0].scenario,
        "repeats": len(samples),
        "limit_ms": limit_ms,
        "tolerance_ms": tolerance_ms,
        "median_supervisor_compute_ms": round(median_compute, 4),
        "passes_strict_limit": median_compute < limit_ms,
        "passes_with_tolerance": median_compute < (limit_ms + tolerance_ms),
        "metrics": {
            "supervisor_compute_ms": _metric_stats(sup_ms),
            "productive_latency_ms": _metric_stats([s.productive_latency_ms for s in samples]),
            "judge_latency_ms": _metric_stats([s.judge_latency_ms for s in samples]),
            "bookkeeping_ms": _metric_stats([s.bookkeeping_ms for s in samples]),
            "end_to_end_wall_ms": _metric_stats([s.end_to_end_wall_ms for s in samples]),
            "cpu_time_ms": _metric_stats([s.cpu_time_ms for s in samples]),
            "peak_memory_bytes": _metric_stats([float(s.peak_memory_bytes) for s in samples]),
            "supervision_tokens": _metric_stats([float(s.supervision_tokens) for s in samples]),
            "total_tokens": _metric_stats([float(s.total_tokens) for s in samples]),
        },
        "observed_supervision_share": (
            _metric_stats(shares) if shares else {"n": 0, "median": None, "min": None, "max": None, "p95": None, "raw": []}
        ),
        "samples": [asdict(s) for s in samples],
    }


def _row_provenance(row: Mapping[str, Any]) -> str:
    """Resolve provenance from top-level or nested manifest fields, failing closed on conflict."""
    candidates: list[str] = []
    if "provenance_class" in row:
        candidates.append(manifest_provenance(row))
    for key in ("manifest", "manifest_json"):
        nested = row.get(key)
        if nested is not None:
            if not isinstance(nested, Mapping):
                raise ManifestValidationError(f"{key} must be a mapping when provided")
            if "provenance_class" in nested:
                candidates.append(manifest_provenance(nested))
    if not candidates:
        return "historical_placeholder"
    resolved = require_homogeneous_provenance(candidates, context="H6 token share row")
    return resolved if resolved is not None else "historical_placeholder"


def evaluate_token_share_hypothesis(
    runs: Sequence[Mapping[str, Any]],
    *,
    limit: float = H6_TOKEN_SHARE_LIMIT,
) -> dict[str, Any]:
    """Evaluate H6 supervision token share strictly on homogeneous live runs."""
    if isinstance(limit, bool) or not math.isfinite(limit) or not 0.0 < limit < 1.0:
        raise ValueError(f"limit must be in (0, 1), got {limit!r}")
    scheduled = len(runs)
    if scheduled == 0:
        return {
            "hypothesis": "H6_token_share",
            "limit": limit,
            "provenance_class": None,
            "live_eligible": False,
            "status": "no_runs",
            "scheduled_count": 0,
            "eligible_count": 0,
            "undefined_count": 0,
            "median_supervision_share": None,
            "passes_limit": None,
        }

    prov_classes = [_row_provenance(row) for row in runs]
    resolved_prov = require_homogeneous_provenance(prov_classes, context="H6 token share")
    if resolved_prov != "live":
        return {
            "hypothesis": "H6_token_share",
            "limit": limit,
            "provenance_class": resolved_prov,
            "live_eligible": False,
            "status": "not_evaluated_non_live",
            "reason": f"H6 token share requires live runs; got provenance_class={resolved_prov!r}.",
            "scheduled_count": scheduled,
            "eligible_count": 0,
            "undefined_count": scheduled,
            "median_supervision_share": None,
            "passes_limit": None,
        }

    shares: list[float] = []
    undefined = 0
    for row in runs:
        total = row.get("total_tokens")
        sup = row.get("supervision_tokens")
        if (
            type(total) is not int
            or type(sup) is not int
            or total <= 0
            or sup < 0
            or sup > total
        ):
            undefined += 1
            continue
        shares.append(sup / total)

    if not shares:
        return {
            "hypothesis": "H6_token_share",
            "limit": limit,
            "provenance_class": "live",
            "live_eligible": True,
            "status": "undefined",
            "scheduled_count": scheduled,
            "eligible_count": 0,
            "undefined_count": undefined,
            "median_supervision_share": None,
            "passes_limit": None,
        }

    med = float(statistics.median(shares))
    return {
        "hypothesis": "H6_token_share",
        "limit": limit,
        "provenance_class": "live",
        "live_eligible": True,
        "status": "evaluated",
        "scheduled_count": scheduled,
        "eligible_count": len(shares),
        "undefined_count": undefined,
        "median_supervision_share": round(med, 6),
        "passes_limit": med < limit,
    }


def _run_single_repeat(
    *,
    repeat: int,
    scenario: Scenario,
    db: Database,
    cache_path: Path,
    embedder: _FastDeterministicEmbedder,
    complexity_cfg: Any,
    rtpm_cfg: Any,
    replacement_cfg: Any,
    template_library: Any,
) -> OverheadSample:
    statement = (
        "Extract incident metrics, compare against prior SLOs, verify root cause, "
        "draft a rollback checklist, coordinate handoff with on-call engineering, and audit risk."
        if scenario == "worst_case_full"
        else "Summarize the checkout outage alert and recommend an escalation step."
    )
    run_id = str(ulid.ULID())
    task_id = f"perf-{scenario}"
    budget = (
        Budget(max_tokens=45000, max_cost_usd=0.25, max_wall_seconds=120.0, max_calls=20)
        if scenario == "worst_case_full"
        else Budget(max_tokens=80000, max_cost_usd=0.50, max_wall_seconds=120.0, max_calls=25)
    )
    db.create_run(
        RunRecord(
            run_id=run_id,
            task_id=task_id,
            arm="full" if scenario == "worst_case_full" else "tce_rbe",
            seed=1,
            framework="langgraph",
            mode="replay",
            status="running",
            budget_json=budget.model_dump(),
            manifest_json={"provenance_class": "synthetic"},
        )
    )
    sink = JSONLSink(cache_path)
    dec_sink = SQLiteDecisionSink(db, run_id)
    log = DecisionLog(run_id, dec_sink)
    state = BudgetState(budget)
    llm = FakeLLM()
    gw = Gateway(
        sink=sink,
        llm=llm,
        decision_log=log,
        budget_state=state,
        admission_controller=AdmissionController(state, decision_log=log, allow_adaptation=True),
        run_id=run_id,
    )

    own_tracer = not tracemalloc.is_tracing()
    before_cur = 0
    before_peak = 0
    if own_tracer:
        tracemalloc.start()
    else:
        before_cur, before_peak = tracemalloc.get_traced_memory()
    t0_wall = time.perf_counter_ns()
    t0_cpu = time.process_time_ns()

    try:
        est = estimate(statement, domain="support_triage", config=complexity_cfg, embedder=embedder, decision_log=log)
        roles = roles_for_size(max(est.mvts, 4) if scenario == "worst_case_full" else est.mvts)
        reducer = TeamReducer(decision_log=log)
        reducer.reduce(roles, budget)

        n_turns = 6 if scenario == "worst_case_full" else 2
        window = RollingWindow(rtpm_cfg, log)
        for step in range(1, n_turns + 1):
            gw.call(
                model="gpt-4o-mini-2024-07-18",
                messages=[{"role": "user", "content": f"{statement} turn={step}"}],
                agent_id="worker-1",
            )
            if scenario == "worst_case_full":
                gw.call_supervision(
                    "judge",
                    model="gpt-4o-mini-2024-07-18",
                    messages=[{"role": "user", "content": f"Judge turn={step}"}],
                    trigger_id=f"out-{step}",
                )
                flag = window.add("worker-1", 0.30, output_id=f"out-{step}")
                if flag is not None:
                    choice = select_template(
                        flag,
                        role_slot="worker",
                        already_used=set(),
                        cfg=replacement_cfg,
                        library=template_library,
                        current_template_id="fast_cheap",
                    )
                    if choice is not None:
                        default_handoff_estimator({
                            "summary": f"Handoff to {choice.template_id}",
                            "context": {"step": step},
                        })

        # Measure uncharged local bookkeeping explicitly (sealing log + reading final DB summary).
        t0_book = time.perf_counter_ns()
        log.seal()
        _ = db.get_decisions(run_id)
        bookkeeping_ms = (time.perf_counter_ns() - t0_book) / 1_000_000.0

        end_to_end_wall_ms = (time.perf_counter_ns() - t0_wall) / 1_000_000.0
        cpu_time_ms = (time.process_time_ns() - t0_cpu) / 1_000_000.0
        after_cur, after_peak = tracemalloc.get_traced_memory()
        if own_tracer:
            peak_memory_bytes = after_peak
        else:
            peak_memory_bytes = max(0, after_cur - before_cur, after_peak - before_peak)
    finally:
        if own_tracer:
            tracemalloc.stop()

    return decompose_overhead(
        repeat=repeat,
        scenario=scenario,
        accounting_log=gw.accounting_log,
        end_to_end_wall_ms=end_to_end_wall_ms,
        bookkeeping_ms=bookkeeping_ms,
        cpu_time_ms=cpu_time_ms,
        peak_memory_bytes=peak_memory_bytes,
    )


def run_overhead_protocol(
    *,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = 2,
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
) -> dict[str, Any]:
    """Execute the offline 50-repeat performance protocol for baseline and worst-case scenarios."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")

    complexity_cfg = load_complexity_config()
    rtpm_cfg = load_rtpm_config()
    replacement_cfg = load_replacement_config()
    template_library = load_template_library()
    embedder = _FastDeterministicEmbedder(complexity_cfg.sbert_model)
    scenarios: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="oasis_perf_") as tmp:
        try:
            tmp_path = Path(tmp)
            db_file = tmp_path / "perf.db"
            apply_migrations(db_file)
            db = Database(db_file)
            for scenario in ("baseline", "worst_case_full"):
                sc_name: Scenario = scenario
                db.insert_task(
                    TaskRecord(
                        task_id=f"perf-{sc_name}",
                        domain="support_triage",
                        source="authored",
                        statement="Synthetic performance benchmark task.",
                        split="eval",
                    )
                )
                cache_path = tmp_path / f"{sc_name}.jsonl"
                for w in range(warmup):
                    _run_single_repeat(
                        repeat=w,
                        scenario=sc_name,
                        db=db,
                        cache_path=cache_path,
                        embedder=embedder,
                        complexity_cfg=complexity_cfg,
                        rtpm_cfg=rtpm_cfg,
                        replacement_cfg=replacement_cfg,
                        template_library=template_library,
                    )
                samples = [
                    _run_single_repeat(
                        repeat=i,
                        scenario=sc_name,
                        db=db,
                        cache_path=cache_path,
                        embedder=embedder,
                        complexity_cfg=complexity_cfg,
                        rtpm_cfg=rtpm_cfg,
                        replacement_cfg=replacement_cfg,
                        template_library=template_library,
                    )
                    for i in range(repeats)
                ]
                scenarios[sc_name] = summarise_samples(
                    samples,
                    limit_ms=NFR1_COMPUTE_LIMIT_MS,
                    tolerance_ms=tolerance_ms,
                )
        finally:
            gc.collect()

    observed_runs = [
        {
            "provenance_class": "synthetic",
            "total_tokens": sample["total_tokens"],
            "supervision_tokens": sample["supervision_tokens"],
        }
        for sc in scenarios.values()
        for sample in sc["samples"]
    ]
    return {
        "protocol": "step51-overhead-v1",
        "provenance_class": "synthetic",
        "embedder_mode": "deterministic_stub",
        "nfr1_limit_ms": NFR1_COMPUTE_LIMIT_MS,
        "tolerance_ms": tolerance_ms,
        "tracemalloc_mode": "shared_delta" if tracemalloc.is_tracing() else "isolated",
        "host_profile": host_profile(),
        "scenarios": scenarios,
        "h6_token_share": evaluate_token_share_hypothesis(observed_runs),
    }


def export_overhead_report(
    path: Path,
    report: Mapping[str, Any],
    *,
    job_id: str = "overhead-protocol",
) -> Path:
    """Atomically export the overhead report together with a validated Step 47 manifest."""
    prov = manifest_provenance(report) if "provenance_class" in report else "synthetic"
    manifest = build_result_manifest(
        result_kind="api_export",
        job_id=job_id,
        mode="replay",
        provenance_class=prov,
        input_ids=list(report.get("scenarios", {}).keys()),
        seeds=[1],
        attempt_ids=[job_id],
        strict=False,
    )
    write_json_atomic(path, dict(report))
    return write_result_manifest(path, manifest)
