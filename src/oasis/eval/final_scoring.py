"""Final task evaluation for the frozen benchmark, independent of online monitoring."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

from oasis.bench.manifest import task_entry
from oasis.bench.models import TaskRecord as BenchmarkTask
from oasis.bench.population import APPROVED_MANIFEST_SHA256, frozen_manifest
from oasis.db.models import (
    AgentOutputRecord,
    BudgetEventRecord,
    Database,
    RunRecord,
    TaskRecord,
)
from oasis.db.sinks import SQLiteDecisionSink
from oasis.db.spend import SpendLedger
from oasis.gateway.litellm_hooks import (
    Gateway,
    GatewayHaltError,
    validate_model_pinning,
)
from oasis.opportunities import Opportunity
from oasis.rbe.budget import Budget, BudgetState
from oasis.rtpm.l3_verifiers.citation_resolve import verify_citations
from oasis.rtpm.l3_verifiers.evidence import (
    CITATION_VERSION,
    CODE_VERSION,
    NUMERIC_VERSION,
    validate_l3,
)
from oasis.rtpm.l3_verifiers.numeric_consistency import verify_numeric_consistency
from oasis.rtpm.l3_verifiers.pytest_verifier import verify_pytest
from oasis.rtpm.rubric_r3 import (
    RUBRIC_SHA256,
    Stimulus,
    parse_research_judgment,
    research_messages,
)
from oasis.xai.decision_log import DecisionLog

POLICY: Final = "final-quality-v1"
JUDGE_MODEL: Final = "gpt-4o-2024-11-20"
JUDGE_BUDGET = Budget(max_tokens=32768, max_calls=1, max_cost_usd=0.75, max_wall_seconds=120)


def resolve_judge_model() -> str:
    """Return the pinned final-evaluation judge model, honoring OASIS_MODEL_JUDGE."""
    override = os.environ.get("OASIS_MODEL_JUDGE", "").strip()
    if override:
        validate_model_pinning(override)
        return override
    return JUDGE_MODEL


def _response_model_matches(observed: object, expected: str) -> bool:
    """Accept exact model ID or Gemini's prefix-stripped response model ID."""
    if not isinstance(observed, str):
        return False
    return observed == expected or (
        expected.startswith("gemini/") and observed == expected.removeprefix("gemini/")
    )
VERIFIERS = {
    "code_generation": ("pytest", CODE_VERSION, verify_pytest),
    "quant_analysis": ("numeric_consistency", NUMERIC_VERSION, verify_numeric_consistency),
    "research_qa": ("citation_resolve", CITATION_VERSION, verify_citations),
}


@dataclass(frozen=True)
class FinalScore:
    quality: float | None
    details: dict[str, Any]


def benchmark_task(task: TaskRecord) -> BenchmarkTask | None:
    """Reject changed frozen records before any productive or evaluation dispatch."""
    entry = next((row for row in frozen_manifest().tasks if row.task_id == task.task_id), None)
    if entry is None:
        return None
    record = BenchmarkTask.model_validate(task.model_dump())
    if task_entry(record) != entry:
        raise ValueError("Task differs from the approved population")
    return record


def final_output(outputs: list[AgentOutputRecord]) -> AgentOutputRecord | None:
    productive = [row for row in outputs if row.purpose == "productive"]
    if not productive:
        return None
    last = max(productive, key=lambda row: row.step)
    if not last.content.strip() or sum(row.step == last.step for row in productive) != 1:
        return None
    if hashlib.sha256(last.content.encode()).hexdigest() != last.content_sha:
        return None
    return last


def evaluate(
    task: BenchmarkTask, outputs: list[AgentOutputRecord], judge: Callable[[Stimulus, str], FinalScore],
) -> FinalScore:
    """Only the task and last productive answer determine the scorer and its input."""
    output = final_output(outputs)
    details: dict[str, Any] = {
        "policy": POLICY, "benchmark_sha256": APPROVED_MANIFEST_SHA256,
        "task": task_entry(task).model_dump(), "domain": task.domain,
    }
    if output is None:
        return FinalScore(None, {**details, "missing": "missing_or_invalid_final_output"})
    details.update(output_id=output.output_id, answer_sha256=output.content_sha)
    if task.domain in ("content_generation", "support_triage"):
        details.update(scorer="r3", rubric_sha256=RUBRIC_SHA256, model=resolve_judge_model())
        if not task.reference_answer or not task.reference_answer.strip():
            return FinalScore(None, {**details, "missing": "missing_reference"})
        stimulus = Stimulus(
            domain=task.domain, task=task.statement, reference=task.reference_answer, answer=output.content,
        )
        result = judge(stimulus, output.output_id)
        return FinalScore(result.quality, {**details, **result.details})

    verifier, version, score = VERIFIERS[task.domain]
    details.update(scorer=version)
    if task.verifier_type != verifier or not task.verifier_spec:
        return FinalScore(None, {**details, "missing": "missing_verifier_specification"})
    # Supply only the answer text and task to the verifier. Keep run metadata out of its input.
    candidate = AgentOutputRecord(
        output_id="final", run_id="final", agent_id="final", step=1,
        content=output.content, content_sha=output.content_sha, prompt_sha="",
    )
    record = TaskRecord.model_validate(task.model_dump())
    try:
        row = score(record, candidate)
        evidence = validate_l3(row, record)
        if row.output_id != candidate.output_id or (evidence.version is not None and evidence.version != version):
            raise ValueError("Unexpected verifier identity")
    except Exception as exc:  # noqa: BLE001 - Verifier infrastructure failures are missing outcomes.
        return FinalScore(None, {**details, "missing": "verifier_error", "error_type": type(exc).__name__})
    details.update(evidence=evidence.model_dump(mode="json"))
    if evidence.grade is None:
        details.update(missing=evidence.outcome)
    return FinalScore(evidence.grade, details)


def judge_answer(
    stimulus: Stimulus, output_id: str, *, source: RunRecord, db: Database, spend: SpendLedger,
    backend: Callable[[RunRecord], tuple[Any, Any]], check_dispatch: Callable[[], None],
) -> FinalScore:
    """Use a dedicated run for the judge's admission, reservations and settlement."""
    from oasis.eval.manifest import (
        SCHEMA_VERSION,
        capture_environment,
        manifest_provenance,
    )

    selected_model = resolve_judge_model()
    env = capture_environment(strict=False)
    run = RunRecord(
        task_id=source.task_id, arm="final_evaluation", seed=source.seed, framework=source.framework,
        mode=source.mode, budget_json=JUDGE_BUDGET.model_dump(), status="running",
        started_at=datetime.now(UTC).isoformat(), replay_session_id=source.replay_session_id,
        manifest_json={
            "schema_version": SCHEMA_VERSION,
            "result_kind": "run",
            "provenance_class": manifest_provenance(source.manifest),
            "input_ids": [source.task_id],
            "seeds": [source.seed],
            **env,
            "policy": POLICY, "source_run_id": source.run_id, "output_id": output_id,
            "model": selected_model, "rubric_sha256": RUBRIC_SHA256,
        },
    )
    # Use the source job's cache without adding a cell to the experimental matrix.
    db.create_run(run)
    state = BudgetState(JUDGE_BUDGET)
    state.start_clock(replay=source.mode == "replay")
    log = DecisionLog(run.run_id, SQLiteDecisionSink(db, run.run_id))
    details: dict[str, Any] = {"evaluation_run_id": run.run_id}
    quality = None
    status = "failed"
    try:
        llm, sink = backend(source)
        gateway = Gateway(
            run_id=run.run_id, budget_state=state, llm=llm, sink=sink, decision_log=log,
            on_admission=lambda event: db.insert_budget_event(BudgetEventRecord.model_validate(event)),
            spend=spend if source.mode == "live" else None, check_dispatch=check_dispatch,
        )
        response = gateway.call_supervision(
            "final_judge", model=selected_model, messages=research_messages(stimulus), trigger_id=output_id,
            seed=Opportunity(source.seed, source.task_id, "final_judge", 1).provider_seed("final_judge"),
        )
        details.update(call_id=response["_accounting"]["call_id"], prompt_sha=response["_prompt_sha"])
        if not _response_model_matches(response.get("model"), selected_model):
            raise ValueError("Unexpected judge model")
        grades = parse_research_judgment(response["content"])
        details.update(grades=grades.model_dump())
        quality = grades.normalized
        status = "completed"
    except GatewayHaltError:
        status = "halted_budget"
        details.update(missing="evaluation_budget_denied")
    except Exception as exc:  # noqa: BLE001 - Keep usage even when a provider, cache or parser fails.
        details.update(missing="judge_error", error_type=type(exc).__name__)
    finally:
        log.seal()
        totals = {
            "tokens": state.tokens, "cost_usd": state.cost_usd, "calls": state.calls,
            "supervision_tokens": state.supervision_tokens, "supervision_cost_usd": state.supervision_cost_usd,
        }
        compliant = (
            state.tokens <= JUDGE_BUDGET.max_tokens and state.cost_usd <= JUDGE_BUDGET.max_cost_usd
            and state.calls <= JUDGE_BUDGET.max_calls and state.wall_seconds <= JUDGE_BUDGET.max_wall_seconds
        )
        if not compliant:
            status = "failed"
            quality = None
            details.update(missing="evaluation_budget_exceeded")
        db.finalize_run(
            run.run_id, totals=totals, compliant_all=compliant, status=status,
            status_detail=details.get("missing"), wall_ms=int(state.wall_seconds * 1000),
            quality_composite=quality, quality_policy=POLICY, final_evaluation=details,
        )
    return FinalScore(quality, details)
