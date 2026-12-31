"""Integration tests for Step 48: safe recording, secret redaction, and exact ordered replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord
from oasis.eval.runner import BenchmarkRunner, ReplayCacheMissError, _ReplayLLMBackend
from oasis.gateway._hash import hash_request
from oasis.gateway.jsonl_sink import (
    JSONLSink,
    redact_value,
    sanitize_exception,
    scan_secrets,
)

PLANTED_OPENAI = "sk-proj-1234567890abcdefghijklmnop"
PLANTED_HF = "hf_abcdefghijklmnopqrstuvwxyz1234"
PLANTED_GH = "ghp_1234567890abcdefghijklmnopqr"
PLANTED_AWS = "AKIAIOSFODNN7EXAMPLE"
PLANTED_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"


def test_redact_value_write_scrub_and_secret_scan(tmp_path: Path) -> None:
    nested = {
        "headers": {"Authorization": f"Bearer {PLANTED_OPENAI}", "X-Custom": "safe"},
        "nested": {"api_key": "short-secret-value", "hf": PLANTED_HF, "gh": PLANTED_GH},
        "aws": PLANTED_AWS,
        "jwt": PLANTED_JWT,
        "note": "normal text",
    }
    cleaned = redact_value(nested)
    assert cleaned["headers"]["Authorization"] == "[REDACTED]"
    assert cleaned["headers"]["X-Custom"] == "safe"
    assert cleaned["nested"]["api_key"] == "[REDACTED]"
    assert cleaned["nested"]["hf"] == "[REDACTED]"
    assert cleaned["nested"]["gh"] == "[REDACTED]"
    assert cleaned["aws"] == "[REDACTED]"
    assert cleaned["jwt"] == "[REDACTED]"
    assert cleaned["note"] == "normal text"
    # Caller dict is never mutated.
    assert nested["nested"]["api_key"] == "short-secret-value"

    # write() redacts nested tokens before persisting to disk.
    log_path = tmp_path / "calls.jsonl"
    sink = JSONLSink(log_path)
    sink.write(
        prompt_sha="a" * 64,
        model="gpt-4o-mini-2024-07-18",
        messages=[{"role": "user", "content": f"key is {PLANTED_OPENAI} and {PLANTED_HF}"}],
        temperature=0.0,
        tool_schema=[{"name": "t", "api_key": "secret-val"}],
        response={"content": f"ok {PLANTED_JWT}", "meta": {"password": "pw"}},
        tokens_in=1,
        tokens_out=1,
        cost_usd=0.0,
        latency_ms=1.0,
    )
    assert scan_secrets(log_path) == []

    # Planted unredacted secrets in a raw file are caught by scan_secrets() and removed by scrub_keys().
    dirty = tmp_path / "dirty.jsonl"
    dirty.write_text(
        json.dumps({"prompt_sha": "b" * 64, "nested": {"access_token": "tok", "msg": PLANTED_GH}}) + "\n",
        encoding="utf-8",
    )
    findings = scan_secrets(dirty)
    assert len(findings) >= 2
    assert JSONLSink(dirty).scrub_keys() == 1
    assert scan_secrets(dirty) == []

    # Exception sanitization never leaks planted secrets or inline key=value secrets.
    err = sanitize_exception(RuntimeError(f"auth failed with {PLANTED_OPENAI} and {PLANTED_AWS} api_key=my_short_pw"))
    assert err.startswith("RuntimeError: ")
    assert PLANTED_OPENAI not in err
    assert PLANTED_AWS not in err
    assert "my_short_pw" not in err
    assert "[REDACTED]" in err

    # Metadata sidecar caches verifier and model metadata with redaction.
    meta_path = sink.write_metadata(
        verifiers={"citation_resolve": {"version": "v1", "api_key": "secret-v"}},
        model_metadata={"gpt-4o-mini-2024-07-18": {"token": PLANTED_HF}},
    )
    assert meta_path.exists()
    assert scan_secrets(meta_path) == []
    meta = sink.read_metadata()
    assert meta["verifiers"]["citation_resolve"]["api_key"] == "[REDACTED]"


def test_dockerignore_excludes_secrets_and_artifacts() -> None:
    dockerignore = Path(__file__).resolve().parents[3] / ".dockerignore"
    assert dockerignore.exists()
    lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines()}
    for required in (".env", ".env.*", "*.pem", "*.key", "credentials*", "secrets*", "artifacts/", ".git"):
        assert required in lines


def test_repeated_requests_preserve_order_and_fail_closed(tmp_path: Path) -> None:
    log_path = tmp_path / "repeat.jsonl"
    sink = JSONLSink(log_path)
    model = "gpt-4o-mini-2024-07-18"
    messages = [{"role": "user", "content": "Say hello."}]
    sha = hash_request(model, messages, 0.0, None)

    for idx, text in enumerate(("first response", "second response"), start=1):
        sink.write(
            prompt_sha=sha,
            model=model,
            messages=messages,
            temperature=0.0,
            tool_schema=None,
            response={
                "content": text,
                "model": model,
                "usage": {"prompt_tokens": 5, "completion_tokens": idx, "total_tokens": 5 + idx},
                "cost_usd": 0.0001 * idx,
                "latency_ms": float(idx),
            },
            tokens_in=5,
            tokens_out=idx,
            cost_usd=0.0001 * idx,
            latency_ms=float(idx),
            run_id="run-a",
        )

    backend = _ReplayLLMBackend(sink, run_id="run-a")
    r1 = backend.complete(model, messages, 0.0, None)
    r2 = backend.complete(model, messages, 0.0, None)
    assert r1["content"] == "first response"
    assert r2["content"] == "second response"
    with pytest.raises(ReplayCacheMissError, match="Exhausted 2 cached response"):
        backend.complete(model, messages, 0.0, None)

    # Missing prompt hash fails closed with explicit ReplayCacheMissError.
    with pytest.raises(ReplayCacheMissError, match="No cached response"):
        backend.complete(model, [{"role": "user", "content": "never recorded"}], 0.0, None)

    # Multi-run ambiguity fails closed when distinct source runs disagree.
    sink.write(
        prompt_sha=sha,
        model=model,
        messages=messages,
        temperature=0.0,
        tool_schema=None,
        response={"content": "other run", "model": model, "usage": {}, "cost_usd": 0.0, "latency_ms": 0.0},
        tokens_in=1,
        tokens_out=1,
        cost_usd=0.0,
        latency_ms=0.0,
        run_id="run-b",
    )
    ambiguous = _ReplayLLMBackend(sink, run_id="run-replay-new")
    with pytest.raises(ReplayCacheMissError, match="Ambiguous replay cache"):
        ambiguous.complete(model, messages, 0.0, None)

    # Identical sequences across distinct source runs replay cleanly.
    same_path = tmp_path / "same_multi.jsonl"
    same_sink = JSONLSink(same_path)
    same_resp = {"content": "deterministic judge", "model": model, "usage": {}, "cost_usd": 0.0, "latency_ms": 0.0}
    for rid in ("run-x", "run-y"):
        same_sink.write(
            prompt_sha=sha, model=model, messages=messages, temperature=0.0,
            tool_schema=None, response=same_resp, tokens_in=1, tokens_out=1,
            cost_usd=0.0, latency_ms=0.0, run_id=rid,
        )
    shared = _ReplayLLMBackend(same_sink, run_id="run-replay-z")
    assert shared.complete(model, messages, 0.0, None)["content"] == "deterministic judge"

    # Multi-run ambiguity also fails closed when record-level accounting differs.
    diff_cost_path = tmp_path / "diff_cost.jsonl"
    diff_cost_sink = JSONLSink(diff_cost_path)
    for rid, cost in (("run-c1", 0.001), ("run-c2", 0.002)):
        diff_cost_sink.write(
            prompt_sha=sha, model=model, messages=messages, temperature=0.0,
            tool_schema=None, response=same_resp, tokens_in=1, tokens_out=1,
            cost_usd=cost, latency_ms=0.0, run_id=rid,
        )
    diff_cost_backend = _ReplayLLMBackend(diff_cost_sink, run_id="run-replay-c")
    with pytest.raises(ReplayCacheMissError, match="Ambiguous replay cache"):
        diff_cost_backend.complete(model, messages, 0.0, None)


def test_isolated_subprocess_replay_no_credentials_no_network(tmp_path: Path) -> None:
    """Isolated child process reproduces repeated calls, scores, decisions, and costs offline."""
    db_file = tmp_path / "iso.db"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="iso-t1",
        domain="support_triage",
        source="authored",
        statement="Investigate alert",
        reference_answer="second answer",
        split="eval",
    )
    db.insert_task(task)

    # Seed two distinct cached responses for the exact same prompt hash within one run.
    sink = JSONLSink(cache_dir / "iso_job.jsonl")
    model = "gpt-4o-mini-2024-07-18"
    messages = [{"role": "user", "content": "Repeated check"}]
    sha = hash_request(model, messages, 0.0, None)
    for idx, content in enumerate(("first answer", "second answer"), start=1):
        sink.write(
            prompt_sha=sha,
            model=model,
            messages=messages,
            temperature=0.0,
            tool_schema=None,
            response={
                "content": content,
                "model": model,
                "usage": {"prompt_tokens": 4, "completion_tokens": idx * 2, "total_tokens": 4 + idx * 2},
                "cost_usd": 0.0002 * idx,
                "latency_ms": float(idx),
            },
            tokens_in=4,
            tokens_out=idx * 2,
            cost_usd=0.0002 * idx,
            latency_ms=float(idx),
            run_id="recorded-run",
        )
    sink.write_metadata(
        verifiers={"numeric_consistency": {"version": "v1"}},
        model_metadata={model: {"pinned": True}},
    )
    assert scan_secrets(cache_dir) == []

    script = f"""
import socket
from pathlib import Path
from oasis.db.models import Database, RunRecord, AgentInstanceRecord
from oasis.db.sinks import SQLiteDecisionSink
from oasis.eval.runner import ReplayCacheMissError, _ReplayLLMBackend
from oasis.gateway.jsonl_sink import JSONLSink, scan_secrets
from oasis.gateway.litellm_hooks import Gateway
from oasis.rbe.budget import Budget, BudgetState
from oasis.xai.decision_log import DecisionLog

def block_net(*args, **kwargs):
    raise RuntimeError("NETWORK_BLOCKED")
socket.socket.connect = block_net

db = Database(Path({str(db_file)!r}))
db.create_run(RunRecord(
    run_id="replay-run", task_id="iso-t1", job_id="iso_job", arm="single_agent",
    seed=1, framework="langgraph", mode="replay", status="running",
    budget_json={{"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 30, "max_calls": 5}},
))
db.insert_agent_instance(AgentInstanceRecord(
    agent_id="a-iso", run_id="replay-run", role="generalist", template_id="fast_cheap",
    model={model!r}, temperature=0.0, active_from_step=1,
))
sink = JSONLSink(Path({str(cache_dir / "iso_job.jsonl")!r}))
meta = sink.read_metadata()
assert meta["verifiers"]["numeric_consistency"]["version"] == "v1"
assert meta["model_metadata"][{model!r}]["pinned"] is True

replay_sink = JSONLSink(Path({str(cache_dir / "replay_out.jsonl")!r}))
backend = _ReplayLLMBackend(sink, run_id="replay-run", source_run_id="recorded-run")
log = DecisionLog("replay-run", SQLiteDecisionSink(db, "replay-run"))
state = BudgetState(Budget(max_tokens=1000, max_cost_usd=1.0, max_wall_seconds=30, max_calls=5))
gw = Gateway(sink=replay_sink, llm=backend, decision_log=log, budget_state=state, run_id="replay-run")

r1 = gw.call(model={model!r}, messages={messages!r}, temperature=0.0, agent_id="a-iso")
r2 = gw.call(model={model!r}, messages={messages!r}, temperature=0.0, agent_id="a-iso")
assert (r1["content"], r2["content"]) == ("first answer", "second answer")
assert abs(state.consumed("max_cost_usd") - 0.0006) < 1e-9
assert state.consumed("max_tokens") == 14
assert len(db.get_decisions("replay-run")) == 2
assert len(replay_sink.all_hashes()) == 2
try:
    gw.call(model={model!r}, messages={messages!r}, temperature=0.0, agent_id="a-iso")
except ReplayCacheMissError:
    pass
else:
    raise AssertionError("expected ReplayCacheMissError")
assert any(d.decision == "call_failed" for d in db.get_decisions("replay-run"))
assert scan_secrets(Path({str(cache_dir)!r})) == []
print("ISOLATED_REPLAY_OK")
"""
    clean_env = {
        k: v for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD"))
    }
    clean_env["OASIS_MODE"] = "replay"
    clean_env["HF_HUB_OFFLINE"] = "1"
    clean_env["HF_DATASETS_OFFLINE"] = "1"
    clean_env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "ISOLATED_REPLAY_OK" in proc.stdout


@pytest.mark.asyncio
async def test_runner_replay_missing_response_records_explicit_cache_error(tmp_path: Path) -> None:
    db_file = tmp_path / "miss.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="miss-t1",
        domain="code_generation",
        source="mbpp",
        statement="Return 42",
        split="eval",
    )
    db.insert_task(task)
    runner = BenchmarkRunner(db=db, mode="replay", cache_dir=tmp_path / "empty_cache")
    run = await runner.run_task(task, arm="single_agent", seed=1, job_id="miss_job")
    assert run.status == "failed"
    assert run.status_detail is not None
    assert run.status_detail.startswith("cache_miss_in_replay: ReplayCacheMissError:")


def test_gateway_call_failed_redacts_exception_secrets_in_decision_log(tmp_path: Path) -> None:
    from oasis.db.models import AgentInstanceRecord, RunRecord
    from oasis.db.sinks import SQLiteDecisionSink
    from oasis.gateway.litellm_hooks import Gateway
    from oasis.rbe.budget import Budget, BudgetState
    from oasis.xai.decision_log import DecisionLog

    class FailingLLM:
        def complete(self, *args, **kwargs):
            raise RuntimeError(f"upstream failed with {PLANTED_OPENAI} and {PLANTED_AWS}")

    db_file = tmp_path / "exc.db"
    apply_migrations(db_file)
    db = Database(db_file)
    db.insert_task(
        TaskRecord(task_id="exc-t1", domain="support_triage", source="authored", statement="Test", split="eval")
    )
    db.create_run(
        RunRecord(
            run_id="exc-run", task_id="exc-t1", arm="single_agent", seed=1,
            framework="langgraph", mode="live", status="running",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 30, "max_calls": 5},
        )
    )
    db.insert_agent_instance(
        AgentInstanceRecord(
            agent_id="exc-a", run_id="exc-run", role="generalist", template_id="fast_cheap",
            model="gpt-4o-mini-2024-07-18", temperature=0.0, active_from_step=1,
        )
    )
    gw = Gateway(
        sink=JSONLSink(tmp_path / "exc.jsonl"),
        llm=FailingLLM(),
        decision_log=DecisionLog("exc-run", SQLiteDecisionSink(db, "exc-run")),
        budget_state=BudgetState(Budget(max_tokens=1000, max_cost_usd=1.0, max_wall_seconds=30, max_calls=5)),
        run_id="exc-run",
    )
    with pytest.raises(RuntimeError):
        gw.call(model="gpt-4o-mini-2024-07-18", messages=[{"role": "user", "content": "hi"}], agent_id="exc-a")

    failed = [d for d in db.get_decisions("exc-run") if d.decision == "call_failed"]
    assert len(failed) == 1
    raw = str(failed[0].inputs_json)
    assert PLANTED_OPENAI not in raw
    assert PLANTED_AWS not in raw
    assert "[REDACTED]" in raw
