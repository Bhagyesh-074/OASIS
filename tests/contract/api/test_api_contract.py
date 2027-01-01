"""Contract tests for OASIS API endpoints against API_SPEC.md.

Guards:
- X-API-Key static header authentication.
- Unified error envelope on all failures.
- FR-5: Budget strictly accepts only four dimensions; rejects gpu or ram.
- 202 Accepted on POST /v1/runs.
- GET /v1/runs/{id} schema compliance.
- GET /v1/spend, /v1/version, /v1/templates, /healthz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from oasis.api.app import create_app
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, TaskRecord

AUTH_HEADER = {"X-API-Key": "dev-local-key"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Fixture providing a TestClient backed by a fresh isolated database."""
    test_db = tmp_path / "api_test.db"
    monkeypatch.setenv("OASIS_DB_PATH", str(test_db))
    monkeypatch.setenv("OASIS_API_KEY", "dev-local-key")
    apply_migrations(test_db)
    app = create_app()
    return TestClient(app)


class TestApiAuthContract:
    """Authentication and error envelope tests."""

    def test_missing_api_key_returns_401_with_error_envelope(self, client: TestClient) -> None:
        """Unauthenticated requests receive 401 with standard error envelope."""
        resp = client.get("/v1/spend")
        assert resp.status_code == 401
        data = resp.json()
        assert "error" in data
        assert data["error"]["code"] == "authentication_required"

    def test_healthz_exempt_from_auth(self, client: TestClient) -> None:
        """GET /healthz does not require X-API-Key."""
        resp = client.get("/healthz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in ("ok", "degraded")
        assert "components" in data


class TestBudgetAndPlanningContract:
    """Budget validation and team planning tests."""

    def test_budget_rejects_gpu_or_ram_negative_fr5(self, client: TestClient) -> None:
        """FR-5 / ADR-002: Unknown dimensions (gpu, ram) are rejected with 422 validation_error."""
        payload = {
            "statement": "Write a python function",
            "domain": "code_generation",
            "budget": {
                "max_tokens": 10000,
                "max_cost_usd": 0.05,
                "max_wall_seconds": 60,
                "max_calls": 5,
                "gpu": "A100",  # FORBIDDEN
            },
        }
        resp = client.post("/v1/plan", json=payload, headers=AUTH_HEADER)
        assert resp.status_code == 422
        data = resp.json()
        assert data["error"]["code"] == "validation_error"

    def test_estimate_endpoint(self, client: TestClient) -> None:
        """POST /v1/estimate returns MVTS, subscores, and justification (FR-1, FR-2)."""
        payload = {
            "statement": "Summarize three papers on multi-agent systems and generate a comparison table.",
            "domain": "research_qa",
        }
        resp = client.post("/v1/estimate", json=payload, headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert "mvts" in data
        assert 1 <= data["mvts"] <= 8
        assert "subscores" in data
        assert "subtask_count" in data["subscores"]
        assert data["subscores"].keys() == data["contributions"].keys() == data["weights"].keys()
        assert "justification" in data

    def test_planner_requires_budgeted_run(self, client: TestClient) -> None:
        response = client.post("/v1/estimate", json={
            "statement": "Classify a checkout outage.", "domain": "support_triage", "estimator": "llm_planner",
        }, headers=AUTH_HEADER)
        assert response.status_code == 422 and "/v1/runs" in response.json()["error"]["message"]

    def test_plan_endpoint(self, client: TestClient) -> None:
        """POST /v1/plan returns configured team and enforcement projection."""
        payload = {
            "statement": "Parse log files and produce incident report",
            "domain": "support_triage",
            "budget": {
                "max_tokens": 50000,
                "max_cost_usd": 0.20,
                "max_wall_seconds": 120,
                "max_calls": 20,
            },
        }
        resp = client.post("/v1/plan", json=payload, headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert "config" in data
        assert "enforcement" in data
        assert data["enforcement"]["feasible"] is True
        assert [row["decision"] for row in data["decisions"][:2]] == ["retrieve_miss", "estimate_mvts"]
        assert data["decisions"][0]["inputs"]["candidate_count"] == 0
        assert data["decisions"][1]["inputs"]["mvts"] == data["config"]["team_size"]
        assert all(row["justification"].strip() for row in data["decisions"])
        assert Database().list_runs() == []

    def test_memory_enabled_run_uses_the_preview_sizing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from oasis.eval.runner import BenchmarkRunner
        from oasis.gateway.fake_llm import FakeLLM
        from oasis.gateway.jsonl_sink import JSONLSink

        def fake_backend(runner: BenchmarkRunner, run: Any) -> tuple[FakeLLM, JSONLSink]:
            return FakeLLM(), JSONLSink(runner.cache_dir / "calls.jsonl")

        monkeypatch.setattr(BenchmarkRunner, "_backend_and_sink", fake_backend)
        request = {
            "statement": "Classify a checkout outage.",
            "domain": "support_triage",
            "use_memory": True,
            "budget": {"max_tokens": 50000, "max_cost_usd": 0.2, "max_wall_seconds": 120, "max_calls": 20},
        }
        preview = client.post("/v1/plan", json=request, headers=AUTH_HEADER).json()
        response = client.post("/v1/runs", json={**request, "arm": "tce_rbe"}, headers=AUTH_HEADER)
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        detail = client.get(f"/v1/runs/{run_id}", headers=AUTH_HEADER).json()
        assert detail["status"] == "completed"
        assert detail["config"]["roles"] == preview["config"]["roles"]
        assert [row.decision for row in Database().get_decisions(run_id)[:2]] == ["retrieve_miss", "estimate_mvts"]


class TestRunLifecycleContract:
    """Run initiation, retrieval, decisions, and cancellation."""

    @pytest.mark.parametrize("arm", ["unknown_arm", "oracle"])
    def test_run_rejects_unknown_and_unimplemented_arms(
        self, client: TestClient, arm: str
    ) -> None:
        response = client.post(
            "/v1/runs",
            json={
                "statement": "Solve arithmetic reasoning",
                "domain": "quant_analysis",
                "budget": {
                    "max_tokens": 20000,
                    "max_cost_usd": 0.1,
                    "max_wall_seconds": 60,
                    "max_calls": 10,
                },
                "arm": arm,
            },
            headers=AUTH_HEADER,
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"

    def test_create_run_returns_202_accepted(self, client: TestClient) -> None:
        """POST /v1/runs returns 202 with run_id and events_url."""
        payload = {
            "statement": "Solve arithmetic reasoning",
            "domain": "quant_analysis",
            "budget": {
                "max_tokens": 20000,
                "max_cost_usd": 0.10,
                "max_wall_seconds": 60,
                "max_calls": 10,
            },
            "arm": "captainagent",
            "framework": "langgraph",
            "seed": 42,
        }
        resp = client.post("/v1/runs", json=payload, headers=AUTH_HEADER)
        assert resp.status_code == 202
        data = resp.json()
        assert "run_id" in data
        assert data["status"] == "queued"
        assert data["events_url"] == f"/v1/runs/{data['run_id']}/events"

        run_id = data["run_id"]

        # GET /v1/runs/{run_id}
        detail_resp = client.get(f"/v1/runs/{run_id}", headers=AUTH_HEADER)
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["run_id"] == run_id
        assert detail["status"] == "failed"
        assert detail["task_id"]
        assert detail["task_statement"] == payload["statement"]
        assert "CaptainAgent requires the native AutoGen framework" in detail["status_detail"]
        assert "compliance" in detail
        assert "totals" in detail
        assert detail["budget"] == payload["budget"]

        # GET /v1/runs/{run_id}/decisions
        dec_resp = client.get(f"/v1/runs/{run_id}/decisions", headers=AUTH_HEADER)
        assert dec_resp.status_code == 200
        assert "decisions" in dec_resp.json()

        # POST /v1/runs/{run_id}/cancel
        cancel_resp = client.post(f"/v1/runs/{run_id}/cancel", headers=AUTH_HEADER)
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "failed"
        stored = Database().get_run(run_id)
        assert stored is not None and stored.status == "failed"
        assert stored.status_detail == detail["status_detail"]

    def test_background_run_exception_is_reported_as_failed(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from oasis.eval.runner import BenchmarkRunner

        async def fail_run(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("provider failure")

        monkeypatch.setattr(BenchmarkRunner, "run_task", fail_run)
        response = client.post(
            "/v1/runs",
            json={
                "statement": "Solve arithmetic reasoning",
                "domain": "quant_analysis",
                "budget": {
                    "max_tokens": 20000,
                    "max_cost_usd": 0.1,
                    "max_wall_seconds": 60,
                    "max_calls": 10,
                },
                "arm": "rbe_only",
            },
            headers=AUTH_HEADER,
        )
        run_id = response.json()["run_id"]

        detail = client.get(f"/v1/runs/{run_id}", headers=AUTH_HEADER).json()
        assert detail["status"] == "failed"
        assert detail["status_detail"] == "execution_error: RuntimeError"

    def test_get_nonexistent_run_returns_404(self, client: TestClient) -> None:
        """Querying a missing run returns 404 with run_not_found code."""
        resp = client.get("/v1/runs/nonexistent_id", headers=AUTH_HEADER)
        assert resp.status_code == 404
        data = resp.json()
        assert data["error"]["code"] == "run_not_found"


class TestOpsAndBenchmarkContract:
    """Operational and benchmark endpoint checks."""

    def test_version_endpoint(self, client: TestClient) -> None:
        """GET /v1/version returns git commit and config hashes (NFR-4)."""
        resp = client.get("/v1/version", headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert "git_commit" in data
        assert "config_hashes" in data
        assert "pinned_models" in data

    def test_spend_endpoint(self, client: TestClient) -> None:
        """GET /v1/spend returns cumulative spend against ceiling (NFR-3)."""
        resp = client.get("/v1/spend", headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert "cumulative_spend_usd" in data
        assert "ceiling_usd" in data
        assert data["ceiling_exceeded"] is False

    def test_templates_endpoint(self, client: TestClient) -> None:
        """GET /v1/templates lists templates from templates.yaml."""
        resp = client.get("/v1/templates", headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        template_ids = [t["template_id"] for t in data]
        assert "fast_cheap" in template_ids
        assert "accurate_slow" in template_ids

    def test_benchmark_job_submission(self, client: TestClient) -> None:
        """POST /v1/benchmark/jobs and GET /v1/metrics/summary."""
        Database().insert_task(
            TaskRecord(
                task_id="benchmark_task",
                domain="code_generation",
                source="mbpp",
                statement="Write a sorting function",
                split="eval",
            )
        )
        job_payload = {
            "name": "test-ablation-job",
            "task_split": "eval",
            "arms": ["vanilla_fixed", "captainagent"],
            "seeds": [1],
            "concurrency": 4,
        }
        resp = client.post("/v1/benchmark/jobs", json=job_payload, headers=AUTH_HEADER)
        assert resp.status_code == 200
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "queued"

        job_resp = client.get(
            f"/v1/benchmark/jobs/{data['job_id']}",
            headers=AUTH_HEADER,
        )
        assert job_resp.status_code == 200
        job = job_resp.json()
        assert job["status"] == "failed"
        assert "CaptainAgent requires the native AutoGen framework" in job["status_detail"]

        # Check metrics summary
        summary_resp = client.get("/v1/metrics/summary", headers=AUTH_HEADER)
        assert summary_resp.status_code == 200
        assert "arms" in summary_resp.json()

    def test_benchmark_job_requires_tasks_for_requested_split(
        self, client: TestClient
    ) -> None:
        """Do not invent a task count when the requested split is empty."""
        resp = client.post(
            "/v1/benchmark/jobs",
            json={
                "name": "empty-split",
                "task_split": "eval",
                "arms": ["vanilla_fixed"],
                "seeds": [1],
            },
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "validation_error"

    def test_background_benchmark_exception_is_reported_as_failed(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from oasis.eval.runner import BenchmarkRunner

        Database().insert_task(
            TaskRecord(
                task_id="benchmark_failure_task",
                domain="code_generation",
                source="mbpp",
                statement="Write a sorting function",
                split="eval",
            )
        )

        async def fail_matrix(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("runner failure")

        monkeypatch.setattr(BenchmarkRunner, "run_matrix", fail_matrix)
        response = client.post(
            "/v1/benchmark/jobs",
            json={
                "name": "failing-job",
                "task_split": "eval",
                "arms": ["vanilla_fixed"],
                "seeds": [1],
            },
            headers=AUTH_HEADER,
        )
        job_id = response.json()["job_id"]

        job = client.get(f"/v1/benchmark/jobs/{job_id}", headers=AUTH_HEADER).json()
        assert job["status"] == "failed"
        assert job["failed_runs"] == 1
        assert job["status_detail"] == "execution_error: RuntimeError"


class TestStep49ServiceContracts:
    """Negative/positive contracts, history, SSE reconnect, templates, and client credential safety."""

    def test_budget_rejects_bool_zero_negative_and_extra(self, client: TestClient) -> None:
        base_budget = {
            "max_tokens": 10000,
            "max_cost_usd": 0.1,
            "max_wall_seconds": 60,
            "max_calls": 10,
        }
        bad_budgets: list[dict[str, Any]] = [
            {**base_budget, "max_tokens": True},
            {**base_budget, "max_calls": False},
            {**base_budget, "max_cost_usd": True},
            {**base_budget, "max_cost_usd": -1.0},
            {**base_budget, "max_wall_seconds": 0},
            {**base_budget, "ram_gb": 16},
        ]
        for bad in bad_budgets:
            resp = client.post(
                "/v1/runs",
                json={"statement": "Test task", "domain": "support_triage", "budget": bad},
                headers=AUTH_HEADER,
            )
            assert resp.status_code == 422, f"Expected 422 for {bad}, got {resp.status_code}"
            assert resp.json()["error"]["code"] == "validation_error"

    def test_rejects_unsupported_framework_injection_mode_and_bad_seeds(self, client: TestClient) -> None:
        budget = {"max_tokens": 10000, "max_cost_usd": 0.1, "max_wall_seconds": 60, "max_calls": 10}
        # Unsupported adapter -> 422 adapter_unsupported
        resp = client.post(
            "/v1/runs",
            json={"statement": "Run task", "domain": "support_triage", "budget": budget, "framework": "crewai"},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "adapter_unsupported"

        # Unsupported mode -> 422 validation_error
        resp = client.post(
            "/v1/runs",
            json={"statement": "Run task", "domain": "support_triage", "budget": budget, "mode": "fake"},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "validation_error"

        # Unsupported injection on /v1/runs -> 422 validation_error
        resp = client.post(
            "/v1/runs",
            json={
                "statement": "Run task", "domain": "support_triage", "budget": budget,
                "injection": {"enabled": True, "rate": 0.5, "types": ["topical_drift"]},
            },
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "validation_error"

        # Blank statement & duplicate/bool seeds rejected.
        assert client.post(
            "/v1/estimate", json={"statement": "   ", "domain": "support_triage"}, headers=AUTH_HEADER,
        ).status_code == 422
        assert client.post(
            "/v1/runs", json={"statement": "   ", "domain": "support_triage", "budget": budget}, headers=AUTH_HEADER,
        ).status_code == 422
        for bad_seeds in ([1, 1], [0], [True]):
            resp = client.post(
                "/v1/benchmark/jobs",
                json={"name": "bad-seeds", "arms": ["vanilla_fixed"], "seeds": bad_seeds},
                headers=AUTH_HEADER,
            )
            assert resp.status_code == 422

    def test_history_endpoint_and_real_template_metadata(self, client: TestClient) -> None:
        from oasis.db.models import AgentInstanceRecord, RunRecord, ScoreRecord

        db = Database()
        db.insert_task(TaskRecord(
            task_id="hist-t1", domain="support_triage", source="authored",
            statement="Classify outage.", split="eval",
        ))
        db.create_run(RunRecord(
            run_id="hist-r1", task_id="hist-t1", arm="vanilla_fixed", seed=1,
            framework="langgraph", mode="replay", status="completed",
            total_cost_usd=0.04, total_tokens=100, quality_composite=0.8,
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 60, "max_calls": 10},
            started_at="2026-10-01T00:00:00Z",
        ))
        db.create_run(RunRecord(
            run_id="hist-r2", task_id="hist-t1", arm="full", seed=2,
            framework="langgraph", mode="replay", status="failed",
            total_cost_usd=0.02, total_tokens=50,
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 60, "max_calls": 10},
            started_at="2026-10-02T00:00:00Z",
        ))
        db.insert_agent_instance(AgentInstanceRecord(
            agent_id="ag-1", run_id="hist-r1", role="generalist", template_id="fast_cheap",
            model="gpt-4o-mini-2024-07-18", temperature=0.2, active_from_step=1,
        ))
        from oasis.db.models import AgentOutputRecord

        db.insert_agent_output(AgentOutputRecord(
            output_id="out-1", run_id="hist-r1", agent_id="ag-1", step=1,
            content="done", content_sha="a" * 64, prompt_sha="b" * 64,
        ))
        db.insert_score(ScoreRecord(
            score_id="sc-1", output_id="out-1", layer="l3_verifier",
            composite=0.9, rubric_version="code-v1",
        ))

        hist = client.get("/v1/runs", headers=AUTH_HEADER)
        assert hist.status_code == 200
        rows = hist.json()
        assert [r["run_id"] for r in rows] == ["hist-r2", "hist-r1"]
        # Fabricated final_output_ref and hardcoded judge metadata are gone.
        assert rows[0]["final_output_ref"] is None
        assert rows[0]["quality"]["judge_model"] is None
        assert rows[0]["quality"]["rubric_version"] is None
        assert rows[1]["final_output_ref"] is None
        assert rows[1]["quality"]["l3_verifier"] == 0.9
        assert rows[1]["quality"]["l2_judge"] is None

        # Filtering works and invalid status returns 422.
        only_ok = client.get("/v1/runs?status=completed&arm=vanilla_fixed", headers=AUTH_HEADER).json()
        assert [r["run_id"] for r in only_ok] == ["hist-r1"]
        assert client.get("/v1/runs?status=bogus", headers=AUTH_HEADER).status_code == 422

        # Templates return real SHA-256 prompt hashes and DB-derived mean costs (None when unused).
        tpls = {t["template_id"]: t for t in client.get("/v1/templates", headers=AUTH_HEADER).json()}
        assert len(tpls["fast_cheap"]["system_prompt_hash"]) == 64
        assert tpls["fast_cheap"]["mean_historical_cost"] == 0.04
        assert tpls["accurate_slow"]["mean_historical_cost"] is None

        # Version hashes every YAML under config/.
        ver = client.get("/v1/version", headers=AUTH_HEADER).json()
        assert "config/detection.yaml" in ver["config_hashes"] or "detection.yaml" in ver["config_hashes"]

        # Memory search returns empty list without run_id, 404 on unknown run_id; DELETE resets memory.
        assert client.get("/v1/memory/search?statement=hello", headers=AUTH_HEADER).json() == []
        assert client.get(
            "/v1/memory/search?run_id=missing&statement=hello", headers=AUTH_HEADER,
        ).status_code == 404
        assert client.delete("/v1/memory", headers=AUTH_HEADER).json() == {"deleted": 0}

    def test_live_mode_without_provider_settings_returns_503(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        budget = {"max_tokens": 10000, "max_cost_usd": 0.1, "max_wall_seconds": 60, "max_calls": 10}
        resp = client.post(
            "/v1/runs",
            json={"statement": "Live task", "domain": "support_triage", "budget": budget, "mode": "live"},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "live_configuration_required"
        plan_crew = client.post(
            "/v1/plan",
            json={"statement": "Plan task", "domain": "support_triage", "budget": budget, "framework": "crewai"},
            headers=AUTH_HEADER,
        )
        assert plan_crew.status_code == 422
        assert plan_crew.json()["error"]["code"] == "adapter_unsupported"

    def test_sse_ordering_ids_terminal_and_recovered_job_failure_status(self, client: TestClient) -> None:
        from oasis.db.models import (
            AgentInstanceRecord,
            AgentOutputRecord,
            BudgetEventRecord,
            ReplacementEventRecord,
            RunRecord,
            ScoreRecord,
        )

        db = Database()
        db.insert_task(TaskRecord(
            task_id="sse-t1", domain="support_triage", source="authored",
            statement="Check SSE ordering.", split="eval",
        ))
        db.create_run(RunRecord(
            run_id="sse-r1", task_id="sse-t1", job_id="rec-job", arm="full", seed=1,
            framework="langgraph", mode="replay", status="failed",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 60, "max_calls": 10},
            started_at="2026-10-03T00:00:00Z",
        ))
        db.insert_agent_instance(AgentInstanceRecord(
            agent_id="sse-a1", run_id="sse-r1", role="generalist", template_id="fast_cheap",
            model="gpt-4o-mini-2024-07-18", temperature=0.2, active_from_step=1,
        ))
        db.insert_agent_output(AgentOutputRecord(
            output_id="sse-o1", run_id="sse-r1", agent_id="sse-a1", step=1,
            content="out", content_sha="c" * 64, prompt_sha="d" * 64,
        ))
        db.insert_budget_event(BudgetEventRecord(
            event_id="be-1", run_id="sse-r1", step=1, dimension="tokens",
            action="allow", projected=10.0, remaining=990.0,
            justification="Within budget.", created_at="2026-10-03T00:00:01Z",
        ))
        db.insert_score(ScoreRecord(
            score_id="ss-1", output_id="sse-o1", layer="l1_embed", composite=0.4,
        ))
        db.insert_replacement_event(ReplacementEventRecord(
            event_id="re-1", run_id="sse-r1", output_id="sse-o1", step=1,
            out_agent_id="sse-a1", outcome="denied_budget", template_id="accurate_slow",
            trigger_dimension="composite", handoff_tokens=500, justification="Budget exhausted.",
        ))

        resp = client.get("/v1/runs/sse-r1/events", headers=AUTH_HEADER)
        assert resp.status_code == 200
        body = resp.text
        assert "event: budget_event\n" in body and "id: budget:be-1" in body
        assert "event: score_computed\n" in body and "id: score:ss-1" in body
        assert "event: replacement_denied\n" in body and "id: replacement:re-1:denied_budget:" in body
        assert "event: run_completed\n" in body and "id: run:sse-r1:completed:failed" in body

        # Recovered benchmark job with a failed run reports failed (not completed).
        job = client.get("/v1/benchmark/jobs/rec-job", headers=AUTH_HEADER).json()
        assert job["status"] == "failed"
        assert job["failed_runs"] == 1

    def test_frontend_client_contains_no_provider_credentials(self) -> None:
        from oasis.gateway.jsonl_sink import scan_secrets

        frontend_dir = Path(__file__).resolve().parents[3] / "frontend"
        frontend_src = frontend_dir / "src"
        assert frontend_src.exists()
        assert scan_secrets(frontend_src) == []
        targets = [*frontend_src.rglob("*"), *(p for p in frontend_dir.glob("*") if p.is_file())]
        for path in targets:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for forbidden in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN"):
                assert forbidden not in text, f"Forbidden provider credential ref {forbidden} in {path}"

    @pytest.mark.asyncio
    async def test_live_sse_deduplicates_replayed_ids_and_cancel_reconciles_db(
        self, client: TestClient,
    ) -> None:
        from oasis.api.routes_runs import broadcast_run_event, stream_run_events
        from oasis.db.models import BudgetEventRecord, RunRecord

        db = Database()
        db.insert_task(TaskRecord(
            task_id="live-sse-t1", domain="support_triage", source="authored",
            statement="Reconnect test.", split="eval",
        ))
        db.create_run(RunRecord(
            run_id="live-sse-r1", task_id="live-sse-t1", arm="single_agent", seed=1,
            framework="langgraph", mode="replay", status="running",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 60, "max_calls": 10},
            started_at="2026-10-04T00:00:00Z",
        ))
        db.insert_budget_event(BudgetEventRecord(
            event_id="be-dup", run_id="live-sse-r1", step=1, dimension="tokens",
            action="allow", projected=5.0, remaining=995.0,
            justification="Initial check.", created_at="2026-10-04T00:00:01Z",
        ))

        response = await stream_run_events("live-sse-r1")
        iterator = response.body_iterator
        # First chunk is the replayed budget_event.
        first = await iterator.__anext__()
        first_text = first.decode() if isinstance(first, bytes) else first
        assert "event: budget_event" in first_text and "id: budget:be-dup" in first_text

        # Queue the exact same replayed event ID (must be deduplicated), a fresh score, and run_completed.
        broadcast_run_event("live-sse-r1", "budget_event", {"event_id": "be-dup", "action": "allow"})
        broadcast_run_event("live-sse-r1", "score_computed", {"score_id": "sc-live", "composite": 0.7})
        broadcast_run_event("live-sse-r1", "run_completed", {"run_id": "live-sse-r1", "status": "cancelled"})

        rest: list[str] = []
        async for chunk in iterator:
            rest.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        combined = first_text + "".join(rest)
        assert combined.count("id: budget:be-dup") == 1
        assert "id: score:sc-live" in combined
        assert "id: run:live-sse-r1:completed:cancelled" in combined

        # Cancelling a queued run commits cancelled to DB and repeated cancel is idempotent.
        db.create_run(RunRecord(
            run_id="cancel-q1", task_id="live-sse-t1", arm="single_agent", seed=2,
            framework="langgraph", mode="replay", status="queued",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 60, "max_calls": 10},
        ))
        c1 = client.post("/v1/runs/cancel-q1/cancel", headers=AUTH_HEADER)
        c2 = client.post("/v1/runs/cancel-q1/cancel", headers=AUTH_HEADER)
        assert c1.status_code == 200 and c1.json() == {"run_id": "cancel-q1", "status": "cancelled"}
        assert c2.status_code == 200 and c2.json() == {"run_id": "cancel-q1", "status": "cancelled"}
        stored = db.get_run("cancel-q1")
        assert stored is not None and stored.status == "cancelled"
        assert client.post("/v1/runs/does-not-exist/cancel", headers=AUTH_HEADER).status_code == 404
