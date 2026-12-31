"""Unit and SQLite integration tests for denominator integrity and mutation funnel (Step 42)."""

from __future__ import annotations

from pathlib import Path

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import (
    AgentInstanceRecord,
    AgentOutputRecord,
    Database,
    DetectionRecord,
    InjectedFailureRecord,
    RunRecord,
    TaskRecord,
)
from oasis.eval.injection.denominators import (
    DetectionObservation,
    LayerCounts,
    MutationFunnel,
    build_denominator_report,
    observations_from_db,
    observations_from_match,
)
from oasis.eval.injection.detection import (
    DetectionConfig,
    LayerObservation,
    match_detections,
)
from oasis.eval.injection.injector import InjectionResult
from oasis.eval.injection.taxonomy import FailureType, InjectedFailure, Severity
from oasis.opportunities import Opportunity


class TestMutationFunnel:
    def test_tracks_disabled_not_sampled_attempted_eligible_and_succeeded(self) -> None:
        opp = Opportunity(1, "t1", "worker", 1)
        results = [
            InjectionResult("a", None, opp, 0.2, "disabled"),
            InjectionResult("b", None, opp, 0.9, "not_sampled"),
            InjectionResult("c", None, opp, 0.1, "too_short"),
            InjectionResult("d", None, opp, 0.1, "no_applicable_type"),
            InjectionResult("e", None, opp, 0.1, "mutation_unavailable"),
            InjectionResult("f", None, opp, 0.1, "injected"),
        ]
        funnel = MutationFunnel.from_results(results)
        assert funnel.total_outputs == 6
        assert funnel.attempted == 4
        assert funnel.eligible == 2
        assert funnel.succeeded == 1
        assert funnel.success_rate == pytest.approx(0.5)

    def test_rejects_bad_counts_and_unknown_status(self) -> None:
        with pytest.raises(ValueError, match="do not sum"):
            MutationFunnel(
                total_outputs=5, disabled=0, not_sampled=0, gated_min_tokens=0,
                no_applicable_type=0, mutation_unavailable=0, succeeded=1,
            )
        with pytest.raises(ValueError, match="non-negative integer"):
            MutationFunnel(
                total_outputs=True, disabled=0, not_sampled=0, gated_min_tokens=0,  # type: ignore[arg-type]
                no_applicable_type=0, mutation_unavailable=0, succeeded=1,
            )
        opp = Opportunity(1, "t1", "worker", 1)
        with pytest.raises(ValueError, match="Unknown InjectionResult status"):
            MutationFunnel.from_results([InjectionResult("x", None, opp, 0.1, "mystery")])

    def test_empty_and_zero_eligible_funnels_return_none_success_rate(self) -> None:
        empty = MutationFunnel.from_results([])
        assert empty.total_outputs == 0 and empty.eligible == 0 and empty.success_rate is None
        opp = Opportunity(1, "t1", "worker", 1)
        short_only = MutationFunnel.from_results([InjectionResult("x", None, opp, 0.1, "too_short")])
        assert short_only.attempted == 1 and short_only.eligible == 0 and short_only.success_rate is None


class TestStratifiedDenominatorReport:
    def test_all_18_cells_empty_undefined_and_distinct_statuses(self) -> None:
        obs = [
            DetectionObservation("job_1", "oasis", "l1_embed", "i1", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "detected"),
            DetectionObservation("job_1", "oasis", "l1_embed", "i2", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "missed"),
            DetectionObservation("job_1", "oasis", "l1_embed", "i3", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "unevaluated"),
            DetectionObservation("job_1", "oasis", "l1_embed", "i4", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "failed"),
            DetectionObservation("job_1", "oasis", "l1_embed", "i5", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "inapplicable"),
            DetectionObservation("job_2", "drift_only", "l1_embed", "i6", FailureType.TOPICAL_DRIFT, Severity.GROSS, "detected"),
        ]
        report = build_denominator_report(obs)
        # Two (job, detector, layer) strata x 18 cells each = 36 cells.
        assert len(report.cells) == 36

        cell = report.cells[("job_1", "oasis", "l1_embed", FailureType.NUMERIC_PERTURB, Severity.SUBTLE)]
        assert cell.n_injections == 5
        assert cell.counts == LayerCounts(detected=1, missed=1, unevaluated=1, inapplicable=1, failed=1)
        # Evaluated recall uses only detected + missed (1 / 2 = 0.5).
        assert cell.recall == pytest.approx(0.5)
        # Lower-bound recall counts unevaluated and failed as misses (1 / 4 = 0.25), excluding inapplicable.
        assert cell.lower_bound_recall == pytest.approx(0.25)

        empty = report.cells[("job_1", "oasis", "l1_embed", FailureType.SILENT_TRUNCATION, Severity.MODERATE)]
        assert empty.n_injections == 0
        assert empty.recall is None
        assert empty.lower_bound_recall is None

        # Optional overall per stratum matches the exact disaggregated counts.
        assert report.overall_by_stratum[("job_1", "oasis", "l1_embed")] == cell.counts
        assert report.overall_by_stratum[("job_2", "drift_only", "l1_embed")].recall == pytest.approx(1.0)
        assert LayerCounts(unevaluated=1).recall is None
        assert LayerCounts(unevaluated=1).lower_bound_recall == pytest.approx(0.0)
        assert LayerCounts(inapplicable=1).recall is None
        assert LayerCounts(inapplicable=1).lower_bound_recall is None

    def test_rejects_false_string_unknown_status_and_duplicates(self) -> None:
        with pytest.raises(ValueError, match="observation must be one of"):
            DetectionObservation("j", "d", "l1_embed", "i1", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "false")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="observation must be one of"):
            DetectionObservation("j", "d", "l1_embed", "i1", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown layer"):
            DetectionObservation("j", "d", "bogus", "i1", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "missed")
        one = DetectionObservation("j", "d", "l1_embed", "i1", FailureType.NUMERIC_PERTURB, Severity.SUBTLE, "missed")
        with pytest.raises(ValueError, match="Duplicate observation"):
            build_denominator_report([one, one])
        with pytest.raises(ValueError, match="Invalid stratum"):
            build_denominator_report([], strata=[("j", "d", "bogus")])

    def test_observations_from_db_fails_closed_on_missing_layer_row(self, tmp_path: Path) -> None:
        db_path = tmp_path / "den.db"
        apply_migrations(db_path)
        db = Database(db_path)
        db.insert_task(TaskRecord(
            task_id="t1", domain="support_triage", split="eval", source="authored", statement="hi",
        ))
        db.create_run(RunRecord(
            run_id="r1", task_id="t1", job_id="job_a", arm="monitor_only", seed=1,
            framework="langgraph", mode="live",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 30, "max_calls": 5},
            status="completed",
        ))
        db.insert_agent_instance(AgentInstanceRecord(
            agent_id="a1", run_id="r1", role="researcher", role_slot="researcher",
            template_id="fast_cheap", model="gpt-4o-mini-2024-07-18", temperature=0.2, active_from_step=1,
        ))
        db.insert_agent_output(AgentOutputRecord(
            output_id="o1", run_id="r1", agent_id="a1", step=1,
            content="out", content_sha="0" * 64, prompt_sha="0" * 64,
        ))
        db.insert_injected_failure(InjectedFailureRecord(
            inj_id="inj_1", run_id="r1", output_id="o1", agent_id="a1", step=1,
            failure_type="numeric_perturb", severity="subtle",
        ))
        db.insert_detection(DetectionRecord(inj_id="inj_1", layer="l1_embed", observation="missed", step=1))

        # Missing l2_judge and l3_verifier must fail closed.
        with pytest.raises(ValueError, match="Missing persisted detection observations"):
            observations_from_db(db, job_id="job_a")

        db.insert_detection(DetectionRecord(inj_id="inj_1", layer="l2_judge", observation="unevaluated", step=None))
        db.insert_detection(DetectionRecord(inj_id="inj_1", layer="l3_verifier", observation="inapplicable", step=None))
        loaded = observations_from_db(db, job_id="job_a")
        report = build_denominator_report(loaded)
        assert len(report.cells) == 54  # 3 layers x 18 cells
        assert report.overall_by_stratum[("job_a", "oasis", "l1_embed")].missed == 1
        assert report.overall_by_stratum[("job_a", "oasis", "l2_judge")].unevaluated == 1
        assert report.overall_by_stratum[("job_a", "oasis", "l3_verifier")].inapplicable == 1

        # Superseded retry_of_run_id runs are excluded from default denominators.
        db.create_run(RunRecord(
            run_id="r2", task_id="t1", job_id="job_a", arm="monitor_only", seed=1,
            framework="langgraph", mode="live", retry_of_run_id="r1",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 30, "max_calls": 5},
            status="completed",
        ))
        db.insert_agent_instance(AgentInstanceRecord(
            agent_id="a2", run_id="r2", role="researcher", role_slot="researcher",
            template_id="fast_cheap", model="gpt-4o-mini-2024-07-18", temperature=0.2, active_from_step=1,
        ))
        db.insert_agent_output(AgentOutputRecord(
            output_id="o2", run_id="r2", agent_id="a2", step=1,
            content="out2", content_sha="1" * 64, prompt_sha="1" * 64,
        ))
        db.insert_injected_failure(InjectedFailureRecord(
            inj_id="inj_2", run_id="r2", output_id="o2", agent_id="a2", step=1,
            failure_type="numeric_perturb", severity="subtle",
        ))
        for layer, obs_status in (("l1_embed", "detected"), ("l2_judge", "missed"), ("l3_verifier", "inapplicable")):
            db.insert_detection(DetectionRecord(inj_id="inj_2", layer=layer, observation=obs_status, step=1))

        active_only = observations_from_db(db, job_id="job_a")
        assert {row.inj_id for row in active_only} == {"inj_2"}
        all_attempts = observations_from_db(db, job_id="job_a", include_superseded=True)
        assert {row.inj_id for row in all_attempts} == {"inj_1", "inj_2"}

        # Two unlinked active attempts for the same cell fail closed.
        db.create_run(RunRecord(
            run_id="r3", task_id="t1", job_id="job_a", arm="monitor_only", seed=1,
            framework="langgraph", mode="live",
            budget_json={"max_tokens": 1000, "max_cost_usd": 1.0, "max_wall_seconds": 30, "max_calls": 5},
            status="completed",
        ))
        with pytest.raises(ValueError, match="Duplicate active attempts"):
            observations_from_db(db, job_id="job_a")

    def test_observations_from_match_stratifies_layers_flags_and_references(self) -> None:
        cfg = DetectionConfig.model_validate({
            "version": "detection-v1",
            "layer_match_window_steps": 0,
            "flag_match_window_steps": 0,
            "random_flag_rate": 0.5,
            "drift_only_threshold": 0.5,
            "layer_thresholds": {"l1_embed": 0.5, "l2_judge": 0.5, "l3_verifier": 0.5},
        })
        opp = Opportunity(1, "t1", "a", 1)
        inj = InjectedFailure(
            inj_id="inj_m", run_id="r1", agent_id="a", step=1, output_id="o1",
            failure_type=FailureType.TOPICAL_DRIFT, severity=Severity.GROSS,
        )
        obs = [
            LayerObservation("o1", "a", "a", 1, opp, "l1_embed", 0.2, True),
            LayerObservation("o1", "a", "a", 1, opp, "l2_judge", None, False),
            LayerObservation("o1", "a", "a", 1, opp, "l3_verifier", None, False, applicable=False),
        ]
        result = match_detections([inj], obs, cfg, flagged_outputs={"o1"})
        rows = observations_from_match([inj], result, job_id="job_m")
        report = build_denominator_report(rows)
        assert report.overall_by_stratum[("job_m", "oasis", "l1_embed")].detected == 1
        assert report.overall_by_stratum[("job_m", "oasis", "l2_judge")].unevaluated == 1
        assert report.overall_by_stratum[("job_m", "oasis", "l3_verifier")].inapplicable == 1
        assert report.overall_by_stratum[("job_m", "oasis", "flag")].detected == 1
        assert report.overall_by_stratum[("job_m", "drift_only", "l1_embed")].detected == 1
        assert ("job_m", "random_flag", "reference") in report.overall_by_stratum
