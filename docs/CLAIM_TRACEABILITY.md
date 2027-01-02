# OASIS — Requirements, ADR, and Hypothesis Traceability Matrix (Step 66)

This document reconciles every product requirement (`FR-1`–`FR-30`, `NFR-1`–`NFR-7`), architectural decision (`ADR-001`–`ADR-017`), and research hypothesis (`H1`–`H6`) against the actual codebase, automated tests, and measured evidence on `main`.

> **Research-integrity rule:** Offline `FakeLLM` runs verify engineering invariants, accounting, and reproducibility — **never** empirical hypotheses. All empirical claims (`H1`–`H6`, human judge agreement, live cost savings) remain **Pending Live Study (Steps 54–62)**. Fabricated placeholder figures previously in `paper/sections/05_evaluation_results.md`, `06_discussion_conclusion.md`, and `paper/tables/table{2,3}_*.tex` have been removed.

## 1. Functional Requirements (`FR-1`–`FR-30`)

| ID | Priority | Owner | Status | Code & Primary Verification |
|---|---|---|---|---|
| **FR-1** | M | TCE | Verified (offline) | `src/oasis/tce/heuristic.py` · `tests/unit/tce/test_heuristic.py` |
| **FR-2** | M | TCE | Verified (offline) | `src/oasis/tce/types.py`, `src/oasis/api/routes_estimate.py` · `tests/unit/tce/test_types.py`, `tests/contract/api/test_api_contract.py` |
| **FR-3** | M | TCE / Bench | Verified (offline) | `config/complexity.yaml`, `src/oasis/bench/population.py` · `tests/unit/tce/test_config.py`, `tests/invariant/bench/test_leakage.py`, `tests/invariant/bench/test_population.py` |
| **FR-4** | S | TCE | Verified (offline) | `src/oasis/tce/llm_planner.py` · `tests/unit/tce/test_llm_planner.py`, `tests/integration/tce/test_estimator_integration.py` |
| **FR-5** | M | RBE | Verified (offline) | `src/oasis/rbe/budget.py`, `src/oasis/api/schemas.py` · `tests/contract/rbe/test_budget_schema.py`, `tests/contract/api/test_api_contract.py` |
| **FR-6** | M | RBE | Verified (offline) | `src/oasis/rbe/reducer.py` · `tests/unit/rbe/test_reducer.py`, `tests/unit/rbe/test_rbe_reducer.py` |
| **FR-7** | M | RBE / GW | Verified (offline) | `src/oasis/gateway/litellm_hooks.py`, `src/oasis/rbe/admission.py` · `tests/invariant/rbe/test_call_count_reconciliation.py`, `tests/invariant/rbe/test_rbe_invariants.py` |
| **FR-8** | M | RBE | Verified (offline) | `src/oasis/rbe/admission.py` · `tests/integration/rbe/test_halt_behavior.py`, `tests/integration/eval/test_demo_workflows_and_recovery.py` |
| **FR-9** | M | RBE / GW | Verified (offline) | `src/oasis/gateway/litellm_hooks.py` · `tests/invariant/rbe/test_supervision_accounting.py`, `tests/integration/eval/test_offline_rehearsal.py` |
| **FR-10** | **C** | RBE | **Optional (not implemented / deferred)** | Three-point budget sweep is marked priority `C` (could) in `docs/REQUIREMENTS.md` and remains deferred unless explicitly approved |
| **FR-11** | M | RTPM | Verified (offline) | `src/oasis/rtpm/l1_embed.py`, `src/oasis/rtpm/embedder.py` · `tests/unit/rtpm/test_rtpm_l1_embed.py` |
| **FR-12** | M | RTPM | Verified (offline) | `src/oasis/rtpm/escalation.py`, `src/oasis/rtpm/l2_judge.py` · `tests/unit/rtpm/test_rtpm_escalation.py`, `tests/integration/rtpm/test_l2_judge.py` |
| **FR-13** | M | RTPM | Verified (offline) | `src/oasis/rtpm/l3_verifiers/` · `tests/unit/rtpm/test_pytest_verifier.py`, `tests/unit/rtpm/test_numeric_consistency.py`, `tests/unit/rtpm/test_citation_resolve.py`, `tests/integration/eval/test_code_sandbox.py` |
| **FR-14** | M | RTPM | Verified (offline) | `src/oasis/rtpm/rolling_window.py` · `tests/unit/rtpm/test_rtpm_rolling_window.py` |
| **FR-15** | M | RTPM / DB | Verified (offline) | `src/oasis/rtpm/scores.py`, `src/oasis/db/models.py` · `tests/unit/rtpm/test_rtpm_scores.py`, `tests/unit/rtpm/test_scoring_contract.py`, `tests/contract/db/test_database_contract.py` |
| **FR-16** | M | RE | Verified (offline) | `src/oasis/replacement/selector.py` · `tests/unit/replacement/test_replacement_selector.py` |
| **FR-17** | M | RE / RBE | Verified (offline) | `src/oasis/replacement/engine.py` · `tests/integration/replacement/test_replacement_integration.py`, `tests/integration/eval/test_supervisor_acceptance.py`, `tests/integration/eval/test_demo_workflows_and_recovery.py` |
| **FR-18** | M | RE / Adapters | Verified (offline) | `src/oasis/adapters/langgraph_adapter.py` · `tests/integration/adapters/test_langgraph_midrun_swap.py` |
| **FR-19** | S | RE / Adapters | Verified (offline) | `src/oasis/adapters/autogen_adapter.py`, `src/oasis/adapters/crewai_stub.py` · `tests/contract/adapters/test_contract_shared.py`, `tests/integration/adapters/test_autogen_boundary_swap.py` |
| **FR-20** | M | RE | Verified (offline) | `src/oasis/replacement/engine.py` · `tests/unit/replacement/test_replacement_engine.py` |
| **FR-21** | M | CM | Verified (offline) | `src/oasis/cm/` · `tests/integration/cm/test_cm_integration.py`, `tests/integration/eval/test_demo_workflows_and_recovery.py` |
| **FR-22** | M | CM | Verified (offline) | `src/oasis/cm/` · `tests/unit/cm/test_cm_store_and_retrieval.py` |
| **FR-23** | M | CM | Verified (offline) | `src/oasis/cm/` · `tests/integration/cm/test_session_isolation.py`, `tests/integration/eval/test_resumable_jobs.py` |
| **FR-24** | M | XAI | Verified (offline) | `src/oasis/xai/decision_log.py` · `tests/invariant/rbe/test_decision_log_completeness.py`, `tests/unit/test_decision_log.py` |
| **FR-25** | M | API / UI | Verified (offline + local browser QA) | `src/oasis/api/`, `frontend/src/` · `tests/contract/api/test_api_contract.py`, `tests/contract/db/test_event_contracts.py`, `frontend/src/App.test.tsx` (plus Step 50 live browser QA) |
| **FR-26** | M | Eval | Verified (offline) | `src/oasis/eval/runner.py`, `src/oasis/eval/jobs.py`, `src/oasis/eval/rehearsal.py` · `tests/integration/eval/test_offline_rehearsal.py`, `tests/integration/eval/test_mechanism_conditions.py` |
| **FR-27** | M | Eval | Verified (offline) | `src/oasis/eval/oracle_sweep.py` · `tests/unit/eval/test_oracle_sweep.py`, `tests/integration/eval/test_oracle_runner.py`, `tests/integration/eval/test_oracle_sweep_integration.py` |
| **FR-28** | M | Eval | Verified (offline) | `src/oasis/eval/injection/` · `tests/unit/eval/injection/test_injector.py`, `tests/unit/eval/injection/test_mutators.py`, `tests/integration/eval/test_blinded_detection.py` |
| **FR-29** | M | Eval | Verified (offline) | `src/oasis/eval/stats.py` · `tests/unit/eval/test_stats.py` |
| **FR-30** | M | Eval / GW | Verified (offline) | `src/oasis/eval/runner.py`, `src/oasis/gateway/jsonl_sink.py` · `tests/invariant/eval/test_replay_purity.py`, `tests/integration/eval/test_exact_replay.py` |

## 2. Non-Functional Requirements (`NFR-1`–`NFR-7`)

| ID | Priority | Status | Evidence / Notes |
|---|---|---|---|
| **NFR-1** | M | Verified (stub embedder) | `src/oasis/eval/overhead.py` · `tests/performance/test_overhead_protocol.py`. Measured 50-repeat median (`deterministic_stub` embedder): `108.32 ms` baseline / `410.46 ms` worst-case (`< 500 ms` compute limit). Live provider judge latency and MiniLM startup weight load are reported separately. |
| **NFR-2** | M | Verified | Runs CPU-only with no GPU; offline Docker Compose verified locally (`api` + `dashboard` both healthy). |
| **NFR-3** | M | Verified (offline) | `src/oasis/db/spend.py`, `src/oasis/gateway/live.py` · `tests/unit/rbe/test_cost_ceilings.py`, `tests/integration/eval/test_spend_safety.py`, `tests/unit/gateway/test_gemini_live.py`. Global ceiling + 120% kill switch (exit `70`). Live billing receipts pending Step 54. |
| **NFR-4** | M | Verified (offline) | `src/oasis/eval/manifest.py` · `tests/unit/eval/test_manifests.py`, `tests/invariant/bench/test_manifest_determinism.py`. Schema v2 manifest captures git state, config hashes, lockfile hash, versions, seeds, provenance. |
| **NFR-5** | M | Verified (offline) | `src/oasis/gateway/litellm_hooks.py`, `src/oasis/gateway/live.py` · `tests/unit/gateway/test_model_pinning.py`, `tests/unit/gateway/test_gemini_live.py`. Rejects `latest` and unpinned aliases (including unpinned `gemini/gemini-2.5-flash`). |
| **NFR-6** | S | Verified (offline) | `src/oasis/gateway/jsonl_sink.py` · `tests/invariant/gateway/test_scrub_full_pipeline.py`, `tests/integration/eval/test_exact_replay.py`. Scrubs keys/secrets; does **not** scrub task prompt/response content. |
| **NFR-7** | M | Verified (offline) | `tests/invariant/adapters/test_adapter_isolation.py`. Gemini provider support added strictly inside `src/oasis/gateway/` with zero changes to `tce/`, `rbe/`, `rtpm/`, `replacement/`, or `cm/`. |

## 3. Architecture Decision Records (`ADR-001`–`ADR-017`)

| ADR | Summary | Status |
|---|---|---|
| **ADR-001** | Reposition contribution around mechanism interaction | Active (`config/experiment_design.yaml`, `tests/invariant/eval/test_study_design.py`) |
| **ADR-002** | Remove GPU/RAM as budget dimensions | Enforced (`FR-5`, `tests/contract/rbe/test_budget_schema.py`) |
| **ADR-003** | Enforce budget at LLM gateway, not framework API | Enforced (`FR-7`, `src/oasis/gateway/litellm_hooks.py`) |
| **ADR-004** | Runtime admission control, not pre-execution guarantee | Enforced (`src/oasis/rbe/admission.py`) |
| **ADR-005** | Three-layer output scoring (L1/L2/L3) | Enforced (`FR-11`–`FR-15`) |
| **ADR-006** | Count supervision cost against shared budget | Enforced (`FR-9`, `tests/invariant/rbe/test_supervision_accounting.py`) |
| **ADR-007** | Replacement negotiates with RBE; denials logged | Enforced (`FR-17`, `replacement_denied_budget`) |
| **ADR-008** | Deep LangGraph, shallow AutoGen, CrewAI stub | Enforced (`FR-18`–`FR-19`, `tests/contract/adapters/test_crewai_stub.py`) |
| **ADR-009** | Drop Redis; single process + SQLite WAL | Enforced (`docker-compose.yml`, `src/oasis/db/migrate.py`) |
| **ADR-010** | Drop FAISS; exact cosine k-NN | Enforced (`FR-22`, `src/oasis/cm/`) |
| **ADR-011** | Ground truth via oracle team-size sweep | Ready (`FR-27`, `src/oasis/eval/oracle_sweep.py`; live sweep pending Step 58) |
| **ADR-012** | Include adaptive baseline (`captainagent`) | Ready (`tests/integration/eval/test_mechanism_conditions.py`) |
| **ADR-013** | Human judge validation with preregistered thresholds | Protocol ready (`docs/JUDGE_VALIDATION.md`, `tests/unit/eval/test_judge_validation.py`; human labeling pending Step 56) |
| **ADR-014** | Six-type failure taxonomy with severity disaggregation | Ready (`src/oasis/eval/injection/denominators.py`, `tests/unit/eval/injection/test_denominators.py`; live run pending Step 60) |
| **ADR-015** | Reproducibility by recording (replay cache), not re-generation | Enforced (`FR-30`, `src/oasis/gateway/jsonl_sink.py`) |
| **ADR-016** | Feature freeze; dashboard last | Complete (offline demo packaged in Steps 50, 63, 64) |
| **ADR-017** | Venue planning note (process decision) | Process ADR — no code test required |

## 4. Research Hypotheses (`H1`–`H6`)

| ID | Statement | Current Status |
|---|---|---|
| **H1** | Within 5% of best-observed quality using fewer agents than fixed baseline | **Pending Live Study** (Steps 58–59, 62) |
| **H2** | ≥90% of runs finish inside all four declared budget dimensions | **Pending Live Study** (Step 59, 62; enforcement logic verified offline) |
| **H3** | Disaggregated injected-failure recall (reported per type × severity, never aggregate-only) vs random & drift-only | **Pending Live Study** (Step 60, 62; denominator pipeline verified offline) |
| **H4** | Post-replacement quality delta vs cost delta compared to paired `tce_rbe_monitor` arm | **Pending Live Study** (Step 59, 62) |
| **H5** | Warm memory-seeded runs vs cold estimates (order-shuffled, isolated sessions) | **Pending Live Study** (Step 61, 62; H5 isolation verified offline) |
| **H6** | `< 500 ms` supervisor compute and `< 15%` supervision token share | Compute: verified with `deterministic_stub` (`108.32 ms` / `410.46 ms`). Token share: **`not_evaluated_non_live`** (pending live runs) |

## 5. Remaining Limitations & Operational Risks

1. **No live empirical data yet:** Steps 54–62 require an active pinned Gemini (or OpenAI) model ID, approved quotas/terms, and Step 56 human labeling (`150` outputs).
2. **Gemini live path untested against real API:** `src/oasis/gateway/live.py` passed offline mocked tests; run a single-task smoke check first before any pilot matrix (`docs/PILOT_APPROVAL.md`).
3. **Free-tier data terms & rate limits:** Verify Google AI Studio free-tier retention/training terms and RPM/RPD quotas before sending task prompts.
4. **Placeholder content scrubbing:** `scan_secrets()` removes API keys/secrets only — never raw prompt/response text. Do not ingest private/PII data.
5. **Single-writer SQLite WAL & static dev auth:** Intended for local research/demo (`concurrency <= 8`, localhost only), not multi-tenant production hosting.
6. **Non-blocking LangGraph warning:** `Deserializing unregistered type oasis.opportunities.Opportunity from checkpoint` appears during LangGraph checkpoint deserialization.

## 6. Scripted Offline Viva & Demonstration Outline

Follow [docs/DEMO_GUIDE.md](DEMO_GUIDE.md) step by step (~10 minutes, zero API key):

1. Start stack: `docker compose up --build` → show `GET /healthz` (`database`, `spacy_model`, `sentence_transformers` all `true`).
2. Open `http://localhost:5173` → show persisted `data/demo.db` runs (`full` completed, `rbe_rtpm_re` completed, `vanilla_fixed` `halted_budget`), keeping `data/oasis.db` untouched (`100` frozen benchmark tasks).
3. Inspect one run's decision log (`GET /v1/runs/<RUN_ID>/decisions`), separate L1/L2/L3 score layers, and provenance badge (`synthetic`).
4. Run `pytest -q tests/invariant/` to prove zero network calls on replay, non-empty justifications, call-count reconciliation, and adapter isolation.
5. Point reviewers to `docs/CLAIM_TRACEABILITY.md` and `paper/sections/05_evaluation_results.md` to show honest separation between verified engineering claims and pending live empirical hypotheses.
