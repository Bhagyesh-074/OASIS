# OASIS integration review

This record covers the changes between the original baseline `c11735d` and `main` at `c7c082f`, plus the outstanding benchmark and planner work. The file lists use each branch's merge base. The test paths identify checks for integration. This review covers source and history. Step 03 establishes execution results.

## Branch history

| Branch | Tip | Merge base with main | PR and disposition |
|---|---|---|---|
| main | c7c082f | c7c082f | Keep as the integration base. |
| chore/01-workspace-recovery | 229e25e | 229e25e | #12 merged into main. Keep the root ignore rule. |
| vidish-integration | c58eb86 | c58eb86 | #11 merged f496bc2. Main also contains c4bfa94 and c58eb86 through 617b81e. Keep the resulting tree. |
| chore/deps-bench | 4e947d1 | 4e947d1 | #8 merged into main. Keep datasets and the current lock. |
| feat/oracle-sweep | 680b441 | 680b441 | #7 merged into main. Keep the sweep and its tests. |
| feat/bench-ingest | f7b767e | 3efc150 | #3 integrated 3efc150. The later context merge is included in the benchmark chain below. |
| feat/bench-hotpotqa-context | 7494da4 | 3efc150 | #5 added c5d1c6c to bench-ingest. The branch now includes #6. |
| feat/bench-authored | 575699b | 3efc150 | #6 added b8df285 to bench-hotpotqa-context. The branch now includes #9. |
| feat/bench-real-ingest | b91ad21 | 3efc150 | #9 added 266e131 to bench-authored. This tip contains the entire benchmark chain, including #10. |
| feat/bench-freeze | d7d4232 | 3efc150 | #10 merged into bench-real-ingest. Its files are identical to b91ad21. |
| feat/tce-config | e8ea79d | e8ea79d | #2 merged into main. Keep the configuration loader and heuristic. |
| feat/tce-heuristic | f0432eb | be47f1a | #1 integrated be47f1a into tce-config. The later merge of #4 contains the planner changes. |
| feat/tce-llm-planner | e6fb4d1 | be47f1a | #4 merged into tce-heuristic. Use this tip for the planner. |

## Integration order

1. Keep the current service, SQLite, evaluation, dashboard and CI work. Establish separate baselines before bringing in the supervisory components. Retain the existing reducer fallback for explicitly null cost and wall-time values from `1a64ec1`. Test nulls, zero values and the binding constraint alongside the logging changes.
2. Adapt the runner's Gateway construction and reducer calls together with the shared run log. The current runner inserts a TCE decision directly. Verify a single persisted decision per estimate and preserve the existing halt, cache miss and accounting tests. The estimate and memory routes return fixed similarities. Replace those values when real retrieval is wired.
3. Use the benchmark changes from `b91ad21` once. The five substantive commits cover context (`c5d1c6c`), authored data (`b8df285`), pinned ingestion (`c09be38`), removal of the HTTP shim (`899ceb8`) and HumanEval instructions (`266e131`). The manifest comes from `d7d4232`. The dependency commit `76ccb25` duplicates the files at `4e947d1`. Preserve the current pandas, SciPy and mypy settings.
4. Verify the stored manifest against the source revisions and actual task records. It declares 75 evaluation and 25 calibration tasks. Check each domain, source and split. The ingestion adapter probes module-level writers while the database exposes `Database.insert_task`. Connect that interface explicitly and test a readback. Disallow silent fixture fallback in the measured study.
5. Use the planner changes from `e6fb4d1` once. Preserve the parser and instruction-only prompt. Inject the run's Gateway and decision log instead of using the process-wide default. Run both estimators on the same fixtures and verify that context stays out of the planning prompt.
6. Reconcile the draft paper and example result artifact with measured evidence after the study. In particular, the draft reports a full-arm quality of 0.882 while the current runner blocks that arm and finalizes quality as null. Treat the figure as unverified.

Both prospective merges were checked independently with `git merge-tree --write-tree`. Each applied cleanly. The benchmark merge preserved the current dependency files. The planner merge added five paths. These checks establish Git compatibility. Runtime compatibility still needs the tests below.

## File decisions

Each row gives a source, a decision and the verification to run. Test paths refer to the corresponding source revision. The database contract test for benchmark integration comes from main. A grouped list shares a decision and verification procedure.

Source commits are listed newest first within each group. Added tests travel with the code they cover.

### Keep from c7c082f

Check with GitHub CI, Compose build and offline reproduction in step 63.

| Commits | Files |
|---|---|
| 1a64ec1 | `.github/workflows/ci.yml` |
| e6a93b5, 1a64ec1 | `Dockerfile` |
| c897b99 | `docker-compose.yml` |

### Keep from c7c082f

Check with git check-ignore for OASIS_PLAN.md and frontend/node_modules.

| Commits | Files |
|---|---|
| 229e25e, c58eb86, 1a64ec1 | `.gitignore` |

### Defer as evidence from c7c082f

Check with tests/unit/eval/test_cli.py and manifest verification in step 47.

| Commits | Files |
|---|---|
| 1a64ec1 | `artifacts/results/test-cli-reproduce_summary.json` |

### Keep from c7c082f

Check with API contract, Compose rehearsal and step 66 documentation review.

| Commits | Files |
|---|---|
| c4bfa94, c897b99 | `docs/API_SPEC.md` |
| c58eb86, c897b99 | `docs/DEPLOYMENT.md` |
| 1a64ec1 | `docs/RELATED_WORK.md` |

### Keep from c7c082f

Check with Compose build and HTTP health check in step 63.

| Commits | Files |
|---|---|
| c897b99, 1a64ec1 | `frontend/Dockerfile` |
| 1a64ec1 | `frontend/nginx.conf` |

### Keep from c7c082f

Check with frontend/src/App.test.tsx and frontend/src/api.test.ts plus npm run build.

| Commits | Files |
|---|---|
| c897b99 | `frontend/README.md`<br>`frontend/src/api.test.ts`<br>`frontend/src/vite-env.d.ts` |
| 1a64ec1 | `frontend/index.html`<br>`frontend/package-lock.json`<br>`frontend/package.json`<br>`frontend/postcss.config.js`<br>`frontend/src/components/ReplacementTimeline.tsx`<br>`frontend/src/index.css`<br>`frontend/src/main.tsx`<br>`frontend/tailwind.config.js`<br>`frontend/tsconfig.json`<br>`frontend/tsconfig.node.json`<br>`frontend/vite.config.ts` |
| c4bfa94, c897b99, 1a64ec1 | `frontend/src/App.test.tsx`<br>`frontend/src/components/BudgetGauges.tsx`<br>`frontend/src/components/ExplainabilityLog.tsx`<br>`frontend/src/components/Header.tsx`<br>`frontend/src/components/TeamComposition.tsx`<br>`frontend/src/types.ts` |
| c897b99, 1a64ec1 | `frontend/src/components/LayeredScores.tsx`<br>`frontend/src/setupTests.ts` |
| c4bfa94 | `frontend/src/components/RunOverview.tsx` |

### Adapt from c7c082f

Check with frontend/src/App.test.tsx and frontend/src/api.test.ts plus npm run build.

| Commits | Files |
|---|---|
| c4bfa94, c897b99, 1a64ec1 | `frontend/src/App.tsx`<br>`frontend/src/components/BenchmarkView.tsx` |
| c897b99, 1a64ec1 | `frontend/src/api.ts` |

### Defer claims from c7c082f

Check with Step 66 evidence review against the analysis ledger and regenerated results.

| Commits | Files |
|---|---|
| 1a64ec1 | `paper/README.md`<br>`paper/sections/01_introduction.md`<br>`paper/sections/02_related_work.md`<br>`paper/sections/03_system_architecture.md`<br>`paper/sections/04_experimental_setup.md`<br>`paper/sections/05_evaluation_results.md`<br>`paper/sections/06_discussion_conclusion.md`<br>`paper/tables/table1_related_work.tex`<br>`paper/tables/table2_ablation_matrix.tex`<br>`paper/tables/table3_failure_recall.tex` |

### Keep from c7c082f

Check with uv sync --frozen and tests/unit/eval/test_stats.py.

| Commits | Files |
|---|---|
| 1a64ec1 | `pyproject.toml`<br>`uv.lock` |

### Keep from c7c082f

Check with tests/contract/api/test_api_contract.py.

| Commits | Files |
|---|---|
| 1a64ec1 | `src/oasis/api/__init__.py`<br>`tests/contract/api/__init__.py` |
| c897b99, 1a64ec1 | `src/oasis/api/app.py` |
| c4bfa94, c897b99, 1a64ec1 | `src/oasis/api/schemas.py`<br>`tests/contract/api/test_api_contract.py` |

### Adapt from c7c082f

Check with tests/contract/api/test_api_contract.py and tests/integration/eval/test_runner.py.

| Commits | Files |
|---|---|
| c897b99, 1a64ec1 | `src/oasis/api/routes_bench.py` |
| 1a64ec1 | `src/oasis/api/routes_estimate.py`<br>`src/oasis/api/routes_ops.py` |
| c4bfa94, c897b99, 1a64ec1 | `src/oasis/api/routes_runs.py` |
| c58eb86, c897b99, 1a64ec1 | `src/oasis/eval/runner.py` |

### Keep from c7c082f

Check with tests/contract/db/test_database_contract.py and migration checks.

| Commits | Files |
|---|---|
| 1a64ec1 | `src/oasis/db/__init__.py`<br>`src/oasis/db/__main__.py`<br>`src/oasis/db/migrate.py`<br>`src/oasis/db/models.py`<br>`src/oasis/db/schema/001_initial_schema.sql`<br>`tests/contract/db/__init__.py`<br>`tests/contract/db/test_database_contract.py` |

### Keep from c7c082f

Check with tests/unit/eval/test_cli.py and tests/invariant/eval/test_replay_purity.py.

| Commits | Files |
|---|---|
| 1a64ec1 | `src/oasis/eval/__init__.py`<br>`tests/integration/eval/__init__.py`<br>`tests/invariant/eval/__init__.py`<br>`tests/unit/eval/__init__.py` |
| c58eb86, 1a64ec1 | `src/oasis/eval/__main__.py` |
| c897b99, 1a64ec1 | `tests/invariant/eval/test_replay_purity.py` |
| c58eb86 | `tests/unit/eval/test_cli.py` |

### Keep from c7c082f

Check with tests/unit/eval/test_stats.py.

| Commits | Files |
|---|---|
| c58eb86, c897b99, 1a64ec1 | `src/oasis/eval/stats.py`<br>`tests/unit/eval/test_stats.py` |

### Adapt from c7c082f

Check with tests/unit/rbe/test_reducer.py and tests/unit/rbe/test_rbe_reducer.py plus null-value regression.

| Commits | Files |
|---|---|
| 1a64ec1 | `src/oasis/rbe/reducer.py` |

### Keep from c7c082f

Check with tests/integration/eval/test_runner.py.

| Commits | Files |
|---|---|
| c58eb86, c897b99, 1a64ec1 | `tests/integration/eval/test_runner.py` |

### Keep from b91ad21

Check with tests/unit/bench/test_ingest.py and tests/invariant/bench/test_hash_seed_determinism.py.

| Commits | Files |
|---|---|
| c09be38, b8df285 | `config/benchmark.yaml` |
| b8df285, c5d1c6c | `src/oasis/bench/__init__.py`<br>`tests/invariant/bench/test_hash_seed_determinism.py` |
| b8df285 | `src/oasis/bench/config.py` |
| c5d1c6c | `src/oasis/bench/models.py`<br>`tests/fixtures/bench/hotpotqa_sample.jsonl` |
| 266e131 | `tests/fixtures/bench/humaneval_real_shape_sample.jsonl` |
| c09be38 | `tests/fixtures/bench/mbpp_real_shape_sample.jsonl` |
| d7d4232, 266e131, c09be38, c5d1c6c | `tests/unit/bench/test_ingest.py` |

### Verify before adoption from b91ad21

Check with tests/unit/bench/test_manifest.py and tests/invariant/bench/test_manifest_determinism.py.

| Commits | Files |
|---|---|
| d7d4232 | `config/benchmark_manifest.json`<br>`src/oasis/bench/manifest.py`<br>`tests/invariant/bench/test_manifest_determinism.py`<br>`tests/unit/bench/test_manifest.py` |

### Keep main from b91ad21

Check with uv sync --frozen and tests/unit/bench/test_ingest.py.

| Commits | Files |
|---|---|
| 76ccb25 | `pyproject.toml`<br>`uv.lock` |

### Keep from b91ad21

Check with tests/unit/bench/test_authored.py and tests/invariant/bench/test_leakage.py.

| Commits | Files |
|---|---|
| b8df285 | `src/oasis/bench/authored.py`<br>`src/oasis/bench/authored/content_generation.yaml`<br>`src/oasis/bench/authored/support_triage.yaml`<br>`tests/unit/bench/test_authored.py` |

### Adapt from b91ad21

Check with tests/unit/bench/test_ingest.py and tests/contract/db/test_database_contract.py plus a new ingestion readback.

| Commits | Files |
|---|---|
| 266e131, 899ceb8, c09be38, b8df285, c5d1c6c | `src/oasis/bench/ingest.py` |

### Adapt from e6fb4d1

Check with tests/unit/tce/test_llm_planner.py and tests/integration/tce/test_estimator_integration.py.

| Commits | Files |
|---|---|
| f2f77ab | `src/oasis/tce/__init__.py`<br>`tests/integration/tce/__init__.py` |
| e6fb4d1, f2f77ab | `src/oasis/tce/llm_planner.py`<br>`tests/integration/tce/test_estimator_integration.py`<br>`tests/unit/tce/test_llm_planner.py` |
