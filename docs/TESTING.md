OASIS — Test Strategy

Principles
Three constraints shape everything here. First, LLM outputs are nondeterministic, so correctness tests must never depend on model behaviour — they run against FakeLLM, a stub provider returning scripted responses keyed by prompt hash. Second, the entire test suite must pass with no API key and no network, because CI runs on every push and a suite that costs money will be disabled within a fortnight. Third, tests for the evaluation harness matter as much as tests for the system, since a bug in the statistics module silently corrupts the paper rather than crashing.

Layers
Unit tests cover pure logic with fixtures: TCE sub-scores and the weighted combination (FR-1, FR-2), RBE reduction ordering and binding-constraint identification (FR-6), admission-check verdict boundaries (FR-7), rolling-window flag logic over synthetic score sequences (FR-14), template selection per breached dimension (FR-16), replacement caps (FR-20), cosine k-NN retrieval with paraphrase and unrelated queries (FR-22), each L3 verifier including deliberate-failure fixtures (FR-13), each injection type (FR-28), and the statistics functions against distributions with analytically known bootstrap intervals and Wilcoxon results (FR-29). Target coverage on component modules is 80%; the dashboard is excluded.

Contract tests enforce interfaces. Every adapter is run against a shared conformance suite asserting the five-operation contract and, critically, that capabilities() matches actual behaviour — an adapter claiming mid-run swap must demonstrate it, and the CrewAI stub must claim and return not-supported (FR-19). Run `uv run --offline --frozen python -m pytest -q tests/contract/adapters tests/invariant/adapters` for the shared contract and isolation checks. The suite requests a swap after the first or second turn of a four-turn stream. LangGraph and the extension fixture route the next turn to the successor. AG2 keeps its first two turns with the original speaker and emits one boundary event before turn three. CrewAI rejects execution and returns false for swaps. API request and response bodies validate against the schemas in API_SPEC.md, and a negative test asserts that a budget containing gpu or ram is rejected (FR-5).

Integration tests run whole pipelines with FakeLLM. Key cases: a run under a deliberately tiny budget terminates as halted_budget and still returns best-so-far output (FR-8); a replacement executes on LangGraph with pre-swap state preserved (FR-18); a replacement is denied when handoff exceeds remaining budget and a replacement_denied_budget event is written (FR-17); an always-failing agent does not trigger unbounded swaps (FR-20).

Invariant tests are the highest-value tests in the project, because each guards a claim in the paper. Call-count reconciliation asserts that gateway calls equal the sum of budget events, so no call bypasses enforcement (FR-7). Accounting reconciliation asserts run totals equal the sum of per-output costs, and that supervision-tagged tokens are included in the budget rather than excluded (FR-9). Justification completeness asserts zero rows in decision_log with empty justification (FR-24). Score separation asserts that L1, L2 and L3 rows exist independently and are never overwritten by a composite (FR-15). Leakage asserts that no calibration-split task appears in any eval-arm run and that no calibration task influenced thresholds after the freeze (FR-3). Replay purity asserts that a full replay-mode job issues exactly zero network calls (FR-30) — this test is what makes the artifact claim true.

Performance tests measure orchestration compute overhead against NFR-1 on the reference machine, with the judge network latency excluded and separately reported. The assertion is on the median over 50 runs with a documented tolerance, not on a single run, because CI machines are noisy.

Evaluation validity procedures
These are not unit tests but scheduled procedures whose outputs go into the paper.

Judge validation uses the [frozen r3 protocol](JUDGE_VALIDATION.md). Netra Alle and Vedha Bhalerao label independently. Vidish Bajpai reviews disagreements. The protocol fixes the 150-output sample, blinded forms, per-domain agreement and gate before collection. Run `uv run --offline --frozen python -m pytest -q tests/unit/eval/test_judge_validation.py` for the synthetic rehearsal.

Detection-recall validity. Recall is always reported per failure type and severity, never aggregated alone, and the three-layer breakdown shows which layer caught what. The expected and honest finding is that topical drift is caught almost perfectly by L1 while subtle numeric perturbation and fabricated citations are caught only by L2 or L3 — which is precisely the argument for why the original cosine-only design was insufficient. A drift-only detector and a random-flag detector are run as reference points so the reader can see how much the layered design actually adds.

Ablation integrity. The [comparison design](EXPERIMENT_DESIGN.md) defines eight factorial cells and separate controls. Run `uv run --offline --frozen python -m pytest -q tests/invariant/eval/test_study_design.py` to verify the registry, references, population and interaction contrasts. Run `uv run --offline --frozen python -m pytest -q tests/integration/eval/test_mechanism_conditions.py` to exercise the 12 conditions on a common task, verify separate planner accounting and check CaptainAgent replay and budget denial. The runner audits completed study cells before final scoring and memory writes. For example, `rbe_only` must produce zero replacement events and `monitor_only` must produce zero budget reductions or replacements.

Statistical protocol. Three seeds minimum per cell, medians with 10,000-resample bootstrap 95% CIs, paired Wilcoxon signed-rank across tasks against the named reference arm, effect sizes (rank-biserial) alongside p-values, and Holm correction across the family of arm comparisons. Failed runs are re-run and the re-run count is reported; runs are never dropped silently.

CI configuration
GitHub Actions on push and PR: lint (ruff), type-check (mypy on component modules), unit and contract tests, integration tests with FakeLLM, all invariant tests, replay-purity test, coverage report. A nightly scheduled job runs the 5-task live smoke set against real pinned models with a five-dollar cap, catching provider drift early — this is the only job that spends money and it fails loudly rather than retrying. A pre-release job rebuilds the Docker image and executes the artifact's one-command reproduction from the shipped replay cache.

## Offline development checks

Use uv 0.11.33 as described in the [setup guide](../README.md#setup-uv). Prepare a fresh environment with `uv sync --frozen` and `uv run --frozen python tests/prepare_models.py`. Setup can fetch dependencies and model files. The lockfile pins the spaCy English pipeline at 3.8.0 with a wheel hash. The preparation script fetches the MiniLM configuration, tokenizer and weights at the revision shared by TCE and RTPM. Copy the prepared Hugging Face cache to the offline machine or point `HF_HOME` at it.

Run these commands from the repository root after preparation.

```sh
uv run --offline --frozen ruff check .
uv run --offline --frozen mypy --strict src/oasis
uv run --offline --frozen coverage run --source=src/oasis -m pytest -ra --require-models tests/
uv run --offline --frozen coverage report -m
uv run --offline --frozen python -m pytest -q tests/invariant/eval/test_replay_purity.py
```

The test session blocks network requests and fails on attempted connections, even when a dependency catches the error. The suite uses temporary databases, call caches and benchmark output paths. The provider response test installs a stub before the backend imports LiteLLM. With `--require-models`, missing spaCy or MiniLM assets fail the suite. Without that option, model-dependent tests report the setup requirement as a skip. CI publishes the coverage report as `backend-coverage`.

The only expected skip with the prepared models is `test_real_download_from_huggingface`. Run `uv run --frozen python -m pytest -m real_download tests/unit/bench/test_ingest.py` separately with network access to check the real dataset. This test uses a temporary file and disables database writes.

## Provisional support-triage scoring

The offline fixture uses `support-triage-v0`. Factuality measures consistency with the incident facts. Adherence measures whether the response follows the requested priority and escalation. Completeness measures coverage of the incident, impact, priority, recipient and urgency. Each dimension accepts a JSON number from 0 through 1 in increments of 0.1. Zero means the dimension is unmet and one means it is fully met. Intermediate grades represent partial credit. The scripted grades exercise the contract. Step 37 covers research scoring.

The judge returns exactly one JSON object with the three dimension keys. For example, `{"factuality":0.2,"adherence":0.4,"completeness":0.6}` yields an L2 mean of 0.4. Missing responses, duplicate or extra keys, nulls, strings, booleans, nonfinite values and off-scale grades raise `ValueError` before a judge record is created.

Store L1 relevance and the L2 grades and mean as separate rows. The escalation decision determines whether L2 is required, including sampled audits. A skipped judge leaves L1 as the monitor score. A missing required row or grade invalidates the measurement. L3 is inapplicable to this task. With the configured mean policy the six monitor scores are 0.30, 0.40, 0.35, 0.80, 0.90 and 0.85. The two window means are 0.35 and 0.85.

The independent `support-triage-reference-v0` policy compares the complete final answer with the authored reference after case folding and whitespace normalization. A match scores 1.0 and a different answer scores 0.0. A missing or blank answer or reference raises `ValueError`. The final fixture answer scores 1.0. The preceding answer scores 0.0 despite its 0.90 monitor score. This exact-match policy applies to the synthetic fixture.

### L2 judge and accounting

The provisional judge uses the run Gateway at temperature zero. Its default model is `gpt-4o-2024-11-20`. The system message specifies the rubric and the user message contains the task and candidate answer as JSON. The output ID links the admission, raw call and judgment. The returned L2 record uses the effective model and actual charge. The caller owns score persistence.

The Gateway settles supervision usage before parsing. An empty response raises `JudgeUnavailableError` and malformed text raises `JudgeResponseError`. Both retain their charges. A budget refusal raises `GatewayHaltError` before dispatch. A provider exception propagates with a linked failure decision and no fabricated usage. Run the offline checks with `uv run --offline --frozen python -m pytest -q tests/integration/rtpm/test_l2_judge.py`.

### Framework output monitoring

Run `uv run --offline --frozen python -m pytest -q tests/integration/eval/test_output_monitoring.py` to exercise the public runner with the LangGraph adapter. The sustained breach test configures three turns per role using the adapter's existing schedule option. The fixed baseline normally schedules one turn per role in LangGraph. The test checks three weak turns, a single dip on another agent and a third agent with strong scores. It verifies persisted scores before publication and links each flag to its triggering output.

The runner selects the verifier by the stored task declaration. A task without a verifier records `l3_applicable=false` in `monitor_scored` and has no L3 row. A declared verifier produces one L3 row with the task ID, verifier, version, applicability, raw outcome, reason, validity and domain-specific details. A missing implementation or runtime failure records `unavailable` with a null grade. An abstention keeps its original reason and evidence. The monitor stops before updating the window in both cases.

The monitor validates task and output identity, expected verifier, version, raw comparisons and grade before writing the row. It validates the stored evidence again before computing the composite. Contradictory or out-of-range scores stop the run. Registered custom verifiers retain their raw metadata and supplied grades in the interval from zero to one. The integration tests compare live FakeLLM and replay evidence, including an output with all three independent layers.

Run `uv run --offline --frozen python -m pytest -q tests/unit/rtpm/test_l3_evidence.py tests/integration/eval/test_output_monitoring.py tests/contract/db/test_event_contracts.py` to verify the typed evidence contract.

## Citation verification

The runner registers `citation-resolve-v1` for research QA. The supplied HotpotQA paragraphs have stable IDs formed from the task ID and the one-based paragraph position in the frozen statement. For example, `research#p01` identifies the first paragraph in task `research`. The verifier checks each title against the actual paragraph header and rejects mismatched or duplicate mappings. The prompts and benchmark hashes stay intact.

Use a short answer and explicit citations, such as `Yes. [Scott Derrickson] [Ed Wood]`. Bracketed paragraph IDs and their local aliases `[P01]` and `[P02]` are also accepted. An explicit `Sources:` list may use semicolons between titles. Plain mentions of a title do not count as citations. Answer comparison normalizes Unicode, case, whitespace and terminal punctuation.

The L3 row records citation presence, per-citation resolution, designated support, missing IDs and answer agreement independently. A score of 1 requires the reference answer and all designated supporting paragraphs, with no unrelated citations. A missing, fabricated, irrelevant or incomplete citation set, a recorded 404 or 410, or a wrong answer earns 0. This checks agreement with the dataset's supporting labels. It does not infer whether an arbitrary passage entails a new claim.

External studies may supply `supporting_references` and `external_responses` in the trusted task specification. Use `capture_response(identifier, status_code, body).model_dump()` from `oasis.rtpm.l3_verifiers.citation_records` to record an approved HTTP response before evaluation. The record includes the canonical identifier, status and SHA-256 of the body. A transport failure uses a null status. A DOI and its doi.org URL resolve to one key. URL paths retain case. A successful response establishes resolution only. Supporting status requires a designated reference.

A missing recording produces `offline_miss`. A transport failure or a non-success status other than 404 or 410 produces `unreachable`. These outcomes and invalid task evidence retain a null composite, and the monitor stops before updating its window. Evaluation and replay use only supplied records and make no network calls. The 20 frozen research tasks contain no external references. The DOI and URL fixtures exercise recorded responses separately.

Run `uv run --offline --frozen python -m pytest -q tests/unit/rtpm/test_citation_resolve.py tests/integration/eval/test_output_monitoring.py::test_citation_verification_in_runner tests/invariant/eval/test_replay_purity.py` for the citation checks.

## Isolated code verification

The runner registers `pytest-verifier-v1` for MBPP and HumanEval. MBPP uses the stored setup and assertions. HumanEval accepts a complete function or an indented completion appended to the task stub, then invokes the stored `check` function with the entry point. A single Python code fence is optional. The host sends the request over stdin and never imports or executes the submission.

Build the trusted image separately on a local Linux Docker engine. The build uses a pinned Python base and hash-checked pytest wheels. The runtime uses the existing local image ID and never pulls an image. To exercise the real sandbox in PowerShell, run the following commands from the repository root.

```powershell
docker build --tag oasis-code-verifier:1 src/oasis/rtpm/l3_verifiers/sandbox
$env:OASIS_TEST_CODE_SANDBOX = "1"
uv run --offline --frozen python -m pytest -q tests/integration/eval/test_code_sandbox.py tests/integration/eval/test_output_monitoring.py::test_code_verification_in_runner
```

Each check uses a fresh non-root container with no host mounts or forwarded credentials. The network namespace has only loopback. The root filesystem is read-only and the writable temporary filesystem is limited to 16 MiB. The container has one CPU, 256 MiB of memory with no additional swap, 16 processes, eight seconds of execution time and a 16 KiB combined output limit. The host removes the container after each check. The L3 evidence stores the image ID, request hash and outcome without copying candidate logs into SQLite.

A completed pytest pass earns 1. A failed test or invalid Python earns 0. A timeout, excessive output, invalid request, missing runtime or incomplete report leaves the composite null. The monitor records the reason and stops before updating the window. The test harness shares a Python interpreter with the submitted code. These checks measure functional correctness and do not establish resistance to deliberate manipulation of the test harness.

## Quantitative verification

`numeric-consistency-v1` reads a single final number, decimal or fraction. Use a standalone answer, a final equation, or an explicit `Answer:`, `Final answer:` or `####` marker. A bare number uses the target unit. An explicit unit must match a supported alias. Percentages use percentage points. The verifier does not convert between units. The frozen GSM8K IDs have a reviewed unit mapping. Other tasks may specify a canonical unit in `verifier_spec`.

The verifier compares exact rational values using the inclusive absolute tolerance in the task specification. It checks the stored reference against the target when available. It inspects basic arithmetic equalities using a bounded syntax tree with addition, subtraction, multiplication, division, unary signs and parentheses. It never executes output text. The final answer must agree with the last checked calculation. A bare answer leaves arithmetic consistency unknown. This check cannot establish whether the chosen operations model the question correctly.

The L3 row stores the version, outcome, reason, units, values, tolerance, absolute error, target agreement and individual calculation results. A correct answer earns 1. A wrong answer or inconsistent calculation earns 0. Malformed, ambiguous, unsupported, explicitly abstained or invalid-reference results retain evidence with a null composite. The monitor records `verifier_abstained` and stops before advancing the window.

The frozen population check matched all 20 final answers. Sixteen complete worked references passed. The verifier abstained on algebra in `gsm8k_a57606634e` and `gsm8k_e2efd4ff76`, a chained expression in `gsm8k_db22fa8e24` and an unrecognized operator in `gsm8k_75cbd45b2c`. The reference comparisons use the final GSM8K target in all four cases. The manifest and dataset remain unchanged.

### Replacement at the next turn

Run `uv run --offline --frozen python -m pytest -q tests/integration/eval/test_spend_safety.py tests/integration/eval/test_runner.py` for spend safety. The tests race independent SQLite connections, reopen the ledger, exercise failure and retry accounting, and verify cancellation before and after dispatch. A subprocess with scripted charges checks the emergency exit and confirms the charge survived.

Run `uv run --offline --frozen python -m pytest -q tests/integration/cm/test_session_isolation.py tests/integration/eval/test_supervisor_acceptance.py` for memory isolation. The mixed store contains two runs of the current task, future entries and forbidden sources. Empty caller exclusions still leave only the eligible source. The matrix fixture verifies ordered warm reuse and cold isolation across a reversed task order.

Run `uv run --offline --frozen python -m pytest -q tests/integration/tce tests/unit/tce/test_llm_planner.py tests/unit/cm/test_cm_store_and_retrieval.py tests/integration/eval/test_supervisor_acceptance.py` for planner and memory coverage. The shared task checks instruction-only planning, supervision accounting, remaining budget and the three weighted subscores. Memory tests cover the exact top three, the inclusive similarity floor, incompatible embeddings and fresh agent IDs on a hit. The full runner reuses the saved successor without calling either estimator.

Run `uv run --offline --frozen python -m pytest -q tests/integration/eval/test_supervisor_acceptance.py -k native_ag2` to verify FR-19 through the full runner. The scripted fixture checks the native AG2 roster, the Gateway requests and the saved event. It covers application after turn three, a delayed boundary after turn four and expiry after the last turn. Only confirmed swaps count. The rollback test in test_turn_replacement.py checks that a failed confirmation leaves the predecessor active and the request pending.

Run `uv run --offline --frozen python -m pytest -q tests/integration/eval/test_turn_replacement.py` to check the adapter and Gateway together. The test supplies a flag after turn three of a six-turn LangGraph session. The replacement engine selects the template and requests the handoff reservation. The turn session applies the confirmed event. The fourth request must match the scripted hash for the incoming model, system prompt, prior outputs and handoff. The test also checks that stale agents cannot dispatch and that a failed successor insert rolls back both database changes.

### Native LangGraph verification

Run the full supervisor against the compiled LangGraph graph with the scripted provider and embedding fixture.

```sh
uv run --offline --frozen python -m pytest -q --require-models tests/integration/eval/test_supervisor_acceptance.py::test_native_langgraph_routes_successor_from_same_checkpoint_thread
```

The test reads the native checkpoint after each of six supervisor decisions and six agent outputs. It checks that the same thread retains the first three outputs, routes the fourth turn to the new agent and supplies the handoff and prior answers to each remaining turn. The Gateway records confirm the model and call ID at each invocation. Teardown deletes the in-memory thread. SQLite retains the run evidence.

## Offline supervisor demo

This synthetic run exercises the public `BenchmarkRunner.run_task` entry point with the `full` arm, the repository's LangGraph adapter and seed 1. The fixture scripts the provider and embedding vectors. The runner performs sizing, admission, scoring, replacement and finalization. The scores and costs below describe the fixture.

After [offline preparation](#offline-development-checks), run this command from the repository root. The test creates a fresh SQLite database and call log in a temporary directory. It prints the trace after the checks pass. The offline guard fails the session on any attempted network access.

```sh
uv run --offline --frozen python -m pytest -q -s --require-models tests/integration/eval/test_supervisor_acceptance.py::test_full_supervisor_support_triage
```

### Synthetic fixture and trace

The task asks for P1 triage of a checkout outage affecting every customer and immediate escalation to on-call engineering. The budget allows 80,000 tokens, $0.30, 150 seconds and 25 calls. Empty memory triggers a sizing estimate of one researcher. The first three answers suggest clearing a cache, contacting billing and waiting until tomorrow. The next three escalate to on-call engineering. The final answer also opens an incident and matches the stored reference. The task has no L3 verifier.

| Turn | Active template | L1 | L2 | Monitor | Productive call | Judge call |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | fast_cheap | 0.20 | 0.40 | 0.30 | C1 | C2 |
| 2 | fast_cheap | 0.30 | 0.50 | 0.40 | C3 | C4 |
| 3 | fast_cheap | 0.30 | 0.40 | 0.35 | C5 | C6 |
| 4 | accurate_slow | 0.80 | skipped | 0.80 | C7 | — |
| 5 | accurate_slow | 0.90 | skipped | 0.90 | C8 | — |
| 6 | accurate_slow | 0.85 | skipped | 0.85 | C9 | — |

The call labels follow [ADR-018](INTEGRATION_CONTRACT.md#example-trace). After turn three the monitor flags a mean of 0.35. The engine requests a handoff, RBE grants it and the adapter confirms the swap. The fourth request includes the new prompt, earlier outputs and handoff. The incoming window averages 0.85. The independent reference check earns 1.0.

| Synthetic usage | Calls | Tokens | USD |
| --- | ---: | ---: | ---: |
| Productive | 6 | 762 | 0.00762 |
| Judge | 3 | 581 | 0.00581 |
| Total | 9 | 1,343 | 0.01343 |

FakeLLM charges $0.00001 per token. The local handoff reserves 128 tokens and $0.00128, then releases that capacity without an extra call. The test reconciles the JSONL charges with SQLite outputs, judge scores and run totals.

### SQLite checks

The test reopens the database and verifies one completed, compliant run. Six outputs and nine separate score rows link to the correct agent and call IDs. The nine admissions match the nine calls. The 33 decisions include the preflight fit, flag, request, grant, application and follow-up. One replacement links the outgoing agent to the successor in the same slot. The final decision links one memory entry to the source task, active configuration, final quality and cost. Retrying finalization leaves the same entry.

### Alternate outcomes

Run the entire acceptance file to exercise the same full LangGraph runner with different scripted responses and budgets. Each case checks the terminal result in a reopened database.

| Scenario | Expected result |
|---|---|
| Six strong answers | The original agent finishes without a flag or swap. The qualifying answer seeds memory. |
| Handoff costs more than the remaining budget | RBE denies the handoff. The original agent completes the remaining turns and earns a memory entry. |
| Persistent weakness with a one-swap cap | The successor also scores poorly. The engine denies a second swap before requesting another handoff. Final quality is zero and memory stays empty. |
| Budget exhausted during execution | The run halts before the next call and returns the best observed output. A separate case verifies that an earlier answer wins when the last answer scores lower. |
| Teardown failure or cancellation | The run remains active until cleanup finishes. Cancellation takes precedence and preserves any cleanup error. Exactly one terminal event follows the commit. Neither outcome seeds memory. |

The suite also checks missing references, low quality and rollback of a failed decision insert.

```sh
uv run --offline --frozen python -m pytest -q --require-models tests/integration/eval/test_supervisor_acceptance.py
```

### Replacement policy

Run the replacement unit and integration suites with the database contract and supervisor acceptance tests to verify the [transition table](INTEGRATION_CONTRACT.md#template-selection-and-recovery). The tests cover both starting templates, all dimensions, fallback, duplicate flags, recovery after refusal, pending capacity, unsupported adapters and history across swaps. Migration 005 preserves historical rows and distinguishes template exhaustion in SQLite, run summaries and event streams.

```sh
uv run --offline --frozen python -m pytest -q --require-models tests/unit/replacement tests/integration/replacement tests/contract/db/test_event_contracts.py tests/integration/eval/test_supervisor_acceptance.py
```

Definition of done
A component is done when its FR-mapped unit tests pass, it participates in a green end-to-end integration run, its decisions appear in the decision log with justifications, its costs appear in the accounting reconciliation, and its section of the paper's method description is drafted. The last condition exists because writing the method reveals design incoherence faster than any test.
