# OASIS comparison design

The [versioned registry](../config/experiment_design.yaml) specifies the implementation target for Steps 39–46. The [benchmark](BENCHMARK.md) supplies 75 evaluation tasks, 15 per domain. The other 25 are reserved for calibration and validation. Step 57 approves the measured manifest, budget and tranches. This design contains no measured results.

## Primary experiment

Use LangGraph for within-run replacement. Pair the same task and seeds 1, 2 and 3 across all eight cells. Hold the framework, task content, templates, model pins, generation settings, final scorer and budget fixed. Use six productive opportunities per initial slot in every cell. A replacement inherits the remaining opportunities. Compare the same slot and opportunity across conditions, and record missing partners. Randomness uses task, experiment seed, slot and opportunity, with independent streams for auditing, injection and reference detectors. Record provider seed support.

The three switches are complexity sizing (S), budget adaptation (B) and active intervention (I). Intervention combines monitoring with replacement. The fixed reference uses OASIS's documented three-role LangGraph configuration. Record the actual initial team size after reduction. A successful replacement changes the occupant of a slot.

| Arm | S | B | Monitor | Replace | Purpose |
| --- | --- | --- | --- | --- | --- |
| `vanilla_fixed` | off | off | off | off | Reference, three roles |
| `tce_only` | on | off | off | off | Sizing |
| `rbe_only` | off | on | off | off | Budget adaptation |
| `tce_rbe` | on | on | off | off | Sizing and adaptation |
| `rtpm_re` | off | off | on | on | Intervention |
| `tce_rtpm_re` | on | off | on | on | Sizing and intervention |
| `rbe_rtpm_re` | off | on | on | on | Adaptation and intervention |
| `full` | on | on | on | on | All three |
| `tce_rbe_monitor` | on | on | on | off | H4 matched control |
| `monitor_only` | off | off | on | off | H3 detector and passive control |
| `single_agent` | off | off | off | off | One generalist |
| `captainagent` | off | off | off | off | Native AG2 adaptive baseline |

The eight factorial cells give 1,800 runs. The oracle adds 1,125 runs at fixed sizes 1–5 with all switches off. The H4 control adds 225 runs. Budget separately for detector jobs, external controls, memory, planner, retries and independent evaluation. The matrix uses the heuristic estimator and cold memory. A required cold lookup in `full` records a miss and cannot seed or write a configuration. Use no injections in the quality matrix or oracle.

Use the same four limits in all cells. The provisional profile is `moderate` until calibration. The gateway admits every call and charges productive work and supervision together. Keep hard limits, global spend reservations, cancellation and emergency stops active in every arm. With adaptation off, deny a request that cannot fit and leave the proposed team, model and context intact. With adaptation on, permit preflight reduction and admitted model or context changes. Every handoff negotiates capacity, including when adaptation is off. Charge final judging to its linked evaluation run under the [final scoring policy](FINAL_SCORING.md).

## Required and forbidden evidence

Audit events at each eligible opportunity. A failure before a stage is reached remains in the ledger. An enabled mechanism can legitimately produce zero flags, reductions or swaps. A missing required decision or forbidden event invalidates the cell for inference.

| Mechanism | Required when enabled | Forbidden when disabled |
| --- | --- | --- |
| Sizing | `estimate_mvts` on an eligible heuristic miss, proposed size and stored team. Record the estimator and any memory source. | Estimator or planner calls, estimated roles or memory-seeded teams |
| Budget adaptation | Preflight projection and fit decision. Record `reduce_merge` or `reduce_infeasible` when applicable. Link every runtime verdict to the call. | Reductions, downgrades and truncations |
| Monitoring | L1 on each productive output, L2 on escalation or audit, applicable L3 and `monitor_scored` after valid layers. Record `flag_agent` at each new sustained breach. | Online scores, monitor decisions, flags and online judge calls |
| Replacement | Resolve every eligible flag. Record candidate selection, handoff request and grant or denial when eligible. Require confirmation before an applied swap and a new incoming window. | Replacement requests, handoffs, denials, applications and post-swap windows |
| Memory | In warm sessions record `retrieve_seed_hit` or `retrieve_miss`, source provenance and terminal storage decision. | Hits, reuse and writes in cold sessions. A cold lookup must miss. |

For every arm reconcile gateway admissions, settled usage, output identity, terminal state and decision justifications. Report budget suppression as `denied_budget / (denied_budget + executed)` on resolved replacement opportunities, with an undefined rate for an empty denominator. Show caps, exhausted templates, unsupported adapters, pending and cancelled requests separately.

## Registered hypotheses

Use [final-quality-v1](FINAL_SCORING.md) for task quality Q on [0, 1]. Use the same evaluator in every arm. Research claims follow the [Step 56 agreement gate](JUDGE_VALIDATION.md). Report domain results and effective sample sizes. The following rules apply to each task unless the denominator explicitly counts runs or injections.

| Hypothesis | Condition and reference | Estimand and failure handling |
| --- | --- | --- |
| H1 · Smaller teams | Cold `full` vs `vanilla_fixed` and the oracle | Count tasks with median initial size below three and median Q at least 0.95 times the best observed oracle median. Report the fraction of all 75 tasks meeting both criteria, the evaluable fraction and the paired size and quality differences. A missing score or incomplete oracle cannot establish success. A zero best score leaves relative quality undefined. The three-role reference supports a claim about the OASIS configuration. A framework-default claim requires independent documentation of that default. |
| H2 · Budget compliance | Cold `full` vs `vanilla_fixed` | At least 90% of the 225 scheduled cells must complete within all four limits. Count failures, missing cells, cancellations and budget halts in the denominator. Report completion, limit compliance and halts separately, including compliant halts. |
| H3 · Detection | Separate blinded `monitor_only` injections vs random flags and drift-only detection on the same material | Target overall recall of at least 0.70. Divide detected injections by successful, eligible mutations with evaluated outcomes. Report every failure type × severity cell and each applicable layer with counts, false positives and matched reference differences. Track ineligible, failed and unevaluated cases separately. Show a lower bound counting unevaluated successful mutations as misses. Empty cells are undefined. |
| H4 · Replacement | Cold `full` vs `tce_rbe_monitor` | Measure paired final quality gain ΔQ and incremental online cost ΔUSD, active minus passive, on all matched tasks. Require positive ΔQ and positive net gain ΔQ − max(0, ΔUSD) / run cost limit. This values a full budget at one quality point. Report both raw differences. For confirmed swaps, separately report the first three incoming observations against the last three outgoing observations and matched passive windows. Count incomplete windows and denials. A before/after change alone cannot establish the effect. |
| H5 · Memory | Warm vs cold `full`, matched shuffled histories | Compare warm minus cold quality regret at the initial team size. A negative difference favors warm history. Include misses in the primary comparison. Report hits, coverage, signed size bias and absolute size error. Missing oracle cells or out-of-range sizes leave regret undefined. |
| H6 · Overhead | Cold `full` vs `vanilla_fixed` | Require median supervisory compute below 500 ms and median supervision share below 15% of run tokens. Measure compute on the reference host with provider waits excluded. Report judge-inclusive latency separately. Divide supervision tokens by all online tokens. Zero-token or unmeasured runs are undefined. Report eligible and scheduled counts. |

For the oracle, require all 15 observations per task. Let Q(k) be the median over the three seeds at size k. Choose the smallest k within **0.03 absolute** of max Q(k). Quality regret at selected size j is max Q(k) − Q(j). Signed bias is j − oracle size. Report predictions outside 1–5 and any clamping separately. H1 uses a relative 5% threshold.

For H5, order the evaluation IDs independently per seed by ascending SHA-256 of the UTF-8 string `h5:<seed>:<task_id>`, breaking ties by task ID. Use the same permutation in both conditions. Isolate sessions by job, seed, arm and condition. Warm retrieval can use only eligible earlier tasks in that session. Exclude current tasks, injections, calibration rows and forbidden sources. Record the order and all retrieval decisions.

## Analysis and replication

The independent unit is the task. Seeds are repeated measurements. Preserve all scheduled cells and attempts, including failed and incomplete work. Keep the first valid completion per cell under the registered retry rule. Report first-attempt outcomes, retries and cumulative spend separately. Keep duplicate or mixed identities out of analysis. Match task, seed, framework, budget, estimator, memory condition, injection status and scoring policy except for the declared comparison factor.

For continuous endpoints take the median of the three matched seeds within task and arm. Require all three seeds for the primary pair and all eight cells for interactions. Disclose incomplete pairs and missing endpoints by reason. Preserve valid zeros. Never substitute a monitoring score or a failed run's best output. For rates, retain the registered denominator and cluster uncertainty by task.

Compute a difference of differences for each of S × B, S × I and B × I, averaging equally over the third factor. For S × B at intervention setting i, use Q(1,1,i) − Q(1,0,i) − Q(0,1,i) + Q(0,0,i). The three-way interaction is that difference at i=1 minus i=0. Apply the same contrasts to online USD and token counts. Report signs and magnitudes. Use suppression rates to examine the mechanism behind interference.

Report task medians and 95% intervals from 10,000 paired task bootstrap resamples. Use two-sided paired Wilcoxon signed-rank tests and rank-biserial effects for paired differences, including contrasts against zero. Apply Holm correction across the seven factorial quality comparisons against the reference and four quality interactions. Report secondary cost and token contrasts separately with their own correction families. Show raw and adjusted p-values, ties, complete counts and missing counts. Empty comparisons are inconclusive.

## Exploratory comparisons

Compare the supervised `llm_planner` against the heuristic in separate cold `tce_only` jobs, charging its call to the run. Compare passive `monitor_only` and `single_agent` with the fixed reference. Report AutoGen `full` against its own fixed baseline in a separate boundary-swap stratum. Compare genuine CaptainAgent to that AutoGen reference with the same gateway and spending controls. Record unsupported conditions explicitly. Keep these estimates outside the LangGraph factorial tests. The [integration contract](INTEGRATION_CONTRACT.md) defines the adapter boundaries.

The runner uses the registry for study jobs and approved benchmark tasks. Short ad hoc single runs retain their smoke-test schedules. Each completed study cell must pass the event audit before final scoring. A violation records a failed run with a reason and retains its usage.

The CaptainAgent control uses AG2's native nested chat, expert builder and group manager with text-only gateway callbacks. The captain delegates once, the builder selects two or three named experts, and the group takes one turn per expert in round-robin order. The captain reviews the group and produces the final answer. Planning and review consume supervision budget. The experiment disables code execution and external tools. Invalid delegation, an incomplete group or a missing final answer fails the run. The single-agent control uses one direct generalist response.

Step 40 pairs opportunities, Steps 41–42 establish detection denominators, Steps 43–45 implement the oracle and job ledger, and Step 46 verifies statistical analysis.
