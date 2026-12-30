# Final task scoring

`final-quality-v1` applies to all executable arms on the approved 100-task population. The runner checks the stored task against the frozen manifest before dispatch. Each completed run uses the unique productive output at the greatest step. The runner verifies its content hash and passes the answer verbatim. Missing, blank, ambiguous or corrupted final answers yield a null score. Failed, cancelled and halted runs have null quality. Keep these runs in the missingness report and retain their spend.

| Domain | Version | Inputs and quality |
| --- | --- | --- |
| Code generation | `pytest-verifier-v1` | The frozen dataset, entry point, setup and tests with the candidate source. The trusted Docker sandbox returns 1 for pass and 0 for test failure. |
| Quantitative analysis | `numeric-consistency-v1` | The expected number, unit, tolerance and answer including calculations. Correct earns 1 and wrong earns 0. |
| Research QA | `citation-resolve-v1` | The supplied context, reference, required evidence, frozen citation records and answer. The verifier grades the answer and citation coverage together. |
| Support triage | `r3` | Domain, complete task, reference checklist and answer. Sum the three integer grades and divide by 12. |
| Content generation | `r3` | Domain, complete task, reference checklist and answer. Apply the same scale with the content guidance. |

The three verifier domains use the typed evidence grade. An abstention, unsupported evidence, invalid reference, missing specification, sandbox timeout or infrastructure failure gives null whenever the verifier cannot issue a grade. A malformed judge response, missing reference, denied call, replay miss or exceeded evaluation budget also gives null. Keep genuine zero grades. Never replace an unavailable score with a monitoring composite, a previous answer or a second scorer. The synthetic support fixture retains `support-triage-reference-v0`.

## Accounting and reproduction

The parent run stores the outcome in `quality_composite` and the policy, task hashes, output identity, answer digest, scorer and evidence or missing reason under `manifest_json.final_evaluation`. Online scores stay in their individual layer records. The scorer takes no monitoring settings, role, seed, arm or intervention data. Identical material produces identical evaluation inputs. Live judgments can vary.

The r3 judge uses `gpt-4o-2024-11-20` at temperature zero with the frozen [rubric](JUDGE_VALIDATION.md). Each judgment has a linked `final_evaluation` run with one call, 32,768 tokens, USD 0.75 and 120 seconds as maximums. The gateway requires full input and the pinned model. Admission denies a proposed truncation or downgrade. The evaluation run records its own budget events, decision log, supervision usage, call ID and prompt digest. The judge uses the source job's cache. Replay consumes recorded usage without live spend.

Use `Database.list_runs(arm="final_evaluation")` for evaluation expenses and join via `source_run_id` in each evaluation manifest. Standard run listings cover the experimental cells. The global live ledger counts both, including outstanding reservations. Online supervision remains charged to the experimental run. Local verifiers require zero model calls.

## Calibration and claims

Use only the 25 calibration tasks, five per domain. Check verifier agreement with known passing and failing controls, report abstentions and infrastructure failures by domain, and require exact agreement on every graded control. Track the fraction of completed runs with a grade and the cost per attempted evaluation. Diagnose missingness before freezing the experiment. Keep the 75 evaluation tasks outside selection.

For the judge, the objective is agreement with independent human ratings under the [blinded protocol](JUDGE_VALIDATION.md). Use the weakest unrounded Cohen's κ across the required comparisons. The target is at least 0.6. Apply the documented qualification and withholding rules below that threshold. Step 56 must establish the applicable claim scope before interpreting results. Changes to the scorer, input, model or rubric require a new policy version and fresh validation.
