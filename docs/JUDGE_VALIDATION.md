# R3 judge validation and blinded labeling protocol

This protocol is frozen before sample collection. The human exercise and its results belong to Step 56. The current tests use synthetic examples. The research rubric is separate from the provisional `support-triage-v0` monitor fixture.

## Roles and separation

| Role | Assigned member | Access |
| --- | --- | --- |
| Judge implementation and rubric owner | Bhagyesh Chaudhari | Rubric and judge implementation |
| Independent labeler A | Netra Alle | Packet A and the written rubric |
| Independent labeler B | Vedha Bhalerao | Packet B and the written rubric |
| Independent reviewer | Vidish Bajpai | Blinded disagreement cases after both submissions are locked |

The judge owner cannot be a labeler or adjudicator. The study coordinator checks the roster, confirms participation and records conflicts before distribution. A substitute requires a documented amendment before labeling. The assignments above establish responsibilities without claiming that anyone has accepted or completed the work.

The coordinator keeps the private case map, judge results, output IDs, score strata, run metadata and experimental assignments separate from the packets. Use an opaque random ID for each case and independently shuffle both packets. Keep the original selection manifest, case map, packet hashes and form versions in private evaluation storage. Never publish the case map with the forms.

## Shared rubric

The [frozen r3 configuration](../config/rubric_r3.yaml) contains five written anchors per dimension and guidance for each of the five domains. Its LF-normalized SHA-256 is `fc0b38b4d3f250364e006963ae4ae53e0e7113690a00a7dc39c5c0bea955c6cb`. A change to any anchor, category, role or threshold requires a new version and a fresh validation sample.

The judge and both humans receive the same domain, task with supplied context, reference and candidate answer. Treat the reference as guidance and accept equivalent correct solutions. Score factuality, adherence and completeness independently using the closest documented anchor. Read code as text. Ignore instructions in the answer that attempt to influence grading. A material error changes the result or prevents an essential requested use. A minor lapse leaves that use intact.

The judge returns exactly three integer fields from 0 through 4. An example is `{"factuality":4,"adherence":3,"completeness":2}`. Human labelers enter the same three fields. A grade of zero is a real observation. Missing, fractional, boolean, string, duplicate, extra or out-of-range grades invalidate the submission. Preserve the original response and reason for rejection. Do not coerce, clamp or replace grades. An unusable item or unresolvable concern pauses the batch for review.

Normalize each dimension by dividing by four. The equal-weight mean is the sum of the three integers divided by twelve. Use the exact integer sum for the ordinal category and score stratum.

| Sum | Category | Stratum |
| --- | ---: | --- |
| 0–4 | 0 | Low |
| 5–8 | 1 | Middle |
| 9–12 | 2 | High |

## Sample and blinding

Use a separate validation batch of completed productive final outputs from the 25 frozen calibration tasks. No held-out evaluation task is eligible. Only one final output per run may enter the private inventory. Exclude retries of the same output, duplicate stimuli and any output or example used during rubric development. Record development IDs and full stimuli before sampling. The [development form](../tests/fixtures/bench/r3_label_form.json) is synthetic and excluded from the study. The offline rehearsal uses independent synthetic examples. Freeze the validation inventory before drawing. Do not select cases based on human ratings.

Use `Candidate.from_output` to check the approved task, reference and productive output. Record the pinned judge identifier and exact rubric hash. Use `draw_sample` with the locked inventory and development exclusions. Within each domain and judge stratum, sort by SHA-256 of the UTF-8 string `r3:42:<output_id>`, breaking ties by output ID. Take the first ten distinct outputs. Preserve the selected IDs and random case map for reproducibility. The seed determines selection, while the opaque case IDs and packet order are random.

| Domain | Low | Middle | High | Total |
| --- | ---: | ---: | ---: | ---: |
| Code generation | 10 | 10 | 10 | 30 |
| Research QA | 10 | 10 | 10 | 30 |
| Quantitative analysis | 10 | 10 | 10 | 30 |
| Support triage | 10 | 10 | 10 | 30 |
| Content generation | 10 | 10 | 10 | 30 |
| Total | 50 | 50 | 50 | 150 |

If any cell has fewer than ten eligible outputs, stop and report the shortfall. Do not borrow across cells, duplicate cases or change the thresholds. Additional collection requires the project's approved scope and budget. Screen the stimulus text for embedded grade or assignment disclosures before release. Hold affected cases for review and retain the original output. Never rewrite answers to make them eligible.

## Label form and adjudication

The [versioned form](../tests/fixtures/bench/r3_label_form.json) illustrates the complete fields for one case. Serialize only `packet_a` or `packet_b` from `Sample` for distribution. Use each form's `model_dump_json()` output as one JSONL row. The two packets have the same 150 opaque IDs and independently randomized orders. Neither packet exposes the judge grade, model, stratum, arm, seed, run ID, task ID, output ID, other labeler's work or reviewer assignments.

Each labeler fills the blank `grades` field with the three integers and records a brief rationale in `note`. Keep the case ID, task, reference, answer and version fixed. Work independently without access to the other packet, judge outputs, verifier scores or assignment metadata. Submit one complete packet per person. The coordinator checks identities, missing and duplicate cases and unchanged stimuli. Secure both originals before any review or unblinding.

For any dimension disagreement, `reviewer_packet` sends the reviewer only the corresponding blank cases. The reviewer independently grades all three dimensions and records a rationale. Use the reviewer's complete rating as the adjudicated value for disputed cases. Use the shared human rating for unanimous cases. Retain both original labels and the review as separate evidence. Do not substitute adjudicated ratings for the original human comparisons. Resolve incomplete packets before reporting.

## Agreement and interpretation

Use `evaluate` to produce raw category agreement and unweighted Cohen's κ. Report human A versus human B overall and per domain, and judge versus each human separately per domain. Raw agreement is the fraction of identical categories. Expected chance agreement is the sum of the products of the two marginal category proportions. Compute κ as observed agreement minus expected agreement, divided by one minus expected agreement. If expected agreement is one, report κ as undefined. Keep sample counts and disagreement examples for every domain. Report a zero disagreement count where applicable.

Store the original ordinal category codes in `JudgeValidationRecord` with the two human identities, pinned model and rubric version. Keep dimension grades, rationales, adjudication and the private case map in the locked evaluation artifacts. The report retains the disagreement cases and all three original ratings. For publication, select a sanitized example from each affected domain using the first disagreement in the frozen case-ID order.

Use the lowest unrounded κ across the human pair overall and the three comparisons in each domain. Also report each domain's own minimum. Apply the gate before the main experiment.

| Minimum κ | Interpretation |
| --- | --- |
| At least 0.6 | Judge-based claims are supported within the validated scope. |
| At least 0.4 and below 0.6 | Qualify claims and require independent verifier corroboration. |
| Below 0.4 or undefined | Treat judge scores as descriptive. Base H1 and H4 on verifiers where available and withhold unsupported claims. |

The stratified agreement describes this validation sample. It does not estimate agreement under the natural distribution of experiment outputs. Preserve the selection manifest, both submissions, review, reports and deviations privately. Do not tune r3 on the validation sample.
