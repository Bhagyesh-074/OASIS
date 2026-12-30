# ADR-018 — Run ownership and event order

**Accepted design for implementation.** The [architecture](ARCHITECTURE.md) defines three points of control. The runner owns the job and its records. The framework owns execution. The supervisor decides how to respond to completed outputs. This keeps scheduling inside the framework and lets every adapter use the same budget, monitoring and replacement policies.

At baseline `ea0150e`, [the adapter](../src/oasis/adapters/base.py) yields content and [the runner](../src/oasis/eval/runner.py) generates a second answer. The [cancel endpoint](../src/oasis/api/routes_runs.py) can also report cancellation before the worker finishes. In an offline probe, cancelling during the first call still allowed two further calls and a final `completed` write. The rules below define the target behavior.

## Ownership and ordering

1. **Pre-execution.** The runner reserves one attempt and run per execution. Before planning, it persists the run and creates its budget, decision log, sinks, supervisor and adapter. CM supplies an eligible seed configuration or TCE estimates the team. RBE prices it and records any reductions. The runner persists the final team and initial agent instances, then passes a turn callback bound to the run’s Gateway in the configuration for `build`. The framework chooses the next turn and maintains conversation state. The same lifecycle applies to API, CLI and matrix jobs.
2. **Model calls.** The adapter invokes the Gateway inside the turn. Planning, judging and generated handoffs use the same Gateway with `purpose=supervision`. Every request gets a call ID and an RBE verdict before dispatch. Recheck cancellation at dispatch, including after admission. A halt records the verdict, stops dispatch and returns the best available output with `halted_budget`. For allowed, downgraded or truncated calls, record the effective request, response and actual usage once. Settle reservations against actual cost. Replay uses recorded responses in order with zero network traffic.
3. **Completed outputs.** The adapter yields the completed message with its slot, agent and contributing call IDs. The runner persists that content once and delivers the same output to the supervisor before the next turn. The adapter resumes only after supervision and any immediate intervention finish. The supervisor scores eligible productive outputs, stores L1, conditional L2 and applicable L3 separately, then updates the agent's window. Supervision responses feed their requesting operation directly. The supervisor returns a decision to continue, halt or request a replacement. The runner coordinates interventions through the adapter.

When the supervisor flags an agent, the replacement engine checks the cap, template history and adapter capability. It selects a template for the breached dimension and requests handoff budget. A refusal records `replacement_denied_budget` and leaves the current agent active. A grant permits handoff preparation. The runner records a pending replacement and asks the adapter to apply it. LangGraph can confirm before the next turn. AutoGen must report application at a task boundary. CrewAI reports unsupported. Only confirmation changes the active instance, counts a swap and starts a fresh window. Preserve prior state and link the incoming agent to its predecessor. Cancel an unapplied request at teardown.

### Template selection and recovery

The full runner reads the same [template library](../config/templates.yaml) for initial roles and replacements. Estimated teams start on `fast_cheap`. Each turn uses the role name in “You are the {role} agent.” followed by the template instructions. A merged role keeps the selected model, template, temperature and instructions together. A replacement keeps the slot and receives the new instructions and handoff.

| Template | Pinned model | Temperature | Estimated USD per 1,000 tokens | Instructions |
|---|---|---:|---:|---|
| `fast_cheap` | `gpt-4o-mini-2024-07-18` | 0.2 | 0.001 | Work on the task and use prior agent output where helpful. |
| `accurate_slow` | `gpt-4o-2024-11-20` | 0.2 | 0.010 | Check the task requirements and prior work carefully. Correct errors and verify the answer before responding. |

These provisional rates use RBE projections. The handoff request records the selected model rate separately from the reservation. The default reservation estimates one token per four characters of summary and context, with a minimum of ten tokens plus 100 framing tokens at $0.00001 per token. The Gateway accounts for actual model calls.

The engine takes the first eligible candidate from [replacement.yaml](../config/replacement.yaml). The table assumes a fresh slot with capacity and a supporting adapter. Unknown dimensions use the composite list.

| Breach | Ordered candidates | Starting on fast_cheap | Starting on accurate_slow |
|---|---|---|---|
| Relevance | accurate_slow, fast_cheap | accurate_slow | fast_cheap |
| Factuality | accurate_slow | accurate_slow | Exhausted |
| Adherence | accurate_slow | accurate_slow | Exhausted |
| Completeness | accurate_slow | accurate_slow | Exhausted |
| Efficiency | fast_cheap | Exhausted | fast_cheap |
| Composite or unknown | accurate_slow, fast_cheap | accurate_slow | fast_cheap |

The slot excludes its starting template and every confirmed replacement. Once both templates have served, all dimensions are exhausted. A denial leaves the candidate available. The engine rejects stale agents and mismatched templates. An outstanding boundary request reserves a cap slot and blocks another request for that role. Only confirmation increments the swap count.

| Check in order | Outcome | Handoff request |
|---|---|---|
| Confirmed swaps plus pending requests fill the run limit | `denied_cap` | None |
| Every candidate is excluded | `denied_exhausted` | None |
| Adapter declares no swap capability | `unsupported_adapter` | None |
| RBE refuses the reservation | `denied_budget` | One refusal |
| Adapter declines after a grant | `unsupported_adapter` | One grant, then release |

Each full window of consecutive scores strictly below threshold starts a breach episode. The monitor emits one flag during sustained weakness. A duplicate flag records `replacement_duplicate_flag` without another request or event. After denial, a score at or above threshold ends the episode. Only a fresh full window below threshold can trigger reconsideration. The configured window requires three weak outputs. A confirmed swap starts a separate window for the successor.

The runner writes events to storage before publishing them to subscribers. Each automated decision carries its inputs, component and human-readable justification.

On normal completion, evaluate final quality independently under the [final scoring policy](FINAL_SCORING.md). On every exit, tear down any acquired adapter once, record cleanup failures and reconcile totals. Only a qualifying completed run may seed CM. Under the terminal lock, resolve cancellation, record the memory decision, seal the log and commit the terminal result with any eligible memory write. Publish `run_completed` after commit. A teardown failure prevents successful completion.

## Identity contract

| Identifier | Owner and relationship |
| --- | --- |
| `task_id`, `job_id` | The task source assigns the task ID. The scheduler assigns the job ID for a matrix. A standalone request can omit the job. |
| `attempt_id`, `run_id` | The runner reserves a fresh attempt per execution or retry, linked to the scheduled task and condition. Each attempt owns one run. The runner adopts an API-reserved run ID or allocates one. Retries retain the original attempt history. |
| `role_slot`, `agent_id` | The runner assigns a stable slot within the run and a globally unique ID per agent instance. A replacement inherits the slot and gets a new instance ID. Role names and framework node names are labels. |
| `call_id` | The Gateway allocates one ID per request, including retries. Admission, accounting and raw records share it. Link supervision to its triggering operation. A prompt hash identifies request content and may repeat. |
| `output_id` | The runner assigns one ID per completed message and links it to the run, slot, agent and contributing calls. Scores use the output ID and layer. |
| `decision_id` | The run's decision log allocates an ID for each decision. Inputs reference the relevant calls, outputs or replacement. |
| Replacement ID | The replacement engine assigns `event_id` when it opens the request. Carry it through admission, application and follow-up. Link the triggering output, outgoing agent and any confirmed successor. |

Reject conflicting identities before dispatch. The [database](DATABASE.md) and [API](API_SPEC.md) need explicit mappings for attempt, slot, call and replacement links. The existing run uniqueness constraint also needs to accommodate retries and separate jobs.

## Cancellation

The API submits a cancellation request to the run owner. Serialize acceptance with dispatch and terminal commitment. A queued cancellation prevents startup. For a running attempt, acceptance closes admission to new work and prevents further interventions. Let an in-flight call settle once, preserving its usage and any completed output. Release unused reservations, discard pending swaps, finish teardown and seal the log. Commit `cancelled` once with final totals and publish one terminal event. A late worker cannot overwrite the terminal status. A client disconnect during the wait leaves the cancellation in effect.

The cancel endpoint waits for the terminal commit and returns its status. Repeated or late requests return the existing terminal result. This requires widening the current response schema to allow a run that already finished. A cancellation accepted before final commitment takes precedence over a later success. Preserve cleanup errors in the status detail.

## Example trace

This is a design fixture for support triage. Short IDs stand for unique values. Every row belongs to task `T1`, job `J1`, attempt `A1` and run `R1`. TCE estimates a team of one. After planning, the runner assigns slot `S1` with agent `G1` on `fast_cheap`. The fixture uses the arithmetic mean of available layers, a three-output window, a 0.50 flag threshold, a 0.50 L2 floor and no L3 verifier. Each audit draw for O4–O6 is 0.60, above the 0.10 audit fraction.

| Order | Slot | Agent | Call | Output | Decision | Replacement | Event |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | — | — | — | — | D1 | — | CM misses. |
| 2 | — | — | — | — | D2 | — | TCE sizes the team. The projected team fits the budget. The runner stores the plan. |
| 3 | S1 | G1 | C1 | O1 | D3 | — | RBE admits the productive call. The adapter yields O1. |
| 4 | S1 | G1 | — | O1 | D4 | — | L1 of 0.20 triggers L2. |
| 5 | S1 | G1 | C2 | O1 | D5 | — | RBE admits the judge. L2 of 0.40 gives a composite of 0.30. |
| 6 | S1 | G1 | C3 | O2 | D6 | — | RBE admits the next turn. The adapter yields O2. |
| 7 | S1 | G1 | — | O2 | D7 | — | L1 of 0.30 triggers L2. |
| 8 | S1 | G1 | C4 | O2 | D8 | — | RBE admits the judge. L2 of 0.50 gives a composite of 0.40. |
| 9 | S1 | G1 | C5 | O3 | D9 | — | RBE admits the next turn. The adapter yields O3. |
| 10 | S1 | G1 | — | O3 | D10 | — | L1 of 0.30 triggers L2. |
| 11 | S1 | G1 | C6 | O3 | D11 | — | RBE admits the judge. L2 of 0.40 gives a composite of 0.35. |
| 12 | S1 | G1 | — | O3 | D12 | — | The supervisor flags the composite for O1–O3 with a mean of 0.35. |
| 13 | S1 | G1 | — | O3 | D13 | E1 | RE requests a handoff to `accurate_slow`. |
| 14 | S1 | G1 | — | O3 | D14 | E1 | RBE grants the handoff reservation. |
| 15 | S1 | G2 | — | O3 | D15 | E1 | LangGraph confirms G1 → G2. The runner records application and preserves history. |
| 16 | S1 | G2 | C7 | O4 | D16 | E1 | RBE admits the next turn with the new prompt and model. The adapter yields O4. |
| 17 | S1 | G2 | — | O4 | D17 | E1 | L1 of 0.80 passes the floor. The supervisor skips L2. |
| 18 | S1 | G2 | C8 | O5 | D18 | E1 | RBE admits the next turn. The adapter yields O5. |
| 19 | S1 | G2 | — | O5 | D19 | E1 | L1 of 0.90 passes the floor. The supervisor skips L2. |
| 20 | S1 | G2 | C9 | O6 | D20 | E1 | RBE admits the next turn. The adapter yields O6. |
| 21 | S1 | G2 | — | O6 | D21 | E1 | L1 of 0.85 passes the floor. The supervisor skips L2 and writes `quality_after=0.85` once for E1. |
| 22 | S1 | G2 | — | O6 | D22 | E1 | Local final evaluation qualifies the run for memory. The runner records the CM decision and commits completion. |

An em dash marks an identifier that does not apply yet or is outside the event. The handoff uses local context. Its reservation settles against actual usage without adding a provider call. Six productive calls and three judge calls produce six agent outputs, nine layer scores and nine charges. Judge calls C2, C4 and C6 link to their evaluated outputs. O3 belongs to G1 throughout E1. G2 first produces O4. The post-swap mean measures the new agent's window. Final task quality comes from the independent evaluation.
