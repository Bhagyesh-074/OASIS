OASIS — API Specification
Base URL http://localhost:8000 · Version prefix /v1 · Auth X-API-Key static header, development only · Content type application/json

Conventions
All identifiers are ULIDs. All timestamps are RFC 3339 UTC. Errors follow a single envelope:

```
{ "error": { "code": "budget_infeasible", "message": "No team of size >=1 fits max_cost_usd=0.001", "details": {"binding": "cost"} } }
```

Codes in use: validation_error, budget_infeasible, unknown_domain, adapter_unsupported, run_not_found, cache_miss_in_replay, global_spend_limit.

Shared objects
```
// Budget — exactly four dimensions
{ "max_tokens": 200000, "max_cost_usd": 0.75, "max_wall_seconds": 300, "max_calls": 60 }

// TeamConfig
{
  "config_id": "01J...",
  "team_size": 3,
  "origin": "estimator",              // estimator | memory | baseline | oracle
  "topology": "hub_and_spoke",        // linear | hub_and_spoke | parallel
  "roles": [
    { "role": "researcher", "template_id": "accurate_slow",
      "model": "gpt-4o-mini-2024-07-18", "temperature": 0.2,
      "est_tokens": 42000, "est_cost_usd": 0.11 }
  ],
  "justification": "MVTS=3 from subtasks=4, skill_clusters=3, dep_density=0.42"
}
```

Estimation and planning
POST /v1/estimate — complexity only, no side effects.

```
// request
{ "statement": "Summarise three papers on X and produce a cited comparison table.",
  "domain": "research_qa", "estimator": "heuristic" }
// 200
{ "mvts": 3,
  "subscores": { "subtask_count": 4, "skill_clusters": 3, "dep_density": 0.42 },
  "weights": { "subtask_count": 0.4, "skill_clusters": 0.4, "dep_density": 0.2 },
  "contributions": { "subtask_count": 0.171429, "skill_clusters": 0.114286, "dep_density": 0.084 },
  "subtasks": ["retrieve papers", "extract claims", "compare", "format table"],
  "justification": "…", "latency_ms": 63 }
```

POST /v1/plan — memory lookup, estimation and pre-execution enforcement; returns the configuration that would be spawned. The response includes decisions for this preview, associated with the configuration ID. A preview creates no run.

```
// request
{ "statement": "…", "domain": "code_generation", "budget": { … },
  "use_memory": true, "framework": "langgraph", "pareto": false }
// 200
{ "config": { …TeamConfig… },
  "memory_hit": { "mem_id": "01J…", "similarity": 0.91, "prior_quality": 0.87 },
  "enforcement": {
    "feasible": true,
    "reductions": [ { "from_size": 4, "to_size": 3, "binding": "cost",
                      "merged": ["reviewer","formatter"],
                      "justification": "projected 0.91 USD > budget 0.75 USD" } ],
    "projection": { "tokens": 138000, "cost_usd": 0.62, "wall_seconds": 210, "calls": 41 }
  } }
```

With "pareto": true the response adds budget_frontier, an array of three points each holding a budget, a projected configuration and an expected-quality estimate. This endpoint is the C-priority FR-10 and may be absent.

Runs
POST /v1/runs — start a run. Returns immediately with 202.

```
// request
{ "task_id": "mbpp_0421",            // or inline "statement" + "domain"
  "budget": { … },
  "arm": "full",                      // see ablation arms below
  "framework": "langgraph",
  "seed": 1,
  "mode": "live",                     // live | replay
  "injection": { "enabled": true, "rate": 0.15, "types": ["numeric_perturb"] } }
// 202
{ "run_id": "01J…", "status": "queued", "events_url": "/v1/runs/01J…/events" }
```

For a single `tce_rbe` run, set `use_memory` to true to request a lookup before sizing. The default keeps the comparison independent of stored configurations. The runner excludes the current task and run. A miss records the proposed size and all three weighted contributions before budget reduction. A hit uses the stored roles and fresh agents. The runner records the memory ID and similarity and applies budget reduction without calling an estimator. The `full` arm requires memory lookup. The LangGraph path runs monitoring and automatic replacement. A confirmed swap commits both agent records and the replacement event together. The incoming agent's first complete window updates `quality_after` once. The frozen benchmark uses the [final scoring policy](FINAL_SCORING.md). Ad hoc support-triage fixtures with a reference use normalized exact match. A completed, compliant live run with qualifying quality stores the active configuration in memory. Missing references leave quality null. AutoGen confirms replacements at a task boundary.

Select `monitor_only` explicitly to score productive outputs on the fixed team. The run stores each layer independently and records the combined observation in `monitor_scored`. A sustained breach records `flag_agent`. The arm keeps the original agents and schedule. A task without a verifier has no L3 score. A missing implementation or unavailable result produces a null L3 composite and a reason. Missing or invalid required evidence stops monitoring before the window advances.

A memory-enabled run can supply `memory_scope` with a `session_id`, zero-based `position` and `condition` of `warm` or `cold`. The optional `task_order` fixes the entire permutation. `forbidden_task_ids` and `forbidden_run_ids` exclude further sources. Standalone runs default to a private session at position zero. A preview can set `memory_run_id` to use an existing run’s scope for the same task. Benchmark jobs default to `memory_condition: cold`. Warm jobs process positions in order and isolate each seed and arm.

For a budgeted run with TCE, set `estimator` to `llm_planner` to request a supervised planning call on a miss. The default is `heuristic`. The standalone estimate endpoint supports the heuristic and directs planner requests to `/v1/runs` for budget enforcement. A run manifest records the estimator and retries preserve it.

The [comparison design](EXPERIMENT_DESIGN.md) defines eight factorial arms and four controls. Select `framework: "autogen"` for `captainagent`. Its `ag2_captainagent` topology contains the captain and the model-selected experts. The runner records expert messages and the final captain answer. LangGraph supports immediate swaps and AutoGen confirms swaps at boundaries.

GET /v1/runs/{run_id}

```
{ "run_id": "01J…", "task_id": "mbpp_0421",
  "task_statement": "Write a sorting function", "status": "completed",
  "status_detail": null,               // "halted_budget" | "adapter_error" | …
  "arm": "full", "seed": 1, "framework": "langgraph",
  "config": { …TeamConfig… },
  "budget": { "max_tokens": 200000, "max_cost_usd": 0.75,
              "max_wall_seconds": 300, "max_calls": 60 },
  "totals": { "tokens": 141230, "cost_usd": 0.58, "wall_seconds": 187, "calls": 39,
              "supervision_tokens": 16880, "supervision_share": 0.12 },
  "compliance": { "tokens": true, "cost": true, "wall": true, "calls": true, "all": true },
  "quality": { "composite": 0.86, "l3_verifier": 0.90, "l2_judge": 0.84,
               "judge_model": "gpt-4o-mini-2024-07-18", "rubric_version": "r3" },
  "replacements": 1, "replacements_denied": 2, "replacements_pending": 0,
  "best_output": null,
  "final_output_ref": "artifacts/01J….md" }
```

For a budget halt, `best_output` contains the selected `output_id` and `content` from the stored turn. The runner uses the highest available composite score, with the latest turn breaking ties. For monitored runs, only completed observations qualify. When no scores exist it returns the latest turn. A halt before any output returns null. The halt decision records the selected ID and the final artifact reference is null.

Run detail includes `attempt_id`, `job_id`, `retry_of_run_id`, `oracle_k` and `replay_session_id`. The last four can be null. The replacement count includes confirmed swaps only.

GET /v1/runs/{run_id}/events streams server-sent events. Stored budget, score and replacement records are replayed on connection. Live events use the same field names. Consumers update existing entries by event ID or score ID. The terminal event is `run_completed`.

Each `score_computed` event represents one output and layer. A replacement uses `replacement` for pending, executed and cancelled outcomes. A refusal uses `replacement_denied`. The budget refusal retains the RBE decision name and the original replacement ID. These examples show the identifying fields.

```
event: score_computed
data: {"run_id":"r1","score_id":"s1","output_id":"o1","layer":"l3_verifier","composite":null,"rubric_version":null,"details_json":{"task_id":"t1","verifier":"pytest","version":null,"applicable":true,"valid":false,"outcome":"unavailable","reason":"No verifier is registered for the declared task."}}

event: replacement_denied
data: {"run_id":"r1","event_id":"e1","output_id":"o1","step":3,"out_agent_id":"a1","in_agent_id":null,"outcome":"denied_budget","decision":"replacement_denied_budget","reason":"budget","template_id":"accurate_slow","swap_mode":null,"handoff_tokens":8200,"justification":"Handoff would exceed the token budget by 5100."}
```

A `replacement_denied` event reports `reason` as `budget`, `cap`, `template_exhausted` or `unsupported_adapter`. The corresponding outcomes are `denied_budget`, `denied_cap`, `denied_exhausted` and `unsupported_adapter`. Only a budget refusal includes `decision: "replacement_denied_budget"`. The decision history identifies the engine's reason for each denial.

GET /v1/runs/{run_id}/decisions — the full XAI trail.

```
{ "decisions": [
  { "decision_id":"01J…","ts":"2026-10-04T09:12:03Z","component":"RBE",
    "decision":"reduce_team","inputs":{"from":4,"to":3,"binding":"cost"},
    "justification":"projected cost 0.91 USD exceeded declared 0.75 USD; merged reviewer+formatter (cosine 0.79)" },
  { "decision_id":"01J…","component":"RE","decision":"replace_agent",
    "inputs":{"dimension":"factuality","value":0.44,"threshold":0.60,
              "window":3,"template":"accurate_slow"},
    "justification":"factuality below threshold for 3 consecutive outputs; substituted accurate_slow" }
] }
```

POST /v1/runs/{run_id}/cancel — 200 with the committed `run_id` and final `status`. An accepted cancellation stops new calls and waits for in-flight accounting and cleanup. Repeated requests return the stored result. If the run has already finished, the endpoint preserves `completed`, `failed` or `halted_budget`. An unknown run returns 404. See [ADR-018](INTEGRATION_CONTRACT.md).

Memory and templates
GET /v1/memory/search?run_id=01J…&statement=…&k=3&exclude_run=01J… returns the recorded run’s eligible neighbours with cosine similarity, prior_quality, prior_cost_usd and the stored config. The statement must match the run’s task. Omit run_id for an empty result. The optional exclude_run narrows the search. DELETE /v1/memory resets retrieval across runs between ablation arms. Retired entries remain in SQLite for historical team references. GET /v1/templates lists the Agent Template Library: fast_cheap, accurate_slow, and the per-domain specialists, each with model, temperature, system-prompt hash and mean historical cost.

Benchmark orchestration
POST /v1/benchmark/jobs launches an evaluation matrix job. The only accepted split is `eval`. An installed benchmark must match the approved manifest. The job selects its 75 evaluation tasks and excludes ad hoc rows. An incomplete or changed population returns HTTP 422.

```
{ "name": "ablation-v3",
  "task_split": "eval",
  "arms": ["vanilla_fixed","tce_only","rbe_only","tce_rbe","rtpm_re","tce_rtpm_re","rbe_rtpm_re","full"],
  "framework": "langgraph",
  "estimator": "heuristic",
  "seeds": [1,2,3],
  "budget_profile": "moderate",
  "concurrency": 8,
  "mode": "live" }
```

The default job uses the eight factorial arms. Use a separate `tce_only` job with `estimator: "llm_planner"` for the planner comparison. Use `framework: "autogen"` for the native CaptainAgent job. Matrix runs use six opportunities per slot for the factorial and passive controls. The single-agent control makes one generalist call. The captain delegates once to its selected group. The run manifest records the framework, estimator, switches and schedule.

GET /v1/benchmark/jobs/{job_id} reports progress, spend to date and failures. GET /v1/metrics/summary?job_id=… returns the aggregate table: per-arm median quality, agent count, cost, tokens, compliance rate, detection recall per failure type, replacement counts and denials, supervision share, with bootstrap CIs and Wilcoxon p-values against the named reference arm.

Operational
GET /healthz returns component readiness including whether spaCy and SBERT models are loaded. GET /v1/version returns git commit, config hashes and pinned model identifiers. GET /v1/spend returns settled live spend in cumulative_spend_usd and outstanding or uncertain exposure in reserved_usd. Run creation, benchmark submission and planning return 429 with global_spend_limit when available capacity is exhausted. Runs and benchmarks default to replay. Explicit live requests with incomplete provider settings return 503 with live_configuration_required.
