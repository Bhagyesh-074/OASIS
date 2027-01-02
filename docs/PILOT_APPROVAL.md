# Step 53 — Capped Pilot Approval Record

- **Status:** Closed after capped pilot execution (provider: **Gemini** free tier; **no credentials stored in this repository**; see [PILOT_REPORT.md](PILOT_REPORT.md) and [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md))
- **Date:** 2027-01-01 (updated 2027-01-02)
- **Authorized by:** Repository owner (explicit approval for Gemini free-tier pilot and calibration batch)
- **Plan references:** Step 53 · `V13` · `R08` · `NFR-3` · `NFR-5`
- **Prerequisite evidence:**
  - Step 51 overhead protocol merged at `ae972c3` (PR #68)
  - Step 52 offline rehearsal merged at `d1499bc` (PR #69; 342-cell `factorial8` run `baselines-03/verify52-full`, `REHEARSAL_EXIT=0`, `NETWORK_ATTEMPTS=0`)
  - Gemini provider support merged at `3251b5f` (PR #73), GA major.minor pinning at `3b188fc` (PR #75), env model routing / `seed` omission / `timeout=60` at `a49b6cf` (PR #76)
  - Step 54 live Gemini pilot merged at `75b1498` (PR #77; `docs/PILOT_REPORT.md`, `50` cached calls, `secret_findings: 0`)
  - Step 55 live Gemini calibration merged at `4bd1ab0` (PR #78; `docs/CALIBRATION_REPORT.md`, `37` cached calls, `eval_tasks_touched: 0`)

> **Authority boundary:** Configuration files (`config/budget_profiles.yaml`, `.env.example`, etc.) grant **no** spending authority. Any study-scale run beyond the capped pilot/calibration batches requires a separate Step 57 freeze and explicit owner authorization.

## 1. Authorized Pilot Scope

- **Execution order:** Complete offline packaging and rehearsal (**Steps 63–64** and offline docs) first, before any live Step 54 calls.
- **Task split:** **Development / non-held-out tasks only.** Frozen `eval`-split benchmark tasks are strictly prohibited during the pilot (FR-3).
- **Primary pilot matrix:** `5` development tasks × `1` seed × `8` factorial arms (`vanilla_fixed`, `tce_only`, `rbe_only`, `tce_rbe`, `rtpm_re`, `tce_rtpm_re`, `rbe_rtpm_re`, `full`).
- **Recommended first smoke:** Execute `1` development task on `single_agent` (seed `1`) before launching the full 40-run (`720`-call) pilot matrix, per `docs/DEPLOYMENT.md`.
- **Projected calls (measured from `verify52-full`):**
  - Per task across `factorial8` (1 seed): `18 + 6 + 18 + 6 + 36 + 12 + 36 + 12 = 144` calls.
  - Across `5` tasks × `1` seed: **`720` calls max** (`40` runs).
  - Reference measurements from other jobs (out of pilot default scope unless separately authorized):
    - `oracle` (`k=1..5`, 5 tasks × 3 seeds): `1,350` calls (`6–30` calls/run)
    - `detection` (`monitor_only`, 5 tasks × 3 seeds): `540` calls (`36` calls/run)
    - `memory` (`full`, cold+warm, 5 tasks × 1 seed): `120` calls (`12` calls/run)

## 2. Planned Provider & Model Pinning (`src/oasis/gateway/live.py`, NFR-5)

- **Planned provider:** Google Gemini API via `GEMINI_API_KEY` (free tier selected by owner; `num_retries=0`, plain-text messages only, `tool_schema` disabled, aliases prohibited).
- **Gateway support status:** `src/oasis/gateway/live.py` supports both `OASIS_LLM_PROVIDER=openai` (`OPENAI_API_KEY`, pinned `gpt-4o-*`) and fail-closed `OASIS_LLM_PROVIDER=gemini` (`GEMINI_API_KEY`, `gemini/` prefix required, `num_retries=0`, `tool_schema` disabled).
- **Verified Google AI Studio endpoint note (read-only `models.list` probe, 0 tokens):** Google AI Studio returns HTTP 404 on dated/numbered suffixes (e.g. `gemini-3.5-flash-lite-07-2026`, `gemini-2.5-flash-001`) and serves explicit major.minor GA endpoints (`gemini/gemini-3.8-flash`, `gemini/gemini-3.5-flash-lite`). `is_pinned_model()` accepts those major.minor IDs while still rejecting `-latest` aliases and missing `gemini/` prefixes. For full reproducibility (`ADR-015`), record the API response `model` version and JSONL replay cache alongside every run.
- **Note on free-tier data terms:** Verify Google AI Studio / Gemini API free-tier data-retention and training terms before sending any task prompts, and confirm no sensitive or private content is included.

## 3. Spend Caps, Free-Tier Quotas & Cost Controls

| Control | Pilot Value | Enforcement |
|---|---|---|
| `OASIS_SPEND_CEILING_USD` (cumulative cap) | **`$0.01` minimum (free tier) / hard stop `$5.00` if paid fallback approved** | `SpendLedger` requires strictly positive ceiling and blocks new calls at ceiling |
| `OASIS_SPEND_KILL_MULTIPLIER` | **`1.2`** | Worker exits with code `70` |
| `OASIS_PER_RUN_MAX_COST_USD` | **`$0.75`** | Terminates single run regardless of declared budget |
| `OASIS_LIVE_MAX_OUTPUT_TOKENS` | **`1024`** | Passed as `max_tokens` on every live request |
| `OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS` | **Pending verification** (confirm Gemini rate/bound for chosen pinned model before Step 54) | Conservative pre-dispatch reservation covering input + output |

- **Rate limits:** Gemini free tier enforces RPM/RPD quotas; keep concurrency low (`1–2`) during Step 54 and record any quota errors cleanly without auto-retrying inside LiteLLM (`num_retries=0`).
- **Expected cost:** **`$0.00`** while strictly within Gemini API free-tier quotas (if a billing-enabled project is used instead, verify published per-1M rates and enforce a positive ceiling before running).

## 4. Data Handling & Credentials

- Development inputs only; **no private, confidential, or PII content** (JSONL caches scrub API keys/secrets, not task text).
- `GEMINI_API_KEY` and `OASIS_API_KEY` remain exclusively in the operator's local environment variables — never committed, logged, copied into artifacts, or shared in chat.
- Every JSONL cache must pass `scan_secrets()` with `0` findings after collection.
- All workers must share a single persistent SQLite database backed up prior to starting live calls, with migration 006+ applied (`python -m oasis.db.migrate`).

## 5. Cache Storage Estimate

- Measured offline `FakeLLM` JSONL cache size (`verify52-full`): `3.6 MB` for `120` runs / `2,160` calls (`~1.7 KB/call`), `~7.5 MB` across all 5 rehearsal jobs.
- Expected pilot cache + SQLite snapshot budget (accounting for longer live responses): **`10–50 MB`**.

## 6. Stop Conditions (Fail-Closed)

Stop the pilot immediately and investigate before resuming if any of the following occur:

1. Cumulative spend reaches `OASIS_SPEND_CEILING_USD` or emergency kill multiplier (exit `70`).
2. Any run hits `OASIS_PER_RUN_MAX_COST_USD` or encounters unexpected billing charges (e.g., accidental paid-tier usage).
3. Provider timeout or crash with uncertain billing/quota state — **leave capacity reserved in `SpendLedger`; never reset the ledger to recover capacity.**
4. Observed `response.model` drifts from the pinned model IDs configured for the pilot.
5. Any held-out `eval`-split task enters the pilot job or any provenance/manifest validation fails.
6. `scan_secrets()` reports any finding in recorded caches or sidecars.

## 7. Fallback Plan

- Default execution mode remains `OASIS_MODE=replay` with `FakeLLM` and zero network access.
- Complete all offline deliverables first: **Step 63** (package offline demo), **Step 64** (workflow & recovery rehearsal), offline claim traceability (**Step 66**), and offline release packaging (**Step 67**).

## 8. Pre-flight Operator Checklist (Step 53 -> Step 54)

- [x] Add tested fail-closed Gemini provider support (`GEMINI_API_KEY`) to `src/oasis/gateway/live.py` (PR #73, PR #75, PR #76).
- [x] Pin exact Gemini model ID (`gemini/gemini-3.5-flash-lite`, no aliases) and verify free-tier RPM behavior (`4.5s` min inter-call gap avoids HTTP `429`; `gemini/gemini-3.8-flash` timed out, `gemini/gemini-3.7-flash` returned HTTP `503`).
- [ ] Operator review: confirm Google AI Studio / Gemini API free-tier data-retention and training terms in your account console before sending any non-public prompts or starting the full Step 58–61 study.
- [x] Confirm `OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS=0.0`, `OASIS_SPEND_CEILING_USD=0.50`, and `OASIS_PER_RUN_MAX_COST_USD=0.75` for the capped pilot (`SpendLedger` enforces LiteLLM nominal USD even on free tier).
- [x] Export `GEMINI_API_KEY`, `OASIS_MODE=live`, and approved limits in the local gitignored `.env` only (never committed or logged).
- [x] Use isolated migrated SQLite DBs (`apply_migrations`) separate from `integration/data/oasis.db`.
- [x] Run the single-task `single_agent` smoke check first and compare projected vs actual usage in [PILOT_REPORT.md](PILOT_REPORT.md).
