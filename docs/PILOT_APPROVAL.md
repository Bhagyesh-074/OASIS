# Step 53 — Capped Pilot Approval Record

- **Status:** Approved (capped scope only; **no credentials stored in this repository**)
- **Date:** 2027-01-01
- **Authorized by:** Repository owner (explicit confirmation in Step 53 review)
- **Plan references:** Step 53 · `V13` · `R08` · `NFR-3` · `NFR-5`
- **Prerequisite evidence:**
  - Step 51 overhead protocol merged at `ae972c3` (PR #68)
  - Step 52 offline rehearsal merged at `d1499bc` (PR #69; 342-cell `factorial8` run `baselines-03/verify52-full`, `REHEARSAL_EXIT=0`, `NETWORK_ATTEMPTS=0`)

> **Authority boundary:** Configuration files (`config/budget_profiles.yaml`, `.env.example`, etc.) are illustrative examples and grant **no** spending authority. Only the explicit scope and hard caps recorded below are authorized for the Step 54 pilot. Any spend beyond this scope (including Step 55 calibration or Step 58–61 main study runs) requires separate authorization (Step 57).

## 1. Authorized Pilot Scope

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

## 2. Pinned Provider & Models (`src/oasis/gateway/live.py`, NFR-5)

- **Provider:** `OASIS_LLM_PROVIDER=openai` (`num_retries=0`, plain-text messages only, `tool_schema` disabled, aliases prohibited).
- **Pinned model IDs:**
  - `OASIS_MODEL_DEFAULT=gpt-4o-mini-2024-07-18`
  - `OASIS_MODEL_CHEAP=gpt-4o-mini-2024-07-18`
  - `OASIS_MODEL_JUDGE=gpt-4o-mini-2024-07-18`
  - `OASIS_MODEL_STRONG=gpt-4o-2024-11-20`
  - *(Also permitted by `LiveSettings`: `gpt-4o-2024-08-06`.)*

## 3. Authorized Spend Caps & Expected Cost

| Control | Authorized Value | Enforcement |
|---|---|---|
| `OASIS_SPEND_CEILING_USD` (cumulative pilot cap) | **`$5.00`** | `SpendLedger` blocks new calls at `$5.00` |
| `OASIS_SPEND_KILL_MULTIPLIER` | **`1.2`** (`$6.00` emergency exit) | Worker exits with code `70` |
| `OASIS_PER_RUN_MAX_COST_USD` | **`$0.75`** | Terminates single run regardless of declared budget |
| `OASIS_LIVE_MAX_OUTPUT_TOKENS` | **`1024`** | Passed as `max_tokens` on every live request |
| `OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS` | **`10.00`** *(verify against live OpenAI billing page before first call)* | Conservative pre-dispatch reservation covering input + output |

- **Reference pricing to verify against the OpenAI billing dashboard before enabling `OASIS_MODE=live`:**
  - `gpt-4o-mini-2024-07-18`: `$0.15` / 1M input · `$0.60` / 1M output *(web reference, 2027-01-01)*
  - `gpt-4o-2024-11-20`: `$2.50` / 1M input · `$10.00` / 1M output *(web reference, 2027-01-01)*
- **Expected settled pilot cost (5 tasks × 1 seed × `factorial8`, `720` calls):**
  - Offline `FakeLLM` baseline volume: `~141.6k` tokens per 40-run seed.
  - Assuming `2–4×` longer live text (`~283k–566k` tokens):
    - If mostly `gpt-4o-mini-2024-07-18`: **`~$0.17–$0.34`**
    - If up to 50% `gpt-4o-2024-11-20` output: **`~$1.50–$2.90`**
  - Pre-dispatch reservations at `$10.00/1M` hold more capacity transiently, then settle to actual returned usage after each call completes.

## 4. Data Handling & Credentials

- Development inputs only; **no private, confidential, or PII content** (JSONL caches scrub API keys/secrets, not task text).
- `OPENAI_API_KEY` and `OASIS_API_KEY` remain exclusively in the operator's local environment variables — never committed, logged, copied into artifacts, or shared in chat.
- Every JSONL cache must pass `scan_secrets()` with `0` findings after collection.
- All workers must share a single persistent SQLite database backed up prior to starting live calls, with migration 006+ applied (`python -m oasis.db.migrate`).

## 5. Cache Storage Estimate

- Measured offline `FakeLLM` JSONL cache size (`verify52-full`): `3.6 MB` for `120` runs / `2,160` calls (`~1.7 KB/call`), `~7.5 MB` across all 5 rehearsal jobs.
- Expected pilot cache + SQLite snapshot budget (accounting for longer live responses): **`10–50 MB`**.

## 6. Stop Conditions (Fail-Closed)

Stop the pilot immediately and investigate before resuming if any of the following occur:

1. Cumulative spend reaches `OASIS_SPEND_CEILING_USD` (`$5.00`) or kill threshold (`$6.00`, exit `70`).
2. Any run hits `OASIS_PER_RUN_MAX_COST_USD` (`$0.75`) or returns a billing discrepancy vs OpenAI receipts.
3. Provider timeout or crash with uncertain billing — **leave capacity reserved in `SpendLedger`; never reset the ledger to recover capacity.**
4. Observed `response.model` drifts from the pinned model IDs listed in Section 2.
5. Any held-out `eval`-split task enters the pilot job or any provenance/manifest validation fails.
6. `scan_secrets()` reports any finding in recorded caches or sidecars.

## 7. Fallback Plan

- Default execution mode remains `OASIS_MODE=replay` with `FakeLLM` and zero network access.
- If live credentials are unavailable, model versions are deprecated, rate limits block collection, or spend approaches the `$5.00` cap, pause live execution immediately and proceed with all offline deliverables: **Step 63** (package offline demo), **Step 64** (workflow & recovery rehearsal), offline claim traceability (**Step 66**), and offline release packaging (**Step 67**).

## 8. Pre-flight Operator Checklist (Before Step 54)

- [ ] Confirm current OpenAI published pricing for `gpt-4o-mini-2024-07-18` and `gpt-4o-2024-11-20` covers `OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS=10.00`.
- [ ] Export `OPENAI_API_KEY`, `OASIS_MODE=live`, `OASIS_LLM_PROVIDER=openai`, and all caps above in the local shell only.
- [ ] Back up SQLite DB and verify migrations (`python -m oasis.db.migrate`).
- [ ] Run the single-task smoke check first and compare projected vs actual receipt before starting the 40-run pilot matrix.
