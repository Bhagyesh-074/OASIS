# OASIS Operator Demo & Recovery Guide (Step 64)

This standalone guide lets a second operator run OASIS offline, inspect every core workflow (good result, replacement, denial, halt, memory hit, cache miss), distinguish result provenance (`live` vs `synthetic` vs `replay`), and recover safely from restarts, database failures, or incompatible schemas.

> **No provider key required.** Default execution is offline (`OASIS_MODE=replay` / `FakeLLM`). Do not copy API keys into docs, commits, or shared artifacts.

## 1. Quick Start (Offline)

### Docker Compose (recommended)
```bash
docker compose up --build
```
- Dashboard: `http://localhost:5173`
- API health check: `http://localhost:8000/healthz` (public, no key required)
- Interactive API docs: `http://localhost:8000/docs`
- Default local API key header: `X-API-Key: dev-local-key`

On first boot the `api` container applies SQLite migrations (`python -m oasis.db migrate`), idempotently seeds synthetic demo runs into `./data/demo.db` (`python -m oasis.demo`, leaving any frozen `./data/oasis.db` untouched), and starts FastAPI. Set `OASIS_SEED_DEMO=0 OASIS_DB_PATH=/app/data/oasis.db` to target a study database instead.

### Local Python (no Docker)
```bash
uv sync --frozen
uv run --frozen python tests/prepare_models.py
uv run --frozen python -m oasis.db.migrate
uv run --frozen python -m oasis.demo --db ./data/oasis.db --cache-dir ./artifacts/llm_calls
uv run --frozen uvicorn oasis.api.app:app --reload --port 8000
cd frontend && npm ci && npm run dev   # http://localhost:5173
```

## 2. Distinguishing `live`, `synthetic`, and `replay` Results

Every run manifest and exported JSON artifact carries `provenance_class` (Step 47):

| `provenance_class` | Meaning | Study-eligible? |
|---|---|---|
| `synthetic` | Generated offline with `FakeLLM` / scripted responses | **No** (demo/rehearsal only) |
| `replay` | Served strictly from a recorded JSONL cache with zero network access | Only if the source cache is verified |
| `live` | Recorded against an authorized pinned provider model | Yes (within approved protocol) |
| `historical_placeholder` | Legacy row missing provenance metadata | **No** |

OASIS refuses to mix provenance classes in pooled metrics (`HTTP 422` / `ProvenanceMixingError`).

## 3. Example Requests (Local API)

```bash
# Public health check (no X-API-Key needed)
curl -s http://localhost:8000/healthz

# Code/config version & hashes
curl -s -H "X-API-Key: dev-local-key" http://localhost:8000/v1/version

# Persisted run history (most recent first)
curl -s -H "X-API-Key: dev-local-key" "http://localhost:8000/v1/runs?limit=20"

# Inspect a specific run (overview, config.justification, layer scores, totals)
curl -s -H "X-API-Key: dev-local-key" http://localhost:8000/v1/runs/<RUN_ID>

# Inspect persisted decision trail (non-empty justifications)
curl -s -H "X-API-Key: dev-local-key" http://localhost:8000/v1/runs/<RUN_ID>/decisions

# Stream/replay persisted SSE events for a run
curl -N -H "X-API-Key: dev-local-key" http://localhost:8000/v1/runs/<RUN_ID>/events

# Cancel an active queued/running run
curl -s -X POST -H "X-API-Key: dev-local-key" http://localhost:8000/v1/runs/<RUN_ID>/cancel
```

## 4. Core Scenarios & What to Expect

All six scenarios are verified offline by `tests/integration/eval/test_demo_workflows_and_recovery.py`:

| Scenario | How it triggers | Persisted evidence |
|---|---|---|
| **Good result** | `full` arm with moderate budget on `support_triage` | `status="completed"`, separate `l1_embed` / `l2_judge` / `l3_verifier` score rows, non-empty `justification` on every decision |
| **Replacement** | Repeated weak outputs in `full` trigger rolling-window breach + handoff budget approval | `flag_agent`, `request_handoff`, `handoff_budget_granted`, `replace_agent` decision events, `replacement_event` row with `outcome="executed"` |
| **Budget denial** | `full` with tight budget (`max_calls=6`) refuses handoff | `replacement_denied_budget`, `replacement_aborted_budget`, `replacement_event` row with `outcome="denied_budget"`, original agent retained |
| **Budget halt** | `vanilla_fixed` with `max_calls=1` / tiny token cap | `status="halted_budget"`, `admit_halt` and `run_halt` events |
| **Memory hit** | Second distinct `full` task in the same warm `MemoryScope` session & `job_id` after a qualified completion | `retrieve_seed_hit` decision event, `team_config.origin="memory"` reusing the stored team |
| **Cache miss** | `mode="replay"` run against an empty/missing cache | `status="failed"`, `status_detail` contains `cache_miss_in_replay`, **zero** outbound network calls |

## 5. Recovery Procedures

### A. Process restart
SQLite uses WAL mode (`PRAGMA journal_mode=WAL; foreign_keys=ON`). After restarting the API container or process:
1. Run `python -m oasis.db.migrate` (safe no-op if up to date).
2. Check `GET /healthz` and `GET /v1/runs` — completed, halted, and failed runs, decision logs, scores, and `SpendLedger` totals persist unchanged.
3. Never delete or reset `SpendLedger` rows to recover capacity after a timeout with uncertain billing.

### B. SQLite online backup & restore
Create a consistent point-in-time snapshot **while or between runs**:
```bash
python -c "from oasis.db.migrate import create_snapshot; print(create_snapshot('./data/oasis.db', './artifacts/db_snapshots'))"
```
To restore from a snapshot:
```bash
docker compose stop api
rm -f data/oasis.db data/oasis.db-wal data/oasis.db-shm
cp artifacts/db_snapshots/oasis_<TIMESTAMP>.db data/oasis.db
docker compose start api
```
Verify row parity with `GET /v1/runs` and `GET /healthz`.

### C. Incompatible or corrupted schema
If `python -m oasis.db.migrate` raises `sqlite3.DatabaseError` or `sqlite3.IntegrityError`, or an older binary opens a database with an unknown future table/column mismatch:
1. **Do not** run destructive commands or wipe `./data/oasis.db`.
2. Preserve the failing file (`cp data/oasis.db artifacts/db_snapshots/broken_$(date +%Y%m%d_%H%M%S).db`).
3. Verify the exact commit/version matching `schema_migrations`, or restore the last known-good snapshot from Section 5B into a clean directory.
4. For a fresh **demo-only** reset (discards demo DB & demo cache only):
```bash
docker compose down
rm -f data/oasis.db data/oasis.db-wal data/oasis.db-shm
rm -f artifacts/llm_calls/oasis-offline-demo.*
docker compose up
```

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `HTTP 401` on `/v1/*` | Missing or mismatched `X-API-Key` | Pass `-H "X-API-Key: ${OASIS_API_KEY:-dev-local-key}"` |
| `ValueError` / missing config on `python -m oasis.demo` | Invoked from a directory other than repo root | `cd` into the repository root before running `python -m oasis.demo` |
| `cache_miss_in_replay` / `Ambiguous replay cache` | Missing JSONL cache or shared multi-arm cache without `replay_source_run_id` | Point `OASIS_CACHE_DIR` at the matching job cache; use `oasis.eval.rehearsal` (or pass `replay_source_runs`) for multi-arm matrices |
| `Live provider access requires explicit configuration` | `OASIS_MODE=live` without approved provider env vars | Stay in `OASIS_MODE=replay` offline, or follow `docs/PILOT_APPROVAL.md` once Gemini support is enabled for Step 54 |
| Dashboard stuck waiting for `api` | `/healthz` unhealthy or Docker daemon stopped | Check `docker compose logs api` and verify Docker Desktop/engine is running |

## 7. Known Limitations

- **Live provider status:** `src/oasis/gateway/live.py` supports fail-closed pinned OpenAI (`OPENAI_API_KEY`) and Gemini (`GEMINI_API_KEY`, pinned `gemini/` IDs) text calls; live Step 54 remains deferred pending owner selection of active pinned Gemini model IDs and quota/terms check (`docs/PILOT_APPROVAL.md`).
- **Concurrency:** SQLite WAL with a single writer supports moderate local concurrency (`<= 8`); it is not hardened for public multi-tenant hosting.
- **Content scrubbing:** JSONL caches redact API keys and secrets (`scan_secrets()`), not task prompt/response text. Never submit private or PII text.
- **LangGraph checkpoint warning:** `Deserializing unregistered type oasis.opportunities.Opportunity` is a non-blocking warning in the current LangGraph release.
- **Static dev auth:** `OASIS_API_KEY` is development-grade — bind to localhost only.
