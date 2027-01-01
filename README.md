# OASIS

Framework-agnostic supervisory layer over LangGraph / AutoGen: complexity-based
team sizing, runtime budget enforcement, mid-run agent replacement — studying
whether the three interfere under a shared budget. Group A-9.

## Offline demo (no API key required)

### Option A — Docker Compose (recommended)

```bash
docker compose up --build
```

No `.env` file or provider API key is required. On first start the `api` container:
1. Applies SQLite migrations (`python -m oasis.db migrate`) into `./data/demo.db` (keeping any frozen study DB at `./data/oasis.db` untouched).
2. Idempotently seeds synthetic demo runs (`python -m oasis.demo`, `provenance_class="synthetic"`, never study-eligible) and a scrubbed JSONL cache in `./artifacts/llm_calls`.
3. Waits for `GET /healthz` to pass before starting the dashboard.

Open **http://localhost:5173** (API docs at **http://localhost:8000/docs**).
Set `OASIS_SEED_DEMO=0` (and `OASIS_DB_PATH=/app/data/oasis.db`) to use a real study database.

To **reset** the demo cleanly:
```bash
docker compose down
rm -f data/demo.db data/demo.db-wal data/demo.db-shm
rm -f artifacts/llm_calls/oasis-offline-demo.*
docker compose up
```

### Option B — Local Python (no Docker)

Run the [synthetic support-triage demo](docs/TESTING.md#offline-supervisor-demo), or seed the local dashboard DB directly:
```bash
uv run --frozen python -m oasis.demo --db ./data/oasis.db --cache-dir ./artifacts/llm_calls
uv run --frozen uvicorn oasis.api.app:app --reload --port 8000
cd frontend && npm ci && npm run dev   # http://localhost:5173
```

Run the full offline rehearsal (120 primary + 120 zero-network replay + 75 oracle + 15 detection + 10 memory + 2 failed-retry cells):
```bash
uv run --frozen python -m oasis.eval.rehearsal --output-dir artifacts/rehearsal --arm-set factorial8
```

## Setup (uv)

Use `uv==0.11.33` for this project. If your system has a different version, install the pinned release in a separate environment and activate it before running the commands below.

```bash
python -m venv ../oasis-uv
source ../oasis-uv/bin/activate  # PowerShell uses ..\oasis-uv\Scripts\Activate.ps1
python -m pip install uv==0.11.33
uv --version
```

```bash
uv sync --frozen                          # installs from uv.lock
uv run --frozen python tests/prepare_models.py
uv run --frozen python -m oasis.db.migrate

# Optional: copy .env.example to .env only when configuring live provider access.
# See docs/PILOT_APPROVAL.md (offline-first; Gemini free-tier pilot planned for Step 54).
```

## Dev & Verification

```bash
uv run --frozen ruff check .
uv run --frozen mypy --strict src/oasis
uv run --frozen pytest -q tests/unit tests/contract tests/integration tests/invariant
cd frontend && npm ci && npm test && npm run build
```

## Docs

`docs/` holds the nine spec documents (PRD, ARCHITECTURE, REQUIREMENTS,
API_SPEC, DATABASE, DEVELOPMENT_PLAN, TESTING, DEPLOYMENT, DECISIONS) —
these are the source of truth, not this README.
See [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) for the Step 64 operator workflows, recovery, and troubleshooting guide.
See [docs/PILOT_APPROVAL.md](docs/PILOT_APPROVAL.md) for the Step 53 pilot gate and provider plan.

## Antigravity

`.agents/skills/oasis-context/SKILL.md` is a project-scope Agent Skill.
Antigravity loads it automatically for anyone who clones the repo — it
orients the agent to the architecture, points it at the right doc for a
given task, and lists invariants (budget-bypass, score-collapsing,
justification-completeness, etc.) that must hold regardless of which
module is being edited.

## Ownership (vertical slices, see DEVELOPMENT_PLAN.md)

| Area | Owner |
|---|---|
| `gateway/`, `rbe/`, `adapters/` | Vedha |
| `tce/`, `bench/` (task ingestion + verifiers), `eval/oracle_sweep.py` | Netra |
| `rtpm/`, `replacement/`, `cm/`, `xai/`, `eval/injection/` | Bhagyesh |
| `api/`, `eval/runner.py`, `eval/stats.py`, `db/`, `frontend/` | Vidish |

Add-a-framework rule (NFR-7): a new adapter must require zero changes to
`tce/`, `rbe/`, `rtpm/`, `replacement/`, or `cm/`.
