OASIS — Deployment and Reproducibility
OASIS has two deployment targets with different requirements: a local development and demonstration setup, and a reproducible artifact package for the paper. There is no production deployment, and the system is not hardened for one.

Reference environment
Any modern x86-64 machine with four cores, 16 GB RAM and 10 GB free disk. No GPU: spaCy en_core_web_sm and all-MiniLM-L6-v2 run comfortably on CPU, and all agent reasoning is API-based. Python 3.10 or 3.11, Node 20 for the dashboard build, Docker 24 with Compose v2.

The absence of a GPU requirement is not an accommodation, it is a design consequence — and it is why GPU and RAM were removed as budget dimensions. A layer that cannot observe GPU allocation cannot honestly claim to enforce it.

Configuration
All configuration is environment variables plus version-controlled YAML. Secrets never enter YAML or the repository.

```
# Providers — pinned versions only, aliases prohibited (NFR-5)
OASIS_LLM_PROVIDER=openai
OPENAI_API_KEY=<secret>
OASIS_MODEL_DEFAULT=gpt-4o-mini-2024-07-18
OASIS_MODEL_CHEAP=gpt-4o-mini-2024-07-18
OASIS_MODEL_STRONG=gpt-4o-2024-11-20
OASIS_MODEL_JUDGE=gpt-4o-mini-2024-07-18

# Global cost guardrail (NFR-3)
OASIS_SPEND_CEILING_USD=250
OASIS_SPEND_KILL_MULTIPLIER=1.2
OASIS_PER_RUN_MAX_COST_USD=2.00

# Execution
OASIS_MODE=replay                # live | replay
OASIS_LIVE_MAX_OUTPUT_TOKENS=<approved output limit>
OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS=<approved upper rate>
OASIS_CONCURRENCY=8
OASIS_CACHE_ENABLED=true
OASIS_CACHE_DIR=./artifacts/llm_calls
OASIS_DB_PATH=./data/oasis.db
OASIS_API_KEY=<dev header key>
```

config/complexity.yaml holds TCE weights and thresholds, config/budget_profiles.yaml the tight/moderate/generous profiles, config/templates.yaml the Agent Template Library, config/rubric_r3.yaml the judge rubric. Every file's SHA is recorded in each run's manifest, so a results file always identifies the exact configuration that produced it.

Local setup
```
git clone <repo> && cd oasis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
python -m spacy download en_core_web_sm
python -c "from sentence_transformers import SentenceTransformer as S; S('all-MiniLM-L6-v2')"

cp .env.example .env            # add key
python -m oasis.db migrate
python -m oasis.bench ingest --all
uvicorn oasis.api:app --reload  # :8000
cd frontend && npm ci && npm run dev   # :5173
```

Before a larger live experiment, run one evaluation task through an implemented baseline: `python -m oasis.eval reproduce --job-id smoke-001 --mode live --arms single_agent --seeds 1 --max-tasks 1 --output-dir /tmp/oasis-smoke-results`. Choose a fresh job ID each time. This uses the configured per-run moderate budget; it is not a substitute for setting the global spend ceiling.

Docker
docker compose up brings up two services — api (FastAPI plus all components, models baked into the image so first start is fast) and dashboard (nginx serving the built React bundle). The dashboard build receives the configured OASIS_API_KEY as VITE_OASIS_API_KEY so its authenticated API requests use the same local key. Volumes mount ./data for SQLite and ./artifacts for the JSONL cache and results. There is no Redis service and no database service; both were removed with the single-process decision. The image builds in two stages, with the model download in the builder layer so it is cached.

Isolated code verification

Build the code verifier image on a trusted local Linux Docker engine before running monitored code tasks. The [testing guide](TESTING.md#isolated-code-verification) describes the pinned image and verification command. The host runner needs local Docker access. Never expose the Docker socket or host credentials to the submission. If the image or engine is unavailable, the verifier reports an infrastructure error and records no numeric grade.

Cost controls
Three independent guards, because a runaway agent loop is the documented failure mode this project exists partly to address and it would be embarrassing to reproduce it.

Before starting workers, back up the database and apply migration 006 with `python -m oasis.db.migrate`. Point all workers at the same persistent SQLite file. Start with replay. Live calls require explicit live mode, the OpenAI provider, a key, the global and per-run ceilings, an output limit and an approved price bound covering both input and output tokens for every enabled model. Verify that bound before authorizing live work. The live backend supports pinned GPT-4o text models and disables automatic retries.

The Gateway reserves a conservative cost before dispatch and sets the provider output limit. SQLite releases a cancelled pre-dispatch hold and settles returned charges before cache writes. A timeout with unknown billing or a crash leaves capacity reserved until the provider charge can be reconciled. Never reset the ledger to recover capacity. The lowest global ceiling recorded in the database applies across restarts. A provider charge above its approved bound can exceed the ceiling. Further calls stop at the ceiling and the worker exits with status 70 at the emergency threshold.

A per-call admission check via the RBE pre-call hook enforces the run's declared budget. A per-run hard ceiling (OASIS_PER_RUN_MAX_COST_USD) terminates a run regardless of its declared budget, catching bugs where the budget itself is wrong. A global cumulative spend counter persisted in SQLite blocks all run-creating endpoints once the ceiling is reached and hard-exits the process at the kill multiplier. Every tranche of the main experiment reports spend before the next tranche launches, and the Friday note to the guide includes cumulative spend.

Cost reduction comes mainly from the prompt-hash cache, which makes re-analysis free, plus using the cheap pinned model for judges and for all baseline arms where the comparison is structural rather than about model strength.

Reproducibility artifact
The artifact is the deliverable that makes the paper credible, and it is built to be runnable by a reviewer with no API key.

It contains the source at a tagged commit, requirements.lock, the Dockerfile, all config YAMLs, the benchmark task definitions with the authored domains included in full and the anchored domains referenced by dataset ID, the gzipped JSONL replay cache with keys scrubbed, the SQLite database snapshot, the results tables and figure-generating scripts, the human-labelling data for judge validation, and a manifest listing model pins, seeds, library versions, config hashes and commit.

The current reproduction command is `docker compose run api python -m oasis.eval reproduce --job-id ablation-v3 --mode replay`. It requires ingested evaluation-split tasks, a replay cache containing the requested calls, a clean git worktree, and a job ID that has not already been used. It writes an aggregate summary and a manifest with the git commit, configured and observed model identifiers, dependency versions, seeds, configuration hashes, and the dependency-lock hash. It does not create placeholder tasks or delete previous job results.

The default reproduction job selects the eight factorial arms. For the separate AG2 comparison use `--framework autogen --arms vanilla_fixed captainagent`. For planner runs use `--arms tce_only --estimator llm_planner`. Supply the matching cache for each job. The fixed-size oracle sweep is scheduled for Step 44. The replay-purity CI test (FR-30) verifies cache-only execution. Research results require completed scoring and approved benchmark runs.

Live reproduction is documented separately with an explicit warning that model drift means numbers will differ, and with the expected spend stated. Being clear that live and replay reproduction are different things — and that only replay is exact — is more honest than the usual claim that an LLM experiment is reproducible.

Operational notes and known limits
SQLite in WAL mode with a single writer task handles concurrency of eight; raising concurrency much higher requires moving writes behind a queue or switching to Postgres, which is out of scope. Nightly .backup snapshots go to artifacts/db_snapshots/ and the JSONL cache is the true source of record for model traffic, so losing the database costs analysis time but not data.

The static API key is development-grade and the service must not be exposed publicly. Raw logs contain full prompts and responses and are scrubbed only for keys, not for task content, so any authored task containing sensitive material must not be used. Provider deprecation of a pinned model is the most likely mid-project break; the cache makes existing results survive it, and the nightly live smoke job detects it within a day.
