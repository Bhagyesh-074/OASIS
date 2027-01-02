# OASIS Release Candidate — `v1.0.0-rc1` (Step 67 Handover)

- **Release Candidate:** `v1.0.0-rc1`
- **Base Commit:** `5dbefdf` (`main`, post-PR #81)
- **Date:** 2027-01-02
- **Frozen Protocol:** `oasis-eval-protocol-v1` (SHA-256 `586e147036517186f18e706dbf27e4bcc038b9e2a79672657d5fed2cb16eb86f`, [EVALUATION_PROTOCOL_V1.md](EVALUATION_PROTOCOL_V1.md))
- **Artifact Bundle:** `oasis-artifact-v1` (`provenance_class: "synthetic_rehearsal_bundle"`, `study_eligible: false`, [ARTIFACT_REPRODUCTION.md](ARTIFACT_REPRODUCTION.md))
- **Plan Completion:** **62 / 67** steps complete (Steps 58–62 explicitly deferred pending live study quota / paid API allocation)

> **Public distribution notice:** Do **not** publish live provider outputs, `.env` files, or unverified empirical claims. All empirical sections in `paper/` remain placeholders until Steps 58–62 are executed under an approved live budget.

## 1. Release Highlights

- **End-to-end orchestration & invariants:** Complete TCE, RBE, RTPM (L1/L2/L3), Replacement Engine, Configuration Memory, XAI decision log, FastAPI backend, SQLite WAL persistence, React dashboard, LangGraph/AutoGen adapters, and offline replay (`FR-1..FR-30`, `FR-10` optional/deferred; `NFR-1..NFR-7`).
- **Packaged offline demo (Steps 63–64):** Docker Compose boots API + Dashboard healthy with zero API key using dedicated `/app/data/demo.db` (`README.md`, `docs/DEMO_GUIDE.md`).
- **Live Gemini integration & calibration (Steps 53–55):** Fail-closed `OASIS_LLM_PROVIDER=gemini` (`gemini/gemini-3.5-flash-lite`, `num_retries=0`, `timeout=60`, `seed` omitted, `strip_json_fence()`, prefix-stripped final-judge matching, `citation_resolve` bare-bullet fix). Calibrated `cm.yaml` (`similarity_floor: 0.75 -> 0.35`) and `rtpm.yaml` (`flag_threshold`/`escalation_floor: 0.50 -> 0.40`) strictly on the 25 `calibration`-split tasks (`eval_tasks_touched: 0`).
- **Offline research artifact & integrity locks (Steps 56, 57, 65, 66):** Verifier-led judge fallback (`docs/JUDGE_VALIDATION_STATUS.md`), immutable protocol freeze + CI test (`config/protocol_v1_freeze.json`, `tests/unit/eval/test_protocol_freeze.py`), read-only verifiable artifact bundle (`python -m oasis.eval.artifact_bundle --output <dir> --verify`), and claim traceability (`docs/CLAIM_TRACEABILITY.md`).

## 2. Artifact Inventory & Verification Ledger

| Deliverable | Location / Evidence | Status |
|---|---|---|
| Core system, API, dashboard & CI | `main` at `5dbefdf` (PRs #56–#81) | Verified (`6/6` CI green on PR #81) |
| Offline 342-cell rehearsal | `src/oasis/eval/rehearsal.py`, `test_offline_rehearsal.py` | Verified (`2/2` on frozen build, `0` network) |
| Offline Docker demo | `Dockerfile`, `docker-compose.yml`, `src/oasis/demo.py` | Verified live (`api` & `dashboard` healthy) |
| Live Gemini pilot (`pilot-dev-1`) | [PILOT_REPORT.md](PILOT_REPORT.md) (`50` cached calls) | Verified (`4/4` replay matched, `0` secrets) |
| Live Gemini calibration (`2` cal tasks) | [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md) (`37` cached calls) | Verified (`2/2` replay matched, `4` live swaps, `0` secrets) |
| Judge validation status | [JUDGE_VALIDATION_STATUS.md](JUDGE_VALIDATION_STATUS.md) | Verifier-led fallback (no fake human labels) |
| Frozen evaluation protocol | [EVALUATION_PROTOCOL_V1.md](EVALUATION_PROTOCOL_V1.md), `config/protocol_v1_freeze.json` | Locked in CI (`586e1470...`) |
| Offline artifact bundle | [ARTIFACT_REPRODUCTION.md](ARTIFACT_REPRODUCTION.md), `src/oasis/eval/artifact_bundle.py` | `28/28` checksums, `0` secrets, replay matched |
| Claim traceability | [CLAIM_TRACEABILITY.md](CLAIM_TRACEABILITY.md) | Verified (`test_claim_traceability.py`) |
| User & recovery guide | [DEMO_GUIDE.md](DEMO_GUIDE.md) | Verified (`test_demo_workflows_and_recovery.py`) |

## 3. Known Limitations, Defects & Deferred Items

1. **Deferred live study execution (Steps 58–62):** Full `75`-task × `3`-seed `factorial8` matrix (`32,400` calls, `~$50–$73` nominal USD, `~40.5h` at `4.5s` free-tier pacing) exceeds Gemini free-tier daily quotas. Code and frozen protocol are ready to run in capped tranches whenever higher quota/paid budget is approved.
2. **Human judge validation deferred (Step 56):** No two independent human labelers were available; H1/H4 claims remain strictly verifier-led (`pytest`, `numeric_consistency`, `citation_resolve`), and judge-only domains (`support_triage`, `content_generation`) remain descriptive only.
3. **Operator console check:** Confirm Google AI Studio / Gemini API free-tier data-retention and training terms in your account console before sending non-public prompts (`docs/PILOT_APPROVAL.md`).
4. **Hardcoded defaults outside pilot path:** `src/oasis/adapters/captainagent.py` and `src/oasis/tce/llm_planner.py` still default to `gpt-4o-mini-2024-07-18` if invoked with Gemini.
5. **Minor upstream warnings:** LiteLLM warns about future deprecation of `temperature`/`top_p`/`top_k` on Gemini 3+; LangGraph warns about checkpoint deserialization of `oasis.opportunities.Opportunity`; `jsonschema.RefResolver` deprecation warning from AutoGen.
6. **CWD sensitivity:** Always run scripts/CLI commands from the repository root so relative `config/*.yaml` loaders resolve the intended checkout's config files.

## 4. Secret Scan & Licensing Summary

- All committed docs, configs, and bundled artifacts passed `scan_secrets()` with **`0` findings**.
- `.env` and `GEMINI_API_KEY` remain strictly local and gitignored/dockerignored.
- Benchmark dataset references (`HumanEval`, `MBPP`, `GSM8K`, `HotpotQA`) follow upstream attribution; no private or restricted data is redistributed in `oasis-artifact-v1`.

## 5. Rollback & Recovery Instructions

- **Code rollback:** Deploy or check out the previous known-good merge commit (`git checkout 5dbefdf` or earlier release tag) and rebuild containers with `docker compose build`.
- **Database rollback:** Restore the latest SQLite snapshot produced via `.backup` / `create_snapshot()`, then run `python -m oasis.db migrate` (details in [DEMO_GUIDE.md](DEMO_GUIDE.md)).
- **Demo reset:** Stop Compose (`docker compose down`), remove `./data/demo.db` and demo cache files (never remove `data/oasis.db` holding the 100 frozen tasks), and restart with `OASIS_SEED_DEMO=true`.
- **Bundle re-verification:**
  ```powershell
  python -m oasis.eval.artifact_bundle --output .\artifacts\oasis-artifact-v1 --verify --replay-db .\artifacts\_verify_replay.db
  ```

## 6. Release Checklist

- [x] Backend lint, strict typecheck, frontend build/test, and offline test suite green on `main` (`5dbefdf`).
- [x] Frozen protocol hashes verified in CI (`test_protocol_freeze.py`).
- [x] Offline artifact bundle verified (`28/28` checksums, `0` secrets, zero-network replay matched).
- [x] Claim traceability verified with no fabricated empirical numbers (`test_claim_traceability.py`).
- [x] Rollback, recovery, and known limitations documented honestly.
- [ ] Optional: authorize & execute live Steps 58–62 when paid/higher-RPD quota is available, and confirm Gemini console data-use terms.
