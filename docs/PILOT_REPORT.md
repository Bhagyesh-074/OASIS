# Step 54 — Live Gemini Pilot Report

- **Date:** 2027-01-02
- **Provider:** Google AI Studio Gemini API (`OASIS_LLM_PROVIDER=gemini`, `GEMINI_API_KEY` from local `.env`, **never committed or logged**)
- **Task:** Single authored non-held-out development task (`pilot-dev-1`, `support_triage`, isolated SQLite DBs — **zero frozen `eval` benchmark tasks touched**)
- **Pinned working model:** `gemini/gemini-3.5-flash-lite` (LiteLLM nominal list price: `$0.30/M` input, `$2.50/M` output; observed `response.model`: `gemini-3.5-flash-lite` across all `50/50` cached calls)
- **Plan reference:** Step 54 (follows Step 53 template in [PILOT_APPROVAL.md](PILOT_APPROVAL.md))

> **Scope disclaimer:** This report records operational pilot telemetry from a single development task across three isolated runs (`v1`, `v2`, `v3`) to validate live provider integration, cost/latency/token sizing, rate limits, judge parsing, and offline replay. These numbers are **not** study results and must **not** be cited as empirical evidence for H1–H6.

## 1. Completed Arm Summary (`gemini/gemini-3.5-flash-lite`)

| Arm | Pilot Run | Budget | Status | Calls | Tokens | Supervision Tokens | Nominal USD | Supervision USD | Wall ms | Decisions (empty) | Scores (layers) | Offline Replay |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `single_agent` | `v1` | pilot (`60k`) | `completed` | 1 | 733 | 0 | `$0.0017379` | `$0.0000000` | 8,649 | 1 (0) | 0 | `matched: true` |
| `tce_only` | `v1` | pilot (`60k`) | `completed` | 6 | 20,788 | 0 | `$0.0191064` | `$0.0000000` | 19,363 | 7 (0) | 0 | `matched: true` |
| `vanilla_fixed` | `v2` (paced `4.5s`) | `moderate` (`200k`) | `completed` | 18 | 90,598 | 0 | `$0.0470542` | `$0.0000000` | 81,575 | 18 (0) | 0 | `matched: true` |
| `full` | `v3` (paced `4.5s`) | `moderate` (`200k`) | `completed` | 12 | 17,056 | 4,519 (`26.5%`) | `$0.0128806` | `$0.0018837` (`14.6%`) | 54,639 | 34 (0) | 12 (`l1_embed`: 6, `l2_judge`: 6) | `matched: true` |

All four completed runs produced `provenance_class: "live"`, `empty_justifications: 0`, matching `admission_events == calls`, `0` model drift, and `secret_findings: 0` from `scan_secrets()`. All four offline replays ran with `socket.socket.connect` blocked and produced `provenance_class: "replay"` with matching terminal status, call counts, and token totals (`full` also matched `supervision_tokens == 4,519`).

## 2. Earlier Pilot Attempts & Real Issues Caught

1. **`gemini/gemini-3.8-flash` timed out twice at 60s** — in a smoke probe and on the L2 judge call inside `v1` `full` (`calls: 2`, `status: "failed"`, `execution_error: Timeout`, `wall_ms: 66,109`).
2. **`gemini/gemini-3.7-flash` returned HTTP 503 `UNAVAILABLE`** (`3.7s` probe: *"This model is currently experiencing high demand"*).
3. **Budget sizing (`v1` `vanilla_fixed`):** `60,000`-token pilot cap halted `vanilla_fixed` at call `10/18` (`38,432` tokens consumed; projected `30,863` exceeded remaining `21,568`). Raising to `moderate` (`200,000` tokens) let all `18` calls complete (`90,598` tokens).
4. **Free-tier RPM limit (pre-pacing `v2` attempt):** Sending `16` calls back-to-back in ~28s (~34 RPM instantaneous) triggered HTTP `429 RateLimitError` on call `17/18`. Adding a `4.5s` minimum inter-call gap (~13.3 RPM) in the pilot harness eliminated all 429s across `v2` (`20/20`) and `v3` (`12/12`).
5. **Markdown-fenced JSON from Gemini (`v2` `full`):** `gemini-3.5-flash-lite` returned valid JSON rubric grades wrapped in ```` ```json ... ``` ```` fences in `1.10s`, triggering `JudgeResponseError`. Fixed in `src/oasis/rtpm/l2_judge.py` and `src/oasis/rtpm/rubric_r3.py` via `strip_json_fence()`, which unwraps *only* one outer newline-delimited code fence while continuing to reject surrounding prose, duplicate keys, malformed JSON, and invalid grades.
6. **Hardcoded final-judge model:** `src/oasis/eval/final_scoring.py` still hardcoded `gpt-4o-2024-11-20`; updated with `resolve_judge_model()` to honor pinned `OASIS_MODEL_JUDGE` values (rejecting unpinned aliases via `validate_model_pinning()`).
7. **CWD hazard note:** Running scripts from the preserved dirty checkout caused `templates.py` to load its older `config/templates.yaml` (missing `system_prompt`). Always run from the target repository root.
8. **Harmless third-party warnings observed:** LiteLLM warned that `temperature`/`top_p`/`top_k` on Gemini 3+ are deprecated for future removal, and LangGraph warned about deserializing `oasis.opportunities.Opportunity` from checkpoints.

## 3. Observed Cost, Token, Latency & Cache Model

Aggregated across all `50` cached `gemini/gemini-3.5-flash-lite` calls (`v1`: 18, `v2`: 20, `v3`: 12):

| Metric | Pilot Measured | Notes |
|---|---|---|
| Input tokens | `142,848` (`~2,857`/call) | Multi-turn context grows sharply (`vanilla_fixed` averaged `5,033` total tok/call) |
| Output tokens | `27,706` (`~554`/call) | Output capped by `OASIS_LIVE_MAX_OUTPUT_TOKENS=1024` |
| Total tokens | `170,554` (`~3,411`/call) | **~10×** FakeLLM (`~350`/call); `vanilla_fixed` is **~14×** |
| Nominal USD (LiteLLM list) | `$0.1121194` (`~$0.00224`/call) | Enforced by `SpendLedger` even on free tier |
| Provider latency | `1,361–2,543 ms` median | `v3` range `705.5–4,602.8 ms`; `v1` max `9,911.6 ms` |
| JSONL cache size | `756,980` bytes (`~15.1 KB`/call) | **~9×** FakeLLM (`~1.7 KB`/call); `0` secret findings |

*(Note: `v1` cached `18` successful calls across `single_agent`, `tce_only`, `vanilla_fixed` partial, and `full` partial; `v2` cached `20`; `v3` cached `12`. Exact per-run JSON reports remain in external artifact storage outside git.)*

## 4. Revised Planning Estimate for Study Scale

Using the `50`-call pilot averages (with `4.5s` free-tier pacing at ~13.3 RPM):

- **`720`-call matrix** (e.g., `5` tasks × `1` seed × `factorial8`):
  - **Tokens:** `~2.46M` tokens (up to `~3.6M` if weighted toward multi-turn fixed teams)
  - **Nominal USD (`SpendLedger` cap):** `~$1.61` (requires raising `OASIS_SPEND_CEILING_USD` above `$0.50` even on the free tier)
  - **Cache storage:** `~10.9 MB`
  - **Paced wall time:** `~54 min` minimum (plus local orchestration/embedding overhead and daily RPD quota checks)
- **Before Step 55 calibration / Step 57 freeze:**
  - Verify whether `budget_profiles.yaml` (`tight: 80k`, `moderate: 200k`, `generous: 400k`) should be updated from calibration-split measurements.
  - Note that `OASIS_MODEL_JUDGE` and `OASIS_MODEL_*` must be recorded in run manifests for full `ADR-015` reproducibility.
  - Full 40-run multi-task pilot matrix was **not** executed in Step 54; only single-task (`pilot-dev-1`, `MVTS=1`, `replacements=0`) validation across 4 arms was run to protect free-tier quota before calibration.
  - Live `full` confirmed L1 + L2 judge scoring and supervision accounting (`supervision_tokens=4,519`); live runtime replacement (`replacements > 0`) was not triggered on `pilot-dev-1` and remains verified offline only until calibration/injection runs.
  - `src/oasis/adapters/captainagent.py` and `src/oasis/tce/llm_planner.py` still default to `gpt-4o-mini-2024-07-18` if invoked with Gemini.

## 5. Pilot Artifact Checksums (External, Non-Git)

- `step54-pilot` (`v1`): `secret_findings: 0`, `cache_records: 18`, `cache_bytes: 268,348`
- `step54-pilot-v2` (`v2`): `secret_findings: 0`, `cache_records: 20`, `cache_bytes: 403,833`
- `step54-pilot-v3` (`v3`): `secret_findings: 0`, `cache_records: 12`, `cache_bytes: 84,799`
