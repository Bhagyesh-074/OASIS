# Step 57 — Frozen Evaluation Protocol v1

- **Protocol ID:** `oasis-eval-protocol-v1`
- **Freeze Artifact:** `config/protocol_v1_freeze.json`
- **Protocol SHA-256 (CRLF-normalized):** `586e147036517186f18e706dbf27e4bcc038b9e2a79672657d5fed2cb16eb86f`
- **Frozen Base Commit:** `bf3ab88` (`main`, post-PR #79)
- **Date:** 2027-01-02
- **Provider & Pinned Model:** Google AI Studio Gemini API (`gemini/gemini-3.5-flash-lite`; free tier, `4.5s` min inter-call pacing, `num_retries=0`, `timeout=60`)
- **Plan references:** Step 57 · `X05` · `V21` · `V22`

> **Change control:** Any change to task IDs, seeds, arms, rubric, thresholds, or config hashes invalidates this freeze and requires a new protocol version (`v2`). Earlier evidence must be preserved. **No automatic live CI spending is permitted.**

## 1. Locked Population & Splits

- **Frozen benchmark manifest:** `config/benchmark_manifest.json` (`ac8bbc6de2354480584ae5c83e16f7c397fcf2e0d0a5b1c41ac97fdabc92c7b8`)
- **Total tasks:** `100` (`25` `calibration` + `75` `eval`, `5` domains × equal counts)
- **Calibration-only rule (`FR-3`):** All tuning completed strictly on the `25` `calibration` tasks (Step 55, `docs/CALIBRATION_REPORT.md`). Exact `calibration_task_ids` and `eval_task_ids` are locked inside `config/protocol_v1_freeze.json`.

## 2. Locked Mechanism & Configuration Hashes

| File | SHA-256 (CRLF-normalized) | Notes |
|---|---|---|
| `benchmark_manifest.json` | `ac8bbc6de2354480584ae5c83e16f7c397fcf2e0d0a5b1c41ac97fdabc92c7b8` | Frozen 100-task population |
| `budget_profiles.yaml` | `636572b0cd02679a18e0f200e4441b74dd341a8765942604c2f1ab5ddf624188` | `tight: 80k`, `moderate: 200k`, `generous: 400k` |
| `cm.yaml` | `51844fe0182dbf0d33f0e56c3600e693b6b32349de64369e2881d372120d49da` | Calibrated `similarity_floor: 0.35` (Step 55) |
| `complexity.yaml` | `c7739f939baf941298c963acd21df7407295684cec92dc864807dafcbe0a6b3b` | `0.4 / 0.4 / 0.2` (Step 55) |
| `detection.yaml` | `36b0211f437a3bfeb8b71e5b2a288ebf38ffc886ec29aed76e2d5cfda5a59eb2` | Provisional matching protocol |
| `injection.yaml` | `83a7e41f7f6df3f71535f15c7a5671de7aab6b5c8d2ce004cb5951936ba545a5` | 6-type taxonomy, default `enabled: false` |
| `replacement.yaml` | `8b4ff1284ce8f5f0e5b3017a92a9acbfdf86c279097d945b4b9952dfa0d3b1be` | `max_replacements_per_run: 2` |
| `rtpm.yaml` | `43b0c33eb3cdea2fdf0d3fdc13bdc56f5513fe327421c18038b443a706f4efb8` | Calibrated `flag_threshold`/`escalation_floor: 0.4` (Step 55) |
| `rubric_r3.yaml` | `fc0b38b4d3f250364e006963ae4ae53e0e7113690a00a7dc39c5c0bea955c6cb` | Frozen r3 rubric |
| `templates.yaml` | `5359561da31df8d19b3739e2aef6e64a9282131a4cad28c903e035a168bff0fa` | Substitutes overridden by pinned `OASIS_MODEL_*` |

## 3. Registered Conditions, Missingness & Claim Basis

- **Primary arms (`factorial8`):** `vanilla_fixed`, `tce_only`, `rbe_only`, `tce_rbe`, `rtpm_re`, `tce_rtpm_re`, `rbe_rtpm_re`, `full` (plus `single_agent`, `captainagent`, `tce_rbe_monitor`, `oracle` as registered in `config/experiment_design.yaml`).
- **Missingness rules:** Failed/timed-out/halted runs remain in the ledger with terminal status (`failed`, `halted_budget`, `cancelled`) and are never silently dropped or imputed as zero quality.
- **Evaluator independence / Step 56 fallback:** See [JUDGE_VALIDATION_STATUS.md](JUDGE_VALIDATION_STATUS.md). With no two independent human labelers assigned, **H1 and H4 claims are strictly verifier-led** (`pytest`, `numeric_consistency`, `citation_resolve`), and judge-only domains (`support_triage`, `content_generation`) are **descriptive only**.

## 4. Measured Spend & Pacing Forecast (`87` Live Gemini Calls)

From [PILOT_REPORT.md](PILOT_REPORT.md) (`50` calls) + [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md) (`37` calls):

| Scope | Projected Calls | Nominal USD (`SpendLedger`) | Est. Cache Size | Min Paced Wall Time (`4.5s`/call) |
|---|---:|---:|---:|---:|
| Small 5-task × 1-seed `factorial8` subset | `720` | `~$1.12–$1.61` | `~8.3–10.9 MB` | `~54 min` |
| Full 75-task × 1-seed `factorial8` | `10,800` | `~$16.70–$24.20` | `~124–163 MB` | `~13.5 hours` |
| Full 75-task × 3-seed `factorial8` | `32,400` | `~$50.20–$72.60` | `~372–490 MB` | `~40.5 hours` |

> Free-tier Google AI Studio RPD quotas do **not** permit running the full `10,800–32,400`-call study in a single session. Any live execution beyond the pilot must be explicitly approved in capped tranches by the repository owner, and synthetic/offline rehearsal outputs must never be mixed into live study results.

## 5. Frozen Build Offline Rehearsal

- Executed `tests/integration/eval/test_offline_rehearsal.py` on branch `feat/56-57-validation-status-and-freeze` against the calibrated config hashes above (`NETWORK_ATTEMPTS=0`).
