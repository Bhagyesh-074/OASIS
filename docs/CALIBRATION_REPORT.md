# Step 55 — Calibration Report (Calibration Split Only)

- **Date:** 2027-01-02
- **Protocol:** `step55-calibration-v1` (offline, reproducible via `src/oasis/eval/calibration.py`) + `step55-gemini-calibration-live-v1` (live Gemini batch on 2 representative calibration tasks)
- **Dataset split:** **Strictly the 25 frozen `calibration`-split tasks** (`5` per domain: `code_generation`, `content_generation`, `quant_analysis`, `research_qa`, `support_triage`). **`eval_tasks_touched: 0`** (enforced fail-closed by `load_calibration_tasks()` and `evaluate_calibration()` against `config/benchmark_manifest.json`).
- **Live provider/model:** `gemini/gemini-3.5-flash-lite` (observed `response.model`: `gemini-3.5-flash-lite` on `37/37` cached calls, `4.5s` free-tier pacing, `secret_findings: 0`).

> **Scope note:** All parameter decisions below were derived exclusively from the `calibration` split and two isolated live calibration runs. No held-out `eval` task contributed to tuning. Step 57 remains the final freeze gate after Step 56 human judge validation.

## 1. Selected Changes & Rationale

| Config | Parameter | Before (Placeholder) | Selected (Frozen Candidate) | Evidence |
|---|---|---:|---:|---|
| `config/cm.yaml` | `similarity_floor` | `0.75` | **`0.35`** | On `25` calibration tasks (`n=50` same-domain pairs, `n=250` cross-domain pairs), `0.75` gave **`0.000` (`0%`) hits** (same-domain max `0.504`, median `0.282` vs cross-domain median `0.006`). `0.35` gives `0.240` same-domain hit rate vs `0.036` cross-domain (**6.7× separation**). |
| `config/rtpm.yaml` | `flag_threshold` | `0.50` | **`0.40`** | Cuts clean reference false flags from **`0.240` → `0.160`** while keeping identical **`0.920`** cross-domain unrelated-answer detection. Confirmed live: `hotpotqa_5a7cd0fd55429909bec76823` normal outputs scored **`0.404–0.408`** relevance and triggered **4 false-alarm replacement events** at `0.50`. |
| `config/rtpm.yaml` | `escalation_floor` | `0.50` | **`0.40`** | Aligned with `flag_threshold` so L2 escalation targets the same calibrated relevance boundary without inflating unnecessary supervision calls. |
| `config/complexity.yaml` | `weights` / `thresholds` | `0.4 / 0.4 / 0.2` | **Unchanged** | Tied both tested alternatives (`23/32` ordinal concordance on labeled calibration tasks) without inflating `quant_analysis` mean MVTS (`2.6` vs `3.0` / `3.2`). |
| `config/budget_profiles.yaml` | `tight` / `moderate` / `generous` | `80k` / `200k` / `400k` | **Unchanged** | `moderate` (`200k` tokens, `$0.75`, `300s`, `60` calls) cleanly completed both live calibration runs (`12.2k` and `36.7k` tokens) and Step 54 `vanilla_fixed` (`90.6k` tokens). `tight` (`80k`) intentionally exercises budget pressure against unreduced fixed teams. |
| `config/replacement.yaml` | `max_replacements_per_run` | `2` | **Unchanged** | Exercised live on `hotpotqa_5a7cd0fd55429909bec76823` (`2` executed, `1` `denied_exhausted`, `1` `denied_cap`). |
| `config/detection.yaml` / `injection.yaml` | defaults | provisional | **Unchanged** | Retained pending Step 56 human judge validation and Step 57 final freeze. |

## 2. Offline Candidate Comparison (`25` Calibration Tasks, `0` Network)

### TCE candidates (`10` labeled authored tasks, `32` comparable ordinal pairs)

| Candidate | MVTS Distribution | Concordant / Comparable | Domain Mean MVTS (`code` / `content` / `quant` / `research` / `support`) |
|---|---|---:|---|
| **`current_0.4_0.4_0.2` (selected)** | `{1: 10, 2: 12, 3: 1, 4: 2}` | `23 / 32` | `1.8 / 1.2 / 2.6 / 2.0 / 1.4` |
| `balanced_0.34_0.33_0.33` | `{1: 10, 2: 9, 3: 5, 4: 1}` | `23 / 32` | `1.8 / 1.2 / 3.0 / 2.0 / 1.4` |
| `tighter_thresholds` | `{1: 10, 2: 8, 3: 4, 4: 3}` | `23 / 32` | `2.0 / 1.2 / 3.2 / 2.2 / 1.4` |

### Configuration Memory `similarity_floor` grid (`n=50` same-domain, `n=250` cross-domain)

| `similarity_floor` | Same-Domain Hit Rate | Cross-Domain Hit Rate |
|---:|---:|---:|
| **`0.35` (selected)** | `0.240` | `0.036` |
| `0.45` | `0.040` | `0.008` |
| `0.55` | `0.000` | `0.008` |
| `0.65` | `0.000` | `0.000` |
| `0.75` (old placeholder) | `0.000` | `0.000` |
| `0.85` | `0.000` | `0.000` |

### RTPM L1 relevance threshold grid (`25` clean reference vs `25` shifted unrelated)

| Threshold | Clean Flag Rate (FPR) | Cross-Domain Detect Rate |
|---:|---:|---:|
| `0.15` | `0.040` | `0.800` |
| `0.25` | `0.080` | `0.840` |
| `0.30` | `0.120` | `0.840` |
| `0.35` | `0.160` | `0.920` |
| **`0.40` (selected)** | **`0.160`** | **`0.920`** |
| `0.50` (old placeholder) | `0.240` | `0.920` |
| `0.60` | `0.400` | `1.000` |

## 3. Live Gemini Calibration Batch (`full` Arm, `moderate` Budget, `4.5s` Pacing)

| Task (`split=calibration`) | Domain | Stmt Chars | Status | Calls | Tokens (Sup) | Nominal USD (Sup) | Wall ms | Scores (Layers) | Replacements | Replay |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---|
| `support_triage_003` | `support_triage` | 779 | `completed` | 12 | 12,162 (`4,091`) | `$0.008376` (`$0.001755`) | 55,760 | 12 (`l1_embed`, `l2_judge`) | 0 | `matched: true` |
| `hotpotqa_5a7cd0fd55429909bec76823` | `research_qa` | 4,545 | `completed` | 24 | 36,720 (`16,916`) | `$0.013795` (`$0.006131`) | 114,929 | 36 (`l1_embed`, `l2_judge`, `l3_verifier`) | 4 (`2` exec, `1` exhausted, `1` cap) | `matched: true` |

- **Cache totals (`37` records incl. `1` `final_judge` call):** `46,377` in + `3,446` out = `49,823` tokens, `$0.0225281` nominal USD, `241,885` bytes (`~6.5 KB/call`), provider latency min `551.0 ms` / median `2,021.7 ms` / max `6,257.5 ms`, `secret_findings: 0`, `empty_justifications: 0`.
- **Real bug caught & fixed:** `support_triage_003`'s `final_judge` returned valid `r3` grades (`4, 4, 4`), unwrapped cleanly by `strip_json_fence()`, but `final_scoring.py` rejected `response.model = "gemini-3.5-flash-lite"` against `"gemini/gemini-3.5-flash-lite"`. Fixed via `_response_model_matches()` (exact match or Gemini's prefix-stripped canonical ID only; all other mismatches still fail closed).
- **L3 citation note:** On `hotpotqa_5a7cd0fd55429909bec76823`, `citation-resolve-v1` flagged two `"-"` tokens as fabricated citations (`quality_composite: 0.0`). Tracked as an honest caveat for `research_qa` formatting review before Step 57 freeze.

## 4. Revised Live Spend & Pacing Re-Estimate (Combined `87` Live Gemini Calls)

Combining Step 54 (`50` calls, `$0.1121194`, `170,554` tokens) + Step 55 (`37` calls, `$0.0225281`, `49,823` tokens):
- **Average:** `~2,533` tokens/call (`220,377 / 87`), **`~$0.00155`/call nominal USD** (`$0.1346475 / 87`), `~11.5 KB`/call cache (`998,865 / 87`).
- **`720`-call matrix** (`5` tasks × `1` seed × `factorial8`): **`~$1.12`–`$1.61` nominal USD** (upper bound uses Step 54's `vanilla_fixed`-heavy rate), **`~1.8M–2.5M` tokens**, **`~8.3–10.9 MB` cache**, **`~54 min`** minimum at `4.5s` free-tier pacing.

## 5. Frozen Config SHA-256 Hashes (CRLF-Normalized)

| File | SHA-256 |
|---|---|
| `benchmark_manifest.json` | `ac8bbc6de2354480584ae5c83e16f7c397fcf2e0d0a5b1c41ac97fdabc92c7b8` |
| `budget_profiles.yaml` | `636572b0cd02679a18e0f200e4441b74dd341a8765942604c2f1ab5ddf624188` |
| `cm.yaml` | `51844fe0182dbf0d33f0e56c3600e693b6b32349de64369e2881d372120d49da` |
| `complexity.yaml` | `c7739f939baf941298c963acd21df7407295684cec92dc864807dafcbe0a6b3b` |
| `detection.yaml` | `36b0211f437a3bfeb8b71e5b2a288ebf38ffc886ec29aed76e2d5cfda5a59eb2` |
| `injection.yaml` | `83a7e41f7f6df3f71535f15c7a5671de7aab6b5c8d2ce004cb5951936ba545a5` |
| `replacement.yaml` | `8b4ff1284ce8f5f0e5b3017a92a9acbfdf86c279097d945b4b9952dfa0d3b1be` |
| `rtpm.yaml` | `43b0c33eb3cdea2fdf0d3fdc13bdc56f5513fe327421c18038b443a706f4efb8` |
| `rubric_r3.yaml` | `fc0b38b4d3f250364e006963ae4ae53e0e7113690a00a7dc39c5c0bea955c6cb` |
| `templates.yaml` | `5359561da31df8d19b3739e2aef6e64a9282131a4cad28c903e035a168bff0fa` |

## 6. Honest Caveats

- `calibration` split holds only `25` tasks (`10` with ordinal `complexity_label`), so CM and RTPM thresholds are calibrated on modest sample sizes; **re-verify `hotpotqa` citation-extraction handling of `"-"` and `support_triage` final judge scores after merging `_response_model_matches()`.**
- Live calibration batch ran `2` of `25` tasks (`1` short, `1` long) on `full` only to conserve free-tier quota; Step 56 (`150` outputs with 2 independent human labelers) is still required before Step 57 freeze.
