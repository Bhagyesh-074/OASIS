# 5. Evaluation Results

> **Status: Pending Live Study (Steps 54–62).** Previous placeholder numbers in this draft were removed during the Step 66 claim audit because authorized live benchmark runs and Step 56 human judge labeling have not yet been executed. Offline `FakeLLM` rehearsal results verify engineering invariants and reproducibility only and are never reported as empirical study findings.

### 5.1 Ablation Study & Quality-Cost Frontier (`H1`, `H2`, `H4`, `H5`)
Table 2 reserves slots for the registered 8 factorial arms and 4 controls (`config/experiment_design.yaml`). All empirical metrics (medians, 10,000-resample bootstrap 95% CIs, paired Wilcoxon signed-rank tests, rank-biserial effect sizes, and Holm-Bonferroni adjusted p-values) will be regenerated from the frozen live SQLite ledger via `src/oasis/eval/stats.py` after Steps 58–62.

### 5.2 Failure Detection Recall (`H3`)
Table 3 reserves slots for disaggregated detection recall across all 6 failure types × 3 severity levels (with exact per-cell denominators and applicability counts) against Random Flagging and Drift-Only reference baselines. Per `ADR-014` and `docs/TESTING.md`, recall is never reported as an aggregate alone.

### 5.3 Verified Offline Engineering Measurements (Non-Empirical)
- **Supervisory Compute Overhead (`NFR-1`, Step 51):** Using a 50-repeat protocol with `embedder_mode="deterministic_stub"` (16-core Intel64, 16 GB RAM, Python 3.11.15), median supervisory compute is **108.32 ms** (baseline) and **410.46 ms** (worst-case full), both below the **500 ms** `NFR-1` limit. Judge network latency and MiniLM startup weight load are reported separately. Token-share hypothesis `H6` remains `not_evaluated_non_live` until live runs complete.
- **Offline Rehearsal & Replay Purity (`FR-30`, Step 52):** On 5 synthetic `support_triage` tasks × 8 factorial arms × 3 seeds (**120** primary + **120** zero-network replay + **75** oracle + **15** detection + **10** memory + **2** failed-retry cells), `python -m oasis.eval.rehearsal` completed with `NETWORK_ATTEMPTS=0`, exact DB/summary/interaction reconciliation, and `0` secret-scan findings. Formal invariant check: `tests/invariant/eval/test_replay_purity.py`.
