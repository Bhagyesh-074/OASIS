# 4. Experimental Setup

### 4.1 Benchmark Design and Domains

The [OASIS benchmark](../../docs/BENCHMARK.md) contains 100 tasks across five domains. Each domain contributes five calibration tasks and 15 held-out evaluation tasks. The evaluation set comprises 75 tasks.

1. Code generation uses HumanEval and MBPP with sandboxed tests.
2. Research QA uses HotpotQA with answer and citation checks.
3. Quantitative analysis uses GSM8K with numeric and arithmetic checks.
4. Support triage uses authored customer escalation tasks.
5. Content generation uses authored writing tasks.

The [final scoring policy](../../docs/FINAL_SCORING.md) uses domain verifiers for the first three domains and the r3 rubric for the authored tasks. We reserve the calibration split for tuning and blinded judge validation.

### 4.2 Factorial Ablation Matrix

The [registered design](../../docs/EXPERIMENT_DESIGN.md) crosses complexity sizing, budget adaptation and active intervention in LangGraph. Each arm has 225 planned runs across 75 tasks and three seeds. All arms share gateway admission, safety limits, the same initial opportunity count per slot and the same evaluation policy. Intervention combines monitoring with replacement. The primary experiment uses cold memory and the heuristic estimator.

| Arm | Sizing | Budget adaptation | Intervention |
| --- | --- | --- | --- |
| `vanilla_fixed` | Off | Off | Off |
| `tce_only` | On | Off | Off |
| `rbe_only` | Off | On | Off |
| `tce_rbe` | On | On | Off |
| `rtpm_re` | Off | Off | On |
| `tce_rtpm_re` | On | Off | On |
| `rbe_rtpm_re` | Off | On | On |
| `full` | On | On | On |

We plan 1,800 factorial runs and 1,125 fixed-size oracle runs. The oracle tests team sizes one through five at each seed. The paired replacement comparison uses a separate `tce_rbe_monitor` control that retains monitoring. The passive `monitor_only` arm supplies the detection experiment. Single-agent, planner and native CaptainAgent comparisons are exploratory. We report AutoGen boundary swaps separately.

We aggregate seeds within task before computing paired contrasts. We report missing outcomes, failures, all attempts and charged usage. The interaction analysis estimates three pairwise differences of differences and the three-way interaction.

### 4.3 Synthetic Failure Injection Taxonomy (FR-28)
To evaluate detector recall without artifacts, we author a controlled synthetic failure injection harness implementing a 6-type failure taxonomy:
1. **Topical Drift:** Semantic drift away from task objectives.
2. **Numeric Perturbation:** Altering numerical figures, percentages, or statistical values.
3. **Fabricated Citation:** Generating plausible but non-existent bibliographic references.
4. **Silent Truncation:** Abruptly cutting off outputs mid-generation.
5. **Subtask Substitution:** Answering an easier adjacent question rather than the requested task.
6. **Confident Contradiction:** Asserting direct factual contradictions with high confidence.

Each failure type is injected at three calibrated severity levels: Subtle, Moderate, and Gross.
