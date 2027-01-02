# Step 56 — Independent Judge Validation Status (Verifier-Led Fallback)

- **Date:** 2027-01-02
- **Status:** **Deferred (no two independent human labelers available)** — operating under the **preregistered verifier-led fallback**
- **Owner mode:** Solo repository owner (no separate independent labelers or reviewer currently assigned)
- **Plan reference:** Step 56 · `B12` · `B13` · `X06`

> **Scientific integrity rule:** Human validation ratings are **never** fabricated, simulated, or replaced with LLM self-grading. Because two independent human labelers did not blindly score `150` stratified calibration outputs, **no Cohen's/weighted kappa score is claimed**.

## 1. Active Preregistered Fallback Interpretation

Per Step 56's preregistered fallback rule (lowest tier when independent human-judge agreement cannot be established):

| Scope | Evaluation Basis | Permitted Claim Strength |
|---|---|---|
| `code_generation` (`pytest`) | Deterministic local verifier (`code-v1`) | Verifier-led empirical measurement |
| `quant_analysis` (`numeric_consistency`) | Deterministic local verifier (`numeric-v1`) | Verifier-led empirical measurement |
| `research_qa` (`citation_resolve`) | Deterministic local citation verifier (`citation-resolve-v1`) | Verifier-led empirical measurement |
| `support_triage` (`r3` LLM judge) | Unvalidated LLM judge (`gemini/gemini-3.5-flash-lite`) | **Descriptive only** — must not support primary H1/H4 claims |
| `content_generation` (`r3` LLM judge) | Unvalidated LLM judge (`gemini/gemini-3.5-flash-lite`) | **Descriptive only** — must not support primary H1/H4 claims |

- **H1 & H4:** Verifier-led domains only (`code_generation`, `quant_analysis`, `research_qa`).
- **L2 online monitor (`support-triage-v0`):** Used operationally to trigger supervision/replacement events; not cited as validated ground truth.

## 2. Frozen Tooling Ready for Future Human Review

If two independent human labelers later complete the `150`-output study, the existing code already implements the blinded protocol with zero changes required:

- **Rubric (unchanged, frozen):** `config/rubric_r3.yaml` (SHA-256 `fc0b38b4d3f250364e006963ae4ae53e0e7113690a00a7dc39c5c0bea955c6cb`)
- **Sampling & blind forms:** `src/oasis/eval/judge_validation.py` (`Candidate.from_output()`, `draw_sample()`, `LabelForm` — strips judge scores and randomizes case IDs)
- **Agreement analysis:** `src/oasis/eval/judge_agreement.py` (`agreement()`, `evaluate()`, `interpretation()`, `reviewer_packet()`)
- **Sample requirement:** `25` frozen `calibration`-split tasks (`5` domains × `3` ordinal bands × `10` outputs = `150` outputs), zero `eval`-split tasks.
- **Role separation:** `Roles.independent()` requires `4` distinct participants (`judge_owner`, `human_a`, `human_b`, `reviewer`).
