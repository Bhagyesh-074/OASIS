# 6. Discussion & Conclusion

### 6.1 Threats to Validity & Current Limitations
- **Live Study Pending:** Empirical evaluation (`H1`–`H6`) and human judge validation (`150` stratified outputs, Step 56) have not yet been executed; all currently verified evidence is offline engineering and reproducibility verification (`docs/CLAIM_TRACEABILITY.md`).
- **Model Drift & Provider Pinning:** Pinned model identifiers (`NFR-5`) reject aliases such as `latest` and unpinned Gemini endpoints; the JSONL replay cache (`FR-30`, `ADR-015`) preserves exact post-hoc analysis even after upstream model deprecation.
- **Judge Subjectivity:** Cohen's kappa thresholds are preregistered in `docs/JUDGE_VALIDATION.md` (`>= 0.6` supports judge claims; `0.4–<0.6` requires verifier corroboration; `< 0.4` makes judge results descriptive). Human agreement results are pending Step 56.
- **Synthetic Injection Realism:** The six-type taxonomy with severity disaggregation (`ADR-014`) guards against crude detection artifacts, though real-world compound failures remain outside synthetic mutation coverage.
- **Data Privacy & Secret Scrubbing:** `scan_secrets()` redacts credentials and API keys only, not prompt/response text; private or PII inputs are excluded from benchmark runs and caches.

### 6.2 Conclusion (Draft — Pending Live Results)
OASIS implements a framework-agnostic supervisory layer over LangGraph and AutoGen/AG2 with complexity-based sizing, 4D gateway budget admission control, three-layer monitoring, negotiated mid-run replacement, configuration memory, and exact zero-network replay. All core offline invariants, packaging checks, Docker Compose health checks, and the 342-cell synthetic rehearsal pass. Empirical conclusions regarding mechanism interference, quality/cost tradeoffs, failure recall, and human-validated judge reliability will be written strictly after Steps 54–62 complete.
