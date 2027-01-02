# Step 65 — Offline Artifact Bundle & Reproduction Guide

- **Bundle version:** `oasis-artifact-v1`
- **Provenance class:** `synthetic_rehearsal_bundle` (`study_eligible: false`)
- **Live study status:** Steps 58–62 (`oracle`, primary `eval` matrix, H3 detection, H5 memory, H1–H6 study regeneration) are **deferred pending live study quota / paid API allocation**. No synthetic or rehearsal outputs are presented as study findings.
- **Judge validation status:** See [JUDGE_VALIDATION_STATUS.md](JUDGE_VALIDATION_STATUS.md) (solo-owner verifier-led fallback; zero fabricated human labels).

## 1. One-Command Build & Zero-Network Verification

From the repository root with the pinned offline environment active (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):

```powershell
python -m oasis.eval.artifact_bundle --output .\artifacts\oasis-artifact-v1 --verify --replay-db .\artifacts\_verify_replay.db
```

This single command:
1. Copies frozen configuration files (`config/*.yaml`, `benchmark_manifest.json`, `protocol_v1_freeze.json`) and audit documentation (`docs/`).
2. Seeds an isolated synthetic demo SQLite snapshot (`demo/demo.db`) and scrubbed JSONL replay cache (`demo/cache/demo.jsonl`) via `oasis.demo.seed_offline_demo()`.
3. Writes `artifact_manifest.json` (with CRLF-normalized SHA-256 config hashes and protocol hash) and `CHECKSUMS.sha256`.
4. Scans all text/JSON/JSONL/YAML/Markdown files with `scan_secrets()` (fails closed on any finding).
5. Verifies every file checksum, config hash, and protocol hash — rejecting missing, extra, or tampered files.
6. Replays the bundled `full` synthetic run with `socket.socket.connect` blocked and asserts identical terminal status, call count, and token total.

## 2. Volatile vs Stable Fields

- **Stable (checksummed):** All frozen configs, protocol freeze JSON, audit documentation, and CRLF-normalized digests recorded in `CHECKSUMS.sha256`.
- **Volatile across rebuilds:** SQLite database pages, `run_id` ULIDs, `created_at`/`ended_at` timestamps, and `wall_ms` timings generated when seeding a fresh `demo/demo.db`. Comparing two separate builds should compare semantic fields (terminal status, call counts, token totals, config hashes), not raw SQLite file hashes.

## 3. Licensing, Redaction & Secrets

- **No credentials or `.env` files** are ever included in the bundle (`secret_findings: 0`).
- **No private or held-out live `eval` transcripts** are included; `demo/` holds only synthetic authored support-triage demo records.
- Public dataset references in `config/benchmark_manifest.json` follow the upstream source attributions documented in `README.md` and `docs/CLAIM_TRACEABILITY.md`.
