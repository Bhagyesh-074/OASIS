"""Verify the frozen Step 57 evaluation protocol matches current configs and manifest."""

from __future__ import annotations

import json
from pathlib import Path

from oasis.bench.population import frozen_manifest
from oasis.eval.calibration import config_hashes

FREEZE_PATH = Path(__file__).resolve().parents[3] / "config" / "protocol_v1_freeze.json"


def test_protocol_v1_freeze_matches_configs_and_manifest() -> None:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    assert freeze["protocol_version"] == "oasis-eval-protocol-v1"
    assert freeze["judge_validation_status"] == "deferred_no_independent_labelers_verifier_led_fallback"
    assert freeze["h1_h4_claim_basis"] == "verifier_led_only"
    assert freeze["config_hashes"] == config_hashes()

    manifest = frozen_manifest()
    cal = sorted(e.task_id for e in manifest.tasks if e.split == "calibration")
    ev = sorted(e.task_id for e in manifest.tasks if e.split == "eval")
    assert freeze["calibration_task_ids"] == cal
    assert freeze["eval_task_ids"] == ev
    assert freeze["task_counts"] == {"total": len(manifest.tasks), "calibration": len(cal), "eval": len(ev)}
