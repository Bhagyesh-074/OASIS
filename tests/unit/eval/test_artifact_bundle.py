"""Unit tests for the Step 65 offline research artifact bundle."""

from __future__ import annotations

from pathlib import Path

import pytest

from oasis.eval.artifact_bundle import build_artifact_bundle, verify_artifact_bundle


def test_build_and_verify_artifact_bundle_offline(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    built = build_artifact_bundle(bundle_dir)
    assert built["bundle_version"] == "oasis-artifact-v1"
    assert built["provenance_class"] == "synthetic_rehearsal_bundle"
    assert built["study_eligible"] is False
    assert built["secret_findings"] == 0
    assert (bundle_dir / "CHECKSUMS.sha256").is_file()
    assert (bundle_dir / "artifact_manifest.json").is_file()
    assert (bundle_dir / "demo" / "demo.db").is_file()

    verified = verify_artifact_bundle(bundle_dir, replay_db_path=tmp_path / "replay.db")
    assert verified["verified"] is True
    assert verified["secret_findings"] == 0
    assert verified["replay"] is not None
    assert verified["replay"]["matched"] is True
    assert verified["replay"]["provenance_class"] == "replay"

    # Tampering with any bundled file must fail checksum verification.
    target = bundle_dir / "docs" / "EVALUATION_PROTOCOL_V1.md"
    target.write_text(target.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_artifact_bundle(bundle_dir)
