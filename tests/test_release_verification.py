import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/release_artifacts.py"
REVISION = "1" * 40


@pytest.mark.parametrize(
    ("validation", "verification", "verified_commit", "artifact", "error"),
    [
        ("success", "success", REVISION, "42", ""),
        ("failure", "success", REVISION, "42", "did not succeed"),
        ("success", "failure", REVISION, "42", "did not succeed"),
        ("success", "skipped", REVISION, "42", "did not succeed"),
        ("success", "cancelled", REVISION, "42", "did not succeed"),
        ("success", "success", "2" * 40, "42", "stale"),
        ("success", "success", REVISION, "", "Missing"),
    ],
)
def test_release_requires_successful_same_revision_evidence(validation, verification, verified_commit, artifact, error):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "gate", REVISION, validation, verification, verified_commit, artifact],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is (not error)
    if error:
        assert error in result.stderr


def test_malformed_distribution_produces_no_smoke_receipt(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "openaivec-1.0.0-py3-none-any.whl").write_bytes(b"not a wheel")
    (dist / "openaivec-1.0.0.tar.gz").write_bytes(b"not a source archive")
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "smoke", str(tmp_path), "v1.0.0", REVISION],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "BadZipFile" in result.stderr
    assert not (tmp_path / "distribution-smoke.json").exists()


def test_changed_artifact_no_longer_matches_smoke_receipt(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    files = {"openaivec-1.0.0-py3-none-any.whl": b"initial wheel", "openaivec-1.0.0.tar.gz": b"initial sdist"}
    for name, contents in files.items():
        (dist / name).write_bytes(contents)
    receipt = {"revision": REVISION, "tag": "v1.0.0", "sha256": {k: sha256(v).hexdigest() for k, v in files.items()}}
    (tmp_path / "distribution-smoke.json").write_text(json.dumps(receipt), encoding="utf-8")
    command = [sys.executable, "-I", str(SCRIPT), "verify", str(tmp_path), "v1.0.0", REVISION]

    subprocess.run(command, check=True)
    (dist / "openaivec-1.0.0.tar.gz").write_bytes(b"changed sdist")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and "do not match" in result.stderr
