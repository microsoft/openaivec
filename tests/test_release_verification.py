import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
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


WORKFLOW = SCRIPT.parent.parent / "workflows/publish.yml"
TAG = "v1.0.0"
REPOSITORY = "example/openaivec"
ASSETS = [
    "openaivec-1.0.0-py3-none-any.whl",
    "openaivec-1.0.0.tar.gz",
    "openaivec-1.0.0-py3-none-any.whl.bundle.json",
    "openaivec-1.0.0.tar.gz.bundle.json",
]


def _release_step(name):
    workflow = WORKFLOW.read_text(encoding="utf-8")
    step = re.split(r"^      - name: ", workflow, flags=re.MULTILINE)
    [body] = [part for part in step if part.startswith(name + "\n")]
    return textwrap.dedent(body.split("        run: |\n", 1)[1])


@pytest.fixture
def release_cli(tmp_path):
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("Release workflow runs in Bash on Linux")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['GH_CALLS'], 'a') as log:\n"
        "    log.write(json.dumps(args) + '\\n')\n"
        "if '--repo' not in args or args[args.index('--repo') + 1] != os.environ['GITHUB_REPOSITORY']:\n"
        "    sys.exit('repository must be explicit outside a checkout')\n"
        "if args[:2] == ['release', 'view']:\n"
        "    print('\\n'.join(json.loads(os.environ['RELEASE_ASSETS'])))\n"
        "elif args[:2] != ['release', 'delete-asset']:\n"
        "    sys.exit('unexpected gh command')\n",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    sleep = bin_dir / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sleep.chmod(0o755)
    dist = tmp_path / "release-package/dist"
    dist.mkdir(parents=True)
    signatures = tmp_path / "signatures"
    signatures.mkdir()
    for asset in ASSETS:
        ((signatures if asset.endswith(".bundle.json") else dist) / asset).touch()
    log = tmp_path / "gh-calls.jsonl"

    def run(step, assets):
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": REPOSITORY,
            "RELEASE_TAG": TAG,
            "RELEASE_ASSETS": json.dumps(assets),
            "GH_CALLS": str(log),
        }
        for variable in ("GH_REPO", "GH_TOKEN", "GITHUB_TOKEN"):
            env.pop(variable, None)
        log.write_text("", encoding="utf-8")
        result = subprocess.run(
            ["bash", "-c", _release_step(step)], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
        )
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        return result, calls

    return run


@pytest.mark.parametrize("missing", [False, True])
def test_release_assets_verified_outside_checkout(release_cli, missing):
    result, calls = release_cli("Verify GitHub Release assets", ASSETS[:-1] if missing else ASSETS)
    assert result.returncode == int(missing), result.stderr
    assert calls == [["release", "view", TAG, "--repo", REPOSITORY, "--json", "assets", "--jq", ".assets[].name"]] * (
        6 if missing else 1
    )
    if missing:
        assert f"Missing release assets after 6 checks: {ASSETS[-1]}" in result.stdout
    else:
        assert f"Verified all release assets for {TAG}" in result.stdout


def test_manual_recovery_cleanup_outside_checkout(release_cli):
    stale = "openaivec-0.9.0.tar.gz"
    result, calls = release_cli("Remove mismatched assets from an incomplete release", [*ASSETS, stale, "other.txt"])
    assert result.returncode == 0, result.stderr
    assert calls == [
        ["release", "view", TAG, "--repo", REPOSITORY, "--json", "assets", "--jq", ".assets[].name"],
        ["release", "delete-asset", TAG, stale, "--repo", REPOSITORY, "--yes"],
    ]


@pytest.mark.parametrize("with_prior_calls", [False, True])
def test_release_cli_preserves_early_bash_failure(release_cli, monkeypatch, with_prior_calls):
    step = "Verify GitHub Release assets"
    if with_prior_calls:
        result, calls = release_cli(step, ASSETS)
        assert result.returncode == 0, result.stderr
        assert calls

    monkeypatch.setattr(sys.modules[__name__], "_release_step", lambda _: "printf 'early Bash failure\\n' >&2\nexit 23")
    result, calls = release_cli(step, ASSETS)

    assert result.returncode == 23, result.stderr
    assert result.stderr == "early Bash failure\n"
    assert calls == []
