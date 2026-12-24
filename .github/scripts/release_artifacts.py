"""Guard releases and bind the two installed distributions to their original bytes."""

import argparse
import json
import re
import subprocess
import tarfile
from email.parser import BytesParser
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

__all__ = []


def _require_verification(args: argparse.Namespace) -> None:
    if args.validation_result != "success" or args.verification_result != "success":
        raise SystemExit(
            f"Release prerequisites did not succeed: Python={args.validation_result}, Lean={args.verification_result}"
        )
    if (
        not re.fullmatch(r"[a-f0-9]{40}", args.revision)
        or args.verification_revision != args.revision
        or not re.fullmatch(r"[1-9][0-9]*", args.verification_artifact)
    ):
        raise SystemExit("Missing or stale Lean verification evidence for the release commit")


def _fingerprints(payload: Path, tag: str, revision: str, *, allow_attestations: bool = False) -> dict[str, object]:
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise SystemExit("Invalid release tag or commit")
    stem = f"openaivec-{tag[1:]}"
    names = [f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"]
    allowed = {*names, ".gitignore"}
    if allow_attestations:
        allowed.update(f"{name}.publish.attestation" for name in names)
    dist = payload / "dist"
    entries = {path.name: path for path in dist.iterdir()}
    if (
        set(names) - entries.keys()
        or entries.keys() - allowed
        or any(path.is_symlink() or not path.is_file() for path in entries.values())
    ):
        raise SystemExit(f"Expected only the wheel and sdist for {tag} in {dist}")
    digests = {}
    for name in names:
        with (dist / name).open("rb") as stream:
            digests[name] = file_digest(stream, "sha256").hexdigest()
    return {"revision": revision, "tag": tag, "sha256": digests}


def _validate_metadata(artifact: Path, version: str) -> None:
    stem = f"openaivec-{version}"
    if artifact.suffix == ".whl":
        with ZipFile(artifact) as wheel:
            metadata = wheel.read(f"{stem}.dist-info/METADATA")
    else:
        with tarfile.open(artifact, mode="r:gz") as sdist:
            stream = sdist.extractfile(f"{stem}/PKG-INFO")
            if stream is None:
                raise SystemExit("Source archive PKG-INFO is not a file")
            metadata = stream.read()
    headers = BytesParser().parsebytes(metadata)
    if headers.get_all("Version") != [version] or headers.get_all("Name") != ["openaivec"]:
        raise SystemExit(f"Unexpected package name or version in {artifact.name}")


def _smoke(args: argparse.Namespace) -> None:
    payload = args.payload.resolve()
    receipt = payload / "distribution-smoke.json"
    if receipt.exists():
        raise SystemExit("Distribution smoke requires a fresh payload")
    fingerprints = _fingerprints(payload, args.tag, args.revision)
    version = args.tag[1:]
    script = Path(__file__).with_name("runtime_smoke.py").resolve()
    for artifact in sorted((payload / "dist").glob("*")):
        if artifact.name == ".gitignore":
            continue
        _validate_metadata(artifact, version)
        with TemporaryDirectory(prefix="openaivec-smoke-") as directory:
            venv = Path(directory) / "venv"
            python = str(venv / "bin" / "python")
            print(f"Installing {artifact.name} in a fresh environment", flush=True)
            subprocess.run(["uv", "venv", "--python", "3.11", str(venv)], cwd=directory, check=True)
            subprocess.run(
                ["uv", "pip", "install", "--no-cache", "--python", python, str(artifact)], cwd=directory, check=True
            )
            subprocess.run(["uv", "pip", "check", "--python", python], cwd=directory, check=True)
            subprocess.run([python, "-I", str(script), "--expected-version", version], cwd=directory, check=True)
    if fingerprints != _fingerprints(payload, args.tag, args.revision):
        raise SystemExit("Distribution bytes changed during the smoke tests")
    receipt.write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")


def _verify(args: argparse.Namespace) -> None:
    fingerprints = _fingerprints(args.payload, args.tag, args.revision, allow_attestations=args.after_pypi)
    receipt = json.loads((args.payload / "distribution-smoke.json").read_text(encoding="utf-8"))
    if fingerprints != receipt:
        raise SystemExit("Release artifacts do not match the smoke-tested files, tag and commit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("revision")
    gate.add_argument("validation_result")
    gate.add_argument("verification_result")
    gate.add_argument("verification_revision")
    gate.add_argument("verification_artifact")
    for name in ("smoke", "verify"):
        command = commands.add_parser(name)
        command.add_argument("payload", type=Path)
        command.add_argument("tag")
        command.add_argument("revision")
        if name == "verify":
            command.add_argument("--after-pypi", action="store_true")
    args = parser.parse_args()
    {"gate": _require_verification, "smoke": _smoke, "verify": _verify}[args.command](args)


if __name__ == "__main__":
    main()
