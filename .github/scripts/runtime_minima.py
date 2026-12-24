"""Resolve minimum direct runtime dependencies and smoke-test a local wheel."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

__all__ = []


def _run(phase: str, *argv: str, cwd: Path, unsatisfiable: str | None = None) -> None:
    print(f"\n{phase}", flush=True)
    result = subprocess.run(argv, cwd=cwd, check=False)
    if result.returncode:
        detail = unsatisfiable if result.returncode == 1 and unsatisfiable else phase
        raise SystemExit(f"{detail} failed (exit {result.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("core", "polars", "spark"))
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()

    root = Path.cwd()
    evidence = args.evidence.resolve()
    evidence.mkdir()
    constraints = evidence / "resolved.txt"
    extra = [] if args.profile == "core" else ["--extra", args.profile]
    wheel_policy = ["--only-binary", ":all:"]
    if args.profile == "spark":
        wheel_policy += ["--no-binary", "pyspark"]

    with TemporaryDirectory(prefix="openaivec-minima-") as directory:
        work = Path(directory)
        venv = work / "venv"
        python = str(venv / "bin" / "python")
        _run("Python 3.11 environment setup", "uv", "venv", "--python", "3.11", str(venv), cwd=work)
        _run(
            "Runtime dependency resolution",
            "uv",
            "pip",
            "compile",
            "--python",
            python,
            "--resolution",
            "lowest-direct",
            *extra,
            str(root / "pyproject.toml"),
            "-o",
            str(constraints),
            cwd=work,
        )
        _run(
            "Wheel availability check",
            "uv",
            "pip",
            "compile",
            "--python",
            python,
            *wheel_policy,
            str(constraints),
            "-o",
            str(evidence / "installable.txt"),
            cwd=work,
            unsatisfiable="Compatible wheel availability for resolved versions",
        )
        _run(
            "Runtime dependency installation",
            "uv",
            "pip",
            "sync",
            "--python",
            python,
            *wheel_policy,
            str(evidence / "installable.txt"),
            cwd=work,
        )
        dist = work / "dist"
        _run("Project wheel build", "uv", "build", "--wheel", "--python", python, "--out-dir", str(dist), cwd=root)
        (wheel,) = dist.glob("openaivec-*.whl")
        _run(
            "Project wheel installation",
            "uv",
            "pip",
            "install",
            "--no-deps",
            "--python",
            python,
            str(wheel),
            cwd=work,
        )
        _run("Installed dependency consistency", "uv", "pip", "check", "--python", python, cwd=work)
        installed = subprocess.check_output(
            ["uv", "pip", "list", "--format", "json", "--python", python], cwd=work, text=True
        )
        (evidence / "installed.json").write_text(installed, encoding="utf-8")
        print(installed, flush=True)
        _run(
            "Installed runtime smoke",
            python,
            "-I",
            str(Path(__file__).with_name("runtime_smoke.py").resolve()),
            *extra,
            cwd=work,
        )


if __name__ == "__main__":
    main()
