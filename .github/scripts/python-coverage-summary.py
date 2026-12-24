"""Render comparable deterministic line and branch counts from coverage.py."""

import argparse
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

__all__ = []


def _ratio(covered: int, total: int) -> str:
    return f"{covered}/{total} ({covered / total:.1%})" if total else "0/0"


def _row(name: str, row: dict[str, int]) -> str:
    lines = _ratio(row["covered_lines"], row["num_statements"])
    branches = _ratio(row["covered_branches"], row["num_branches"])
    return f"| {name} | {lines} | {branches} |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=Path)
    parser.add_argument("pytest", type=Path)
    args = parser.parse_args()
    report = json.loads(args.coverage.read_text(encoding="utf-8"))
    if not report["meta"]["branch_coverage"] or not report["files"]:
        raise SystemExit("Expected nonempty line and branch coverage")
    skip_reasons = Counter(skipped.attrib["message"] for skipped in ElementTree.parse(args.pytest).iter("skipped"))
    print("## Deterministic Python coverage\n")
    print("Source: `src/openaivec`; pytest selector: `not slow and not requires_api`.")
    print("Live API and slow tests are deselected. Generated Lean fixtures are only supplied by verification CI.\n")
    for reason, count in sorted(skip_reasons.items()):
        print(f"- {count} skipped: {reason}")
    print("\n| Module | Lines | Branches |\n| --- | ---: | ---: |")
    print(_row("**Total**", report["totals"]))
    for path, data in sorted(report["files"].items()):
        print(_row(f"`{path}`", data["summary"]))
    print("\n<details><summary>Missing lines and branches</summary>\n")
    print("| Module | Missing lines | Missing branches (source to target) |\n| --- | --- | --- |")
    for path, data in sorted(report["files"].items()):
        lines = ", ".join(map(str, data["missing_lines"]))
        branches = ", ".join(f"{start}->{end if end > 0 else 'exit'}" for start, end in data["missing_branches"])
        if lines or branches:
            print(f"| `{path}` | {lines or '-'} | {branches or '-'} |")
    print("\n</details>")


if __name__ == "__main__":
    main()
