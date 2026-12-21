"""Require audited statements and passing, nonempty case comparisons in the same job."""

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(variable):
    return json.loads(Path(os.environ[variable]).read_text(encoding="utf-8"))


def _validate(entries, audit, fixtures):
    required = {row["theorem"] for row in audit if row.get("required")}
    keys = [entry["id"] for entry in entries]
    if not keys or len(set(keys)) != len(keys) or set(keys) != fixtures.keys():
        raise ValueError("Duplicate or missing requirement or fixture group")
    for entry in entries:
        key = entry["id"]
        if not entry["proofs"] or set(entry["proofs"]) - required:
            raise ValueError(f"{key} needs a theorem with a checked statement")
        if not entry["implementation"] or not all((ROOT / p).is_file() for p in entry["implementation"]):
            raise ValueError(f"{key} refers to missing implementation files")
        if not entry["issue"] or "::" not in entry["test"]:
            raise ValueError(f"{key} needs an issue and a pytest node")
        ids = [case["id"] for case in fixtures[key]]
        if not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(entry["cases"]):
            raise ValueError(f"{key} has empty, duplicate or unexpected cases")


def _require_passes(entries, passed, observed):
    for entry in entries:
        node = entry["test"]
        if node not in passed or sorted(observed.get(node, [])) != sorted(entry["cases"]):
            raise ValueError(f"{node} did not pass with all expected cases")


class _Results:
    def __init__(self):
        self.passed = set()
        self.observed = {}
        self.skipped = set()

    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, "wasxfail"):
            self.skipped.add(report.nodeid)
        if report.when == "call" and report.passed:
            self.passed.add(report.nodeid)
            self.observed[report.nodeid] = [value for name, value in report.user_properties if name == "lean_case"]


def main():
    entries = json.loads((ROOT / "formal/requirements.json").read_text(encoding="utf-8"))
    fixtures = _read("OPENAIVEC_CONTRACT_CASES")
    _validate(entries, _read("OPENAIVEC_THEOREM_REPORT"), fixtures)
    execution = _read("OPENAIVEC_EXECUTION_CONFORMANCE")
    integrations = _read("OPENAIVEC_INTEGRATIONS_CONFORMANCE")
    if (
        not execution["retryStatuses"]
        or not execution["embeddingPacking"]
        or not integrations["pandas"]["values"]
        or not integrations["duckdb"]["inputs"]
        or not integrations["chunks"]["expected"]
        or not _read("OPENAIVEC_TASK_CONFORMANCE")["tasks"]
    ):
        raise ValueError("Empty execution, integration or task comparisons")
    results = _Results()
    nodes = [
        "tests/core/test_execution_conformance.py::test_retry_classification_agrees_with_lean",
        "tests/core/test_execution_conformance.py::test_embedding_packing_agrees_with_lean",
        "tests/core/test_integrations_conformance.py::test_pandas_fillna_matches_lean_positions[False]",
        "tests/core/test_integrations_conformance.py::test_pandas_fillna_matches_lean_positions[True]",
        "tests/core/test_integrations_conformance.py::test_duckdb_response_matches_lean_null_layout",
        "tests/core/test_integrations_conformance.py::test_text_chunking_matches_lean_token_limit",
        "tests/core/test_contract_evidence.py",
        "tests/test_documentation_examples.py",
        "tests/test_task_catalog.py::test_lean_task_schema_conformance",
        *(entry["test"] for entry in entries),
    ]
    status = pytest.main(nodes, plugins=[results])
    if status:
        raise SystemExit(status)
    if results.skipped:
        raise ValueError(f"Skipped or expected-failure tests in verification job: {sorted(results.skipped)}")
    missing = {node for node in nodes if "::" in node} - results.passed
    if missing:
        raise ValueError(f"Missing required comparison tests: {sorted(missing)}")
    _require_passes(entries, results.passed, results.observed)
    target = Path(os.environ["OPENAIVEC_CONTRACT_CASES"]).with_name("verified-contracts.json")
    target.write_text(
        json.dumps(
            {
                "revision": os.environ.get("GITHUB_SHA"),
                "requirements": entries,
                "passed": sorted(results.passed),
                "observed": results.observed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
