"""Negative controls for the evidence gate in the docs job."""

import pytest

from formal.check_contracts import _require_passes, _validate


@pytest.fixture
def example():
    return (
        [
            {
                "id": "ONE",
                "issue": 280,
                "proofs": ["Foo.checked"],
                "cases": ["a"],
                "test": "tests/core/test_contract_evidence.py::test_one",
                "implementation": ["formal/Verify.lean"],
            }
        ],
        [{"theorem": "Foo.checked", "required": True}],
        {"ONE": [{"id": "a"}]},
    )


def test_requires_verified_statements_and_exact_cases(example):
    entries, audit, fixtures = example
    _validate(entries, audit, fixtures)
    for invalid in ([], [{"theorem": "Foo.checked", "required": False}]):
        with pytest.raises(ValueError):
            _validate(entries, invalid, fixtures)
    for invalid in ({}, {"ONE": []}, {"ONE": [{"id": "b"}]}, {"ONE": [{"id": "a"}] * 2}):
        with pytest.raises(ValueError):
            _validate(entries, audit, invalid)
    with pytest.raises(ValueError):
        _validate(entries * 2, audit, fixtures)


def test_missing_skipped_or_partial_evidence_fails(example):
    entry = example[0][0]
    node = entry["test"]
    _require_passes([entry], {node}, {node: ["a"]})
    for passed, cases in [(set(), {node: ["a"]}), ({node}, {}), ({node}, {node: []})]:
        with pytest.raises(ValueError):
            _require_passes([entry], passed, cases)
