"""Exact integer bounds from inference through generated models (#288)."""

import json

import pytest
from pydantic import ValidationError

from openaivec._schema.infer import _contract_prompt
from openaivec._schema.spec import FieldSpec, ObjectSpec, _build_model


def _spec(kind="integer", **options):
    return ObjectSpec.model_validate_json(
        json.dumps({"name": "Reading", "fields": [{"name": "count", "description": "Count", "type": kind, **options}]})
    )


def _check(case):
    spec = _spec(minimum=case["lo"], maximum=case["hi"], nullable=case["nullable"])
    if not case["build"]:
        with pytest.raises(ValueError, match="minimum must not exceed"):
            _build_model(spec)
        return
    model = _build_model(spec)
    schema = model.model_json_schema()["properties"]["count"]
    if case["nullable"]:
        schema = next(t for t in schema["anyOf"] if t["type"] == "integer")
    for key, bound in (("minimum", case["lo"]), ("maximum", case["hi"])):
        if bound is not None:
            assert schema[key] == bound and type(schema[key]) is int
            assert f"{key}: {bound}" in _contract_prompt(spec)
    for value, accept in zip(case["values"], case["accept"], strict=True):
        data = json.dumps({"count": value})
        if accept:
            assert model.model_validate_json(data).count == value
        else:
            with pytest.raises(ValidationError):
                model.model_validate_json(data)
    with pytest.raises(ValidationError):
        model.model_validate({})


def test_bounds_against_lean(contract_cases):
    for case in contract_cases["BOUNDS"]:
        _check(case)


@pytest.mark.parametrize("bound", [2**53 + 1, -(2**53 + 1), 2**63 + 1, 10**400 + 1])
def test_native_integer_never_rounds(bound):
    field = FieldSpec(name="count", type="integer", description="Count", minimum=bound, maximum=bound)
    model = _build_model(ObjectSpec(name="Exact", fields=[field]))
    assert model(count=bound).count == bound
    for neighbor in [bound - 1, bound + 1]:
        with pytest.raises(ValidationError):
            model(count=neighbor)


@pytest.mark.parametrize("invalid", [True, "1.5", 0.5, float("nan"), float("inf"), float(2**53), -float(2**53)])
def test_reject_ambiguous_integer_bounds(invalid):
    with pytest.raises(ValueError):
        _build_model(_spec(minimum=invalid))


def test_float_constraints_and_whole_number_compatibility():
    model = _build_model(_spec(minimum=-1.0, maximum=2.0))
    assert model(count=-1).count == -1
    decimal = _build_model(_spec("float", minimum=-1.25, maximum=2))
    assert decimal(count=-1.25).count == -1.25
    with pytest.raises(ValidationError):
        decimal(count=-1.26)
    for value in (2**53 + 1, 2**1024 - 1, -(10**400)):
        with pytest.raises(ValueError, match="representable"):
            _build_model(_spec("float", maximum=value))
