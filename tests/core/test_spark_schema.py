"""Validation and Arrow columns must survive PySpark's UDF transport."""

from collections.abc import Iterator
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import BaseModel, Field, ValidationError, field_validator

pytest.importorskip("pyspark")
from pyspark.serializers import CloudPickleSerializer

from openaivec import PreparedTask, spark_ext
from openaivec._schema.spec import EnumSpec, FieldSpec, ObjectSpec, _build_model
from openaivec.task import nlp


def _run_worker(monkeypatch, task, body):
    """Transport the actual UDF closure, substituting only the API and Spark decorator."""

    async def respond(**options):
        parsed = None
        if body is not None:
            parsed = options["text_format"].model_validate({"assistant_messages": [{"id": 0, "body": body}]})
        return SimpleNamespace(output_parsed=parsed)

    client = SimpleNamespace(responses=SimpleNamespace(parse=respond))
    monkeypatch.setattr(spark_ext, "get_async_client", lambda: client)
    monkeypatch.setattr(spark_ext, "pandas_udf", lambda **kwargs: lambda fn: fn)
    udf = spark_ext.task_udf(task, model_name="test", max_validation_retries=0)
    codec = CloudPickleSerializer()
    worker = codec.loads(codec.dumps(udf))
    [output] = worker(iter([pd.Series(["input"])]))
    return output


def test_worker_keeps_morphology_validator(monkeypatch):
    body = {"tokens": ["one"], "pos_tags": [], "lemmas": ["one"], "morphological_features": ["single"]}
    with pytest.raises(ValidationError, match="same length"):
        _run_worker(monkeypatch, nlp.morphological_analysis(), body)


def test_worker_keeps_alias(monkeypatch):
    output = _run_worker(monkeypatch, nlp.multilingual_translation(["is"]), {"is": "já"})
    assert output.to_dict("records") == [{"is_": "já"}]


def test_inferred_schema_preserves_enum_and_required_nullable_bounds(monkeypatch):
    fields = [
        FieldSpec(
            name="status",
            type="enum",
            description="Status",
            enum_spec=EnumSpec(name="Status", values=["ok", "in progress"]),
        ),
        FieldSpec(name="count", type="integer", description="Count", minimum=1, nullable=True),
    ]
    task = PreparedTask("extract", _build_model(ObjectSpec(name="Summary", fields=fields)))
    valid = {"status": "in progress", "count": 1}
    assert _run_worker(monkeypatch, task, valid).to_dict("records") == [valid]
    assert pd.isna(_run_worker(monkeypatch, task, dict(valid, count=None)).iloc[0]["count"])
    for invalid in [dict(valid, count=0), dict(valid, status="other"), {"status": "ok"}]:
        with pytest.raises(ValidationError):
            _run_worker(monkeypatch, task, invalid)


def test_local_model_omits_unrelated_driver_locals(monkeypatch):
    unrelated = Lock()
    sentinel = "unrelated driver value"

    class Inner(BaseModel):
        label: str = Field(alias="name")

        @field_validator("label")
        @classmethod
        def clean(cls, value):
            return value.strip()

    class Outer(BaseModel):
        item: Inner

    initial = [(model.__pydantic_parent_namespace__, model.__pydantic_validator__) for model in (Outer, Inner)]
    task = PreparedTask("extract", Outer)
    output = _run_worker(monkeypatch, task, {"item": {"name": " ok "}})
    assert output.to_dict("records") == [{"item": {"label": "ok"}}]
    data = CloudPickleSerializer().dumps(spark_ext.task_udf(task, model_name="test"))
    assert sentinel.encode() not in data
    for model, (namespace, validator) in zip((Outer, Inner), initial):
        assert model.__pydantic_parent_namespace__ is namespace
        assert model.__pydantic_validator__ is validator
    assert not unrelated.locked()


def test_unserializable_validator_fails_at_registration(monkeypatch):
    lock = Lock()

    class Local(BaseModel):
        name: str

        @field_validator("name")
        @classmethod
        def locked(cls, name):
            with lock:
                return name.strip()

    monkeypatch.setattr(spark_ext, "pandas_udf", lambda **kwargs: lambda fn: fn)
    with pytest.raises(TypeError, match="serialize"):
        spark_ext.responses_udf("extract", response_format=Local)


def test_excluded_field_cannot_be_silently_dropped(monkeypatch):
    class Hidden(BaseModel):
        label: str = Field(exclude=True)

    monkeypatch.setattr(spark_ext, "pandas_udf", lambda **kwargs: lambda fn: fn)
    with pytest.raises(ValueError, match="excluded"):
        spark_ext.responses_udf("extract", response_format=Hidden)


def test_spark_schema_against_lean(monkeypatch, contract_cases):
    for case in contract_cases["SPARK"]:
        body = case["body"]
        if "codes" in case:
            task = nlp.multilingual_translation(case["codes"])
            out = _run_worker(monkeypatch, task, body)
            assert list(out.columns) == list(task.response_format.model_fields), case["id"]
            assert [[k, None if pd.isna(v) else v] for k, v in out.iloc[0].items()] == case["expected"], case["id"]
            continue
        task = nlp.sentiment_analysis()
        if case["valid"]:
            expected = task.response_format.model_validate(body).model_dump()
            assert _run_worker(monkeypatch, task, body).to_dict("records") == [expected], case["id"]
        else:
            with pytest.raises(ValidationError):
                task.response_format.model_validate(body)
            with pytest.raises(ValidationError):
                _run_worker(monkeypatch, task, body)


@pytest.mark.spark
def test_local_spark_schema_transport(spark_session):
    """Run the dynamic translation model across a real Spark worker and Arrow boundary."""
    task = nlp.multilingual_translation(["is", "en"])
    udf = spark_ext.task_udf(task, model_name="test")
    worker = udf.func

    @spark_ext.pandas_udf(returnType=udf.returnType)
    def probe(parts: Iterator[pd.Series]) -> Iterator[pd.DataFrame]:
        async def predict(batch, inputs):
            return [
                batch.response_format.model_validate({"is": "já", "en": "yes"}) if item else None for item in inputs
            ]

        with (
            patch.object(spark_ext, "get_async_client", return_value=object()),
            patch.object(spark_ext.AsyncBatchResponses, "parse", predict),
        ):
            yield from worker(parts)

    frame = spark_session.createDataFrame([("text",), ("",)], ["value"]).coalesce(1)
    rows = frame.select(probe("value").alias("out")).collect()
    assert [row.out.asDict() for row in rows] == [{"is_": "já", "en": "yes"}, {"is_": None, "en": None}]
