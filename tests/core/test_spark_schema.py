"""Validation and Arrow columns must survive PySpark's UDF transport."""

from collections.abc import Iterator
from enum import Enum, Flag, IntEnum, IntFlag, StrEnum
from io import BytesIO
from json import dumps
from re import escape
from threading import Lock
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pytest
from pydantic import BaseModel, Field, ValidationError, create_model, field_validator

pytest.importorskip("pyspark")
from pyspark.errors import PythonException
from pyspark.serializers import CloudPickleSerializer
from pyspark.sql.pandas.serializers import ArrowStreamPandasUDFSerializer
from pyspark.worker import wrap_pandas_batch_iter_udf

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


def _stub_structured_udf(response_format):
    udf = spark_ext.responses_udf("extract fields", response_format=response_format, model_name="test")
    worker = udf.func

    def run(parts: Iterator[pd.Series]) -> Iterator[pd.DataFrame]:
        async def predict(batch, inputs):
            return [batch.response_format.model_validate_json(item) if item else None for item in inputs]

        with (
            patch.object(spark_ext, "get_async_client", return_value=object()),
            patch.object(spark_ext.AsyncBatchResponses, "parse", predict),
        ):
            yield from worker(parts)

    return run, udf.returnType


@pytest.fixture
def numeric_udf():
    class Nested(BaseModel):
        id: int
        ids: list[int | None]
        amounts: list[float]

    class Numeric(BaseModel):
        id: int | None
        amount: float
        nested: Nested | None = None

    return _stub_structured_udf(Numeric)


def _numeric_payloads():
    return [
        {
            "id": 2**31,
            "amount": 16777217.0,
            "nested": {"id": 2**53 + 1, "ids": [-(2**63), None, 2**63 - 1], "amounts": [0.1, 16777217.0]},
        },
        {"id": 2**53 + 1, "amount": 0.1, "nested": None},
        None,
        {"id": None, "amount": 1.0000000000000002, "nested": None},
        {"id": -(2**63), "amount": 0.0, "nested": None},
        {"id": 2**63 - 1, "amount": 0.0, "nested": None},
    ]


def _arrow_round_trip(batch, schema, safecheck):
    serializer = ArrowStreamPandasUDFSerializer(
        timezone="UTC", safecheck=safecheck, assign_cols_by_name=True, df_for_struct=True, arrow_cast=True
    )
    worker = wrap_pandas_batch_iter_udf(lambda: iter([batch]), schema, {})
    output = BytesIO()
    serializer.dump_stream(worker(), output)
    with pa.ipc.open_stream(output.getvalue()[4:]) as reader:
        return reader.read_all().column(0).to_pylist()


@pytest.mark.parametrize("safecheck", [False, True])
def test_spark_numeric_arrow_round_trip(numeric_udf, safecheck):
    run, schema = numeric_udf
    inputs = _numeric_payloads()
    [batch] = run(iter([pd.Series([dumps(row) if row is not None else "" for row in inputs])]))
    rows = _arrow_round_trip(batch, schema, safecheck)
    assert rows == [row if row is not None else dict.fromkeys(schema.fieldNames()) for row in inputs]


@pytest.mark.parametrize(
    ("fields", "path"),
    [
        ({"id": 2**63}, r"id"),
        ({"nested": {"id": -(2**63) - 1, "ids": [], "amounts": []}}, r"nested\.id"),
        ({"nested": {"id": 1, "ids": [0, 2**63], "amounts": []}}, r"nested\.ids\[1\]"),
    ],
)
def test_spark_numeric_range_error_identifies_field(numeric_udf, fields, path):
    run, _ = numeric_udf
    payload = {"id": 1, "amount": 0.0, **fields}
    with pytest.raises(ValueError, match=rf"'{path}'.*signed 64-bit"):
        list(run(iter([pd.Series([dumps(payload)])])))


def test_spark_numeric_against_lean(numeric_udf, contract_cases):
    run, schema = numeric_udf
    for case in contract_cases["SPARK_NUMERIC"]:
        parts = iter([pd.Series([dumps(row) if row is not None else "" for row in case["inputs"]])])
        expected = case["expected"]
        if "rejected" in expected:
            with pytest.raises(ValueError, match=rf"'{escape(expected['rejected'])}'.*signed 64-bit"):
                list(run(parts))
            continue
        [batch] = run(parts)
        rows = [row if row is not None else dict.fromkeys(schema.fieldNames()) for row in expected["rows"]]
        for safecheck in (False, True):
            assert _arrow_round_trip(batch, schema, safecheck) == rows, (case["id"], safecheck)


@pytest.mark.spark
@pytest.mark.parametrize("safecheck", [False, True])
def test_local_spark_numeric_round_trip(spark_session, numeric_udf, safecheck):
    run, schema = numeric_udf
    probe = spark_ext.pandas_udf(returnType=schema)(run)
    inputs = _numeric_payloads()
    frame = spark_session.createDataFrame([(dumps(row) if row is not None else "",) for row in inputs], ["value"])
    safety_key = "spark.sql.execution.pandas.convertToArrowArraySafely"
    previous = spark_session.conf.get(safety_key)
    try:
        spark_session.conf.set(safety_key, str(safecheck).lower())
        output = frame.coalesce(1).select(probe("value").alias("out"))
        assert output.schema["out"].dataType.simpleString() == (
            "struct<id:bigint,amount:double,nested:struct<id:bigint,ids:array<bigint>,amounts:array<double>>>"
        )
        rows = [row.out.asDict(recursive=True) for row in output.collect()]
    finally:
        spark_session.conf.set(safety_key, previous)
    assert rows == [row if row is not None else dict.fromkeys(schema.fieldNames()) for row in inputs]


@pytest.mark.spark
def test_local_spark_numeric_range_error(spark_session, numeric_udf):
    run, schema = numeric_udf
    probe = spark_ext.pandas_udf(returnType=schema)(run)
    payload = dumps({"id": 0, "amount": 1.0, "nested": {"id": 1, "ids": [2**63], "amounts": []}})
    frame = spark_session.createDataFrame([(payload,)], ["value"]).coalesce(1)
    with pytest.raises(PythonException, match=r"'nested\.ids\[0\]'.*signed 64-bit"):
        frame.select(probe("value")).collect()


@pytest.fixture
def literal_responses():
    class Detail(BaseModel):
        flags: list[Literal[True, False, None]]
        label: Literal["ok", "no"]

    class Row(BaseModel):
        code: Literal[0, 1] | None
        detail: Detail | None

    predictions = [
        Row(code=0, detail=Detail(flags=[False], label="no")),
        Row(code=1, detail=Detail(flags=[True, None, False], label="ok")),
        Row(code=None, detail=Detail(flags=[], label="ok")),
        Row(code=1, detail=None),
        None,
    ]
    expected = [row.model_dump() if row is not None else {"code": None, "detail": None} for row in predictions]
    return Row, predictions, expected


@pytest.mark.parametrize("safecheck", [False, True])
def test_literal_types_survive_arrow_round_trip(literal_responses, safecheck):
    model, predictions, expected = literal_responses
    schema = spark_ext._pydantic_to_spark_schema(model)
    frame = spark_ext._structured_response_frame(predictions, schema, pd.RangeIndex(len(predictions)))
    rows = _arrow_round_trip(frame, schema, safecheck)
    assert schema.simpleString() == "struct<code:bigint,detail:struct<flags:array<boolean>,label:string>>"
    assert rows == expected


@pytest.mark.spark
def test_local_spark_literal_round_trip(spark_session, literal_responses):
    model, predictions, expected = literal_responses
    run, schema = _stub_structured_udf(model)
    probe = spark_ext.pandas_udf(returnType=schema)(run)
    inputs = [(row.model_dump_json() if row is not None else "",) for row in predictions]
    frame = spark_session.createDataFrame(inputs, ["value"]).coalesce(1)
    rows = frame.select(probe("value").alias("out")).collect()
    assert [row.out.asDict(recursive=True) for row in rows] == expected


def test_mixed_literal_rejected_with_field_name():
    class Row(BaseModel):
        code: Literal[False, 1]

    with pytest.raises(ValueError, match=r"Row\.code.*Literal"):
        spark_ext.responses_udf("extract", response_format=Row, model_name="test")


def test_unsupported_literal_rejected_at_registration():
    class Row(BaseModel):
        payload: Literal[b"bytes"]

    with pytest.raises(ValueError, match=r"Row\.payload.*Literal"):
        spark_ext.responses_udf("extract", response_format=Row, model_name="test")


@pytest.mark.parametrize(
    ("annotation", "reason"),
    [
        (Literal[False, 0], "Unsupported Literal type"),
        (Literal[b"bytes"], "Unsupported Literal type"),
        (Literal[-9223372036854775809, 0], "signed 64-bit"),
        (Literal[0, 9223372036854775808], "signed 64-bit"),
    ],
)
def test_nested_literal_rejected_at_registration(annotation, reason):
    detail = create_model("Detail", codes=(list[annotation] | None, ...))
    row = create_model("Row", details=(list[detail], ...))
    with pytest.raises(ValueError, match=rf"Row\.details\[\]\.codes\[\].*{reason}"):
        spark_ext.responses_udf("extract", response_format=row, model_name="test")


def test_spark_literals_against_lean(contract_cases):
    for case in contract_cases["SPARK_LITERAL"]:
        choices = [item["bytes"].encode() if isinstance(item, dict) else item for item in case["choices"]]
        annotation = Literal[tuple(choices)]
        detail = create_model("Detail", codes=(list[annotation] | None, ...))
        row = create_model("Row", details=(detail, ...))
        expected = case["expected"]
        if expected is None:
            with pytest.raises(ValueError, match=r"Row\.details\.codes\[\].*Literal"):
                spark_ext.responses_udf("extract", response_format=row, model_name="test")
            continue

        schema = spark_ext.responses_udf("extract", response_format=row, model_name="test").returnType
        codes = schema["details"].dataType["codes"].dataType
        assert type(codes.elementType).__name__ == expected, case["id"]
        inputs = [{"details": {"codes": choices}}, {"details": {"codes": None}}]
        predictions = [row.model_validate(payload) for payload in inputs] + [None]
        frame = spark_ext._structured_response_frame(predictions, schema, pd.RangeIndex(len(predictions)))
        for safecheck in (False, True):
            assert _arrow_round_trip(frame, schema, safecheck) == [*inputs, {"details": None}], (
                case["id"],
                safecheck,
            )


@pytest.fixture
def enum_responses():
    class StringStatus(StrEnum):
        OPEN = "open"
        CLOSED = "closed"

    class IntPriority(IntEnum):
        LOW = -(2**63)
        HIGH = 2**63 - 1

    class ClassicStrEnum(str, Enum):
        OK = "ok"
        NO = "no"

    class BaseStatus(str, Enum):
        pass

    class DerivedStatus(BaseStatus):
        READY = "ready"

    class PlainIntEnum(Enum):
        ZERO = 0
        ONE = 1

    class PlainFloatEnum(Enum):
        HALF = 0.5
        FULL = 1.0

    class PlainBoolEnum(Enum):
        NO = False
        YES = True

    class NullableIntEnum(Enum):
        NONE = None
        OK = 200

    class PlainStrEnum(Enum):
        ALPHA = "alpha"

    class Detail(BaseModel):
        priorities: list[IntPriority | None]
        weight: PlainFloatEnum | None
        flag: PlainBoolEnum | None
        code: NullableIntEnum

    class Row(BaseModel):
        status: StringStatus | None
        classic: ClassicStrEnum
        derived: DerivedStatus
        plain_str: PlainStrEnum
        plain_int: PlainIntEnum
        detail: Detail | None

    predictions = [
        Row(
            status=StringStatus.OPEN,
            classic=ClassicStrEnum.OK,
            derived=DerivedStatus.READY,
            plain_str=PlainStrEnum.ALPHA,
            plain_int=PlainIntEnum.ONE,
            detail=Detail(
                priorities=[IntPriority.LOW, None, IntPriority.HIGH],
                weight=PlainFloatEnum.HALF,
                flag=PlainBoolEnum.YES,
                code=NullableIntEnum.OK,
            ),
        ),
        Row(
            status=None,
            classic=ClassicStrEnum.NO,
            derived=DerivedStatus.READY,
            plain_str=PlainStrEnum.ALPHA,
            plain_int=PlainIntEnum.ZERO,
            detail=Detail(
                priorities=[],
                weight=None,
                flag=PlainBoolEnum.NO,
                code=NullableIntEnum.NONE,
            ),
        ),
        Row(
            status=StringStatus.CLOSED,
            classic=ClassicStrEnum.OK,
            derived=DerivedStatus.READY,
            plain_str=PlainStrEnum.ALPHA,
            plain_int=PlainIntEnum.ONE,
            detail=None,
        ),
        None,
    ]
    expected = [
        row.model_dump(mode="json") if row is not None else dict.fromkeys(Row.model_fields) for row in predictions
    ]
    return Row, predictions, expected


@pytest.mark.parametrize("safecheck", [False, True])
def test_enum_types_survive_arrow_round_trip(enum_responses, safecheck):
    model, predictions, expected = enum_responses
    schema = spark_ext.responses_udf("extract", response_format=model, model_name="test").returnType
    frame = spark_ext._structured_response_frame(predictions, schema, pd.RangeIndex(len(predictions)))
    rows = _arrow_round_trip(frame, schema, safecheck)
    assert schema.simpleString() == (
        "struct<status:string,classic:string,derived:string,plain_str:string,plain_int:bigint,"
        "detail:struct<priorities:array<bigint>,weight:double,flag:boolean,code:bigint>>"
    )
    assert rows == expected


@pytest.mark.parametrize("safecheck", [False, True])
def test_zero_only_int_flag_survives_arrow_round_trip(safecheck):
    class ZeroOnly(IntFlag):
        NONE = 0

    class Row(BaseModel):
        flag: ZeroOnly

    predictions = [Row(flag=ZeroOnly.NONE), None]
    schema = spark_ext.responses_udf("extract", response_format=Row, model_name="test").returnType
    frame = spark_ext._structured_response_frame(predictions, schema, pd.RangeIndex(len(predictions)))
    assert schema.simpleString() == "struct<flag:bigint>"
    assert _arrow_round_trip(frame, schema, safecheck) == [{"flag": 0}, {"flag": None}]


def _local_noncanonical_enum_row(kind):
    match kind:
        case "str_alias":

            class Status(StrEnum):
                OPEN = "open"
                ACTIVE = "open"

            class Row(BaseModel):
                value: Status

            return Row, {"value": "open"}, {"value": "open"}
        case "int_alias":

            class Code(IntEnum):
                ONE = 1
                UNO = 1

            class Row(BaseModel):
                value: Code

            return Row, {"value": 1}, {"value": 1}
        case "zero_flag":

            class ZeroOnly(IntFlag):
                NONE = 0

            class Row(BaseModel):
                value: ZeroOnly

            return Row, {"value": 0}, {"value": 0}
        case "composite_flag":

            class Permissions(IntFlag):
                READ = 1
                WRITE = 2
                ALL = READ | WRITE

            class Row(BaseModel):
                value: Permissions

            return Row, {"value": 3}, {"value": 3}
        case "negative_flag":

            class Mask(IntFlag):
                ALL = -1
                READ = 1

            class Row(BaseModel):
                value: Mask

            return Row, {"value": -1}, {"value": -1}
        case "plain_flag_none":

            class Access(Flag):
                NONE = 0
                READ = 1

            class Row(BaseModel):
                value: Access

            return Row, {"value": 0}, {"value": 0}
        case _:
            raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    ["str_alias", "int_alias", "zero_flag", "composite_flag", "negative_flag", "plain_flag_none"],
)
def test_local_noncanonical_enum_worker_transport(monkeypatch, kind):
    model, body, expected = _local_noncanonical_enum_row(kind)
    worker_model = spark_ext._worker_model(model)
    assert worker_model.model_json_schema() == model.model_json_schema()
    output = _run_worker(monkeypatch, PreparedTask("extract", model), body)
    assert output.to_dict("records") == [expected]


def test_local_str_enum_worker_transport(monkeypatch):
    class LocalStatus(StrEnum):
        PASS = "pass"

    class Row(BaseModel):
        status: LocalStatus

    output = _run_worker(monkeypatch, PreparedTask("extract", Row), {"status": "pass"})
    assert output.to_dict("records") == [{"status": "pass"}]


@pytest.mark.spark
def test_local_spark_enum_round_trip(spark_session, enum_responses):
    model, predictions, expected = enum_responses
    run, schema = _stub_structured_udf(model)
    probe = spark_ext.pandas_udf(returnType=schema)(run)
    inputs = [(row.model_dump_json() if row is not None else "",) for row in predictions]
    frame = spark_session.createDataFrame(inputs, ["value"]).coalesce(1)
    rows = frame.select(probe("value").alias("out")).collect()
    assert [row.out.asDict(recursive=True) for row in rows] == expected


@pytest.mark.spark
@pytest.mark.parametrize(
    "kind",
    ["str_alias", "int_alias", "zero_flag", "composite_flag", "negative_flag", "plain_flag_none"],
)
def test_local_spark_noncanonical_enum_round_trip(spark_session, kind):
    model, body, expected = _local_noncanonical_enum_row(kind)
    run, schema = _stub_structured_udf(model)
    probe = spark_ext.pandas_udf(returnType=schema)(run)
    frame = spark_session.createDataFrame([(dumps(body),), ("",)], ["value"]).coalesce(1)
    rows = frame.select(probe("value").alias("out")).collect()
    assert [row.out.asDict(recursive=True) for row in rows] == [expected, {"value": None}]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("empty", "Unsupported Enum type"),
        ("null_only", "Unsupported Enum type"),
        ("mixed", "Unsupported Enum type"),
        ("bool_and_int", "Unsupported Enum type"),
        ("bytes", "Unsupported Enum type"),
        ("too_large_int", "signed 64-bit"),
        ("too_small_int", "signed 64-bit"),
        ("oversized_int_flag", "signed 64-bit"),
        ("inf_float", "finite"),
        ("neg_inf_float", "finite"),
        ("nan_float", "finite"),
        ("bare_enum", "Unsupported Enum type"),
    ],
)
def test_nested_enum_rejected_at_registration(case, reason):
    cases = {
        "empty": Enum("EmptyEnum", {}),
        "null_only": Enum("NullOnlyEnum", {"NONE": None}),
        "mixed": Enum("MixedEnum", {"COUNT": 1, "LABEL": "one"}),
        "bool_and_int": Enum("BoolAndIntEnum", {"FALSE": False, "ONE": 1}),
        "bytes": Enum("BytesEnum", {"RAW": b"bytes"}),
        "too_large_int": IntEnum("TooLargeIntEnum", {"OVER": 2**63}),
        "too_small_int": Enum("TooSmallIntEnum", {"UNDER": -(2**63) - 1}),
        "oversized_int_flag": IntFlag("Permissions", {"READ": 1, "ALL": (1 << 64) - 1}),
        "inf_float": Enum("InfFloatEnum", {"OK": 1.5, "INF": float("inf")}),
        "neg_inf_float": Enum("NegInfFloatEnum", {"OK": 1.5, "NEG_INF": float("-inf")}),
        "nan_float": Enum("NanFloatEnum", {"OK": 1.5, "NAN": float("nan")}),
        "bare_enum": Enum,
    }
    detail = create_model("Detail", values=(list[cases[case]] | None, ...))
    row = create_model("Row", details=(list[detail], ...))
    with pytest.raises(ValueError, match=rf"Row\.details\[\]\.values\[\].*{reason}"):
        spark_ext.responses_udf("extract", response_format=row, model_name="test")
