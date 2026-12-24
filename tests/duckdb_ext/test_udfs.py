import base64
import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Annotated
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import duckdb
import pyarrow as pa
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, create_model

from openaivec import PreparedTask, duckdb_ext
from openaivec._provider import CONTAINER
from openaivec._responses import AsyncBatchResponses


class NullableRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str | None


class NestedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    details: NullableRecord
    history: list[NullableRecord]
    tags: list[str]


@pytest.mark.parametrize("method_name", ["responses_udf", "task_udf"])
@pytest.mark.parametrize(
    ("response_format", "body"),
    [
        (str, "ok"),
        (NullableRecord, {"label": None}),
        (NestedRecord, {"details": {"label": None}, "history": [{"label": None}], "tags": []}),
    ],
)
@pytest.mark.parametrize("texts", [[], [None, None], ["missing", "missing"], ["value", None, "missing", "value"]])
def test_duckdb_response_nulls_preserve_type_and_order(monkeypatch, method_name, response_format, body, texts):
    seen = []

    def respond(**kwargs):
        messages = json.loads(kwargs["input"])["user_messages"]
        seen.extend(message["body"] for message in messages)
        if messages[0]["body"] == "missing":
            return SimpleNamespace(output_parsed=None)
        output = kwargs["text_format"].model_validate(
            {"assistant_messages": [{"id": message["id"], "body": body} for message in messages]}
        )
        return SimpleNamespace(output_parsed=output)

    parse = AsyncMock(side_effect=respond)
    client = Mock(spec=AsyncOpenAI)
    client.responses = Mock(parse=parse)
    resolve = CONTAINER.resolve
    monkeypatch.setattr(CONTAINER, "resolve", lambda kind: client if kind is AsyncOpenAI else resolve(kind))
    with duckdb.connect() as connection:
        if method_name == "task_udf":
            duckdb_ext.task_udf(
                connection,
                "reply",
                task=PreparedTask(instructions="echo", response_format=response_format),
                batch_size=1,
            )
        else:
            duckdb_ext.responses_udf(
                connection, "reply", instructions="echo", response_format=response_format, batch_size=1
            )
        connection.execute("CREATE TABLE inputs(id INTEGER, value VARCHAR)")
        if texts:
            connection.executemany("INSERT INTO inputs VALUES (?, ?)", list(enumerate(texts)))
        expected = [(index, body if text == "value" else None) for index, text in enumerate(texts)]
        assert connection.sql("SELECT id, reply(value) FROM inputs ORDER BY id").fetchall() == expected
        assert connection.sql("SELECT id, reply(value) FROM inputs ORDER BY id").fetchall() == expected
        assert None not in seen
        assert sorted(seen) == sorted(set(text for text in texts if text is not None))
        result_type = str(connection.sql("SELECT reply(value) FROM inputs").types[0])
        assert result_type == (
            "VARCHAR" if response_format is str else str(duckdb_ext._pydantic_to_struct_type(response_format))
        )


@pytest.mark.parametrize("response_format", [str, NullableRecord, NestedRecord])
@pytest.mark.parametrize("texts", [[], [None, None], ["missing"]])
def test_duckdb_all_null_arrow_output_uses_declared_type(monkeypatch, response_format, texts):
    parse = AsyncMock(return_value=SimpleNamespace(output_parsed=None))
    client = Mock(spec=AsyncOpenAI)
    client.responses = Mock(parse=parse)
    resolve = CONTAINER.resolve
    monkeypatch.setattr(CONTAINER, "resolve", lambda kind: client if kind is AsyncOpenAI else resolve(kind))
    with duckdb.connect() as connection:
        registration = Mock(wraps=connection)
        duckdb_ext.responses_udf(registration, "reply", instructions="echo", response_format=response_format)
        callback = registration.create_function.call_args.args[1]
        declared_type = connection.sql("SELECT reply(NULL::VARCHAR) AS value LIMIT 0").to_arrow_table().schema[0].type
        output = callback(pa.array(texts, type=pa.string()))
        assert output.type == declared_type
        assert output.to_pylist() == [None] * len(texts)
        assert parse.call_count == int("missing" in texts)


@pytest.mark.parametrize("suffix", [".jpg", ".pdf"])
def test_duckdb_mounted_media_uses_verified_bytes_and_cleans_uploads(tmp_path, mounted_file_probe, monkeypatch, suffix):
    path = tmp_path / f"slip{suffix}"
    path.write_bytes(b"first")
    probe = mounted_file_probe(path)

    def hydrate():
        if probe.reads == 1:
            probe.ctime += 1

    probe.on_read = hydrate
    uploads = []

    def upload(*, file, purpose):
        assert file.name == path.name
        uploads.append(file.read())
        return SimpleNamespace(id="uploaded-slip")

    def respond(**kwargs):
        part = kwargs["input"][0]["content"][0]
        contents = base64.b64decode(part["image_url"].split(",", 1)[1]) if suffix == ".jpg" else uploads[-1]
        return SimpleNamespace(output_parsed=NullableRecord(label=contents.decode()))

    client = Mock(spec=AsyncOpenAI)
    client.files = SimpleNamespace(create=AsyncMock(side_effect=upload), delete=AsyncMock())
    client.responses = SimpleNamespace(parse=AsyncMock(side_effect=respond))
    resolve = CONTAINER.resolve
    monkeypatch.setattr(CONTAINER, "resolve", lambda kind: client if kind is AsyncOpenAI else resolve(kind))
    with duckdb.connect() as connection:
        duckdb_ext.responses_udf(
            connection, "read_slip", instructions="Extract.", response_format=NullableRecord, multimodal=True
        )
        query = "SELECT read_slip(uri) FROM (VALUES (?), (?), (NULL)) AS inputs(uri)"
        assert connection.execute(query, [str(path), str(path)]).fetchall() == [
            ({"label": "first"},),
            ({"label": "first"},),
            (None,),
        ]
    assert client.responses.parse.call_count == 1
    assert uploads == ([b"first"] if suffix == ".pdf" else [])
    assert client.files.delete.call_count == (1 if suffix == ".pdf" else 0)


@pytest.fixture
def numeric_response(monkeypatch):
    client = Mock(spec=AsyncOpenAI)
    resolve = CONTAINER.resolve
    monkeypatch.setattr(CONTAINER, "resolve", lambda kind: client if kind is AsyncOpenAI else resolve(kind))

    def configure(results):
        mock = AsyncMock(side_effect=lambda texts: [results[text] for text in texts])
        monkeypatch.setattr(AsyncBatchResponses, "parse", mock)
        return mock

    return configure


def test_duckdb_default_structured_types_match_lean(contract_cases, numeric_response):
    model = create_model("Row", signed_id=(int, ...), amount=(Decimal, ...), identifier=(UUID, ...))
    numeric_response({"missing": None})
    for case in contract_cases["DUCKDB-STRUCT-001"]:
        with duckdb.connect() as conn:
            duckdb_ext.responses_udf(conn, "reply", instructions="extract", response_format=model, model_name="test")
            result = conn.sql(
                "SELECT reply(body).signed_id AS signed_id, reply(body).amount AS amount, "
                "reply(body).identifier AS identifier FROM (VALUES ('missing'), (NULL)) AS inputs(body)"
            )
            assert dict(zip(result.columns, map(str, result.types), strict=True)) == case["types"]
            assert result.fetchall() == [(None, None, None), (None, None, None)]


@pytest.mark.parametrize("method_name", ["responses_udf", "parse_udf"])
@pytest.mark.parametrize(
    ("annotation", "values", "sql_type"),
    [
        (int, [-(2**63), 2**63 - 1], "BIGINT"),
        (Decimal, [Decimal("0.123456"), Decimal("99999999999999999999.999999999999999999")], "DECIMAL(38,18)"),
        pytest.param(
            Decimal,
            [Decimal("1.23000000000000000000000"), Decimal("12345678901234567890")],
            "DECIMAL(38,18)",
            id="mixed-decimal-scales",
        ),
        pytest.param(
            Decimal,
            [Decimal("1.23" + "0" * 50), Decimal("1.23" + "0" * 100)],
            "DECIMAL(38,18)",
            id="long-decimal-coefficients",
        ),
        pytest.param(Decimal, [Decimal("0E+100"), Decimal("0E-100")], "DECIMAL(38,18)", id="zero-exponents"),
        (UUID, [UUID(int=1), UUID(int=2)], "UUID"),
    ],
)
def test_duckdb_structured_udf_preserves_numeric_and_uuid_values(
    numeric_response, method_name, annotation, values, sql_type
):
    model = create_model("Row", value=(annotation, ...))
    parse = numeric_response({"first": model(value=values[0]), "second": model(value=values[1]), "missing": None})
    with duckdb.connect() as conn:
        getattr(duckdb_ext, method_name)(
            conn, "reply", instructions="extract", response_format=model, model_name="test"
        )
        conn.execute("CREATE TABLE inputs(pos INTEGER, body VARCHAR)")
        conn.executemany("INSERT INTO inputs VALUES (?, ?)", [(0, "first"), (1, None), (2, "second"), (3, "missing")])
        rows = conn.sql("SELECT reply(body).value AS result FROM inputs ORDER BY pos")
        assert str(rows.types[0]) == sql_type
        assert rows.fetchall() == [(values[0],), (None,), (values[1],), (None,)]
        parse.assert_awaited_once_with(["first", "second", "missing"])


@pytest.mark.parametrize("method_name", ["responses_udf", "parse_udf"])
def test_duckdb_constrained_decimal_nested_and_list_values(numeric_response, method_name):
    class Detail(BaseModel):
        amount: Decimal = Field(max_digits=12, decimal_places=4)
        identifier: UUID

    class Row(BaseModel):
        detail: Detail | None
        amounts: list[Annotated[Decimal, Field(max_digits=10, decimal_places=5)] | None]
        identifiers: list[UUID | None]

    expected = Row(
        detail=Detail(amount=Decimal("12.3456"), identifier=UUID(int=3)),
        amounts=[Decimal("0.00001"), None],
        identifiers=[UUID(int=4), None],
    )
    numeric_response(
        {"test": expected, "nested-null": Row(detail=None, amounts=[None], identifiers=[]), "missing": None}
    )
    with duckdb.connect() as conn:
        getattr(duckdb_ext, method_name)(conn, "reply", instructions="extract", response_format=Row, model_name="test")
        conn.register("inputs", pa.table({"position": [0, 1, 2, 3], "body": ["test", "nested-null", None, "missing"]}))
        for filter_sql, expected_rows in (
            (
                "",
                [
                    (expected.detail.amount, expected.detail.identifier, expected.amounts, expected.identifiers),
                    (None, None, [None], []),
                    (None, None, None, None),
                    (None, None, None, None),
                ],
            ),
            ("WHERE position >= 2", [(None, None, None, None)] * 2),
        ):
            result = conn.sql(
                f"SELECT reply(body).detail.amount, reply(body).detail.identifier, reply(body).amounts, "
                f"reply(body).identifiers FROM inputs {filter_sql} ORDER BY position"
            )
            assert [str(kind) for kind in result.types] == ["DECIMAL(12,4)", "UUID", "DECIMAL(10,5)[]", "UUID[]"]
            assert result.fetchall() == expected_rows


@pytest.mark.parametrize("method_name", ["responses_udf", "parse_udf"])
@pytest.mark.parametrize(
    ("annotation", "value", "expected_type"),
    [
        (int, 2**63, "BIGINT"),
        (int, -(2**63) - 1, "BIGINT"),
        (Decimal, Decimal("1e-19"), "DECIMAL(38,18)"),
        (Decimal, Decimal("1e20"), "DECIMAL(38,18)"),
        pytest.param(Decimal, Decimal("1.23000000000000000000001"), "DECIMAL(38,18)", id="nonzero-tail"),
        pytest.param(Decimal, Decimal("1.23" + "0" * 99 + "1"), "DECIMAL(38,18)", id="long-nonzero-tail"),
        pytest.param(
            Annotated[Decimal, Field(decimal_places=4)], Decimal("1e34"), "DECIMAL(38,4)", id="scale-only-overflow"
        ),
        pytest.param(
            Annotated[Decimal, Field(allow_inf_nan=True)], Decimal("Infinity"), "DECIMAL(38,18)", id="infinite"
        ),
    ],
)
def test_duckdb_structured_udf_rejects_unrepresentable_values(
    numeric_response, method_name, annotation, value, expected_type
):
    detail = create_model("Detail", values=(list[annotation | None], ...))
    model = create_model("Row", detail=(detail, ...))
    numeric_response({"test": model(detail=detail(values=[None, value]))})
    with duckdb.connect() as conn:
        getattr(duckdb_ext, method_name)(
            conn, "reply", instructions="extract", response_format=model, model_name="test"
        )
        with pytest.raises(duckdb.InvalidInputException) as error:
            conn.sql("SELECT reply('test')").fetchall()
        assert "Field detail.values[1]" in str(error.value) and expected_type in str(error.value)
