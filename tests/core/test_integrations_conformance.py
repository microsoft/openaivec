"""Compare local integration behavior with cases evaluated by Lean."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import duckdb
import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import tiktoken
from openai import AsyncOpenAI, OpenAI

from openaivec import _embeddings as embeddings_core
from openaivec import duckdb_ext, pandas_ext
from openaivec._provider import CONTAINER
from openaivec._util import TextChunker
from openaivec.task.table import FillNaResponse


@pytest.fixture
def lean_cases():
    path = os.getenv("OPENAIVEC_INTEGRATIONS_CONFORMANCE")
    if not path:
        pytest.skip("Generate the Lean integrations fixture with formal/Verify.lean")
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_pandas_fillna_matches_lean_positions(monkeypatch, lean_cases, asynchronous):
    case = lean_cases["pandas"]
    rows = pd.DataFrame({"value": case["values"]}, index=case["index"])
    predictions = [FillNaResponse(output=value) if value is not None else None for value in case["predictions"]]

    def task(self, **kwargs):
        return predictions

    async def async_task(self, **kwargs):
        return predictions

    monkeypatch.setattr(pandas_ext.OpenAIVecDataFrameAccessor, "task", task)
    monkeypatch.setattr(pandas_ext.AsyncOpenAIVecDataFrameAccessor, "task", async_task)
    result = await rows.aio.fillna("value") if asynchronous else rows.ai.fillna("value")
    assert result.index.tolist() == case["index"]
    assert [None if pd.isna(value) else value for value in result["value"]] == case["expected"]


def test_duckdb_response_matches_lean_null_layout(monkeypatch, lean_cases):
    case = lean_cases["duckdb"]
    requested = []

    def respond(**kwargs):
        messages = json.loads(kwargs["input"])["user_messages"]
        assert len(messages) == 1
        message = messages[0]
        requested.append(message["body"])
        if message["body"] == "missing":
            return SimpleNamespace(output_parsed=None)
        return SimpleNamespace(
            output_parsed=kwargs["text_format"].model_validate(
                {"assistant_messages": [{"id": message["id"], "body": f"{message['body']} result"}]}
            )
        )

    client = Mock(spec=AsyncOpenAI)
    client.responses = Mock(parse=AsyncMock(side_effect=respond))
    resolve = CONTAINER.resolve
    monkeypatch.setattr(CONTAINER, "resolve", lambda kind: client if kind is AsyncOpenAI else resolve(kind))
    with duckdb.connect() as connection:
        duckdb_ext.responses_udf(connection, "reply", instructions="echo", batch_size=1)
        connection.execute("CREATE TABLE inputs(pos INTEGER, value VARCHAR)")
        connection.executemany("INSERT INTO inputs VALUES (?, ?)", list(enumerate(case["inputs"])))
        assert [row[0] for row in connection.sql("SELECT reply(value) FROM inputs ORDER BY pos").fetchall()] == (
            case["expected"]
        )
    assert sorted(requested) == sorted({value for value in case["inputs"] if value is not None})


@asynccontextmanager
async def _mock_embedding_api(monkeypatch, vectors):
    sent = []

    def reply(request):
        body = json.loads(request.content)
        texts = body["input"]
        sent.append(texts)
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": vectors[text]} for i, text in reversed(list(enumerate(texts)))]},
        )

    transport = httpx.MockTransport(reply)
    options = {"api_key": "test", "base_url": "https://embeddings.test/v1/", "max_retries": 0}
    with OpenAI(http_client=httpx.Client(transport=transport), **options) as sync_client:
        async with AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **options) as async_client:
            resolve = CONTAINER.resolve
            clients = {OpenAI: sync_client, AsyncOpenAI: async_client}
            with monkeypatch.context() as patch:
                patch.setattr(CONTAINER, "resolve", lambda kind: clients[kind] if kind in clients else resolve(kind))
                patch.setattr(tiktoken, "encoding_for_model", lambda _: SimpleNamespace(encode_ordinary=list))
                yield sent


def _check_duckdb_column(texts, expected):
    inputs = pa.table({"position": range(len(texts)), "text": pa.array(texts, type=pa.string())})
    with duckdb.connect() as connection:
        connection.register("inputs", inputs)
        duckdb_ext.embeddings_udf(connection, "embed", batch_size=1, max_concurrency=1)
        relation = connection.sql("SELECT position, embed(text) AS vector FROM inputs ORDER BY position")
        assert str(relation.types[1]) == "FLOAT[]"
        result = relation.to_arrow_table()
    assert result["position"].to_pylist() == list(range(len(texts)))
    assert result["vector"].type == pa.list_(pa.float32())
    assert result["vector"].to_pylist() == expected


async def _check_embedding_columns(route, monkeypatch, texts, vectors, expected, batches):
    async with _mock_embedding_api(monkeypatch, vectors) as sent:
        if route == "duckdb":
            await asyncio.to_thread(_check_duckdb_column, texts, expected)
            assert sent == batches
            return

        pl = pytest.importorskip("polars")
        import_module("openaivec.polars_ext")
        source = pl.DataFrame({"position": range(len(texts)), "text": pl.Series(texts, dtype=pl.String)})
        options = {"output": "vector", "batch_size": 1, "show_progress": False}
        for result in (
            lambda: source.ai.embeddings("text", **options),
            lambda: source.lazy().ai.collect_embeddings("text", **options),
            lambda: source.aio.embeddings("text", max_concurrency=1, **options),
            lambda: source.lazy().aio.collect_embeddings("text", max_concurrency=1, **options),
        ):
            frame = result()
            if asyncio.iscoroutine(frame):
                frame = await frame
            assert frame.drop("vector").equals(source)
            assert frame["vector"].dtype == pl.List(pl.Float32)
            assert frame["vector"].to_list() == expected
            assert sent == batches
            sent.clear()


@dataclass(init=False, repr=False, eq=False)
class _UnboxableVector(np.ndarray):
    def tolist(self):
        pytest.fail("Embedding materialization boxed a float32 vector", pytrace=False)


@pytest.mark.parametrize("route", ["polars", "duckdb"])
async def test_embedding_materialization_does_not_box_vectors(monkeypatch, route):
    as_float32_rows = embeddings_core._as_float32_rows

    def guarded_rows(raw):
        return [row.view(_UnboxableVector) for row in as_float32_rows(raw)]

    monkeypatch.setattr(embeddings_core, "_as_float32_rows", guarded_rows)
    await _check_embedding_columns(
        route,
        monkeypatch,
        [None, "wide", "empty", "short", "wide", None],
        {"wide": [2, -3], "empty": [], "short": [1]},
        [None, [2, -3], [], [1], [2, -3], None],
        [["wide"], ["empty"], ["short"]],
    )


async def test_embedding_columns_match_lean(contract_cases, monkeypatch):
    for case in contract_cases["EMBED-COLUMN-001"]:
        for route in ("polars", "duckdb"):
            await _check_embedding_columns(
                route, monkeypatch, case["inputs"], case["vectors"], case["expected"], case["batches"]
            )


def test_text_chunking_matches_lean_token_limit(lean_cases):
    case = lean_cases["chunks"]
    chunker = TextChunker(tiktoken.get_encoding("o200k_base"))
    assert chunker.split(case["input"], max_tokens=case["max_tokens"], sep=[" "]) == case["expected"]
