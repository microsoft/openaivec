"""Compare local integration behavior with cases evaluated by Lean."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import duckdb
import pandas as pd
import pytest
import tiktoken
from openai import AsyncOpenAI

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


def test_text_chunking_matches_lean_token_limit(lean_cases):
    case = lean_cases["chunks"]
    chunker = TextChunker(tiktoken.get_encoding("o200k_base"))
    assert chunker.split(case["input"], max_tokens=case["max_tokens"], sep=[" "]) == case["expected"]
