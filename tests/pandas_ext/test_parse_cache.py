import asyncio
import json
from threading import Event
from types import SimpleNamespace

import pandas as pd
import pytest
from openai import AsyncOpenAI, OpenAI
from pydantic import create_model

from openaivec import pandas_ext
from openaivec._cache import AsyncBatchCache, BatchCache, DuckDBCacheBackend
from openaivec._model import ResponsesModelName
from openaivec._provider import CONTAINER
from openaivec._schema import SchemaInferenceOutput
from openaivec._schema.spec import FieldSpec, ObjectSpec


def _schema(field, prompt):
    return SchemaInferenceOutput(
        instructions="infer",
        examples_summary="text",
        examples_instructions_alignment="extract",
        object_spec=ObjectSpec(name="Review", fields=[FieldSpec(name=field, type="string", description="Text")]),
        inference_prompt=prompt,
    )


def _install_parse(monkeypatch, provider, schemas):
    def infer(self, instructions, **kwargs):
        return schemas[instructions]

    async def infer_async(self, instructions, **kwargs):
        return infer(self, instructions, **kwargs)

    async def parse_async(**kwargs):
        return await asyncio.to_thread(provider, **kwargs)

    configured = {
        OpenAI: SimpleNamespace(responses=SimpleNamespace(parse=provider)),
        AsyncOpenAI: SimpleNamespace(responses=SimpleNamespace(parse=parse_async)),
        ResponsesModelName: ResponsesModelName("gpt-4.1-mini"),
    }
    monkeypatch.setattr(pandas_ext.OpenAIVecSeriesAccessor, "infer_schema", infer)
    monkeypatch.setattr(pandas_ext.AsyncOpenAIVecSeriesAccessor, "infer_schema", infer_async)
    monkeypatch.setattr(CONTAINER, "resolve", configured.__getitem__)


def _reply(text_format, rows, prefix):
    if [row["body"] for row in rows] == ["none"]:
        return SimpleNamespace(output_parsed=None)
    body_type = text_format.model_fields["assistant_messages"].annotation.__args__[0].model_fields["body"].annotation
    field = next(iter(body_type.model_fields))
    return SimpleNamespace(
        output_parsed=text_format.model_validate(
            {"assistant_messages": [{"id": row["id"], "body": {field: prefix + row["body"]}} for row in reversed(rows)]}
        )
    )


async def _parse(asynchronous, series, instructions, cache, model=None):
    if asynchronous:
        return await series.aio.parse_with_cache(instructions, cache, response_format=model)
    return await asyncio.to_thread(series.ai.parse_with_cache, instructions, cache, response_format=model)


async def _run_parse_trace(monkeypatch, steps, asynchronous, inferred):
    work = []
    schemas = {}
    models = {}
    for step in steps:
        field, prompt = step["scope"]["schema"], step["scope"]["instructions"]
        schemas[field, prompt] = _schema(field, prompt)
        if field not in models:
            models[field] = create_model("Review", **{field: (str, ...)})

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        work.extend(row["body"] for row in rows)
        return _reply(kwargs["text_format"], rows, next(p for p in prompts if f">{p}<" in kwargs["instructions"]) + ":")

    prompts = {step["scope"]["instructions"] for step in steps}
    by_name = {f"{field}-{prompt}": value for (field, prompt), value in schemas.items()}
    _install_parse(monkeypatch, provider, by_name)
    cache = AsyncBatchCache(batch_size=1, max_concurrency=1) if asynchronous else BatchCache(batch_size=1)
    for step in steps:
        field, prompt = step["scope"]["schema"], step["scope"]["instructions"]
        series = pd.Series(step["inputs"], index=[4, 4, 7, 4][: len(step["inputs"])], name="reviews")
        instructions = f"{field}-{prompt}" if inferred else prompt
        work.clear()
        result = await _parse(asynchronous, series, instructions, cache, None if inferred else models[field])
        assert work == step["work"]
        assert result.index.equals(series.index) and result.name == series.name
        assert [x.model_dump() if x is not None else None for x in result] == [
            {field: value} if value is not None else None for value in step["results"]
        ]
        used_types = {type(x) for x in result if x is not None}
        assert len(used_types) == 1
        if not inferred:
            assert used_types == {models[field]}


async def test_parse_cache_against_lean(monkeypatch, contract_cases):
    for case in contract_cases["PARSE"]:
        for asynchronous in (False, True):
            for inferred in (False, True):
                await _run_parse_trace(monkeypatch, case["steps"], asynchronous, inferred)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("inferred", [False, True])
def test_parse_cache_dedup_and_isolation(monkeypatch, asynchronous, inferred):
    async def trace():
        await _run_parse_trace(
            monkeypatch,
            [
                dict(
                    scope=dict(schema="summary", instructions="a"),
                    inputs=["b", "none", "b"],
                    work=["b", "none"],
                    results=["a:b", None, "a:b"],
                ),
                dict(
                    scope=dict(schema="summary", instructions="a"),
                    inputs=["b", "none", "a"],
                    work=["a"],
                    results=["a:b", None, "a:a"],
                ),
                dict(
                    scope=dict(schema="summary", instructions="b"),
                    inputs=["none", "b"],
                    work=["none", "b"],
                    results=[None, "b:b"],
                ),
                dict(
                    scope=dict(schema="abstract", instructions="b"),
                    inputs=["b", "none"],
                    work=["b", "none"],
                    results=["b:b", None],
                ),
            ],
            asynchronous,
            inferred,
        )

    asyncio.run(trace())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("changed", ["schema", "instructions"])
async def test_parse_scope_does_not_wait_on_a_different_inflight_scope(monkeypatch, asynchronous, inferred, changed):
    entered, finish = Event(), Event()
    second_field = "abstract" if changed == "schema" else "summary"
    second_prompt = "first prompt" if changed == "schema" else "later prompt"
    schemas = {"first": _schema("summary", "first prompt"), "second": _schema(second_field, second_prompt)}

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        schema = json.dumps(kwargs["text_format"].model_json_schema())
        first = '"summary"' in schema if changed == "schema" else "first prompt" in kwargs["instructions"]
        if first:
            entered.set()
            assert finish.wait(10)
        return _reply(kwargs["text_format"], rows, "old-" if first else "new-")

    _install_parse(monkeypatch, provider, schemas)
    cache = AsyncBatchCache(batch_size=0, max_concurrency=2) if asynchronous else BatchCache(batch_size=0)
    series = pd.Series(["overlap", "overlap"], index=[7, 7])
    model_a = model_b = None
    if not inferred:
        model_a = create_model("Review", summary=(str, ...))
        model_b = create_model("Review", abstract=(str, ...)) if changed == "schema" else model_a
    first = asyncio.create_task(_parse(asynchronous, series, "first" if inferred else "first prompt", cache, model_a))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        second = await asyncio.wait_for(
            _parse(asynchronous, series, "second" if inferred else second_prompt, cache, model_b), timeout=5
        )
    finally:
        finish.set()
        earlier = await first
    assert [item.model_dump() for item in earlier] == [{"summary": "old-overlap"}] * 2
    assert [item.model_dump() for item in second] == [{second_field: "new-overlap"}] * 2
    assert earlier.index.equals(second.index) and earlier.index.equals(series.index)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_inferred_parse_reuses_persistent_entries(monkeypatch, tmp_path, asynchronous):
    schemas = {"first": _schema("summary", "same prompt"), "second": _schema("abstract", "same prompt")}
    paid = []

    def provider(**kwargs):
        paid.append(1)
        return _reply(kwargs["text_format"], json.loads(kwargs["input"])["user_messages"], "")

    _install_parse(monkeypatch, provider, schemas)
    database = str(tmp_path / "parse.duckdb")
    series = pd.Series(["b", "b"], index=[5, 5])
    for _ in range(2):
        backend = DuckDBCacheBackend.of(database)
        try:
            cache = (
                AsyncBatchCache(batch_size=0, cache=backend)
                if asynchronous
                else BatchCache(batch_size=0, cache=backend)
            )
            for key, field in (("first", "summary"), ("second", "abstract")):
                result = await _parse(asynchronous, series, key, cache)
                assert [item.model_dump() for item in result] == [{field: "b"}] * 2
                assert type(result.iloc[0]) is type(result.iloc[1])
            assert len(backend) == 2
        finally:
            backend.close()
    assert len(paid) == 2


def test_nonimportable_explicit_duckdb_format_fails_before_extraction(monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("A non-persistable explicit response format reached the provider")

    _install_parse(monkeypatch, unexpected, {})
    backend = DuckDBCacheBackend.of()
    try:
        with pytest.raises(TypeError, match="picklable"):
            pd.Series(["input"]).ai.parse_with_cache(
                "extract", BatchCache(cache=backend), response_format=create_model("Local", value=(str, ...))
            )
    finally:
        backend.close()
