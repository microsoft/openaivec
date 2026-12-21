"""Check the payload after the real SDK merges request options (#286)."""

import json
from contextlib import asynccontextmanager

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from openaivec import (
    AsyncBatchEmbeddings,
    AsyncBatchResponses,
    AsyncSchemaInferer,
    BatchEmbeddings,
    BatchResponses,
    EmbeddingLimits,
    ResponseLimits,
    SchemaInferenceInput,
    SchemaInferer,
)


@asynccontextmanager
async def _transport(asynchronous, *, on_request=None):
    requests = []

    def send(request):
        body = json.loads(request.content)
        requests.append(body)
        if on_request is not None:
            on_request()
        if request.url.path.endswith("/embeddings"):
            rows = [{"index": i, "embedding": [float(len(text))]} for i, text in enumerate(body["input"])]
            return httpx.Response(200, json={"data": rows})
        return httpx.Response(
            200, json={"id": "resp_test", "object": "response", "model": "fixture", "created_at": 0, "output": []}
        )

    transport = httpx.MockTransport(send)
    options = {"api_key": "test", "max_retries": 0, "base_url": "https://example.invalid/v1/"}
    if asynchronous:
        async with AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **options) as client:
            yield client, requests
    else:
        with OpenAI(http_client=httpx.Client(transport=transport), **options) as client:
            yield client, requests


def _wrapper(client, endpoint, options):
    asynchronous = isinstance(client, AsyncOpenAI)
    if endpoint == "embeddings":
        cls = AsyncBatchEmbeddings if asynchronous else BatchEmbeddings
        return cls(client, "fixture", limits=EmbeddingLimits(max_inputs=1, max_input_tokens=2), api_kwargs=options)
    cls = AsyncBatchResponses if asynchronous else BatchResponses
    return cls(client, "fixture", "echo", limits=ResponseLimits(max_inputs=1), api_kwargs=options)


async def _invoke(wrapper, inputs):
    method = wrapper.create if isinstance(wrapper, (BatchEmbeddings, AsyncBatchEmbeddings)) else wrapper.parse
    result = method(inputs)
    return await result if isinstance(wrapper.client, AsyncOpenAI) else result


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_extra_body_cannot_replace_planned_embedding(asynchronous):
    async with _transport(asynchronous) as (client, requests):
        cls = AsyncBatchEmbeddings if asynchronous else BatchEmbeddings
        wrapper = cls.of(
            client,
            "fixture",
            limits=EmbeddingLimits(max_input_tokens=2, max_request_tokens=3),
            extra_body={"input": ["long input"]},
        )
        with pytest.raises(ValueError, match="extra_body.input"):
            await _invoke(wrapper, ["a"])
        assert not requests
        assert not wrapper.cache.cache and not wrapper.cache._inflight


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("endpoint", ["embeddings", "responses"])
async def test_each_call_checks_options_and_snapshots_them_across_splits(endpoint, asynchronous):
    extra = {"provider_option": "yes"}
    options = {"extra_body": extra}
    if endpoint == "responses":
        options.update(text={"verbosity": "low"}, max_output_tokens=64)

    def mutate():
        extra["input"] = ["different"]
        if endpoint == "responses":
            options["max_output_tokens"] = 999999
            options["text"]["format"] = {"type": "text"}

    async with _transport(asynchronous, on_request=mutate) as (client, requests):
        wrapper = _wrapper(client, endpoint, options)
        await _invoke(wrapper, ["a", "b"])
        assert len(requests) == 2
        for request, value in zip(requests, ["a", "b"]):
            assert request["provider_option"] == "yes"
            if endpoint == "embeddings":
                assert request["input"] == [value]
            else:
                assert json.loads(request["input"])["user_messages"][0]["body"] == value
                assert request["max_output_tokens"] == 64
                assert request["text"]["format"]["type"] == "json_schema"
                assert request["text"]["verbosity"] == "low"
        with pytest.raises(ValueError):
            await _invoke(wrapper, ["a"])  # Even a cache hit must check new options.
        assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"model": "override"},
        {"input": "override"},
        {"instructions": "override"},
        {"text_format": None},
        {"text": {"format": {"type": "text"}}},
        {"extra_body": {"text": {"verbosity": "high"}}},
    ],
)
async def test_response_conflicts_fail_before_upload_or_inference(asynchronous, options, tmp_path):
    file = tmp_path / "example.pdf"
    file.write_bytes(b"fixture")
    async with _transport(asynchronous) as (client, requests):
        cls = AsyncBatchResponses if asynchronous else BatchResponses
        wrapper = cls(client, "fixture", "echo", multimodal=True, api_kwargs=options)
        with pytest.raises(ValueError, match="protected"):
            await _invoke(wrapper, [str(file)])
        inferer = (AsyncSchemaInferer if asynchronous else SchemaInferer)(client, "fixture")
        data = SchemaInferenceInput(examples=["one"], instructions="echo")
        with pytest.raises(ValueError, match="protected"):
            result = inferer.infer_schema(data, max_retries=1, **options)
            if asynchronous:
                await result
        assert not requests


@pytest.mark.asyncio
async def test_payload_against_lean(contract_cases):
    for case in contract_cases["PLAN"]:
        for asynchronous in (False, True):
            async with _transport(asynchronous) as (client, requests):
                key = case["key"]
                wrapper = _wrapper(client, case["endpoint"], {"extra_body": {key: "extension"}})
                if not case["accepted"]:
                    with pytest.raises(ValueError, match=f"extra_body.{key}"):
                        await _invoke(wrapper, ["a"])
                    assert not requests and not wrapper.cache.cache, case["id"]
                    continue
                await _invoke(wrapper, ["a"])
                [payload] = requests
                assert payload[key] == case["value"], case["id"]
                assert payload["model"] == "fixture", case["id"]
                if case["endpoint"] == "embeddings":
                    assert payload["input"] == ["a"], case["id"]
                else:
                    assert json.loads(payload["input"])["user_messages"] == [{"id": 0, "body": "a"}], case["id"]
                    assert "echo" in payload["instructions"], case["id"]
                    assert payload["text"]["format"]["type"] == "json_schema", case["id"]
