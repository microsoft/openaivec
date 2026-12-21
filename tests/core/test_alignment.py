"""Real SDK request splitting, wire IDs, and cache publication (#286)."""

import json

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from pydantic import ValidationError

from openaivec import (
    AsyncBatchEmbeddings,
    AsyncBatchResponses,
    BatchEmbeddings,
    BatchResponses,
    EmbeddingLimits,
    ResponseLimits,
)


def _message(rows):
    text = json.dumps({"assistant_messages": [{"id": i, "body": body} for i, body in (rows or [])]})
    output = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 0,
            "model": "test-model",
            "output": [] if rows is None else [output],
        },
    )


async def _compare(case, asynchronous, embeddings):
    calls = []

    def handler(request):
        payload = json.loads(request.content)["input"]
        if embeddings:
            keys = payload
        else:
            messages = json.loads(payload)["user_messages"]
            keys = [message["body"] for message in messages]
            assert [message["id"] for message in messages] == ([2, 3] if len(calls) % 2 else [0, 1])
        calls.append(keys)
        start = 2 if len(calls) % 2 == 0 else 0
        rows = case["reply"] if len(calls) == 4 else [(start + index, str(ord(keys[index]) - 96)) for index in [1, 0]]
        if embeddings:
            # Embedding indices restart at zero for each provider request.
            data = [{"index": i - start, "embedding": [float(value)]} for i, value in rows]
            return httpx.Response(200, json={"data": data})
        return _message(rows)

    transport = httpx.MockTransport(handler)
    options = {"batch_size": 4}
    if asynchronous:
        options["max_concurrency"] = 1  # deterministically complete the first cache chunk
        client = AsyncOpenAI(api_key="test", max_retries=0, http_client=httpx.AsyncClient(transport=transport))
    else:
        client = OpenAI(api_key="test", max_retries=0, http_client=httpx.Client(transport=transport))
    if embeddings:
        cls = AsyncBatchEmbeddings if asynchronous else BatchEmbeddings
        wrapper = cls.of(client, "test-model", limits=EmbeddingLimits(max_inputs=2), **options)
        method = wrapper.create
    else:
        cls = AsyncBatchResponses if asynchronous else BatchResponses
        wrapper = cls.of(
            client, "test-model", "echo", limits=ResponseLimits(max_inputs=2), max_validation_retries=0, **options
        )
        method = wrapper.parse

    async def invoke(keys):
        values = method(keys)
        if asynchronous:
            values = await values
        return [str(int(v[0])) for v in values] if embeddings else values

    try:
        if case["ok"]:
            assert await invoke(case["inputs"]) == case["output"]
        else:
            with pytest.raises(ValueError if embeddings else ValidationError, match="indices" if embeddings else "IDs"):
                await invoke(case["inputs"])
        assert len(wrapper.cache.cache) == len(case["cached"])
        # A warm lookup also distinguishes a hit containing None from a cache miss.
        assert await invoke([k for k, _ in case["cached"]]) == [v for _, v in case["cached"]]
        assert calls == [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]]
        assert not wrapper.cache._inflight
    finally:
        if asynchronous:
            await client.close()
        else:
            client.close()


async def test_alignment_against_lean(contract_cases):
    for case in contract_cases["ALIGN"]:
        for asynchronous in [False, True]:
            await _compare(case, asynchronous, False)
            if case["reply"] is not None:
                await _compare(case, asynchronous, True)
