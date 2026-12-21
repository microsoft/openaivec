"""Compare one planned Responses request with the Lean retry state machine."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI, BadRequestError, OpenAI, RateLimitError
from pydantic import ValidationError

from openaivec import AsyncBatchResponses, BatchResponses, RetryPolicy, _responses, _retry


def _response(valid):
    payload = {"assistant_messages": [{"id": 0 if valid else 9, "body": "ok"}]}
    message = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
    }
    return httpx.Response(200, json={"id": "resp_test", "object": "response", "output": [message]})


async def _replay(case, asynchronous, patch):
    now = 0
    starts, waits, timeouts = [], [], []

    def sleep(delay):
        nonlocal now
        waits.append(delay)
        now += delay

    async def asleep(delay):
        sleep(delay)

    def handler(request):
        nonlocal now
        event = case["events"][len(starts)]
        starts.append(now)
        timeouts.append(request.extensions["timeout"]["read"])
        now += event["duration"]
        match event["reply"]:
            case "cancel":
                raise asyncio.CancelledError
            case "terminal":
                return httpx.Response(400, json={"error": {"message": "invalid request"}})
            case "retry":
                after = event["retryAfter"]
                headers = {} if after is None else {"retry-after": str(after)}
                return httpx.Response(429, headers=headers, json={"error": {"message": "retry"}})
            case "success" | "invalid":
                return _response(event["reply"] == "success")
            case other:
                raise AssertionError(other)

    patch.setattr(_retry, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    patch.setattr(_retry, "asyncio", SimpleNamespace(sleep=asleep, wait_for=asyncio.wait_for))
    patch.setattr(_retry, "random", SimpleNamespace(uniform=lambda low, high: high))
    patch.setattr(_responses.tiktoken, "encoding_for_model", lambda _: SimpleNamespace(encode_ordinary=list))
    transport = httpx.MockTransport(handler)
    if asynchronous:
        client = AsyncOpenAI(api_key="test", timeout=None, http_client=httpx.AsyncClient(transport=transport))
        wrapper_type = AsyncBatchResponses
    else:
        client = OpenAI(api_key="test", timeout=None, http_client=httpx.Client(transport=transport))
        wrapper_type = BatchResponses

    policy = RetryPolicy(
        max_attempts=case["attempts"],
        initial_delay=case["initialDelay"],
        max_delay=case["maxDelay"],
        max_elapsed=case["deadline"],
    )
    wrapper = wrapper_type.of(
        client, "test-model", "echo", batch_size=0, retry_policy=policy, max_validation_retries=case["corrections"]
    )
    wrapper.cache.show_progress = False
    try:
        parsed = wrapper.parse(["input"])
        assert (await parsed if asynchronous else parsed) == ["ok"]
        result = "success"
    except asyncio.CancelledError:
        result = "cancel"
    except BadRequestError:
        result = "terminal"
    except RateLimitError:
        result = "transport"
    except ValidationError:
        result = "invalid"
    except TimeoutError:
        result = "timeout"
    finally:
        if asynchronous:
            await client.close()
        else:
            client.close()
    assert not wrapper.cache._inflight
    return {"starts": starts, "timeouts": timeouts, "waits": waits, "result": result}


@pytest.mark.asyncio
async def test_retry_budget_against_lean(monkeypatch, contract_cases):
    for case in contract_cases["RETRY"]:
        for asynchronous in [True, False]:
            if not asynchronous and any(event["reply"] == "cancel" for event in case["events"]):
                continue
            with monkeypatch.context() as patch:
                actual = await _replay(case, asynchronous, patch)
            assert actual == case["expected"], (case["id"], asynchronous)
