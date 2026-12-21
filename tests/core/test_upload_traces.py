"""Temporary Files API ownership and request-size recovery at the public wrapper."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from openai import APIStatusError, BadRequestError
from pydantic import BaseModel, ValidationError

from openaivec import AsyncBatchResponses, BatchResponses


class _Answer(BaseModel):
    value: str


def _size_error(stage, status=413):
    request = httpx.Request("DELETE" if stage == "delete" else "POST", "https://example.invalid")
    response = httpx.Response(status, request=request)
    error = APIStatusError if status == 413 else BadRequestError
    return error(stage, response=response, body={"code": "request_too_large"})


def _wrapper(client, async_mode, **kwargs):
    if async_mode:
        return AsyncBatchResponses.of(
            client, "gpt-4.1-mini", "Echo", batch_size=2, max_concurrency=1, multimodal=True, **kwargs
        )
    return BatchResponses.of(client, "gpt-4.1-mini", "Echo", batch_size=2, multimodal=True, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("status", [400, 413])
@pytest.mark.parametrize("stage", ["upload", "delete"])
async def test_file_errors_never_split(tmp_path, async_mode, status, stage):
    paths = [tmp_path / "one.pdf", tmp_path / "two.pdf"]
    for path in paths:
        path.write_bytes(b"fixture")
    error = _size_error(stage, status)
    uploads, predictions, deletes = [], [], []

    def upload(*, file, purpose):
        uploads.append(file.name)
        if stage == "upload" and len(uploads) == 1:
            raise error
        return SimpleNamespace(id=file.name)

    def predict(**kwargs):
        predictions.append(kwargs["input"][0]["content"][0]["file_id"])
        return SimpleNamespace(output_text="ok")

    def delete(file_id):
        deletes.append(file_id)
        if stage == "delete" and len(deletes) == 1:
            raise error

    mock = AsyncMock if async_mode else Mock
    client = SimpleNamespace(
        files=SimpleNamespace(create=mock(side_effect=upload), delete=mock(side_effect=delete)),
        responses=SimpleNamespace(create=mock(side_effect=predict)),
    )
    wrapper = _wrapper(client, async_mode)
    with pytest.raises(APIStatusError) as caught:
        result = wrapper.parse([str(path) for path in paths])
        if async_mode:
            await result
    assert caught.value is error
    assert not wrapper.cache._inflight and len(wrapper.cache.cache) == 0
    assert len(uploads) == len(set(uploads))
    assert len(predictions) == len(set(predictions))
    assert deletes == (uploads if stage == "delete" else uploads[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
async def test_prediction_size_still_splits(async_mode):
    batches = []

    def parse(**kwargs):
        messages = json.loads(kwargs["input"])["user_messages"]
        batches.append([m["body"] for m in messages])
        if len(messages) > 1:
            raise _size_error("prediction")
        return SimpleNamespace(output_parsed=SimpleNamespace(assistant_messages=[SimpleNamespace(**messages[0])]))

    mock = AsyncMock if async_mode else Mock
    wrapper = _wrapper(SimpleNamespace(responses=SimpleNamespace(parse=mock(side_effect=parse))), async_mode)
    result = wrapper.parse(["a", "b", "a"])
    assert (await result if async_mode else result) == ["a", "b", "a"]
    assert batches == [["a", "b"], ["a"], ["b"]]


async def _trace(path, case, async_mode):
    events = []
    started = asyncio.Event()

    def upload(**kwargs):
        if case["issued"] is None:
            raise _size_error("upload")
        return SimpleNamespace(id=case["issued"])

    def delete(file_id):
        events.append(["delete", file_id])
        if case["deleteFailed"]:
            raise _size_error("delete")

    def predict(**kwargs):
        events.append(["predict", kwargs["input"][0]["content"][0]["file_id"]])
        mode = case["prediction"]
        if mode == "prediction":
            raise _size_error("prediction")
        if mode == "validation" or (mode == "corrected" and len(events) == 1):
            _Answer.model_validate({})
        return SimpleNamespace(output_parsed=_Answer(value="ok"))

    async def pending(**kwargs):
        predict(**kwargs)
        started.set()
        await asyncio.Future()

    cancel = case["prediction"] == "cancel"
    mock = AsyncMock if async_mode else Mock
    client = SimpleNamespace(
        files=SimpleNamespace(create=mock(side_effect=upload), delete=mock(side_effect=delete)),
        responses=SimpleNamespace(parse=pending if cancel else mock(side_effect=predict)),
    )
    wrapper = _wrapper(client, async_mode, response_format=_Answer, max_validation_retries=1)
    outcome = "success"
    try:
        result = wrapper.parse([str(path)])
        if cancel:
            task = asyncio.create_task(result)
            try:
                await asyncio.wait_for(started.wait(), 3)
            finally:
                task.cancel()
                await asyncio.wait_for(task, 3)
        elif async_mode:
            await result
    except APIStatusError as error:
        outcome = error.message
    except ValidationError:
        outcome = "validation"
    except asyncio.CancelledError:
        outcome = "cancel"
    assert client.files.create.call_count == 1
    assert not wrapper.cache._inflight
    assert len(wrapper.cache.cache) == int(outcome == "success")
    return events, outcome


@pytest.mark.asyncio
async def test_uploads_against_lean(tmp_path, contract_cases):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"fixture")
    for case in contract_cases["UPLOADS"]:
        for async_mode in [True] if case["prediction"] == "cancel" else [False, True]:
            result = await _trace(path, case, async_mode)
            assert result == (case["events"], case["outcome"]), (case["id"], async_mode)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_chunk", [True, False])
async def test_peer_cannot_hide_delete_failure(tmp_path, same_chunk):
    path = tmp_path / "pending.pdf"
    path.write_bytes(b"fixture")
    started = asyncio.Event()
    cleanup_error = _size_error("delete")
    prediction_error = RuntimeError("peer failed")

    async def predict(**kwargs):
        if kwargs["input"][0]["content"][0]["type"] == "input_file":
            started.set()
            await asyncio.Future()
        await started.wait()
        raise prediction_error

    files = SimpleNamespace(
        create=AsyncMock(return_value=SimpleNamespace(id="file")), delete=AsyncMock(side_effect=cleanup_error)
    )
    client = SimpleNamespace(files=files, responses=SimpleNamespace(create=predict))
    wrapper = AsyncBatchResponses.of(
        client, "gpt-4.1-mini", "Echo", batch_size=2 if same_chunk else 1, max_concurrency=2, multimodal=True
    )
    with pytest.raises(ExceptionGroup) as caught:
        await asyncio.wait_for(wrapper.parse([str(path), "https://example.invalid/failing.jpg"]), 3)
    assert set(caught.value.exceptions) == {prediction_error, cleanup_error}
    files.delete.assert_awaited_once_with("file")
    assert not wrapper.cache._inflight
