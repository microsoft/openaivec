"""Compare file identity at cache lookup, dispatch and reuse against the Lean model."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from openaivec import AsyncBatchResponses, BatchResponses


async def _run_trace(tmp_path, async_mode, name, initial, observed, final, remote=False):
    path = None if remote else tmp_path / name
    value = str(path) if path is not None else name
    uploads = {}
    calls = []

    def change(version):
        if path is None:
            return
        if version is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(version, encoding="utf-8")

    def text(**kwargs):
        [message] = json.loads(kwargs["input"])["user_messages"]
        body = message["body"]
        if body == "hold":
            # Keys are selected, but the second chunk is still queued.
            change(observed)
        else:
            calls.append(body)
            body = "literal" if body == value else body.splitlines()[-1]
        row = SimpleNamespace(id=message["id"], body=body)
        return SimpleNamespace(output_parsed=SimpleNamespace(assistant_messages=[row]))

    def upload(*, file, purpose):
        file_id = f"doc-{len(uploads)}"
        uploads[file_id] = file.read().decode()
        return SimpleNamespace(id=file_id)

    def media(**kwargs):
        [part] = kwargs["input"][0]["content"]
        calls.append(part)
        body = uploads[part["file_id"]] if "file_id" in part else part.get("file_url", part.get("image_url"))
        return SimpleNamespace(output_text=body)

    mock = AsyncMock if async_mode else Mock
    client = SimpleNamespace(
        responses=SimpleNamespace(parse=mock(side_effect=text), create=mock(side_effect=media)),
        files=SimpleNamespace(create=mock(side_effect=upload), delete=mock()),
    )
    if async_mode:
        wrapper = AsyncBatchResponses.of(
            client, "gpt-4.1-mini", "Echo", batch_size=1, max_concurrency=1, multimodal=True
        )
    else:
        wrapper = BatchResponses.of(client, "gpt-4.1-mini", "Echo", batch_size=1, multimodal=True)

    async def predict(inputs):
        return await wrapper.parse(inputs) if async_mode else wrapper.parse(inputs)

    change(initial)
    try:
        hold, first = await predict(["hold", value])
        assert hold == "hold"
    except ValueError as exc:
        assert "changed" in str(exc)
        assert not calls and not uploads
        first = None
    change(final)
    [second] = await predict([value])
    if initial is None and not remote:
        assert calls == [value]
        client.files.create.assert_not_called()
    return [first, second], len(calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("suffix", [".txt", ".png", ".pdf"])
async def test_appearing_file_remains_literal(tmp_path, async_mode, suffix):
    trace = await _run_trace(tmp_path, async_mode, f"new{suffix}", None, "new content", None)
    assert trace == (["literal", "literal"], 1)


@pytest.mark.asyncio
async def test_file_identity_against_lean(tmp_path, contract_cases):
    for case in contract_cases["FILE"]:
        for async_mode in (False, True):
            trace = await _run_trace(
                tmp_path, async_mode, case["input"], case["initial"], case["observed"], case["final"], case["remote"]
            )
            assert trace == (case["expected"], case["calls"]), (case["id"], async_mode)
