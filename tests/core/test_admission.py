"""Observe concurrent SDK operations, including retries and upload cleanup."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

from openaivec import AsyncBatchResponses, RetryPolicy


async def _trace(tmp_path, calls, limit, mode):
    active = peak = attempts = 0
    saturated = asyncio.Event()
    release = asyncio.Event()
    uploaded = []
    deleted = []

    async def enter():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active >= limit:
            saturated.set()
        try:
            await release.wait()
        finally:
            active -= 1

    async def parse(**kwargs):
        nonlocal attempts
        attempts += 1
        await enter()
        if mode == "failure":
            raise RuntimeError("text failed")
        if mode == "retry" and attempts == 1:
            raise APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        messages = json.loads(kwargs["input"])["user_messages"]
        if mode == "retry" and attempts == 2:
            messages = []  # force an ID correction after the transport retry
        rows = [SimpleNamespace(**message) for message in messages]
        return SimpleNamespace(output_parsed=SimpleNamespace(assistant_messages=rows))

    async def create(**kwargs):
        await enter()
        [part] = kwargs["input"][0]["content"]
        return SimpleNamespace(output_text=part.get("file_id", part.get("image_url")))

    async def upload(*, file, purpose):
        await enter()
        uploaded.append(file.name)
        return SimpleNamespace(id=file.name)

    async def delete(file_id):
        await enter()
        deleted.append(file_id)

    def resolve(name):
        if name.endswith(".pdf"):
            path = tmp_path / name
            path.write_bytes(b"document")
            return str(path)
        return name if name == "text" else f"https://example.invalid/{name}"

    client = SimpleNamespace(
        responses=SimpleNamespace(parse=parse, create=create),
        files=SimpleNamespace(create=upload, delete=delete),
        with_options=lambda **options: client,
    )
    wrapper = AsyncBatchResponses.of(
        client,
        "gpt-4.1-mini",
        "Echo",
        batch_size=2,
        max_concurrency=limit,
        multimodal=True,
        retry_policy=RetryPolicy(max_attempts=2, initial_delay=0) if mode == "retry" else None,
    )

    async def wave(inputs, outcome):
        nonlocal peak
        peak = 0
        saturated.clear()
        release.clear()
        tasks = [asyncio.create_task(wrapper.parse(batch)) for batch in inputs]
        try:
            await saturated.wait()
            if outcome == "cancel":
                for task in tasks:
                    task.cancel()
            else:
                release.set()
            return await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async with asyncio.timeout(5):
        inputs = [[resolve(name) for name in batch] for batch in calls]
        results = await wave(inputs, mode)
        if mode == "cancel":
            assert isinstance(results[0], asyncio.CancelledError)
        elif mode == "failure":
            assert isinstance(results[0], RuntimeError) and str(results[0]) == "text failed"
        else:
            assert results == [
                [Path(value).name if value.endswith(".pdf") else value for value in batch] for batch in inputs
            ]
            if mode == "retry":
                assert attempts == 3
        assert sorted(uploaded) == sorted(deleted)
        counts = [peak, active]
        fresh = [[resolve(f"fresh-{i}.jpg") for i in range(limit)]]
        assert await wave(fresh, "success") == fresh
        return [*counts, peak, active]


@pytest.mark.asyncio
async def test_mixed_chunks_share_sdk_limit(tmp_path):
    assert await _trace(tmp_path, [["a.jpg", "b.jpg", "text"]], 2, "success") == [2, 0, 2, 0]


@pytest.mark.asyncio
async def test_admission_against_lean(tmp_path, contract_cases):
    for case in contract_cases["ASYNC"]:
        counts = await _trace(tmp_path, case["calls"], case["limit"], case["mode"])
        assert counts == case["expected"], case["id"]
