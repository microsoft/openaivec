"""Observe claims and notifications while real callers overlap on one proxy."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import pytest

from openaivec._cache import AsyncBatchCache, BatchCache


class _History:
    def __init__(self, cache):
        self.cache = cache
        self.calls = []
        self.original = {}
        self.wait_key = None
        self.rescue_live = False

    def acquired(self, keys):
        self.calls.append(keys.copy())
        self.original = self.cache._inflight.copy()

    def rescue(self, keys):
        self.calls.append(keys.copy())
        self.rescue_live = all(
            key not in self.cache.cache
            and self.cache._inflight[key] is not self.original[key]
            and not self.cache._inflight[key].is_set()
            and self.original[key].is_set()
            for key in keys
        )
        return [[1, key] for key in keys]

    def report(self, values):
        return {
            "waitKey": self.wait_key,
            "calls": self.calls,
            "notified": all(event.is_set() for event in self.original.values()),
            "rescueLive": self.rescue_live,
            "values": values,
            "idle": not self.cache._inflight,
        }


def _sync_trace(case):
    cache = BatchCache(batch_size=0, show_progress=False)
    history = _History(cache)
    started, waiting, release = Event(), Event(), Event()

    def first(keys):
        history.acquired(keys)
        started.set()
        assert release.wait(5)
        if case["mode"] == "failure":
            raise KeyboardInterrupt("owner failed")
        return [[0, key] for key in keys]

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(cache.map, case["keys"], first)
        try:
            assert started.wait(5)
            key = case["waiter"][0]
            event = history.original[key]
            wait = event.wait

            def observe_wait():
                history.wait_key = key
                waiting.set()
                assert wait(5)

            with patch.object(event, "wait", observe_wait):
                waiter = pool.submit(cache.map, case["waiter"], history.rescue)
                assert waiting.wait(5)
                release.set()
                if case["mode"] == "failure":
                    with pytest.raises(KeyboardInterrupt, match="owner failed"):
                        owner.result(timeout=5)
                else:
                    owner.result(timeout=5)
                return history.report(waiter.result(timeout=5))
        finally:
            release.set()


async def _async_trace(case):
    cache = AsyncBatchCache(batch_size=0, max_concurrency=2, show_progress=False)
    history = _History(cache)
    started, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def first(keys):
        history.acquired(keys)
        started.set()
        await release.wait()
        if case["mode"] == "failure":
            raise ValueError("owner failed")
        return [[0, key] for key in keys]

    async def rescue(keys):
        if case["stale"]:
            # Replay delayed finalizers at a controlled point after reacquisition.
            await cache._AsyncBatchCache__finalize_success(history.original, [[0, key] for key in history.original])
            await cache._AsyncBatchCache__finalize_failure(history.original)
        return history.rescue(keys)

    owner = asyncio.create_task(cache.map(case["keys"], first))
    tasks = [owner]
    try:
        await started.wait()
        key = case["waiter"][0]
        event = history.original[key]
        wait = event.wait

        async def observe_wait():
            history.wait_key = key
            waiting.set()
            return await wait()

        with patch.object(event, "wait", observe_wait):
            waiter = asyncio.create_task(cache.map(case["waiter"], rescue))
            tasks.append(waiter)
            await waiting.wait()
            if case["mode"] == "cancel":
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
            else:
                release.set()
                if case["mode"] == "failure":
                    with pytest.raises(ValueError, match="owner failed"):
                        await owner
                else:
                    await owner
            return history.report(await waiter)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_ownership_against_lean(contract_cases):
    for case in contract_cases["OWNERS"]:
        assert await asyncio.wait_for(_async_trace(case), timeout=5) == case["expected"], case["id"]
        if case["mode"] != "cancel":
            assert _sync_trace(case) == case["expected"], case["id"]
