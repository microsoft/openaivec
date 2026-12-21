"""Compare overlapping cache calls at the active and quiescent boundaries."""

import asyncio

import pytest

from openaivec._cache import AsyncBatchCache


async def test_drain_against_lean(contract_cases):
    for case in contract_cases["DRAIN"]:
        cache = AsyncBatchCache[int, int](batch_size=1, max_concurrency=2, max_cache_size=1, show_progress=False)
        started, release = asyncio.Event(), asyncio.Event()
        workers = set()

        async def mapper(batch):
            workers.add(asyncio.current_task())
            if batch == [3]:
                started.set()
                await release.wait()
                if case["id"] == "drain-error":
                    raise ValueError("mapper failed")
            return batch

        async with asyncio.timeout(5):
            pending = asyncio.create_task(cache.map([3], mapper))
            try:
                await started.wait()
                assert await cache.map([1, 2], mapper) == [1, 2]
                assert [cache._active_calls, len(cache.cache)] == case["during"]
                if case["id"] == "drain-cancel":
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
                else:
                    release.set()
                    if case["id"] == "drain-error":
                        with pytest.raises(ValueError, match="mapper failed"):
                            await pending
                    else:
                        assert await pending == [3]
                assert [cache._active_calls, len(cache.cache)] == case["after"]
                assert sum(not task.done() for task in workers) == case["workers"]
                assert all(key in cache.cache for key in case["retained"])
                assert not cache._inflight
            finally:
                release.set()
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
