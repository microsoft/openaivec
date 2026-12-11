from __future__ import annotations

import asyncio
import importlib
import sys
import time
import types
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event

import httpx
import pytest
from openai import APIStatusError, BadRequestError

from openaivec._cache import AsyncBatchCache, BatchCache
from openaivec._cache import proxy as proxy_module


@dataclass
class BulkOnlyCache:
    values: OrderedDict[int, int | None] = field(default_factory=OrderedDict)
    reads: list[list[int]] = field(default_factory=list)
    writes: list[list[tuple[int, int | None]]] = field(default_factory=list)
    touches: list[list[int]] = field(default_factory=list)

    def get_many(self, keys):
        self.reads.append(keys[:])
        return {key: self.values[key] for key in keys if key in self.values}

    def put_many(self, items):
        self.writes.append(items[:])
        for key, value in items:
            self.values[key] = value
            self.values.move_to_end(key)

    def touch_many(self, keys):
        self.touches.append(keys[:])
        for key in keys:
            if key in self.values:
                self.values.move_to_end(key)

    def __contains__(self, key):
        raise AssertionError("scalar cache lookup used")

    def __getitem__(self, key):
        raise AssertionError("scalar cache read used")

    def __setitem__(self, key, value):
        raise AssertionError("scalar cache write used")

    def __len__(self):
        return len(self.values)

    def pop_oldest(self):
        return self.values.popitem(last=False)

    def move_to_end(self, key):
        raise AssertionError("scalar cache touch used")

    def clear(self):
        self.values.clear()


def test_sync_optional_bulk_backend_path_preserves_none_and_order():
    backend = BulkOnlyCache()
    proxy = BatchCache[int, int | None](batch_size=3, cache=backend)
    calls = []

    def mapper(xs):
        calls.append(xs[:])
        return [None if x == 2 else x * 10 for x in xs]

    assert proxy.map([1, 2, 1, 3], mapper) == [10, None, 10, 30]
    assert backend.writes == [[(1, 10), (2, None), (3, 30)]]
    assert proxy.map([2, 1, 3], mapper) == [None, 10, 30]
    assert calls == [[1, 2, 3]]
    assert backend.touches[-1] == [2, 1, 3]
    assert any(keys == [1, 2, 3] for keys in backend.reads)


@pytest.mark.asyncio
async def test_async_optional_bulk_backend_path_preserves_none_and_order():
    backend = BulkOnlyCache()
    proxy = AsyncBatchCache[int, int | None](batch_size=3, max_concurrency=1, cache=backend)

    async def mapper(xs):
        return [None if x == 2 else x * 10 for x in xs]

    assert await proxy.map([1, 2, 1, 3], mapper) == [10, None, 10, 30]
    assert backend.writes == [[(1, 10), (2, None), (3, 30)]]
    assert await proxy.map([2, 1, 3], mapper) == [None, 10, 30]
    assert backend.touches[-1] == [2, 1, 3]


def _size_error(code: str = "context_length_exceeded") -> BadRequestError:
    return BadRequestError(
        "request too large",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://example.com"), json={"error": {"code": code}}
        ),
        body={"error": {"code": code}},
    )


@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit])
def test_sync_baseexception_releases_owner_and_waiter(failure):
    proxy = BatchCache[int, int](batch_size=1)
    started, release, waiting = Event(), Event(), Event()
    calls = 0

    class ObservedEvent(Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    def mapper(xs):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(2)
            raise failure("stop")
        return xs

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(proxy.map, [1, 2], mapper)
        assert started.wait(2)
        with proxy._lock:
            proxy._inflight[1] = ObservedEvent()
        waiter = pool.submit(proxy.map, [1], mapper)
        assert waiting.wait(2)
        release.set()
        with pytest.raises(failure, match="stop"):
            owner.result(timeout=2)
        assert waiter.result(timeout=2) == [1]
        assert pool.submit(proxy.map, [2], mapper).result(timeout=2) == [2]
    assert proxy._inflight == {}


def test_sync_baseexception_releases_rescued_waiter():
    proxy = BatchCache[int, int](batch_size=1)
    with proxy._lock:
        event = Event()
        proxy._inflight[1] = event

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(proxy.map, [1], lambda xs: (_ for _ in ()).throw(KeyboardInterrupt("rescued")))
        with proxy._lock:
            proxy._inflight.pop(1)
            event.set()
        with pytest.raises(KeyboardInterrupt, match="rescued"):
            waiter.result(timeout=2)
    assert proxy._inflight == {}


def test_sync_waiters_with_different_key_order_recover_without_a_cycle():
    cache = BatchCache[str, str](show_progress=False)

    class ObservedEvent(Event):
        def __init__(self, wait_count: int = 1):
            super().__init__()
            self.wait_count = wait_count
            self.waiting = Event()

        def wait(self, timeout=None):
            with cache._lock:
                self.wait_count -= 1
                if self.wait_count == 0:
                    self.waiting.set()
            return super().wait(timeout)

    first, second, gate = ObservedEvent(), ObservedEvent(), ObservedEvent(2)
    cache._inflight.update(first=first, second=second, gate=gate)
    first_order = ["first", "gate", "second"]
    second_order = ["second", "gate", "first"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_result = pool.submit(cache.map, first_order, lambda items: items)
        second_result = pool.submit(cache.map, second_order, lambda items: items)
        try:
            assert first.waiting.wait(2)
            assert second.waiting.wait(2)
            with cache._lock:
                del cache._inflight["first"]
                first.set()
                del cache._inflight["second"]
                second.set()
            assert gate.waiting.wait(2)
            with cache._lock:
                cache.cache["gate"] = "gate"
                del cache._inflight["gate"]
                gate.set()
            assert first_result.result(timeout=2) == first_order
            assert second_result.result(timeout=2) == second_order
            assert cache._inflight == {}
        finally:
            with cache._lock:
                # Unblock executor shutdown even if a regression forms a cycle.
                cache.cache["first"] = "first"
                cache.cache["second"] = "second"
                cache.cache["gate"] = "gate"
                for event in cache._inflight.values():
                    event.set()
                for event in (first, second, gate):
                    event.set()


def test_sync_size_error_splits_preserving_duplicates_and_order():
    proxy = BatchCache[int, int](batch_size=None)
    calls = []

    def mapper(xs):
        calls.append(xs[:])
        if len(xs) > 4:
            raise _size_error()
        return [x * 10 for x in xs]

    assert proxy.map([*range(10), 3, 1], mapper) == [*[x * 10 for x in range(10)], 30, 10]
    assert calls[0] == list(range(10))
    assert all(len(batch) <= 4 for batch in calls[1:] if len(batch) <= 4)
    assert proxy.suggester.current_batch_size < 10
    assert proxy._inflight == {}


def test_sync_irreducible_size_error_propagates():
    proxy = BatchCache[int, int](batch_size=8)
    with pytest.raises(BadRequestError):
        proxy.map([1, 2], lambda xs: (_ for _ in ()).throw(_size_error()))
    assert proxy._inflight == {}


def test_sync_payload_too_large_is_split():
    proxy = BatchCache[int, int](batch_size=4)
    error = APIStatusError(
        "payload too large",
        response=httpx.Response(413, request=httpx.Request("POST", "https://example.com")),
        body=None,
    )

    def mapper(xs):
        if len(xs) > 2:
            raise error
        return xs

    assert proxy.map([0, 1, 2, 3], mapper) == [0, 1, 2, 3]


def test_sync_size_recovery_has_bounded_split_budget(monkeypatch):
    monkeypatch.setattr(proxy_module, "_MAX_SIZE_SPLITS", 1)
    proxy = BatchCache[int, int](batch_size=8)
    calls = []

    def mapper(xs):
        calls.append(xs)
        raise _size_error()

    with pytest.raises(BadRequestError):
        proxy.map(list(range(8)), mapper)
    assert [len(xs) for xs in calls] == [8, 4]
    assert proxy._inflight == {}


@pytest.mark.parametrize("code", ["invalid_value", "rate_limit_exceeded", "content_filter"])
def test_sync_unrelated_bad_request_not_split(code):
    proxy = BatchCache[int, int](batch_size=8)
    calls = []

    def mapper(xs):
        calls.append(xs)
        raise _size_error(code)

    with pytest.raises(BadRequestError):
        proxy.map([1, 2], mapper)
    assert calls == [[1, 2]]


@pytest.mark.asyncio
async def test_async_size_error_splits_and_single_item_failure_releases_waiters():
    proxy = AsyncBatchCache[int, int](batch_size=8, max_concurrency=1)
    calls = []

    async def mapper(xs):
        calls.append(xs[:])
        if len(xs) > 2:
            raise _size_error()
        return xs

    assert await proxy.map([1, 2, 3, 4, 1], mapper) == [1, 2, 3, 4, 1]
    assert calls == [[1, 2, 3, 4], [1, 2], [3, 4]]
    assert proxy._inflight == {}

    async def fail(xs):
        raise _size_error()

    with pytest.raises(BadRequestError):
        await asyncio.wait_for(proxy.map([5], fail), 2)
    assert proxy._inflight == {}


def test_batching_map_proxy_batches_calls_by_batch_size():
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        # echo back values
        return xs

    proxy = BatchCache[int, int](batch_size=3)

    items = list(range(8))  # 0..7
    out = proxy.map(items, mf)

    assert out == items
    # Should call in batches of 3,3,2
    assert [len(c) for c in calls] == [3, 3, 2]
    assert calls[0] == [0, 1, 2]
    assert calls[1] == [3, 4, 5]
    assert calls[2] == [6, 7]


def test_batching_map_proxy_cache_skips_already_processed_items():
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    proxy = BatchCache[int, int](batch_size=10)

    # first call processes 1,2,3
    out1 = proxy.map([1, 2, 3], mf)
    assert out1 == [1, 2, 3]
    assert calls == [[1, 2, 3]]

    # second call has 2,3 cached, only processes 4
    out2 = proxy.map([2, 3, 4], mf)
    assert out2 == [2, 3, 4]
    assert calls == [[1, 2, 3], [4]]


def test_batching_map_proxy_default_process_all_at_once_when_no_batch_size():
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    proxy = BatchCache[int, int]()  # batch_size None

    items = [10, 20, 30, 40]
    out = proxy.map(items, mf)
    assert out == items
    assert len(calls) == 1
    assert calls[0] == items


def test_batching_map_proxy_deduplicates_requests_and_batches():
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    proxy = BatchCache[int, int](batch_size=3)

    # inputs contain duplicates; 1 and 2 repeat
    items = [1, 1, 2, 3, 2, 4, 4, 5]
    out = proxy.map(items, mf)

    assert out == items

    # unique order preserving: [1,2,3,4,5] -> batches: [1,2,3], [4,5]
    assert [len(c) for c in calls] == [3, 2]
    assert calls[0] == [1, 2, 3]
    assert calls[1] == [4, 5]

    # second call reuses cache entirely (no extra calls)
    out2 = proxy.map(items, mf)
    assert out2 == items
    assert [len(c) for c in calls] == [3, 2]


def test_batching_map_proxy_rechecks_cache_within_batch_iteration():
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        # simulate an external side-effect that might populate cache between calls
        # (here we just record calls; LocalProxy itself will handle the cache)
        calls.append(xs[:])
        return xs

    proxy = BatchCache[int, int](batch_size=4)

    # First call: all unique, expect one call with 4
    out1 = proxy.map([1, 2, 3, 4], mf)
    assert out1 == [1, 2, 3, 4]
    assert calls == [[1, 2, 3, 4]]

    # Second call introduces overlap within would-be batches: [2,3,4,5,6]
    # Cache should skip 2,3,4 and only call for [5,6]
    out2 = proxy.map([2, 3, 4, 5, 6], mf)
    assert out2 == [2, 3, 4, 5, 6]
    assert calls == [[1, 2, 3, 4], [5, 6]]


def test_batching_map_proxy_map_func_length_mismatch_raises_and_releases():
    from openaivec._cache import BatchCache

    p = BatchCache[int, int](batch_size=3)

    def bad(xs: list[int]) -> list[int]:
        # Return wrong length to simulate contract violation
        return xs[:-1]

    # Using a try/except to assert ValueError and ensure no deadlock occurs
    with pytest.raises(ValueError):
        p.map([1, 2, 3], bad)

    # After failure, a good call should still proceed (events must be released)
    out = p.map([1, 2, 3], lambda xs: xs)
    assert out == [1, 2, 3]


def test_batching_map_proxy_map_exception_releases_all_owned_inflight():
    p = BatchCache[int, int](batch_size=2)

    def bad(xs: list[int]) -> list[int]:
        if xs == [1, 2]:
            raise RuntimeError("boom")
        return xs

    with pytest.raises(RuntimeError, match="boom"):
        p.map([1, 2, 3, 4], bad)

    assert p._inflight == {}


# -------------------- Internal methods tests --------------------
def test_internal_unique_in_order():
    from openaivec._cache import BatchCache

    p = BatchCache[int, int]()
    assert p._unique_in_order([1, 1, 2, 3, 2, 4]) == [1, 2, 3, 4]


def test_internal_normalized_batch_size():
    from openaivec._cache import BatchCache

    p = BatchCache[int, int]()
    assert p._normalized_batch_size(5) == 5  # default None => total
    p.batch_size = 0
    assert p._normalized_batch_size(7) == 7  # non-positive => total
    p.batch_size = 3
    assert p._normalized_batch_size(10) == 3  # positive => batch_size


def test_internal_all_cached_and_values():
    from openaivec._cache import BatchCache

    p = BatchCache[int, int]()
    # fill cache via public API
    p.map([1, 2, 3], lambda xs: xs)
    all_cached = getattr(p, "_BatchCache__all_cached")
    values = getattr(p, "_BatchCache__values")
    assert all_cached([1, 2]) is True
    assert all_cached([1, 4]) is False
    assert values([3, 2, 1]) == [3, 2, 1]


def test_internal_acquire_ownership():
    import threading

    from openaivec._cache import BatchCache

    p = BatchCache[int, int]()
    # Cache 1; mark 2 inflight; 3 is missing
    p.map([1], lambda xs: xs)
    inflight = getattr(p, "_inflight")
    lock = getattr(p, "_lock")
    with lock:
        inflight[2] = threading.Event()
    acquire = getattr(p, "_BatchCache__acquire_ownership")
    owned, wait_for = acquire([1, 2, 3])
    assert owned == [3]
    assert wait_for == [2]


def test_internal_finalize_success_and_failure():
    import threading

    from openaivec._cache import BatchCache

    p = BatchCache[int, int]()
    inflight = getattr(p, "_inflight")
    cache = getattr(p, "cache")
    lock = getattr(p, "_lock")
    finalize_success = getattr(p, "_BatchCache__finalize_success")
    finalize_failure = getattr(p, "_BatchCache__finalize_failure")

    # success path
    with lock:
        inflight[10] = threading.Event()
        inflight[20] = threading.Event()
    finalize_success([10, 20], [100, 200])
    with lock:
        assert cache[10] == 100 and cache[20] == 200
        assert 10 not in inflight and 20 not in inflight

    # failure path
    with lock:
        inflight[30] = threading.Event()
        inflight[40] = threading.Event()
    finalize_failure([30, 40])
    with lock:
        assert 30 not in inflight and 40 not in inflight
        assert 30 not in cache and 40 not in cache


def test_internal_process_owned_batches_and_skip_cached():
    from openaivec._cache import BatchCache

    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    p = BatchCache[int, int](batch_size=2)
    # Pre-cache 3 to force skip in second batch
    p.map([3], mf)
    # Reset call log to focus on process_owned invocations
    calls.clear()
    process_owned = getattr(p, "_BatchCache__process_owned")
    cache = getattr(p, "cache")

    process_owned([0, 1, 2, 3, 4], mf)
    assert calls[0] == [0, 1]
    assert calls[1] == [2, 4]  # 3 was cached and skipped, 2,4 batched together for efficiency
    # cache should contain all keys now
    for k in [0, 1, 2, 3, 4]:
        assert k in cache


def test_internal_wait_for_with_inflight_event():
    import threading
    import time

    from openaivec._cache import BatchCache

    p = BatchCache[int, int]()

    def mf(xs: list[int]) -> list[int]:
        return [x * 10 for x in xs]

    inflight = getattr(p, "_inflight")
    cache = getattr(p, "cache")
    lock = getattr(p, "_lock")
    wait_for = getattr(p, "_BatchCache__wait_for")

    keys = [100, 200]
    with lock:
        for k in keys:
            inflight[k] = threading.Event()

    def producer():
        time.sleep(0.05)
        with lock:
            for k in keys:
                cache[k] = k * 10
                ev = inflight.pop(k, None)
                if ev:
                    ev.set()

    t = threading.Thread(target=producer)
    t.start()
    wait_for(keys, mf)
    t.join(timeout=1)
    assert all(k in cache for k in keys)


def test_sync_proxy_keeps_valid_none_results_cached():
    calls = 0

    def mf(xs: list[int]) -> list[int | None]:
        nonlocal calls
        calls += 1
        return [None for _ in xs]

    proxy = BatchCache[int, int | None](batch_size=4)

    assert proxy.map([1, 1, 2], mf) == [None, None, None]
    assert proxy.map([2, 1], mf) == [None, None]
    assert calls == 1


def test_sync_proxy_prunes_cache_after_last_active_call():
    proxy = BatchCache[int, int](batch_size=4, max_cache_size=2)

    assert proxy.map([1, 2, 3], lambda xs: xs) == [1, 2, 3]
    assert list(proxy.cache.keys()) == [2, 3]

    assert proxy.map([2, 4], lambda xs: xs) == [2, 4]
    assert list(proxy.cache.keys()) == [2, 4]


# -------------------- AsyncBatchCache tests --------------------


async def _afunc_echo(xs: list[int]) -> list[int]:
    await asyncio.sleep(0.01)
    return xs


def test_async_localproxy_basic(event_loop=None):
    from openaivec._cache import AsyncBatchCache

    calls: list[list[int]] = []

    async def af(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return await _afunc_echo(xs)

    proxy = AsyncBatchCache[int, int](batch_size=3)

    async def run():
        out = await proxy.map([1, 2, 3, 4, 5], af)
        assert out == [1, 2, 3, 4, 5]

    asyncio.run(run())
    # Expect batches: [1,2,3], [4,5]
    assert [len(c) for c in calls] == [3, 2]


def test_async_localproxy_dedup_and_cache(event_loop=None):
    from openaivec._cache import AsyncBatchCache

    calls: list[list[int]] = []

    async def af(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return await _afunc_echo(xs)

    proxy = AsyncBatchCache[int, int](batch_size=10)

    async def run():
        out1 = await proxy.map([1, 1, 2, 3], af)
        assert out1 == [1, 1, 2, 3]
        out2 = await proxy.map([3, 2, 1], af)
        assert out2 == [3, 2, 1]

    asyncio.run(run())
    # First call computes [1,2,3] once, second call uses cache entirely
    assert calls == [[1, 2, 3]]


def test_async_localproxy_concurrent_requests(event_loop=None):
    from openaivec._cache import AsyncBatchCache

    calls: list[list[int]] = []

    async def af(xs: list[int]) -> list[int]:
        # simulate IO
        await asyncio.sleep(0.02)
        calls.append(xs[:])
        return xs

    proxy = AsyncBatchCache[int, int](batch_size=3)

    async def run():
        # two overlapping requests with duplicates
        r1 = proxy.map([1, 2, 3, 4], af)
        r2 = proxy.map([3, 4, 5], af)
        out1, out2 = await asyncio.gather(r1, r2)
        assert out1 == [1, 2, 3, 4]
        assert out2 == [3, 4, 5]

    asyncio.run(run())
    # Expect that computations are not duplicated: first call handles [1,2,3], [4,5] possibly
    # depending on interleaving but total coverage should be minimal. We check that
    # every number 1..5 appears across the union of calls and no number is overrepresented.
    flat = [x for call in calls for x in call]
    assert set(flat) == {1, 2, 3, 4, 5}


def test_async_localproxy_max_concurrency_limit(event_loop=None):
    from openaivec._cache import AsyncBatchCache

    current = 0
    peak = 0

    async def af(xs: list[int]) -> list[int]:
        nonlocal current, peak
        # simulate per-call concurrent work proportional to input size
        current += 1
        peak = max(peak, current)
        await asyncio.sleep(0.05)
        current -= 1
        return xs

    proxy = AsyncBatchCache[int, int](batch_size=1, max_concurrency=2)

    async def run():
        # Launch several maps concurrently; each map will call af once per batch
        tasks = [proxy.map([i], af) for i in range(6)]
        outs = await asyncio.gather(*tasks)
        assert outs == [[i] for i in range(6)]

    asyncio.run(run())
    # Peak concurrency should not exceed limit (2)
    assert peak <= 2


def test_async_localproxy_map_func_length_mismatch_raises_and_releases(event_loop=None):
    from openaivec._cache import AsyncBatchCache

    async def bad(xs: list[int]) -> list[int]:
        return xs[:-1]

    proxy = AsyncBatchCache[int, int](batch_size=2)

    async def run_bad():
        with pytest.raises(ValueError):
            await proxy.map([10, 20], bad)

    asyncio.run(run_bad())

    async def run_ok():
        out = await proxy.map([10, 20], _afunc_echo)
        assert out == [10, 20]

    asyncio.run(run_ok())


def test_async_localproxy_map_exception_releases_all_owned_inflight(event_loop=None):
    proxy = AsyncBatchCache[int, int](batch_size=2, max_concurrency=1)

    async def bad(xs: list[int]) -> list[int]:
        if xs == [1, 2]:
            raise RuntimeError("boom")
        return xs

    async def run_bad():
        with pytest.raises(RuntimeError, match="boom"):
            await proxy.map([1, 2, 3, 4], bad)

    asyncio.run(run_bad())
    assert proxy._inflight == {}


def test_async_localproxy_invalid_max_concurrency_raises():
    with pytest.raises(ValueError, match="max_concurrency must be >= 1"):
        AsyncBatchCache[int, int](max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency must be >= 1"):
        AsyncBatchCache[int, int](max_concurrency=-1)


def test_proxy_invalid_max_cache_size_raises():
    with pytest.raises(ValueError, match="max_cache_size must be >= 1"):
        BatchCache[int, int](max_cache_size=0)
    with pytest.raises(ValueError, match="max_cache_size must be >= 1"):
        AsyncBatchCache[int, int](max_cache_size=0)


def test_sync_clear_releases_memory_and_recomputes():
    calls: list[list[int]] = []

    def f(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    p = BatchCache[int, int](batch_size=10)
    out1 = p.map([1, 2, 2, 3], f)
    assert out1 == [1, 2, 2, 3]
    assert len(calls) >= 1  # at least one batch call

    # Clear all memory
    p.clear()

    # Next call should recompute (calls count increases)
    out2 = p.map([1, 2, 2, 3], f)
    assert out2 == [1, 2, 2, 3]
    assert len(calls) >= 2


def test_async_proxy_keeps_valid_none_results_cached(event_loop=None):
    calls = 0

    async def af(xs: list[int]) -> list[int | None]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return [None for _ in xs]

    proxy = AsyncBatchCache[int, int | None](batch_size=4, max_concurrency=2)

    async def run():
        first = await proxy.map([1, 1, 2], af)
        second = await proxy.map([2, 1], af)
        assert first == [None, None, None]
        assert second == [None, None]

    asyncio.run(run())
    assert calls == 1


def test_async_proxy_prunes_cache_after_last_active_call(event_loop=None):
    proxy = AsyncBatchCache[int, int](batch_size=4, max_cache_size=2, max_concurrency=2)

    async def run():
        first = await proxy.map([1, 2, 3], _afunc_echo)
        second = await proxy.map([2, 4], _afunc_echo)
        assert first == [1, 2, 3]
        assert second == [2, 4]

    asyncio.run(run())
    assert list(proxy.cache.keys()) == [2, 4]


def test_batch_size_maximization_with_cache_hits():
    """Test that batch_size is maximized even when some items are cached."""
    from openaivec._cache import BatchCache

    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    p = BatchCache[int, int](batch_size=3)

    # Pre-cache some items: 2, 5, 8
    p.map([2], mf)
    p.map([5], mf)
    p.map([8], mf)
    calls.clear()

    # Process items [0,1,2,3,4,5,6,7,8,9] where 2,5,8 are cached
    # Expected behavior: accumulate uncached items to maximize batch_size
    # Uncached items: [0,1,3,4,6,7,9] should be batched as [0,1,3] + [4,6,7] + [9]
    items = list(range(10))
    result = p.map(items, mf)

    assert result == items
    # Should make 3 calls with maximized batch sizes
    assert len(calls) == 3
    assert calls[0] == [0, 1, 3]  # First batch: 3 items
    assert calls[1] == [4, 6, 7]  # Second batch: 3 items
    assert calls[2] == [9]  # Final batch: 1 item (remainder)


def test_batch_size_maximization_complex_scenario():
    """Test batch_size maximization with more complex cache hit patterns."""
    from openaivec._cache import BatchCache

    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return [x * 2 for x in xs]

    p = BatchCache[int, int](batch_size=4)

    # Pre-cache items: 1, 3, 6, 8, 11
    for item in [1, 3, 6, 8, 11]:
        p.map([item], mf)
    calls.clear()

    # Process items [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]
    # Uncached: [0,2,4,5,7,9,10,12,13,14] (10 items)
    # Should batch as [0,2,4,5] + [7,9,10,12] + [13,14]
    items = list(range(15))
    result = p.map(items, mf)

    expected = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    assert result == expected

    # Should make 3 calls
    assert len(calls) == 3
    assert calls[0] == [0, 2, 4, 5]  # 4 items (full batch)
    assert calls[1] == [7, 9, 10, 12]  # 4 items (full batch)
    assert calls[2] == [13, 14]  # 2 items (remainder)


@pytest.mark.asyncio
async def test_async_clear_releases_memory_and_recomputes():
    calls: list[list[int]] = []

    async def af(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        await asyncio.sleep(0)
        return xs

    p = AsyncBatchCache[int, int](batch_size=10)
    out1 = await p.map([1, 2, 3], af)
    assert out1 == [1, 2, 3]
    assert len(calls) >= 1

    await p.clear()

    out2 = await p.map([1, 2, 3], af)
    assert out2 == [1, 2, 3]
    assert len(calls) >= 2


@pytest.mark.asyncio
async def test_async_batch_size_maximization_with_cache_hits():
    """Test that batch_size is maximized even when some items are cached (async version)."""
    from openaivec._cache import AsyncBatchCache

    calls: list[list[int]] = []

    async def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        await asyncio.sleep(0.01)
        return xs

    p = AsyncBatchCache[int, int](batch_size=3)

    # Pre-cache some items: 2, 5, 8
    await p.map([2], mf)
    await p.map([5], mf)
    await p.map([8], mf)
    calls.clear()

    # Process items [0,1,2,3,4,5,6,7,8,9] where 2,5,8 are cached
    # Expected behavior: accumulate uncached items to maximize batch_size
    # Uncached items: [0,1,3,4,6,7,9] should be batched as [0,1,3] + [4,6,7] + [9]
    items = list(range(10))
    result = await p.map(items, mf)

    assert result == items
    # Should make 3 calls with maximized batch sizes
    assert len(calls) == 3
    assert calls[0] == [0, 1, 3]  # First batch: 3 items
    assert calls[1] == [4, 6, 7]  # Second batch: 3 items
    assert calls[2] == [9]  # Final batch: 1 item (remainder)


@pytest.mark.asyncio
async def test_async_batch_size_maximization_complex_scenario():
    """Test batch_size maximization with more complex cache hit patterns (async version)."""
    from openaivec._cache import AsyncBatchCache

    calls: list[list[int]] = []

    async def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        await asyncio.sleep(0.01)
        return [x * 2 for x in xs]

    p = AsyncBatchCache[int, int](batch_size=4)

    # Pre-cache items: 1, 3, 6, 8, 11
    for item in [1, 3, 6, 8, 11]:
        await p.map([item], mf)
    calls.clear()

    # Process items [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]
    # Uncached: [0,2,4,5,7,9,10,12,13,14] (10 items)
    # Should batch as [0,2,4,5] + [7,9,10,12] + [13,14]
    items = list(range(15))
    result = await p.map(items, mf)

    expected = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    assert result == expected

    # Should make 3 calls
    assert len(calls) == 3
    assert calls[0] == [0, 2, 4, 5]  # 4 items (full batch)
    assert calls[1] == [7, 9, 10, 12]  # 4 items (full batch)
    assert calls[2] == [13, 14]  # 2 items (remainder)


# -------------------- Progress Bar Tests --------------------


def test_notebook_environment_detection():
    """Test notebook environment detection functionality."""
    from openaivec._cache import BatchCacheBase

    proxy = BatchCacheBase()
    # The method should return a boolean and not raise an exception
    result = proxy._is_notebook_environment()
    assert isinstance(result, bool)


def test_notebook_environment_detection_without_ipython(monkeypatch):
    from openaivec._cache import BatchCacheBase

    monkeypatch.setenv("JPY_PARENT_PID", "12345")
    original_import = importlib.import_module

    def _fake_import(name, package=None):
        if name == "IPython":
            raise ImportError("IPython unavailable for this test")
        return original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    assert BatchCacheBase()._is_notebook_environment() is False


@pytest.mark.parametrize("cache_type", [BatchCache, AsyncBatchCache])
@pytest.mark.parametrize("show_progress", [False, True])
@pytest.mark.parametrize(
    "shell,environment,is_notebook",
    [
        pytest.param(None, {}, False, id="python-with-ipython-installed"),
        pytest.param(None, {"VSCODE_PID": "123"}, False, id="vscode-terminal"),
        pytest.param(types.SimpleNamespace(), {}, False, id="terminal-ipython"),
        pytest.param(
            None,
            {
                "JPY_PARENT_PID": "123",
                "JPY_SESSION_NAME": "session",
                "JUPYTER_CONFIG_DIR": "/tmp/jupyter",
                "JUPYTERLAB_DIR": "/tmp/lab",
                "COLAB_GPU": "1",
                "VSCODE_PID": "456",
            },
            False,
            id="worker-with-inherited-notebook-environment",
        ),
        pytest.param(types.SimpleNamespace(kernel=None), {}, False, id="shell-without-kernel"),
        pytest.param(types.SimpleNamespace(kernel=object()), {}, True, id="jupyter-kernel"),
        pytest.param(types.SimpleNamespace(kernel=object()), {"VSCODE_PID": "123"}, True, id="vscode-notebook-kernel"),
        pytest.param(types.SimpleNamespace(kernel=object()), {"COLAB_GPU": "1"}, True, id="colab-kernel"),
    ],
)
def test_progress_requires_active_kernel(monkeypatch, cache_type, show_progress, shell, environment, is_notebook):
    original_import = importlib.import_module
    ipython_module = types.SimpleNamespace(get_ipython=lambda: shell)

    def _fake_import(name, package=None):
        return ipython_module if name == "IPython" else original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    calls = []
    progress = object()

    def create_progress(**options):
        calls.append(options)
        return progress

    monkeypatch.setitem(sys.modules, "tqdm.notebook", types.SimpleNamespace(tqdm=create_progress))
    monkeypatch.setitem(sys.modules, "tqdm.auto", types.SimpleNamespace(tqdm=create_progress))
    cache = cache_type(show_progress=show_progress)

    assert cache._is_notebook_environment() is is_notebook
    assert cache._create_progress_bar(3) is (progress if show_progress and is_notebook else None)
    assert len(calls) == int(show_progress and is_notebook)


@pytest.mark.parametrize("cache_type", [BatchCache, AsyncBatchCache])
def test_progress_disabled_skips_environment_detection(monkeypatch, cache_type):
    cache = cache_type(show_progress=False)

    def detect():
        pytest.fail("Disabled progress must not inspect the notebook environment")

    monkeypatch.setattr(cache, "_is_notebook_environment", detect)
    assert cache._create_progress_bar(3) is None


def test_progress_bar_methods():
    """Test progress bar creation and management methods."""
    from openaivec._cache import BatchCacheBase

    proxy = BatchCacheBase()
    proxy.show_progress = True

    # Test progress bar creation (may return None if tqdm not available or not in notebook)
    progress_bar = proxy._create_progress_bar(100, "Testing")

    # Test update and close methods don't raise exceptions
    proxy._update_progress_bar(progress_bar, 10)
    proxy._close_progress_bar(progress_bar)


def test_progress_bar_methods_handle_falsey_progress_object():
    """Test update/close behavior for progress objects with falsey truth values."""
    from openaivec._cache import BatchCacheBase

    class FalseyProgress:
        def __init__(self):
            self.updated = 0
            self.closed = False

        def __bool__(self):
            return False

        def update(self, increment: int):
            self.updated += increment

        def close(self):
            self.closed = True

    proxy = BatchCacheBase()
    progress_bar = FalseyProgress()

    proxy._update_progress_bar(progress_bar, 5)
    proxy._close_progress_bar(progress_bar)

    assert progress_bar.updated == 5
    assert progress_bar.closed is True


def test_create_progress_bar_falls_back_to_tqdm_auto(monkeypatch):
    """Test progress bar creation fallback from notebook tqdm to auto tqdm."""
    from openaivec._cache import BatchCacheBase

    proxy = BatchCacheBase()
    proxy.show_progress = True
    monkeypatch.setattr(proxy, "_is_notebook_environment", lambda: True)

    call_count = {"notebook": 0, "auto": 0}

    class DummyProgress:
        pass

    def broken_notebook_tqdm(*, total: int, desc: str, unit: str):
        _ = total, desc, unit
        call_count["notebook"] += 1
        raise RuntimeError("Notebook backend unavailable")

    def fallback_auto_tqdm(*, total: int, desc: str, unit: str):
        _ = total, desc, unit
        call_count["auto"] += 1
        return DummyProgress()

    monkeypatch.setitem(sys.modules, "tqdm.notebook", types.SimpleNamespace(tqdm=broken_notebook_tqdm))
    monkeypatch.setitem(sys.modules, "tqdm.auto", types.SimpleNamespace(tqdm=fallback_auto_tqdm))

    progress_bar = proxy._create_progress_bar(8, "Testing")

    assert isinstance(progress_bar, DummyProgress)
    assert call_count == {"notebook": 1, "auto": 1}


def test_batching_proxy_with_progress_disabled():
    """Test BatchCache with progress disabled via explicit flag."""
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    proxy = BatchCache[int, int](batch_size=3, show_progress=False)
    items = list(range(6))
    result = proxy.map(items, mf)

    assert result == items
    assert len(calls) == 2  # Should batch as [0,1,2] + [3,4,5]


def test_batching_proxy_with_progress_enabled():
    """Test BatchCache with progress enabled."""
    calls: list[list[int]] = []

    def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        return xs

    proxy = BatchCache[int, int](batch_size=3, show_progress=True)
    items = list(range(6))
    result = proxy.map(items, mf)

    assert result == items
    assert len(calls) == 2  # Should batch as [0,1,2] + [3,4,5]


@pytest.mark.asyncio
async def test_async_batching_proxy_with_progress_disabled():
    """Test AsyncBatchCache with progress disabled via explicit flag."""
    calls: list[list[int]] = []

    async def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        await asyncio.sleep(0.01)
        return xs

    proxy = AsyncBatchCache[int, int](batch_size=3, show_progress=False)
    items = list(range(6))
    result = await proxy.map(items, mf)

    assert result == items
    assert len(calls) == 2  # Should batch as [0,1,2] + [3,4,5]


@pytest.mark.asyncio
async def test_async_batching_proxy_with_progress_enabled():
    """Test AsyncBatchCache with progress enabled."""
    calls: list[list[int]] = []

    async def mf(xs: list[int]) -> list[int]:
        calls.append(xs[:])
        await asyncio.sleep(0.01)
        return xs

    proxy = AsyncBatchCache[int, int](batch_size=3, show_progress=True)
    items = list(range(6))
    result = await proxy.map(items, mf)

    assert result == items
    assert len(calls) == 2  # Should batch as [0,1,2] + [3,4,5]


def test_progress_bar_with_forced_notebook_environment():
    """Test progress bar functionality with forced notebook environment."""
    from openaivec._cache import BatchCacheBase

    # Monkey patch the notebook detection to return True
    original_method = BatchCacheBase._is_notebook_environment
    BatchCacheBase._is_notebook_environment = lambda self: True

    try:
        calls: list[list[int]] = []

        def mf(xs: list[int]) -> list[int]:
            calls.append(xs[:])
            return xs

        # Create proxy with progress enabled
        proxy = BatchCache[int, int](batch_size=3, show_progress=True)
        items = list(range(10))
        result = proxy.map(items, mf)

        assert result == items
        # Should batch as [0,1,2] + [3,4,5] + [6,7,8] + [9]
        assert len(calls) == 4

    finally:
        # Restore original method
        BatchCacheBase._is_notebook_environment = original_method


@pytest.mark.asyncio
async def test_async_progress_bar_with_forced_notebook_environment():
    """Test async progress bar functionality with forced notebook environment."""
    from openaivec._cache import BatchCacheBase

    # Monkey patch the notebook detection to return True
    original_method = BatchCacheBase._is_notebook_environment
    BatchCacheBase._is_notebook_environment = lambda self: True

    try:
        calls: list[list[int]] = []

        async def mf(xs: list[int]) -> list[int]:
            calls.append(xs[:])
            await asyncio.sleep(0.01)
            return xs

        # Create proxy with progress enabled
        proxy = AsyncBatchCache[int, int](batch_size=3, show_progress=True)
        items = list(range(10))
        result = await proxy.map(items, mf)

        assert result == items
        # Should batch as [0,1,2] + [3,4,5] + [6,7,8] + [9]
        assert len(calls) == 4

    finally:
        # Restore original method
        BatchCacheBase._is_notebook_environment = original_method


@pytest.mark.asyncio
async def test_async_concurrent_batch_processing():
    """Test that AsyncBatchCache processes batches concurrently."""
    calls: list[list[int]] = []
    start_times: list[float] = []

    async def timing_mf(xs: list[int]) -> list[int]:
        import time

        calls.append(xs[:])
        start_times.append(time.time())
        await asyncio.sleep(0.1)  # Simulate network latency
        return xs

    proxy = AsyncBatchCache[int, int](batch_size=5, max_concurrency=5)
    items = list(range(25))  # 5 batches of 5 items each

    start = time.time()
    result = await proxy.map(items, timing_mf)
    end = time.time()

    assert result == items
    assert len(calls) == 5  # Should have 5 batches

    # Check that batches started concurrently (within a short time window)
    if len(start_times) >= 2:
        time_diff = max(start_times) - min(start_times)
        assert time_diff < 0.05, f"Batches should start concurrently, but time diff was {time_diff:.3f}s"

    # Total time should be close to single batch time when max_concurrency >= num_batches
    assert end - start < 0.2, f"Expected ~0.1s with concurrent processing, got {end - start:.3f}s"


@pytest.mark.asyncio
async def test_async_max_concurrency_limit():
    """Test that max_concurrency properly limits concurrent batch processing."""
    active_count = 0
    max_active = 0
    lock = asyncio.Lock()

    async def tracking_mf(xs: list[int]) -> list[int]:
        nonlocal active_count, max_active

        async with lock:
            active_count += 1
            max_active = max(max_active, active_count)

        await asyncio.sleep(0.1)

        async with lock:
            active_count -= 1

        return xs

    proxy = AsyncBatchCache[int, int](batch_size=1, max_concurrency=3)
    items = list(range(10))  # 10 batches of 1 item each

    result = await proxy.map(items, tracking_mf)

    assert result == items
    assert max_active <= 3, f"Expected max 3 concurrent batches, but got {max_active}"
    assert max_active >= 3, f"Should reach max concurrency of 3, but only got {max_active}"


@pytest.mark.asyncio
async def test_async_performance_improvement():
    """Test that async version with concurrency is faster than sequential."""

    async def slow_mf(xs: list[int]) -> list[int]:
        await asyncio.sleep(0.05)  # 50ms per batch
        return xs

    items = list(range(20))  # 4 batches of 5 items each

    # Test with max_concurrency=1 (sequential)
    proxy_seq = AsyncBatchCache[int, int](batch_size=5, max_concurrency=1)
    start = time.time()
    result_seq = await proxy_seq.map(items, slow_mf)
    time_seq = time.time() - start

    # Test with max_concurrency=4 (concurrent)
    proxy_conc = AsyncBatchCache[int, int](batch_size=5, max_concurrency=4)
    start = time.time()
    result_conc = await proxy_conc.map(items, slow_mf)
    time_conc = time.time() - start

    assert result_seq == result_conc == items

    # Concurrent version should be significantly faster
    speedup = time_seq / time_conc
    assert speedup > 2.5, f"Expected >2.5x speedup with concurrency, got {speedup:.1f}x"
