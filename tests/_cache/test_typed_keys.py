"""DuckDB identity must hold across proxy calls, including overlapping maps."""

import asyncio
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from openaivec._cache import AsyncBatchCache, BatchCache, DuckDBCacheBackend


def _sync(backend, busy, inputs, work):
    proxy = BatchCache(cache=backend, batch_size=0, show_progress=False)
    started, release = Event(), Event()

    def owner(keys):
        started.set()
        assert release.wait(timeout=5)
        return list(map(repr, keys))

    def mapper(keys):
        work.extend(map(repr, keys))
        release.set()
        return list(map(repr, keys))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(proxy.map, busy, owner) if busy else None
        try:
            if pending:
                assert started.wait(timeout=5)
            result = proxy.map(inputs, mapper)
        finally:
            release.set()
        if pending:
            assert pending.result(timeout=5) == list(map(repr, busy))
    assert not proxy._inflight
    return result


async def _async(backend, busy, inputs, work):
    proxy = AsyncBatchCache(cache=backend, batch_size=0, max_concurrency=2, show_progress=False)
    started, release = asyncio.Event(), asyncio.Event()

    async def owner(keys):
        started.set()
        await asyncio.wait_for(release.wait(), 5)
        return list(map(repr, keys))

    async def mapper(keys):
        work.extend(map(repr, keys))
        release.set()
        return list(map(repr, keys))

    pending = asyncio.create_task(proxy.map(busy, owner)) if busy else None
    try:
        if pending:
            await asyncio.wait_for(started.wait(), 5)
        result = await asyncio.wait_for(proxy.map(inputs, mapper), 5)
    finally:
        release.set()
        if pending:
            assert await pending == list(map(repr, busy))
    assert not proxy._inflight
    return result


def _check(hits, busy, inputs, expected, expected_work, label):
    for asynchronous in [False, True]:
        backend = DuckDBCacheBackend.of()
        try:
            backend.put_many([(key, repr(key)) for key in hits])
            work = []
            if asynchronous:
                result = asyncio.run(_async(backend, busy, inputs, work))
            else:
                result = _sync(backend, busy, inputs, work)
            assert result == expected, (label, asynchronous)
            assert work == expected_work, (label, asynchronous)
            assert list(map(repr, backend.keys())) == list(dict.fromkeys(expected)), (label, asynchronous)
            assert [backend[key] for key in inputs] == expected, (label, asynchronous)
        finally:
            backend.close()


def test_mixed_typed_keys_do_not_coalesce():
    _check([1], [], [1, True, 1.0, True], ["1", "True", "1.0", "True"], ["True", "1.0"], "mixed")


def test_overlapping_typed_keys_do_not_share_ownership():
    _check([1], [True], [1, 1.0, True, 1.0], ["1", "1.0", "True", "1.0"], ["1.0"], "overlap")


def test_in_memory_keys_keep_python_equality():
    proxy = BatchCache(show_progress=False)
    assert proxy.map([1, True, 1.0], lambda keys: list(map(repr, keys))) == ["1", "1", "1"]


def test_proxy_writes_remain_readable_through_public_backend(tmp_path):
    database = str(tmp_path / "typed.duckdb")
    first = DuckDBCacheBackend.of(database)
    try:
        proxy = BatchCache(cache=first, max_cache_size=2, show_progress=False)
        assert proxy.map([1, True, 1.0], lambda keys: [repr(keys[0]), None, repr(keys[2])]) == ["1", None, "1.0"]
    finally:
        first.close()
    reopened = DuckDBCacheBackend.of(database)
    try:
        assert 1 not in reopened
        assert reopened[True] is None
        assert reopened[1.0] == "1.0"
        assert list(map(repr, reopened.keys())) == ["True", "1.0"]
    finally:
        reopened.close()


def test_typed_keys_against_lean(contract_cases):
    for case in contract_cases["KEYS"]:
        _check(
            list(map(literal_eval, case["hits"])),
            list(map(literal_eval, case["busy"])),
            list(map(literal_eval, case["inputs"])),
            case["expected"],
            case["work"],
            case["id"],
        )
