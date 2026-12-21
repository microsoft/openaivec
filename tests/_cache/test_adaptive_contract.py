"""Adaptive targets, recursive recovery and first-occurrence cache recency."""

from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from openaivec._cache import (
    AsyncBatchCache,
    BatchCache,
    BatchSizeSuggester,
    DuckDBCacheBackend,
    InMemoryCacheBackend,
    optimize,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_bad_length_is_not_a_successful_sample(asynchronous):
    suggester = BatchSizeSuggester(current_batch_size=2, sample_size=1)

    async def wrong_length(keys):
        return []

    with pytest.raises(ValueError, match="same length"):
        if asynchronous:
            await AsyncBatchCache(suggester=suggester, show_progress=False).map([1, 2], wrong_length)
        else:
            BatchCache(suggester=suggester, show_progress=False).map([1, 2], lambda _: [])
    assert not suggester.samples
    assert suggester.suggest_batch_size() == 2


def test_size_error_respects_minimum_for_future_targets():
    suggester = BatchSizeSuggester(current_batch_size=6, min_batch_size=4)
    suggester.reduce_after_size_error(6)
    assert suggester.suggest_batch_size() == 4


async def _replay(case, backend, asynchronous, patch):
    clock = 0
    calls = []
    patch.setattr(optimize, "time", SimpleNamespace(perf_counter=lambda: clock))
    patch.setattr(optimize, "datetime", SimpleNamespace(now=lambda tz: datetime.fromtimestamp(clock, tz)))
    suggester = BatchSizeSuggester(
        current_batch_size=case["target"], min_batch_size=case["minimum"], sample_size=case["window"]
    )
    proxy = (AsyncBatchCache if asynchronous else BatchCache)(
        cache=backend, max_cache_size=case["capacity"], suggester=suggester, show_progress=False
    )
    for key in case["warm"]:
        backend[key] = key

    def mapper(keys):
        nonlocal clock
        calls.append(len(keys))
        clock += case["ticks"]
        if len(keys) > case["provider"]:
            response = httpx.Response(413, request=httpx.Request("POST", "https://example.invalid"))
            raise APIStatusError("too large", response=response, body=None)
        return keys if case["returned"] is None else [0] * case["returned"]

    async def async_mapper(keys):
        return mapper(keys)

    malformed = False
    try:
        if asynchronous:
            values = await proxy.map(case["inputs"], async_mapper)
        else:
            values = proxy.map(case["inputs"], mapper)
        assert values == case["inputs"]
    except ValueError as error:
        assert "same length" in str(error)
        malformed = True
    assert not proxy._inflight
    samples = [m.batch_size for m in suggester.samples]
    return {
        "calls": calls,
        "samples": samples,
        "target": suggester.suggest_batch_size(),
        "keys": backend.keys(),
        "error": malformed,
    }


@pytest.mark.asyncio
async def test_adaptive_against_lean(monkeypatch, contract_cases):
    for case in contract_cases["ADAPT"]:
        for asynchronous in (False, True):
            for create in (InMemoryCacheBackend, DuckDBCacheBackend.of):
                backend = create()
                try:
                    with monkeypatch.context() as patch:
                        actual = await _replay(case, backend, asynchronous, patch)
                    assert actual == case["expected"], (case["id"], asynchronous, type(backend).__name__)
                finally:
                    backend.close()
