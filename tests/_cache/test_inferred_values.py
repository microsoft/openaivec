import json
import subprocess
import sys
from contextlib import closing

import pytest
from pydantic import ValidationError

from openaivec._cache import AsyncBatchCache, BatchCache, DuckDBCacheBackend
from openaivec._schema.cache import _INFERRED_RECORD_PREFIX
from openaivec._schema.spec import FieldSpec, ObjectSpec, _build_model


def _review_model(detail_field):
    child = ObjectSpec(
        name="Detail",
        fields=[FieldSpec(name=detail_field, type="string", description="Text", nullable=True)],
    )
    return _build_model(
        ObjectSpec(
            name="Review",
            fields=[FieldSpec(name="details", type="object_array", description="Details", object_spec=child)],
        )
    )


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_nested_inferred_values_reopen_in_fresh_process(tmp_path, asynchronous):
    database = str(tmp_path / "inferred.duckdb")
    first, second = _review_model("summary"), _review_model("abstract")
    values = [first(details=[{"summary": None}]), second(details=[{"abstract": "日本語"}]), None]
    with closing(DuckDBCacheBackend.of(database)) as backend:
        backend["legacy"] = {"vector": [1.0, 2.0], "tuple": (True, None)}
        if asynchronous:
            cache = AsyncBatchCache(batch_size=0, cache=backend)

            async def submit(keys):
                assert keys == ["a", "b", "none"]
                return values

            result = await cache.map(["a", "b", "a", "none"], submit)
        else:
            cache = BatchCache(batch_size=0, cache=backend)
            result = cache.map(["a", "b", "a", "none"], lambda _: values)
        assert [x.model_dump() if x is not None else None for x in result] == [
            {"details": [{"summary": None}]},
            {"details": [{"abstract": "日本語"}]},
            {"details": [{"summary": None}]},
            None,
        ]

    script = """
import asyncio
import sys
from contextlib import closing

from openaivec._cache import AsyncBatchCache, BatchCache, DuckDBCacheBackend
from openaivec._schema import spec

def unexpected(keys):
    raise AssertionError(f'Unexpected cache misses: {keys}')

async def unexpected_async(keys):
    unexpected(keys)

with closing(DuckDBCacheBackend.of(sys.argv[1])) as backend:
    items = ['b', 'none', 'a', 'b']
    if sys.argv[2] == 'True':
        restored = asyncio.run(AsyncBatchCache(cache=backend).map(items, unexpected_async))
    else:
        restored = BatchCache(cache=backend).map(items, unexpected)
    a, none, b, duplicate = restored
    assert none is None
    assert type(a).__name__ == type(b).__name__ == 'Review'
    assert type(a) is not type(b) and duplicate is a
    assert type(a.details[0]).__name__ == type(b.details[0]).__name__ == 'Detail'
    assert a.model_dump() == {'details': [{'abstract': '日本語'}]}
    assert b.model_dump() == {'details': [{'summary': None}]}
    assert type(b.details[0]).model_fields['summary'].is_required()
    assert not hasattr(spec, 'Review') and not hasattr(spec, 'Detail')
    assert backend['legacy'] == {'vector': [1.0, 2.0], 'tuple': (True, None)}
"""
    proc = subprocess.run([sys.executable, "-c", script, database, str(asynchronous)], capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr.decode()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_inferred_serialization_failure_releases_reservations(tmp_path, asynchronous):
    model = _review_model("summary")
    valid = model(details=[{"summary": "ok"}])
    invalid = model.model_construct(details=[{"unexpected_field": "not valid"}])
    with closing(DuckDBCacheBackend.of(str(tmp_path / "failure.duckdb"))) as backend:
        if asynchronous:
            cache = AsyncBatchCache(batch_size=0, cache=backend)

            async def fail(_):
                return [valid, invalid]

            async def recover(_):
                return [valid, valid]

            with pytest.raises(ValidationError):
                await cache.map(["a", "b"], fail)
            assert not cache._inflight and not backend
            result = await cache.map(["a", "b"], recover)
        else:
            cache = BatchCache(batch_size=0, cache=backend)
            with pytest.raises(ValidationError):
                cache.map(["a", "b"], lambda _: [valid, invalid])
            assert not cache._inflight and not backend
            result = cache.map(["a", "b"], lambda _: [valid, valid])
        assert [value.model_dump() for value in result] == [valid.model_dump()] * 2


def test_inferred_records_against_lean(contract_cases):
    model = _review_model("summary")
    value = model(details=[{"summary": None}])
    with closing(DuckDBCacheBackend.of()) as backend:
        for case in contract_cases["INFERRED-CACHE"]:
            backend["a"] = value
            row = backend.conn.execute("SELECT value FROM openaivec_cache").fetchone()
            payload = json.loads(row[0][len(_INFERRED_RECORD_PREFIX) :])
            payload["version"] = case["version"]
            if case["schema"] != "current":
                payload["schema_digest"] = "incompatible"
            if case["value"] != "valid":
                payload["value"]["details"][0].clear()
            blob = _INFERRED_RECORD_PREFIX + json.dumps(payload).encode()
            backend.conn.execute("UPDATE openaivec_cache SET value = ?", [blob])
            if case["restored"]:
                assert backend["a"].model_dump() == value.model_dump()
            else:
                with pytest.raises(ValueError):
                    backend.get_many(["a"])
                with pytest.raises(ValueError):
                    backend.pop_oldest()
                assert "a" in backend
