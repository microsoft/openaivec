"""Row conversion must preserve data and isolate overlapping DataFrame calls."""

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Event

import duckdb
import pandas as pd
import pytest

from openaivec import pandas_ext
from openaivec.pandas_ext._common import _df_rows_to_json_series


def _overlap(monkeypatch, a, b):
    """Bind A, bind B, read and close A, then read B using real DuckDB."""
    bound_a, bound_b, done_a = Event(), Event(), Event()

    def pause_after_bind(bind):
        def wrapped(*args, **kwargs):
            result = bind(*args, **kwargs)
            if not bound_a.is_set():
                bound_a.set()
                assert bound_b.wait(timeout=10)
            else:
                bound_b.set()
                assert done_a.wait(timeout=10)
            return result

        return wrapped

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        # Exercise the original shared-view failure as well as the relation path.
        for name in ("register", "from_df"):
            bind = getattr(duckdb.DuckDBPyConnection, name)
            patch.setattr(duckdb.DuckDBPyConnection, name, pause_after_bind(bind))
        left = pool.submit(_df_rows_to_json_series, a)
        assert bound_a.wait(timeout=10)
        right = pool.submit(_df_rows_to_json_series, b)
        try:
            first = left.result(timeout=10)
        finally:
            done_a.set()
        return first, right.result(timeout=10)


def test_concurrent_row_conversion(monkeypatch):
    a = pd.DataFrame({"example": ["A"]}, index=["row-A"])
    b = pd.DataFrame({"example": ["B"]}, index=["row-B"])
    left, right = _overlap(monkeypatch, a, b)
    assert left.map(json.loads).to_dict() == {"row-A": {"example": "A"}}
    assert right.map(json.loads).to_dict() == {"row-B": {"example": "B"}}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_columns_do_not_shadow_row(monkeypatch, asynchronous):
    def echo(self, **kwargs):
        return self._obj

    async def async_echo(self, **kwargs):
        return self._obj

    monkeypatch.setattr(pandas_ext.OpenAIVecSeriesAccessor, "responses_with_cache", echo)
    monkeypatch.setattr(pandas_ext.AsyncOpenAIVecSeriesAccessor, "responses_with_cache", async_echo)
    frame = pd.DataFrame(
        {
            "__openaivec_input": ["first", "second"],
            "__OPENAIVEC_INPUT": [None, "other"],
            "select": [Decimal("12.34"), None],
            'x."y': [pd.Timestamp("2026-01-01"), None],
        },
        index=[2, 2],
    )
    original = frame.copy()
    result = await frame.aio.responses("echo") if asynchronous else frame.ai.responses("echo")
    assert result.name == "record"
    pd.testing.assert_index_equal(result.index, frame.index)
    pd.testing.assert_frame_equal(frame, original)
    assert result.map(json.loads).tolist() == [
        {"__openaivec_input": "first", "__OPENAIVEC_INPUT": None, "select": 12.34, 'x."y': "2026-01-01 00:00:00"},
        {"__openaivec_input": "second", "__OPENAIVEC_INPUT": "other", "select": None, 'x."y': None},
    ]


def test_repeated_columns_keep_distinct_values():
    frame = pd.DataFrame([["one", "two"]], columns=["value", "value"])
    assert json.loads(_df_rows_to_json_series(frame).iloc[0]) == {"value": "one", "value_1": "two"}


def test_rows_against_lean(monkeypatch, contract_cases):
    def pairs(items):
        return [list(pair) for pair in items]

    for case in contract_cases["ROWS"]:
        frames = [
            pd.DataFrame([dict(fields) for _, fields in rows], index=[index for index, _ in rows])
            for rows in case["inputs"]
        ]
        actual = [
            [[index, json.loads(row, object_pairs_hook=pairs)] for index, row in series.items()]
            for series in _overlap(monkeypatch, *frames)
        ]
        assert actual == case["expected"], case["id"]
