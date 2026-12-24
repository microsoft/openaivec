"""Measure embedding materialization in a fresh macOS or Linux process."""

import argparse
import gc
import json
import platform
import resource
import subprocess
import sys
from base64 import b64encode
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import version
from os import getpid
from typing import TypeVar

import httpx
import numpy as np
import pyarrow as pa
from openai import AsyncOpenAI, OpenAI

import openaivec

ROWS = 2048
UNIQUE = 512
DIMENSIONS = 1536
BATCH_SIZE = 128
BASE_URL = "https://embedding-benchmark.invalid/v1/"
_T = TypeVar("_T")


def _peak_kib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 if sys.platform == "darwin" else peak


def _measure(run: Callable[[], _T]) -> tuple[_T, dict[str, float]]:
    gc.collect()
    baseline = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(getpid())]))
    prior_peak = _peak_kib()
    result = run()
    peak = _peak_kib()
    return result, {
        "baseline_mib": baseline / 1024,
        "warmup_peak_mib": prior_peak / 1024,
        "peak_mib": peak / 1024,
        "additional_peak_mib": (peak - baseline) / 1024,
    }


def _check_vector(values: list[float], index: int) -> None:
    assert len(values) == DIMENSIONS
    assert values[0] == index and values[-1] == index + DIMENSIONS - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("polars", "duckdb"))
    route = parser.parse_args().route

    unique = [f"item-{i}" for i in range(UNIQUE)]
    warmup = "warmup"
    texts = unique * (ROWS // UNIQUE)
    template = np.arange(DIMENSIONS, dtype="<f4")
    vectors = {text: b64encode((template + i).tobytes()).decode() for i, text in enumerate([*unique, warmup])}
    requests: list[list[str]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/embeddings" and body["encoding_format"] == "base64"
        requested = body["input"]
        requests.append(requested)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": i, "embedding": vectors[text]} for i, text in enumerate(requested)
                ],
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            },
        )

    transport = httpx.MockTransport(reply)
    openaivec.set_embeddings_model("text-embedding-3-small")
    if route == "polars":
        import polars as pl

        import_module("openaivec.polars_ext")
        source = pl.DataFrame({"text": texts})
        with OpenAI(api_key="mock", base_url=BASE_URL, http_client=httpx.Client(transport=transport)) as client:
            openaivec.set_client(client)
            pl.DataFrame({"text": [warmup]}).ai.embeddings("text", output="vector", show_progress=False)
            result, rss = _measure(
                lambda: source.ai.embeddings("text", output="vector", batch_size=BATCH_SIZE, show_progress=False)
            )
        assert result.height == ROWS and result.schema["vector"] == pl.List(pl.Float32)
        for i in (0, UNIQUE, ROWS - 1):
            _check_vector(result[i, "vector"].to_list(), i % UNIQUE)
    else:
        import asyncio

        import duckdb

        from openaivec.duckdb_ext import embeddings_udf

        async_client = AsyncOpenAI(
            api_key="mock", base_url=BASE_URL, http_client=httpx.AsyncClient(transport=transport)
        )
        openaivec.set_async_client(async_client)
        try:
            with duckdb.connect(config={"threads": 1}) as connection:
                embeddings_udf(connection, "embed", batch_size=BATCH_SIZE, max_concurrency=1)
                connection.sql("SELECT embed('warmup')").to_arrow_table()
                connection.register("inputs", pa.table({"text": texts}))
                result, rss = _measure(lambda: connection.sql("SELECT embed(text) FROM inputs").to_arrow_table())
            assert result.num_rows == ROWS and result.column(0).type == pa.list_(pa.float32())
            for i in (0, UNIQUE, ROWS - 1):
                _check_vector(result.column(0)[i].as_py(), i % UNIQUE)
        finally:
            asyncio.run(async_client.close())

    assert requests == [[warmup], *(unique[i : i + BATCH_SIZE] for i in range(0, UNIQUE, BATCH_SIZE))]
    print(
        json.dumps(
            {
                "route": route,
                "platform": platform.platform(),
                "python": platform.python_version(),
                "versions": {package: version(package) for package in (route, "numpy", "pyarrow", "openai")},
                "requests": len(requests) - 1,
                **rss,
            }
        )
    )


if __name__ == "__main__":
    main()
