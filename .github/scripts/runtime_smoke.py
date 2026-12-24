"""Exercise an installed openaivec distribution without provider credentials."""

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

__all__ = []


def _installed(*modules: ModuleType) -> None:
    for module in modules:
        origin = Path(module.__file__).resolve()
        assert origin.is_relative_to(Path(sys.prefix).resolve()), (module.__name__, origin)
        print(f"{module.__name__}: {origin}", flush=True)


def _core() -> None:
    import duckdb
    import pandas as pd
    import tiktoken
    from pydantic import BaseModel

    import openaivec
    from openaivec import duckdb_ext, pandas_ext
    from openaivec._cache import BatchCache, DuckDBCacheBackend
    from openaivec._provider import CONTAINER

    _installed(openaivec, duckdb_ext, pandas_ext)
    cache = BatchCache(batch_size=2)
    try:
        assert cache.map(["bb", "a", "bb"], lambda batch: [len(text) for text in batch]) == [2, 1, 2]
        assert cache.map(["a", "bb"], lambda batch: []) == [1, 2]
    finally:
        cache.close()

    encoding = tiktoken.Encoding(
        name="smoke-bytes",
        pat_str=r"(?s).+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    CONTAINER.register_instance(tiktoken.Encoding, encoding)
    texts = pd.Series(["a", "abc", ""], index=[3, 1, 3])
    counts = texts.ai.count_tokens()
    assert counts.tolist() == [1, 3, 0] and counts.index.equals(texts.index)

    class Row(BaseModel):
        size: int

    with duckdb.connect() as conn:
        conn.execute(duckdb_ext.pydantic_to_duckdb_ddl(Row, "smoke"))
        duckdb_ext.count_tokens_udf(conn, "smoke_tokens")
        conn.execute("INSERT INTO smoke SELECT smoke_tokens('abc')")
        result = conn.sql("SELECT size, smoke_tokens(NULL) AS null_count FROM smoke")
        assert result.fetchall() == [(3, None)] and list(map(str, result.types)) == ["INTEGER", "BIGINT"]

    backend = DuckDBCacheBackend.of()
    try:
        backend["key"] = [3]
        assert backend["key"] == [3]
    finally:
        backend.close()


def _polars() -> None:
    import polars as pl

    from openaivec import polars_ext

    _installed(polars_ext)
    result = pl.DataFrame({"text": [None]}).lazy().ai.collect_embeddings("text", output="vector")
    assert result.schema["vector"] == pl.List(pl.Float32)
    assert result["vector"].to_list() == [None]


def _spark() -> None:
    from pyspark.sql import SparkSession

    from openaivec import spark_ext

    _installed(spark_ext)
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (
        SparkSession.builder.master("local[1]")
        .appName("openaivec-minima")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        frame = spark.createDataFrame([([1.0, 0.0], [1.0, 0.0])], ["left", "right"])
        assert frame.select(spark_ext.similarity_udf()("left", "right")).collect()[0][0] == 1.0
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-version")
    parser.add_argument("--extra", choices=("polars", "spark"))
    args = parser.parse_args()
    installed = version("openaivec")
    print(f"Installed openaivec {installed}; DuckDB {version('duckdb')}", flush=True)
    if args.expected_version is not None and installed != args.expected_version:
        raise SystemExit(f"Expected openaivec {args.expected_version}, installed {installed}")
    _core()
    if args.extra == "polars":
        _polars()
    elif args.extra == "spark":
        _spark()


if __name__ == "__main__":
    main()
