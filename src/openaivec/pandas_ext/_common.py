"""Shared helpers for the pandas_ext package."""

import logging
from collections.abc import Hashable
from typing import Any, TypeVar, cast  # noqa: F401 – cast re-exported for sub-modules

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import NDArray
from pydantic import BaseModel

from openaivec._cache.proxy import DEFAULT_MANAGED_CACHE_SIZE  # noqa: F401
from openaivec._provider import CONTAINER

_LOGGER = logging.getLogger("openaivec.pandas_ext")

T = TypeVar("T")


def _df_rows_to_json_series(df: pd.DataFrame) -> pd.Series:
    """Return a Series of JSON strings representing DataFrame rows.

    Each call owns a cursor and a relation for the lifetime of the conversion.
    Original column names are JSON keys, never SQL identifiers.
    """
    with CONTAINER.resolve(duckdb.DuckDBPyConnection).cursor() as cursor:
        rows = cursor.from_df(df)
        names = [str(column) for column in df.columns]
        if len(set(names)) != len(names):
            # Keep DuckDB's disambiguation for otherwise identical JSON keys.
            names = rows.columns
        fields = []
        for position, name in enumerate(names, start=1):
            # DuckDB's #n refers to a column by position, even for case variants.
            fields.extend((duckdb.ConstantExpression(name), duckdb.SQLExpression(f"#{position}")))
        row_json = duckdb.FunctionExpression("json_object", *fields).alias("j")
        json_col = rows.select(row_json).fetchdf()["j"]
    return pd.Series(json_col.values, index=df.index, name="record")


def _embeddings_to_series(
    embeddings: list[NDArray[np.float32]],
    index: pd.Index,
    name: Hashable = None,
) -> pd.Series:
    """Build an Arrow-backed Series from a list of embedding vectors.

    Each element is stored as a ``pyarrow.FixedSizeListArray<float32>``
    so the Series can be passed to DuckDB / Parquet without conversion.

    Args:
        embeddings (list[NDArray[np.float32]]): Embedding vectors.
        index (pd.Index): Index to align with.
        name (Hashable): Series name.

    Returns:
        pandas.Series: Arrow-backed Series of fixed-size float32 lists.
    """
    if not embeddings:
        return pd.Series([], index=index, name=name, dtype=object)
    dim = len(embeddings[0])
    flat = np.concatenate(embeddings)
    arrow_arr = pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float32()), list_size=dim)
    return pd.Series(arrow_arr, index=index, name=name, dtype=pd.ArrowDtype(pa.list_(pa.float32(), dim)))


def _embedding_series_to_matrix(series: pd.Series) -> NDArray[np.floating]:
    """Return a floating-point matrix with one row per embedding.

    Keep float embeddings in their original precision. Promote integers
    before computing dot products so multiplication cannot wrap around.
    """
    if series.empty:
        return np.empty((0, 0), dtype=np.float32)
    if hasattr(series, "array") and hasattr(series.array, "_pa_array"):
        chunk = cast(Any, series.array)._pa_array.combine_chunks()
        if chunk.null_count:
            raise ValueError("Missing embedding vector")
        if not pa.types.is_fixed_size_list(chunk.type):
            lengths = chunk.value_lengths().to_numpy()
            if not np.all(lengths == lengths[0]):
                raise ValueError("Inconsistent embedding dimensions")
        matrix = chunk.flatten().to_numpy(zero_copy_only=False).reshape(len(chunk), -1)
    else:
        matrix = np.stack(series.tolist())
    if matrix.ndim != 2:
        raise ValueError("Expected one-dimensional embedding vectors")
    if np.issubdtype(matrix.dtype, np.integer) or matrix.dtype == np.bool_:
        return matrix.astype(np.float64)
    if not np.issubdtype(matrix.dtype, np.floating):
        raise TypeError("Expected numeric embedding vectors")
    return matrix


def _extract_value(x, series_name):
    """Return a homogeneous ``dict`` representation of any Series value.

    Args:
        x (Any): Single element taken from the Series.
        series_name (str): Name of the Series (used for logging).

    Returns:
        dict: A dictionary representation or an empty ``dict`` if ``x`` cannot
            be coerced.
    """
    if x is None:
        return {}
    elif isinstance(x, BaseModel):
        return x.model_dump()
    elif isinstance(x, dict):
        return x

    _LOGGER.warning(
        f"The value '{x}' in the series '{series_name}' is not a dict or BaseModel. Returning an empty dict."
    )
    return {}
