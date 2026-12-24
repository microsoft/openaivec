"""Shared helpers for the pandas_ext package."""

import logging
from collections.abc import Hashable
from typing import TypeVar, cast  # noqa: F401 – cast re-exported for sub-modules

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
    """Extract a rectangular floating-point matrix without crossing row boundaries.

    A contiguous fixed-size Arrow float32 column can be used without copying.
    Integer values are widened before any dot products or norms are evaluated.

    Args:
        series (pd.Series): Series of embedding vectors.

    Returns:
        NDArray[np.floating]: 2D matrix of shape ``(n_rows, dim)``.
    """
    if series.empty:
        return np.empty((0, 0))

    array = series.array
    if isinstance(array, pd.arrays.ArrowExtensionArray):
        chunks = array.__arrow_array__()
        chunk = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
        if chunk.null_count:
            raise TypeError("Vector rows cannot be null.")
        if isinstance(chunk, pa.FixedSizeListArray):
            dim = chunk.type.list_size
        elif isinstance(chunk, (pa.ListArray, pa.LargeListArray)):
            lengths = np.diff(chunk.offsets.to_numpy())
            dim = int(lengths[0])
            if not np.all(lengths == dim):
                raise ValueError("Vector rows must have consistent dimensions.")
        else:
            raise TypeError("An Arrow vector column must contain lists.")
        flat = chunk.flatten()
        if flat.null_count:
            raise TypeError("Vector coordinates cannot be null.")
        matrix = flat.to_numpy(zero_copy_only=False).reshape(len(series), dim)
    else:
        rows = [np.asarray(row) for row in series]
        if any(row.dtype.kind not in "biuf" for row in rows):
            raise TypeError("Vector coordinates must be real numbers.")
        if any(row.ndim != 1 for row in rows):
            raise ValueError("Each vector row must be one-dimensional.")
        if any(row.size != rows[0].size for row in rows):
            raise ValueError("Vector rows must have consistent dimensions.")
        matrix = np.stack(rows)

    if matrix.dtype.kind in "biu":
        return matrix.astype(np.float64)
    if matrix.dtype.kind != "f":
        raise TypeError("Vector coordinates must be real numbers.")
    return matrix.astype(np.result_type(matrix.dtype, np.float32), copy=False)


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


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1


def _is_missing_scalar(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and bool(np.isnan(value)))


def _preserve_nullable_ints(values: list[object]) -> pd.api.extensions.ExtensionArray | list[int | None] | None:
    """Restore nullable integer arrays when DataFrame inference would coerce large ints to float64."""
    normalized: list[int | None] = []
    min_val: int | None = None
    max_val: int | None = None

    for value in values:
        if _is_missing_scalar(value):
            normalized.append(None)
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            return None
        ivalue = int(value)
        normalized.append(ivalue)
        min_val = ivalue if min_val is None else min(min_val, ivalue)
        max_val = ivalue if max_val is None else max(max_val, ivalue)

    if min_val is None or max_val is None:
        return None
    if min_val >= _INT64_MIN and max_val <= _INT64_MAX:
        return pd.array(normalized, dtype="Int64")
    if min_val >= 0 and max_val <= _UINT64_MAX:
        return pd.array(normalized, dtype="UInt64")
    return normalized
