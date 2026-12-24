"""Build nullable embedding columns from float32 row buffers."""

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

__all__ = []


def _embedding_list_array(
    texts: list[str | None], vectors: list[NDArray[np.float32]], *, large_offsets: bool
) -> pa.ListArray | pa.LargeListArray:
    nulls = np.fromiter((text is None for text in texts), dtype=np.bool_, count=len(texts))
    count = len(texts) - np.count_nonzero(nulls)
    if len(vectors) != count:
        raise ValueError(f"Expected one result per non-null input ({count}), got {len(vectors)}")

    if not vectors:
        list_type = pa.large_list if large_offsets else pa.list_
        return pa.nulls(len(texts), type=list_type(pa.float32()))

    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    offsets[1:][~nulls] = [vector.size for vector in vectors]
    np.cumsum(offsets, out=offsets)
    arrow_offsets = pa.array(offsets, type=pa.int64() if large_offsets else pa.int32())
    values = pa.array(np.concatenate(vectors), type=pa.float32())
    list_array = pa.LargeListArray if large_offsets else pa.ListArray
    return list_array.from_arrays(arrow_offsets, values, mask=pa.array(nulls))
