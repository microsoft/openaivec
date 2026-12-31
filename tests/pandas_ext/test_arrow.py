"""pandas Arrow embedding conversion and DuckDB interoperability tests."""

from decimal import Decimal
from math import sqrt

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from openaivec import pandas_ext  # noqa: F401

# ---------------------------------------------------------------------------
# Arrow embedding edge cases
# ---------------------------------------------------------------------------


class TestArrowEmbeddings:
    def test_embeddings_to_series_creates_arrow_dtype(self):

        from openaivec.pandas_ext._common import _embeddings_to_series

        vecs = [np.array([1.0, 2.0], dtype=np.float32), np.array([3.0, 4.0], dtype=np.float32)]
        s = _embeddings_to_series(vecs, index=pd.RangeIndex(2))
        assert "pyarrow" in str(s.dtype) or "arrow" in str(s.dtype).lower()
        assert len(s) == 2

    def test_embeddings_to_series_empty(self):

        from openaivec.pandas_ext._common import _embeddings_to_series

        s = _embeddings_to_series([], index=pd.RangeIndex(0))
        assert len(s) == 0

    def test_embedding_series_to_matrix_arrow(self):

        from openaivec.pandas_ext._common import _embedding_series_to_matrix, _embeddings_to_series

        vecs = [np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32)]
        s = _embeddings_to_series(vecs, index=pd.RangeIndex(2))
        matrix = _embedding_series_to_matrix(s)
        assert matrix.shape == (2, 3)
        assert matrix.dtype == np.float32
        flat = s.array.__arrow_array__().chunk(0).flatten().to_numpy(zero_copy_only=True)
        assert np.shares_memory(matrix, flat)
        np.testing.assert_array_almost_equal(matrix[0], [1.0, 0.0, 0.0])

    def test_embedding_series_to_matrix_object(self):

        from openaivec.pandas_ext._common import _embedding_series_to_matrix

        s = pd.Series([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
        matrix = _embedding_series_to_matrix(s)
        assert matrix.shape == (2, 2)

    def test_similarity_with_arrow_embeddings(self):

        from openaivec.pandas_ext._common import _embeddings_to_series

        v1 = [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
        v2 = [np.array([1.0, 0.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32)]
        idx = pd.RangeIndex(2)
        df = pd.DataFrame({"a": _embeddings_to_series(v1, index=idx), "b": _embeddings_to_series(v2, index=idx)})
        sim = df.ai.similarity("a", "b")
        assert len(sim) == 2
        assert sim.iloc[0] == pytest.approx(1.0, abs=1e-5)
        assert sim.iloc[1] == pytest.approx(0.0, abs=1e-5)

    def test_arrow_embeddings_to_duckdb(self):

        from openaivec.pandas_ext._common import _embeddings_to_series

        vecs = [np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([0.7, 0.7, 0.0], dtype=np.float32)]
        s = _embeddings_to_series(vecs, index=pd.RangeIndex(2))
        emb_df = pd.DataFrame({"text": ["a", "b"], "emb": s})  # noqa: F841 — referenced by DuckDB SQL

        conn = duckdb.connect(":memory:")
        result = conn.sql("SELECT text, list_cosine_similarity(emb, [1,0,0]::FLOAT[3]) AS sim FROM emb_df").df()
        assert result.iloc[0]["sim"] == pytest.approx(1.0, abs=1e-5)
        conn.close()


@pytest.mark.parametrize("left_arrow", [False, True])
@pytest.mark.parametrize("right_arrow", [False, True])
@pytest.mark.parametrize(("dtype", "value"), [("int8", 100), ("int64", 2**62)])
def test_similarity_widens_before_multiplying_integers(left_arrow, right_arrow, dtype, value):
    vector = np.array([value, value], dtype=dtype)
    arrow_dtype = pd.ArrowDtype(pa.list_(pa.from_numpy_dtype(vector.dtype), 2))
    left = pd.Series([vector], dtype=arrow_dtype if left_arrow else object)
    right = pd.Series([vector], dtype=arrow_dtype if right_arrow else object)

    scores = pd.DataFrame({"a": left, "b": right}).ai.similarity("a", "b")

    assert scores.tolist() == pytest.approx([1.0])


@pytest.mark.parametrize(
    ("arrow_type", "scale"),
    [
        (pa.list_(pa.decimal128(10, 2), 2), Decimal("0.01")),
        (pa.list_(pa.decimal256(60, 2)), Decimal("1e50")),
        (pa.large_list(pa.decimal256(60, 50)), Decimal("1e-50")),
    ],
)
def test_similarity_with_arrow_decimal_vectors(arrow_type, scale):
    index = pd.Index([7, 7, 2], name="original")
    vector = [3 * scale, 4 * scale]
    rows = pa.array([[0, 0], vector, vector, [0, 0]], type=arrow_type).slice(1)
    left = pd.Series(rows, index=index, dtype=pd.ArrowDtype(arrow_type))
    frame = pd.DataFrame({"a": left, "b": [[1, 0], [-3, -4], [1, 0]]})

    scores = frame.ai.similarity("a", "b")

    pd.testing.assert_series_equal(scores, pd.Series([0.6, -1.0, np.nan], index=index, name="similarity"))


@pytest.mark.parametrize("left_arrow", [False, True])
@pytest.mark.parametrize("right_arrow", [False, True])
def test_similarity_rejects_broadcastable_dimensions(left_arrow, right_arrow):
    left = pd.Series([[1]], dtype=pd.ArrowDtype(pa.list_(pa.float32(), 1)) if left_arrow else object)
    right = pd.Series([[1, 1]], dtype=pd.ArrowDtype(pa.list_(pa.float32(), 2)) if right_arrow else object)
    with pytest.raises(ValueError, match="dimension"):
        pd.DataFrame({"a": left, "b": right}).ai.similarity("a", "b")


def test_similarity_rejects_ragged_arrow_rows_even_when_flat_size_matches():
    dtype = pd.ArrowDtype(pa.list_(pa.float32()))
    left = pd.Series([[1], [0, 0, 1]], dtype=dtype)
    right = pd.Series([[1, 0], [0, 1]], dtype=dtype)
    with pytest.raises(ValueError, match="dimension"):
        pd.DataFrame({"a": left, "b": right}).ai.similarity("a", "b")


@pytest.mark.parametrize("bad_row", [1, [[1, 2]], [[1, 2], [3, 4]]])
def test_similarity_rejects_nonvector_rows(bad_row):
    with pytest.raises(ValueError, match="one-dimensional"):
        pd.DataFrame({"a": [bad_row], "b": [[1, 2]]}).ai.similarity("a", "b")


@pytest.mark.parametrize("arrow_type", [pa.list_(pa.float32(), 2), pa.list_(pa.float32()), pa.large_list(pa.float32())])
def test_similarity_respects_sliced_arrow_offsets_and_zero_norm(arrow_type):
    index = pd.Index([7, 7, 2], name="original")
    left = pa.array([[9, 9], [1, 0], [0, 1], [0, 0], [9, 9]], type=arrow_type).slice(1, 3)
    right = pa.array([[1, 0], [0, -1], [1, 0]], type=arrow_type)
    frame = pd.DataFrame(
        {
            "a": pd.Series(left, index=index, dtype=pd.ArrowDtype(arrow_type)),
            "b": pd.Series(right, index=index, dtype=pd.ArrowDtype(arrow_type)),
        }
    )

    scores = frame.ai.similarity("a", "b")

    pd.testing.assert_index_equal(scores.index, index)
    np.testing.assert_allclose(scores.to_numpy(), [1.0, -1.0, np.nan])


@pytest.mark.parametrize("dtype", [object, pd.ArrowDtype(pa.list_(pa.float32(), 2))])
def test_similarity_of_empty_columns_preserves_index(dtype):
    index = pd.Index([], dtype="int64", name="original")
    frame = pd.DataFrame({"a": pd.Series(index=index, dtype=dtype), "b": pd.Series(index=index, dtype=dtype)})
    pd.testing.assert_series_equal(
        frame.ai.similarity("a", "b"), pd.Series(index=index, dtype=float, name="similarity")
    )


def test_cosine_against_lean(contract_cases):
    for case in contract_cases["COSINE"]:
        storage = case["storage"]
        index = pd.Index([i // 2 for i in range(len(case["left"]))], dtype="int64", name="rows")

        def column(rows):
            if storage == "int8":
                return pd.Series([np.asarray(row, dtype=np.int8) for row in rows], index=index, dtype=object)
            arrow_type = pa.list_(pa.float32(), 2) if storage == "fixed" else pa.list_(pa.float32())
            return pd.Series(rows, index=index, dtype=pd.ArrowDtype(arrow_type))

        frame = pd.DataFrame({"a": column(case["left"]), "b": column(case["right"])})
        expected = case["expected"]
        if expected is None:
            with pytest.raises(ValueError, match="dimension"):
                frame.ai.similarity("a", "b")
            continue

        observed = frame.ai.similarity("a", "b")
        pd.testing.assert_index_equal(observed.index, index)
        scores = []
        for moments in expected:
            if moments is None:
                scores.append(np.nan)
            else:
                dot, (left_squared, right_squared) = moments
                scores.append(dot / sqrt(left_squared * right_squared))
        np.testing.assert_allclose(observed.to_numpy(), scores, rtol=1e-6, err_msg=case["id"])


@pytest.mark.parametrize("arrow", [False, True])
@pytest.mark.parametrize(("a", "b"), [(1e20, 1e20), (1e-25, 1e-25), (1e20, 1e-25)])
def test_similarity_preserves_float32_direction_at_extreme_scales(arrow, a, b):
    dtype = pd.ArrowDtype(pa.list_(pa.float32(), 2)) if arrow else object
    left = pd.Series(list(np.array([[a, a]] * 3, dtype=np.float32)), dtype=dtype)
    right = pd.Series(list(np.array([[b, b], [-b, -b], [b, -b]], dtype=np.float32)), dtype=dtype)

    with np.errstate(over="raise", under="raise"):
        scores = pd.DataFrame({"a": left, "b": right}).ai.similarity("a", "b")

    assert scores.tolist() == pytest.approx([1.0, -1.0, 0.0])


def test_similarity_mixed_scales_preserves_inputs_and_zero_norm():
    rows = np.array([[0, 0], [1e-25, 0], [0, 1e20], [1, 0]], dtype=np.float32)
    original = rows.copy()
    left = pd.Series(list(rows))
    right = pd.Series([np.array([1.0, 0.0], dtype=np.float32)] * len(rows))
    scores = pd.DataFrame({"a": left, "b": right}).ai.similarity("a", "b")

    assert np.isnan(scores.iloc[0])
    assert scores.iloc[1:].tolist() == pytest.approx([1, 0, 1])
    np.testing.assert_array_equal(rows, original)
