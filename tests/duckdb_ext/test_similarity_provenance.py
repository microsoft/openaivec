"""Check the relation bound to each side of a DuckDB similarity search."""

import duckdb
import pytest

from openaivec.duckdb_ext import similarity_search


def _search(target, queries, targets, top_k):
    with duckdb.connect(":memory:") as conn:
        conn.execute("CREATE TABLE samples (text VARCHAR, embedding FLOAT[2])")
        # Matching the old internal projection makes accidental shadowing return plausible rows.
        table = "queries" if target == "main.queries" else target
        conn.execute(f'CREATE TABLE "{table}" (query_text VARCHAR, query_vector FLOAT[2])')
        conn.executemany("INSERT INTO samples VALUES (?, ?)", queries)
        if targets:
            conn.executemany(f'INSERT INTO "{table}" VALUES (?, ?)', targets)
        relation = similarity_search(
            conn,
            target,
            "samples",
            target_text_column="query_text",
            target_column="query_vector",
            top_k=top_k,
        )
        return relation.fetchall()


@pytest.mark.parametrize("target", ["queries", "QuErIeS", "main.queries"])
def test_similarity_target_named_queries(target):
    rows = _search(target, [("query", [1, 0])], [("correct_target", [0, 1])], 1)
    assert rows == [(1, "query", "correct_target", 0.0)]


def test_similarity_against_lean(contract_cases):
    for case in contract_cases["SIMILARITY"]:
        rows = _search(case["target"], case["queries"], case["targets"], case["k"])
        assert [list(row) for row in rows] == case["expected"], case["id"]
