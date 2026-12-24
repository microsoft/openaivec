# Embedding Request Limits

`BatchEmbeddings` and `AsyncBatchEmbeddings` split cache batches into requests
with at most **2,048 inputs**, **8,192 tokens per input**, and **300,000 total
tokens**. These defaults match the
[OpenAI Embeddings contract](https://developers.openai.com/api/reference/resources/embeddings/methods/create).

`batch_size=None` still enables adaptive batching. Positive sizes remain cache
chunk sizes, and nonpositive sizes still select all unique inputs at the cache
layer. In every mode the embedding layer may split that chunk further. These
limits do not constrain generic `BatchCache` use. Splits retain input order,
deduplication, and the existing concurrency bound; responses are ordered by
their SDK `index` before caching. Each request must return exactly one result
per index from zero through the last input position. Missing, duplicate, or
unexpected indices raise `ValueError`.

Empty strings or a single input exceeding either token limit raise `ValueError`
before sending any requests for the affected cache chunk. Text is never
silently truncated. Earlier chunks in a long operation may already have run.

For a compatible provider with different limits, pass `limits=EmbeddingLimits(...)`
to either core factory or constructor, pandas `.ai` / `.aio` `embeddings()` or
`embeddings_with_cache()`, or Spark/DuckDB `embeddings_udf()`. All numeric limits
must be positive integers. This option is not sent to the SDK as an API parameter.

```python
from openaivec import BatchEmbeddings, EmbeddingLimits

limits = EmbeddingLimits(
    max_inputs=512,
    max_input_tokens=4096,
    max_request_tokens=100000,
    encoding_name="cl100k_base",
)
embedder = BatchEmbeddings.of(client, "my-embedding-deployment", limits=limits)
```

By default, token counting uses tiktoken's model encoding. Unknown deployment
names use `cl100k_base`, shared by the supported OpenAI embedding models. Custom
providers must specify the correct encoding and limits; these local checks do
not replace provider quotas or rate limits.

## EMBED-COLUMN-001: Polars and DuckDB output columns

[Issue #296](https://github.com/microsoft/openaivec/issues/296) applies to Polars
embedding accessors (sync and async) and DuckDB's `embeddings_udf` Arrow UDF.
The output column or output series retains one row per input position, with
`List(Float32)` in Polars and `FLOAT[]` in DuckDB, including zero-row and
all-null results.

The adapters build the output column from a typed value buffer, row offsets,
and row validity. They do not build a Python list of floats for each output
row. Batching and deduplication are unchanged: duplicate inputs still get
their own output positions, and cache hits still need no new embedding request.
The value buffer still stores each output row's values. This does not change
the provider payload or the pandas and Spark adapters.

For example, if the core supplies `[2, -3]` for `"b"` and `[1]` for `"a"` in
separate batches, input `["b", null, "a", "b"]` yields
`[[2, -3], null, [1], [2, -3]]`, not a compacted or deduplicated output column.
A present zero-length vector is `[]`, not `null`, even though its offsets
are equal. With no present inputs, no embedding requests are sent.

### Glossary for output columns

| ID | Term | Meaning | Used in |
| --- | --- | --- | --- |
| E-01 | output column | One nullable list per input position, with 32-bit floating-point elements. `List(Float32)` and `FLOAT[]` are the respective public type names. A Polars `Series` operation returns the corresponding output series directly. | EMBED-COLUMN-001; [P-55](polars_ext.md#glossary) |
| E-02 | typed value buffer | Contiguous float32 values for the output column, excluding null rows. Duplicates are stored at each output position. | EMBED-COLUMN-001; `packFrom` |
| E-03 | row offsets | Boundaries in the typed value buffer; the difference between adjacent offsets is the number of values in that row. | EMBED-COLUMN-001; `packFrom` |
| E-04 | row validity | Whether a row is present. `null` denotes absence in the examples; it is distinct from a present zero-length vector and from zero input rows. | EMBED-COLUMN-001; `readFrom` |
| E-05 | batching | Grouping inputs for embedding requests; follows the existing cache and provider limits. | EMBED-COLUMN-001; [request limits](#embedding-request-limits) |
| E-06 | deduplication | Reusing an embedding for identical present inputs within the existing cache scope, independently of how many output rows use it. | EMBED-COLUMN-001 |
| E-07 | Arrow UDF | DuckDB's function that receives batches of column data rather than one callback per row. | EMBED-COLUMN-001 |
| E-08 | embedding accessor | A Polars `.ai` or `.aio` method on `DataFrame`, `LazyFrame`, or `Series`. A frame operation returns a materialized `DataFrame`; a `Series` operation returns a `Series`. | EMBED-COLUMN-001; [Polars API](polars_ext.md) |
| E-09 | Python list of floats | Per-row Python objects representing individual floating-point elements; excluded at output column construction, not at the provider boundary. | EMBED-COLUMN-001 |
| E-10 | core | The batched embedding wrapper and cache that supply in-order embedding results to an adapter. An embedding is the numeric vector for one present input. | EMBED-COLUMN-001 |
| E-11 | provider payload | The embedding request and reply data at the SDK boundary, not the output column. | EMBED-COLUMN-001 |
| E-12 | input position | The ordinal of a row in the materialized Polars frame or input series, or the DuckDB input batch, even when multiple rows have the same input value. | EMBED-COLUMN-001 |

::: openaivec.EmbeddingLimits

::: openaivec.BatchEmbeddings

::: openaivec.AsyncBatchEmbeddings

## Ownership of returned vectors

Each `BatchEmbeddings.create()` or `AsyncBatchEmbeddings.create()` result
contains one independently writable NumPy `float32` vector per input position.
In-place edits do not affect duplicate rows, other vectors, or later cache hits.
The cache still stores contiguous provider batches and deduplicates requests.
The returned vectors use separate storage: their coordinate buffers occupy
`4 * rows * dimensions` bytes, in addition to the cached vectors and NumPy
array headers.
