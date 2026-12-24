# Numeric results and embedding ownership

The issues were reported at
[`58a5b54`](https://github.com/microsoft/openaivec/commit/58a5b54ddb1b41930806548838f732c047437e7b).
This specification covers pandas and Spark cosine similarity, Spark structured
output, and the direct sync and async embedding APIs. It does not cover
Polars or DuckDB column materialization ([#296](https://github.com/microsoft/openaivec/issues/296)).

## COSINE — Rectangular input and row alignment

For [#298](https://github.com/microsoft/openaivec/issues/298), pandas computes
cosine similarity for corresponding rows and preserves the pandas index. Arrow
fixed-size lists, Arrow variable-length lists, and ordinary vector columns have
the same row-boundary rules. Both columns must be rectangular with a common
dimension. A dimension mismatch or a numeric row that is not one-dimensional
raises `ValueError` before arithmetic. A nonnumeric or null row or coordinate
raises `TypeError`; a string in place of a row is a type error, not a dimension
mismatch. Integer coordinates use floating-point arithmetic before
multiplication. For example, `[100, 100]`
stored as `int8` compared with itself gives approximately `1`; `[1]` compared
with `[1, 1]` is rejected. Two empty columns give an empty result. Zero norm
produces `NaN`. Spark calls the same calculation and retains its `FloatType`
result; the pandas calculation accepts ordinary embedding `float32` vectors
without widening the fixed-size input buffer.

## SPARK_NUMERIC — Signed 64-bit integer and double fields

For [#299](https://github.com/microsoft/openaivec/issues/299), structured output
maps `int` to `LongType` and `float` to `DoubleType`, including values inside
array fields and nested structs. A signed 64-bit integer is accepted at both
endpoints, `-2**63` and `2**63 - 1`; an integer outside that interval raises
`ValueError` at the worker before Arrow serialization, identifying its field
path. Missing results contribute null values without changing other rows:
`2**53 + 1` stays exact beside a missing result, and `16777217.0` stays exact
with Arrow safety checks either enabled or disabled. The mapping does not
change the `FloatType` elements of an embedding array.

## EMBEDDING_RESULTS — Writable results with isolated storage

For [#301](https://github.com/microsoft/openaivec/issues/301), every direct
`create` result is a writable `float32` vector belonging to that input position.
Editing one result in place changes neither another result nor a subsequent
cache hit. For example, with inputs `[b, a, b]`, edit the first result and then
read `[b, a]`: only the edited result changes, and there is no second provider
request while both keys are cached. Input order, request deduplication, and
contiguous storage for each provider batch in the cache are unchanged.

## Verification boundaries

The Lean model computes exact integer moments for COSINE, proving shape
acceptance, row count, and zero-vector behavior. The pandas comparison applies
floating-point normalization to those moments; it does not prove a rounding
bound for arbitrary floating-point inputs. Offline pandas and Spark tests
separately check that nonnumeric rows are rejected with `TypeError`, outside
the integer model.

The SPARK_NUMERIC model checks signed 64-bit integer bounds and null handling,
and maps optional integers and arrays of doubles. Finite-value precision is verified through
the Arrow serializer and a local Spark worker, not by treating Lean integers
as an implementation of double arithmetic.

The EMBEDDING_RESULTS model assumes successful provider batches and retention
of requested cache keys until the next read. The sync and async comparisons
use a deterministic provider. Buffer ownership, memory use, and dtype are
checked in Python rather than inferred from the model.

## Glossary

| ID | Canonical term | Definition and boundary | Contract / implementation |
|---|---|---|---|
| NR-01 | cosine similarity | Dot product divided by the product of the two vector norms, evaluated for each pair of corresponding rows. The model's integer moments are the dot product and the squared norms. | COSINE; `moments`, `similarity`, `similarity_udf` |
| NR-02 | vector | One-dimensional sequence of real numeric coordinates; one vector occupies one row. A dimension counts its coordinates. | COSINE, EMBEDDING_RESULTS; `_embedding_series_to_matrix`, `create` |
| NR-03 | rectangular input | Only vectors, all with one common dimension across both columns. Correspondence is by position, not label. Empty input makes no dimension claim. | COSINE; `RectangularPair`, `_embedding_series_to_matrix`, `similarity` |
| NR-04 | Arrow list | Physical representation of a vector column: a fixed-size list has one declared width; a variable-length list uses offsets per row. Rows are never concatenated across those boundaries to create new vectors. | COSINE; `_embedding_series_to_matrix` |
| NR-05 | zero norm | The Euclidean length of either vector is zero. Its score is undefined and represented by the fixed literal `NaN`. | COSINE; `similarity` |
| NR-06 | pandas index | Labels, including duplicates, carried unchanged from input rows to output rows. | COSINE; `similarity` |
| NR-07 | structured output | Spark struct derived from a Pydantic response model, keeping its field names, order, and recursive field types. | SPARK_NUMERIC; `_pydantic_to_spark_schema` |
| NR-08 | signed 64-bit integer | Spark SQL `BIGINT`, written `LongType` in Python; inclusive bounds are `-2**63` and `2**63 - 1`. | SPARK_NUMERIC; `SignedLong`, `_python_type_to_spark` |
| NR-09 | double | A Python `float` stored as Spark SQL `DOUBLE` (`DoubleType`), as distinct from the 32-bit `FloatType` used by embedding arrays. | SPARK_NUMERIC; `_python_type_to_spark` |
| NR-10 | missing result | No parsed response for a position; each declared field in that struct has a null value. A present struct can also have individual null fields. | SPARK_NUMERIC; `responses_udf` |
| NR-11 | field path | Python field names separated by dots, with a zero-based array index in square brackets at each array boundary. | SPARK_NUMERIC; structured response worker |
| NR-12 | Arrow safety checks | Spark's optional Arrow conversion checks, run after worker validation. They do not determine the range or precision of supported values. | SPARK_NUMERIC; Arrow pandas UDF serializer |
| NR-13 | writable result | A direct embedding result with its own writable coordinate buffer. An in-place operation writes into that buffer. | EMBEDDING_RESULTS; both `create` methods |
| NR-14 | cache hit | Reuse of the stored vector for an input key, without a provider request for that key. The stored vector is not a writable result. | EMBEDDING_RESULTS; `BatchCache`, `AsyncBatchCache` |
| NR-15 | request deduplication | Only the first occurrence of an uncached key is requested; the public result still contains a vector at each input position. | EMBEDDING_RESULTS; `unseenKeys`, both `create` methods |
| NR-16 | provider batch | Group of unique embeddings returned by one provider request. Its cache rows remain views into one contiguous buffer. | EMBEDDING_RESULTS; `_as_float32_rows` |
| NR-17 | Spark worker | Python process that validates the structured output and serializes the declared fields to Arrow for Spark. | SPARK_NUMERIC; `responses_udf` |
| NR-18 | float32 embedding | Embedding vector with 32-bit floating-point coordinates; in Spark its elements have `FloatType`. This does not describe the precision of structured output fields. | COSINE, SPARK_NUMERIC, EMBEDDING_RESULTS; `_as_float32_rows`, `embeddings_udf` |
| NR-19 | null vector input | An absent vector row or coordinate, such as Python `None` or an Arrow null. It is rejected, unlike a present vector with zero norm. | COSINE; `_embedding_series_to_matrix` |

Code spellings, issue titles, storage type names (`int8`, `float32`) and API
names are fixed literals. Plurals and compound phrases such as "zero-vector
behavior" retain the definitions above.
