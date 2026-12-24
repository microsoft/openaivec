# Polars extension

The Polars integration supports [Issue #294](https://github.com/microsoft/openaivec/issues/294):
batching, caching, and deduplication for `DataFrame` and `LazyFrame`.

## POLARS-006: Installation and namespace

Install with `pip install "openaivec[polars]"` or `uv add "openaivec[polars]"`.
The minimum supported Polars version is 1.32.3.
`import openaivec` does not require Polars and does not register `.ai`.
`from openaivec import polars_ext` registers `.ai` on `pl.DataFrame` and
`pl.LazyFrame` only. If either class already has an `.ai` namespace from
another extension, the import raises `RuntimeError` without replacing it or
registering the other class. Neither `pl.Expr` nor `pl.Series` is extended.

## POLARS-001: API and execution boundary

| `DataFrame` | `LazyFrame` |
| --- | --- |
| `.ai.responses(column, instructions, *, output, response_format=str, ...)` | `.ai.collect_responses(column, instructions, *, output, response_format=str, ...)` |
| `.ai.task(column, task, *, output, ...)` | `.ai.collect_task(column, task, *, output, ...)` |
| `.ai.embeddings(column, *, output, ...)` | `.ai.collect_embeddings(column, *, output, ...)` |

Every operation returns a new `pl.DataFrame`, keeping the original columns,
values, and row order and appending one output column at the end. For `LazyFrame`,
the original rows and columns are those produced by the plan. The operation
checks local arguments, calls `collect()` once, then applies the same processing
as for `DataFrame`. There is no conversion to pandas.

Filter and project before calling a `collect_*` method. Only the selected input
column's values are sent as row data. To use several columns, explicitly build a
string input column, for example with `pl.struct(...).struct.json_encode()`.
There is no inference UDF in the plan: `explain()` and `collect_schema()` do not
send inference API requests through this extension. A preprocessing failure
also sends no inference API requests through this extension. These guarantees
do not apply to Polars I/O or user-defined functions already in the plan.

```python
import polars as pl
from openaivec import polars_ext
from openaivec.task import nlp

reviews = pl.DataFrame({"review": ["Great camera", None, "Too heavy"], "published": [True, True, False]})
result = (
    reviews.lazy()
    .filter(pl.col("published"))
    .select("review")
    .ai.collect_task("review", nlp.sentiment_analysis(), output="sentiment", reasoning={"effort": "none"})
)
```

The operations are synchronous. Processing data that still does not fit in
memory after filtering and projection, asynchronous operations, multimodal
inputs, automatic schema inference, and persistent caches are out of scope.

## POLARS-002: Zero rows and null inputs

Only input `null` values are skipped. The result is restored at each original
row position with a `null` at every skipped position. Strings are not trimmed:
`""` and `" "` are distinct strings and neither is `null`. The embedding core
rejects an empty string or a token limit violation in its affected batch.
Earlier batches may already have sent requests.

Zero rows and all-`null` columns still go through argument and column checks.
With valid arguments, they produce a typed empty or all-`null` output column
without resolving an inference client.

## POLARS-003: Column and response types

`column` is one literal column name, not an expression, selector, or sequence.
Its dtype must be `String` or `Null`. A missing input column, an existing
`output` name (including the input column name), an unsupported dtype, or an
unsupported response format or field type is rejected before sending. An output
column never replaces an existing column. Missing names and collisions raise
`ValueError`; invalid argument types, dtypes, and response formats raise `TypeError`.

For `responses` and `task`, the response format `str` yields `String`,
including for `PreparedTask(..., response_format=str)`. A Pydantic `BaseModel`
subclass yields `Struct`. Struct fields use the response model's declared names
and declaration order, with values from validated attributes, not wire aliases
or serialized values. Fields with exclusion directives and recursive response
models are not supported. The same rules apply to nested fields.
Pydantic constraints such as `Annotated` metadata on a supported field type
do not change its Polars dtype.

| Field annotation | Polars dtype |
| --- | --- |
| `str` or a `Literal` of strings | `String` |
| `bool` | `Boolean` |
| `int` | `Int64` |
| `float` | `Float64` |
| `T \| None`, for a supported `T` | The dtype for `T`, allowing `null` |
| `list[T]`, for a supported `T` | `List` of the dtype for `T` |
| Nonrecursive Pydantic `BaseModel` subclass | `Struct` |

A `null` Struct is distinct from a valid Struct with all fields `null`. A value
that cannot be converted (for example an integer outside the `Int64` range)
raises an exception. Embeddings always use `List(Float32)`, including with zero
rows and regardless of vector dimension.

## POLARS-004: Cache, batching, and SDK options

Each operation that has non-`null` inputs uses one in-memory `BatchCache` and
delegates to `BatchResponses` or `BatchEmbeddings`. The cache is released even
on failure; operations never share it and never close the caller's client.
With `batch_size=1` and no retries, input `["b", null, "a", "b"]` sends `["b"]`
and then `["a"]` to a provider that maps `"b"` to `"B"` and `"a"` to `"A"`;
the output column contains `["B", null, "A", "B"]`. A batch can require more than one real
request because of provider limits or retries. There is no exactly-once
request guarantee.

| Option | Behavior |
| --- | --- |
| `batch_size=None` | Use core auto-tuning. Positive integers set a fixed batch size; nonpositive integers select all remaining inputs for one cache batch, subject to core request limits. |
| `show_progress=True` | Show progress only in notebook environments, like the pandas accessors. |
| `retry_policy=None` | Use the SDK's transport retries. An explicit `RetryPolicy` delegates retry handling to the core. |
| `max_validation_retries=3` | Additional validation corrections for `responses` and `task`; `0` disables corrections. |
| `limits=None` | For `embeddings`, use core defaults; pass an `EmbeddingLimits` for custom item and token limits. |
| Additional SDK keyword arguments | Pass options such as `reasoning` or `dimensions` to the corresponding SDK method, subject to the core's protected request fields. Provider-specific options are checked by the core or SDK when there is work. `multimodal` is not accepted. |

Client and model selection use the [shared authentication and configuration](../authentication.md).
See [model selection](../model-migration.md#choose-a-model-and-reasoning-setting) for public
OpenAI model IDs and compatible reasoning settings. For Azure OpenAI, use your Azure
deployment name rather than a public OpenAI model ID.

## POLARS-005: Result alignment and failure

The core must return exactly one result per non-`null` input, including
duplicate inputs. A short or long result raises `ValueError` before restoring
row positions. For `responses` and `task`, only a `None` result from the core
means no parsed response; its output is `null`. Transport errors, response ID
or count mismatches, and conversion errors propagate. No partial `DataFrame`
is returned. Requests already sent are not guaranteed to be cancelled.

## Glossary

| ID | Term | Meaning | Used in |
| --- | --- | --- | --- |
| P-01 | `DataFrame` | A materialized Polars table. Operations on it are eager and need no `collect()`. Every operation returns a `DataFrame`. | POLARS-001, 005, 006 |
| P-02 | `LazyFrame` | A Polars plan, not a materialized table or a deferred inference operation. | POLARS-001, 006 |
| P-03 | execution boundary | The point at which the extension has a materialized `DataFrame`. For `LazyFrame`, it is the return from `collect()`, before inference. | POLARS-001 |
| P-04 | input column | The single selected column, named by the literal `column` argument. Only its values are sent as row data. | POLARS-001 to 005 |
| P-05 | output column | The new final column named by `output`, never a replacement. | POLARS-001 to 005 |
| P-06 | row position | The ordinal position in the materialized `DataFrame`, not an ID or a position before filtering. | POLARS-001, 002, 005 |
| P-07 | zero rows | The table has no row positions; distinct from any table containing `null` values. | POLARS-002, 003 |
| P-08 | `null` | A missing Polars value at a row position, including a missing parent Struct. An all-`null` column may have a dtype other than `Null`; a non-`null` value is present. | POLARS-002 to 005 |
| P-09 | `Null` dtype | The Polars type whose only possible value is `null`; not a synonym for any nullable dtype. | POLARS-003 |
| P-10 | empty string (`""`) | A present `String` value with zero characters. | POLARS-002 |
| P-11 | response model | A Pydantic `BaseModel` subclass describing structured responses. Field annotations determine the Polars dtype. | POLARS-003 |
| P-12 | response format | The selected Python type: `str` or a response model. For `task` this comes from the `PreparedTask`. | POLARS-001, 003 |
| P-13 | `PreparedTask` | An immutable pair of instructions and a response format, supplied as `task`. | POLARS-001, 003 |
| P-14 | operation | One call of an extension method that waits for a materialized `DataFrame` or raises an exception. `LazyFrame` delays preprocessing, not the method's result. | POLARS-001, 004, 005 |
| P-15 | batch | A group of inputs managed by the core cache. Its size does not promise a single real request. | POLARS-002, 004 |
| P-16 | real request | One send to the provider, including sends caused by retries or provider-limit splits. | POLARS-004, 005 |
| P-17 | cache | The operation-owned in-memory `BatchCache` used for batching and deduplication. A persistent cache stores results across processes and is out of scope. | POLARS-001, 004 |
| P-18 | deduplication | Reuse for identical non-`null` strings within an operation; repeated row positions still each get an output. | POLARS-002, 004, 005 |
| P-19 | inference API | The configured Responses or Embeddings endpoint; excludes Polars I/O and functions in a lazy plan. | POLARS-001, 004 |
| P-20 | no parsed response | The core returns Python `None` for a non-`null` input; this is not an exception or an input `null`. | POLARS-005 |
| P-21 | dtype | A Polars column type. `String`, `Null`, `Boolean`, `Int64`, `Float64`, `Float32`, `List`, and `Struct` are Polars names, not Python annotations. | POLARS-002, 003 |
| P-22 | Struct field | A named value within a `Struct`; its name and type come from a declared response model field. | POLARS-003 |
| P-23 | `.ai` namespace | The class-level Polars extension name, installed on both frame classes or neither when a name conflicts. | POLARS-001, 006 |
| P-24 | response ID | The core's identifier for matching a provider response to a request input, not a row position. | POLARS-005 |
| P-25 | embedding | A numeric vector stored as `List(Float32)`. Dimension is the number of values in one vector, not part of its dtype. | POLARS-001 to 004 |
| P-26 | SDK option | A keyword argument forwarded to the SDK; transport retries, validation corrections, and request limits have separate controls. | POLARS-002, 004, 005 |
| P-27 | preprocessing | Polars plan operations before materialization, including filtering (selecting rows) and projection (selecting columns). | POLARS-001 |
| P-28 | wire alias | A name used by the SDK payload in place of a declared model attribute name. It is not the Struct field name. | POLARS-003 |
| P-29 | field annotation | A Python type in a response model declaration, mapped recursively to a Polars dtype. Exclusion directives that can suppress fields are rejected. | POLARS-003 |
| P-30 | result count | The number of values returned by the core, including no parsed responses. It must equal the number of non-`null` input values, including duplicates. | POLARS-002, 005 |
| P-31 | core | The shared openaivec batch wrappers and cache, distinct from both the Polars extension and the SDK. | POLARS-002, 004, 005 |
| P-32 | local argument checks | Checks that do not need a materialized `DataFrame`, such as name argument types and the response format. Column existence, collisions, and dtype also need the `DataFrame`. | POLARS-001 to 003 |
| P-33 | inference client | The configured SDK instance that sends requests to a provider using the configured model or deployment name. The extension does not resolve it without non-`null` inputs and never closes it. | POLARS-002, 004 |
| P-34 | request limit | A provider item or token bound applied by the core to requests, not a row count in the `DataFrame`. | POLARS-002, 004 |
| P-35 | transport retry | A retry of a real request after a retryable transport failure, distinct from a validation correction for a malformed response. | POLARS-004, 005 |
| P-36 | optional extra | The optional dependency set selected by `openaivec[polars]`; installing it alone does not register `.ai`. | POLARS-006 |
| P-37 | inference UDF | A user-defined function that would send inference requests from inside a Polars plan. This extension does not create one. | POLARS-001 |
| P-38 | public OpenAI model ID | A model identifier for the public OpenAI API; it does not establish availability in Azure or Fabric. | POLARS-004 |
| P-39 | Azure deployment name | The name of a deployment in the caller's Azure OpenAI resource. It is the model setting for Azure requests. | POLARS-004 |
| P-40 | validation correction | An additional Responses attempt prompted by a failed structured-output validation. It is not a transport retry. | POLARS-004 |
