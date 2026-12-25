# Polars extension

The Polars integration supports [Issue #294](https://github.com/microsoft/openaivec/issues/294):
batching, caching, and deduplication for `DataFrame`, `LazyFrame`, `Series`, and `Expr`.

## POLARS-006: Installation and namespaces

Install the optional extra with `pip install "openaivec[polars]"` or `uv add "openaivec[polars]"`.
The minimum supported Polars version is 1.32.3.
`import openaivec` does not require Polars and does not register either namespace.
`from openaivec import polars_ext` checks and registers `.ai` and `.aio` on
`pl.DataFrame`, `pl.LazyFrame`, and `pl.Series` only. If an `.ai` namespace
conflict exists, the import raises `RuntimeError` without registering any names. If only
an `.aio` namespace conflict exists, the import issues a `RuntimeWarning` and
registers only `.ai` on all three classes. No existing `.aio` name is replaced,
and no new `.aio` name is registered. If the warning is treated as an error,
all namespaces remain unchanged. These six slots on `DataFrame`, `LazyFrame`,
and `Series` are the namespace contract checked by `formal/OpenAIVec/Polars.lean`.

`pl.Expr` additionally gets a synchronous `.ai` namespace with `responses`,
`task`, and `embeddings`. It is not part of the six-slot contract: if `pl.Expr.ai`
is already in use, the import issues a `RuntimeWarning` and does not overwrite
it, while the frame and `Series` namespaces are still registered. `pl.Expr.aio`
is never registered.

## POLARS-001: API and execution boundary

| `DataFrame` | `LazyFrame` | `Series` | `Expr` |
| --- | --- | --- | --- |
| `.ai.responses` | `.ai.collect_responses` | `.ai.responses` | `.ai.responses` |
| `.ai.task` | `.ai.collect_task` | `.ai.task` | `.ai.task` |
| `.ai.embeddings` | `.ai.collect_embeddings` | `.ai.embeddings` | `.ai.embeddings` |

Use `.ai` for synchronous calls. Use the same method names on `.aio` and
`await` the result for asynchronous calls on `DataFrame`, `LazyFrame`, and
`Series`; `Expr` has no `.aio` namespace. The `.aio` methods also accept
`max_concurrency`. See the [API reference](#api-reference) for signatures,
parameters, and return types.

Every frame operation returns a new `pl.DataFrame`, keeping the original columns,
values, and row order and appending one output column at the end. For `LazyFrame`,
the original rows and columns are those produced by the plan. The operation
checks local arguments, calls `collect()` once, then applies the same processing
as for `DataFrame`. Every `Series` operation returns a new `pl.Series` in the
original row order with the same batching, caching, null handling, and result
alignment rules. `output` names the output series and defaults to the input
series name. The input series is not changed. For asynchronous operations, local
argument checks precede worker submission. Frame or series preparation (including
`collect()`) and output construction run in a worker thread. Inference uses the
async SDK on the event loop. There is no conversion to pandas.

An `Expr` method returns a new `pl.Expr` built with `map_batches` that applies
the same `Series` processing to each evaluated series. Its output name follows
the input expression; use `alias()` to rename it. Local argument checks happen
when the expression is built, while input dtype checks and inference happen when
Polars evaluates it.

Filter and project before calling a `collect_*` method. Only the selected input
column's values are sent as row data. To use several columns, explicitly build a
string input column, for example with `pl.struct(...).struct.json_encode()`.
There is no inference UDF in the plan: `explain()` and `collect_schema()` do not
send inference API requests through this extension. A preprocessing failure
also sends no inference API requests through this extension. These guarantees
do not apply to Polars I/O or user-defined functions already in the plan.

`Expr.ai` is different: it intentionally creates a Python inference UDF inside
the plan via `map_batches`. Building the expression does not send API requests,
but evaluating it does. Polars may evaluate an expression in several chunks,
for example under streaming or chunked lazy execution, so `map_batches` can be
called more than once. Batching, caching, and deduplication are scoped to each
call, not shared across chunks; row order and null positions are preserved
within each call and therefore across the result. Use `DataFrame.ai` or
`LazyFrame.ai.collect_*` when a single operation-owned cache over all
materialized rows and no inference UDF in the plan are required.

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

Processing data that still does not fit in memory after filtering and projection,
multimodal inputs, automatic schema inference, and persistent caches are out of
scope.

## POLARS-002: Zero rows and null inputs

Only input `null` values are skipped. The result is restored at each original
row position with a `null` at every skipped position. Strings are not trimmed:
the empty string (`""`) and `" "` are distinct and neither is `null`. The embedding core
rejects an empty string or a token limit violation in its affected batch.
Earlier batches may already have sent requests.

Zero rows and all-`null` inputs still go through local argument checks and input
dtype checks, as well as column name checks for frames. With valid inputs and
arguments, they produce a typed empty or all-`null` output column or output
series without resolving an inference client.

## POLARS-003: Column and response types

For frames, `column` is one literal column name, not an expression, selector, or
sequence. Its dtype must be `String` or `Null`. A missing input column, an existing
`output` name (including the input column name), an unsupported dtype, or an
unsupported response format or field type is rejected before sending. An output
column never replaces an existing column. Missing names and collisions raise
`ValueError`; invalid argument types, dtypes, and response formats raise `TypeError`.
For `Series`, the input series itself must have `String` or `Null` dtype.
Passing `column` raises `TypeError`. `output` is an optional string naming the
output series, not an output column: it may be empty or match the input series name.
For `Expr`, the evaluated series must have `String` or `Null` dtype; passing
`column` or `output` as an SDK keyword argument raises `TypeError` because the
expression itself selects the input and `alias()` names the result.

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
rows and regardless of vector dimension. They are assembled from a
[typed value buffer](embeddings.md#embed-column-001-polars-and-duckdb-output-columns).

## POLARS-004: Cache, batching, and SDK options

Each operation that has non-`null` inputs uses one in-memory cache: `BatchCache`
with `BatchResponses` or `BatchEmbeddings` for `.ai`, and `AsyncBatchCache`
with `AsyncBatchResponses` or `AsyncBatchEmbeddings` for `.aio`. The cache is
released even on failure or cancellation; operations never share it and never
close the inference client. With `batch_size=1` and no retries, synchronous
input `["b", null, "a", "b"]` sends `["b"]` and then `["a"]` to a provider that
maps `"b"` to `"B"` and `"a"` to `"A"`; the output column or output series contains
`["B", null, "A", "B"]`. A batch can require more than one real request because
of provider limits or retries. There is no exactly-once request guarantee.

For `Expr.ai`, each `map_batches` call has its own cache, so duplicates in
different chunks are not deduplicated across chunks.

| Option | Behavior |
| --- | --- |
| `batch_size=None` | Use core auto-tuning. Positive integers set a fixed batch size; nonpositive integers select all remaining inputs for one cache batch, subject to core request limits. Booleans are not accepted. |
| `max_concurrency=8` | `.aio` only. A positive integer (not a boolean). Invalid types raise `TypeError`; zero or negative values raise `ValueError`. This local argument check runs even for zero rows or all-`null` inputs. |
| `show_progress=True` | Show progress only in notebook environments, like the pandas accessors. |
| `retry_policy=None` | Use the SDK's transport retries. An explicit `RetryPolicy` delegates retry handling to the core. |
| `max_validation_retries=3` | Additional validation corrections for `responses` and `task`. Use a nonnegative integer (not a boolean); `0` disables corrections. |
| `limits=None` | For `embeddings`, use core defaults; pass an `EmbeddingLimits` for custom item and token limits. |
| Additional SDK keyword arguments | Pass options such as `reasoning` or `dimensions` to the corresponding SDK method, subject to the core's protected request fields. Provider-specific options are checked by the core or SDK when there is work. `multimodal` is not accepted. |

For `.aio`, local argument checks include a shallow copy of the `extra_body`
mapping and the Responses `text` mapping before worker submission.

Client and model selection use the [shared authentication and configuration](../authentication.md).
`.aio` uses the configured async client (`set_async_client`), independently of
the synchronous client.
See [model selection](../model-migration.md#choose-a-model-and-reasoning-setting) for public
OpenAI model IDs and compatible reasoning settings. For Azure OpenAI, use your Azure
deployment name rather than a public OpenAI model ID.

## POLARS-005: Result alignment and failure

The core must return exactly one result per non-`null` input, including
duplicate inputs. A mismatched result count raises `ValueError` before restoring
row positions. For `responses` and `task`, only a `None` result from the core
means no parsed response; its output is `null`. Transport errors, response ID
or count mismatches, and conversion errors propagate. No partial `DataFrame`
or `Series` is returned, and an `Expr` evaluation propagates the failure instead
of returning a partial result. Requests already sent are not guaranteed to be cancelled.

## POLARS-007: Asynchronous concurrency and cancellation

`.aio` is available on `DataFrame`, `LazyFrame`, and `Series`, not `Expr`.
`max_concurrency` caps in-flight requests within one `.aio` operation, not
across operations. It is separate from `batch_size`: several batches can
overlap, but one batch may send sequential requests because of provider limits
or retries. There is no rate limit on requests or tokens per minute.

For `batch_size=1`, `max_concurrency=2`, and no retries or provider splits,
input `["b", null, "a", "b", "c"]` has three unique inputs. If the first two
requests are blocked, the third waits for a slot. Concurrent requests need not
reach the provider in input order. Even if `"a"` and `"c"` complete before `"b"`,
results are restored to row positions as
`["B", null, "A", "B", "C"]`. Completion order does not determine row order.

```python
async def summarize(reviews: pl.LazyFrame) -> pl.DataFrame:
    return await reviews.filter(pl.col("published")).select("review").aio.collect_responses(
        "review", "Summarize in a sentence.", output="summary",
        batch_size=16, max_concurrency=4, reasoning={"effort": "none"},
    )
```

An unhandled batch failure stops queued batches and cancels and drains other
batch workers. On caller cancellation, the operation stops queued work once
it observes cancellation, drains its workers, releases the cache, and propagates
cancellation rather than returning a partial `DataFrame` or `Series`. Work
already sent to the provider and local frame or series work already running in
a worker thread are not guaranteed to stop. If cancellation occurs during
preparation, including `collect()`, there is no subsequent inference for that
operation.

## Eager examples

After [configuring an inference client](../authentication.md), use a Pydantic
response model to add a `Struct` column to a materialized `DataFrame`:

```python
import polars as pl
from pydantic import BaseModel
from openaivec import polars_ext


class ReviewSummary(BaseModel):
    summary: str


reviews = pl.DataFrame({"review": ["Great camera", None]})
summaries = reviews.ai.responses(
    "review", "Summarize this review.", output="analysis",
    response_format=ReviewSummary, reasoning={"effort": "none"},
)
```

In an async program, await `.aio.embeddings` to add a `List(Float32)` column:

```python
async def embed_reviews(reviews: pl.DataFrame) -> pl.DataFrame:
    return await reviews.aio.embeddings(
        "review", output="embedding", batch_size=32, max_concurrency=4,
    )
```

`Series` uses the same operations without a `column` argument. `output` sets the
output series name; omit it to use the input series name:

```python
words = pl.Series("word", ["cat", None, "dog"])
translated = words.ai.responses("Translate to French", output="translated", reasoning={"effort": "none"})
```

```python
async def embed_words(words: pl.Series) -> pl.Series:
    return await words.aio.embeddings(output="embedding", batch_size=32, max_concurrency=4)
```

An `Expr` keeps the input expression's name; use `alias()` to rename the result:

```python
translated = reviews.select(
    pl.col("review").ai.responses("Translate to French").alias("translation")
)
```

Omit `output` on expressions; `output` and `column` are not accepted as keyword
arguments. Prefer `DataFrame.ai` or `LazyFrame.ai.collect_*` when deduplication
across the whole input matters.

## API reference

### `DataFrame.ai`

::: openaivec.polars_ext._DataFrameAI
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [responses, task, embeddings]

### `LazyFrame.ai`

::: openaivec.polars_ext._LazyFrameAI
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [collect_responses, collect_task, collect_embeddings]

### `DataFrame.aio`

::: openaivec.polars_ext._DataFrameAIO
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [responses, task, embeddings]

### `LazyFrame.aio`

::: openaivec.polars_ext._LazyFrameAIO
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [collect_responses, collect_task, collect_embeddings]

### `Series.ai`

::: openaivec.polars_ext._SeriesAI
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [responses, task, embeddings]

### `Series.aio`

::: openaivec.polars_ext._SeriesAIO
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [responses, task, embeddings]

### `Expr.ai`

::: openaivec.polars_ext._ExprAI
    options:
      heading_level: 4
      show_root_heading: false
      show_root_toc_entry: false
      show_category_heading: false
      show_bases: false
      show_source: false
      members: [responses, task, embeddings]

## Glossary

| ID | Term | Meaning | Used in |
| --- | --- | --- | --- |
| P-01 | `DataFrame` | A materialized Polars table. Extension operations on it return a new `DataFrame` and need no `collect()`. | POLARS-001, 005, 006, 007 |
| P-02 | `LazyFrame` | A Polars plan, not a materialized table or a deferred inference operation. | POLARS-001, 006 |
| P-03 | execution boundary | The point at which the extension has materialized row data for inference. For `LazyFrame`, it is the return from `collect()`. | POLARS-001 |
| P-04 | input column | The single selected frame column, named by the literal `column` argument. Only its values are sent as row data. `Series` takes no `column` argument. | POLARS-001 to 005 |
| P-05 | output column | A frame operation's new final column named by `output`, never a replacement. Distinct from an output series. | POLARS-001 to 005 |
| P-06 | row position | The ordinal position in the materialized frame or input series, not an ID or a position before filtering. | POLARS-001, 002, 005, 007 |
| P-07 | zero rows | The input has no row positions; distinct from an input containing only `null` values. | POLARS-002, 003 |
| P-08 | `null` | A missing Polars value at a row position, including a missing parent Struct. An all-`null` column may have a dtype other than `Null`; a non-`null` value is present. | POLARS-002 to 005 |
| P-09 | `Null` dtype | The Polars type whose only possible value is `null`; not a synonym for any nullable dtype. | POLARS-003 |
| P-10 | empty string (`""`) | A present `String` value with zero characters. | POLARS-002 |
| P-11 | response model | A Pydantic `BaseModel` subclass describing structured responses. Field annotations determine the Polars dtype. | POLARS-003 |
| P-12 | response format | The selected Python type: `str` or a response model. For `task` this comes from the `PreparedTask`. | POLARS-001, 003 |
| P-13 | `PreparedTask` | An immutable pair of instructions and a response format, supplied as `task`. | POLARS-001, 003 |
| P-14 | operation | One synchronous call or awaited asynchronous call of an extension method. On success a frame operation returns a materialized `DataFrame`, and a `Series` operation returns an output series. `LazyFrame` delays preprocessing, not the method's result. | POLARS-001, 004, 005, 007 |
| P-15 | batch | A group of inputs managed by the core cache. Its size does not promise a single real request. | POLARS-002, 004 |
| P-16 | real request | One send to the provider, including sends caused by retries or provider-limit splits. | POLARS-004, 005 |
| P-17 | cache | The operation-owned in-memory `BatchCache` or `AsyncBatchCache` used for batching and deduplication. A persistent cache stores results across processes and is out of scope. | POLARS-001, 004, 007 |
| P-18 | deduplication | Reuse for identical non-`null` strings within an operation; repeated row positions still each get an output. | POLARS-002, 004, 005 |
| P-19 | inference API | The configured Responses or Embeddings endpoint; excludes Polars I/O and functions in a lazy plan. | POLARS-001, 004 |
| P-20 | no parsed response | The core returns Python `None` for a non-`null` input; this is not an exception or an input `null`. | POLARS-005 |
| P-21 | dtype | A Polars column, series, or field type. `String`, `Null`, `Boolean`, `Int64`, `Float64`, `Float32`, `List`, and `Struct` are Polars names, not Python annotations. | POLARS-002, 003 |
| P-22 | Struct field | A named value within a `Struct`; its name and type come from a declared response model field. | POLARS-003 |
| P-23 | `.ai` namespace | The class-level Polars extension name for synchronous calls, installed on `DataFrame`, `LazyFrame`, and `Series`, and on `Expr` when free. A conflict on `DataFrame`, `LazyFrame`, or `Series` prevents import; a conflict on `Expr` warns and skips only the `Expr` namespace. | POLARS-001, 006 |
| P-24 | response ID | The core's identifier for matching a provider response to a request input, not a row position. | POLARS-005 |
| P-25 | embedding | A numeric vector stored as `List(Float32)`. Dimension is the number of values in one vector, not part of its dtype. See [E-02](embeddings.md#glossary-for-output-columns) for the typed value buffer. | POLARS-001 to 004; EMBED-COLUMN-001 |
| P-26 | SDK option | A keyword argument forwarded to the SDK; transport retries, validation corrections, and request limits have separate controls. The `extra_body` and Responses `text` mappings are copied during local argument checks. | POLARS-002, 004, 005 |
| P-27 | preprocessing | Polars plan operations before materialization, including filtering (selecting rows) and projection (selecting columns). | POLARS-001 |
| P-28 | wire alias | A name used by the SDK payload in place of a declared model attribute name. It is not the Struct field name. | POLARS-003 |
| P-29 | field annotation | A Python type in a response model declaration, mapped recursively to a Polars dtype. Exclusion directives that can suppress fields are rejected. | POLARS-003 |
| P-30 | result count | The number of values returned by the core, including no parsed responses. It must equal the number of non-`null` input values, including duplicates. | POLARS-002, 005 |
| P-31 | core | The shared openaivec batch wrappers and cache, distinct from both the Polars extension and the SDK. | POLARS-002, 004, 005 |
| P-32 | local argument checks | Checks before preparing the input, such as name argument types, the response format, and SDK options. For `.aio` they run before worker submission. Column existence, column collisions, and input dtype are checked during preparation. | POLARS-001 to 004 |
| P-33 | inference client | The configured SDK instance that sends requests to a provider using the configured model or deployment name. The extension does not resolve it without non-`null` inputs and never closes it. | POLARS-002, 004 |
| P-34 | request limit | A provider item or token bound applied by the core to requests, not a count of the input row positions. | POLARS-002, 004 |
| P-35 | transport retry | A retry of a real request after a retryable transport failure, distinct from a validation correction for a malformed response. | POLARS-004, 005 |
| P-36 | optional extra | The optional dependency set selected by `openaivec[polars]`; installing it alone does not register either namespace. | POLARS-006 |
| P-37 | inference UDF | A user-defined function that sends inference requests from inside a Polars plan. Frame and `Series` accessors do not create one; `Expr.ai` creates one with `map_batches`. | POLARS-001 |
| P-38 | public OpenAI model ID | A model identifier for the public OpenAI API; it does not establish availability in Azure or Fabric. | POLARS-004 |
| P-39 | Azure deployment name | The name of a deployment in the caller's Azure OpenAI resource. It is the model setting for Azure requests. | POLARS-004 |
| P-40 | validation correction | An additional Responses attempt prompted by a failed structured-output validation. It is not a transport retry. | POLARS-004 |
| P-41 | `.aio` namespace | The class-level Polars extension name for asynchronous calls. If any of `DataFrame`, `LazyFrame`, or `Series` already uses that name, this extension does not install it on any of them. | POLARS-001, 004, 006, 007 |
| P-42 | `max_concurrency` | The per-operation upper bound on the number of in-flight requests for `.aio`. It is a positive integer, not a boolean or a rate limit, and is independent of request size. | POLARS-001, 004, 007 |
| P-43 | in-flight request | A real request whose send has started and not yet finished or been cancelled locally. Each batch worker keeps its slot during SDK retry backoff. | POLARS-007 |
| P-44 | event loop | The caller's asyncio scheduler on which asynchronous inference and batch workers run. | POLARS-001, 007 |
| P-45 | worker thread | A thread used for frame or series preparation and output construction so these do not run directly on the event loop. It does not send inference requests. | POLARS-001, 007 |
| P-46 | cancellation | The caller stops awaiting the asynchronous operation by cancelling its task. This stops local pending work, not necessarily processing already started on another thread or at the provider. | POLARS-004, 005, 007 |
| P-47 | batch worker | An asyncio task of the core that processes cache batches. Draining means waiting for it to terminate before the operation exits. It is not a worker thread. | POLARS-007 |
| P-48 | queued batch | A batch waiting for a batch worker or a slot, not yet admitted for inference. | POLARS-007 |
| P-49 | slot | Capacity for one batch's sequential inference work within `max_concurrency`. | POLARS-007 |
| P-50 | completion order | The order in which requests finish, distinct from the order in which they reach the provider and from the row order of the result. | POLARS-007 |
| P-51 | namespace conflict | The `.ai` or `.aio` name is already present on at least one of `DataFrame`, `LazyFrame`, or `Series`, or `.ai` is already present on `Expr`. Existing names are never overwritten. A frame, lazy, or series `.ai` conflict takes priority over an `.aio` conflict; an `Expr` `.ai` conflict warns and skips the `Expr` namespace. | POLARS-006 |
| P-52 | rate limit | A bound on requests or tokens during a period, such as a minute, not a bound on in-flight requests. | POLARS-007 |
| P-53 | batch failure | An error the core does not recover from within a batch. It is distinct from a request that succeeds after a retry, no parsed response, and caller cancellation. | POLARS-007 |
| P-54 | `Series` | A materialized, named sequence of Polars values. An input series is the receiver of the operation; its values and name are unchanged. | POLARS-001 to 007 |
| P-55 | output series | A new `Series` in the input series' row order. Its name is `output` when that is a string (including `""`) or the input series name when `output` is `None`. It is not appended to a frame. | POLARS-001 to 005, 007 |
| P-56 | `RuntimeWarning` | The Python warning category used for an `.aio` conflict without an `.ai` conflict. If raised as an error, it aborts the import before registration. | POLARS-006 |
| P-57 | frame | Shorthand for `DataFrame` or `LazyFrame`, not `Series`. A frame operation always returns a materialized `DataFrame` on success. | POLARS-001 to 003, 007 |
| P-58 | protected request field | A field controlled by the core, such as `input` or `model`, that callers cannot replace through SDK options or `extra_body`. | POLARS-004 |
| P-59 | preparation | Local work between local argument checks and inference. It materializes a lazy plan, checks the input dtype and frame column names as applicable, and gathers input values. For `.aio` this work runs in a worker thread. | POLARS-001, 007 |
| P-60 | `batch_size` | A cache batch setting, not a request limit. `None` enables auto-tuning; a positive integer fixes the size; a nonpositive integer selects all remaining inputs, subject to core request limits. Booleans are not integers for this setting. | POLARS-004, 007 |
| P-61 | `show_progress` | A boolean switch for the progress display. The display appears only in a notebook environment with `show_progress=True`. | POLARS-004 |
| P-62 | `Expr` | A Polars expression that produces an output column when evaluated in `select` or `with_columns`. `Expr.ai` runs inference as a Python UDF via `map_batches` and has no `.aio` counterpart. | POLARS-001, 003 to 006 |
| P-63 | chunked evaluation | Splitting an expression's input into multiple `map_batches` calls during one query, for example under streaming execution. Each `Expr.ai` call has its own cache, so deduplication does not span chunks. | POLARS-001, 004 |
