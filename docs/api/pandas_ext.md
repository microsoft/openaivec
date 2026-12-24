# Pandas Extension

## Row alignment and return types

Import `openaivec.pandas_ext` to register the `.ai` and `.aio` accessors.
`responses`, `task`, and `parse` return one result per input position and
preserve the original index, including duplicate labels. Series methods pass
individual text values. DataFrame methods serialize the complete row to JSON
without including its index, and return a Series named `record`. A missing
parsed response occupies its original position.

`Series.ai.embeddings()` and `await Series.aio.embeddings()` return
Arrow-backed fixed-size lists of `float32` values. An empty input returns an
empty object-dtype Series. Embeddings require non-empty text per input.
`Series.ai.count_tokens()` requires text and uses the configured tokenizer.
`DataFrame.ai.similarity(left, right)` computes cosine similarity per row,
preserving the index. Both columns must contain one-dimensional numeric vectors
with the same number of coordinates in every row, including when stored as Arrow
fixed-size or variable-length lists. Dimensions that do not match raise
`ValueError`. The result is empty for empty input and `NaN` for a pair with a
zero-norm vector. Integer inputs are promoted to floating point before arithmetic.

`Series.ai.extract()` expands dicts and Pydantic models into columns and
preserves the index. If the Series name is not `None`, each field name is
prefixed with the name and an underscore, including names like `0` and `""`.
A missing result contributes an empty record. `DataFrame.ai.extract(column)`
replaces the selected column with those fields while keeping the other columns.

`DataFrame.aio.assign()` evaluates assignments in keyword order, awaiting
callable results when needed. Later assignments can use earlier columns.

## Filling missing values

`df.ai.fillna("column")` and `await df.aio.fillna("column")` fill only missing
cells and preserve index labels, including duplicate labels. The target name must
identify a single column. The accessors prepare the few-shot task locally by
default. The task requires at least one nonmissing value in the target column.
It uses up to eight deterministically sampled examples by default, with
at most 6,000 characters and an estimated 1,500 tokens of example content,
including the example formatting allowance. The sampler skips duplicate
input/output examples and candidates that would exceed either budget. If no
examples fit, the task uses zero-shot instructions. Each example and runtime
input is a complete JSON row with the target value set to null. The response
has a single `output` field. A null `output` or an absent parsed response leaves
the cell missing. A column with no missing values requires no task or model call.

For optional LLM prompt refinement, prepare the task explicitly with
`openaivec.task.table.fillna(df, "column", improve_prompt=True)` before
executing it with `df[df["column"].isna()].ai.task(task)` or awaiting
`df[df["column"].isna()].aio.task(task)`. Refinement is synchronous, opt-in,
and uses the same bounded examples. It requires at least one example that fits.
When applying the task results yourself, assign by **row position** so nonmissing
rows sharing an index label keep their values.

For explicitly managed `responses_with_cache`, `task_with_cache`, or
`parse_with_cache` calls, include `None` in the cache's value type: a response
without a parsed result is cached as `None` by both sync and async accessors.
`parse_with_cache` scopes both cached results and in-flight work to the resolved
schema, effective extraction instructions, Responses model name and multimodal
mode. Old unscoped entries are not reused. Equivalent inference results share
extraction work; inference itself may still run. With a DuckDB cache, generated
models from schema inference can be reused after reopening the database.
Each Pydantic result has independent field data and copyable private state,
including nested models and containers. References shared by field values and
private attributes stay shared within one result. Copying does not rerun
validation or custom `model_post_init` hooks.
An unlocked `threading.Lock` stored directly in a
`PrivateAttr(default_factory=threading.Lock)` is replaced with a fresh lock in
that result's private state. Held locks and any other values that cannot be
deep-copied raise an error instead of being reset. Use a memory cache for
locks: explicit model classes and instances must be picklable for DuckDB
persistence. Use separate caches if you change the provider, request options,
or custom model validation code.
For `responses_with_cache` and `task_with_cache`, reuse a cache only with the
same operation configuration. Clear explicitly managed caches when finished.

## Configuration

::: openaivec.pandas_ext._config

## Series Accessor (`.ai`)

::: openaivec.pandas_ext._series_sync.OpenAIVecSeriesAccessor

## DataFrame Accessor (`.ai`)

::: openaivec.pandas_ext._dataframe_sync.OpenAIVecDataFrameAccessor

## Async Series Accessor (`.aio`)

::: openaivec.pandas_ext._series_async.AsyncOpenAIVecSeriesAccessor

## Async DataFrame Accessor (`.aio`)

::: openaivec.pandas_ext._dataframe_async.AsyncOpenAIVecDataFrameAccessor
