"""Register ``.ai`` and ``.aio`` operations on Polars DataFrame, LazyFrame, Series, and Expr."""

from asyncio import to_thread
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from inspect import getattr_static
from types import UnionType
from typing import Annotated, Any, Literal, TypeVar, Union, get_args, get_origin
from warnings import warn

import numpy as np
import polars as pl
from numpy.typing import NDArray
from polars.datatypes import DataTypeClass
from pydantic import BaseModel

from openaivec._cache import AsyncBatchCache, BatchCache
from openaivec._cache.proxy import DEFAULT_MANAGED_CACHE_SIZE
from openaivec._embedding_arrow import _embedding_list_array
from openaivec._embeddings import AsyncBatchEmbeddings, BatchEmbeddings, EmbeddingLimits
from openaivec._model import PreparedTask
from openaivec._payload import _request_options
from openaivec._provider import get_async_client, get_client, get_embeddings_model, get_responses_model
from openaivec._responses import AsyncBatchResponses, BatchResponses
from openaivec._retry import RetryPolicy

__all__ = []

_Response = TypeVar("_Response", bound=str | BaseModel)
_Result = TypeVar("_Result")
_ResponseValue = str | BaseModel | None


def _struct_dtype(model: type[BaseModel], parents: frozenset[type[BaseModel]]) -> pl.Struct:
    if model in parents:
        raise TypeError(f"Polars cannot use recursive response model {model.__name__}")
    model.model_rebuild()
    parents = parents | {model}
    fields = []
    for name, field in model.model_fields.items():
        path = f"{model.__name__}.{name}"
        if field.exclude or getattr(field, "exclude_if", None) is not None:
            raise TypeError(f"Polars cannot use excluded field {path}")
        fields.append(pl.Field(name, _field_dtype(field.annotation, parents, path)))
    return pl.Struct(fields)


def _field_dtype(annotation: object, parents: frozenset[type[BaseModel]], path: str) -> pl.DataType:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _field_dtype(args[0], parents, path)
    if origin in (Union, UnionType) and len(args) == 2 and type(None) in args:
        return _field_dtype(next(arg for arg in args if arg is not type(None)), parents, path)
    if origin is list and len(args) == 1:
        return pl.List(_field_dtype(args[0], parents, path))
    if annotation is str or (origin is Literal and args and all(isinstance(arg, str) for arg in args)):
        return pl.String()
    if annotation is bool:
        return pl.Boolean()
    if annotation is int:
        return pl.Int64()
    if annotation is float:
        return pl.Float64()
    if isinstance(annotation, type) and annotation is not BaseModel and issubclass(annotation, BaseModel):
        return _struct_dtype(annotation, parents)
    raise TypeError(f"Unsupported Polars field type for {path}: {annotation!r}")


def _response_dtype(response_format: type[str] | type[BaseModel]) -> pl.DataType:
    if response_format is str:
        return pl.String()
    if (
        isinstance(response_format, type)
        and response_format is not BaseModel
        and issubclass(response_format, BaseModel)
    ):
        return _struct_dtype(response_format, frozenset())
    raise TypeError("Polars response format must be str or a Pydantic BaseModel subclass")


def _response_value(value: object, dtype: pl.DataType | DataTypeClass) -> object:
    if value is None:
        return None
    if isinstance(dtype, pl.Struct):
        if not isinstance(value, BaseModel):
            raise TypeError("Polars Struct output requires a validated Pydantic model")
        return {field.name: _response_value(getattr(value, field.name), field.dtype) for field in dtype.fields}
    if isinstance(dtype, pl.List):
        if not isinstance(value, list):
            raise TypeError("Polars List field requires a list")
        return [_response_value(item, dtype.inner) for item in value]
    if dtype == pl.Int64 and isinstance(value, int) and not -(2**63) <= value < 2**63:
        raise OverflowError("Polars response integer is outside the Int64 range")
    return value


def _validate_options(
    column: str,
    output: str,
    batch_size: int | None,
    show_progress: bool,
    retry_policy: RetryPolicy | None,
    api_kwargs: dict[str, Any],
    *,
    responses: bool,
) -> dict[str, Any]:
    if not isinstance(column, str):
        raise TypeError("column must be a literal string column name")
    if not isinstance(output, str):
        raise TypeError("output must be a string column name")
    if batch_size is not None and (not isinstance(batch_size, int) or isinstance(batch_size, bool)):
        raise TypeError("batch_size must be an integer or None")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a bool")
    if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
        raise TypeError("retry_policy must be a RetryPolicy or None")
    if "multimodal" in api_kwargs:
        raise TypeError("Polars operations accept text inputs only; multimodal is not supported")
    return _request_options(api_kwargs, responses=responses)


def _validate_response_args(
    instructions: str, response_format: type[str] | type[BaseModel], max_validation_retries: int
) -> pl.DataType:
    if not isinstance(instructions, str):
        raise TypeError("instructions must be a string")
    if not isinstance(max_validation_retries, int) or isinstance(max_validation_retries, bool):
        raise TypeError("max_validation_retries must be an integer")
    if max_validation_retries < 0:
        raise ValueError("max_validation_retries must be >= 0")
    return _response_dtype(response_format)


def _task_args(task: PreparedTask[_Response]) -> tuple[str, type[_Response]]:
    if not isinstance(task, PreparedTask):
        raise TypeError("task must be a PreparedTask")
    return task.instructions, task.response_format


def _embedding_limits(limits: EmbeddingLimits | None) -> EmbeddingLimits:
    if limits is None:
        return EmbeddingLimits()
    if not isinstance(limits, EmbeddingLimits):
        raise TypeError("limits must be an EmbeddingLimits or None")
    return limits


def _validate_concurrency(max_concurrency: int) -> None:
    if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool):
        raise TypeError("max_concurrency must be an integer")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")


@dataclass(frozen=True)
class _PreparedFrame:
    frame: pl.DataFrame
    values: list[str | None]
    texts: list[str]

    def append(
        self, output: str, dtype: pl.DataType, results: list[_Result], convert: Callable[[_Result], object]
    ) -> pl.DataFrame:
        if len(results) != len(self.texts):
            raise ValueError(f"Expected one result per non-null input ({len(self.texts)}), got {len(results)}")
        ordered = iter(results)
        aligned = [None if value is None else convert(next(ordered)) for value in self.values]
        return self.frame.hstack([pl.Series(output, aligned, dtype=dtype, strict=True)])

    def append_embeddings(self, output: str, results: list[NDArray[np.float32]]) -> pl.DataFrame:
        column = _embedding_list_array(self.values, results, large_offsets=True)
        return self.frame.hstack([pl.Series(output, column)])


@dataclass(frozen=True)
class _FrameOperations:
    _source: pl.DataFrame | pl.LazyFrame | pl.Series

    def _prepare(self, column: str, output: str) -> _PreparedFrame:
        if isinstance(self._source, pl.Series):
            frame = _series_frame(self._source)
        elif isinstance(self._source, pl.LazyFrame):
            frame = self._source.collect()
        else:
            frame = self._source
        if column not in frame.columns:
            raise ValueError(f"Polars input column {column!r} is missing")
        if output in frame.columns:
            raise ValueError(f"Polars output column {output!r} already exists")
        source = frame.get_column(column)
        if source.dtype not in (pl.String, pl.Null):
            raise TypeError(f"Polars input column {column!r} must have String or Null dtype, got {source.dtype}")

        values: list[str | None] = source.to_list()
        return _PreparedFrame(frame, values, [value for value in values if value is not None])


@dataclass(frozen=True)
class _SyncFrameOperations(_FrameOperations):
    def _append(
        self,
        column: str,
        output: str,
        dtype: pl.DataType,
        infer: Callable[[list[str]], list[_Result]],
        convert: Callable[[_Result], object],
    ) -> pl.DataFrame:
        prepared = self._prepare(column, output)
        results = infer(prepared.texts) if prepared.texts else []
        return prepared.append(output, dtype, results, convert)

    def _responses(
        self,
        column: str,
        instructions: str,
        *,
        output: str,
        response_format: type[str] | type[BaseModel] = str,
        batch_size: int | None = None,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.DataFrame:
        """Append text or structured responses for one text column.

        Null inputs and ``None`` results from the Responses core produce null
        outputs. Zero rows or all-null inputs still produce a typed output
        column without resolving a client.

        Args:
            column (str): Literal name of a String or Null input column.
            instructions (str): System instructions for the Responses API.
            output (str): Name of the new column; it must not exist.
            response_format (type[str] | type[BaseModel]): Text or a supported Pydantic response model.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.DataFrame: A new frame in the original row order, with an appended
                String column for ``str`` or Struct column for a response model.

        Raises:
            TypeError: If argument types, the input dtype, or the response format are unsupported.
            ValueError: If the input column is missing, the output exists, or the
                validation retry count is negative.
        """
        options = _validate_options(column, output, batch_size, show_progress, retry_policy, api_kwargs, responses=True)
        dtype = _validate_response_args(instructions, response_format, max_validation_retries)

        def infer(texts: list[str]) -> list[_ResponseValue]:
            cache = BatchCache[str, _ResponseValue](
                batch_size=batch_size, show_progress=show_progress, max_cache_size=DEFAULT_MANAGED_CACHE_SIZE
            )
            try:
                return BatchResponses(
                    client=get_client(),
                    model_name=get_responses_model(),
                    system_message=instructions,
                    response_format=response_format,
                    cache=cache,
                    max_validation_retries=max_validation_retries,
                    retry_policy=retry_policy,
                    api_kwargs=options,
                ).parse(texts)
            finally:
                cache.close()

        return self._append(column, output, dtype, infer, lambda value: _response_value(value, dtype))

    def _task(
        self,
        column: str,
        task: PreparedTask[_Response],
        *,
        output: str,
        batch_size: int | None = None,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.DataFrame:
        """Append responses using a prepared task's instructions and format.

        Null inputs and ``None`` results from the Responses core produce null
        outputs. No inference client is resolved for zero rows or all-null inputs.

        Args:
            column (str): Literal name of a String or Null input column.
            task (PreparedTask): Instructions and response format for this operation.
            output (str): Name of the new column; it must not exist.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.DataFrame: A new frame in the original row order, with an appended
                String or Struct column determined by the task's response format.

        Raises:
            TypeError: If argument types, the input dtype, or the task's response format are unsupported.
            ValueError: If the input column is missing, the output exists, or the
                validation retry count is negative.
        """
        instructions, response_format = _task_args(task)
        return self._responses(
            column,
            instructions,
            output=output,
            response_format=response_format,
            batch_size=batch_size,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            **api_kwargs,
        )

    def _embeddings(
        self,
        column: str,
        *,
        output: str,
        batch_size: int | None = None,
        show_progress: bool = True,
        limits: EmbeddingLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.DataFrame:
        """Append float32 embeddings for one text column.

        Null inputs produce null outputs. Zero rows or all-null inputs still
        produce a typed output column without resolving a client. The
        embedding core rejects empty strings instead of treating them as nulls.

        Args:
            column (str): Literal name of a String or Null input column.
            output (str): Name of the new column; it must not exist.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            limits (EmbeddingLimits | None): Provider item and token limits; None uses core defaults.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Embeddings SDK options, such as ``dimensions``.

        Returns:
            pl.DataFrame: A new frame in the original row order, with an appended
                List(Float32) column regardless of embedding dimension.

        Raises:
            TypeError: If argument types or the input dtype are unsupported.
            ValueError: If the input column is missing, the output exists, or
                an input is empty or exceeds its effective token limit.
        """
        options = _validate_options(
            column, output, batch_size, show_progress, retry_policy, api_kwargs, responses=False
        )
        effective_limits = _embedding_limits(limits)

        def infer(texts: list[str]) -> list[NDArray[np.float32]]:
            cache = BatchCache[str, NDArray[np.float32]](
                batch_size=batch_size, show_progress=show_progress, max_cache_size=DEFAULT_MANAGED_CACHE_SIZE
            )
            try:
                return BatchEmbeddings(
                    client=get_client(),
                    model_name=get_embeddings_model(),
                    cache=cache,
                    limits=effective_limits,
                    retry_policy=retry_policy,
                    api_kwargs=options,
                ).create(texts)
            finally:
                cache.close()

        prepared = self._prepare(column, output)
        results = infer(prepared.texts) if prepared.texts else []
        return prepared.append_embeddings(output, results)


@dataclass(frozen=True)
class _AsyncFrameOperations(_FrameOperations):
    async def _append(
        self,
        column: str,
        output: str,
        dtype: pl.DataType,
        infer: Callable[[list[str]], Awaitable[list[_Result]]],
        convert: Callable[[_Result], object],
    ) -> pl.DataFrame:
        prepared = await to_thread(self._prepare, column, output)
        results = await infer(prepared.texts) if prepared.texts else []
        return await to_thread(prepared.append, output, dtype, results, convert)

    async def _responses(
        self,
        column: str,
        instructions: str,
        *,
        output: str,
        response_format: type[str] | type[BaseModel] = str,
        batch_size: int | None = None,
        max_concurrency: int = 8,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.DataFrame:
        """Append text or structured responses using the configured async client.

        Await the new frame. Null inputs and ``None`` results from the Responses
        core produce null outputs. No inference client is resolved for zero
        rows or all-null inputs.

        Args:
            column (str): Literal name of a String or Null input column.
            instructions (str): System instructions for the Responses API.
            output (str): Name of the new column; it must not exist.
            response_format (type[str] | type[BaseModel]): Text or a supported Pydantic response model.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            max_concurrency (int): Positive cap on concurrent batch workers for this call, not a rate limit.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.DataFrame: A new frame in the original row order, with an appended
                String column for ``str`` or Struct column for a response model.

        Raises:
            TypeError: If argument types, the input dtype, or the response format are unsupported.
            ValueError: If the input column is missing, the output exists, the validation
                retry count is negative, or concurrency is less than 1.
        """
        _validate_concurrency(max_concurrency)
        options = _validate_options(column, output, batch_size, show_progress, retry_policy, api_kwargs, responses=True)
        dtype = _validate_response_args(instructions, response_format, max_validation_retries)

        async def infer(texts: list[str]) -> list[_ResponseValue]:
            cache = AsyncBatchCache[str, _ResponseValue](
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                show_progress=show_progress,
                max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
            )
            try:
                return await AsyncBatchResponses(
                    client=get_async_client(),
                    model_name=get_responses_model(),
                    system_message=instructions,
                    response_format=response_format,
                    cache=cache,
                    max_validation_retries=max_validation_retries,
                    retry_policy=retry_policy,
                    api_kwargs=options,
                ).parse(texts)
            finally:
                await cache.aclose()

        return await self._append(column, output, dtype, infer, lambda value: _response_value(value, dtype))

    async def _task(
        self,
        column: str,
        task: PreparedTask[_Response],
        *,
        output: str,
        batch_size: int | None = None,
        max_concurrency: int = 8,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.DataFrame:
        """Append responses for a prepared task using the configured async client.

        Await the new frame. Null inputs and ``None`` results from the Responses
        core produce null outputs. No inference client is resolved for zero
        rows or all-null inputs.

        Args:
            column (str): Literal name of a String or Null input column.
            task (PreparedTask): Instructions and response format for this operation.
            output (str): Name of the new column; it must not exist.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            max_concurrency (int): Positive cap on concurrent batch workers for this call, not a rate limit.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.DataFrame: A new frame in the original row order, with an appended
                String or Struct column determined by the task's response format.

        Raises:
            TypeError: If argument types, the input dtype, or the task's response format are unsupported.
            ValueError: If the input column is missing, the output exists, the validation
                retry count is negative, or concurrency is less than 1.
        """
        instructions, response_format = _task_args(task)
        return await self._responses(
            column,
            instructions,
            output=output,
            response_format=response_format,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            **api_kwargs,
        )

    async def _embeddings(
        self,
        column: str,
        *,
        output: str,
        batch_size: int | None = None,
        max_concurrency: int = 8,
        show_progress: bool = True,
        limits: EmbeddingLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.DataFrame:
        """Append float32 embeddings using the configured async client.

        Await the new frame. Null inputs produce null outputs. Zero rows or
        all-null inputs still produce a typed output column without resolving a
        client. The embedding core rejects empty strings instead of treating
        them as nulls.

        Args:
            column (str): Literal name of a String or Null input column.
            output (str): Name of the new column; it must not exist.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            max_concurrency (int): Positive cap on concurrent batch workers for this call, not a rate limit.
            show_progress (bool): Show progress in notebook environments.
            limits (EmbeddingLimits | None): Provider item and token limits; None uses core defaults.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Embeddings SDK options, such as ``dimensions``.

        Returns:
            pl.DataFrame: A new frame in the original row order, with an appended
                List(Float32) column regardless of embedding dimension.

        Raises:
            TypeError: If argument types or the input dtype are unsupported.
            ValueError: If the input column is missing, the output exists, an input is
                empty or exceeds its effective token limit, or concurrency is less than 1.
        """
        _validate_concurrency(max_concurrency)
        options = _validate_options(
            column, output, batch_size, show_progress, retry_policy, api_kwargs, responses=False
        )
        effective_limits = _embedding_limits(limits)

        async def infer(texts: list[str]) -> list[NDArray[np.float32]]:
            cache = AsyncBatchCache[str, NDArray[np.float32]](
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                show_progress=show_progress,
                max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
            )
            try:
                return await AsyncBatchEmbeddings(
                    client=get_async_client(),
                    model_name=get_embeddings_model(),
                    cache=cache,
                    limits=effective_limits,
                    retry_policy=retry_policy,
                    api_kwargs=options,
                ).create(texts)
            finally:
                await cache.aclose()

        prepared = await to_thread(self._prepare, column, output)
        results = await infer(prepared.texts) if prepared.texts else []
        return await to_thread(prepared.append_embeddings, output, results)


@dataclass(frozen=True)
class _DataFrameAI(_SyncFrameOperations):
    """Run synchronous inference on an eager ``pl.DataFrame`` via ``frame.ai``.

    Import ``openaivec.polars_ext`` to register the namespace. Each method
    appends one column to a new frame without changing the input frame.
    """

    responses = _SyncFrameOperations._responses
    task = _SyncFrameOperations._task
    embeddings = _SyncFrameOperations._embeddings


@dataclass(frozen=True)
class _LazyFrameAI(_SyncFrameOperations):
    """Collect a ``pl.LazyFrame`` and run synchronous inference via ``plan.ai``.

    Filter and select columns before calling a ``collect_*`` method. It checks
    local arguments, collects the plan once, then appends one column to the
    materialized ``pl.DataFrame``. Inference is not part of the lazy plan.
    """

    collect_responses = _SyncFrameOperations._responses
    collect_task = _SyncFrameOperations._task
    collect_embeddings = _SyncFrameOperations._embeddings


@dataclass(frozen=True)
class _DataFrameAIO(_AsyncFrameOperations):
    """Run asynchronous inference on an eager ``pl.DataFrame`` via ``frame.aio``.

    Await each method to get a new frame with one appended column. Frame
    preparation and output construction run in a worker thread; inference
    uses the configured async client on the event loop.
    """

    responses = _AsyncFrameOperations._responses
    task = _AsyncFrameOperations._task
    embeddings = _AsyncFrameOperations._embeddings


@dataclass(frozen=True)
class _LazyFrameAIO(_AsyncFrameOperations):
    """Collect a ``pl.LazyFrame`` and run asynchronous inference via ``plan.aio``.

    Filter and select columns before awaiting a ``collect_*`` method. It checks
    local arguments, collects the plan once in a worker thread, then awaits
    inference and returns a materialized ``pl.DataFrame`` with one appended
    column. Inference is not part of the lazy plan.
    """

    collect_responses = _AsyncFrameOperations._responses
    collect_task = _AsyncFrameOperations._task
    collect_embeddings = _AsyncFrameOperations._embeddings


_SERIES_INPUT_COLUMN = "__openaivec_series_input__"
_SERIES_OUTPUT_COLUMN = "__openaivec_series_output__"


def _series_frame(series: pl.Series) -> pl.DataFrame:
    return pl.DataFrame({_SERIES_INPUT_COLUMN: series})


def _series_output(frame: pl.DataFrame, name: str) -> pl.Series:
    return frame.get_column(_SERIES_OUTPUT_COLUMN).alias(name)


@dataclass(frozen=True)
class _SeriesOperations:
    _series: pl.Series

    def _validate_series_args(self, output: str | None, api_kwargs: dict[str, Any]) -> str:
        if "column" in api_kwargs:
            raise TypeError("Polars Series methods do not accept a column argument")
        if output is None:
            return self._series.name
        if not isinstance(output, str):
            raise TypeError("output must be a string series name")
        return output


@dataclass(frozen=True)
class _SyncSeriesOperations(_SeriesOperations):
    def _responses(
        self,
        instructions: str,
        *,
        output: str | None,
        response_format: type[str] | type[BaseModel],
        batch_size: int | None,
        show_progress: bool,
        max_validation_retries: int,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
    ) -> pl.Series:
        name = self._validate_series_args(output, api_kwargs)
        frame = _SyncFrameOperations(self._series)._responses(
            _SERIES_INPUT_COLUMN,
            instructions,
            output=_SERIES_OUTPUT_COLUMN,
            response_format=response_format,
            batch_size=batch_size,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            **api_kwargs,
        )
        return _series_output(frame, name)

    def _task(
        self,
        task: PreparedTask[_Response],
        *,
        output: str | None,
        batch_size: int | None,
        show_progress: bool,
        max_validation_retries: int,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
    ) -> pl.Series:
        instructions, response_format = _task_args(task)
        return self._responses(
            instructions,
            output=output,
            response_format=response_format,
            batch_size=batch_size,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )

    def _embeddings(
        self,
        *,
        output: str | None,
        batch_size: int | None,
        show_progress: bool,
        limits: EmbeddingLimits | None,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
    ) -> pl.Series:
        name = self._validate_series_args(output, api_kwargs)
        frame = _SyncFrameOperations(self._series)._embeddings(
            _SERIES_INPUT_COLUMN,
            output=_SERIES_OUTPUT_COLUMN,
            batch_size=batch_size,
            show_progress=show_progress,
            limits=limits,
            retry_policy=retry_policy,
            **api_kwargs,
        )
        return _series_output(frame, name)


@dataclass(frozen=True)
class _AsyncSeriesOperations(_SeriesOperations):
    async def _responses(
        self,
        instructions: str,
        *,
        output: str | None,
        response_format: type[str] | type[BaseModel],
        batch_size: int | None,
        max_concurrency: int,
        show_progress: bool,
        max_validation_retries: int,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
    ) -> pl.Series:
        name = self._validate_series_args(output, api_kwargs)
        frame = await _AsyncFrameOperations(self._series)._responses(
            _SERIES_INPUT_COLUMN,
            instructions,
            output=_SERIES_OUTPUT_COLUMN,
            response_format=response_format,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            **api_kwargs,
        )
        return await to_thread(_series_output, frame, name)

    async def _task(
        self,
        task: PreparedTask[_Response],
        *,
        output: str | None,
        batch_size: int | None,
        max_concurrency: int,
        show_progress: bool,
        max_validation_retries: int,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
    ) -> pl.Series:
        instructions, response_format = _task_args(task)
        return await self._responses(
            instructions,
            output=output,
            response_format=response_format,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )

    async def _embeddings(
        self,
        *,
        output: str | None,
        batch_size: int | None,
        max_concurrency: int,
        show_progress: bool,
        limits: EmbeddingLimits | None,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
    ) -> pl.Series:
        name = self._validate_series_args(output, api_kwargs)
        frame = await _AsyncFrameOperations(self._series)._embeddings(
            _SERIES_INPUT_COLUMN,
            output=_SERIES_OUTPUT_COLUMN,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            limits=limits,
            retry_policy=retry_policy,
            **api_kwargs,
        )
        return await to_thread(_series_output, frame, name)


@dataclass(frozen=True)
class _SeriesAI(_SyncSeriesOperations):
    """Run synchronous inference on a ``pl.Series`` via ``series.ai``.

    Import ``openaivec.polars_ext`` to register the namespace. Each method
    returns a new ``pl.Series`` with the original row order and null positions
    preserved, using the same batching, caching, and conversion rules as
    ``DataFrame.ai``. Use a String or Null series as the input; do not pass
    ``column``.
    """

    def responses(
        self,
        instructions: str,
        *,
        output: str | None = None,
        response_format: type[str] | type[BaseModel] = str,
        batch_size: int | None = None,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Series:
        """Return text or structured responses for one string series.

        Null inputs and ``None`` results from the Responses core produce null
        outputs. Zero rows or all-null inputs still produce a typed output
        series without resolving a client.

        Args:
            instructions (str): System instructions for the Responses API.
            output (str | None): Name of the returned series; None uses the input series name.
            response_format (type[str] | type[BaseModel]): Text or a supported Pydantic response model.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.Series: A new series in the original row order, with String dtype for
                ``str`` or Struct dtype for a response model.

        Raises:
            TypeError: If argument types, the input dtype, or the response format are unsupported.
            ValueError: If the validation retry count is negative or an API option is protected.
        """
        return self._responses(
            instructions,
            output=output,
            response_format=response_format,
            batch_size=batch_size,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )

    def task(
        self,
        task: PreparedTask[_Response],
        *,
        output: str | None = None,
        batch_size: int | None = None,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Series:
        """Return responses using a prepared task's instructions and format.

        Null inputs and ``None`` results from the Responses core produce null
        outputs. No inference client is resolved for zero rows or all-null inputs.

        Args:
            task (PreparedTask): Instructions and response format for this operation.
            output (str | None): Name of the returned series; None uses the input series name.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.Series: A new series in the original row order, with String or
                Struct dtype determined by the task's response format.

        Raises:
            TypeError: If argument types, the input dtype, or the task's response format are unsupported.
            ValueError: If the validation retry count is negative or an API option is protected.
        """
        return self._task(
            task,
            output=output,
            batch_size=batch_size,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )

    def embeddings(
        self,
        *,
        output: str | None = None,
        batch_size: int | None = None,
        show_progress: bool = True,
        limits: EmbeddingLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Series:
        """Return float32 embeddings for one string series.

        Null inputs produce null outputs. Zero rows or all-null inputs still
        produce a typed output series without resolving a client. The embedding
        core rejects empty strings instead of treating them as nulls.

        Args:
            output (str | None): Name of the returned series; None uses the input series name.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            limits (EmbeddingLimits | None): Provider item and token limits; None uses core defaults.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Embeddings SDK options, such as ``dimensions``.

        Returns:
            pl.Series: A new series in the original row order with List(Float32)
                dtype regardless of embedding dimension.

        Raises:
            TypeError: If argument types or the input dtype are unsupported.
            ValueError: If an API option is protected, or an input is empty or
                exceeds its effective token limit.
        """
        return self._embeddings(
            output=output,
            batch_size=batch_size,
            show_progress=show_progress,
            limits=limits,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )


@dataclass(frozen=True)
class _SeriesAIO(_AsyncSeriesOperations):
    """Run asynchronous inference on a ``pl.Series`` via ``series.aio``.

    Await each method to get a new ``pl.Series``. Use a String or Null series
    as the input; do not pass ``column``. After local argument checks, series
    preparation and output construction run in a worker thread. Inference uses
    the configured async client on the event loop.
    """

    async def responses(
        self,
        instructions: str,
        *,
        output: str | None = None,
        response_format: type[str] | type[BaseModel] = str,
        batch_size: int | None = None,
        max_concurrency: int = 8,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Series:
        """Return text or structured responses using the configured async client.

        Await the new series. Null inputs and ``None`` results from the Responses
        core produce null outputs. No inference client is resolved for zero rows
        or all-null inputs.

        Args:
            instructions (str): System instructions for the Responses API.
            output (str | None): Name of the returned series; None uses the input series name.
            response_format (type[str] | type[BaseModel]): Text or a supported Pydantic response model.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            max_concurrency (int): Positive cap on concurrent batch workers for this call, not a rate limit.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.Series: A new series in the original row order, with String dtype for
                ``str`` or Struct dtype for a response model.

        Raises:
            TypeError: If argument types, the input dtype, or the response format are unsupported.
            ValueError: If the validation retry count is negative, concurrency is less
                than 1, or an API option is protected.
        """
        return await self._responses(
            instructions,
            output=output,
            response_format=response_format,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )

    async def task(
        self,
        task: PreparedTask[_Response],
        *,
        output: str | None = None,
        batch_size: int | None = None,
        max_concurrency: int = 8,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Series:
        """Return responses for a prepared task using the configured async client.

        Await the new series. Null inputs and ``None`` results from the Responses
        core produce null outputs. No inference client is resolved for zero rows
        or all-null inputs.

        Args:
            task (PreparedTask): Instructions and response format for this operation.
            output (str | None): Name of the returned series; None uses the input series name.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            max_concurrency (int): Positive cap on concurrent batch workers for this call, not a rate limit.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.Series: A new series in the original row order, with String or
                Struct dtype determined by the task's response format.

        Raises:
            TypeError: If argument types, the input dtype, or the task's response format are unsupported.
            ValueError: If the validation retry count is negative, concurrency is less
                than 1, or an API option is protected.
        """
        return await self._task(
            task,
            output=output,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )

    async def embeddings(
        self,
        *,
        output: str | None = None,
        batch_size: int | None = None,
        max_concurrency: int = 8,
        show_progress: bool = True,
        limits: EmbeddingLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Series:
        """Return float32 embeddings using the configured async client.

        Await the new series. Null inputs produce null outputs. Zero rows or
        all-null inputs still produce a typed output series without resolving a
        client. The embedding core rejects empty strings instead of treating
        them as nulls.

        Args:
            output (str | None): Name of the returned series; None uses the input series name.
            batch_size (int | None): Cache batch size. None auto-tunes; a positive integer
                fixes the size and a nonpositive integer selects all remaining inputs.
            max_concurrency (int): Positive cap on concurrent batch workers for this call, not a rate limit.
            show_progress (bool): Show progress in notebook environments.
            limits (EmbeddingLimits | None): Provider item and token limits; None uses core defaults.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Embeddings SDK options, such as ``dimensions``.

        Returns:
            pl.Series: A new series in the original row order with List(Float32)
                dtype regardless of embedding dimension.

        Raises:
            TypeError: If argument types or the input dtype are unsupported.
            ValueError: If concurrency is less than 1, an API option is protected,
                or an input is empty or exceeds its effective token limit.
        """
        return await self._embeddings(
            output=output,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            show_progress=show_progress,
            limits=limits,
            retry_policy=retry_policy,
            api_kwargs=api_kwargs,
        )


@dataclass(frozen=True)
class _ExprAI:
    """Run synchronous inference inside a Polars expression via ``expr.ai``.

    Import ``openaivec.polars_ext`` to register the namespace. Each method
    returns a ``pl.Expr`` built with ``map_batches`` that applies the same
    ``Series.ai`` conversion to each ``pl.Series`` passed by Polars, preserving
    row order, null positions, and output dtype. The output name follows the
    input expression; use ``alias`` to rename it.

    Polars may evaluate an expression in multiple chunks, for example during
    streaming or chunked lazy execution, so ``map_batches`` can be called more
    than once. Batching, caching, and deduplication are scoped to each call,
    not shared across chunks. For a single operation-owned cache over the
    entire materialized input and a plan without an inference UDF, use
    ``DataFrame.ai`` or ``LazyFrame.ai.collect_*``. There is no ``.aio``
    namespace on ``pl.Expr``.
    """

    _expr: pl.Expr

    def _validate_options(
        self,
        batch_size: int | None,
        show_progress: bool,
        retry_policy: RetryPolicy | None,
        api_kwargs: dict[str, Any],
        *,
        responses: bool,
    ) -> dict[str, Any]:
        if "column" in api_kwargs or "output" in api_kwargs:
            raise TypeError("Polars Expr methods do not accept column or output arguments; use alias() to rename")
        return _validate_options(
            _SERIES_INPUT_COLUMN,
            _SERIES_OUTPUT_COLUMN,
            batch_size,
            show_progress,
            retry_policy,
            api_kwargs,
            responses=responses,
        )

    def responses(
        self,
        instructions: str,
        *,
        response_format: type[str] | type[BaseModel] = str,
        batch_size: int | None = None,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Expr:
        """Return text or structured responses from a string expression.

        Null inputs and ``None`` results from the Responses core produce null
        outputs. Zero rows or all-``null`` inputs still produce a typed output
        without resolving a client. Local arguments are checked when the
        expression is built; inference runs when Polars evaluates it.

        Args:
            instructions (str): System instructions for the Responses API.
            response_format (type[str] | type[BaseModel]): Text or a supported Pydantic response model.
            batch_size (int | None): Cache batch size per evaluated chunk. None auto-tunes;
                a positive integer fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.Expr: An expression yielding String for ``str`` or Struct for a response model,
                in the original row order and with the input expression's name unless aliased.

        Raises:
            TypeError: If argument types, the evaluated dtype, or the response format are unsupported.
            ValueError: If the validation retry count is negative or an API option is protected.
        """
        options = self._validate_options(batch_size, show_progress, retry_policy, api_kwargs, responses=True)
        dtype = _validate_response_args(instructions, response_format, max_validation_retries)

        def infer(series: pl.Series) -> pl.Series:
            return _SyncSeriesOperations(series)._responses(
                instructions,
                output=None,
                response_format=response_format,
                batch_size=batch_size,
                show_progress=show_progress,
                max_validation_retries=max_validation_retries,
                retry_policy=retry_policy,
                api_kwargs=options,
            )

        return self._expr.map_batches(infer, return_dtype=dtype)

    def task(
        self,
        task: PreparedTask[_Response],
        *,
        batch_size: int | None = None,
        show_progress: bool = True,
        max_validation_retries: int = 3,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Expr:
        """Return responses using a prepared task's instructions and format.

        Null inputs and ``None`` results from the Responses core produce null
        outputs. No inference client is resolved for zero rows or all-``null``
        inputs.

        Args:
            task (PreparedTask): Instructions and response format for this operation.
            batch_size (int | None): Cache batch size per evaluated chunk. None auto-tunes;
                a positive integer fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            max_validation_retries (int): Additional validation corrections; 0 disables them.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Responses SDK options, subject to the core's protected fields.

        Returns:
            pl.Expr: An expression yielding String or Struct dtype determined by the task's
                response format, in the original row order.

        Raises:
            TypeError: If argument types, the evaluated dtype, or the task's response format are unsupported.
            ValueError: If the validation retry count is negative or an API option is protected.
        """
        instructions, response_format = _task_args(task)
        return self.responses(
            instructions,
            response_format=response_format,
            batch_size=batch_size,
            show_progress=show_progress,
            max_validation_retries=max_validation_retries,
            retry_policy=retry_policy,
            **api_kwargs,
        )

    def embeddings(
        self,
        *,
        batch_size: int | None = None,
        show_progress: bool = True,
        limits: EmbeddingLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs: Any,
    ) -> pl.Expr:
        """Return float32 embeddings from a string expression.

        Null inputs produce null outputs. Zero rows or all-``null`` inputs
        still produce a typed output without resolving a client. The embedding
        core rejects empty strings instead of treating them as nulls.

        Args:
            batch_size (int | None): Cache batch size per evaluated chunk. None auto-tunes;
                a positive integer fixes the size and a nonpositive integer selects all remaining inputs.
            show_progress (bool): Show progress in notebook environments.
            limits (EmbeddingLimits | None): Provider item and token limits; None uses core defaults.
            retry_policy (RetryPolicy | None): Transport retry policy; None preserves SDK retries.
            **api_kwargs (Any): Additional Embeddings SDK options, such as ``dimensions``.

        Returns:
            pl.Expr: An expression yielding List(Float32) dtype regardless of embedding dimension.

        Raises:
            TypeError: If argument types or the evaluated dtype are unsupported.
            ValueError: If an API option is protected, or an input is empty or exceeds its effective token limit.
        """
        options = self._validate_options(batch_size, show_progress, retry_policy, api_kwargs, responses=False)
        _embedding_limits(limits)

        def infer(series: pl.Series) -> pl.Series:
            return _SyncSeriesOperations(series)._embeddings(
                output=None,
                batch_size=batch_size,
                show_progress=show_progress,
                limits=limits,
                retry_policy=retry_policy,
                api_kwargs=options,
            )

        return self._expr.map_batches(infer, return_dtype=pl.List(pl.Float32))


_missing = object()


def _namespace_in_use(name: str, owners: tuple[type, ...] = (pl.DataFrame, pl.LazyFrame, pl.Series)) -> str | None:
    for owner_type in owners:
        if getattr_static(owner_type, name, _missing) is not _missing:
            return f"Polars {owner_type.__name__}.{name}"
    return None


if _ai_conflict := _namespace_in_use("ai"):
    raise RuntimeError(f"Cannot register openaivec: {_ai_conflict} is already in use")

_aio_conflict = _namespace_in_use("aio")
if _aio_conflict:
    warn(
        f"Cannot register openaivec .aio: {_aio_conflict} is already in use; registering only .ai",
        RuntimeWarning,
        stacklevel=2,
    )

pl.api.register_dataframe_namespace("ai")(_DataFrameAI)
pl.api.register_lazyframe_namespace("ai")(_LazyFrameAI)
pl.api.register_series_namespace("ai")(_SeriesAI)
if _expr_conflict := _namespace_in_use("ai", (pl.Expr,)):
    warn(
        f"Cannot register openaivec .ai on Expr: {_expr_conflict} is already in use; "
        "registering only DataFrame, LazyFrame, and Series .ai",
        RuntimeWarning,
        stacklevel=2,
    )
else:
    pl.api.register_expr_namespace("ai")(_ExprAI)
if _aio_conflict is None:
    pl.api.register_dataframe_namespace("aio")(_DataFrameAIO)
    pl.api.register_lazyframe_namespace("aio")(_LazyFrameAIO)
    pl.api.register_series_namespace("aio")(_SeriesAIO)
