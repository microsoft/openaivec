import asyncio
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from logging import Logger, getLogger
from typing import Any, Generic, TypeVar, cast

import tiktoken
from openai import AsyncOpenAI, OpenAI
from openai.types.responses import ParsedResponse
from openai.types.responses import Response as OAIResponse
from openai.types.responses.response_input_param import ResponseInputParam
from pydantic import BaseModel, ValidationError

from openaivec._cache import AsyncBatchCache, BatchCache, DuckDBCacheBackend
from openaivec._cache.proxy import DEFAULT_MANAGED_CACHE_SIZE, _is_cleanup_failure
from openaivec._log import observe
from openaivec._model import PreparedTask, ResponseFormat
from openaivec._multimodal import (
    AsyncMultimodalContentBuilder,
    MultimodalContentBuilder,
    _snapshot_text,
    local_file_cache_key,
    read_local_file_for_cache_key,
)
from openaivec._payload import _for_call
from openaivec._retry import RetryPolicy, call_with_retry, call_with_retry_async, retry_deadline
from openaivec._schema.cache import _copy_parse_value, _parse_scope, _restore_parse_types

__all__ = [
    "AsyncBatchResponses",
    "BatchResponses",
    "ResponseLimits",
]

_LOGGER: Logger = getLogger(__name__)
_MAX_VALIDATION_FEEDBACK_ITEMS = 8
_LITERAL_INPUT_PREFIX = "\0text:"
_TEXT_ENVELOPE_PREFIX = '{"user_messages":['
_TEXT_ENVELOPE_SUFFIX = "]}"
_Mapped = TypeVar("_Mapped")


@dataclass(frozen=True)
class ResponseLimits:
    """Estimated per-request context budget for batched text Responses.

    ``max_request_tokens`` is the model/deployment context limit, not an API
    parameter. Override it and ``encoding_name`` for custom Azure deployments.
    Output and validation allowances are estimates; choose values appropriate
    for the task and model. A correction whose actual feedback exceeds the
    configured budget fails before a request is sent. Multimodal requests use
    a separate path.
    """

    max_request_tokens: int = 128000
    max_inputs: int = 128
    expected_output_tokens_per_item: int = 256
    validation_feedback_tokens: int = 256
    encoding_name: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_request_tokens",
            "max_inputs",
            "expected_output_tokens_per_item",
            "validation_feedback_tokens",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < (0 if name == "validation_feedback_tokens" else 1):
                raise ValueError(f"{name} must be {'>= 0' if name == 'validation_feedback_tokens' else '> 0'}")


def _response_encoding(model_name: str, limits: ResponseLimits) -> tiktoken.Encoding:
    if limits.encoding_name is not None:
        return tiktoken.get_encoding(limits.encoding_name)
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def _fixed_response_tokens(
    encoding: tiktoken.Encoding,
    instructions: str,
    response_model: type[BaseModel],
    feedback_reserve: int = 0,
) -> int:
    schema = json.dumps(response_model.model_json_schema(), separators=(",", ":"))
    return len(encoding.encode_ordinary(schema)) + len(encoding.encode_ordinary(instructions)) + 32 + feedback_reserve


def _output_cap(api_kwargs: dict[str, Any]) -> int:
    output_cap = api_kwargs.get("max_output_tokens", 0)
    if (
        not isinstance(output_cap, int)
        or isinstance(output_cap, bool)
        or ("max_output_tokens" in api_kwargs and output_cap < 1)
    ):
        raise ValueError("max_output_tokens must be a positive integer")
    return output_cap


def _plan_response_batches(
    messages: list["Message[str]"],
    model_name: str,
    instructions: str,
    response_format: type,
    limits: ResponseLimits,
    max_validation_retries: int,
    api_kwargs: dict[str, Any],
) -> list[list["Message[str]"]]:
    encoding = _response_encoding(model_name, limits)

    class MessageT(BaseModel):
        id: int
        body: response_format  # ty: ignore[invalid-type-form]  # Pydantic reads this runtime type.

    class ResponseT(BaseModel):
        assistant_messages: list[MessageT]

    cap = _output_cap(api_kwargs)
    reserve = limits.validation_feedback_tokens if max_validation_retries else 0
    available = limits.max_request_tokens - _fixed_response_tokens(encoding, instructions, ResponseT, reserve)
    rows: list[str] = []
    row_costs = [0]
    frame_cost = len(encoding.encode_ordinary(_TEXT_ENVELOPE_PREFIX + _TEXT_ENVELOPE_SUFFIX))
    single_output = max(cap, limits.expected_output_tokens_per_item)
    for message in messages:
        row = message.model_dump_json()
        single = len(encoding.encode_ordinary(_TEXT_ENVELOPE_PREFIX + row + _TEXT_ENVELOPE_SUFFIX))
        if single + single_output > available:
            required = limits.max_request_tokens - available + single + single_output
            raise ValueError(
                f"Response input ID {message.id} exceeds the {limits.max_request_tokens}-token request "
                f"budget (estimated {required} tokens including instructions, schema and output)"
            )
        rows.append(row)
        row_costs.append(row_costs[-1] + max(0, single - frame_cost + 1))

    batches: list[list[Message[str]]] = []
    start = 0
    while start < len(rows):
        stop = min(start + limits.max_inputs, len(rows))

        def output(end: int) -> int:
            return max(cap, limits.expected_output_tokens_per_item * (end - start))

        def fits(end: int) -> bool:
            if end == start + 1:
                return True  # Checked while serializing the rows.
            envelope = _TEXT_ENVELOPE_PREFIX + ",".join(rows[start:end]) + _TEXT_ENVELOPE_SUFFIX
            return len(encoding.encode_ordinary(envelope)) + output(end) <= available

        def approximate(end: int) -> int:
            return row_costs[end] - row_costs[start] + frame_cost - 1 + output(end)

        # BPE merges across JSON punctuation; only an exact check can accept a batch.
        guess = max(start + 1, start + bisect_right(range(start + 1, stop + 1), available, key=approximate))
        low, high = start + 1, guess
        if fits(guess):
            low, high = guess, stop + 1
            stride = 1
            while low < stop:
                probe = min(guess + stride, stop)
                if not fits(probe):
                    high = probe
                    break
                low = probe
                stride *= 2
        while high - low > 1:
            probe = (high + low) // 2
            if fits(probe):
                low = probe
            else:
                high = probe

        batches.append(messages[start:low])
        start = low
    return batches


def _ensure_retry_fits_budget(
    input_json: str,
    items: int,
    model_name: str,
    instructions: str,
    response_model: type[BaseModel],
    limits: ResponseLimits,
    api_kwargs: dict[str, Any],
) -> None:
    encoding = _response_encoding(model_name, limits)
    required = (
        _fixed_response_tokens(encoding, instructions, response_model)
        + len(encoding.encode_ordinary(input_json))
        + max(_output_cap(api_kwargs), limits.expected_output_tokens_per_item * items)
    )
    if not 0 < items <= limits.max_inputs or required > limits.max_request_tokens:
        raise ValueError("Validation feedback exceeds the configured response token budget")


def _validate_response_ids(expected_ids: list[int], response_ids: list[int]) -> None:
    expected = set(expected_ids)
    received = set(response_ids)
    if len(response_ids) == len(expected_ids) and received == expected:
        return
    duplicates = [identity for identity, count in Counter(response_ids).items() if count > 1]
    message = (
        "Response IDs must match every input ID exactly once. "
        f"Missing IDs: {sorted(expected - received)[:_MAX_VALIDATION_FEEDBACK_ITEMS]}; "
        f"unknown IDs: {sorted(received - expected)[:_MAX_VALIDATION_FEEDBACK_ITEMS]}; "
        f"duplicate IDs: {duplicates[:_MAX_VALIDATION_FEEDBACK_ITEMS]}."
    )
    raise ValidationError.from_exception_data(
        "Response",
        [
            {
                "type": "value_error",
                "loc": ("assistant_messages",),
                "input": response_ids,
                "ctx": {"error": ValueError(message)},
            }
        ],
    )


def _format_validation_error_location(loc: tuple[Any, ...]) -> str:
    """Format a Pydantic validation location tuple into a readable path."""
    path = ""
    for part in loc:
        if isinstance(part, int):
            path = f"{path}[{part}]" if path else f"[{part}]"
        else:
            token = str(part)
            path = f"{path}.{token}" if path else token
    return path or "<root>"


def _extract_validation_feedback(error: ValidationError) -> list[str]:
    """Extract concise validation feedback lines from a ``ValidationError``."""
    errors = error.errors()
    feedback_lines: list[str] = []
    for item in errors[:_MAX_VALIDATION_FEEDBACK_ITEMS]:
        loc_raw = item.get("loc", ())
        loc = tuple(loc_raw) if isinstance(loc_raw, (list, tuple)) else (loc_raw,)
        location = _format_validation_error_location(loc)
        message = str(item.get("msg", "Validation error"))
        feedback_lines.append(f"{location}: {message}")

    omitted = len(errors) - len(feedback_lines)
    if omitted > 0:
        feedback_lines.append(f"... and {omitted} more issues.")
    return feedback_lines


def _build_retry_instructions(base_instructions: str, error: ValidationError) -> str:
    """Append schema-validation feedback to instructions for a retry attempt."""
    feedback = _extract_validation_feedback(error)
    lines = [
        "--- PRIOR VALIDATION FEEDBACK ---",
        "The previous response failed schema validation.",
        "Fix ONLY the issues below and regenerate the full JSON response.",
    ]
    for i, issue in enumerate(feedback, start=1):
        lines.append(f"{i}. {issue}")
    lines.extend(
        [
            "Return exactly one assistant_messages item per input user message.",
            "Keep every assistant_messages.id aligned with the input id.",
            "Ensure each assistant_messages.body strictly matches the required schema and types.",
        ]
    )
    return base_instructions + "\n\n" + "\n".join(lines)


def _build_multimodal_retry_instructions(base_instructions: str, error: ValidationError) -> str:
    """Add validation feedback without the batched text response instructions."""
    lines = [
        "--- PRIOR VALIDATION FEEDBACK ---",
        "The previous response failed schema validation.",
        "Fix the issues below and regenerate a single response matching the required schema.",
    ]
    for i, issue in enumerate(_extract_validation_feedback(error), start=1):
        lines.append(f"{i}. {issue}")
    return base_instructions + "\n\n" + "\n".join(lines)


def _cache_key_for_input(value: str, *, multimodal: bool) -> str:
    """Version local files by content without conflating them with literal inputs."""
    if not multimodal:
        return value
    if "\0" in value:
        return _LITERAL_INPUT_PREFIX + value
    return local_file_cache_key(value)


def _resolve_cache_key(key: str) -> tuple[str, bytes | None]:
    """Return an input and its verified file snapshot on a cache miss."""
    if key.startswith(_LITERAL_INPUT_PREFIX):
        return key[len(_LITERAL_INPUT_PREFIX) :], None
    if "\0" in key:
        path, _ = key.rsplit("\0", 1)
        return path, read_local_file_for_cache_key(path, key)
    return key, None


def _partition_inputs(keys: list[str]) -> tuple[dict[int, str], dict[int, tuple[str, bytes | None]]]:
    """Route by the selected cache identity, retaining original row positions."""
    text: dict[int, str] = {}
    media: dict[int, tuple[str, bytes | None]] = {}
    for index, key in enumerate(keys):
        value, file_bytes = _resolve_cache_key(key)
        body = _snapshot_text(value, file_bytes)
        if body is None:
            media[index] = (value, file_bytes)
        else:
            text[index] = body
    return text, media


def _ensure_files_unchanged(keys: list[str]) -> None:
    """Reject cache hits when a file changed after its initial key was computed."""
    for key in dict.fromkeys(keys):
        if key.startswith(_LITERAL_INPUT_PREFIX) or "\0" not in key:
            continue
        path, _ = key.rsplit("\0", 1)
        if local_file_cache_key(path) != key:
            raise ValueError(f"File changed during Responses request: {path}")


def _scope_inputs(
    keys: list[str], scope: str, mapper: Callable[[list[str]], _Mapped]
) -> tuple[list[str], Callable[[list[str]], _Mapped]]:
    def scoped_mapper(owned: list[str]) -> _Mapped:
        return mapper([key[len(scope) :] for key in owned])

    return [scope + key for key in keys], scoped_mapper


def _vectorize_system_message(system_message: str) -> str:
    """Build a system prompt that instructs the model to work on batched inputs.

    The returned XML‐ish prompt explains two things to the LLM:

    1. The *general* system instruction coming from the caller (`system_message`)
       is preserved verbatim.
    2. Extra instructions describe how the model should treat the incoming JSON
       that contains multiple user messages and how it must shape its output.

    Args:
        system_message (str): Single instance system instruction the caller would
            normally send to the model.

    Returns:
        str: Composite system prompt with embedded examples for the JSON‑mode
            endpoint (to be supplied via the ``instructions=`` field).
    """
    return f"""
<SystemMessage>
    <ElementInstructions>
        <Instruction>{system_message}</Instruction>
    </ElementInstructions>
    <BatchInstructions>
        <Instruction>
            You will receive multiple user messages at once.
            Please provide an appropriate response to each message individually.
        </Instruction>
    </BatchInstructions>
    <Examples>
        <Example>
            <Input>
                {{
                    "user_messages": [
                        {{
                            "id": 1,
                            "body": "{{user_message_1}}"
                        }},
                        {{
                            "id": 2,
                            "body": "{{user_message_2}}"
                        }}
                    ]
                }}
            </Input>
            <Output>
                {{
                    "assistant_messages": [
                        {{
                            "id": 1,
                            "body": "{{assistant_response_1}}"
                        }},
                        {{
                            "id": 2,
                            "body": "{{assistant_response_2}}"
                        }}
                    ]
                }}
            </Output>
        </Example>
    </Examples>
</SystemMessage>
"""


class Message(BaseModel, Generic[ResponseFormat]):
    id: int
    body: ResponseFormat


class Request(BaseModel):
    user_messages: list[Message[str]]


class Response(BaseModel, Generic[ResponseFormat]):
    assistant_messages: list[Message[ResponseFormat]]


def _wrapper_repr(wrapper_name: str, model_name: str, response_format: object) -> str:
    format_repr = "<not a type>"
    if issubclass(type(response_format), type):
        # Read the stored class name without invoking a custom metaclass.
        format_repr = str.__repr__(type.__dict__["__name__"].__get__(response_format))
    return f"{wrapper_name}(model_name={model_name!r}, response_format={format_repr})"


@dataclass(frozen=True)
class BatchResponses(Generic[ResponseFormat]):
    """Stateless façade that turns OpenAI's JSON‑mode API into a batched API.

    This wrapper allows you to submit *multiple* user prompts in one JSON‑mode
    request and receive the answers in the original order.

    The representation displays only the wrapper, model, and response format names.

    Example:
        ```python
        vector_llm = BatchResponses(
            client=openai_client,
            model_name="gpt-6-luna",
            system_message="You are a helpful assistant.",
            api_kwargs={"reasoning": {"effort": "none"}},
        )
        answers = vector_llm.parse(questions)
        ```

    Attributes:
        client (OpenAI): Initialised OpenAI client.
        model_name (str): For Azure OpenAI, use your deployment name. For OpenAI, use the model name.
        system_message (str): System prompt prepended to every request.
        response_format (type[ResponseFormat]): Expected Pydantic model class or ``str`` for each assistant message.
        cache (BatchCache[str, ResponseFormat | None]): Order-preserving batching
            proxy with de-duplication and caching. Library-managed instances use
            bounded retention by default. Caller-provided caches must accept
            ``None`` because a response without parsed output is cached.
        max_validation_retries (int): Number of retries when structured output fails
            local schema validation.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.

    Notes:
        Internally the work is delegated to two helpers:

        * ``_predict_chunk`` – fragments the workload and restores ordering.
        * ``_request_llm`` – issues OpenAI API calls and retries with validation feedback when needed.
    """

    client: OpenAI = field(repr=False)
    model_name: str  # For Azure: deployment name, for OpenAI: model name
    system_message: str = field(repr=False)
    # Omitting the format selects text responses.
    response_format: type[ResponseFormat] = field(default=str, repr=False)  # ty: ignore[invalid-assignment]
    cache: BatchCache[str, ResponseFormat | None] = field(
        default_factory=lambda: BatchCache(batch_size=None, max_cache_size=DEFAULT_MANAGED_CACHE_SIZE),
        repr=False,
    )
    api_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)
    max_validation_retries: int = 3
    multimodal: bool = False
    retry_policy: RetryPolicy | None = field(default=None, repr=False)
    limits: ResponseLimits = field(default_factory=ResponseLimits)
    _vectorized_system_message: str = field(init=False, repr=False, compare=False)

    def __repr__(self) -> str:
        return _wrapper_repr(type(self).__name__, self.model_name, self.response_format)

    @classmethod
    def of(
        cls,
        client: OpenAI,
        model_name: str,
        system_message: str,
        response_format: type[ResponseFormat] = str,  # ty: ignore[invalid-parameter-default]
        batch_size: int | None = None,
        max_validation_retries: int = 3,
        multimodal: bool = False,
        *,
        limits: ResponseLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs,
    ) -> "BatchResponses":
        """Factory constructor.

        Args:
            client (OpenAI): OpenAI client.
            model_name (str): For Azure OpenAI, use your deployment name. For OpenAI, use the model name.
            system_message (str): System prompt for the model.
            response_format (type[ResponseFormat], optional): Expected output type. Defaults to ``str``.
            batch_size (int | None, optional): Max unique prompts per API call. Defaults to None
                (automatic batch size optimization). Set to a positive integer for fixed batch size.
            max_validation_retries (int, optional): Retry count when structured output fails local
                schema validation. Defaults to 3.
            multimodal (bool, optional): When ``True``, file paths and URLs in
                inputs are sent as multimodal content. Defaults to ``False``.
            limits (ResponseLimits | None): Text request context and item limits.
            retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
            **api_kwargs: Additional OpenAI API parameters (temperature, top_p, etc.).

        Returns:
            BatchResponses: Configured instance backed by a batching proxy.
        """
        return cls(
            client=client,
            model_name=model_name,
            system_message=system_message,
            response_format=response_format,
            cache=BatchCache(batch_size=batch_size, max_cache_size=DEFAULT_MANAGED_CACHE_SIZE),
            api_kwargs=api_kwargs,
            max_validation_retries=max_validation_retries,
            multimodal=multimodal,
            limits=limits if limits is not None else ResponseLimits(),
            retry_policy=retry_policy,
        )

    @classmethod
    def of_task(
        cls,
        client: OpenAI,
        model_name: str,
        task: PreparedTask[ResponseFormat],
        batch_size: int | None = None,
        max_validation_retries: int = 3,
        multimodal: bool = False,
        *,
        limits: ResponseLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs,
    ) -> "BatchResponses":
        """Factory from a PreparedTask.

        Args:
            client (OpenAI): OpenAI client.
            model_name (str): For Azure OpenAI, use your deployment name. For OpenAI, use the model name.
            task (PreparedTask): Prepared task with instructions and response format.
            batch_size (int | None, optional): Max unique prompts per API call. Defaults to None
                (automatic batch size optimization). Set to a positive integer for fixed batch size.
            max_validation_retries (int, optional): Retry count when structured output fails local
                schema validation. Defaults to 3.
            multimodal (bool, optional): When ``True``, file paths and URLs in
                inputs are sent as multimodal content. Defaults to ``False``.
            limits (ResponseLimits | None): Text request context and item limits.
            retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
            **api_kwargs: Additional OpenAI API parameters forwarded to the Responses API.

        Returns:
            BatchResponses: Configured instance backed by a batching proxy.
        """
        return cls(
            client=client,
            model_name=model_name,
            system_message=task.instructions,
            response_format=task.response_format,
            cache=BatchCache(batch_size=batch_size, max_cache_size=DEFAULT_MANAGED_CACHE_SIZE),
            api_kwargs=api_kwargs,
            max_validation_retries=max_validation_retries,
            multimodal=multimodal,
            limits=limits if limits is not None else ResponseLimits(),
            retry_policy=retry_policy,
        )

    def __post_init__(self):
        if self.max_validation_retries < 0:
            raise ValueError("max_validation_retries must be >= 0")
        object.__setattr__(
            self,
            "_vectorized_system_message",
            _vectorize_system_message(self.system_message),
        )

    @observe(_LOGGER)
    def _request_llm(self, user_messages: list[Message[str]]) -> ParsedResponse[Response[ResponseFormat]]:
        """Call the OpenAI JSON‑mode endpoint, retrying on schema validation failures.

        Args:
            user_messages (list[Message[str]]): Sequence of ``Message[str]`` representing the
                prompts for this minibatch.  Each message carries a unique `id`
                so we can restore ordering later.

        Returns:
            ParsedResponse[Response[ResponseFormat]]: Parsed response containing assistant messages (arbitrary order).

        Raises:
            openai.RateLimitError: Re-raised after transport retries are exhausted.
            TimeoutError: The explicit transport deadline was exceeded.
            pydantic.ValidationError: Re‑raised when validation still fails after
                ``max_validation_retries`` correction attempts.
        """
        response_format = self.response_format

        class MessageT(BaseModel):
            id: int
            body: response_format  # ty: ignore[invalid-type-form]  # Pydantic reads this runtime type.

        class ResponseT(BaseModel):
            assistant_messages: list[MessageT]

        instructions = self._vectorized_system_message
        input_json = Request(user_messages=user_messages).model_dump_json()
        deadline = retry_deadline(self.retry_policy)
        for attempt in range(self.max_validation_retries + 1):
            if attempt:
                _ensure_retry_fits_budget(
                    input_json,
                    len(user_messages),
                    self.model_name,
                    instructions,
                    ResponseT,
                    self.limits,
                    self.api_kwargs,
                )
            try:
                response: ParsedResponse[ResponseT] = call_with_retry(
                    self.client,
                    self.retry_policy,
                    lambda client, options: client.responses.parse(
                        instructions=instructions,
                        model=self.model_name,
                        input=input_json,
                        text_format=ResponseT,
                        **options,
                    ),
                    self.api_kwargs,
                    deadline=deadline,
                )
                if response.output_parsed is not None:
                    _validate_response_ids(
                        [message.id for message in user_messages],
                        [message.id for message in response.output_parsed.assistant_messages],
                    )
                return cast(ParsedResponse[Response[ResponseFormat]], response)
            except ValidationError as e:
                if attempt >= self.max_validation_retries:
                    raise
                instructions = _build_retry_instructions(self._vectorized_system_message, e)

        raise RuntimeError("unreachable validation retry loop state")

    @observe(_LOGGER)
    def _request_multimodal(self, input_messages: ResponseInputParam) -> ResponseFormat | None:
        """Send a single multimodal request.

        Args:
            input_messages (ResponseInputParam): Pre-built input messages
                containing multimodal content (images, files, or audio).

        Returns:
            ResponseFormat | None: Parsed response or ``None``.
        """
        response_format: type[ResponseFormat] = self.response_format
        deadline = retry_deadline(self.retry_policy)

        if response_format is str:
            response: OAIResponse = call_with_retry(
                self.client,
                self.retry_policy,
                lambda client, options: client.responses.create(
                    instructions=self.system_message,
                    model=self.model_name,
                    input=input_messages,
                    **options,
                ),
                self.api_kwargs,
                deadline=deadline,
            )
            return cast(ResponseFormat, response.output_text)

        instructions = self.system_message
        for attempt in range(self.max_validation_retries + 1):
            try:
                parsed_response: ParsedResponse[ResponseFormat] = call_with_retry(
                    self.client,
                    self.retry_policy,
                    lambda client, options: client.responses.parse(
                        instructions=instructions,
                        model=self.model_name,
                        input=input_messages,
                        text_format=response_format,
                        **options,
                    ),
                    self.api_kwargs,
                    deadline=deadline,
                )
                return parsed_response.output_parsed
            except ValidationError as error:
                if attempt >= self.max_validation_retries:
                    raise
                instructions = _build_multimodal_retry_instructions(self.system_message, error)

        raise RuntimeError("unreachable validation retry loop state")

    @observe(_LOGGER)
    def _predict_chunk(self, user_messages: list[str]) -> list[ResponseFormat | None]:
        """Process a minibatch, routing inputs by type.

        When ``self.multimodal`` is ``False`` (default), all inputs are treated
        as plain text and batched via the JSON envelope.  When ``True``:

        * **Text-readable files** (source code, markup, etc.) are read as
          strings and batched together with plain text for dedup benefits.
        * **Binary files and images** are sent as individual multimodal
          requests via the Files API or inline base64.

        Args:
            user_messages (list[str]): Unique input strings for this minibatch.

        Returns:
            list[ResponseFormat | None]: Responses aligned to *user_messages*.
        """
        if not self.multimodal:
            messages = [Message[str](id=i, body=m) for i, m in enumerate(user_messages)]
            return self._predict_text(messages)

        text, media = _partition_inputs(user_messages)
        results: list[ResponseFormat | None] = [None] * len(user_messages)

        if text:
            text_messages = [Message[str](id=i, body=body) for i, body in enumerate(text.values())]
            text_results = self._predict_text(text_messages)
            for orig_idx, result in zip(text, text_results):
                results[orig_idx] = result

        builder = MultimodalContentBuilder(client=self.client)
        for idx, (msg, file_bytes) in media.items():
            input_messages, uploads = builder.build_with_uploads(msg, file_bytes=file_bytes)
            try:
                results[idx] = self._request_multimodal(input_messages)
            finally:
                builder.cleanup_uploads(uploads)

        return results

    def _predict_text(self, messages: list[Message[str]]) -> list[ResponseFormat | None]:
        batches = _plan_response_batches(
            messages,
            self.model_name,
            self._vectorized_system_message,
            self.response_format,
            self.limits,
            self.max_validation_retries,
            self.api_kwargs,
        )
        results: dict[int, ResponseFormat] = {}
        for batch in batches:
            response = self._request_llm(batch)
            if response.output_parsed:
                results.update({message.id: message.body for message in response.output_parsed.assistant_messages})
        return [results.get(message.id) for message in messages]

    @observe(_LOGGER)
    def parse(self, inputs: list[str]) -> list[ResponseFormat | None]:
        """Batched predict.

        Args:
            inputs (list[str]): Prompts that require responses. Duplicates are de‑duplicated.

        Returns:
            list[ResponseFormat | None]: Assistant responses aligned to ``inputs``.
                An absent parsed result is returned as ``None`` and cached.
        """
        return self._parse(inputs, scoped=False)

    def _parse(self, inputs: list[str], *, scoped: bool) -> list[ResponseFormat | None]:
        bound = _for_call(self, responses=True)
        keys = [_cache_key_for_input(value, multimodal=self.multimodal) for value in inputs]
        if scoped:
            scope = _parse_scope(
                self.response_format,
                self._vectorized_system_message,
                self.model_name,
                multimodal=self.multimodal,
                persistent=isinstance(self.cache.cache, DuckDBCacheBackend),
            )
            scoped_keys, mapper = _scope_inputs(keys, scope, bound._predict_chunk)
            results = _restore_parse_types(self.response_format, self.cache.map(scoped_keys, mapper))
        else:
            results = [_copy_parse_value(value) for value in self.cache.map(keys, bound._predict_chunk)]
        if self.multimodal:
            _ensure_files_unchanged(keys)
        return results


@dataclass(frozen=True)
class AsyncBatchResponses(Generic[ResponseFormat]):
    """Stateless façade that turns OpenAI's JSON-mode API into a batched API (Async version).

    This wrapper allows you to submit *multiple* user prompts in one JSON-mode
    request and receive the answers in the original order asynchronously.
    All overlapping calls on this wrapper share one concurrency limit for text
    requests and media items. A slot covers retries and, for a local document,
    upload through deletion. Waiting for a slot precedes the request deadline.

    The representation displays only the wrapper, model, and response format names.

    Example:
        ```python
        import asyncio
        from openai import AsyncOpenAI
        from openaivec import AsyncBatchResponses

        openai_async_client = AsyncOpenAI()  # initialize your client

        vector_llm = AsyncBatchResponses.of(
            client=openai_async_client,
            model_name="gpt-6-luna",
            system_message="You are a helpful assistant.",
            batch_size=64,
            max_concurrency=5,
            reasoning={"effort": "none"},
        )
        questions = [
            "What is the capital of France?",
            "Explain quantum physics simply.",
        ]

        async def main():
            answers = await vector_llm.parse(questions)
            print(answers)

        asyncio.run(main())
        ```

    Attributes:
        client (AsyncOpenAI): Initialised OpenAI async client.
        model_name (str): For Azure OpenAI, use your deployment name. For OpenAI, use the model name.
        system_message (str): System prompt prepended to every request.
        response_format (type[ResponseFormat]): Expected Pydantic model class or ``str`` for each assistant message.
        cache (AsyncBatchCache[str, ResponseFormat | None]): Async batching proxy
            with de-duplication and concurrency control. Library-managed
            instances use bounded retention by default. Caller-provided caches
            must accept ``None`` because a response without parsed output is cached.
        max_validation_retries (int): Number of retries when structured output fails
            local schema validation.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
    """

    client: AsyncOpenAI = field(repr=False)
    model_name: str  # For Azure: deployment name, for OpenAI: model name
    system_message: str = field(repr=False)
    # Omitting the format selects text responses.
    response_format: type[ResponseFormat] = field(default=str, repr=False)  # ty: ignore[invalid-assignment]
    cache: AsyncBatchCache[str, ResponseFormat | None] = field(
        default_factory=lambda: AsyncBatchCache(
            batch_size=None,
            max_concurrency=8,
            max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
        ),
        repr=False,
    )
    api_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)
    max_validation_retries: int = 3
    multimodal: bool = False
    retry_policy: RetryPolicy | None = field(default=None, repr=False)
    limits: ResponseLimits = field(default_factory=ResponseLimits)
    _vectorized_system_message: str = field(init=False, repr=False, compare=False)
    _request_semaphore: asyncio.Semaphore = field(init=False, repr=False, compare=False)

    def __repr__(self) -> str:
        return _wrapper_repr(type(self).__name__, self.model_name, self.response_format)

    @classmethod
    def of(
        cls,
        client: AsyncOpenAI,
        model_name: str,
        system_message: str,
        response_format: type[ResponseFormat] = str,  # ty: ignore[invalid-parameter-default]
        batch_size: int | None = None,
        max_concurrency: int = 8,
        max_validation_retries: int = 3,
        multimodal: bool = False,
        *,
        limits: ResponseLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs,
    ) -> "AsyncBatchResponses":
        """Factory constructor.

        Args:
            client (AsyncOpenAI): OpenAI async client.
            model_name (str): For Azure OpenAI, use your deployment name. For OpenAI, use the model name.
            system_message (str): System prompt.
            response_format (type[ResponseFormat], optional): Expected output type. Defaults to ``str``.
            batch_size (int | None, optional): Max unique prompts per API call. Defaults to None
                (automatic batch size optimization). Set to a positive integer for fixed batch size.
            max_concurrency (int, optional): Max concurrent API calls. Defaults to 8.
            max_validation_retries (int, optional): Retry count when structured output fails local
                schema validation. Defaults to 3.
            multimodal (bool, optional): When ``True``, file paths and URLs in
                inputs are sent as multimodal content. Defaults to ``False``.
            limits (ResponseLimits | None): Text request context and item limits.
            retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
            **api_kwargs: Additional OpenAI API parameters (temperature, top_p, etc.).

        Returns:
            AsyncBatchResponses: Configured instance backed by an async batching proxy.
        """
        return cls(
            client=client,
            model_name=model_name,
            system_message=system_message,
            response_format=response_format,
            cache=AsyncBatchCache(
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
            ),
            api_kwargs=api_kwargs,
            max_validation_retries=max_validation_retries,
            multimodal=multimodal,
            limits=limits if limits is not None else ResponseLimits(),
            retry_policy=retry_policy,
        )

    @classmethod
    def of_task(
        cls,
        client: AsyncOpenAI,
        model_name: str,
        task: PreparedTask[ResponseFormat],
        batch_size: int | None = None,
        max_concurrency: int = 8,
        max_validation_retries: int = 3,
        multimodal: bool = False,
        *,
        limits: ResponseLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        **api_kwargs,
    ) -> "AsyncBatchResponses":
        """Factory from a PreparedTask.

        Args:
            client (AsyncOpenAI): OpenAI async client.
            model_name (str): For Azure OpenAI, use your deployment name. For OpenAI, use the model name.
            task (PreparedTask): Prepared task with instructions and response format.
            batch_size (int | None, optional): Max unique prompts per API call. Defaults to None
                (automatic batch size optimization). Set to a positive integer for fixed batch size.
            max_concurrency (int, optional): Max concurrent API calls. Defaults to 8.
            max_validation_retries (int, optional): Retry count when structured output fails local
                schema validation. Defaults to 3.
            multimodal (bool, optional): When ``True``, file paths and URLs in
                inputs are sent as multimodal content. Defaults to ``False``.
            limits (ResponseLimits | None): Text request context and item limits.
            retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
            **api_kwargs: Additional OpenAI API parameters forwarded to the Responses API.

        Returns:
            AsyncBatchResponses: Configured instance backed by an async batching proxy.
        """
        return cls(
            client=client,
            model_name=model_name,
            system_message=task.instructions,
            response_format=task.response_format,
            cache=AsyncBatchCache(
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
            ),
            api_kwargs=api_kwargs,
            max_validation_retries=max_validation_retries,
            multimodal=multimodal,
            limits=limits if limits is not None else ResponseLimits(),
            retry_policy=retry_policy,
        )

    def __post_init__(self):
        if self.max_validation_retries < 0:
            raise ValueError("max_validation_retries must be >= 0")
        object.__setattr__(
            self,
            "_vectorized_system_message",
            _vectorize_system_message(self.system_message),
        )
        # One cache worker can fan out into several media requests.
        object.__setattr__(self, "_request_semaphore", asyncio.Semaphore(self.cache.max_concurrency))

    @observe(_LOGGER)
    async def _request_llm(self, user_messages: list[Message[str]]) -> ParsedResponse[Response[ResponseFormat]]:
        """Call the OpenAI JSON‑mode endpoint asynchronously with validation retries.

        Args:
            user_messages (list[Message[str]]): Sequence of ``Message[str]`` representing the minibatch prompts.

        Returns:
            ParsedResponse[Response[ResponseFormat]]: Parsed response with assistant messages (arbitrary order).

        Raises:
            openai.RateLimitError: Re-raised after transport retries are exhausted.
            TimeoutError: The explicit transport deadline was exceeded.
            pydantic.ValidationError: Re‑raised when validation still fails after
                ``max_validation_retries`` correction attempts.
        """
        response_format = self.response_format

        class MessageT(BaseModel):
            id: int
            body: response_format  # ty: ignore[invalid-type-form]  # Pydantic reads this runtime type.

        class ResponseT(BaseModel):
            assistant_messages: list[MessageT]

        instructions = self._vectorized_system_message
        input_json = Request(user_messages=user_messages).model_dump_json()
        deadline = retry_deadline(self.retry_policy)
        for attempt in range(self.max_validation_retries + 1):
            if attempt:
                await asyncio.to_thread(
                    _ensure_retry_fits_budget,
                    input_json,
                    len(user_messages),
                    self.model_name,
                    instructions,
                    ResponseT,
                    self.limits,
                    self.api_kwargs,
                )
            try:
                response: ParsedResponse[ResponseT] = await call_with_retry_async(
                    self.client,
                    self.retry_policy,
                    lambda client, options: client.responses.parse(
                        instructions=instructions,
                        model=self.model_name,
                        input=input_json,
                        text_format=ResponseT,
                        **options,
                    ),
                    self.api_kwargs,
                    deadline=deadline,
                )
                if response.output_parsed is not None:
                    _validate_response_ids(
                        [message.id for message in user_messages],
                        [message.id for message in response.output_parsed.assistant_messages],
                    )
                return cast(ParsedResponse[Response[ResponseFormat]], response)
            except ValidationError as e:
                if attempt >= self.max_validation_retries:
                    raise
                instructions = _build_retry_instructions(self._vectorized_system_message, e)

        raise RuntimeError("unreachable validation retry loop state")

    @observe(_LOGGER)
    async def _request_multimodal(self, input_messages: ResponseInputParam) -> ResponseFormat | None:
        """Send a single multimodal request (async).

        Args:
            input_messages (ResponseInputParam): Pre-built input messages
                containing multimodal content (images, files, or audio).

        Returns:
            ResponseFormat | None: Parsed response or ``None``.
        """
        response_format: type[ResponseFormat] = self.response_format
        deadline = retry_deadline(self.retry_policy)

        if response_format is str:
            response: OAIResponse = await call_with_retry_async(
                self.client,
                self.retry_policy,
                lambda client, options: client.responses.create(
                    instructions=self.system_message,
                    model=self.model_name,
                    input=input_messages,
                    **options,
                ),
                self.api_kwargs,
                deadline=deadline,
            )
            return cast(ResponseFormat, response.output_text)

        instructions = self.system_message
        for attempt in range(self.max_validation_retries + 1):
            try:
                parsed_response: ParsedResponse[ResponseFormat] = await call_with_retry_async(
                    self.client,
                    self.retry_policy,
                    lambda client, options: client.responses.parse(
                        instructions=instructions,
                        model=self.model_name,
                        input=input_messages,
                        text_format=response_format,
                        **options,
                    ),
                    self.api_kwargs,
                    deadline=deadline,
                )
                return parsed_response.output_parsed
            except ValidationError as error:
                if attempt >= self.max_validation_retries:
                    raise
                instructions = _build_multimodal_retry_instructions(self.system_message, error)

        raise RuntimeError("unreachable validation retry loop state")

    async def _predict_media(self, value: str, file_bytes: bytes | None) -> ResponseFormat | None:
        async with self._request_semaphore:
            builder = AsyncMultimodalContentBuilder(client=self.client)
            input_messages, uploads = await builder.build_with_uploads(value, file_bytes=file_bytes)
            try:
                return await self._request_multimodal(input_messages)
            finally:
                await builder.cleanup_uploads(uploads)

    @observe(_LOGGER)
    async def _predict_chunk(self, user_messages: list[str]) -> list[ResponseFormat | None]:
        """Process a minibatch, routing inputs by type (async).

        When ``self.multimodal`` is ``False`` (default), all inputs are treated
        as plain text.  When ``True``, text-readable files are inlined and
        batched; binary files and images use individual multimodal calls.

        Args:
            user_messages (list[str]): Unique input strings for this minibatch.

        Returns:
            list[ResponseFormat | None]: Responses aligned to *user_messages*.
        """
        if not self.multimodal:
            messages = [Message[str](id=i, body=m) for i, m in enumerate(user_messages)]
            return await self._predict_text(messages)

        text, media = _partition_inputs(user_messages)
        results: list[ResponseFormat | None] = [None] * len(user_messages)

        if text:
            text_messages = [Message[str](id=i, body=body) for i, body in enumerate(text.values())]
            text_results = await self._predict_text(text_messages)
            for orig_idx, result in zip(text, text_results):
                results[orig_idx] = result

        if media:
            tasks = [asyncio.create_task(self._predict_media(*item)) for item in media.values()]
            cancelled = False
            try:
                remaining = set(tasks)
                while remaining:
                    finished, remaining = await asyncio.wait(remaining, return_when=asyncio.FIRST_COMPLETED)
                    if any(task.cancelled() or task.exception() is not None for task in finished):
                        break
            except asyncio.CancelledError:
                cancelled = True
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                pending = asyncio.gather(*tasks, return_exceptions=True)
                while True:
                    try:
                        media_results = await asyncio.shield(pending)
                        break
                    except asyncio.CancelledError:
                        cancelled = True
            errors = [outcome for outcome in media_results if isinstance(outcome, Exception)]
            if len(errors) > 1:
                if any(_is_cleanup_failure(error) for error in errors):
                    raise ExceptionGroup("Multimodal processing and cleanup failed", errors)
                raise RuntimeError(
                    f"Multimodal requests failed: {'; '.join(str(error) for error in errors)}"
                ) from errors[0]
            if errors:
                raise errors[0]
            if cancelled or any(isinstance(outcome, asyncio.CancelledError) for outcome in media_results):
                raise asyncio.CancelledError
            for idx, result in zip(media, media_results):
                results[idx] = cast(ResponseFormat | None, result)

        return results

    async def _predict_text(self, messages: list[Message[str]]) -> list[ResponseFormat | None]:
        batches = await asyncio.to_thread(
            _plan_response_batches,
            messages,
            self.model_name,
            self._vectorized_system_message,
            self.response_format,
            self.limits,
            self.max_validation_retries,
            self.api_kwargs,
        )
        results: dict[int, ResponseFormat] = {}
        for batch in batches:
            async with self._request_semaphore:
                response = await self._request_llm(batch)
            if response.output_parsed:
                results.update({message.id: message.body for message in response.output_parsed.assistant_messages})
        return [results.get(message.id) for message in messages]

    @observe(_LOGGER)
    async def parse(self, inputs: list[str]) -> list[ResponseFormat | None]:
        """Batched predict (async).

        Args:
            inputs (list[str]): Prompts that require responses. Duplicates are de‑duplicated.

        Returns:
            list[ResponseFormat | None]: Assistant responses aligned to ``inputs``.
                An absent parsed result is returned as ``None`` and cached.
        """
        return await self._parse(inputs, scoped=False)

    async def _parse(self, inputs: list[str], *, scoped: bool) -> list[ResponseFormat | None]:
        bound = _for_call(self, responses=True)
        keys = [_cache_key_for_input(value, multimodal=self.multimodal) for value in inputs]
        if scoped:
            scope = _parse_scope(
                self.response_format,
                self._vectorized_system_message,
                self.model_name,
                multimodal=self.multimodal,
                persistent=isinstance(self.cache.cache, DuckDBCacheBackend),
            )
            scoped_keys, mapper = _scope_inputs(keys, scope, bound._predict_chunk)
            results = _restore_parse_types(self.response_format, await self.cache.map(scoped_keys, mapper))
        else:
            results = [_copy_parse_value(value) for value in await self.cache.map(keys, bound._predict_chunk)]
        if self.multimodal:
            _ensure_files_unchanged(keys)
        return results
