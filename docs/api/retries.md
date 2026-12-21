# Transport Retries

Transport retries have one owner. By default, `retry_policy=None` delegates
them entirely to the supplied OpenAI SDK client. Its `max_retries`, timeout,
authentication, transport, and ownership remain unchanged. For example, an SDK
client with `max_retries=2` makes at most three HTTP attempts for one request.
`max_retries=0` makes one.

Use `RetryPolicy` to replace the SDK's transport retry settings for an operation:

```python
from openai import OpenAI
from openaivec import BatchResponses, RetryPolicy

with OpenAI() as client:
    responses = BatchResponses.of(
        client,
        "gpt-6-luna",
        "Summarize each input",
        reasoning={"effort": "none"},
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_delay=0.5,
            max_delay=8.0,
            max_elapsed=60.0,
        ),
    )
    result = responses.parse(["The order arrived on time."])
```

The policy is accepted by synchronous and asynchronous Responses, Embeddings,
schema inference, pandas accessors, and Spark/DuckDB UDF factories. It is an
openaivec control, never an API request parameter. Per-call client settings
disable SDK retries without mutating or closing the caller's client or shared
transport. The caller remains responsible for closing that client.

## Attempts and Delays

`max_attempts=3` counts the initial HTTP attempt. Use `max_attempts=1` for
fail-fast transport behavior. Connection errors, timeouts, HTTP 408, 409, 429,
and status codes of 500 or higher are retryable. A server
`x-should-retry: false` header disables status retries. Other API errors
propagate immediately.

Explicit policies use full-jitter exponential delays, starting with a ceiling
of `min(initial_delay, max_delay)` and doubling up to `max_delay`. Both delay
limits are finite and nonnegative. Setting `initial_delay=0` disables fallback
jitter delays. A valid `Retry-After` response header takes precedence: numeric
seconds and HTTP dates are honored without shortening the server's wait with
jitter. Malformed, negative, or non-finite values fall back to local jitter;
a past HTTP date allows an immediate retry.

If the server wait exceeds `max_delay`, the original API error is raised without
retrying early. Otherwise, if that wait reaches or exceeds the remaining batch deadline,
`TimeoutError` is raised with the API error as its cause. Setting `max_delay=0`
therefore stops retries on a positive server-requested wait. Exhaustion logs
only the exception type and attempt count, not prompts or keys.

## Deadlines

`max_elapsed=None` leaves the elapsed-time budget unset. A positive finite
value measures monotonic elapsed seconds across requests and retry waits:

- Text Responses: one planned API request and all its validation corrections.
  Each API request from the same cache chunk has its own budget.
- Schema inference: one inference call and all its validation corrections.
- Embeddings: one cache batch, including token planning and provider-limit
  subrequests, which share that budget. If the cache recovers from a recognized
  provider size error by invoking the embedding mapper again with smaller chunks,
  each invocation receives a new budget.
- Multimodal Responses: one media item's Responses request and any validation
  corrections. File loading, upload, and deletion use separate SDK calls and
  are outside this budget.

The deadline is not a limit for an entire `parse()` or `create()` operation,
its cache queue time, or all Spark partitions. Schema-less parsing gives
inference and each extraction batch separate budgets. Use an application-level
deadline when the entire workflow must be bounded.

Async requests are cancelled and awaited when the deadline expires. Sync
requests cap each HTTP timeout phase by the remaining budget and reject late
results, but cannot forcibly interrupt a blocking transport. A smaller explicit
request timeout is preserved. Deadline exhaustion raises `TimeoutError`; an
async cancellation is propagated without retrying, and cache workers are drained.

### File operation failures

Only prediction size errors are eligible for chunk splitting. A failed upload
or deletion, including HTTP 413, propagates without resubmitting the chunk.
The wrapper attempts deletion once per received file ID at the SDK boundary.
The SDK can perform its own transport retries. If deletion fails during cancellation, the
caller sees the deletion error. A successful cleanup preserves cancellation. Concurrent prediction
and cleanup errors may be reported together in an `ExceptionGroup`. The client
cannot clean up an upload whose ID never reached it.

## Validation Is Separate

`max_validation_retries=3` controls additional schema/ID corrections for batched
Responses. Schema inference's `max_retries=8` counts total inference attempts.
Neither is a transport retry count. With three HTTP attempts and three
additional response corrections, at most twelve HTTP attempts can occur for
one planned Responses request and its corrections. Other requests from the
same cache chunk have their own transport and validation budgets. The cache
may also split and retry a chunk after a recognized request-size error.

Schema-less pandas parsing and Spark and DuckDB `parse_udf()` forward the same
policy to inference and extraction. Set `max_validation_retries=0` and `max_retries=1` when no
validation correction is desired. Use `retry_policy=RetryPolicy(max_attempts=1)`
or configure the SDK with `max_retries=0` to disable transport retries too.

::: openaivec.RetryPolicy
