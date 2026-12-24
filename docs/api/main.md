# Main Package API

The main `openaivec` package provides the core classes for AI-powered data processing.

## Configuration

Client and model configuration helpers. These are the canonical entry points
for setting up OpenAI / Azure OpenAI credentials, Fabric built-in models, and model
names. Configuration is shared within the current Python process; Spark executors
require their own setup. See the [authentication guide](../authentication.md).

::: openaivec.setup_fabric

::: openaivec.set_client

::: openaivec.get_client

::: openaivec.set_async_client

::: openaivec.get_async_client

::: openaivec.set_responses_model

::: openaivec.get_responses_model

::: openaivec.set_embeddings_model

::: openaivec.get_embeddings_model

## Batching and caching

`BatchCache` and `AsyncBatchCache` group missing input keys in first-occurrence
order and reconstruct results in the original input order, including duplicates.
A mapper must return one result per input in that order. The cache checks result
count and stores successful results, including `None`. Overlapping calls on one
cache instance wait for the current owner of a missing key. If the owner fails,
waiters are released and may recompute missing keys. A caller completes reclaimed
work before waiting again. Previously completed chunks can remain cached after a
later chunk fails.

A positive `batch_size` sets the maximum number of keys in a cache chunk.
`batch_size=None` lets the timing-based suggester adapt the size, targeting 30 to
60 seconds per measured batch. Only successful measurements with the expected
result count contribute to the estimate. `min_batch_size` is a floor for the
next adaptive target. A short tail or size recovery can still issue smaller
requests. A nonpositive setting groups all remaining owned keys in one cache
chunk. Endpoint request limits and size-error recovery can split
any of these chunks. For prediction failures with HTTP 413 or a recognized
context or request-size error, the cache bisects the chunk, preserves order,
and lowers the next adaptive size. Upload and deletion failures propagate without
splitting. It allows up to 16 split levels, propagates an irreducible size error, and
leaves other errors to their owning layer. An async cache instance limits mapper
calls across overlapping operations using its shared `max_concurrency`.

On one `AsyncBatchResponses` instance, text and media share a single request
limit, including overlapping calls. A slot covers a text request and its retries
or a media request with its upload, retries and cleanup. Independent instances
have separate limits. These limits assume sequential SDK operations per slot.

On failure or cancellation the async mapper cancels outstanding workers and
waits for them to finish before releasing remaining keys. Progress depends on
the event loop scheduling waiters and workers eventually returning or handling
cancellation. Cache retention limits can be exceeded while calls are active.

Progress bars require `show_progress=True` and a kernel-backed notebook.

Cache backends may provide bulk reads, writes, and recency updates, with per-key
operations as the fallback. Bulk reads retain cached `None` and leave recency
unchanged until results are consumed. Optional retention limits evict the
least recently used entries after the last active call exits. Each successful
map touches each distinct key once in first-occurrence order. For example,
`[1, 2, 1]` returns three results and retains key `2` at capacity one.
`DuckDBCacheBackend` supports reuse across successive processes through a DuckDB
file. Inferred Pydantic values are stored as versioned data, then rebuilt and
revalidated when read. Other supported values retain their pickle format; open
only cache files you trust. Incompatible records raise an error instead of
silently causing new provider calls. If entries are incompatible or you roll
back to a version without the inferred-value format, choose a new cache table.
Isolate caches by operation and settings; core wrappers do not put those
settings in the key. Call `clear()` (or await it on an async cache) only after
processing finishes. Clear removes persistent cache rows too. Call the DuckDB
backend's `close()` to close its connection while retaining persisted rows.

## Core Classes

All core functionality is accessible through the main package imports:

::: openaivec.BatchResponses

::: openaivec.AsyncBatchResponses

### Provider options

Use `extra_body` for provider-specific extensions. Both Embeddings and Responses
reject `input` or `model` in that mapping, even when a value matches the request.
Responses also reserves `instructions`, `text`, `text_format` and `max_output_tokens`.
Pass `max_output_tokens` directly so the planner can count it. Pass options such
as `text={"verbosity": "low"}` directly to preserve the generated format.
Schema inference applies the same Responses checks.

### Responses request budgets

Text Responses requests are planned against a conservative **128,000-token**
context estimate and **128 items** per request, independently of cache
`batch_size`. Each request includes the serialized input envelope, vectorized
instructions, generated structured-output schema, a 32-token framing allowance,
256 expected output tokens per item, and a 256-token validation-feedback
allowance when validation corrections are enabled.
`batch_size=None` remains adaptive; fixed sizes and nonpositive sizes also
respect the request budget. Per-row estimates guide batch sizing, but the
planner counts the complete serialized envelope before accepting each batch.
Validation corrections count the amended instructions against the same budget.
An oversized single text input raises `ValueError`
before any requests for that cache chunk are sent. Results preserve IDs, order,
and cache deduplication across request splits. Parsed results must include each
request ID exactly once. Invalid IDs enter the validation correction path, and
an absent parsed result produces a cacheable `None` for each affected input.
The cache publishes a chunk after all its subrequests succeed. If one returns
invalid IDs and exhausts its corrections, earlier completed cache chunks remain
available. Successful subrequests in the failing chunk can run again.

Check the actual **context window and output requirements** of your model or
Azure deployment. The default is not model metadata and token counts are
estimates, not a guarantee against server-side request limits. Override the
limits and tokenizer when deployment metadata is unavailable:

```python
from openaivec import BatchResponses, ResponseLimits

responses = BatchResponses.of(
    client,
    "my-deployment",
    "Summarize each item.",
    batch_size=64,
    limits=ResponseLimits(
        max_request_tokens=32000,
        max_inputs=32,
        expected_output_tokens_per_item=512,
        encoding_name="o200k_base",
    ),
)
```

The same `limits` option works on `AsyncBatchResponses.of`, both `of_task`
factories, and direct constructors. A top-level `max_output_tokens` value is
reserved when larger than the sum of the per-item allowances. The planner applies
to batched text inputs. Individual multimodal requests have their own path.

### Multimodal files and URLs

Set `multimodal=True` to classify local images and binary documents, or image
and document URLs, by their file extension. Signed URL query parameters are
preserved in the request and excluded from media-type classification. The wrapper
rejects existing local audio files and HTTP(S) audio URLs with `.mp3` or `.wav`
extensions.

Local text files are read into the text batch and local images are inlined.
Local binary documents are uploaded to the Files API as **temporary,
request-owned files**. Validation correction attempts reuse the same upload.
The wrapper requests its deletion after the final attempt, including when the
request fails or the async caller cancels. The Files API may fail to delete it,
in which case the cleanup error is propagated. Async cleanup awaits the deletion
attempt. The caller remains responsible for any files uploaded directly
through the OpenAI client or through the internal builder's standalone
`build()` method. The cache identifies local files by their contents as well
as path, so a changed file does not reuse an earlier result. Each input's
category is fixed when the wrapper selects its cache key. A literal path that
becomes a file while queued stays literal for that call. A later call can
select the new file and use its content-specific key.

Some mounted filesystems update only `ctime` when a cold read populates their
local cache. This transition permits **one additional read**, which must start
from the first read's final metadata, remain metadata-stable, and reproduce the
same content hash or identical bytes. Changed contents, device/inode, size or
modification time, repeated `ctime` changes, removals, and replacements still
raise an error. Images and document uploads use the exact bytes verified against
the cache-key hash; cache hits are also rechecked before returning results.

Use an existing local mount path, such as `/lakehouse/default/Files/slip.jpg`.
This behavior requires no Fabric-specific code or additional dependencies and
does not add direct `abfss://` URI loading.

::: openaivec.ResponseLimits

::: openaivec.BatchEmbeddings

::: openaivec.AsyncBatchEmbeddings

## Prompt Building

::: openaivec.FewShotPromptBuilder
