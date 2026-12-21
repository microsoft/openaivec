# Schema Inference

`SchemaInferer` and `AsyncSchemaInferer` use the supplied client and model for
every inference attempt. The asynchronous variant does not create or resolve a
synchronous client and propagates cancellation to the active request.

`max_retries=8` means at most eight total schema inference attempts, not eight
additional retries. It must be at least one. Missing parsed output, Pydantic
validation errors raised by the SDK, and invalid generated model definitions
receive bounded correction feedback. Each attempt sees the latest five
validation errors at most. Unrelated API or configuration errors propagate
immediately.

The pandas `series.ai.infer_schema()` and `await series.aio.infer_schema()`
methods forward API parameters such as `store`, `timeout`, `temperature`, and
`max_output_tokens` to the configured client. These options are not schema input
fields. Schema-less `.aio.parse()` also uses the configured asynchronous client
for both inference and extraction. Provide an explicit schema to skip inference.

The pandas `parse()` / `parse_with_cache()` methods and Spark and DuckDB `parse_udf()`
separate `max_retries=8` (total schema inference attempts) from
`max_validation_retries=3` (additional extraction corrections). Set the latter
to zero to disable extraction corrections. Neither option is forwarded as an
OpenAI API parameter. `store`, `timeout`, and other API options apply to both
inference and extraction; neither validation control changes transport retries.
Use `retry_policy` to apply [transport limits](retries.md) to both stages.
Spark and DuckDB `infer_schema()` also accept `max_retries`, `retry_policy`,
and API options. DuckDB infers from a bounded, non-NULL table column sample
before registering a UDF because the SQL return type must be known in advance.

Generated schemas require at least one field in each object and reject unknown
fields at every depth. Object and enum class names use `^[A-Z][A-Za-z0-9]*$`.
Field names use `^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$` and must be unique within the
containing object. The name `model_config` is reserved by Pydantic. Unit suffixes
for numeric fields and affirmative `is_` prefixes for boolean fields are prompt
guidance.

Enum and enum-array fields accept 1–24 non-blank labels before deduplication.
The model and extraction prompt use exact case-sensitive string labels and
keep the first occurrence of each label. Generated Python member names retain
the original JSON values, including labels that contain spaces or punctuation.
Every declared field is required. A field marked `nullable` may contain `null`.

`FieldSpec.minimum` and `maximum` enforce inclusive, finite numeric bounds.
Supply JSON numbers. Integer bounds use exact integers, including `9007199254740993`.
A floating-point bound on an integer field must be a whole number with magnitude
below `2**53`. Use an integer literal for larger bounds to avoid rounding.
A float field rejects integer bounds that cannot be represented exactly in
binary64. These rules apply to the generated Pydantic model. Provider and
DataFrame types may impose narrower ranges.

`FieldSpec.boolean_value` enforces a
fixed boolean. Unsupported type/constraint combinations and reversed bounds
fail model construction. Descriptions provide **semantic guidance only**; they
do not impose additional runtime constraints. The extraction prompt's field
contract is generated from the validated specification rather than trusting
the model's independently generated `inference_prompt`. Extraction validation
errors, including unexpected fields, use the bounded correction path controlled by `max_validation_retries`.
Explicit Pydantic models determine how their output is validated.

`SchemaInferenceOutput.model` builds a fresh model class on each access.
`save()` and `load()` round-trip the stored JSON, including the stored prompt.
Access `schema.task` to reuse the canonical instruction/model pair. It builds
both from the object spec, including when the stored JSON came from an older
version.

```python
import openaivec
from openai import AsyncOpenAI

async def infer():
    async with AsyncOpenAI() as client:
        inferer = openaivec.AsyncSchemaInferer(client=client, model_name="gpt-6-luna")
        return await inferer.infer_schema(
            openaivec.SchemaInferenceInput(
                examples=["Order 42 has shipped"],
                instructions="Extract order status",
            ),
            max_retries=2,
            reasoning={"effort": "none"},
            store=False,
        )
```

::: openaivec.SchemaInferer

::: openaivec.AsyncSchemaInferer

::: openaivec.SchemaInferenceInput

::: openaivec.SchemaInferenceOutput
