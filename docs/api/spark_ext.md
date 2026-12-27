# Spark Extension

## Switching providers

Call `setup(spark, api_key=...)` for OpenAI or
`setup_azure(spark, base_url=..., api_key=...)` for an Azure OpenAI resource
before creating AI UDFs. Calling either after the other clears the unused
provider credentials from the driver and masks keys inherited by Spark Python
workers. An Azure setup without an API key also masks any inherited Azure API
key, allowing Entra ID authentication. The worker environment uses empty
values to override credentials that a running executor JVM may have inherited;
restart Spark if the executor JVM itself must forget previously configured
secrets.

Use setup calls sequentially and register fresh UDFs after switching. Spark
setup replaces previously registered clients, including explicit driver
clients, without closing them. Keep a reference to close any clients you own.
An invocation closes a Fabric client it created and leaves configured clients
open. When switching away from `setup_entra_id`, OpenAIVec restores the prior
identity where its own overrides are still in place. A keyless Azure setup
can therefore use an ambient service principal. Driver and worker environments
must provide equivalent credentials for the same route to be selected.

## Concurrency and Cache Scope

`max_concurrency=8` limits concurrent batch requests within one partition
invocation of one UDF. It is not an executor-wide or cluster-wide limit.
With `P` simultaneous invocations at the same setting, the aggregate upper
bound is `max_concurrency * P`. One executor can run several tasks, so executor
count alone is not enough to calculate this bound.

The invocation processes Arrow batches sequentially on a shared event loop
with a bounded cache. Text and media share the request limit within each batch.
Separate invocations do not share caches or a limiter, even when they
use the same UDF or encounter identical inputs. Repeated Spark actions, task
retries, speculative attempts, and multiple UDF expressions can cause new API
requests; caching is not an exactly-once execution guarantee.

Start with `max_concurrency=1` for a small validation workload, then tune it
against simultaneous task slots and provider request/token quotas. Lower the
per-invocation limit or reduce active Spark task slots when necessary. This is
a concurrency control, not a requests-per-second limiter. A cluster-wide quota
requires coordination outside these UDFs. `batch_size` and embedding request
limits determine request contents independently.

## Input, return types, and registration

AI UDF builders return a Spark function. Register it with `spark.udf.register`
to use it from Spark SQL. Text UDF inputs must contain strings. When nullable
text has a meaningful default, supply it before applying the UDF. Embeddings
also require non-empty strings and return `ArrayType(FloatType())`.

`parse_udf` accepts an explicit `str` or Pydantic model. Omitting the format
requires both the example table and field names and runs schema inference once
when building the UDF. The inference sample is drawn without replacement from
the examples and must contain text values. An explicit format skips inference.

Spark transports the Pydantic class with the UDF to keep validation constraints,
custom validators and aliases. OpenAIVec copies the response model with a custom
pickler and sends those bytes with the UDF. Workers load that pickled copy on
each invocation. Install the same application modules and versions on the driver
and workers. A local model must have resolved types.
OpenAIVec omits Pydantic's saved namespace of local variables when copying the
class. Local and `__main__` enums keep aliases and non-canonical `Flag` /
`IntFlag` members such as `NONE = 0` or `ALL = READ | WRITE`. Validators still
carry their actual dependencies. Keep clients and secrets out of closures.
Classes that Spark cannot serialize and excluded fields are rejected during
registration. The worker checks the model schema before sending requests. Arrow
columns use the Python field names, for example `is_` for the translation alias
`is`.

Text responses use `StringType`, and an absent parsed text response becomes
SQL `NULL`. Structured responses use a `StructType` whose fields appear in
Pydantic model order. An absent structured response produces null values for
those fields, including when an Arrow batch has no parsed result at all.
`typing.Optional[T]` and `T | None` map to Spark's type for `T`. A union with
multiple non-null alternatives raises `ValueError`. Common field mappings are
`str` to `StringType`, `int` to `LongType`, `float` to `DoubleType`, `bool`
to `BooleanType`, `list[T]` to `ArrayType`, and nested models to `StructType`.
Integers outside `[-2**63, 2**63 - 1]` raise a worker error identifying the
field path, including any nested field and array index. Missing results do not
round large integer values in other rows.

`Literal` fields use the same Spark type as their non-null choices:
`Literal[0, 1]` is `LongType`, `Literal[True, False]` is `BooleanType`,
and string literals remain `StringType`. Optional fields and array elements
follow the same rule. A domain with no non-null choice, mixed types
(including `bool` mixed with `int`), unsupported types, or an out-of-range
integer is rejected at registration with the field path. For example,
`Row.details[].codes[]` identifies an annotation inside two arrays.

`Enum` subclasses follow the same value-based rule, including `StrEnum`,
`IntEnum`, indirect subclasses, and plain `Enum` classes whose non-null member
values share one type among `str`, `int`, `float`, and `bool`. Those map to
`StringType`, `LongType`, `DoubleType`, and `BooleanType`, respectively. Empty,
null-only, mixed-type, unsupported-value, non-finite float, and out-of-range
integer enums are rejected at registration with the field path. Local and
notebook enums with aliases or non-canonical `Flag` / `IntFlag` members travel
with the UDF the same way as other local response models.

**Schema migration:** Structured numeric fields were previously Spark `INT`
(`IntegerType`) and `FLOAT` (`FloatType`). Update downstream schemas or tables
to `BIGINT` (`LongType`) and `DOUBLE` (`DoubleType`), including nested and array
fields. If a consumer must retain its old schema, cast explicitly after
checking that narrowing is safe for its data. Integer and boolean `Literal`
fields also no longer declare `StringType`. These changes do not affect the
`ArrayType(FloatType())` returned by `embeddings_udf()` or the `FloatType`
returned by `similarity_udf()`. The latter requires equal vector dimensions
for every row it processes.

`count_tokens_udf()` uses `o200k_base` and yields zero for non-string inputs,
including SQL `NULL`. `split_to_chunks_udf()` uses the same encoding and yields
an empty array for non-string inputs. A string is split at the literal separators,
then the trimmed, non-empty pieces are joined into chunks. Each full chunk must
fit the token limit, and an individual piece that exceeds the limit raises an
error. Both UDFs run locally in Spark workers.

## Fabric Built-in Models

Call `openaivec.spark_ext.setup_fabric(spark)` before creating AI UDFs in a Fabric
notebook. Install the package in a published Fabric Environment attached to the
notebook so the driver and Python workers use the same dependencies. Do not install
the `spark` extra over Fabric's managed PySpark.

```python
from openaivec.spark_ext import embeddings_udf, setup_fabric

setup_fabric(spark)
spark.udf.register("ai_embeddings", embeddings_udf(batch_size=2, max_concurrency=1))
result = spark.sql("""
	SELECT id, text, ai_embeddings(text) AS embedding
	FROM VALUES (0, 'apple'), (1, 'banana'), (2, 'apple') AS inputs(id, text)
""")
result.show()
```

Register each UDF in the Spark session where `spark.sql` or a notebook `%%sql`
cell will call it. These registrations are available in Spark SQL. The Lakehouse
SQL analytics endpoint has its own separate T-SQL session and syntax.

Each partition invocation creates its Fabric async client on demand and closes
it before closing the invocation's event loop. OpenAI/Azure clients from the
existing configuration remain caller-owned.
See [Fabric authentication](../authentication.md#spark-udfs) for setup, model defaults,
and preview limitations.

::: openaivec.spark_ext
