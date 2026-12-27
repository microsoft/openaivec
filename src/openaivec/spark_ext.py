"""Asynchronous Spark UDFs for the OpenAI and Azure OpenAI APIs.

This module provides functions (`responses_udf`, `task_udf`, `embeddings_udf`,
`count_tokens_udf`, `split_to_chunks_udf`, `similarity_udf`, `parse_udf`)
for creating asynchronous Spark UDFs that communicate with either the public
OpenAI API or Azure OpenAI using the `openaivec.spark_ext` subpackage.
It supports UDFs for generating responses, creating embeddings, parsing text,
and computing similarities asynchronously. The UDFs operate on Spark DataFrames
and leverage asyncio for improved performance in I/O-bound operations.

**Performance Optimization**: All AI-powered UDFs (`responses_udf`, `task_udf`, `embeddings_udf`, `parse_udf`)
automatically cache duplicate inputs within each partition, significantly reducing
API calls and costs when processing datasets with overlapping content.


## Setup

First, obtain a Spark session and configure authentication:

```python
from pyspark.sql import SparkSession
from openaivec.spark_ext import setup, setup_azure

spark = SparkSession.builder.getOrCreate()

# Option 1: Using OpenAI
setup(
    spark,
    api_key="your-openai-api-key",
    responses_model_name="gpt-6-luna",  # Optional: set default model
    embeddings_model_name="text-embedding-3-small"  # Optional: set default model
)

# Option 2: Using Azure OpenAI
# setup_azure(
#     spark,
#     api_key="your-azure-openai-api-key",
#     base_url="https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/",
#     responses_model_name="my-gpt4-deployment",  # Optional: set default deployment
#     embeddings_model_name="my-embedding-deployment"  # Optional: set default deployment
# )

# Option 3: Using Azure OpenAI with Entra ID (no API key)
# Set AZURE_OPENAI_BASE_URL in your environment.
# openaivec automatically uses DefaultAzureCredential when AZURE_OPENAI_API_KEY is not set.
```

Next, create UDFs and register them:

```python
from openaivec.spark_ext import responses_udf, task_udf, embeddings_udf, count_tokens_udf, split_to_chunks_udf
from pydantic import BaseModel

# Define a Pydantic model for structured responses (optional)
class Translation(BaseModel):
    en: str
    fr: str
    # ... other languages

# Register the asynchronous responses UDF with performance tuning
spark.udf.register(
    "translate_async",
    responses_udf(
        instructions="Translate the text to multiple languages.",
        response_format=Translation,
        model_name="gpt-6-luna",  # For Azure: deployment name, for OpenAI: model name
        batch_size=64,              # Rows per API request within partition
        max_concurrency=1,          # Concurrent requests per partition invocation
        reasoning={"effort": "none"},
    ),
)

# Or use a predefined task with task_udf
from openaivec.task import nlp
spark.udf.register(
    "sentiment_async",
    task_udf(nlp.sentiment_analysis()),
)

# Register the asynchronous embeddings UDF with performance tuning
spark.udf.register(
    "embed_async",
    embeddings_udf(
        model_name="text-embedding-3-small",  # For Azure: deployment name, for OpenAI: model name
        batch_size=128,                       # Larger batches for embeddings
        max_concurrency=1                     # Concurrent requests per partition invocation
    ),
)

# Register token counting, text chunking, and similarity UDFs
spark.udf.register("count_tokens", count_tokens_udf())
spark.udf.register("split_chunks", split_to_chunks_udf(max_tokens=512, sep=[".", "!", "?"]))
spark.udf.register("compute_similarity", similarity_udf())
```

You can now invoke the UDFs from Spark SQL:

```sql
SELECT
    text,
    translate_async(text) AS translation,
    sentiment_async(text) AS sentiment,
    embed_async(text) AS embedding,
    count_tokens(text) AS token_count,
    split_chunks(text) AS chunks,
    compute_similarity(embed_async(text1), embed_async(text2)) AS similarity
FROM your_table;
```

## Performance Considerations

When using these UDFs in distributed Spark environments:

- **`batch_size`**: Controls rows processed per API request within each partition.
  Recommended: 32-128 for responses, 64-256 for embeddings.

- **`max_concurrency`**: Sets concurrent API requests per partition invocation (default 8).
    Each invocation has an independent limiter; no executor-wide or cluster-wide limiter is shared.
    Start with 1 and size it using available task slots and model quota.

- **Rate Limit Management**: Monitor OpenAI API usage when scaling concurrent Spark tasks.
    This limits in-flight requests, not requests per second.

With P simultaneous partition invocations, the combined bound is max_concurrency * P.
For example, 5 simultaneous invocations with max_concurrency=8 can issue up to 40 requests.

Note: AI-powered UDFs reuse one asyncio event loop and cache across Arrow batches within an
invocation. Caches are not shared across invocations. Repeated actions, task retries, speculation,
and multiple UDFs can send requests again; exactly-once API execution is not guaranteed.
"""

import logging
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from functools import partial
from io import BytesIO
from pickle import PicklingError
from types import UnionType
from typing import Annotated, TypeVar, Union, cast, get_args, get_origin

import numpy as np
import pandas as pd
import pyarrow as pa
import tiktoken
from openai import AsyncOpenAI
from pydantic import BaseModel
from pyspark import SparkContext, cloudpickle
from pyspark.sql import SparkSession
from pyspark.sql.classic.dataframe import DataFrame as ClassicDataFrame
from pyspark.sql.pandas.functions import pandas_udf
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DataType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)
from pyspark.sql.udf import UserDefinedFunction
from typing_extensions import Literal

from openaivec._cache import AsyncBatchCache
from openaivec._cache.proxy import DEFAULT_MANAGED_CACHE_SIZE
from openaivec._embeddings import AsyncBatchEmbeddings, EmbeddingLimits
from openaivec._fabric import provide_async_fabric_client
from openaivec._model import EmbeddingsModelName, PreparedTask, ResponsesModelName
from openaivec._provider import CONTAINER, _register_environment_clients, get_async_client
from openaivec._provider import setup_fabric as _setup_fabric
from openaivec._responses import AsyncBatchResponses
from openaivec._retry import RetryPolicy
from openaivec._schema import SchemaInferenceInput, SchemaInferenceOutput, SchemaInferer
from openaivec._util import TextChunker, run_partition_async

__all__ = [
    "count_tokens_udf",
    "embeddings_udf",
    "infer_schema",
    "parse_udf",
    "responses_udf",
    "setup",
    "setup_azure",
    "setup_entra_id",
    "setup_fabric",
    "similarity_udf",
    "split_to_chunks_udf",
    "task_udf",
]


_LOGGER: logging.Logger = logging.getLogger(__name__)
PartitionResult = TypeVar("PartitionResult")
_SparkResponseFormat = TypeVar("_SparkResponseFormat", bound=str | BaseModel)


@dataclass(frozen=True)
class _FabricSparkConfig:
    api_version: str


@dataclass
class _PartitionClient:
    factory: Callable[[], AsyncOpenAI]
    owned: bool
    client: AsyncOpenAI | None = None

    @classmethod
    def of(cls, fabric_config: _FabricSparkConfig | None) -> "_PartitionClient":
        if fabric_config is None:
            return cls(factory=get_async_client, owned=False)
        return cls(factory=partial(provide_async_fabric_client, api_version=fabric_config.api_version), owned=True)

    def get(self) -> AsyncOpenAI:
        if self.client is None:
            self.client = self.factory()
        return self.client

    async def close(self) -> None:
        if self.owned and self.client is not None:
            await self.client.close()


@dataclass(frozen=True, repr=False)
class _SparkCredentials:
    """Keep track of setup overrides separately from the ambient identity."""

    worker: dict[str, str]
    values: dict[str, str]
    driver_before: dict[str, str | None]
    worker_before: dict[str, str | None]

    def release(self) -> None:
        for name, written in self.values.items():
            # Leave edits made by the application since setup alone.
            if os.environ.get(name) == written:
                previous = self.driver_before[name]
                if previous is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = previous
            if self.worker.get(name) == written:
                # An absent override would allow a worker's inherited value through.
                self.worker[name] = self.worker_before[name] or ""


def _release_spark_credentials() -> None:
    if CONTAINER.is_registered(_SparkCredentials):
        CONTAINER.resolve(_SparkCredentials).release()
        CONTAINER.unregister(_SparkCredentials)


def _setup_environment(
    spark: SparkSession, values: dict[str, str], responses_model_name: str | None, embeddings_model_name: str | None
) -> None:
    worker = spark.sparkContext.environment
    _release_spark_credentials()
    if CONTAINER.is_registered(_FabricSparkConfig):
        CONTAINER.unregister(_FabricSparkConfig)
    CONTAINER.register(SparkSession, lambda: spark)
    CONTAINER.register(SparkContext, lambda: CONTAINER.resolve(SparkSession).sparkContext)
    for name in ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_BASE_URL"):
        if name not in values:
            os.environ.pop(name, None)
            worker[name] = ""
    overrides = _SparkCredentials(
        worker, values, {name: os.environ.get(name) for name in values}, {name: worker.get(name) for name in values}
    )
    os.environ.update(values)
    worker.update(values)
    CONTAINER.register_instance(_SparkCredentials, overrides)
    _register_environment_clients()
    if responses_model_name:
        CONTAINER.register(ResponsesModelName, lambda: ResponsesModelName(responses_model_name))
    if embeddings_model_name:
        CONTAINER.register(EmbeddingsModelName, lambda: EmbeddingsModelName(embeddings_model_name))


def setup_fabric(
    spark: SparkSession,
    *,
    responses_model_name: str = "gpt-5.1",
    embeddings_model_name: str = "text-embedding-ada-002",
    api_version: str = "2025-04-01-preview",
) -> None:
    """Use Fabric built-in models on the notebook driver and Spark workers.

    Call before constructing AI UDFs. Each UDF captures only non-secret
    configuration. Workers create their own runtime-authenticated HTTP client
    inside the partition event loop and close it when the partition finishes.
    No driver tokens, HTTP clients, or service-principal secrets are serialized.

    Args:
        spark (SparkSession): The Fabric notebook Spark session.
        responses_model_name (str): Built-in response model, default ``gpt-5.1``.
        embeddings_model_name (str): Built-in embedding model, default
            ``text-embedding-ada-002``.
        api_version (str): Fabric-supported Azure OpenAI API version.

    Raises:
        RuntimeError: The Fabric notebook authentication helpers are unavailable.
        ValueError: A model name or API version is empty.

    Example:
        >>> from openaivec.spark_ext import embeddings_udf, setup_fabric
        >>> setup_fabric(spark)  # doctest: +SKIP
        >>> embed = embeddings_udf(batch_size=2, max_concurrency=1)  # doctest: +SKIP
        >>> result = df.withColumn("embedding", embed("text"))  # doctest: +SKIP

    Notes:
        Install compatible dependencies in a published Fabric Environment
        attached to the notebook. Do not install the ``spark`` extra over
        Fabric's managed PySpark. Built-in models are a capacity-billed preview.
        Close resolved driver clients before replacing their configuration.
    """
    _setup_fabric(
        responses_model=responses_model_name,
        embeddings_model=embeddings_model_name,
        api_version=api_version,
    )
    _release_spark_credentials()
    CONTAINER.register(SparkSession, lambda: spark)
    CONTAINER.register(SparkContext, lambda: CONTAINER.resolve(SparkSession).sparkContext)
    CONTAINER.register(_FabricSparkConfig, lambda: _FabricSparkConfig(api_version=api_version))


def setup(
    spark: SparkSession, api_key: str, responses_model_name: str | None = None, embeddings_model_name: str | None = None
):
    """Setup OpenAI authentication and default model names in Spark environment.
    1. Configures OpenAI API key in SparkContext environment.
    2. Configures OpenAI API key in local process environment.
    3. Clears Azure OpenAI credentials on the driver and masks inherited worker credentials.
    4. Optionally registers default model names for responses and embeddings in the DI container.

    Args:
        spark (SparkSession): The Spark session to configure.
        api_key (str): OpenAI API key for authentication.
        responses_model_name (str | None): Default model name for response generation.
            If provided, registers `ResponsesModelName` in the DI container.
        embeddings_model_name (str | None): Default model name for embeddings.
            If provided, registers `EmbeddingsModelName` in the DI container.

    Example:
        ```python
        from pyspark.sql import SparkSession
        from openaivec.spark_ext import setup

        spark = SparkSession.builder.getOrCreate()
        setup(
            spark,
            api_key="sk-***",
            responses_model_name="gpt-6-luna",
            embeddings_model_name="text-embedding-3-small",
        )
        ```
    """

    _setup_environment(spark, {"OPENAI_API_KEY": api_key}, responses_model_name, embeddings_model_name)


def setup_azure(
    spark: SparkSession,
    api_key: str | None = None,
    base_url: str | None = None,
    responses_model_name: str | None = None,
    embeddings_model_name: str | None = None,
):
    """Setup Azure OpenAI authentication and default model names in Spark environment.
    1. Configures Azure OpenAI base URL in SparkContext environment.
    2. Optionally configures Azure OpenAI API key in SparkContext environment.
    3. Configures Azure OpenAI base URL in local process environment.
    4. Optionally configures Azure OpenAI API key in local process environment.
    5. Clears the OpenAI key on the driver and masks inherited worker credentials.
    6. Optionally registers default model names for responses and embeddings in the DI container.

    Note:
        For API-key authentication, provide ``api_key``. For Entra ID authentication,
        omit ``api_key`` and configure only ``base_url``.
    Args:
        spark (SparkSession): The Spark session to configure.
        api_key (str | None): Azure OpenAI API key for authentication. When not
            provided, ``AZURE_OPENAI_API_KEY`` is cleared and Entra ID can be used.
        base_url (str | None): Base URL for the Azure OpenAI resource. Required.
        responses_model_name (str | None): Default model name for response generation.
            If provided, registers `ResponsesModelName` in the DI container.
        embeddings_model_name (str | None): Default model name for embeddings.
            If provided, registers `EmbeddingsModelName` in the DI container.

    Example:
        ```python
        from pyspark.sql import SparkSession
        from openaivec.spark_ext import setup_azure

        spark = SparkSession.builder.getOrCreate()
        setup_azure(
            spark,
            api_key="azure-key",
            base_url="https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/",
            responses_model_name="gpt4-deployment",
            embeddings_model_name="embedding-deployment",
        )
        ```
    Raises:
        ValueError: If ``base_url`` is not provided.
    """
    if base_url is None:
        raise ValueError("base_url is required")

    values = {"AZURE_OPENAI_BASE_URL": base_url}
    if api_key:
        values["AZURE_OPENAI_API_KEY"] = api_key
    _setup_environment(spark, values, responses_model_name, embeddings_model_name)


def setup_entra_id(
    spark: SparkSession,
    base_url: str,
    tenant_id: str,
    client_id: str,
    client_secret: str | None = None,
    kv_url: str | None = None,
    kv_secret_name: str | None = None,
    responses_model_name: str | None = None,
    embeddings_model_name: str | None = None,
):
    """Setup Entra ID (Service Principal) authentication for Spark environment.

    Configures Azure OpenAI with Service Principal credentials using
    ``ClientSecretCredential``.
    Propagates credentials to both the local process and Spark executors
    via ``sc.environment``.

    The client secret can be provided directly via ``client_secret``, or
    retrieved from Key Vault via ``kv_url`` and ``kv_secret_name`` (requires
    ``notebookutils`` on the Fabric driver).

    Note:
        Any existing ``OPENAI_API_KEY`` or ``AZURE_OPENAI_API_KEY`` is
        cleared to ensure the Entra ID path is used.

    Args:
        spark (SparkSession): The Spark session to configure.
        base_url (str): Base URL for the Azure OpenAI resource
            (e.g. ``"https://YOUR-RESOURCE.services.ai.azure.com/openai/v1/"``).
        tenant_id (str): Entra ID tenant ID.
        client_id (str): Service Principal (App Registration) client ID.
        client_secret (str | None): Service Principal client secret.
            If ``None``, the secret is retrieved from Key Vault using
            ``kv_url`` and ``kv_secret_name``.
        kv_url (str | None): Azure Key Vault URL for secret retrieval.
            Required when ``client_secret`` is ``None``.
        kv_secret_name (str | None): Secret name in Key Vault.
            Required when ``client_secret`` is ``None``.
        responses_model_name (str | None): Default model name for response generation.
            If provided, registers ``ResponsesModelName`` in the DI container.
        embeddings_model_name (str | None): Default model name for embeddings.
            If provided, registers ``EmbeddingsModelName`` in the DI container.

    Raises:
        ValueError: If neither ``client_secret`` nor both ``kv_url`` and
            ``kv_secret_name`` are provided.

    Example:
        ```python
        from pyspark.sql import SparkSession
        from openaivec.spark_ext import setup_entra_id

        spark = SparkSession.builder.getOrCreate()

        # Option 1: Provide client_secret directly
        setup_entra_id(
            spark,
            base_url="https://YOUR-RESOURCE.services.ai.azure.com/openai/v1/",
            tenant_id="your-tenant-id",
            client_id="your-client-id",
            client_secret="your-secret",
        )

        # Option 2: Retrieve from Key Vault (Fabric driver only)
        setup_entra_id(
            spark,
            base_url="https://YOUR-RESOURCE.services.ai.azure.com/openai/v1/",
            tenant_id="your-tenant-id",
            client_id="your-client-id",
            kv_url="https://YOUR-KEYVAULT.vault.azure.net/",
            kv_secret_name="your-secret-name",
        )
        ```
    """
    if client_secret is None:
        if not kv_url or not kv_secret_name:
            raise ValueError(
                "Either client_secret or both kv_url and kv_secret_name must be provided. "
                "Use kv_url/kv_secret_name to retrieve the secret from Key Vault on a Fabric driver."
            )
        try:
            import notebookutils as nbu  # ty: ignore[import-not-found]  # Provided by Fabric.
        except ImportError:
            raise ValueError(
                "notebookutils is not available. Key Vault retrieval via kv_url/kv_secret_name "
                "is only supported on the Microsoft Fabric driver."
            )
        client_secret = nbu.credentials.getSecret(kv_url, kv_secret_name)
        if not client_secret:
            raise ValueError(
                f"Key Vault returned an empty secret for {kv_secret_name!r} at {kv_url!r}. "
                "Verify the secret exists and has a non-empty value."
            )

    _setup_environment(
        spark,
        {
            "AZURE_OPENAI_BASE_URL": base_url,
            "AZURE_TENANT_ID": tenant_id,
            "AZURE_CLIENT_ID": client_id,
            "AZURE_CLIENT_SECRET": client_secret,
        },
        responses_model_name,
        embeddings_model_name,
    )


def _is_signed_long(value: object) -> bool:
    return type(value) is int and -(2**63) <= value < 2**63


def _python_type_to_spark(python_type, path: str | None = None) -> DataType:
    origin = get_origin(python_type)
    location = f"Spark field {path}: " if path is not None else ""

    # Unwrap Annotated[T, ...] and map the underlying type T.
    if origin is Annotated:
        annotated_type = get_args(python_type)[0]
        return _python_type_to_spark(annotated_type, path)

    # For list types (e.g., list[int])
    if origin is list:
        # Retrieve the inner type and recursively convert it
        inner_type = get_args(python_type)[0]
        return ArrayType(_python_type_to_spark(inner_type, f"{path}[]" if path is not None else None))

    elif origin in (Union, UnionType):
        args = get_args(python_type)
        non_none_args = [arg for arg in args if arg is not type(None)]
        if len(args) == 2 and len(non_none_args) == 1:
            return _python_type_to_spark(non_none_args[0], path)
        raise ValueError(f"{location}Unsupported Union type: {python_type}")

    elif origin is Literal:
        values = [value for value in get_args(python_type) if value is not None]
        kinds = {type(value) for value in values}
        if len(kinds) != 1 or not kinds <= {bool, int, str}:
            raise ValueError(f"{location}Unsupported Literal type: need one non-null kind (int, bool, or str)")
        kind = kinds.pop()
        if kind is int and not all(_is_signed_long(value) for value in values):
            raise ValueError(f"{location}Literal choices must fit a signed 64-bit integer")
        return _python_type_to_spark(kind, path)

    # Map Enum subclasses from their non-null member value type.
    elif isinstance(python_type, type) and issubclass(python_type, Enum):
        values = [member.value for member in python_type.__members__.values() if member.value is not None]
        kinds = {type(value) for value in values}
        if len(kinds) != 1 or not kinds <= {bool, int, float, str}:
            raise ValueError(f"{location}Unsupported Enum type: need one non-null kind (int, float, bool, or str)")
        kind = kinds.pop()
        if kind is int and not all(_is_signed_long(value) for value in values):
            raise ValueError(f"{location}Enum values must fit a signed 64-bit integer")
        if kind is float and not all(math.isfinite(value) for value in values):
            raise ValueError(f"{location}Enum float values must be finite")
        return _python_type_to_spark(kind, path)

    # For nested Pydantic models (to be treated as Structs)
    elif isinstance(python_type, type) and issubclass(python_type, BaseModel):
        return _pydantic_to_spark_schema(python_type, path)

    # Basic type mapping
    elif python_type is int:
        return LongType()
    elif python_type is float:
        return DoubleType()
    elif python_type is str:
        return StringType()
    elif python_type is bool:
        return BooleanType()
    else:
        raise ValueError(f"{location}Unsupported type: {python_type}")


class _ModelPickler(cloudpickle.CloudPickler):
    """Copy local models without capturing the driver's defining scope."""

    def reducer_override(self, obj):
        reduction = super().reducer_override(obj)
        if reduction is NotImplemented or not isinstance(obj, type):
            return reduction
        if issubclass(obj, Enum):
            # cloudpickle rebuilds dynamic enums from ``iter(cls)``, which skips
            # aliases and some Flag members, then setattr's those names from state.
            match reduction:
                case (
                    factory,
                    (bases, name, qualname, _, module, _, extra),
                    (dict() as state, slots),
                    *rest,
                ) if getattr(factory, "__name__", None) == "_make_skeleton_enum":
                    members = {member_name: member.value for member_name, member in obj.__members__.items()}
                    detached = (bases, name, qualname, members, module, None, extra)
                    state = {key: value for key, value in state.items() if key not in members}
                    return (factory, detached, (state, slots), *rest)
                case _:
                    raise TypeError("Unsupported Spark dynamic class reducer")
        if not issubclass(obj, BaseModel):
            return reduction
        # Spark cloudpickle sends these classes by value. Pydantic keeps the
        # defining frame for forward references, long after types are resolved.
        # Keep validators and their actual closures, including nested classes.
        match reduction:
            case (factory, (meta, name, bases, kwargs, _, extra), (dict() as state, slots), *rest) if (
                getattr(factory, "__name__", None) == "_make_skeleton_class"
            ):
                # Suppress cloudpickle's class tracker so loading a local copy
                # cannot update an existing driver class in the same process.
                detached = (meta, name, bases, kwargs, None, extra)
                state = {**state, "__pydantic_parent_namespace__": None}
                return (factory, detached, (state, slots), *rest)
            case _:
                raise TypeError("Unsupported Spark dynamic class reducer")


def _serialize_worker_model(model: type[BaseModel]) -> bytes:
    """Pickle a resolved model for Spark workers and preflight the copy."""
    try:
        buffer = BytesIO()
        _ModelPickler(buffer).dump(model)
        payload = buffer.getvalue()
        # Round-trip only our own in-memory copy, before constructing the UDF.
        cloudpickle.loads(payload)
        return payload
    except (PicklingError, TypeError, AttributeError) as exc:
        raise TypeError("Spark cannot serialize the response model and its validators") from exc


def _worker_model(model: type[BaseModel]) -> type[BaseModel]:
    """Preflight Spark transport and capture only the resolved model."""
    return cloudpickle.loads(_serialize_worker_model(model))


def _pydantic_to_spark_schema(model: type[BaseModel], path: str | None = None) -> StructType:
    parent = path if path is not None else model.__name__
    fields = []
    for field_name, field in model.model_fields.items():
        field_path = f"{parent}.{field_name}"
        if field.exclude or getattr(field, "exclude_if", None) is not None:
            raise ValueError(f"Spark cannot represent excluded field {field_path}")
        spark_type = _python_type_to_spark(field.annotation, field_path)
        fields.append(StructField(field_name, spark_type, nullable=True))
    return StructType(fields)


def _safe_cast_str(x: str | None) -> str | None:
    try:
        if x is None:
            return None

        return str(x)
    except Exception as e:
        _LOGGER.info(f"Error during casting to str: {e}")
        return None


def _dump_struct(x: BaseModel | None) -> dict:
    """Use the declared Python column names, including when wire aliases differ."""
    if x is None:
        return {}
    row = x.model_dump(mode="json", by_alias=False)
    if not isinstance(row, dict) or row.keys() != type(x).model_fields.keys():
        raise ValueError("Serialized response fields do not match the declared Spark struct")
    return row


def _validate_long_fields(value: object, data_type: DataType, path: str = "") -> None:
    if value is None:
        return
    if isinstance(data_type, LongType):
        if not _is_signed_long(value):
            raise ValueError(f"Spark field {path!r} must be a signed 64-bit integer.")
    elif isinstance(data_type, StructType) and isinstance(value, dict):
        for field in data_type:
            _validate_long_fields(value.get(field.name), field.dataType, f"{path}.{field.name}" if path else field.name)
    elif isinstance(data_type, ArrayType) and isinstance(value, list):
        for index, item in enumerate(value):
            _validate_long_fields(item, data_type.elementType, f"{path}[{index}]")


def _structured_response_frame(
    predictions: list[BaseModel | None], schema: StructType, index: pd.Index
) -> pd.DataFrame:
    rows = [_dump_struct(prediction) for prediction in predictions]
    for row in rows:
        _validate_long_fields(row, schema)
    return pd.DataFrame(
        {
            field.name: pd.Series(
                [row.get(field.name) for row in rows],
                index=index,
                dtype="Int64" if isinstance(field.dataType, LongType) else None,
            )
            for field in schema
        },
        index=index,
    )


def _pandas_udf(return_type: DataType) -> Callable[[Callable[..., object]], UserDefinedFunction]:
    # Spark infers the UDF kind from the decorated function's annotations.
    # Its type stubs require an explicit functionType on decorator calls.
    return pandas_udf(returnType=return_type)  # ty: ignore[no-matching-overload]


def responses_udf(
    instructions: str,
    response_format: type[str] | type[BaseModel] = str,
    model_name: str | None = None,
    batch_size: int | None = None,
    max_concurrency: int = 8,
    multimodal: bool = False,
    *,
    max_validation_retries: int = 3,
    retry_policy: RetryPolicy | None = None,
    **api_kwargs,
) -> UserDefinedFunction:
    """Create an asynchronous Spark pandas UDF for generating responses.

    Configures and builds UDFs that use ``AsyncBatchResponses`` on a single
    reusable event loop per UDF invocation. Each partition maintains its own
    bounded cache to eliminate duplicate API calls within the partition while
    avoiding repeated event-loop setup per Arrow batch.

    Note:
        Authentication must be configured via SparkContext environment variables.
        Set the appropriate environment variables on the SparkContext:

        For OpenAI:
            sc.environment["OPENAI_API_KEY"] = "your-openai-api-key"

        For Azure OpenAI:
            API key auth:
                sc.environment["AZURE_OPENAI_API_KEY"] = "your-azure-openai-api-key"
                sc.environment["AZURE_OPENAI_BASE_URL"] = "https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/"
            Entra ID auth:
                sc.environment["AZURE_OPENAI_BASE_URL"] = "https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/"
                # Do not set AZURE_OPENAI_API_KEY

    Args:
        instructions (str): The system prompt or instructions for the model.
        response_format (type[str] | type[BaseModel]): The desired output format. Either `str` for plain text
            or a Pydantic `BaseModel` for structured JSON output. Defaults to `str`.
        model_name (str | None): For Azure OpenAI, use your deployment name (e.g., "my-gpt4-deployment").
            For OpenAI, use the model name (e.g., "gpt-6-luna"). Defaults to configured model in DI container
            via ResponsesModelName if not provided.
        batch_size (int | None): Number of rows per async batch request within each partition.
            Larger values reduce API call overhead but increase memory usage.
            Defaults to None (automatic batch size optimization that dynamically
            adjusts based on execution time, targeting 30-60 seconds per batch).
            Set to a positive integer (e.g., 32-128) for fixed batch size.
        max_concurrency (int): Maximum concurrent batch requests per partition invocation.
            Defaults to 8. Each invocation has an independent limiter; there is
            no shared executor-wide or cluster-wide limit. With P simultaneous
            invocations, the aggregate upper bound is max_concurrency * P.
        max_validation_retries (int): Additional schema/ID corrections per batch,
            separate from transport retries. Defaults to 3; 0 disables correction.
            Must be nonnegative.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
        **api_kwargs: Additional OpenAI API parameters (e.g. ``temperature``, ``top_p``,
            ``frequency_penalty``, ``presence_penalty``, ``seed``, ``max_output_tokens``, etc.)
            forwarded verbatim to the underlying API calls. These parameters are applied to
            all API requests made by the UDF.

    Returns:
        UserDefinedFunction: A Spark pandas UDF configured to generate responses asynchronously.
            Output schema is `StringType` or a struct derived from `response_format`.

    Raises:
        ValueError: If `response_format` is not `str` or a Pydantic `BaseModel`.

    Example:
        ```python
        from pyspark.sql import SparkSession
        from openaivec.spark_ext import responses_udf, setup

        spark = SparkSession.builder.getOrCreate()
        setup(spark, api_key="sk-***", responses_model_name="gpt-6-luna")
        udf = responses_udf("Reply with one word.", reasoning={"effort": "none"})
        spark.udf.register("short_answer", udf)
        df = spark.createDataFrame([("hello",), ("bye",)], ["text"])
        df.selectExpr("short_answer(text) as reply").show()
        ```

    Note:
        For optimal performance in distributed environments:
        - **Automatic Caching**: Duplicate inputs within each partition are cached,
          reducing API calls and costs significantly on datasets with repeated content
        - Monitor provider limits when scaling simultaneous partition invocations
        - Size max_concurrency against active task slots, not executor count alone
        - Use Spark UI to optimize partition sizes relative to batch_size
        - **Structured output**: Spark must be able to serialize the Pydantic
          class and its validators. Install modules referenced by the class on
          every worker at the same revision as the driver. Local and ``__main__``
          enums keep aliases and non-canonical ``Flag`` / ``IntFlag`` members.
          Struct fields use Python names, including when the API uses aliases.
          Integers must fit in a signed 64-bit ``LongType`` and floats use
          ``DoubleType``, including within nested structs and arrays.
        - **Multimodal**: Local file paths are not accessible from executors.
          Use HTTP(S) URLs or pre-encoded data URIs when ``multimodal=True``.
    """
    if max_validation_retries < 0:
        raise ValueError("max_validation_retries must be >= 0")
    _model_name = model_name or CONTAINER.resolve(ResponsesModelName).value
    fabric_config = CONTAINER.resolve(_FabricSparkConfig) if CONTAINER.is_registered(_FabricSparkConfig) else None

    if issubclass(response_format, BaseModel):
        spark_schema = _pydantic_to_spark_schema(response_format)
        # Send custom-pickled model bytes. Spark then pickles only those bytes
        # with the UDF. Rebuilding from JSON schema would discard validators.
        driver_schema = response_format.model_json_schema()
        model_payload = _serialize_worker_model(response_format)
        columns = spark_schema.fieldNames()

        @_pandas_udf(spark_schema)
        def structure_udf(col: Iterator[pd.Series]) -> Iterator[pd.DataFrame]:
            response_model = cloudpickle.loads(model_payload)
            if list(response_model.model_fields) != columns or response_model.model_json_schema() != driver_schema:
                raise ValueError("Spark worker response model differs from the driver schema")
            partition_client = _PartitionClient.of(fabric_config)
            cache = AsyncBatchCache[str, BaseModel | None](
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
            )

            async def run_part(part: pd.Series) -> pd.DataFrame:
                batch_client = AsyncBatchResponses(
                    client=partition_client.get(),
                    model_name=_model_name,
                    system_message=instructions,
                    response_format=response_model,
                    cache=cache,
                    max_validation_retries=max_validation_retries,
                    retry_policy=retry_policy,
                    api_kwargs=api_kwargs,
                    multimodal=multimodal,
                )
                predictions = await batch_client.parse(part.tolist())
                return _structured_response_frame(predictions, spark_schema, part.index)

            async def cleanup() -> None:
                try:
                    await cache.clear()
                finally:
                    await partition_client.close()

            yield from run_partition_async(col, run_part, cleanup)

        return structure_udf

    elif issubclass(response_format, str):

        @_pandas_udf(StringType())
        def string_udf(col: Iterator[pd.Series]) -> Iterator[pd.Series]:
            partition_client = _PartitionClient.of(fabric_config)
            cache = AsyncBatchCache[str, str | None](
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
            )

            async def run_part(part: pd.Series) -> pd.Series:
                batch_client = AsyncBatchResponses(
                    client=partition_client.get(),
                    model_name=_model_name,
                    system_message=instructions,
                    response_format=str,
                    cache=cache,
                    max_validation_retries=max_validation_retries,
                    retry_policy=retry_policy,
                    api_kwargs=api_kwargs,
                    multimodal=multimodal,
                )
                predictions = await batch_client.parse(part.tolist())
                return pd.Series(predictions, index=part.index, name=part.name).map(_safe_cast_str)

            async def cleanup() -> None:
                try:
                    await cache.clear()
                finally:
                    await partition_client.close()

            yield from run_partition_async(col, run_part, cleanup)

        return string_udf

    else:
        raise ValueError(f"Unsupported response_format: {response_format}")


def task_udf(
    task: PreparedTask[_SparkResponseFormat],
    model_name: str | None = None,
    batch_size: int | None = None,
    max_concurrency: int = 8,
    multimodal: bool = False,
    *,
    max_validation_retries: int = 3,
    retry_policy: RetryPolicy | None = None,
    **api_kwargs,
) -> UserDefinedFunction:
    """Create an asynchronous Spark pandas UDF from a predefined task.

    This function allows users to create UDFs from predefined tasks such as sentiment analysis,
    translation, or other common NLP operations defined in the openaivec.task module.
    Each partition maintains its own cache to eliminate duplicate API calls within
    the partition, significantly reducing API usage and costs when processing
    datasets with overlapping content.

    Args:
        task (PreparedTask): A predefined task configuration containing instructions
            and response format.
        model_name (str | None): For Azure OpenAI, use your deployment name (e.g., "my-gpt4-deployment").
            For OpenAI, use the model name (e.g., "gpt-6-luna"). Defaults to configured model in DI container
            via ResponsesModelName if not provided.
        batch_size (int | None): Number of rows per async batch request within each partition.
            Larger values reduce API call overhead but increase memory usage.
            Defaults to None (automatic batch size optimization that dynamically
            adjusts based on execution time, targeting 30-60 seconds per batch).
            Set to a positive integer (e.g., 32-128) for fixed batch size.
        max_concurrency (int): Maximum concurrent batch requests per partition invocation.
            Defaults to 8. Each invocation has an independent limiter; there is
            no shared executor-wide or cluster-wide limit. With P simultaneous
            invocations, the aggregate upper bound is max_concurrency * P.

        max_validation_retries (int): Additional schema/ID corrections per batch,
            separate from transport retries. Defaults to 3; 0 disables correction.
            Must be nonnegative.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
        **api_kwargs (Any): Additional OpenAI Responses API parameters (e.g.,
            ``temperature``, ``top_p``, ``frequency_penalty``, ``presence_penalty``,
            ``seed``, ``max_output_tokens``) forwarded to all requests made by the UDF.

    Returns:
        UserDefinedFunction: A Spark pandas UDF configured to execute the specified task
            asynchronously with automatic caching for duplicate inputs within each partition.
            Output schema is StringType for str response format or a struct derived from
            the task's response format for BaseModel.

    Example:
        ```python
        from openaivec.task import nlp

        sentiment_udf = task_udf(nlp.sentiment_analysis())

        spark.udf.register("analyze_sentiment", sentiment_udf)
        ```

    Note:
        **Automatic Caching**: Duplicate inputs within each partition are cached,
        reducing API calls and costs significantly on datasets with repeated content.
    """
    return responses_udf(
        instructions=task.instructions,
        response_format=task.response_format,
        model_name=model_name,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        multimodal=multimodal,
        max_validation_retries=max_validation_retries,
        retry_policy=retry_policy,
        **api_kwargs,
    )


def infer_schema(
    instructions: str,
    example_table_name: str,
    example_field_name: str,
    max_examples: int = 100,
    *,
    max_retries: int = 8,
    retry_policy: RetryPolicy | None = None,
    **api_kwargs,
) -> SchemaInferenceOutput:
    """Infer the schema for a response format based on example data.

    This function retrieves examples from a Spark table and infers the schema
    for the response format using the provided instructions. It is useful when
    you want to dynamically generate a schema based on existing data.

    Args:
        instructions (str): Instructions for the model to infer the schema.
        example_table_name (str | None): Name of the Spark table containing example data.
        example_field_name (str | None): Name of the field in the table to use as examples.
        max_examples (int): Maximum number of examples to retrieve for schema inference.
        max_retries (int): Total schema inference attempts. Defaults to 8; at least 1.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
        **api_kwargs: Parameters forwarded to the schema inference Responses API.

    Returns:
        InferredSchema: An object containing the inferred schema and response format.

    Example:
        ```python
        from pyspark.sql import SparkSession

        spark = SparkSession.builder.getOrCreate()
        spark.createDataFrame([("great product",), ("bad service",)], ["text"]).createOrReplaceTempView("examples")
        infer_schema(
            instructions="Classify sentiment as positive or negative.",
            example_table_name="examples",
            example_field_name="text",
            max_examples=2,
        )
        ```
    """

    spark = CONTAINER.resolve(SparkSession)
    example_table = cast(ClassicDataFrame, spark.table(example_table_name))
    examples: list[str] = example_table.rdd.map(lambda row: row[example_field_name]).takeSample(False, max_examples)

    input = SchemaInferenceInput(
        instructions=instructions,
        examples=examples,
    )
    inferer = CONTAINER.resolve(SchemaInferer)
    return inferer.infer_schema(input, max_retries=max_retries, retry_policy=retry_policy, **api_kwargs)


def parse_udf(
    instructions: str,
    response_format: type[str] | type[BaseModel] | None = None,
    example_table_name: str | None = None,
    example_field_name: str | None = None,
    max_examples: int = 100,
    model_name: str | None = None,
    batch_size: int | None = None,
    max_concurrency: int = 8,
    multimodal: bool = False,
    *,
    max_retries: int = 8,
    max_validation_retries: int = 3,
    retry_policy: RetryPolicy | None = None,
    **api_kwargs,
) -> UserDefinedFunction:
    """Create an asynchronous Spark pandas UDF for parsing responses.
    This function allows users to create UDFs that parse responses based on
    provided instructions and either a predefined response format or example data.
    It supports both structured responses using Pydantic models and plain text responses.
    Each partition maintains its own cache to eliminate duplicate API calls within
    the partition, significantly reducing API usage and costs when processing
    datasets with overlapping content.

    Args:
        instructions (str): The system prompt or instructions for the model.
        response_format (type[str] | type[BaseModel] | None): The desired output format.
            Either `str` for plain text or a Pydantic `BaseModel` for structured JSON output.
            If not provided, the schema will be inferred from example data.
        example_table_name (str | None): Name of the Spark table containing example data.
            If provided, `example_field_name` must also be specified.
        example_field_name (str | None): Name of the field in the table to use as examples.
            If provided, `example_table_name` must also be specified.
        max_examples (int): Maximum number of examples to retrieve for schema inference.
            Defaults to 100.
        model_name (str | None): For Azure OpenAI, use your deployment name (e.g., "my-gpt4-deployment").
            For OpenAI, use the model name (e.g., "gpt-6-luna"). Defaults to configured model in DI container
            via ResponsesModelName if not provided.
        batch_size (int | None): Number of rows per async batch request within each partition.
            Larger values reduce API call overhead but increase memory usage.
            Defaults to None (automatic batch size optimization that dynamically
            adjusts based on execution time, targeting 30-60 seconds per batch).
            Set to a positive integer (e.g., 32-128) for fixed batch size
        max_concurrency (int): Maximum concurrent batch requests per partition invocation.
            Defaults to 8. Each invocation has an independent limiter; there is
            no shared executor-wide or cluster-wide limit. With P simultaneous
            invocations, the aggregate upper bound is max_concurrency * P.
        max_retries (int): Total schema inference attempts. Defaults to 8.
            Used only when response_format is None; must be at least 1.
        max_validation_retries (int): Additional extraction corrections, separate
            from inference and transport retries. Defaults to 3; 0 disables
            correction. Must be nonnegative.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
        **api_kwargs: Additional OpenAI API parameters (e.g. ``temperature``, ``top_p``,
            ``frequency_penalty``, ``presence_penalty``, ``seed``, ``max_output_tokens``, etc.)
            forwarded verbatim to the underlying API calls. These parameters are applied to
            all API requests made by the UDF and override any parameters set in the
            response_format or example data.
    Example:
        ```python
        from pyspark.sql import SparkSession

        spark = SparkSession.builder.getOrCreate()
        spark.createDataFrame(
            [("Order #123 delivered",), ("Order #456 delayed",)],
            ["body"],
        ).createOrReplaceTempView("messages")
        udf = parse_udf(
            instructions="Extract order id as `order_id` and status as `status`.",
            example_table_name="messages",
            example_field_name="body",
        )
        spark.udf.register("parse_ticket", udf)
        spark.sql("SELECT parse_ticket(body) AS parsed FROM messages").show()
        ```
    Returns:
        UserDefinedFunction: A Spark pandas UDF configured to parse responses asynchronously.
            Output schema is `StringType` for str response format or a struct derived from
            the response_format for BaseModel.
    Raises:
        ValueError: If neither `response_format` nor `example_table_name` and `example_field_name` are provided.
    """

    if max_validation_retries < 0:
        raise ValueError("max_validation_retries must be >= 0")
    if not response_format and not (example_field_name and example_table_name):
        raise ValueError("Either response_format or example_table_name and example_field_name must be provided.")

    if response_format is None:
        # Guard above guarantees both are present when inferring.
        if example_table_name is None or example_field_name is None:
            raise ValueError("Either response_format or example_table_name and example_field_name must be provided.")
        schema = infer_schema(
            instructions=instructions,
            example_table_name=example_table_name,
            example_field_name=example_field_name,
            max_examples=max_examples,
            max_retries=max_retries,
            retry_policy=retry_policy,
            **api_kwargs,
        )
        resolved_instructions = schema.inference_prompt
        resolved_response_format = schema.model
    else:
        resolved_instructions = instructions
        resolved_response_format = response_format

    return responses_udf(
        instructions=resolved_instructions,
        response_format=resolved_response_format,
        model_name=model_name,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        multimodal=multimodal,
        max_validation_retries=max_validation_retries,
        retry_policy=retry_policy,
        **api_kwargs,
    )


def embeddings_udf(
    model_name: str | None = None,
    batch_size: int | None = None,
    max_concurrency: int = 8,
    *,
    limits: EmbeddingLimits | None = None,
    retry_policy: RetryPolicy | None = None,
    **api_kwargs,
) -> UserDefinedFunction:
    """Create an asynchronous Spark pandas UDF for generating embeddings.

    Configures and builds UDFs that use ``AsyncBatchEmbeddings`` on a single
    reusable event loop per UDF invocation. Each partition maintains its own
    bounded cache to eliminate duplicate API calls within the partition while
    avoiding repeated event-loop setup per Arrow batch.

    Note:
        Authentication must be configured via SparkContext environment variables.
        Set the appropriate environment variables on the SparkContext:

        For OpenAI:
            sc.environment["OPENAI_API_KEY"] = "your-openai-api-key"

        For Azure OpenAI:
            API key auth:
                sc.environment["AZURE_OPENAI_API_KEY"] = "your-azure-openai-api-key"
                sc.environment["AZURE_OPENAI_BASE_URL"] = "https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/"
            Entra ID auth:
                sc.environment["AZURE_OPENAI_BASE_URL"] = "https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/"
                # Do not set AZURE_OPENAI_API_KEY

    Args:
        model_name (str | None): For Azure OpenAI, use your deployment name (e.g., "my-embedding-deployment").
            For OpenAI, use the model name (e.g., "text-embedding-3-small").
            Defaults to configured model in DI container via EmbeddingsModelName if not provided.
        batch_size (int | None): Number of rows per async batch request within each partition.
            Larger values reduce API call overhead but increase memory usage.
            Defaults to None (automatic batch size optimization that dynamically
            adjusts based on execution time, targeting 30-60 seconds per batch).
            Set to a positive integer (e.g., 64-256) for fixed batch size.
            Embeddings typically handle larger batches efficiently.
        max_concurrency (int): Maximum concurrent batch requests per partition invocation.
            Defaults to 8. Each invocation has an independent limiter; there is
            no shared executor-wide or cluster-wide limit. With P simultaneous
            invocations, the aggregate upper bound is max_concurrency * P.
        limits (EmbeddingLimits | None): Hard provider limits; None uses OpenAI defaults.
        retry_policy (RetryPolicy | None): Transport limits. ``None`` preserves SDK retries.
        **api_kwargs: Additional OpenAI API parameters (e.g., dimensions for text-embedding-3 models).

    Returns:
        UserDefinedFunction: A Spark pandas UDF configured to generate embeddings asynchronously
            with automatic caching for duplicate inputs within each partition,
            returning an `ArrayType(FloatType())` column.

    Note:
        For optimal performance in distributed environments:
        - **Automatic Caching**: Duplicate inputs within each partition are cached,
          reducing API calls and costs significantly on datasets with repeated content
        - Monitor provider limits when scaling simultaneous partition invocations
        - Size max_concurrency against active task slots, not executor count alone
        - Embeddings API typically has higher throughput than chat completions
        - Use larger batch_size for embeddings compared to response generation
    """

    _model_name = model_name or CONTAINER.resolve(EmbeddingsModelName).value
    fabric_config = CONTAINER.resolve(_FabricSparkConfig) if CONTAINER.is_registered(_FabricSparkConfig) else None

    @_pandas_udf(ArrayType(FloatType()))
    def _embeddings_udf(col: Iterator[pd.Series]) -> Iterator[pd.Series]:
        partition_client = _PartitionClient.of(fabric_config)
        cache = AsyncBatchCache[str, np.ndarray](
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            max_cache_size=DEFAULT_MANAGED_CACHE_SIZE,
        )

        async def run_part(part: pd.Series) -> pd.Series:
            batch_client = AsyncBatchEmbeddings(
                client=partition_client.get(),
                model_name=_model_name,
                cache=cache,
                api_kwargs=api_kwargs,
                limits=limits if limits is not None else EmbeddingLimits(),
                retry_policy=retry_policy,
            )
            embeddings = await batch_client.create(part.tolist())
            if embeddings:
                flat = np.concatenate(embeddings)
                dim = len(embeddings[0])
                arrow_arr = pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float32()), list_size=dim)
                return pd.Series(
                    arrow_arr, index=part.index, name=part.name, dtype=pd.ArrowDtype(pa.list_(pa.float32(), dim))
                )
            return pd.Series([], index=part.index, name=part.name, dtype=object)

        async def cleanup() -> None:
            try:
                await cache.clear()
            finally:
                await partition_client.close()

        yield from run_partition_async(col, run_part, cleanup)

    return _embeddings_udf


def split_to_chunks_udf(max_tokens: int, sep: list[str]) -> UserDefinedFunction:
    """Create a pandas‑UDF that splits text into token‑bounded chunks.

    Args:
        max_tokens (int): Maximum tokens allowed per chunk.
        sep (list[str]): Ordered list of separator strings used by ``TextChunker``.

    Returns:
        A pandas UDF producing an ``ArrayType(StringType())`` column whose
            values are lists of chunks respecting the ``max_tokens`` limit.
    """

    @_pandas_udf(ArrayType(StringType()))
    def fn(col: Iterator[pd.Series]) -> Iterator[pd.Series]:
        encoding = tiktoken.get_encoding("o200k_base")
        chunker = TextChunker(encoding)

        for part in col:
            yield part.map(lambda x: chunker.split(x, max_tokens=max_tokens, sep=sep) if isinstance(x, str) else [])

    return fn


def count_tokens_udf() -> UserDefinedFunction:
    """Create a pandas‑UDF that counts tokens for every string cell.

    Uses *tiktoken* with the ``o200k_base`` encoding. Non-string values,
    including Spark SQL NULL inputs, produce zero.

    Returns:
        A pandas UDF producing an ``IntegerType`` column with token counts.
    """

    @_pandas_udf(IntegerType())
    def fn(col: Iterator[pd.Series]) -> Iterator[pd.Series]:
        encoding = tiktoken.get_encoding("o200k_base")

        for part in col:
            texts = part.tolist()
            safe_texts = [x if isinstance(x, str) else "" for x in texts]
            encoded = encoding.encode_batch(safe_texts)
            token_counts = [len(t) if isinstance(t, list) else 0 for t in encoded]
            yield pd.Series(token_counts, index=part.index, name=part.name)

    return fn


def similarity_udf() -> UserDefinedFunction:
    """Create a pandas-UDF that computes cosine similarity between embedding vectors.

    Both input columns must contain one-dimensional numeric vectors of a common
    length. Incompatible dimensions fail the UDF; zero-norm pairs have no score.

    Returns:
        UserDefinedFunction: A Spark pandas UDF that takes two embedding vector columns
            and returns their cosine similarity as a FloatType column.
    """

    @_pandas_udf(FloatType())
    def fn(a: pd.Series, b: pd.Series) -> pd.Series:
        # Import pandas_ext to ensure .ai accessor is available in Spark workers
        from openaivec import pandas_ext

        # Explicitly reference pandas_ext to satisfy linters
        assert pandas_ext is not None

        return pd.DataFrame({"a": a, "b": b}).ai.similarity("a", "b")

    return fn
