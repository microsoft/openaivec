# openaivec

AI text processing for pandas and Spark. Apply one prompt to many rows with automatic batching and caching.

[Contributor guidelines](AGENTS.md)

## Quick start

```bash
pip install openaivec
```

Apply one prompt to many values:

```python
import os
import pandas as pd
from openaivec import pandas_ext

os.environ["OPENAI_API_KEY"] = "your-api-key"

fruits = pd.Series(["apple", "banana", "cherry"])
french_names = fruits.ai.responses(
    "Translate this fruit name to French.",
    reasoning={"effort": "none"},
)
print(french_names.tolist())
# ['pomme', 'banane', 'cerise']

```

The OpenAI Responses default is `gpt-6-luna`. These examples explicitly disable reasoning for routine row processing; omitting `reasoning` uses the model's `medium` default. See the [GPT-6 migration guide](https://microsoft.github.io/openaivec/model-migration/) for request settings, cache isolation, and rollback. Fabric built-in model defaults remain unchanged.

For Azure OpenAI and custom client setup, see [pandas authentication options](#pandas-authentication-options).

**Pandas tutorial (GitHub Pages):** https://microsoft.github.io/openaivec/examples/pandas/

## Benchmarks

Historical simple task benchmark from [benchmark.ipynb](https://github.com/microsoft/openaivec/blob/main/docs/examples/benchmark.ipynb) (100 numeric strings → integer literals, `Series.aio.responses`, model `gpt-5.1`):

| Mode                | Settings                                        | Time (s) |
| ------------------- | ----------------------------------------------- | -------- |
| Serial              | `batch_size=1`, `max_concurrency=1`             | ~141     |
| Batching            | default `batch_size`, `max_concurrency=1`       | ~15      |
| Concurrent batching | default `batch_size`, default `max_concurrency` | ~6       |

These measurements used GPT-5.1 and the sample workload in the notebook. In that run, batching reduced request overhead and concurrency overlapped requests. Successful results kept one output position per input.

<img alt="image" src="https://github.com/user-attachments/assets/8ace9bcd-bcae-4023-a37e-13082cd645e5" />

## Contents

- [Why openaivec?](#why-openaivec)
- [Overview](#overview)
- [Core Workflows](#core-workflows)
- [GPT-6 migration guide](https://microsoft.github.io/openaivec/model-migration/)
- [Pandas authentication options](#pandas-authentication-options)
- [Using with Apache Spark UDFs](#using-with-apache-spark-udfs)
- [Spark authentication options](#spark-authentication-options)
- [Using with DuckDB](#using-with-duckdb)
- [Using with Polars](#using-with-polars)
- [Agent skill for batch data processing](#agent-skill-for-batch-data-processing)
- [Building Prompts](#building-prompts)
- [Using with Microsoft Fabric](#using-with-microsoft-fabric)
- [Contributing](#contributing)
- [Additional Resources](#additional-resources)
- [Community](#community)

## Why openaivec?

- Drop-in `.ai` and `.aio` accessors keep pandas analysts in familiar tooling.
- `BatchCache` and `AsyncBatchCache` coalesce duplicate inputs, preserve output order, and release waiters on failure.
- Reasoning support mirrors the OpenAI SDK; structured outputs accept Pydantic `response_format`.
- Pandas helpers can reuse an explicit cache for the same operation and settings. Spark UDFs dedupe repeated inputs within each partition invocation. The SDK handles transport retries by default.
- Spark UDFs, DuckDB integration, and Microsoft Fabric guides move notebooks into production-scale ETL.
- Prompt tooling (`FewShotPromptBuilder`, `improve`) and the task library ship curated prompts with validated outputs.
- Intelligent fill can infer missing DataFrame values from bounded few-shot
  examples; the Agent Skill includes a holdout protocol for selecting the
  example count rather than assuming the default is optimal.

## Overview

Vectorized OpenAI batch processing so you handle many inputs per call instead of one-by-one. Batching proxies dedupe inputs, enforce ordered outputs, and unblock waiters even on upstream errors. Shared-cache helpers reuse expensive prompts across pandas and async flows, while Spark UDF builders dedupe repeated inputs within each partition. Reasoning models honor SDK semantics. Requires Python 3.11+.

## Core Workflows

### Direct API usage

For maximum control over batch processing:

```python
import os
from openai import OpenAI
from openaivec import BatchResponses

# Initialize the batch client
client = BatchResponses.of(
    client=OpenAI(),
    model_name="gpt-6-luna",
    system_message="Please answer only with 'xx family' and do not output anything else.",
    reasoning={"effort": "none"},
    # batch_size defaults to None (automatic optimization)
)

result = client.parse(["panda", "rabbit", "koala"])
print(result)  # Expected output: ['bear family', 'rabbit family', 'koala family']
```

📓 **[Complete tutorial →](https://microsoft.github.io/openaivec/examples/pandas/)**

### pandas authentication options

Configure authentication once before using `.ai` or `.aio`.

#### OpenAI (API key)

```python
import os

os.environ["OPENAI_API_KEY"] = "your-openai-api-key"
```

#### Azure OpenAI (API key)

```python
import os

os.environ["AZURE_OPENAI_API_KEY"] = "your-azure-openai-api-key"
os.environ["AZURE_OPENAI_BASE_URL"] = "https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/"
```

The base URL must end with `/openai/v1/`.

#### Azure OpenAI with Entra ID (no API key)

```python
import os

os.environ["AZURE_OPENAI_BASE_URL"] = "https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/"
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("AZURE_OPENAI_API_KEY", None)
```

With the Azure endpoint configured and both API keys unset, `openaivec` uses a configured service principal, or otherwise `DefaultAzureCredential`,
with a refreshable token provider. `DefaultAzureCredential` does not automatically
discover a Fabric notebook or workspace identity. See the
[authentication guide](https://microsoft.github.io/openaivec/authentication/).

#### Custom clients (optional)

```python
import openaivec
from openai import AsyncOpenAI, OpenAI
from openaivec import pandas_ext

openaivec.set_client(OpenAI())
openaivec.set_async_client(AsyncOpenAI())
```

### pandas integration (recommended)

The easiest way to get started with your DataFrames (after authentication):

```python
import openaivec
import pandas as pd
from openaivec import pandas_ext

openaivec.set_responses_model("gpt-6-luna")

df = pd.DataFrame({"name": ["panda", "rabbit", "koala"]})

result = df.assign(
    family=lambda df: df.name.ai.responses(
        "What animal family? Answer with 'X family'",
        reasoning={"effort": "none"},
    )
)
```

| name   | family           |
| ------ | ---------------- |
| panda  | bear family      |
| rabbit | rabbit family    |
| koala  | marsupial family |

📓 **[Interactive pandas examples →](https://microsoft.github.io/openaivec/examples/pandas/)**

### Using with reasoning models

For more complex analysis, evaluate `gpt-6-sol` with `low` reasoning against Luna on representative data. Pass `reasoning` explicitly to control the quality, cost, and latency tradeoff.

```python
import openaivec

openaivec.set_responses_model("gpt-6-sol")

result = df.assign(
    analysis=lambda df: df.text.ai.responses(
        "Analyze the key issues in this text and give a concise conclusion",
        reasoning={"effort": "low"},
    )
)
```

Luna and Sol default to `medium` reasoning when the option is omitted. `openaivec` forwards request options unchanged. With reasoning other than `none`, omit `temperature`, `top_p`, and logprobs-related options. See the [official migration guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra.md#migration-quickstart). Configure the selected model before creating wrappers or UDFs.

### Using pre-configured tasks

For common text processing operations, openaivec provides ready-to-use tasks that eliminate the need to write custom prompts:

```python
from openaivec.task import nlp, customer_support

text_df = pd.DataFrame({
    "text": [
        "Great product, fast delivery!",
        "Need help with billing issue",
        "How do I reset my password?"
    ]
})

results = text_df.assign(
    sentiment=lambda df: df.text.ai.task(
        nlp.sentiment_analysis(),
        reasoning={"effort": "none"},
    ),
    intent=lambda df: df.text.ai.task(
        customer_support.intent_analysis(),
        reasoning={"effort": "none"},
    ),
)

# Extract structured results into separate columns
extracted_results = results.ai.extract("sentiment")
```

### Asynchronous processing with `.aio`

The `.aio` accessor runs remote operations asynchronously. Use `.ai.extract()` for local column expansion.

```python
import asyncio
import openaivec
import pandas as pd
from openaivec import pandas_ext

openaivec.set_responses_model("gpt-6-luna")

df = pd.DataFrame({"text": [
    "This product is amazing!",
    "Terrible customer service",
    "Good value for money",
    "Not what I expected"
] * 250})  # 1000 rows for demonstration

async def process_data():
    return await df["text"].aio.responses(
        "Analyze sentiment and classify as positive/negative/neutral",
        reasoning={"effort": "none"},  # Explicit setting for routine classification
        max_concurrency=12    # Allow up to 12 concurrent requests
    )

sentiments = asyncio.run(process_data())
```

The accessor batches and deduplicates inputs and limits concurrent requests. It returns a materialized Series after all inputs complete. Tune concurrency against your provider's rate limits.

## Using with Apache Spark UDFs

Scale to enterprise datasets with distributed processing.

📓 **[Spark tutorial →](https://microsoft.github.io/openaivec/examples/spark/)**

### Spark authentication options

Choose one setup path before registering UDFs.

#### OpenAI (API key)

```python
from pyspark.sql import SparkSession
from openaivec.spark_ext import setup

spark = SparkSession.builder.getOrCreate()
setup(
    spark,
    api_key="your-openai-api-key",
    responses_model_name="gpt-6-luna",
    embeddings_model_name="text-embedding-3-small",
)
```

#### Azure OpenAI (API key)

```python
from pyspark.sql import SparkSession
from openaivec.spark_ext import setup_azure

spark = SparkSession.builder.getOrCreate()
setup_azure(
    spark,
    api_key="your-azure-openai-api-key",
    base_url="https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/",
    responses_model_name="my-gpt-deployment",
    embeddings_model_name="my-embedding-deployment",
)
```

The base URL must end with `/openai/v1/`.

#### Azure OpenAI with Entra ID (no API key)

```python
from pyspark.sql import SparkSession
from openaivec.spark_ext import setup_azure

spark = SparkSession.builder.getOrCreate()
setup_azure(
    spark,
    base_url="https://YOUR-RESOURCE-NAME.services.ai.azure.com/openai/v1/",
    responses_model_name="my-gpt-deployment",
    embeddings_model_name="my-embedding-deployment",
)
```

Omitting the API key selects Entra ID. Configure an identity visible to the
Spark workers before registering UDFs, or use `setup_entra_id()` when supplying
explicit service-principal credentials. Fabric identity requires Fabric-specific setup.

Create and register UDFs using the provided helpers:

```python
from openaivec.spark_ext import responses_udf

spark.udf.register(
    "extract_brand",
    responses_udf(
        instructions="Extract the brand name from the product. Return only the brand name.",
        reasoning={"effort": "none"},
    )
)

products = spark.createDataFrame(
    [("Nike Air Max",), ("Apple iPhone 15",)],
    ["product_name"],
)
products.selectExpr("product_name", "extract_brand(product_name) AS brand").show()
```

Other helper UDFs are available: `task_udf`, `embeddings_udf`, `count_tokens_udf`, `similarity_udf`, and `parse_udf`.

### Spark performance tips

- The Responses and embeddings UDFs reuse repeated inputs within each partition invocation.
- `batch_size=None` auto-optimizes; set 32–128 for fixed sizes if needed.
- `max_concurrency` applies per partition invocation. With `P` simultaneous invocations of the same UDF, the upper bound is `P × max_concurrency`.
- Monitor rate limits and adjust concurrency to your OpenAI tier.

## Using with DuckDB

Register AI-powered functions as DuckDB UDFs and use them in pure SQL. Structured outputs are returned as native `STRUCT` types with direct field access.

```python
import openaivec
import duckdb
from pydantic import BaseModel
from typing import Literal
from openaivec import duckdb_ext

openaivec.set_responses_model("gpt-6-luna")


class Sentiment(BaseModel):
    label: Literal["positive", "negative", "neutral"]
    confidence: float
    summary: str


conn = duckdb.connect()

duckdb_ext.responses_udf(
    conn,
    "analyze_sentiment",
    instructions="Analyze customer sentiment. Return label, confidence (0-1), and a one-sentence summary.",
    response_format=Sentiment,
    reasoning={"effort": "none"},
)

# Query CSV directly — structured fields, no JSON parsing
conn.sql("""
    SELECT
        customer,
        analyze_sentiment(response).label      AS sentiment,
        analyze_sentiment(response).confidence AS confidence,
        analyze_sentiment(response).summary    AS summary
    FROM 'survey.csv'
""")

# Aggregate with standard SQL
conn.sql("""
    WITH results AS (
        SELECT analyze_sentiment(response).label AS sentiment
        FROM 'survey.csv'
    )
    SELECT sentiment, COUNT(*) AS count
    FROM results
    GROUP BY sentiment
""")
```

Embedding UDFs work the same way:

```python
duckdb_ext.embeddings_udf(conn, "embed")

conn.sql("""
    SELECT a.text AS target_text, b.text AS query_text,
           list_cosine_similarity(embed(a.text), embed(b.text)) AS similarity
    FROM docs a, queries b
""")
```

The OpenAI-backed UDFs use Arrow vectorized execution, async concurrency, and
automatic deduplication. Token counting is also Arrow vectorized and runs
locally.

DuckDB also supports schema inference and token counting. If you omit
`response_format`, `parse_udf` samples non-NULL values at registration to infer
its SQL return type. Passing a Pydantic model or `str` fixes the return type at
registration without sampling:

```python
duckdb_ext.parse_udf(
    conn,
    "parse_review",
    instructions="Extract the product and rating from each review.",
    example_table_name="reviews",
    example_field_name="review",
)
duckdb_ext.count_tokens_udf(conn, "count_tokens")

conn.sql("SELECT parse_review(review) AS parsed, count_tokens(review) FROM reviews")
```

For a task that needs every column in a row, pass the row as JSON to an
existing UDF: `SELECT summarize_row(to_json(t)) FROM orders AS t`. DuckDB's
`STRUCT` field access expands structured results, and
`list_cosine_similarity(a, b)` computes similarity between vector columns.
See the [DuckDB API guide](https://microsoft.github.io/openaivec/api/duckdb_ext/)
for the pandas feature mapping and examples.

📓 **[DuckDB tutorial →](https://microsoft.github.io/openaivec/examples/duckdb/)**

## Using with Polars

Install `openaivec[polars]`, then use `from openaivec import polars_ext` to
enable `.ai` and `.aio` on `DataFrame`, `LazyFrame`, and `Series`. Use `.ai.responses()`,
`.ai.task()`, or `.ai.embeddings()` to append an output column, or `await` the same
method on `.aio` for asynchronous batching with `max_concurrency`. On a lazy
frame, filter and project before calling the corresponding `collect_*()` method.
On a `Series`, omit `column` and get a new `Series` instead of a frame.
See the [Polars API guide](https://microsoft.github.io/openaivec/api/polars_ext/).

## Agent skill for batch data processing

The Skill is MIT-licensed OSS maintained in this repository. Its hosting
location does not imply vendor certification, endorsement, or commercial
support.

The portable [`openaivec-skill`](skills/openaivec-skill/) Agent Skill teaches
Copilot, Claude Code, Codex, and other compatible harnesses to apply openaivec
safely to large file sets or table columns from Excel, CSV/TSV, Parquet, JSON,
and supported relational sources. It activates for ordinary bulk-work
requests and suitable text/document workloads found during authorized
inspection; users do not need to invoke it by name. It guides business users
through outcome, source, small preview, and full-run approval while keeping
code and performance tuning in the background. It includes read-only defaults, explicit
write and destructive-operation gates, cost and privacy checks, global
deduplication, regular progress checkpoints for long runs, plain-language
consent before adding Excel support, and conversational recovery for OpenAI,
Azure OpenAI, Entra ID, and Fabric authentication.

Business users can ask their assistant to install it without running a
command:

```text
Install the MIT-licensed openaivec-skill from the microsoft/openaivec GitHub
repository for this project only. First select the highest stable upstream
GitHub Release whose tag matches openaivec-skill-vX.Y.Z, excluding drafts and
prereleases, and report its publication date. Preview it and explain the files
and scope before changing anything. Pin preview and installation to the exact
selected Skill release tag. Ask for my approval before installation,
then use this harness's supported Agent Skills mechanism and verify the
installed source, version, and project scope. Do not open business data or
configure credentials during installation. Do not ask me to run command-line
commands; prepare an administrator handoff if direct installation is
unavailable.
```

Start with the
[getting-started guide](skills/openaivec-skill/GETTING_STARTED.md) for
installation prompts tailored to each harness, readiness prompts, and business
examples focused on extracting information from large datasets. The
[skill package README](skills/openaivec-skill/README.md) also covers
multi-harness installation, local validation, and automated releases. See the
[business scenario examples](skills/openaivec-skill/references/business-scenarios.md),
[business-safe shaping and cross-tab workflow](skills/openaivec-skill/references/data-shaping-and-crosstabs.md),
and the [safe data I/O policy](skills/openaivec-skill/references/safe-data-io.md).

## Building Prompts

Use few-shot examples to show the desired outputs. `FewShotPromptBuilder` requires a nonempty purpose and at least one example. `improve()` makes one model request for a proposed revision and checks those required fields before accepting it. Review the returned edits with `explain()`.

```python
from openaivec import FewShotPromptBuilder

prompt = (
    FewShotPromptBuilder()
    .purpose("Return the smallest category that includes the given word")
    .caution("Never use proper nouns as categories")
    .example("Apple", "Fruit")
    .example("Car", "Vehicle")
    .improve(reasoning={"effort": "none"})  # optional API call
    .build()
)
```

📓 **[Advanced prompting techniques →](https://microsoft.github.io/openaivec/examples/prompt/)**

## Using with Microsoft Fabric

Install `openaivec` from PyPI in your Fabric notebook or attached environment.
Choose between Fabric's built-in models and your own Azure OpenAI deployment.

### Fabric built-in models

```python
import pandas as pd
import openaivec
from openaivec import pandas_ext

openaivec.setup_fabric()

pd.Series(["apple", "banana"]).ai.responses("Translate to French.")
```

`setup_fabric()` uses the Fabric runtime's authentication and routing helpers.
No API key, Azure OpenAI resource, or service-principal secret is required.
The defaults are `gpt-5.1` for Responses and `text-embedding-ada-002` for embeddings;
override them with `responses_model` and `embeddings_model`.

- Built-in models are in preview, billed to Fabric capacity, and subject to tenant,
    capacity, and regional availability.
- Responses are sent with `store=False`; `store=True` and `previous_response_id`
    are rejected before sending, including when supplied through `extra_body`.
- Async access requires `get_openai_httpx_async_client()` in the Fabric runtime.
    Spark UDFs require this helper on Python workers.
- Configuration applies to the notebook driver, including local pandas and DuckDB
    operations. Use the Spark-specific setup below for executor authentication.

For Spark UDFs, install the package in a published **Fabric Environment** attached
to the notebook, without the `spark` extra. Then configure it before creating UDFs:

```python
from openaivec.spark_ext import embeddings_udf, setup_fabric

setup_fabric(spark)
embed = embeddings_udf(batch_size=2, max_concurrency=1)
df.withColumn("embedding", embed("text")).show()
```

Each partition creates and closes its own runtime-authenticated client. No driver
tokens or HTTP clients are sent to workers. `responses_udf`, `task_udf`, and
`parse_udf` use the same route. See the
[Spark authentication guide](https://microsoft.github.io/openaivec/authentication/#spark-udfs).

### Your own Azure OpenAI deployment

Use an identity with `Cognitive Services OpenAI User` on your Azure OpenAI resource,
an `/openai/v1/` base URL, and a refreshable bearer-token provider. This route is billed
to Azure OpenAI, not to Fabric's built-in model meter.

`DefaultAzureCredential` does not automatically discover the Fabric user or workspace
identity. If using a service-principal secret, store it in Key Vault. The identity
reading that secret needs Key Vault access; do not assume it is the workspace identity.
Secret retrieval is lazy and failures stop authentication instead of switching identities.

See the [authentication guide](https://microsoft.github.io/openaivec/authentication/)
for setup examples, identity requirements, lifecycle guidance, and official references.

## Contributing

We welcome contributions! Please:

1. Fork and branch from `main`.
2. Add or update tests when you change code.
3. Run formatting and tests before opening a PR.

See the [contributors list](docs/contributor-guide.md#contributors) for project credits.

Install dev deps with Python 3.11 or newer:

```bash
uv sync --all-extras --dev
```

For documentation, install the `docs` dependency group and follow the [Lean and MkDocs build steps](docs/contributor-guide.md#validate-documentation):

```bash
uv sync --group docs
```

Lint and format:

```bash
uv run ruff check . --fix
```

Quick test pass:

```bash
uv run pytest -m "not slow and not requires_api"
```

## Additional Resources

[Contract verification](https://microsoft.github.io/openaivec/verification/) links the README and MkDocs guides to their Lean proofs and runtime checks.

📓 **[Customer feedback analysis →](https://microsoft.github.io/openaivec/examples/customer_analysis/)** - Sentiment analysis & prioritization  
📓 **[Survey data transformation →](https://microsoft.github.io/openaivec/examples/survey_transformation/)** - Unstructured to structured data  
📓 **[Asynchronous processing examples →](https://microsoft.github.io/openaivec/examples/aio/)** - High-performance async workflows  
📓 **[Auto-generate FAQs from documents →](https://microsoft.github.io/openaivec/examples/generate_faq/)** - Create FAQs using AI  
📓 **[All examples →](https://microsoft.github.io/openaivec/examples/pandas/)** - Complete collection of tutorials and use cases

## Community

Join our Discord community for support and announcements: https://discord.gg/hXCS9J6Qek
