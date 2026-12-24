# Responses and parse cache contracts

Issue reproduction revision: `58a5b54ddb1b41930806548838f732c047437e7b`.
Implementation base: `3a79bc0d09d0ba1bb5a2511f0b678bfd7e1641c3`. The
requirements below apply to pandas Series and DataFrame `parse_with_cache`,
both sync and async, except where a requirement names a different API.

## PARSE: cache scope

[#297](https://github.com/microsoft/openaivec/issues/297): Use the same
**scoped key** at cache lookup, in-flight reservation, cache publication and
cache restoration.
The **parse scope** includes effective instructions, resolved schema, Responses
model and multimodal mode, not the credentials or client. Callers must still
use separate caches for other settings that change results. Unscoped cache
entries are not migrated to parse scope: they do not prove which instructions
or schema generated them.

With the same inputs `["b", "none", "b"]` and duplicate index labels, a second
call in the same parse scope does not extract those inputs again, even if the
resolved schema was rebuilt. All three result positions and index labels are
preserved.
Changing only effective instructions or only the resolved schema requires new
extraction for `"b"` and `"none"`, even while the old scope owns them. An
absent result stored as `None` is still a hit. Non-null inferred results for a
call conform to that call's resolved model.

[#318](https://github.com/microsoft/openaivec/issues/318): Cache restoration
gives each Pydantic result position a separate instance with independent
**validated field data**, including nested models directly or through standard
containers. Copies keep the resolved class and Pydantic's `model_fields_set`.
They do not serialize or revalidate those fields, or rerun user `model_post_init`
hooks. **Private state** is deep-copied with the same references to copied
values as in the original result. As the sole exception, an unlocked
`threading.Lock` stored directly in a `PrivateAttr(default_factory=threading.Lock)`
is replaced with its **private default**, including any references to that
lock from private state. A held lock, a lock without that declaration, or any
other value that does not support ordinary Python deep copying is an error,
not a reason to reset state. Validated field data never uses the lock exception.
Valid non-model results such as `None` are unchanged. DuckDB's pickle
requirements for explicit models still apply.

Lean models scope equality, in-flight exclusion and position, not Python
class creation, object ownership, digest implementation, scheduling or
progress. The Python comparison observes requested work and returned values
and checks that an edited result position does not change other positions or
later cache hits. Offline tests also exercise overlapping calls, inferred
and explicit models, and private state with and without persistence.

## INFERRED-CACHE: persistent values

[#302](https://github.com/microsoft/openaivec/issues/302): Store inferred
model values as a **versioned record** in `DuckDBCacheBackend`. Rebuild the inferred
model from its **object specification**, check the **schema digest** against
the rebuilt schema, and revalidate the stored value. A nested object, enum or
required nullable field round-trips through a fresh process. Same-name models
with different specifications do not substitute for each other. Unknown
versions, incompatible schemas and invalid values are errors, not misses.
Unsuccessful serialization publishes no entries for the failed cache chunk and
releases its in-flight reservations.

The encoded object specification is data; it does not name a module to import
or a callable to invoke. The existing pickle path for other supported values
is unchanged and still requires a trusted database. Existing pickle rows stay
readable. Older versions without the versioned record codec cannot read newly
written inferred values; use a different cache table when rolling back.
Arbitrary custom Python models are not reconstructed from JSON Schema; the
existing pickle requirements apply to them.

Lean models the decision to restore given a version, schema identity and a
validation result. Fresh-process rebuild, concrete shape, revalidation,
compatibility and failure cleanup are Python obligations.

## RESP-REPR: wrapper representation

[#303](https://github.com/microsoft/openaivec/issues/303): The
**wrapper representation** of a successfully constructed `BatchResponses` or
`AsyncBatchResponses` is available before first prediction. Direct and factory
construction both support text and structured output. Rendering does not make
a provider call or render the client, instructions, cache or request options.
This is a Python display contract tested offline, not a Lean theorem about
Python object rendering.

## RESP-BUDGET: exact text request estimate

[#305](https://github.com/microsoft/openaivec/issues/305): Each planned text batch
is nonempty, preserves input IDs and order, and does not exceed either the
configured item limit or the **request estimate**. Count the complete serialized
**text envelope**, instructions, structured-output schema and 32 tokens for
framing. Add the **output allowance**: the greater of the configured output cap
or expected output tokens per item times the number of items. Include the **feedback reserve**
only when validation corrections are enabled. A request at the limit is
permitted. An oversized singleton fails before any text request for that
cache chunk. On a correction, count the actual amended instructions in place
of the initial instructions and feedback reserve; stop rather than sending an
over-budget correction. The actual request body and output cap are unchanged.

Per-row estimates may guide the choice of a candidate, but only counting the
complete text envelope may accept it. Tokenization across a row boundary need
not be additive. The contract does not require globally maximal batches.
The sync and async wrappers use the same planner; the async planner runs off
the event loop. Compare time and total text presented to the tokenizer with
the previous planner on the same machine and inputs.

Lean treats token counts as supplied measurements and checks the admission
formula, including equality, the item limit and correction accounting. The
Python comparison runs the actual planner with a deterministic tokenizer;
separate offline tests use tiktoken, escaped text, Unicode, output caps and
provider stubs to verify the dispatched requests.

## Shared verification

`Verify.lean` imports `OpenAIVec.ResponseContracts`, pins the statements below
using `Required.checkTheorem`, and emits `parseCases`, `recordCases` and
`budgetCases` in `OPENAIVEC_CONTRACT_CASES` under the corresponding IDs.
`requirements.json` links those IDs to the named pytest nodes and all case
IDs from the module. The proof names are relative to `OpenAIVec.ResponseContracts`.

| Requirement | Checked statements | Comparison |
|---|---|---|
| PARSE | `work_membership`, `result_at_position`, `writing_isolated` | `tests/pandas_ext/test_parse_cache.py::test_parse_cache_against_lean` |
| INFERRED-CACHE | `restore_iff` | `tests/_cache/test_inferred_values.py::test_inferred_records_against_lean` |
| RESP-BUDGET | `admits_iff`, `correction_replaces_reserve` | `tests/test_responses.py::test_response_budget_against_lean` |

Case IDs, in fixture order:

- PARSE: `parse-schema`, `parse-instructions`.
- INFERRED-CACHE: `inferred-valid`, `inferred-version`, `inferred-schema`, `inferred-value`.
- RESP-BUDGET: `response-exact`, `response-over`, `response-singleton-exact`,
  `response-singleton-over`, `response-item-limit`, `response-output-reserve`.

The batching/caching, pandas and schema entries in `coverage.json` link these
statements and tests to the published documentation. This formal document is
not a MkDocs source. The offline RESP-REPR regression is
`tests/test_responses.py::test_wrapper_repr_does_not_access_the_provider`;
it does not require a generated case group.

## Glossary

| ID | Canonical term | Meaning | Used in |
|---|---|---|---|
| RC-G01 | Cache scope | Partition of saved results and in-flight reservations by an operation's configuration. | PARSE |
| RC-G02 | Parse scope | Cache scope for one combination of resolved schema, effective instructions, Responses model and multimodal mode. | PARSE |
| RC-G03 | Scoped key | Pair of a parse scope and an input identity, encoded for the cache backend. | PARSE |
| RC-G04 | Effective instructions | Caller instructions for an explicit schema; extraction prompt from inference otherwise. | PARSE |
| RC-G05 | Resolved schema | Structure and model selected for the extraction after inference or by the caller. | PARSE |
| RC-G06 | In-flight reservation | Ownership of a key from admission until success or failure; an equivalent call can wait instead of repeating work. | PARSE, INFERRED-CACHE |
| RC-G07 | Result position | Original row offset, independent of the pandas index label. | PARSE |
| RC-G08 | Absent result | A provider result without parsed output, stored as `None`, distinct from a missing key. | PARSE |
| RC-G09 | Versioned record | Tagged, data-only persistent value containing the object specification, schema digest and dumped value. | INFERRED-CACHE |
| RC-G10 | Object specification | Validated `ObjectSpec` tree of names, ordered fields, types and constraints used for reconstruction. | INFERRED-CACHE |
| RC-G11 | Schema digest | Deterministic digest of the emitted schema used to verify reconstruction; not an authentication mechanism. | INFERRED-CACHE |
| RC-G12 | Required nullable field | Field that must be present but may hold null. | INFERRED-CACHE |
| RC-G13 | Wrapper representation | String returned by Python `repr()` for a constructed Responses wrapper. | RESP-REPR |
| RC-G14 | Text envelope | Exact `user_messages` JSON sent to the provider, with IDs and text in order. | RESP-BUDGET |
| RC-G15 | Request estimate | Sum of measured input, schema and instruction token counts and the specified allowances; not provider-side metering. | RESP-BUDGET |
| RC-G16 | Item limit | Inclusive maximum number of rows in a text envelope. | RESP-BUDGET |
| RC-G17 | Feedback reserve | Token allowance charged on the initial request when validation corrections are enabled; replaced by actual feedback on a correction. | RESP-BUDGET |
| RC-G18 | Output cap | Positive `max_output_tokens` provider option, if supplied, used as a lower bound for the output allowance in the request estimate. | RESP-BUDGET |
| RC-G19 | Cache chunk | Work presented by a batching proxy to a mapper before further splitting into provider requests. | INFERRED-CACHE, RESP-BUDGET |
| RC-G20 | Responses model | Configured provider model or deployment name, distinct from the resolved schema. | PARSE |
| RC-G21 | Multimodal mode | Whether supported paths or URLs are interpreted as media instead of ordinary text. | PARSE |
| RC-G22 | Validation correction | Another attempt at the same text envelope with feedback about a failed response validation. | RESP-BUDGET |
| RC-G23 | Tokenizer | Configured text-to-token encoder whose counts are used in the request estimate. | RESP-BUDGET |
| RC-G24 | Index label | Original pandas index value for a result position; labels need not be unique. | PARSE |
| RC-G25 | Text batch | Contiguous group of the planner's inputs assigned to one text envelope. | RESP-BUDGET |
| RC-G26 | Oversized singleton | One input whose exact request estimate exceeds the configured token limit. | RESP-BUDGET |
| RC-G27 | Output allowance | Greater of the output cap and the configured expected output tokens per item times the number of items. | RESP-BUDGET |
| RC-G28 | Cache lookup | Read that distinguishes a missing scoped key from a stored result, including `None`. | PARSE |
| RC-G29 | Cache publication | Store a successful mapper result under the scoped key and release its in-flight reservation. | PARSE, INFERRED-CACHE |
| RC-G30 | Cache restoration | Return the result for each original position using its scoped key, whether it was just computed or previously stored. | PARSE |
| RC-G31 | Trusted database | File accepted as a trusted source of Python pickle data, which may execute Python code when loaded. | INFERRED-CACHE |
| RC-G32 | Inferred model | Generated Pydantic class whose fields and constraints come only from an object specification. | INFERRED-CACHE |
| RC-G33 | Validated field data | Python values already accepted by Pydantic, including fields excluded from serialization and any retained extra fields; not private state. | PARSE |
| RC-G34 | Private default | Value from a Pydantic `PrivateAttr` declaration. At cache restoration, only a direct, unlocked `threading.Lock` with `default_factory=threading.Lock` is replaced by its private default. | PARSE |
| RC-G35 | Standard container | Python `dict`, `list`, `tuple`, `set`, `frozenset`, or `deque` whose contents are traversed for nested models. | PARSE |
| RC-G36 | Private state | Stored values of Pydantic private attributes after model initialization and any later changes, distinct from validated field data and declared private defaults. | PARSE |

Identifiers and user-facing literals retain their API spelling. Terms in the
issue links refer to those original discussions; they are not alternate names
in this specification.
