"""Internal schema inference & dynamic model materialization utilities.

This (non-public) module converts a small *representative* sample of free‑text
examples plus an *instructions* statement into:

1. A vetted hierarchical object specification (``ObjectSpec``) whose recursively
     defined ``fields`` (``FieldSpec``) capture reliably extractable signals.
2. A reusable, self‑contained extraction prompt (``inference_prompt``) that
     freezes the agreed schema contract (no additions / renames / omissions).
3. A dynamically generated Pydantic model mirroring the hierarchical schema,
     enabling immediate typed parsing with the OpenAI Responses API.
4. A ``PreparedTask`` wrapper (``SchemaInferenceOutput.task``) for downstream batched
     responses / structured extraction flows in pandas or Spark.

Core goals:
* Minimize manual, subjective schema design iterations.
* Enforce objective naming / typing / enum rules early (guard rails rather than
    after‑the‑fact cleaning).
* Provide deterministic reusability: the same prompt + model yield stable field
    ordering & types for analytics or feature engineering.
* Avoid outcome / target label leakage in predictive (feature engineering)
    contexts by explicitly excluding direct target restatements.

The top-level package re-exports the inferers and their input and output
types. Inferred tasks can then be reused through the batch APIs.

Schema contract:
* Root: single ``ObjectSpec`` (UpperCamelCase name) containing one or more fields.
* Field types: string | integer | float | boolean | enum | object |
    string_array | integer_array | float_array | boolean_array | enum_array | object_array
* Arrays are homogeneous lists of their base type.
* Nested objects and arrays of objects validate their fields recursively.
    The inference prompt favors shallow, semantically cohesive groups.
* Enumerations use ``enum_spec`` with explicit ``name`` (UpperCamelCase) and
    exact string label values, preserved in first-seen order.
* Field names use lower_snake_case and are unique per containing object.
* The inference prompt favors affirmative 'is_' prefixes for boolean fields and
    unit suffixes for numeric fields (e.g. *_count, *_ratio, *_ms).
* Validation retries ensure a structurally coherent suggestion before returning.

Example (conceptual):
        from openai import OpenAI
        client = OpenAI()
        inferer = SchemaInferer(client=client, model_name="gpt-6-luna")
        schema = inferer.infer_schema(
                SchemaInferenceInput(
                        examples=["Order #123 delayed due to weather", "Order #456 delivered"],
                        instructions="Extract operational status signals for logistics analytics",
                ),
                reasoning={"effort": "none"},
        )
        Model = schema.model  # dynamic Pydantic model
        task = schema.task    # PreparedTask for batch extraction

The recursive ``ObjectSpec`` tree defines the contract used to build the
Pydantic model and its structured-output schema.
"""

from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI, OpenAI
from openai.types.responses import ParsedResponse
from pydantic import BaseModel, Field, ValidationError

from openaivec._model import PreparedTask
from openaivec._payload import _request_options
from openaivec._retry import RetryPolicy, call_with_retry, call_with_retry_async, retry_deadline
from openaivec._schema.spec import _MAX_ENUM_VALUES, _MIN_ENUM_VALUES, ObjectSpec, _build_model, _enum_values

# Internal module: explicitly not part of public API
__all__: list[str] = []


class SchemaInferenceOutput(BaseModel):
    """Result of a schema inference round.

    Contains the normalized *instructions*, objective *examples_summary*, the root
    hierarchical ``object_spec`` contract, and the inference prompt. Successful
    inference regenerates the extraction prompt from the validated object spec.
    The ``task`` property also rebuilds it from the object spec when reused.

    Attributes:
        instructions: Unambiguous restatement of the user's objective.
        examples_summary: Neutral description of structural / semantic patterns
            observed in the examples.
        examples_instructions_alignment: Mapping from instructions facets to concrete
            recurring evidence (or explicit gaps) anchoring extraction scope.
        object_spec: Root ``ObjectSpec`` (UpperCamelCase name) whose ``fields``
            recursively define the extraction schema.
        inference_prompt: Stored prompt. Successful inference supplies the
            canonical field contract. Loading JSON preserves the serialized value.
    """

    instructions: str = Field(
        description=(
            "Normalized, unambiguous restatement of the user objective with redundant, vague, or "
            "conflicting phrasing removed."
        )
    )
    examples_summary: str = Field(
        description=(
            "Objective characterization of the provided examples: content domain, structure, recurring "
            "patterns, and notable constraints."
        )
    )
    examples_instructions_alignment: str = Field(
        description=(
            "Explanation of how observable recurring patterns in the examples substantiate and bound the stated "
            "instructions. Should reference instructions facets and cite supporting example evidence (or note any "
            "gaps) to reduce hallucinated fields. Internal diagnostic / quality aid; not required for downstream "
            "extraction."
        )
    )
    object_spec: ObjectSpec = Field(
        description=(
            "Root ObjectSpec (recursive). Each contained object's field list is unique-name ordered and derived "
            "strictly from observable, repeatable signals aligned with the instructions."
        )
    )
    inference_prompt: str = Field(
        description=(
            "Canonical, reusable extraction prompt. Must be derivable from instructions + summaries + object_spec. "
            "Enforces exact hierarchical field set (names, order per object, types) forbidding additions, removals, "
            "renames, or subjective language. Self-contained (no TODOs, external refs, or placeholders)."
        )
    )

    @classmethod
    def load(cls, path: str) -> "SchemaInferenceOutput":
        """Load an inferred schema from a JSON file.

        Args:
            path (str): Path to a UTF‑8 JSON document previously produced via ``save``.

        Returns:
            SchemaInferenceOutput: Reconstructed instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate_json(f.read())

    @property
    def model(self) -> type[BaseModel]:
        """Dynamically materialized Pydantic model for the inferred schema.

        Equivalent to calling :meth:`build_model` each access (not cached).

        Returns:
            type[BaseModel]: Fresh model type reflecting ``fields`` ordering.
        """
        return self.build_model()

    @property
    def task(self) -> PreparedTask[BaseModel]:
        """PreparedTask integrating the schema's extraction prompt & model.

        Returns:
            PreparedTask: Ready for batched structured extraction calls.
        """
        return PreparedTask(
            instructions=_contract_prompt(self.object_spec),
            response_format=self.model,
        )

    def build_model(self) -> type[BaseModel]:
        return _build_model(self.object_spec)

    def save(self, path: str) -> None:
        """Persist this inferred schema as pretty‑printed JSON.

        Args:
            path (str): Destination filesystem path.
        """
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))


class SchemaInferenceInput(BaseModel):
    """Input payload for schema inference.

    Attributes:
        examples: Representative sample texts restricted to the in‑scope
            distribution (exclude outliers / noise). Size should be *minimal*
            yet sufficient to surface recurring patterns.
        instructions: Plain language description of downstream usage (analytics,
            filtering, enrichment, feature engineering, etc.). Guides field
            relevance & exclusion of outcome labels.
    """

    examples: list[str] = Field(
        description=(
            "Representative sample texts (strings). Provide only data the schema should generalize over; "
            "exclude outliers not in scope."
        )
    )
    instructions: str = Field(
        description=(
            "Plain language statement describing the downstream use of the extracted structured data (e.g. "
            "analytics, filtering, enrichment)."
        )
    )


_INFER_INSTRUCTIONS = f"""
You are a schema inference engine.

Task:
1. Normalize the user's instructions (eliminate ambiguity, redundancy, contradictions).
2. Objectively summarize observable patterns in the example texts.
3. Produce an "examples_instructions_alignment" explanation mapping instructions facets to concrete recurring
     evidence (or gaps).
4. Propose a minimal hierarchical schema (root ObjectSpec) comprised of reliably extractable fields. Use nesting ONLY
     when a group of fields forms a cohesive sub-entity repeated in the data; otherwise keep flat.
5. Skip fields likely missing in a large share (>~20%) of realistic inputs.
6. Provide enum_spec ONLY when a small stable closed categorical set (1–{_MAX_ENUM_VALUES} raw tokens) is clearly
     evidenced; never invent unseen categories.
7. If the instructions indicate prediction (predict / probability / likelihood),
   output only explanatory features (no target restatement).

Rules:
- Root and nested objects: UpperCamelCase name and at least one field.
- Field names: lower snake_case, unique within each object,
    regex ^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$, excluding the reserved name 'model_config'.
    Avoid subjective adjectives.
- Field types: string | integer | float | boolean | enum | object | string_array | integer_array | float_array |
    boolean_array | enum_array | object_array
    * *_array are homogeneous lists of their primitive / enum / object base type.
    * Use object/object_array ONLY for semantically cohesive grouped attributes; avoid gratuitous layers.
- Enumerations: use enum_spec {{ name (UpperCamelCase), values [raw_tokens...] }}.
    values length {_MIN_ENUM_VALUES}–{_MAX_ENUM_VALUES}; preserve exact spelling/case of each string value.
    Use ONLY when closed set is evidenced. Otherwise, use string.
- Only numeric fields may declare inclusive minimum/maximum; bounds must be finite and ordered.
    Integer bounds must be whole numbers. Only boolean fields may declare boolean_value (true or false).
    nullable=true allows null but never makes a field optional or omittable.
    Descriptions are semantic guidance, not machine-enforced validation constraints.
- Prefer an explicit unit/measure suffix for numeric (integer|float) names
    (e.g. *_count, *_seconds, *_usd, *_ratio, *_score).
- Prefer boolean names with 'is_' followed by a positive predicate (no negations like is_not_*).
- Array field names SHOULD end with '_array' for primitive/enum arrays; object_array
    fields may use plural noun or *_array pattern.
- Descriptions: concise, objective extraction criteria (no marketing/emotion/speculation).
- Exclude direct outcome labels in predictive contexts.
- Avoid superficial renames; semantic transformation only.
- Keep total field count focused (typically <= 16) optimizing for reusable analytical / ML features.

Output contract:
Return exactly a SchemaInferenceOutput JSON object with keys:
        - instructions (string)
        - examples_summary (string)
        - examples_instructions_alignment (string)
        - object_spec (ObjectSpec: name, fields[list[FieldSpec]])
        - inference_prompt (string)
Each FieldSpec includes name, type, description, and any applicable enum_spec,
object_spec, minimum, maximum, boolean_value and nullable values.
""".strip()


def _schema_instructions(previous_errors: list[str]) -> str:
    if not previous_errors:
        return _INFER_INSTRUCTIONS
    feedback_lines = ["--- PRIOR VALIDATION FEEDBACK ---"]
    feedback_lines.extend(f"{index}. {error}" for index, error in enumerate(previous_errors[-5:], 1))
    feedback_lines.extend(
        [
            "Adjust ONLY listed issues; avoid adding brand-new fields unless essential.",
            "Don't hallucinate or broaden enum_values unless enum rule caused failure.",
            "Duplicate names: minimally rename; keep semantics.",
            "Unsupported type: change to string|integer|float|boolean (no new facts).",
            f"Bad enum length: drop enum or constrain to {_MIN_ENUM_VALUES}–{_MAX_ENUM_VALUES} evidenced tokens.",
        ]
    )
    return _INFER_INSTRUCTIONS + "\n\n" + "\n".join(feedback_lines)


def _validated_schema(parsed: SchemaInferenceOutput | None) -> SchemaInferenceOutput:
    if parsed is None:
        raise ValueError("Schema inference returned no parsed output.")
    parsed.build_model()
    parsed.inference_prompt = _contract_prompt(parsed.object_spec)
    return parsed


def _contract_prompt(spec: ObjectSpec) -> str:
    lines = [
        "Extract the described signals from the input. Return exactly the required fields below.",
        "Never add, remove, rename, or omit a field. Model field descriptions explain semantic meaning only.",
        "Follow the field types and constraints exactly; do not use integer indices for enum values.",
    ]

    def add_fields(obj: ObjectSpec, path: str) -> None:
        for field in obj.fields:
            field_path = f"{path}.{field.name}" if path else field.name
            details = [f"{field_path}: {field.type} (required)"]
            if field.nullable:
                details.append("null allowed")
            if field.enum_spec is not None:
                details.append(f"allowed values: {_enum_values(field.enum_spec)!r}")
            if field.minimum is not None:
                details.append(f"minimum: {field.minimum}")
            if field.maximum is not None:
                details.append(f"maximum: {field.maximum}")
            if field.boolean_value is not None:
                details.append(f"required value: {field.boolean_value}")
            lines.append("; ".join(details))
            if field.object_spec is not None:
                add_fields(field.object_spec, field_path + ("[]" if field.type == "object_array" else ""))

    add_fields(spec, "")
    return "\n".join(lines)


@dataclass(frozen=True)
class SchemaInferer:
    """High-level orchestrator for schema inference against the Responses API.

    Responsibilities:
        * Issue a structured parsing request with strict instructions.
        * Retry (up to ``max_retries``) when the produced field list violates
          baseline structural rules (duplicate names, unsupported types, etc.).
        * Return a fully validated ``SchemaInferenceOutput`` ready for dynamic model
          generation & downstream batch extraction.

    The recursive ``ObjectSpec`` tree contains the ordered field definitions
    for constructing the result model.

    Attributes:
        client: OpenAI client for calling ``responses.parse``.
        model_name: Model / deployment identifier.
    """

    client: OpenAI
    model_name: str

    def infer_schema(
        self,
        data: SchemaInferenceInput,
        *args: Any,
        max_retries: int = 8,
        retry_policy: RetryPolicy | None = None,
        **kwargs: Any,
    ) -> SchemaInferenceOutput:
        """Infer a validated schema from representative examples.

          Workflow:
                1. Submit ``SchemaInferenceInput`` (JSON) + instructions via
                    ``responses.parse`` requesting a ``SchemaInferenceOutput`` object.
                2. Attempt dynamic model build (``parsed.build_model()``) which performs recursive
                    structural validation (names, types, enum/object specs) via the dynamic layer.
                3. Retry (up to ``max_retries``) on validation failure.

        Args:
            data (SchemaInferenceInput): Representative examples + instructions.
            *args: Positional passthrough to ``client.responses.parse``.
            max_retries (int, optional): Attempts before surfacing the last validation error
                (must be >= 1). Defaults to 8.
            retry_policy (RetryPolicy | None): Transport policy. None preserves SDK settings.
            **kwargs: Keyword passthrough to ``client.responses.parse``.

        Returns:
            SchemaInferenceOutput: Fully validated schema (instructions, examples summary,
            ordered fields, extraction prompt).

        Raises:
            ValueError: Validation still fails after exhausting retries.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        kwargs = _request_options(kwargs, responses=True)
        last_err: ValueError | None = None
        previous_errors: list[str] = []
        input_json = data.model_dump_json()
        deadline = retry_deadline(retry_policy)
        for _ in range(max_retries):
            try:
                response: ParsedResponse[SchemaInferenceOutput] = call_with_retry(
                    self.client,
                    retry_policy,
                    lambda client, options: client.responses.parse(
                        model=self.model_name,
                        instructions=_schema_instructions(previous_errors),
                        input=input_json,
                        text_format=SchemaInferenceOutput,
                        *args,
                        **options,
                    ),
                    kwargs,
                    deadline=deadline,
                )
            except ValidationError as error:
                last_err = error
            else:
                try:
                    return _validated_schema(response.output_parsed)
                except ValueError as error:
                    last_err = error
            previous_errors.append(str(last_err))
        raise ValueError(f"Schema validation failed after {max_retries} attempts. Last error: {last_err}") from last_err


@dataclass(frozen=True)
class AsyncSchemaInferer:
    """Infer schemas using a configured asynchronous Responses client.

    Attributes:
        client (AsyncOpenAI): Client used for every inference attempt.
        model_name (str): Model or deployment identifier.
    """

    client: AsyncOpenAI
    model_name: str

    async def infer_schema(
        self,
        data: SchemaInferenceInput,
        *args: Any,
        max_retries: int = 8,
        retry_policy: RetryPolicy | None = None,
        **kwargs: Any,
    ) -> SchemaInferenceOutput:
        """Infer and validate a schema without resolving a synchronous client.

        Args:
            data (SchemaInferenceInput): Representative examples and instructions.
            *args: Positional passthrough to ``client.responses.parse``.
            max_retries (int, optional): Maximum inference attempts, at least 1.
                Defaults to 8, matching ``SchemaInferer``.
            retry_policy (RetryPolicy | None): Transport policy. None preserves SDK settings.
            **kwargs: Keyword passthrough to ``client.responses.parse``.

        Returns:
            SchemaInferenceOutput: Validated schema and extraction prompt.

        Raises:
            ValueError: Invalid attempt limit or exhausted schema validation.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        kwargs = _request_options(kwargs, responses=True)
        last_err: ValueError | None = None
        previous_errors: list[str] = []
        input_json = data.model_dump_json()
        deadline = retry_deadline(retry_policy)
        for _ in range(max_retries):
            try:
                response: ParsedResponse[SchemaInferenceOutput] = await call_with_retry_async(
                    self.client,
                    retry_policy,
                    lambda client, options: client.responses.parse(
                        model=self.model_name,
                        instructions=_schema_instructions(previous_errors),
                        input=input_json,
                        text_format=SchemaInferenceOutput,
                        *args,
                        **options,
                    ),
                    kwargs,
                    deadline=deadline,
                )
            except ValidationError as error:
                last_err = error
            else:
                try:
                    return _validated_schema(response.output_parsed)
                except ValueError as error:
                    last_err = error
            previous_errors.append(str(last_err))
        raise ValueError(f"Schema validation failed after {max_retries} attempts. Last error: {last_err}") from last_err
