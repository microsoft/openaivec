import importlib
import json
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Annotated, Literal
from unittest.mock import Mock

import pytest
import tiktoken
from httpx import Request
from openai import APIConnectionError, OpenAI
from pydantic import BaseModel, Field, ValidationError, field_serializer

import openaivec
from openaivec import EmbeddingLimits, PreparedTask
from openaivec._cache import BatchCache
from openaivec._embeddings import BatchEmbeddings
from openaivec._provider import CONTAINER
from openaivec._responses import BatchResponses

pl = pytest.importorskip("polars")
importlib.import_module("openaivec.polars_ext")


def _echo(**kwargs):
    rows = json.loads(kwargs["input"])["user_messages"]
    return SimpleNamespace(
        output_parsed=kwargs["text_format"].model_validate(
            {"assistant_messages": [{"id": row["id"], "body": row["body"].upper()} for row in reversed(rows)]}
        )
    )


def _embed(**kwargs):
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=[ord(text[0]), len(text)])
            for index, text in reversed(list(enumerate(kwargs["input"])))
        ]
    )


@pytest.fixture
def sdk(monkeypatch):
    client = Mock(spec=OpenAI)
    client.responses = SimpleNamespace(parse=Mock(side_effect=_echo))
    client.embeddings = SimpleNamespace(create=Mock(side_effect=_embed))
    monkeypatch.setattr(CONTAINER, "_providers", CONTAINER._providers.copy())
    monkeypatch.setattr(CONTAINER, "_instances", CONTAINER._instances.copy())
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _: SimpleNamespace(encode_ordinary=list))
    openaivec.set_client(client)
    openaivec.set_responses_model("fake-responses-deployment")
    openaivec.set_embeddings_model("fake-embeddings-deployment")
    return client


def _sent(sdk, operation):
    if operation == "embeddings":
        return [call.kwargs["input"] for call in sdk.embeddings.create.call_args_list]
    return [
        [row["body"] for row in json.loads(call.kwargs["input"])["user_messages"]]
        for call in sdk.responses.parse.call_args_list
    ]


def _call(frame, operation, *, column="text", output="out", **kwargs):
    method = getattr(frame.ai, f"collect_{operation}" if isinstance(frame, pl.LazyFrame) else operation)
    if operation == "embeddings":
        return method(column, output=output, **kwargs)
    if operation == "task":
        task = PreparedTask("echo", kwargs.pop("response_format", str))
        return method(column, task, output=output, **kwargs)
    return method(column, "echo", output=output, **kwargs)


@pytest.mark.parametrize("operation", ["responses", "task", "embeddings"])
@pytest.mark.parametrize("lazy", [False, True])
def test_polars_accessors_share_ordered_core_batching(sdk, operation, lazy):
    frame = pl.DataFrame({"n": [4, 3, 2, 1], "text": ["b", None, "a", "b"], "other": ["private"] * 4})
    source = frame.lazy() if lazy else frame
    options = {"dimensions": 2} if operation == "embeddings" else {"reasoning": {"effort": "none"}}
    for batch_size, expected_sent in [(1, [["b"], ["a"]]), (0, [["b", "a"]])]:
        result = _call(source, operation, batch_size=batch_size, **options)
        assert result is not frame
        assert result.columns == [*frame.columns, "out"]
        assert result.drop("out").equals(frame)
        if operation == "embeddings":
            assert result["out"].dtype == pl.List(pl.Float32)
            assert result["out"].to_list() == [[98.0, 1.0], None, [97.0, 1.0], [98.0, 1.0]]
            assert sdk.embeddings.create.call_args.kwargs["model"] == "fake-embeddings-deployment"
            assert sdk.embeddings.create.call_args.kwargs["dimensions"] == 2
        else:
            assert result["out"].dtype == pl.String
            assert result["out"].to_list() == ["B", None, "A", "B"]
            assert sdk.responses.parse.call_args.kwargs["model"] == "fake-responses-deployment"
            assert sdk.responses.parse.call_args.kwargs["reasoning"] == {"effort": "none"}
        assert _sent(sdk, operation) == expected_sent
        sdk.responses.parse.reset_mock()
        sdk.embeddings.create.reset_mock()
    sdk.close.assert_not_called()


def test_lazy_preprocessing_collects_source_once_before_sending(sdk, monkeypatch):
    frame = pl.DataFrame(
        {"text": ["b", "filtered", "a", "b"], "keep": [True, False, True, True], "other": [1, 2, 3, 4]}
    )
    plan = frame.lazy().filter(pl.col("keep")).select("text")
    plan.explain()
    assert plan.collect_schema().names() == ["text"]
    assert _sent(sdk, "responses") == []
    events = []
    collect = pl.LazyFrame.collect

    def tracked_collect(self, *args, **kwargs):
        if self is plan:
            events.append("collect")
        return collect(self, *args, **kwargs)

    def respond(**kwargs):
        events.append("send")
        return _echo(**kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", tracked_collect)
    sdk.responses.parse.side_effect = respond
    result = plan.ai.collect_responses("text", "echo", output="out", batch_size=1)
    assert events == ["collect", "send", "send"]
    assert _sent(sdk, "responses") == [["b"], ["a"]]
    assert result.to_dict(as_series=False) == {"text": ["b", "a", "b"], "out": ["B", "A", "B"]}
    sdk.responses.parse.reset_mock()
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        plan.select("missing").ai.collect_responses("text", "echo", output="out")
    sdk.responses.parse.assert_not_called()


class _Child(BaseModel):
    tag: str | None = Field(alias="wire_tag")

    @field_serializer("tag")
    def serialize_tag(self, value):
        return "serialized"


class _Structured(BaseModel):
    children: list[_Child | None] | None
    active: bool | None = Field(alias="wire_active")
    count: int | None
    scores: list[Annotated[float, Field(ge=0)]] | None
    rating: Literal["good", "bad"] | None


_STRUCT_DTYPE = pl.Struct(
    {
        "children": pl.List(pl.Struct({"tag": pl.String})),
        "active": pl.Boolean,
        "count": pl.Int64,
        "scores": pl.List(pl.Float64),
        "rating": pl.String,
    }
)


@pytest.mark.parametrize("operation", ["responses", "task"])
def test_struct_uses_validated_attributes_and_preserves_parent_null(sdk, operation):
    def respond(**kwargs):
        (row,) = json.loads(kwargs["input"])["user_messages"]
        if row["body"] == "no-parse":
            return SimpleNamespace(output_parsed=None)
        wire = dict.fromkeys(["children", "wire_active", "count", "scores", "rating"])
        if row["body"] == "full":
            wire.update(
                children=[{"wire_tag": "kept"}, {"wire_tag": None}, None],
                wire_active=False,
                count=2,
                scores=[0.25],
                rating="good",
            )
        return SimpleNamespace(
            output_parsed=kwargs["text_format"].model_validate(
                {"assistant_messages": [{"id": row["id"], "body": wire}]}
            )
        )

    sdk.responses.parse.side_effect = respond
    frame = pl.DataFrame({"text": [None, "all-null", "full", "no-parse", "no-parse"]}).lazy()
    result = _call(frame, operation, response_format=_Structured, batch_size=1)
    assert result["out"].dtype == _STRUCT_DTYPE
    assert result["out"].is_null().to_list() == [True, False, False, True, True]
    assert result["out"].to_list() == [
        None,
        dict.fromkeys(["children", "active", "count", "scores", "rating"]),
        {
            "children": [{"tag": "kept"}, {"tag": None}, None],
            "active": False,
            "count": 2,
            "scores": [0.25],
            "rating": "good",
        },
        None,
        None,
    ]
    assert _sent(sdk, operation) == [["all-null"], ["full"], ["no-parse"]]


@pytest.mark.parametrize("data,dtype", [([], pl.String), ([None, None], pl.Null), ([None], pl.String)])
def test_no_work_returns_typed_output_without_resolving_client(monkeypatch, data, dtype):
    def unexpected(kind):
        pytest.fail(f"Resolved a provider dependency for {kind}")

    monkeypatch.setattr(CONTAINER, "resolve", unexpected)
    frame = pl.DataFrame({"text": pl.Series(data, dtype=dtype)})
    for operation, extra, expected_dtype in [
        ("responses", {}, pl.String),
        ("task", {"response_format": _Structured}, _STRUCT_DTYPE),
        ("embeddings", {}, pl.List(pl.Float32)),
    ]:
        result = _call(frame.lazy(), operation, **extra)
        assert result["out"].to_list() == data
        assert result["out"].dtype == expected_dtype
    with pytest.raises(ValueError, match="output"):
        frame.ai.responses("text", "echo", output="text")


def test_literal_column_name_and_strings_are_not_normalized(sdk):
    frame = pl.DataFrame({"^literal$": ["", " ", " x ", "x", "", None], "literal": ["private"] * 6})
    result = frame.ai.responses("^literal$", "echo", output="out", batch_size=0)
    assert result["out"].to_list() == ["", " ", " X ", "X", "", None]
    assert _sent(sdk, "responses") == [["", " ", " x ", "x"]]


class _Unsupported(BaseModel):
    data: list[dict[str, int]]


class _Excluded(BaseModel):
    data: str = Field(exclude=True)


class _ConditionalExclusion(BaseModel):
    data: str = Field(exclude_if=lambda value: value == "")


class _Recursive(BaseModel):
    children: list["_Recursive"]


@pytest.mark.parametrize(
    "column,output,extra,expected_error,match",
    [
        (pl.col("text"), "out", {}, TypeError, "column"),
        (["text"], "out", {}, TypeError, "column"),
        ("text", ["out"], {}, TypeError, "output"),
        ("missing", "out", {}, ValueError, "missing"),
        ("n", "out", {}, TypeError, "dtype"),
        ("text", "text", {}, ValueError, "output"),
        ("text", "out", {"response_format": int}, TypeError, "response format"),
        ("text", "out", {"response_format": _Unsupported}, TypeError, "field"),
        ("text", "out", {"response_format": _Excluded}, TypeError, "exclu"),
        ("text", "out", {"response_format": _ConditionalExclusion}, TypeError, "exclu"),
        ("text", "out", {"response_format": _Recursive}, TypeError, "recursive"),
        ("text", "out", {"max_validation_retries": -1}, ValueError, "max_validation_retries"),
        ("text", "out", {"extra_body": {"input": "override"}}, ValueError, "protected request field"),
    ],
)
def test_preflight_rejects_bad_columns_formats_and_options(sdk, column, output, extra, expected_error, match):
    plan = pl.DataFrame({"text": ["visible"], "n": [1]}).lazy()
    with pytest.raises(expected_error, match=match):
        plan.ai.collect_responses(column, "echo", output=output, **extra)
    sdk.responses.parse.assert_not_called()


def test_bad_local_arguments_do_not_collect_the_plan(sdk, monkeypatch):
    plan = pl.DataFrame({"text": ["x"]}).lazy()
    monkeypatch.setattr(pl.LazyFrame, "collect", Mock(side_effect=AssertionError("unexpected collect")))
    with pytest.raises(TypeError, match="response format"):
        plan.ai.collect_task("text", PreparedTask("echo", dict), output="out")
    with pytest.raises(TypeError, match="batch_size"):
        plan.ai.collect_embeddings("text", output="out", batch_size="1")
    sdk.responses.parse.assert_not_called()
    sdk.embeddings.create.assert_not_called()


@pytest.mark.parametrize("invalid", ["", "too many tokens"], ids=["empty", "over-limit"])
def test_embedding_input_failure_propagates_after_earlier_batch_and_releases_cache(sdk, monkeypatch, invalid):
    close = BatchCache.close
    released = []

    def track_close(cache):
        released.append(len(cache.cache))
        close(cache)
        assert not len(cache.cache)

    monkeypatch.setattr(BatchCache, "close", track_close)
    frame = pl.DataFrame({"text": ["ok", None, invalid, "ok"]})
    with pytest.raises(ValueError, match="empty|exceeds"):
        frame.ai.embeddings("text", output="out", batch_size=1, limits=EmbeddingLimits(max_input_tokens=2))
    assert _sent(sdk, "embeddings") == [["ok"]]
    assert released == [1]
    assert frame.columns == ["text"]
    sdk.close.assert_not_called()


@pytest.mark.parametrize(
    "wrap,method,operation,results",
    [
        (BatchResponses, "parse", "responses", ["B"]),
        (BatchResponses, "parse", "task", ["B", "B", "extra"]),
        (BatchEmbeddings, "create", "embeddings", []),
    ],
)
def test_bad_core_result_count_does_not_scatter(sdk, monkeypatch, wrap, method, operation, results):
    monkeypatch.setattr(wrap, method, lambda self, texts: results)
    frame = pl.DataFrame({"text": ["b", None, "b"]})
    with pytest.raises(ValueError, match=r"per non-null input \(2\)"):
        _call(frame, operation)
    assert frame.columns == ["text"]


def test_response_id_and_struct_conversion_errors_propagate(sdk):
    def invalid_id(**kwargs):
        return SimpleNamespace(
            output_parsed=kwargs["text_format"].model_validate({"assistant_messages": [{"id": 42, "body": "value"}]})
        )

    sdk.responses.parse.side_effect = invalid_id
    frame = pl.DataFrame({"text": ["a"]})
    with pytest.raises(ValidationError, match="IDs"):
        frame.ai.responses("text", "echo", output="out", max_validation_retries=0)

    class NestedCount(BaseModel):
        counts: list[int]

    def too_large(**kwargs):
        return SimpleNamespace(
            output_parsed=kwargs["text_format"].model_validate(
                {"assistant_messages": [{"id": 0, "body": {"counts": [2**63]}}]}
            )
        )

    sdk.responses.parse.side_effect = too_large
    with pytest.raises((OverflowError, TypeError, pl.exceptions.PolarsError)):
        frame.ai.responses("text", "echo", output="out", response_format=NestedCount)
    assert frame.columns == ["text"]


def _namespace_observation(occupied):
    observed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""\
                import json
                import sys
                import polars as pl
                import openaivec

                occupied = sys.argv[1]
                class Other:
                    def __init__(self, obj):
                        pass

                assert not hasattr(pl.DataFrame, "ai")
                assert not hasattr(pl.LazyFrame, "ai")
                if occupied == "dataframe":
                    pl.api.register_dataframe_namespace("ai")(Other)
                    used = pl.DataFrame
                elif occupied == "lazyframe":
                    pl.api.register_lazyframe_namespace("ai")(Other)
                    used = pl.LazyFrame
                error = None
                try:
                    from openaivec import polars_ext
                except RuntimeError as exc:
                    assert ".ai" in str(exc)
                    error = "namespaceTaken"
                if occupied != "neither":
                    assert used.ai is Other
                assert not hasattr(pl.Expr, "ai")
                assert not hasattr(pl.Series, "ai")
                print(json.dumps({"dataFrame": hasattr(pl.DataFrame, "ai"),
                                  "lazyFrame": hasattr(pl.LazyFrame, "ai"), "error": error}))
                """),
            occupied,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(observed.stdout)


@pytest.mark.parametrize("occupied", ["dataframe", "lazyframe", "neither"])
def test_namespace_registration_preflights_both_classes(occupied):
    assert _namespace_observation(occupied) == {
        "dataFrame": occupied != "lazyframe",
        "lazyFrame": occupied != "dataframe",
        "error": None if occupied == "neither" else "namespaceTaken",
    }


class _ProbeStruct(BaseModel):
    label: str | None = Field(alias="wire_label")


class _ProbeOverflow(BaseModel):
    count: int


def _probe_response(case, **kwargs):
    (row,) = json.loads(kwargs["input"])["user_messages"]
    text = row["body"]
    if text == "a" and case["fault"] == "transport":
        raise APIConnectionError(request=Request("POST", "https://example.invalid/v1/responses"))
    if text == "no-parse":
        return SimpleNamespace(output_parsed=None)
    if case["format"] == "struct":
        body = {"wire_label": None if text == "empty-fields" else text}
    elif case["format"] == "overflow":
        body = {"count": 2**63}
    else:
        body = text.upper()
    identity = 42 if text == "a" and case["fault"] == "ids" else row["id"]
    return SimpleNamespace(
        output_parsed=kwargs["text_format"].model_validate({"assistant_messages": [{"id": identity, "body": body}]})
    )


def _public_observation(case, source, options):
    try:
        result = _call(source, case["operation"], **options, column=case["column"], output=case["output"], batch_size=1)
    except pl.exceptions.ColumnNotFoundError:
        return {"error": "preprocess"}
    except APIConnectionError:
        return {"error": "transport"}
    except OverflowError:
        return {"error": "conversion"}
    except ValidationError as exc:
        assert "IDs" in str(exc)
        return {"error": "ids"}
    except (TypeError, ValueError) as exc:
        for token, failure in [
            ("literal string column name", "arguments"),
            ("Unsupported Polars field type", "format"),
            ("is missing", "missing"),
            ("already exists", "collision"),
            ("String or Null dtype", "dtype"),
            ("one result per non-null input", "count"),
            (" is empty", "emptyInput"),
        ]:
            if token in str(exc):
                return {"error": failure}
        raise
    return {"columns": result.columns, "rows": [list(row) for row in result.rows()]}


def _compare_polars_cases(cases, sdk, monkeypatch):
    for case in cases:
        sdk.responses.parse.reset_mock()
        sdk.embeddings.create.reset_mock()
        sdk.responses.parse.side_effect = lambda **kwargs: _probe_response(case, **kwargs)
        polars_dtype = {"string": pl.String, "null": pl.Null, "other": pl.Int64}[case["dtype"]]
        texts = (
            case["rows"] if polars_dtype != pl.Int64 else [None if row is None else int(row) for row in case["rows"]]
        )
        frame = pl.DataFrame(
            {"tag": pl.Series(range(len(texts)), dtype=pl.Int64), "text": pl.Series(texts, dtype=polars_dtype)}
        )
        source = frame.lazy() if case["deferred"] else frame
        if case["dropRow"] is not None:
            source = (
                source.with_columns(pl.lit("not sent").alias("private"))
                .filter(pl.col("tag") != case["dropRow"])
                .select("tag", "text")
            )
        if case["badPlan"]:
            source = source.select("missing")
        if case["badColumn"]:
            case = {**case, "column": pl.col(case["column"])}
        options = {}
        if case["operation"] != "embeddings":
            options["max_validation_retries"] = 0
            options["response_format"] = {
                "text": str,
                "struct": _ProbeStruct,
                "overflow": _ProbeOverflow,
                "unsupported": _Unsupported,
            }[case["format"]]

        collected = []
        collect = pl.LazyFrame.collect
        parse = BatchResponses.parse

        def tracked_collect(plan, *args, **kwargs):
            if plan is source:
                collected.append(plan)
            return collect(plan, *args, **kwargs)

        def tamper(wrapper, inputs):
            outputs = parse(wrapper, inputs)
            return outputs[:-1] if case["fault"] == "short" else [*outputs, None]

        with monkeypatch.context() as patch:
            patch.setattr(pl.LazyFrame, "collect", tracked_collect)
            if case["fault"] in ("short", "long"):
                patch.setattr(BatchResponses, "parse", tamper)
            result = _public_observation(case, source, options)
        observation = {"collects": len(collected), "sent": _sent(sdk, case["operation"]), "result": result}
        assert observation == case["expected"], case["id"]


def test_lazy_execution_boundary_against_lean(contract_cases, sdk, monkeypatch):
    _compare_polars_cases(contract_cases["POLARS-001"], sdk, monkeypatch)


def test_missing_values_against_lean(contract_cases, sdk, monkeypatch):
    _compare_polars_cases(contract_cases["POLARS-002"], sdk, monkeypatch)


def test_column_checks_against_lean(contract_cases, sdk, monkeypatch):
    _compare_polars_cases(contract_cases["POLARS-003"], sdk, monkeypatch)


def test_ordered_batching_against_lean(contract_cases, sdk, monkeypatch):
    _compare_polars_cases(contract_cases["POLARS-004"], sdk, monkeypatch)


def test_failures_against_lean(contract_cases, sdk, monkeypatch):
    _compare_polars_cases(contract_cases["POLARS-005"], sdk, monkeypatch)


def test_namespace_registration_against_lean(contract_cases):
    for case in contract_cases["POLARS-006"]:
        occupied = "dataframe" if case["dataFrameTaken"] else "lazyframe" if case["lazyFrameTaken"] else "neither"
        assert _namespace_observation(occupied) == case["expected"], case["id"]
