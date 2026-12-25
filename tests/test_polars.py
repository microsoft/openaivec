import asyncio
import importlib
import json
import subprocess
import sys
import textwrap
import threading
from itertools import permutations
from types import SimpleNamespace
from typing import Annotated, Literal
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import tiktoken
from openai import APIConnectionError, AsyncOpenAI, InternalServerError, OpenAI
from pydantic import BaseModel, Field, ValidationError, field_serializer

import openaivec
from openaivec import EmbeddingLimits, PreparedTask
from openaivec._cache import AsyncBatchCache, BatchCache
from openaivec._embeddings import BatchEmbeddings
from openaivec._provider import CONTAINER
from openaivec._responses import AsyncBatchResponses, BatchResponses

pl = pytest.importorskip("polars")
polars_ext = importlib.import_module("openaivec.polars_ext")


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


@pytest.fixture
def async_sdk(sdk):
    client = Mock(spec=AsyncOpenAI)
    client.responses = SimpleNamespace(parse=AsyncMock(side_effect=_echo))
    client.embeddings = SimpleNamespace(create=AsyncMock(side_effect=_embed))
    openaivec.set_async_client(client)
    return client


def _sent(sdk, operation):
    if operation == "embeddings":
        return [call.kwargs["input"] for call in sdk.embeddings.create.call_args_list]
    return [
        [row["body"] for row in json.loads(call.kwargs["input"])["user_messages"]]
        for call in sdk.responses.parse.call_args_list
    ]


def _call(frame, operation, *, column="text", output="out", asynchronous=False, **kwargs):
    namespace = frame.aio if asynchronous else frame.ai
    method = getattr(namespace, f"collect_{operation}" if isinstance(frame, pl.LazyFrame) else operation)
    if operation == "embeddings":
        return method(column, output=output, **kwargs)
    if operation == "task":
        task = PreparedTask("echo", kwargs.pop("response_format", str))
        return method(column, task, output=output, **kwargs)
    return method(column, "echo", output=output, **kwargs)


@pytest.mark.parametrize("operation", ["responses", "task", "embeddings"])
@pytest.mark.parametrize("lazy", [False, True])
async def test_polars_accessors_share_ordered_core_batching(sdk, async_sdk, operation, lazy):
    frame = pl.DataFrame({"n": [4, 3, 2, 1], "text": ["b", None, "a", "b"], "other": ["private"] * 4})
    source = frame.lazy() if lazy else frame
    options = {"dimensions": 2} if operation == "embeddings" else {"reasoning": {"effort": "none"}}
    for asynchronous, client in [(False, sdk), (True, async_sdk)]:
        for batch_size, expected_sent in [(1, [["b"], ["a"]]), (0, [["b", "a"]])]:
            concurrency = {"max_concurrency": 1} if asynchronous else {}
            result = _call(
                source, operation, asynchronous=asynchronous, batch_size=batch_size, **options, **concurrency
            )
            if asynchronous:
                result = await result
            assert result is not frame
            assert result.columns == [*frame.columns, "out"]
            assert result.drop("out").equals(frame)
            if operation == "embeddings":
                assert result["out"].dtype == pl.List(pl.Float32)
                assert result["out"].to_list() == [[98.0, 1.0], None, [97.0, 1.0], [98.0, 1.0]]
                assert client.embeddings.create.call_args.kwargs["model"] == "fake-embeddings-deployment"
                assert client.embeddings.create.call_args.kwargs["dimensions"] == 2
            else:
                assert result["out"].dtype == pl.String
                assert result["out"].to_list() == ["B", None, "A", "B"]
                assert client.responses.parse.call_args.kwargs["model"] == "fake-responses-deployment"
                assert client.responses.parse.call_args.kwargs["reasoning"] == {"effort": "none"}
            assert _sent(client, operation) == expected_sent
            client.responses.parse.reset_mock()
            client.embeddings.create.reset_mock()
        client.close.assert_not_called()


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
async def test_struct_uses_validated_attributes_and_preserves_parent_null(sdk, async_sdk, operation):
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

    frame = pl.DataFrame({"text": [None, "all-null", "full", "no-parse", "no-parse"]}).lazy()
    expected = [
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
    for asynchronous, client in [(False, sdk), (True, async_sdk)]:
        client.responses.parse.side_effect = respond
        concurrency = {"max_concurrency": 1} if asynchronous else {}
        result = _call(
            frame, operation, response_format=_Structured, batch_size=1, asynchronous=asynchronous, **concurrency
        )
        if asynchronous:
            result = await result
        assert result["out"].dtype == _STRUCT_DTYPE
        assert result["out"].is_null().to_list() == [True, False, False, True, True]
        assert result["out"].to_list() == expected
        assert _sent(client, operation) == [["all-null"], ["full"], ["no-parse"]]


@pytest.mark.parametrize("data,dtype", [([], pl.String), ([None, None], pl.Null), ([None], pl.String)])
async def test_no_work_returns_typed_output_without_resolving_client(monkeypatch, data, dtype):
    def unexpected(kind):
        pytest.fail(f"Resolved a provider dependency for {kind}")

    monkeypatch.setattr(CONTAINER, "resolve", unexpected)
    frame = pl.DataFrame({"text": pl.Series(data, dtype=dtype)})
    for asynchronous in (False, True):
        for operation, extra, expected_dtype in [
            ("responses", {}, pl.String),
            ("task", {"response_format": _Structured}, _STRUCT_DTYPE),
            ("embeddings", {}, pl.List(pl.Float32)),
        ]:
            result = _call(frame.lazy(), operation, asynchronous=asynchronous, **extra)
            if asynchronous:
                result = await result
            assert result["out"].to_list() == data
            assert result["out"].dtype == expected_dtype
        with pytest.raises(ValueError, match="output"):
            result = _call(frame, "responses", output="text", asynchronous=asynchronous)
            if asynchronous:
                await result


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


def _namespace_observation(taken, *, strict=False):
    observed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""\
                import json
                import sys
                import warnings
                import polars as pl
                import openaivec

                class Other:
                    def __init__(self, obj):
                        pass

                owners = [
                    (pl.DataFrame, pl.api.register_dataframe_namespace),
                    (pl.LazyFrame, pl.api.register_lazyframe_namespace),
                    (pl.Series, pl.api.register_series_namespace),
                ]
                registrations = [(owner, register, name) for name in ("ai", "aio") for owner, register in owners]
                assert all(not hasattr(owner, name) for owner, _, name in registrations)
                occupied = [slot for slot, present in zip(registrations, json.loads(sys.argv[1]), strict=True) if present]
                for _, register, name in occupied:
                    register(name)(Other)
                error = None
                warning = None
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("error" if sys.argv[2] == "strict" else "always", RuntimeWarning)
                    try:
                        from openaivec import polars_ext
                    except RuntimeError as exc:
                        assert ".ai is already in use" in str(exc)
                        error = "namespaceTaken"
                    except RuntimeWarning as exc:
                        assert ".aio is already in use" in str(exc)
                        error = "warningAsError"
                    if captured:
                        (event,) = captured
                        assert event.category is RuntimeWarning and ".aio is already in use" in str(event.message)
                        warning = "namespaceTaken"
                assert all(getattr(owner, name) is Other for owner, _, name in occupied)
                assert hasattr(pl.Expr, "ai") == (error is None)
                assert not hasattr(pl.Expr, "aio")
                print(json.dumps({
                    name: [hasattr(owner, name) for owner, _ in owners]
                    for name in ("ai", "aio")
                } | {"error": error, "warning": warning}))
                """),
            json.dumps(taken),
            "strict" if strict else "normal",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(observed.stdout)


@pytest.mark.parametrize("owner", [0, 1, 2], ids=["frame", "lazy", "series"])
def test_async_namespace_conflict_preserves_sync_namespace(owner):
    aio = [index == owner for index in range(3)]
    assert _namespace_observation([False, False, False, *aio]) == {
        "ai": [True, True, True],
        "aio": aio,
        "error": None,
        "warning": "namespaceTaken",
    }


@pytest.mark.parametrize("aio", [[True, False, False], [False, False, True]], ids=["frame", "series"])
def test_async_namespace_warning_as_error_leaves_namespaces_unchanged(aio):
    assert _namespace_observation([False, False, False, *aio], strict=True) == {
        "ai": [False, False, False],
        "aio": aio,
        "error": "warningAsError",
        "warning": None,
    }


def test_series_sync_namespace_conflict_takes_priority():
    assert _namespace_observation([False, False, True, True, False, False]) == {
        "ai": [False, False, True],
        "aio": [True, False, False],
        "error": "namespaceTaken",
        "warning": None,
    }


class _ProbeStruct(BaseModel):
    label: str | None = Field(alias="wire_label")


class _ProbeOverflow(BaseModel):
    count: int


def _probe_response(case, **kwargs):
    (row,) = json.loads(kwargs["input"])["user_messages"]
    text = row["body"]
    if text == "a" and case["fault"] == "transport":
        raise APIConnectionError(request=httpx.Request("POST", "https://example.invalid/v1/responses"))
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


async def _public_observation(case, source, options, asynchronous):
    try:
        result = _call(
            source,
            case["operation"],
            **options,
            column=case["column"],
            output=case["output"],
            batch_size=1,
            asynchronous=asynchronous,
        )
        if asynchronous:
            result = await result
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


async def _compare_polars_cases(cases, sdk, async_sdk, monkeypatch):
    for case in cases:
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

        collect = pl.LazyFrame.collect
        parse, async_parse = BatchResponses.parse, AsyncBatchResponses.parse

        def tracked_collect(plan, *args, **kwargs):
            if plan is source:
                collected.append(plan)
            return collect(plan, *args, **kwargs)

        def alter(outputs):
            return outputs[:-1] if case["fault"] == "short" else [*outputs, None]

        async def async_tamper(wrapper, inputs):
            return alter(await async_parse(wrapper, inputs))

        for asynchronous, client in [(False, sdk), (True, async_sdk)]:
            collected = []
            client.responses.parse.reset_mock()
            client.embeddings.create.reset_mock()
            client.responses.parse.side_effect = lambda **kwargs: _probe_response(case, **kwargs)
            with monkeypatch.context() as patch:
                patch.setattr(pl.LazyFrame, "collect", tracked_collect)
                if case["fault"] in ("short", "long"):
                    if asynchronous:
                        patch.setattr(AsyncBatchResponses, "parse", async_tamper)
                    else:
                        patch.setattr(BatchResponses, "parse", lambda wrapper, inputs: alter(parse(wrapper, inputs)))
                concurrency = {"max_concurrency": 1} if asynchronous else {}
                result = await _public_observation(case, source, options | concurrency, asynchronous)
            observation = {"collects": len(collected), "sent": _sent(client, case["operation"]), "result": result}
            assert observation == case["expected"], (case["id"], asynchronous)


async def test_lazy_execution_boundary_against_lean(contract_cases, sdk, async_sdk, monkeypatch):
    await _compare_polars_cases(contract_cases["POLARS-001"], sdk, async_sdk, monkeypatch)


async def test_missing_values_against_lean(contract_cases, sdk, async_sdk, monkeypatch):
    await _compare_polars_cases(contract_cases["POLARS-002"], sdk, async_sdk, monkeypatch)


async def test_column_checks_against_lean(contract_cases, sdk, async_sdk, monkeypatch):
    await _compare_polars_cases(contract_cases["POLARS-003"], sdk, async_sdk, monkeypatch)


async def test_ordered_batching_against_lean(contract_cases, sdk, async_sdk, monkeypatch):
    await _compare_polars_cases(contract_cases["POLARS-004"], sdk, async_sdk, monkeypatch)


async def test_failures_against_lean(contract_cases, sdk, async_sdk, monkeypatch):
    await _compare_polars_cases(contract_cases["POLARS-005"], sdk, async_sdk, monkeypatch)


def test_namespace_registration_against_lean(contract_cases):
    for case in contract_cases["POLARS-006"]:
        assert _namespace_observation(case["taken"], strict=case["strict"]) == case["expected"], case["id"]


@pytest.mark.parametrize("limit,error", [(True, TypeError), (1.5, TypeError), (0, ValueError), (-1, ValueError)])
async def test_async_concurrency_validation_precedes_lazy_collect(async_sdk, monkeypatch, limit, error):
    source = pl.DataFrame({"text": [None]}).lazy()
    collect = Mock(side_effect=AssertionError("unexpected collect"))
    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    for operation in ("responses", "task", "embeddings"):
        with pytest.raises(error, match="max_concurrency"):
            await _call(source, operation, asynchronous=True, max_concurrency=limit)
    collect.assert_not_called()
    async_sdk.responses.parse.assert_not_called()
    async_sdk.embeddings.create.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
async def test_async_lazy_collect_runs_once_off_loop_before_inference(async_sdk, monkeypatch, cancel):
    source = (
        pl.DataFrame({"text": ["b", "filtered", None, "a", "b"], "keep": [True, False, True, True, True]})
        .lazy()
        .filter(pl.col("keep"))
        .select("text")
    )
    source.explain()
    assert source.collect_schema().names() == ["text"]
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    collect = pl.LazyFrame.collect
    visits = []

    def blocked_collect(plan, *args, **kwargs):
        if plan is not source:
            return collect(plan, *args, **kwargs)
        visits.append(threading.get_ident())
        assert visits[-1] != loop_thread
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(5):
                raise TimeoutError("collect was not released")
            return collect(plan, *args, **kwargs)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(pl.LazyFrame, "collect", blocked_collect)
    async with asyncio.timeout(5):
        pending = asyncio.create_task(source.aio.collect_responses("text", "echo", output="out", batch_size=1))
        try:
            await started.wait()
            async_sdk.responses.parse.assert_not_called()
            if cancel:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert not finished.is_set()
                release.set()
                await finished.wait()
                async_sdk.responses.parse.assert_not_called()
            else:
                release.set()
                result = await pending
                assert result.to_dict(as_series=False) == {"text": ["b", None, "a", "b"], "out": ["B", None, "A", "B"]}
                assert _sent(async_sdk, "responses") == [["b"], ["a"]]
            assert len(visits) == 1
        finally:
            release.set()
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


async def _observe_dispatch(case, monkeypatch):
    operation = case["operation"]
    mode, limit = case["mode"], case["limit"]
    inputs = case["inputs"]
    frame = pl.DataFrame({"tag": range(len(inputs)), "text": inputs})
    source = frame.lazy() if case["deferred"] else frame
    ready = asyncio.Event()
    keys = [key for key in dict.fromkeys(inputs) if key is not None]
    started = {key: asyncio.Event() for key in keys}
    release = {key: asyncio.Event() for key in keys}
    finished = {key: asyncio.Event() for key in keys}
    sent, completed, caches = [], [], []
    active, workers = set(), set()

    async def transport(request):
        body = json.loads(request.content)
        if operation == "embeddings":
            assert request.url.path == "/v1/embeddings"
            (key,) = body["input"]
            reply = {"data": [{"index": 0, "embedding": [ord(key[0]), len(key)]}]}
        else:
            assert request.url.path == "/v1/responses"
            (message,) = json.loads(body["input"])["user_messages"]
            key = message["body"]
            text = json.dumps({"assistant_messages": [{"id": message["id"], "body": key.upper()}]})
            reply = {
                "id": "test-response",
                "object": "response",
                "created_at": 0,
                "model": body["model"],
                "output": [
                    {
                        "id": "test-message",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
            }
        assert not started[key].is_set()
        workers.add(asyncio.current_task())
        sent.append([key])
        active.add(key)
        assert len(active) <= limit
        started[key].set()
        if len(active) == limit:
            ready.set()
        try:
            await release[key].wait()
            if mode == "failure" and key == "b":
                return httpx.Response(500, json={"error": {"message": "provider failed"}})
            completed.append(key)
            return httpx.Response(200, json=reply)
        finally:
            active.remove(key)
            finished[key].set()

    aclose = AsyncBatchCache.aclose

    async def track_close(cache):
        assert not active and all(worker.done() for worker in workers)
        assert not cache._inflight and cache._active_calls == 0
        await aclose(cache)
        assert not len(cache.cache)
        caches.append(cache)

    http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    async with (
        AsyncOpenAI(api_key="test", base_url="https://example.invalid/v1", max_retries=0, http_client=http) as client,
        asyncio.timeout(5) as deadline,
    ):
        with monkeypatch.context() as patch:
            patch.setattr(AsyncBatchCache, "aclose", track_close)
            openaivec.set_async_client(client)
            pending = asyncio.create_task(
                _call(source, operation, asynchronous=True, batch_size=1, max_concurrency=limit, show_progress=False)
            )
            try:
                await ready.wait()
                blocked = sent.copy()
                if mode == "cancel":
                    pending.cancel()
                elif mode == "failure":
                    release["b"].set()
                else:
                    for key in case["order"]:
                        await started[key].wait()
                        release[key].set()
                        await finished[key].wait()
                try:
                    result = await pending
                except asyncio.CancelledError:
                    assert mode == "cancel" and not deadline.expired()
                    observation = {"error": "cancelled"}
                except InternalServerError:
                    assert mode == "failure"
                    observation = {"error": "transport"}
                else:
                    assert mode == "success"
                    dtype = pl.List(pl.Float32) if operation == "embeddings" else pl.String
                    assert result["out"].dtype == dtype
                    observation = {"columns": result.columns, "rows": [list(row) for row in result.rows()]}
                assert len(caches) == 1
                assert not client.is_closed()
                assert frame.columns == ["tag", "text"]
                return {
                    "blocked": blocked,
                    "sent": sent,
                    "completed": completed,
                    "active": len(active),
                    "result": observation,
                }
            finally:
                for gate in release.values():
                    gate.set()
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize(
    "operation,mode,deferred",
    [("responses", "success", False), ("task", "failure", True), ("embeddings", "cancel", False)],
)
async def test_async_dispatch_restores_order_and_stops_queued_work(sdk, monkeypatch, operation, mode, deferred):
    actual = await _observe_dispatch(
        {
            "operation": operation,
            "mode": mode,
            "deferred": deferred,
            "limit": 2,
            "inputs": ["b", None, "a", "b", "c"],
            "order": ["a", "c", "b"],
        },
        monkeypatch,
    )
    assert actual["blocked"] in ([["b"], ["a"]], [["a"], ["b"]])
    assert actual["active"] == 0
    if mode == "success":
        assert actual["sent"] == [*actual["blocked"], ["c"]]
        assert actual["completed"] == ["a", "c", "b"]
        assert [row[-1] for row in actual["result"]["rows"]] == ["B", None, "A", "B", "C"]
    else:
        assert actual["sent"] == actual["blocked"]
        assert actual["completed"] == []
        assert actual["result"] == {"error": "cancelled" if mode == "cancel" else "transport"}


async def test_async_dispatch_against_lean(contract_cases, sdk, monkeypatch):
    for case in contract_cases["POLARS-007"]:
        actual = await _observe_dispatch(case, monkeypatch)
        expected = case["expected"]
        # The model orders admission, not transport entry within the first concurrent wave.
        allowed = [
            {**expected, "blocked": list(wave), "sent": [*wave, *expected["sent"][len(wave) :]]}
            for wave in permutations(expected["blocked"])
        ]
        assert actual in allowed, case["id"]


class _Sentiment(BaseModel):
    sentiment: str
    confidence: float


def _structured(**kwargs):
    rows = list(reversed(json.loads(kwargs["input"])["user_messages"]))
    bodies = [{"sentiment": "positive" if "love" in row["body"] else "negative", "confidence": 0.9} for row in rows]
    return SimpleNamespace(
        output_parsed=kwargs["text_format"].model_validate(
            {"assistant_messages": [{"id": row["id"], "body": body} for row, body in zip(rows, bodies)]}
        )
    )


class TestSeriesSync:
    def test_series_responses(self, sdk):
        series = pl.Series("name", ["apple", "banana", "cherry"])
        result = series.ai.responses("translate to French", batch_size=1, show_progress=False)

        assert isinstance(result, pl.Series)
        assert result.name == "name"
        assert result.dtype == pl.String
        assert result.to_list() == ["APPLE", "BANANA", "CHERRY"]
        assert sdk.responses.parse.call_args.kwargs["model"] == "fake-responses-deployment"
        assert _sent(sdk, "responses") == [["apple"], ["banana"], ["cherry"]]
        sdk.close.assert_not_called()

    def test_series_embeddings(self, sdk):
        series = pl.Series("name", ["apple", "banana", "cherry"])
        result = series.ai.embeddings(batch_size=0, show_progress=False, dimensions=2)

        assert isinstance(result, pl.Series)
        assert result.name == "name"
        assert result.dtype == pl.List(pl.Float32)
        assert result.to_list() == [[97.0, 5.0], [98.0, 6.0], [99.0, 6.0]]
        assert sdk.embeddings.create.call_args.kwargs["model"] == "fake-embeddings-deployment"
        assert sdk.embeddings.create.call_args.kwargs["dimensions"] == 2
        assert _sent(sdk, "embeddings") == [["apple", "banana", "cherry"]]
        sdk.close.assert_not_called()

    def test_series_task(self, sdk):
        series = pl.Series("word", ["cat", "dog"])
        task = PreparedTask("echo", str)
        result = series.ai.task(task, batch_size=2, show_progress=False, reasoning={"effort": "none"})

        assert result.name == "word"
        assert result.dtype == pl.String
        assert result.to_list() == ["CAT", "DOG"]
        assert sdk.responses.parse.call_args.kwargs["reasoning"] == {"effort": "none"}
        assert _sent(sdk, "responses") == [["cat", "dog"]]

    def test_structured_output_with_pydantic(self, sdk):
        sdk.responses.parse.side_effect = _structured
        series = pl.Series("review", ["I love this product!", "This is terrible", None])
        result = series.ai.responses(
            "Analyze sentiment and provide confidence score",
            response_format=_Sentiment,
            batch_size=1,
            show_progress=False,
        )

        assert result.name == "review"
        assert result.dtype == pl.Struct({"sentiment": pl.String, "confidence": pl.Float64})
        assert result.to_list() == [
            {"sentiment": "positive", "confidence": 0.9},
            {"sentiment": "negative", "confidence": 0.9},
            None,
        ]
        assert _sent(sdk, "responses") == [["I love this product!"], ["This is terrible"]]

    def test_series_structured_task(self, sdk):
        sdk.responses.parse.side_effect = _structured
        series = pl.Series("review", ["I love it", "Terrible"])
        task = PreparedTask("classify", _Sentiment)
        result = series.ai.task(task, batch_size=0, show_progress=False)

        assert result.dtype == pl.Struct({"sentiment": pl.String, "confidence": pl.Float64})
        assert [row["sentiment"] for row in result.to_list()] == ["positive", "negative"]

    def test_series_with_nulls(self, sdk):
        series = pl.Series("text", ["b", None, "a", "b"])
        result = series.ai.responses("echo", batch_size=1, show_progress=False)

        assert result.name == "text"
        assert result.to_list() == ["B", None, "A", "B"]
        assert _sent(sdk, "responses") == [["b"], ["a"]]

    def test_output_name(self, sdk):
        series = pl.Series("text", ["a"])
        renamed = series.ai.responses("echo", output="upper", show_progress=False)
        assert renamed.name == "upper"
        assert renamed.to_list() == ["A"]
        embedded = series.ai.embeddings(output="vector", show_progress=False)
        assert embedded.name == "vector"
        assert embedded.dtype == pl.List(pl.Float32)
        assert series.name == "text"
        assert series.to_list() == ["a"]

    def test_empty_series_handling(self, monkeypatch):
        def unexpected(kind):
            pytest.fail(f"Resolved a provider dependency for {kind}")

        monkeypatch.setattr(CONTAINER, "resolve", unexpected)
        empty = pl.Series("text", [], dtype=pl.String)
        for result, expected_dtype in [
            (empty.ai.responses("echo"), pl.String),
            (
                empty.ai.responses("echo", response_format=_Sentiment),
                pl.Struct({"sentiment": pl.String, "confidence": pl.Float64}),
            ),
            (empty.ai.task(PreparedTask("echo", str)), pl.String),
            (empty.ai.embeddings(), pl.List(pl.Float32)),
        ]:
            assert result.name == "text"
            assert result.dtype == expected_dtype
            assert result.to_list() == []

        all_null = pl.Series("text", [None, None], dtype=pl.Null)
        for result in (
            all_null.ai.responses("echo"),
            all_null.ai.task(PreparedTask("echo", str)),
            all_null.ai.embeddings(),
        ):
            assert result.name == "text"
            assert result.to_list() == [None, None]
        assert all_null.ai.embeddings().dtype == pl.List(pl.Float32)

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_batch_size_consistency(self, sdk, batch_size):
        series = pl.Series("text", ["apple", "banana", "cherry"])
        result = series.ai.responses("echo", batch_size=batch_size, show_progress=False)
        assert result.name == "text"
        assert result.to_list() == ["APPLE", "BANANA", "CHERRY"]
        assert [item for batch in _sent(sdk, "responses") for item in batch] == ["apple", "banana", "cherry"]

    def test_no_parsed_response_becomes_null(self, sdk):
        def no_parse(**kwargs):
            return SimpleNamespace(output_parsed=None)

        sdk.responses.parse.side_effect = no_parse
        series = pl.Series("text", ["a", "b"])
        result = series.ai.responses("echo", batch_size=1, show_progress=False)
        assert result.to_list() == [None, None]
        assert result.dtype == pl.String

    def test_embedding_failure_releases_cache(self, sdk, monkeypatch):
        close = BatchCache.close
        released = []

        def track_close(cache):
            released.append(len(cache.cache))
            close(cache)
            assert not len(cache.cache)

        monkeypatch.setattr(BatchCache, "close", track_close)
        series = pl.Series("text", ["ok", None, "", "ok"])
        with pytest.raises(ValueError, match="empty|exceeds"):
            series.ai.embeddings(batch_size=1, show_progress=False)
        assert _sent(sdk, "embeddings") == [["ok"]]
        assert released == [1]
        sdk.close.assert_not_called()

    def test_bad_core_result_count_raises(self, sdk, monkeypatch):
        monkeypatch.setattr(BatchResponses, "parse", lambda self, texts: ["A"])
        series = pl.Series("text", ["a", "b"])
        with pytest.raises(ValueError, match=r"per non-null input \(2\)"):
            series.ai.responses("echo", show_progress=False)

    def test_bad_embedding_result_count_raises(self, sdk, monkeypatch):
        monkeypatch.setattr(BatchEmbeddings, "create", lambda self, texts: [])
        series = pl.Series("text", ["a"])
        with pytest.raises(ValueError, match=r"per non-null input \(1\)"):
            series.ai.embeddings(show_progress=False)

    @pytest.mark.parametrize(
        "kwargs,expected_error,match",
        [
            ({"output": 1}, TypeError, "output"),
            ({"batch_size": "1"}, TypeError, "batch_size"),
            ({"show_progress": 1}, TypeError, "show_progress"),
            ({"max_validation_retries": -1}, ValueError, "max_validation_retries"),
            ({"response_format": int}, TypeError, "response format"),
            ({"multimodal": True}, TypeError, "multimodal"),
            ({"extra_body": {"input": "override"}}, ValueError, "protected request field"),
        ],
    )
    def test_preflight_rejects_bad_options(self, sdk, kwargs, expected_error, match):
        series = pl.Series("text", ["a"])
        with pytest.raises(expected_error, match=match):
            series.ai.responses("echo", **{"show_progress": False, **kwargs})
        sdk.responses.parse.assert_not_called()

    def test_preflight_rejects_bad_input_dtype(self, sdk):
        series = pl.Series("numbers", [1, 2, 3])
        with pytest.raises(TypeError, match="String or Null dtype"):
            series.ai.responses("echo", show_progress=False)
        with pytest.raises(TypeError, match="String or Null dtype"):
            series.ai.embeddings(show_progress=False)
        sdk.responses.parse.assert_not_called()
        sdk.embeddings.create.assert_not_called()

    @pytest.mark.parametrize("operation", ["responses", "task", "embeddings"])
    def test_matches_dataframe_and_lazyframe_results(self, sdk, operation):
        frame = pl.DataFrame({"text": ["b", None, "a", "b"]})

        for lazy in (False, True):
            source = frame.lazy() if lazy else frame
            method = getattr(source.ai, f"collect_{operation}" if lazy else operation)
            if operation == "embeddings":
                expected = method("text", output="out", batch_size=1, show_progress=False).get_column("out")
            elif operation == "task":
                expected = method(
                    "text", PreparedTask("echo", str), output="out", batch_size=1, show_progress=False
                ).get_column("out")
            else:
                expected = method("text", "echo", output="out", batch_size=1, show_progress=False).get_column("out")

            series = frame.get_column("text")
            if operation == "embeddings":
                actual = series.ai.embeddings(batch_size=1, show_progress=False)
            elif operation == "task":
                actual = series.ai.task(PreparedTask("echo", str), batch_size=1, show_progress=False)
            else:
                actual = series.ai.responses("echo", batch_size=1, show_progress=False)

            assert actual.name == "text"
            assert actual.dtype == expected.dtype
            assert actual.to_list() == expected.to_list()


class TestSeriesAsync:
    @pytest.mark.asyncio
    async def test_series_aio_responses(self, async_sdk):
        series = pl.Series("name", ["apple", "banana", "cherry"])
        result = await series.aio.responses("translate to French", batch_size=1, max_concurrency=2, show_progress=False)

        assert isinstance(result, pl.Series)
        assert result.name == "name"
        assert result.dtype == pl.String
        assert result.to_list() == ["APPLE", "BANANA", "CHERRY"]
        assert async_sdk.responses.parse.call_args.kwargs["model"] == "fake-responses-deployment"
        assert sorted(_sent(async_sdk, "responses")) == [["apple"], ["banana"], ["cherry"]]
        async_sdk.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_series_aio_embeddings(self, async_sdk):
        series = pl.Series("name", ["apple", "banana", "cherry"])
        result = await series.aio.embeddings(batch_size=0, max_concurrency=2, show_progress=False, dimensions=2)

        assert isinstance(result, pl.Series)
        assert result.name == "name"
        assert result.dtype == pl.List(pl.Float32)
        assert result.to_list() == [[97.0, 5.0], [98.0, 6.0], [99.0, 6.0]]
        assert async_sdk.embeddings.create.call_args.kwargs["model"] == "fake-embeddings-deployment"
        assert async_sdk.embeddings.create.call_args.kwargs["dimensions"] == 2
        assert _sent(async_sdk, "embeddings") == [["apple", "banana", "cherry"]]
        async_sdk.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_series_aio_task(self, async_sdk):
        series = pl.Series("word", ["cat", "dog"])
        task = PreparedTask("echo", str)
        result = await series.aio.task(
            task, batch_size=2, max_concurrency=1, show_progress=False, reasoning={"effort": "none"}
        )

        assert result.name == "word"
        assert result.dtype == pl.String
        assert result.to_list() == ["CAT", "DOG"]
        assert async_sdk.responses.parse.call_args.kwargs["reasoning"] == {"effort": "none"}

    @pytest.mark.asyncio
    async def test_series_aio_structured_output_with_pydantic(self, async_sdk):
        async_sdk.responses.parse.side_effect = _structured
        series = pl.Series("review", ["I love this product!", "This is terrible", None])
        result = await series.aio.responses(
            "Analyze sentiment and provide confidence score",
            response_format=_Sentiment,
            batch_size=1,
            max_concurrency=2,
            show_progress=False,
        )

        assert result.dtype == pl.Struct({"sentiment": pl.String, "confidence": pl.Float64})
        assert result.to_list() == [
            {"sentiment": "positive", "confidence": 0.9},
            {"sentiment": "negative", "confidence": 0.9},
            None,
        ]
        assert sorted(_sent(async_sdk, "responses")) == [["I love this product!"], ["This is terrible"]]

    @pytest.mark.asyncio
    async def test_series_aio_nulls_and_order_restoration(self, async_sdk):
        series = pl.Series("text", ["b", None, "a", "b", "c"])
        result = await series.aio.responses("echo", batch_size=1, max_concurrency=2, show_progress=False)

        assert result.name == "text"
        assert result.to_list() == ["B", None, "A", "B", "C"]
        assert sorted(_sent(async_sdk, "responses")) == [["a"], ["b"], ["c"]]

    @pytest.mark.parametrize(
        "name,output",
        [("", None), ("__openaivec_series_input__", ""), ("__openaivec_series_output__", "upper")],
    )
    @pytest.mark.asyncio
    async def test_series_aio_output_name(self, async_sdk, name, output):
        series = pl.Series(name, ["a"])
        renamed = await series.aio.responses("echo", output=output, show_progress=False)
        assert renamed.name == (name if output is None else output)
        assert renamed.to_list() == ["A"]
        embedded = await series.aio.embeddings(output=name, show_progress=False)
        assert embedded.name == name
        assert embedded.dtype == pl.List(pl.Float32)
        assert series.name == name
        assert series.to_list() == ["a"]

    @pytest.mark.asyncio
    async def test_series_aio_empty_and_all_null_no_client(self, monkeypatch):
        def unexpected(kind):
            pytest.fail(f"Resolved a provider dependency for {kind}")

        monkeypatch.setattr(CONTAINER, "resolve", unexpected)
        empty = pl.Series("text", [], dtype=pl.String)
        for result, expected_dtype in [
            (await empty.aio.responses("echo", show_progress=False), pl.String),
            (await empty.aio.task(PreparedTask("echo", str), show_progress=False), pl.String),
            (await empty.aio.embeddings(show_progress=False), pl.List(pl.Float32)),
        ]:
            assert result.name == "text"
            assert result.dtype == expected_dtype
            assert result.to_list() == []

        all_null = pl.Series("text", [None, None], dtype=pl.Null)
        assert (await all_null.aio.responses("echo", show_progress=False)).to_list() == [None, None]
        assert (await all_null.aio.task(PreparedTask("echo", str), show_progress=False)).to_list() == [None, None]
        assert (await all_null.aio.embeddings(show_progress=False)).to_list() == [None, None]

    @pytest.mark.parametrize("limit,error", [(True, TypeError), (1.5, TypeError), (0, ValueError), (-1, ValueError)])
    @pytest.mark.asyncio
    async def test_series_aio_concurrency_validation(self, async_sdk, limit, error):
        series = pl.Series("text", ["a"])
        for operation in ("responses", "task", "embeddings"):
            with pytest.raises(error, match="max_concurrency"):
                if operation == "embeddings":
                    await series.aio.embeddings(max_concurrency=limit, show_progress=False)
                elif operation == "task":
                    await series.aio.task(PreparedTask("echo", str), max_concurrency=limit, show_progress=False)
                else:
                    await series.aio.responses("echo", max_concurrency=limit, show_progress=False)
        async_sdk.responses.parse.assert_not_called()
        async_sdk.embeddings.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_series_aio_invalid_options_fail_before_thread_submission(self, async_sdk, monkeypatch):
        def unexpected_to_thread(*args, **kwargs):
            pytest.fail("Submitted work to the executor before local validation")

        monkeypatch.setattr(polars_ext, "to_thread", unexpected_to_thread)
        series = pl.Series("text", ["a"])

        for kwargs, expected_error, match in [
            ({"response_format": int}, TypeError, "response format"),
            ({"max_validation_retries": -1}, ValueError, "max_validation_retries"),
            ({"batch_size": "1"}, TypeError, "batch_size"),
            ({"multimodal": True}, TypeError, "multimodal"),
            ({"extra_body": {"input": "override"}}, ValueError, "protected request field"),
            ({"column": "text"}, TypeError, "Series methods do not accept a column"),
        ]:
            with pytest.raises(expected_error, match=match):
                await series.aio.responses("echo", **kwargs)

        with pytest.raises(TypeError, match="response format"):
            await series.aio.task(PreparedTask("echo", dict))
        with pytest.raises(TypeError, match="Series methods do not accept a column"):
            await series.aio.task(PreparedTask("echo", str), column="text")

        for kwargs, expected_error, match in [
            ({"batch_size": "1"}, TypeError, "batch_size"),
            ({"limits": "bad"}, TypeError, "limits"),
            ({"extra_body": {"input": "override"}}, ValueError, "protected request field"),
            ({"column": "text"}, TypeError, "Series methods do not accept a column"),
        ]:
            with pytest.raises(expected_error, match=match):
                await series.aio.embeddings(**kwargs)

        async_sdk.responses.parse.assert_not_called()
        async_sdk.embeddings.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_series_aio_preserves_preflight_schema_and_options(self, async_sdk, monkeypatch):
        series = pl.Series("review", ["I love it", None])
        extra_body = {"test_option": "initial"}
        text = {"verbosity": "low"}
        rebuild = Mock(wraps=_Sentiment.model_rebuild)
        monkeypatch.setattr(_Sentiment, "model_rebuild", rebuild)
        async_sdk.responses.parse.side_effect = _structured
        loop_thread = threading.get_ident()
        series_frame = polars_ext._series_frame

        def mutate_options(source):
            assert threading.get_ident() != loop_thread
            rebuild.assert_called_once()
            extra_body["input"] = "override"
            text["format"] = "override"
            return series_frame(source)

        monkeypatch.setattr(polars_ext, "_series_frame", mutate_options)
        result = await series.aio.task(
            PreparedTask("classify", _Sentiment), extra_body=extra_body, text=text, show_progress=False
        )

        rebuild.assert_called_once()
        assert result.dtype == pl.Struct({"sentiment": pl.String, "confidence": pl.Float64})
        assert result.to_list() == [{"sentiment": "positive", "confidence": 0.9}, None]
        options = async_sdk.responses.parse.call_args.kwargs
        assert options["extra_body"] == {"test_option": "initial"}
        assert options["text"] == {"verbosity": "low"}

    @pytest.mark.asyncio
    async def test_series_aio_no_parsed_response_becomes_null(self, async_sdk):
        async def no_parse(**kwargs):
            return SimpleNamespace(output_parsed=None)

        async_sdk.responses.parse.side_effect = no_parse
        series = pl.Series("text", ["a", "b"])
        result = await series.aio.responses("echo", batch_size=1, show_progress=False)
        assert result.to_list() == [None, None]
        assert result.dtype == pl.String

    @pytest.mark.asyncio
    async def test_series_aio_bad_core_result_count(self, async_sdk, monkeypatch):
        async def short_result(self, texts):
            return ["A"]

        monkeypatch.setattr(AsyncBatchResponses, "parse", short_result)
        series = pl.Series("text", ["a", "b"])
        with pytest.raises(ValueError, match=r"per non-null input \(2\)"):
            await series.aio.responses("echo", show_progress=False)

    @pytest.mark.asyncio
    async def test_series_aio_cancellation_releases_cache(self, async_sdk, monkeypatch):
        started = asyncio.Event()
        closed = []

        async def blocked_parse(self, texts):
            started.set()
            await asyncio.Event().wait()

        aclose = AsyncBatchCache.aclose

        async def track_close(cache):
            await aclose(cache)
            closed.append(cache)

        monkeypatch.setattr(AsyncBatchResponses, "parse", blocked_parse)
        monkeypatch.setattr(AsyncBatchCache, "aclose", track_close)
        series = pl.Series("text", ["a"])

        pending = asyncio.create_task(series.aio.responses("echo", batch_size=1, show_progress=False))
        async with asyncio.timeout(5):
            await started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert len(closed) == 1
        assert not len(closed[0].cache)
        async_sdk.close.assert_not_called()

    @pytest.mark.parametrize("operation", ["responses", "task", "embeddings"])
    @pytest.mark.asyncio
    async def test_matches_dataframe_and_lazyframe_results(self, async_sdk, operation):
        frame = pl.DataFrame({"text": ["b", None, "a", "b"]})

        for lazy in (False, True):
            source = frame.lazy() if lazy else frame
            method = getattr(source.aio, f"collect_{operation}" if lazy else operation)
            if operation == "embeddings":
                expected = await method("text", output="out", batch_size=1, max_concurrency=1, show_progress=False)
                expected = expected.get_column("out")
            elif operation == "task":
                expected = await method(
                    "text",
                    PreparedTask("echo", str),
                    output="out",
                    batch_size=1,
                    max_concurrency=1,
                    show_progress=False,
                )
                expected = expected.get_column("out")
            else:
                expected = await method(
                    "text", "echo", output="out", batch_size=1, max_concurrency=1, show_progress=False
                )
                expected = expected.get_column("out")

            series = frame.get_column("text")
            if operation == "embeddings":
                actual = await series.aio.embeddings(batch_size=1, max_concurrency=1, show_progress=False)
            elif operation == "task":
                actual = await series.aio.task(
                    PreparedTask("echo", str), batch_size=1, max_concurrency=1, show_progress=False
                )
            else:
                actual = await series.aio.responses("echo", batch_size=1, max_concurrency=1, show_progress=False)

            assert actual.name == "text"
            assert actual.dtype == expected.dtype
            assert actual.to_list() == expected.to_list()


class TestExprSync:
    @pytest.mark.parametrize("operation", ["responses", "task", "embeddings"])
    def test_expr_matches_series_and_frame_results(self, sdk, operation):
        frame = pl.DataFrame({"text": ["b", None, "a", "b"], "n": [1, 2, 3, 4]})
        expr = {
            "responses": lambda: pl.col("text").ai.responses("echo", batch_size=1, show_progress=False),
            "task": lambda: pl.col("text").ai.task(PreparedTask("echo", str), batch_size=1, show_progress=False),
            "embeddings": lambda: pl.col("text").ai.embeddings(batch_size=1, show_progress=False),
        }[operation]()

        result = frame.select(expr)
        with_columns = frame.with_columns(expr.alias("out"))
        expected = frame.get_column("text")
        expected = {
            "responses": lambda: expected.ai.responses("echo", batch_size=1, show_progress=False),
            "task": lambda: expected.ai.task(PreparedTask("echo", str), batch_size=1, show_progress=False),
            "embeddings": lambda: expected.ai.embeddings(batch_size=1, show_progress=False),
        }[operation]()

        assert result.columns == ["text"]
        assert result.get_column("text").name == "text"
        assert result.get_column("text").dtype == expected.dtype
        assert result.get_column("text").to_list() == expected.to_list()
        assert with_columns.columns == ["text", "n", "out"]
        assert with_columns.get_column("out").to_list() == expected.to_list()
        assert with_columns.get_column("text").to_list() == frame.get_column("text").to_list()
        sdk.close.assert_not_called()

    def test_expr_responses_and_task_with_structured_output(self, sdk):
        sdk.responses.parse.side_effect = _structured
        frame = pl.DataFrame({"review": ["I love this product!", "This is terrible", None]})
        dtype = pl.Struct({"sentiment": pl.String, "confidence": pl.Float64})
        expected = [
            {"sentiment": "positive", "confidence": 0.9},
            {"sentiment": "negative", "confidence": 0.9},
            None,
        ]

        responses = frame.select(
            pl.col("review").ai.responses("classify", response_format=_Sentiment, batch_size=1, show_progress=False)
        ).get_column("review")
        task = frame.select(
            pl.col("review")
            .ai.task(PreparedTask("classify", _Sentiment), batch_size=1, show_progress=False)
            .alias("sentiment")
        ).get_column("sentiment")

        for result, name in [(responses, "review"), (task, "sentiment")]:
            assert result.name == name
            assert result.dtype == dtype
            assert result.to_list() == expected
        assert _sent(sdk, "responses") == [
            ["I love this product!"],
            ["This is terrible"],
            ["I love this product!"],
            ["This is terrible"],
        ]

    def test_expr_sdk_options_and_batching(self, sdk):
        frame = pl.DataFrame({"text": ["apple", "banana", "cherry"]})
        result = frame.select(
            pl.col("text").ai.responses("echo", batch_size=1, show_progress=False, reasoning={"effort": "none"})
        )
        assert result.get_column("text").to_list() == ["APPLE", "BANANA", "CHERRY"]
        assert sdk.responses.parse.call_args.kwargs["reasoning"] == {"effort": "none"}
        assert sdk.responses.parse.call_args.kwargs["model"] == "fake-responses-deployment"
        assert _sent(sdk, "responses") == [["apple"], ["banana"], ["cherry"]]

        sdk.embeddings.create.reset_mock()
        embedded = frame.select(
            pl.col("text").ai.embeddings(batch_size=0, show_progress=False, dimensions=2)
        ).get_column("text")
        assert embedded.dtype == pl.List(pl.Float32)
        assert embedded.to_list() == [[97.0, 5.0], [98.0, 6.0], [99.0, 6.0]]
        assert sdk.embeddings.create.call_args.kwargs["dimensions"] == 2
        assert sdk.embeddings.create.call_args.kwargs["model"] == "fake-embeddings-deployment"
        assert _sent(sdk, "embeddings") == [["apple", "banana", "cherry"]]

    def test_expr_empty_and_all_null_without_client(self, monkeypatch):
        def unexpected(kind):
            pytest.fail(f"Resolved a provider dependency for {kind}")

        monkeypatch.setattr(CONTAINER, "resolve", unexpected)
        empty = pl.DataFrame({"text": pl.Series([], dtype=pl.String)})
        nulls = pl.DataFrame({"text": [None, None]})
        for frame in (empty, nulls):
            for result, dtype in [
                (frame.select(pl.col("text").ai.responses("echo")), pl.String),
                (
                    frame.select(pl.col("text").ai.responses("echo", response_format=_Sentiment)),
                    pl.Struct({"sentiment": pl.String, "confidence": pl.Float64}),
                ),
                (frame.select(pl.col("text").ai.task(PreparedTask("echo", str))), pl.String),
                (frame.select(pl.col("text").ai.embeddings()), pl.List(pl.Float32)),
            ]:
                assert result.columns == ["text"]
                assert result.get_column("text").dtype == dtype
                assert len(result) == len(frame)

    def test_expr_no_parsed_response_becomes_null(self, sdk):
        sdk.responses.parse.side_effect = lambda **kwargs: SimpleNamespace(output_parsed=None)
        frame = pl.DataFrame({"text": ["a", "b"]})
        result = frame.select(pl.col("text").ai.responses("echo", batch_size=1, show_progress=False))
        assert result.get_column("text").to_list() == [None, None]
        assert result.get_column("text").dtype == pl.String

    def test_expr_chunked_evaluation_scopes_cache_per_chunk(self, sdk, monkeypatch):
        original = pl.Expr.map_batches

        def chunked_map_batches(expr, function, return_dtype=None, **kwargs):
            def split(series):
                return pl.concat([function(part) for part in (series.slice(0, 2), series.slice(2))], rechunk=True)

            return original(expr, split, return_dtype=return_dtype, **kwargs)

        monkeypatch.setattr(pl.Expr, "map_batches", chunked_map_batches)
        frame = pl.DataFrame({"text": ["b", None, "a", "b"]})
        result = frame.select(pl.col("text").ai.responses("echo", batch_size=1, show_progress=False))

        assert result.get_column("text").to_list() == ["B", None, "A", "B"]
        assert _sent(sdk, "responses") == [["b"], ["a"], ["b"]]

    def test_expr_embedding_failure_releases_cache(self, sdk, monkeypatch):
        close = BatchCache.close
        released = []

        def track_close(cache):
            released.append(len(cache.cache))
            close(cache)
            assert not len(cache.cache)

        monkeypatch.setattr(BatchCache, "close", track_close)
        frame = pl.DataFrame({"text": ["ok", None, "", "ok"]})
        with pytest.raises(ValueError, match="empty|exceeds"):
            frame.select(pl.col("text").ai.embeddings(batch_size=1, show_progress=False))
        assert _sent(sdk, "embeddings") == [["ok"]]
        assert released == [1]
        sdk.close.assert_not_called()

    def test_expr_bad_core_result_count_raises(self, sdk, monkeypatch):
        monkeypatch.setattr(BatchResponses, "parse", lambda self, texts: ["A"])
        frame = pl.DataFrame({"text": ["a", "b"]})
        with pytest.raises(ValueError, match=r"per non-null input \(2\)"):
            frame.select(pl.col("text").ai.responses("echo", show_progress=False))
        monkeypatch.setattr(BatchEmbeddings, "create", lambda self, texts: [])
        with pytest.raises(ValueError, match=r"per non-null input \(2\)"):
            frame.select(pl.col("text").ai.embeddings(show_progress=False))

    @pytest.mark.parametrize(
        "make_expr,expected_error,match",
        [
            (lambda: pl.col("text").ai.responses(1), TypeError, "instructions"),
            (lambda: pl.col("text").ai.responses("echo", batch_size="1"), TypeError, "batch_size"),
            (lambda: pl.col("text").ai.responses("echo", show_progress=1), TypeError, "show_progress"),
            (
                lambda: pl.col("text").ai.responses("echo", max_validation_retries=-1),
                ValueError,
                "max_validation_retries",
            ),
            (lambda: pl.col("text").ai.responses("echo", response_format=int), TypeError, "response format"),
            (lambda: pl.col("text").ai.responses("echo", retry_policy="retry"), TypeError, "retry_policy"),
            (lambda: pl.col("text").ai.responses("echo", multimodal=True), TypeError, "multimodal"),
            (
                lambda: pl.col("text").ai.responses("echo", extra_body={"input": "override"}),
                ValueError,
                "protected request field",
            ),
            (lambda: pl.col("text").ai.responses("echo", column="other"), TypeError, "column or output"),
            (lambda: pl.col("text").ai.responses("echo", output="out"), TypeError, "column or output"),
            (lambda: pl.col("text").ai.task("not a task"), TypeError, "PreparedTask"),
            (lambda: pl.col("text").ai.embeddings(batch_size=1.5), TypeError, "batch_size"),
            (lambda: pl.col("text").ai.embeddings(limits="bad"), TypeError, "limits"),
            (
                lambda: pl.col("text").ai.embeddings(extra_body={"model": "override"}),
                ValueError,
                "protected request field",
            ),
        ],
    )
    def test_expr_preflight_rejects_bad_arguments_before_evaluation(self, sdk, make_expr, expected_error, match):
        with pytest.raises(expected_error, match=match):
            make_expr()
        sdk.responses.parse.assert_not_called()
        sdk.embeddings.create.assert_not_called()

    @pytest.mark.parametrize("operation", ["responses", "task", "embeddings"])
    def test_expr_rejects_bad_input_dtype(self, sdk, operation):
        frame = pl.DataFrame({"numbers": [1, 2, 3]})
        method = {
            "responses": lambda: pl.col("numbers").ai.responses("echo", show_progress=False),
            "task": lambda: pl.col("numbers").ai.task(PreparedTask("echo", str), show_progress=False),
            "embeddings": lambda: pl.col("numbers").ai.embeddings(show_progress=False),
        }[operation]
        with pytest.raises(TypeError, match="String or Null dtype"):
            frame.select(method())
        sdk.responses.parse.assert_not_called()
        sdk.embeddings.create.assert_not_called()


@pytest.mark.parametrize("strict", [False, True], ids=["warn", "error"])
def test_expr_namespace_conflict_keeps_frame_namespaces(strict):
    observed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""\
                import json
                import sys
                import warnings
                import polars as pl
                import openaivec

                class Other:
                    def __init__(self, obj):
                        pass

                pl.api.register_expr_namespace("ai")(Other)
                warning = None
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("error" if sys.argv[1] == "strict" else "always", RuntimeWarning)
                    try:
                        from openaivec import polars_ext
                    except RuntimeWarning as exc:
                        assert ".ai on Expr" in str(exc)
                        warning = "warningAsError"
                    if captured:
                        (event,) = captured
                        assert event.category is RuntimeWarning and ".ai on Expr" in str(event.message)
                        warning = "namespaceTaken"
                print(json.dumps({
                    "expr": pl.Expr.ai is Other,
                    "ai": [hasattr(owner, "ai") for owner in (pl.DataFrame, pl.LazyFrame, pl.Series)],
                    "aio": [hasattr(owner, "aio") for owner in (pl.DataFrame, pl.LazyFrame, pl.Series)],
                    "warning": warning,
                }))
                """),
            "strict" if strict else "normal",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(observed.stdout)
    assert result["expr"] is True
    assert result["ai"] == [True, True, True]
    assert result["aio"] == ([False, False, False] if strict else [True, True, True])
    assert result["warning"] == ("warningAsError" if strict else "namespaceTaken")
