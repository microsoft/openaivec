import asyncio
import json
import threading
from dataclasses import dataclass
from threading import Event
from types import SimpleNamespace

import pandas as pd
import pytest
from openai import AsyncOpenAI, OpenAI
from pydantic import (
    AliasPath,
    BaseModel,
    Field,
    PrivateAttr,
    RootModel,
    create_model,
    field_serializer,
    field_validator,
)

from openaivec import pandas_ext
from openaivec._cache import AsyncBatchCache, BatchCache, DuckDBCacheBackend
from openaivec._model import ResponsesModelName
from openaivec._provider import CONTAINER
from openaivec._schema import SchemaInferenceOutput
from openaivec._schema.spec import FieldSpec, ObjectSpec


def _schema(field, prompt):
    return SchemaInferenceOutput(
        instructions="infer",
        examples_summary="text",
        examples_instructions_alignment="extract",
        object_spec=ObjectSpec(name="Review", fields=[FieldSpec(name=field, type="string", description="Text")]),
        inference_prompt=prompt,
    )


def _install_parse(monkeypatch, provider, schemas):
    def infer(self, instructions, **kwargs):
        return schemas[instructions]

    async def infer_async(self, instructions, **kwargs):
        return infer(self, instructions, **kwargs)

    async def parse_async(**kwargs):
        return await asyncio.to_thread(provider, **kwargs)

    configured = {
        OpenAI: SimpleNamespace(responses=SimpleNamespace(parse=provider)),
        AsyncOpenAI: SimpleNamespace(responses=SimpleNamespace(parse=parse_async)),
        ResponsesModelName: ResponsesModelName("gpt-4.1-mini"),
    }
    monkeypatch.setattr(pandas_ext.OpenAIVecSeriesAccessor, "infer_schema", infer)
    monkeypatch.setattr(pandas_ext.AsyncOpenAIVecSeriesAccessor, "infer_schema", infer_async)
    monkeypatch.setattr(CONTAINER, "resolve", configured.__getitem__)


def _reply(text_format, rows, prefix):
    if [row["body"] for row in rows] == ["none"]:
        return SimpleNamespace(output_parsed=None)
    body_type = text_format.model_fields["assistant_messages"].annotation.__args__[0].model_fields["body"].annotation
    field = next(iter(body_type.model_fields))
    return SimpleNamespace(
        output_parsed=text_format.model_validate(
            {"assistant_messages": [{"id": row["id"], "body": {field: prefix + row["body"]}} for row in reversed(rows)]}
        )
    )


async def _parse(asynchronous, series, instructions, cache, model=None):
    if asynchronous:
        return await series.aio.parse_with_cache(instructions, cache, response_format=model)
    return await asyncio.to_thread(series.ai.parse_with_cache, instructions, cache, response_format=model)


async def _run_parse_trace(monkeypatch, steps, asynchronous, inferred):
    work = []
    schemas = {}
    models = {}
    for step in steps:
        field, prompt = step["scope"]["schema"], step["scope"]["instructions"]
        schemas[field, prompt] = _schema(field, prompt)
        if field not in models:
            models[field] = create_model("Review", **{field: (str, ...)})

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        work.extend(row["body"] for row in rows)
        return _reply(kwargs["text_format"], rows, next(p for p in prompts if f">{p}<" in kwargs["instructions"]) + ":")

    prompts = {step["scope"]["instructions"] for step in steps}
    by_name = {f"{field}-{prompt}": value for (field, prompt), value in schemas.items()}
    _install_parse(monkeypatch, provider, by_name)
    cache = AsyncBatchCache(batch_size=1, max_concurrency=1) if asynchronous else BatchCache(batch_size=1)
    for step in steps:
        field, prompt = step["scope"]["schema"], step["scope"]["instructions"]
        series = pd.Series(step["inputs"], index=[4, 4, 7, 4][: len(step["inputs"])], name="reviews")
        instructions = f"{field}-{prompt}" if inferred else prompt
        work.clear()
        result = await _parse(asynchronous, series, instructions, cache, None if inferred else models[field])
        assert work == step["work"]
        assert result.index.equals(series.index) and result.name == series.name
        expected = [{field: value} if value is not None else None for value in step["results"]]
        assert [x.model_dump() if x is not None else None for x in result] == expected
        used_types = {type(x) for x in result if x is not None}
        assert len(used_types) == 1
        if not inferred:
            assert used_types == {models[field]}
        for position, row in enumerate(result):
            if row is not None:
                setattr(row, field, "edited")
                expected[position] = {field: "edited"}
                assert [x.model_dump() if x is not None else None for x in result] == expected
                break


async def test_parse_cache_against_lean(monkeypatch, contract_cases):
    for case in contract_cases["PARSE"]:
        for asynchronous in (False, True):
            for inferred in (False, True):
                await _run_parse_trace(monkeypatch, case["steps"], asynchronous, inferred)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("inferred", [False, True])
def test_parse_cache_dedup_and_isolation(monkeypatch, asynchronous, inferred):
    async def trace():
        await _run_parse_trace(
            monkeypatch,
            [
                dict(
                    scope=dict(schema="summary", instructions="a"),
                    inputs=["b", "none", "b"],
                    work=["b", "none"],
                    results=["a:b", None, "a:b"],
                ),
                dict(
                    scope=dict(schema="summary", instructions="a"),
                    inputs=["b", "none", "a"],
                    work=["a"],
                    results=["a:b", None, "a:a"],
                ),
                dict(
                    scope=dict(schema="summary", instructions="b"),
                    inputs=["none", "b"],
                    work=["none", "b"],
                    results=[None, "b:b"],
                ),
                dict(
                    scope=dict(schema="abstract", instructions="b"),
                    inputs=["b", "none"],
                    work=["b", "none"],
                    results=["b:b", None],
                ),
            ],
            asynchronous,
            inferred,
        )

    asyncio.run(trace())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("changed", ["schema", "instructions"])
async def test_parse_scope_does_not_wait_on_a_different_inflight_scope(monkeypatch, asynchronous, inferred, changed):
    entered, finish = Event(), Event()
    second_field = "abstract" if changed == "schema" else "summary"
    second_prompt = "first prompt" if changed == "schema" else "later prompt"
    schemas = {"first": _schema("summary", "first prompt"), "second": _schema(second_field, second_prompt)}

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        schema = json.dumps(kwargs["text_format"].model_json_schema())
        first = '"summary"' in schema if changed == "schema" else "first prompt" in kwargs["instructions"]
        if first:
            entered.set()
            assert finish.wait(10)
        return _reply(kwargs["text_format"], rows, "old-" if first else "new-")

    _install_parse(monkeypatch, provider, schemas)
    cache = AsyncBatchCache(batch_size=0, max_concurrency=2) if asynchronous else BatchCache(batch_size=0)
    series = pd.Series(["overlap", "overlap"], index=[7, 7])
    model_a = model_b = None
    if not inferred:
        model_a = create_model("Review", summary=(str, ...))
        model_b = create_model("Review", abstract=(str, ...)) if changed == "schema" else model_a
    first = asyncio.create_task(_parse(asynchronous, series, "first" if inferred else "first prompt", cache, model_a))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        second = await asyncio.wait_for(
            _parse(asynchronous, series, "second" if inferred else second_prompt, cache, model_b), timeout=5
        )
    finally:
        finish.set()
        earlier = await first
    assert [item.model_dump() for item in earlier] == [{"summary": "old-overlap"}] * 2
    assert [item.model_dump() for item in second] == [{second_field: "new-overlap"}] * 2
    assert earlier.index.equals(second.index) and earlier.index.equals(series.index)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_inferred_parse_reuses_persistent_entries(monkeypatch, tmp_path, asynchronous):
    schemas = {"first": _schema("summary", "same prompt"), "second": _schema("abstract", "same prompt")}
    paid = []

    def provider(**kwargs):
        paid.append(1)
        return _reply(kwargs["text_format"], json.loads(kwargs["input"])["user_messages"], "")

    _install_parse(monkeypatch, provider, schemas)
    database = str(tmp_path / "parse.duckdb")
    series = pd.Series(["b", "b"], index=[5, 5])
    for _ in range(2):
        backend = DuckDBCacheBackend.of(database)
        try:
            cache = (
                AsyncBatchCache(batch_size=0, cache=backend)
                if asynchronous
                else BatchCache(batch_size=0, cache=backend)
            )
            for key, field in (("first", "summary"), ("second", "abstract")):
                result = await _parse(asynchronous, series, key, cache)
                assert [item.model_dump() for item in result] == [{field: "b"}] * 2
                assert type(result.iloc[0]) is type(result.iloc[1])
            assert len(backend) == 2
        finally:
            backend.close()
    assert len(paid) == 2


def test_nonimportable_explicit_duckdb_format_fails_before_extraction(monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("A non-persistable explicit response format reached the provider")

    _install_parse(monkeypatch, unexpected, {})
    backend = DuckDBCacheBackend.of()
    try:
        with pytest.raises(TypeError, match="picklable"):
            pd.Series(["input"]).ai.parse_with_cache(
                "extract", BatchCache(cache=backend), response_format=create_model("Local", value=(str, ...))
            )
    finally:
        backend.close()


class _NestedDetail(BaseModel):
    note: str
    items: list[str]


class _IsolatedReview(BaseModel):
    summary: str
    tags: list[str]
    detail: _NestedDetail
    _scratch: list[str] = PrivateAttr(default_factory=list)
    _items: list[str] = PrivateAttr()

    def model_post_init(self, context: object) -> None:
        self._scratch.append(self.summary)
        self._items = self.detail.items

    @property
    def scratch(self) -> list[str]:
        return self._scratch


def _nested_schema(prompt: str) -> SchemaInferenceOutput:
    return SchemaInferenceOutput(
        instructions="infer",
        examples_summary="text",
        examples_instructions_alignment="extract",
        object_spec=ObjectSpec(
            name="IsolatedReview",
            fields=[
                FieldSpec(name="summary", type="string", description="Summary"),
                FieldSpec(name="tags", type="string_array", description="Tags"),
                FieldSpec(
                    name="detail",
                    type="object",
                    description="Details",
                    object_spec=ObjectSpec(
                        name="NestedDetail",
                        fields=[
                            FieldSpec(name="note", type="string", description="Note"),
                            FieldSpec(name="items", type="string_array", description="Items"),
                        ],
                    ),
                ),
            ],
        ),
        inference_prompt=prompt,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("backend_kind", ["memory", "duckdb"])
async def test_parse_cache_isolates_mutable_models(monkeypatch, tmp_path, asynchronous, inferred, backend_kind):
    expected = {"summary": "OK", "tags": ["t1"], "detail": {"note": "n1", "items": ["i1"]}}
    calls: list[list[str]] = []

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        calls.append([row["body"] for row in rows])
        if [row["body"] for row in rows] == ["none"]:
            return SimpleNamespace(output_parsed=None)
        return SimpleNamespace(
            output_parsed=kwargs["text_format"].model_validate(
                {"assistant_messages": [{"id": row["id"], "body": expected} for row in rows]}
            )
        )

    _install_parse(monkeypatch, provider, {"nested": _nested_schema("Summarize")})
    backend = DuckDBCacheBackend.of(str(tmp_path / "isolate.duckdb")) if backend_kind == "duckdb" else None
    try:
        cache_kwargs = {"batch_size": 0, **({"cache": backend} if backend is not None else {})}
        cache = AsyncBatchCache(**cache_kwargs) if asynchronous else BatchCache(**cache_kwargs)
        model = None if inferred else _IsolatedReview
        instructions = "nested" if inferred else "Summarize"

        empty = await _parse(asynchronous, pd.Series(["none"]), instructions, cache, model)
        assert empty.iloc[0] is None
        first = await _parse(asynchronous, pd.Series(["x", "none", "x"], index=[1, 2, 3]), instructions, cache, model)
        assert calls == [["none"], ["x"]]
        assert first.iloc[1] is None
        assert first.iloc[0] is not first.iloc[2]
        assert first.iloc[0].tags is not first.iloc[2].tags
        assert first.iloc[0].detail is not first.iloc[2].detail
        assert first.iloc[0].detail.items is not first.iloc[2].detail.items
        assert type(first.iloc[0]) is type(first.iloc[2])
        if not inferred:
            assert type(first.iloc[0]) is _IsolatedReview

        first.iloc[0].summary = "edited"
        first.iloc[0].tags.append("changed")
        first.iloc[0].detail.note = "edited-note"
        first.iloc[0].detail.items.append("changed-item")
        assert first.iloc[2].model_dump() == expected
        if not inferred:
            first.iloc[0].scratch.append("changed")

        mixed = await _parse(asynchronous, pd.Series(["x", "y", "x"]), instructions, cache, model)
        assert calls == [["none"], ["x"], ["y"]]
        assert [row.model_dump() for row in mixed] == [expected, expected, expected]
        assert mixed.iloc[0] is not mixed.iloc[2]
        assert mixed.iloc[0].detail is not mixed.iloc[2].detail
        mixed.iloc[0].summary = "edited-again"
        mixed.iloc[0].detail.items.append("changed-again")
        assert mixed.iloc[2].model_dump() == expected

        hit = await _parse(asynchronous, pd.Series(["x", "x"]), instructions, cache, model)
        assert calls == [["none"], ["x"], ["y"]]
        assert [row.model_dump() for row in hit] == [expected, expected]
        assert hit.iloc[0] is not hit.iloc[1]
        assert hit.iloc[0].detail is not hit.iloc[1].detail
        if not inferred:
            assert [row.scratch for row in (first.iloc[0], first.iloc[2], hit.iloc[0])] == [
                ["OK", "changed"],
                ["OK"],
                ["OK"],
            ]
            assert all(row._items is row.detail.items for row in (first.iloc[0], first.iloc[2], hit.iloc[0]))
    finally:
        if backend is not None:
            backend.close()


class _LockedDetail(BaseModel):
    note: str
    items: list[str]
    _guard: threading.Lock = PrivateAttr(default_factory=threading.Lock)


class _LockedItem(BaseModel):
    text: str
    tags: list[str]
    detail: _LockedDetail
    _guard: threading.Lock = PrivateAttr(default_factory=threading.Lock)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_parse_cache_isolates_models_with_unpicklable_private_attrs(monkeypatch, asynchronous):
    expected = {"text": "OK", "tags": ["t1"], "detail": {"note": "n1", "items": ["i1"]}}
    calls: list[list[str]] = []

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        calls.append([row["body"] for row in rows])
        body = [{"id": row["id"], "body": expected} for row in rows]
        return SimpleNamespace(output_parsed=kwargs["text_format"].model_validate({"assistant_messages": body}))

    _install_parse(monkeypatch, provider, {})
    cache = AsyncBatchCache(batch_size=0) if asynchronous else BatchCache(batch_size=0)
    first = await _parse(asynchronous, pd.Series(["x", "x"]), "Summarize", cache, _LockedItem)
    assert calls == [["x"]] and [r.model_dump() for r in first] == [expected, expected]
    assert first.iloc[0] is not first.iloc[1] and first.iloc[0]._guard is not first.iloc[1]._guard
    assert (
        first.iloc[0].detail is not first.iloc[1].detail
        and first.iloc[0].detail._guard is not first.iloc[1].detail._guard
    )
    first.iloc[0].text = "edited"
    first.iloc[0].tags.append("changed")
    first.iloc[0].detail.items.append("changed-item")
    assert first.iloc[1].model_dump() == expected
    hit = await _parse(asynchronous, pd.Series(["x"]), "Summarize", cache, _LockedItem)
    assert calls == [["x"]] and hit.iloc[0].model_dump() == expected
    assert hit.iloc[0] is not first.iloc[1] and hit.iloc[0]._guard is not first.iloc[1]._guard
    assert (
        hit.iloc[0].detail is not first.iloc[1].detail and hit.iloc[0].detail._guard is not first.iloc[1].detail._guard
    )


class _RoundTripEdgeModel(BaseModel):
    label: str = Field(validation_alias="in_label", serialization_alias="out_label")
    count: int = Field(validation_alias="optional")
    nested: str = Field(validation_alias=AliasPath("meta", "nested"))
    optional: str = Field(default="default", validation_alias="opt")
    _guard: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @field_serializer("count")
    def _ser_count(self, value: int) -> str:
        return f"${value}"

    @field_validator("label")
    @classmethod
    def _bump_label(cls, value: str) -> str:
        return f"{value}!"


class _LockedRoot(RootModel[list[_LockedDetail]]):
    _guard: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _private_detail: _LockedDetail = PrivateAttr()


def test_copy_parse_value_preserves_aliases_serializers_validators_fields_set_and_root():
    from openaivec._schema.cache import _copy_parse_value

    item = _RoundTripEdgeModel.model_validate({"in_label": "ok", "optional": 5, "meta": {"nested": "v"}})
    copied = _copy_parse_value(item)
    assert copied is not item and copied._guard is not item._guard
    assert (copied.label, copied.count, copied.nested, copied.optional) == ("ok!", 5, "v", "default")
    assert copied.model_fields_set == item.model_fields_set == {"label", "count", "nested"}

    root = _LockedRoot([_LockedDetail(note="n", items=["a"])])
    root._private_detail = _LockedDetail(note="private", items=["b"])
    root._private_detail.items = root.root[0].items
    root_copy = _copy_parse_value(root)
    assert root_copy is not root and root_copy._guard is not root._guard
    assert root_copy.root[0] is not root.root[0] and root_copy.root[0]._guard is not root.root[0]._guard
    assert root_copy._private_detail._guard is not root._private_detail._guard
    assert root_copy._private_detail.items is root_copy.root[0].items
    root_copy.root[0].items.append("b")
    assert root.root[0].items == ["a"]


@pytest.mark.parametrize("location", ["field", "private", "held"])
def test_copy_parse_value_does_not_discard_uncopyable_state(location):
    from openaivec._schema.cache import _copy_parse_value

    class Item(BaseModel):
        state: object = None
        _guard: threading.Lock = PrivateAttr(default_factory=threading.Lock)
        _notes: dict[str, object] = PrivateAttr(default_factory=dict)

    guard = threading.Lock()
    item = Item(state=guard if location == "field" else None)
    if location == "field":
        item._guard = guard
    if location == "private":
        item._notes = {"items": ["retain"], "lock": guard}
    if location == "held":
        with item._guard, pytest.raises(TypeError, match="held private lock"):
            _copy_parse_value(item)
    else:
        with pytest.raises(TypeError, match="cannot pickle"):
            _copy_parse_value(item)


class _ValidatedDetail(_LockedDetail):
    _notes: list[str] = PrivateAttr(default=["fresh"])
    _links: dict[str, object] = PrivateAttr()

    @field_validator("note")
    @classmethod
    def mark_validated(cls, value: str) -> str:
        return value + "!"

    def model_post_init(self, context: object) -> None:
        self.items.append("initialized")
        self._notes.append(self.note)
        self._links = {"items": self.items, "guard": self._guard}

    @property
    def notes(self) -> list[str]:
        return self._notes


class _ValidatedItem(BaseModel):
    details: list[_ValidatedDetail] = Field(alias="payload")
    optional: str = "default"


class _ExcludedItem(_ValidatedItem):
    required: str = Field(exclude=True)


@pytest.mark.parametrize("slots", [False, True])
def test_restore_parse_types_isolates_models_inside_dataclasses(slots):
    from openaivec._schema.cache import _restore_parse_types

    @dataclass(slots=slots)
    class Payload:
        detail: _ValidatedDetail
        alias: _ValidatedDetail

        def __post_init__(self):
            self.detail.items.append("wrapped")

    class Item(BaseModel):
        payload: Payload

    detail = _ValidatedDetail(note="n", items=["a"])
    item = Item(payload=Payload(detail, detail))
    first, second = _restore_parse_types(Item, [item, item])
    for result in (first, second):
        copied = result.payload.detail
        assert copied is result.payload.alias
        assert copied.note == "n!" and copied.items == ["a", "initialized", "wrapped"]
        assert copied._links["items"] is copied.items
        assert copied._links["guard"] is copied._guard
    assert len({id(row.payload.detail._guard) for row in (first, second, item)}) == 3
    first.payload.detail.items.append("changed")
    assert second.payload.detail.items == detail.items == ["a", "initialized", "wrapped"]

    with detail._guard, pytest.raises(TypeError, match="held private lock"):
        _restore_parse_types(Item, [item])


def test_copy_parse_value_traverses_both_dataclass_fields_and_list_items():
    from openaivec._schema.cache import _copy_parse_value

    @dataclass(slots=True)
    class Payload(list[_LockedDetail]):
        detail: _LockedDetail

    class Item(BaseModel):
        payload: Payload

    item = Item.model_validate_json('{"payload":{"detail":{"note":"field","items":[]}}}')
    item.payload.append(_LockedDetail(note="element", items=[]))
    copied = _copy_parse_value(item)
    assert copied.payload.detail._guard is not item.payload.detail._guard
    assert copied.payload[0]._guard is not item.payload[0]._guard


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("excluded", [False, True])
async def test_parse_cache_preserves_validated_fields_and_private_state(monkeypatch, asynchronous, excluded):
    model = _ExcludedItem if excluded else _ValidatedItem
    payload = {"payload": [{"note": "n1", "items": ["i1"]}]}
    if excluded:
        payload["required"] = "excluded from serialization"
    calls = []

    def provider(**kwargs):
        rows = json.loads(kwargs["input"])["user_messages"]
        calls.append([row["body"] for row in rows])
        body = [{"id": row["id"], "body": payload} for row in rows]
        return SimpleNamespace(output_parsed=kwargs["text_format"].model_validate({"assistant_messages": body}))

    _install_parse(monkeypatch, provider, {})
    cache = AsyncBatchCache(batch_size=0) if asynchronous else BatchCache(batch_size=0)
    first = await _parse(asynchronous, pd.Series(["x", "x"]), "Summarize", cache, model)
    first.iloc[0].details[0].items.append("changed")
    first.iloc[0].details[0]._notes.append("changed")
    hit = await _parse(asynchronous, pd.Series(["x"]), "Summarize", cache, model)

    assert calls == [["x"]]
    assert [row.details[0].notes for row in (first.iloc[0], first.iloc[1], hit.iloc[0])] == [
        ["fresh", "n1!", "changed"],
        ["fresh", "n1!"],
        ["fresh", "n1!"],
    ]
    fields_set = {"details", "required"} if excluded else {"details"}
    for row in (first.iloc[1], hit.iloc[0]):
        assert type(row) is model
        detail = row.details[0]
        assert type(detail) is _ValidatedDetail
        assert detail.note == "n1!"
        assert detail.items == ["i1", "initialized"]
        assert detail._links["items"] is detail.items
        assert detail._links["guard"] is detail._guard
        assert detail._guard is not first.iloc[0].details[0]._guard
        assert row.model_fields_set == fields_set
        assert row.optional == "default"
        if excluded:
            assert row.required == payload["required"]
