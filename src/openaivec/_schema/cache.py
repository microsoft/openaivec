import dataclasses
import json
import pickle
from _thread import LockType
from collections import deque
from collections.abc import Iterator
from copy import deepcopy
from hashlib import sha256
from threading import Lock
from typing import Any, TypeVar, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, TypeAdapter

from openaivec._schema.spec import ObjectSpec, _build_model, _InferredModel

__all__ = []

_INFERRED_RECORD_PREFIX = b"\0openaivec:inferred:"
_PARSE_SCOPE_PREFIX = "\0openaivec:parse:v1:"
_EXPLICIT_MODEL_TOKENS: WeakKeyDictionary[type[BaseModel], str] = WeakKeyDictionary()
_EXPLICIT_MODEL_LOCK = Lock()

T = TypeVar("T")


class _InferredRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: int
    object_spec: str
    schema_digest: str
    value: dict[str, Any]


def _digest(value: object) -> str:
    encoded = json.dumps(value, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


def _inferred_spec(model: type) -> str | None:
    if issubclass(model, _InferredModel):
        return model.__dict__.get("_object_spec_json")
    return None


def _pack_inferred(value: object) -> bytes | None:
    spec = _inferred_spec(type(value))
    if not isinstance(value, _InferredModel) or spec is None:
        return None
    dump = value.model_dump(mode="json", warnings=False)
    type(value).model_validate_json(json.dumps(dump), strict=True)
    encoded = json.dumps(
        {"version": 1, "object_spec": spec, "schema_digest": _digest(type(value).model_json_schema()), "value": dump},
        separators=(",", ":"),
    ).encode("ascii")
    return _INFERRED_RECORD_PREFIX + encoded


def _unpack_inferred(blob: bytes, models: dict[str, tuple[type[BaseModel], str]]) -> BaseModel:
    record = _InferredRecord.model_validate_json(blob[len(_INFERRED_RECORD_PREFIX) :])
    if record.version != 1:
        raise ValueError(f"Unsupported inferred cache record version: {record.version}")
    if record.object_spec not in models:
        model = _build_model(ObjectSpec.model_validate_json(record.object_spec))
        models[record.object_spec] = (model, _digest(model.model_json_schema()))
    model, schema = models[record.object_spec]
    if schema != record.schema_digest:
        raise ValueError("Inferred cache record does not match the reconstructed schema")
    return model.model_validate_json(json.dumps(record.value), strict=True)


def _explicit_model_token(model: type[BaseModel], *, persistent: bool) -> str | tuple[str, str]:
    if persistent:
        try:
            pickle.dumps(model)
        except (pickle.PicklingError, AttributeError) as error:
            raise TypeError(
                "Explicit response models must be picklable for DuckDB caching; "
                "use an importable model or a memory cache"
            ) from error
        return model.__module__, model.__qualname__

    # Validators are not necessarily represented in JSON Schema.
    with _EXPLICIT_MODEL_LOCK:
        if model not in _EXPLICIT_MODEL_TOKENS:
            _EXPLICIT_MODEL_TOKENS[model] = uuid4().hex
        return _EXPLICIT_MODEL_TOKENS[model]


def _parse_scope(
    model: type,
    instructions: str,
    model_name: str,
    *,
    multimodal: bool,
    persistent: bool,
) -> str:
    if isinstance(model, type) and issubclass(model, BaseModel):
        if _inferred_spec(model) is None:
            identity = ("explicit", _explicit_model_token(model, persistent=persistent))
        else:
            identity = ("inferred",)
    else:
        identity = ("type",)
    schema = TypeAdapter(model).json_schema()
    return _PARSE_SCOPE_PREFIX + _digest((identity, schema, instructions, model_name, multimodal)) + ":"


def _parse_models(value: object, seen: set[int]) -> Iterator[tuple[BaseModel, dict[str, Any]]]:
    if id(value) in seen:
        return
    seen.add(id(value))
    # A dataclass can also be a container with models outside its declared fields.
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _parse_models(getattr(value, field.name, None), seen)
    if isinstance(value, BaseModel):
        fields = {name: value.__dict__[name] for name in type(value).model_fields if name in value.__dict__}
        for item in fields.values():
            yield from _parse_models(item, seen)
        yield from _parse_models(getattr(value, "__pydantic_extra__", None), seen)
        yield from _parse_models(getattr(value, "__pydantic_private__", None), seen)
        yield value, fields
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _parse_models(key, seen)
            yield from _parse_models(item, seen)
    elif isinstance(value, (list, tuple, set, frozenset, deque)):
        for item in value:
            yield from _parse_models(item, seen)


def _copy_parse_model(value: BaseModel) -> BaseModel:
    models: list[tuple[BaseModel, BaseModel]] = []
    for model, fields in _parse_models(value, set()):
        clone = object.__new__(type(model))
        BaseModel.__setstate__(
            clone,
            {
                "__dict__": fields,
                "__pydantic_extra__": getattr(model, "__pydantic_extra__", None),
                "__pydantic_fields_set__": model.model_fields_set.copy(),
                "__pydantic_private__": None,
            },
        )
        models.append((model, clone))
    # Register nested clones before deepcopy reaches their process-local private state.
    memo: dict[int, Any] = {id(model): clone for model, clone in models}
    for model, clone in models:
        object.__setattr__(clone, "__dict__", deepcopy(clone.__dict__, memo))
        object.__setattr__(clone, "__pydantic_extra__", deepcopy(getattr(model, "__pydantic_extra__", None), memo))
    # Replace private locks only after copying fields, so a lock in field data still fails.
    for model, _ in models:
        private = getattr(model, "__pydantic_private__", None)
        if not private:
            continue
        for name, attr in type(model).__private_attributes__.items():
            lock = private.get(name)
            if attr.default_factory is Lock and isinstance(lock, LockType) and id(lock) not in memo:
                if lock.locked():
                    raise TypeError(f"Cannot copy held private lock {type(model).__qualname__}.{name}")
                memo[id(lock)] = Lock()
    for model, clone in models:
        object.__setattr__(clone, "__pydantic_private__", deepcopy(getattr(model, "__pydantic_private__", None), memo))
    return models[-1][1]


def _copy_parse_value(value: T | None) -> T | None:
    if isinstance(value, BaseModel):
        return cast(T, _copy_parse_model(value))
    return value


def _restore_parse_types(model: type[T], values: list[T | None]) -> list[T | None]:
    if not isinstance(model, type) or _inferred_spec(model) is None:
        return [_copy_parse_value(value) for value in values]
    adapter: TypeAdapter[T] = TypeAdapter(model)
    schema = adapter.json_schema()
    converted: dict[int, T] = {}
    checked: set[type] = set()
    result: list[T | None] = []
    for value in values:
        if value is None:
            result.append(None)
            continue
        if type(value) is model:
            result.append(_copy_parse_value(value))
            continue
        if not isinstance(value, _InferredModel):
            raise ValueError("Cached value does not belong to the resolved inferred schema")
        if type(value) not in checked:
            if type(value).model_json_schema() != schema:
                raise ValueError("Cached value does not belong to the resolved inferred schema")
            checked.add(type(value))
        key = id(value)
        if key not in converted:
            restored = adapter.validate_json(json.dumps(value.model_dump(mode="json")), strict=True)
            converted[key] = restored
            result.append(restored)
        else:
            result.append(_copy_parse_value(converted[key]))
    return result
