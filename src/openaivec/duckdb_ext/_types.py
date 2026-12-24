"""DuckDB type mapping and Pydantic DDL helpers."""

from __future__ import annotations

import types
import typing
from collections.abc import Sequence
from datetime import date, datetime, time
from decimal import Context, Decimal, Inexact, InvalidOperation
from enum import Enum
from typing import Annotated, Any
from uuid import UUID

import duckdb
import pyarrow as pa
from duckdb.sqltypes import DuckDBPyType
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from openaivec.duckdb_ext._identifiers import _quote_identifier, _quote_table_name

__all__ = ["pydantic_to_duckdb_ddl"]


def _pydantic_to_struct_type(model: type[BaseModel]) -> DuckDBPyType:
    """Convert a Pydantic model to a DuckDB STRUCT type for UDF return values."""
    fields: dict[str, str] = {}
    for field_name, field_info in model.model_fields.items():
        fields[field_name] = _field_type(field_info)
    return duckdb.struct_type(fields)


_PRIMITIVE_TYPE_MAP: dict[type, str] = {
    str: "VARCHAR",
    int: "BIGINT",
    float: "DOUBLE",
    bool: "BOOLEAN",
    bytes: "BLOB",
    datetime: "TIMESTAMP",
    date: "DATE",
    time: "TIME",
    UUID: "UUID",
}


def _field_type(field: FieldInfo) -> str:
    return _python_type_to_duckdb(field.annotation, field.metadata) if field.annotation else "VARCHAR"


def _decimal_type(metadata: Sequence[Any]) -> str:
    max_digits = decimal_places = None
    for constraint in metadata:
        for item in constraint.metadata if isinstance(constraint, FieldInfo) else (constraint,):
            if (digits := getattr(item, "max_digits", None)) is not None:
                max_digits = digits
            if (places := getattr(item, "decimal_places", None)) is not None:
                decimal_places = places
    precision = max_digits if max_digits is not None and decimal_places is not None else 38
    scale = decimal_places if decimal_places is not None else 18
    if not 1 <= precision <= 38 or not 0 <= scale <= precision:
        raise ValueError(f"Unsupported DuckDB decimal precision/scale: DECIMAL({precision},{scale})")
    return f"DECIMAL({precision},{scale})"


def _python_type_to_duckdb(py_type: Any, metadata: Sequence[Any] = ()) -> str:
    """Map a Python/Pydantic type to its DuckDB column type string."""
    origin = typing.get_origin(py_type)
    if origin is Annotated:
        inner, *constraints = typing.get_args(py_type)
        return _python_type_to_duckdb(inner, (*constraints, *metadata))

    if py_type is Decimal:
        return _decimal_type(metadata)
    if py_type in _PRIMITIVE_TYPE_MAP:
        return _PRIMITIVE_TYPE_MAP[py_type]

    if isinstance(py_type, type) and issubclass(py_type, Enum):
        if issubclass(py_type, int):
            return "INTEGER"
        if issubclass(py_type, float):
            return "DOUBLE"
        return "VARCHAR"

    if origin is list:
        args = typing.get_args(py_type)
        inner = args[0] if args else Any
        return f"{_python_type_to_duckdb(inner)}[]"

    if origin is dict or py_type is dict:
        return "JSON"

    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(py_type)
        non_none = [arg for arg in args if arg is not type(None)]
        if len(args) == 2 and len(non_none) == 1:
            return _python_type_to_duckdb(non_none[0], metadata)
        raise ValueError(f"Unsupported Union type: {py_type}")

    if isinstance(py_type, type) and issubclass(py_type, BaseModel):
        fields = [f"{_quote_identifier(name)} {_field_type(info)}" for name, info in py_type.model_fields.items()]
        return f"STRUCT({', '.join(fields)})"

    if origin is typing.Literal:
        return "VARCHAR"

    return "VARCHAR"


def _serialize_for_duckdb(value: Any, arrow_type: pa.DataType | None = None, path: str = "") -> Any:
    """Convert structured values without rounding or overflowing declared SQL numeric fields."""
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, dict):
        return {
            key: _serialize_for_duckdb(
                item,
                arrow_type.field(key).type
                if isinstance(arrow_type, pa.StructType) and arrow_type.get_field_index(key) != -1
                else None,
                f"{path}.{key}" if path else key,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        item_type = arrow_type.value_type if isinstance(arrow_type, (pa.ListType, pa.LargeListType)) else None
        return [_serialize_for_duckdb(v, item_type, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, int) and arrow_type is not None and pa.types.is_int64(arrow_type):
        if not -(2**63) <= value < 2**63:
            raise ValueError(f"Field {path} cannot be represented as BIGINT: integer out of range")
    if isinstance(value, Decimal) and isinstance(arrow_type, pa.Decimal128Type):
        precision, scale = arrow_type.precision, arrow_type.scale
        error = f"Field {path} cannot be represented exactly as DECIMAL({precision},{scale})"
        if not value.is_finite():
            raise ValueError(error)
        context = Context(prec=precision, Emin=-scale, Emax=precision, clamp=0, traps=[Inexact, InvalidOperation])
        try:
            # Validate the full coefficient before Arrow's fixed-width conversion.
            return value.quantize(Decimal((0, (1,), -scale)), context=context)
        except (Inexact, InvalidOperation) as exc:
            raise ValueError(error) from exc
    return value


def pydantic_to_duckdb_ddl(model: type[BaseModel], table_name: str) -> str:
    """Generate a ``CREATE TABLE`` DDL statement from a Pydantic model.

    Args:
        model (type[BaseModel]): The Pydantic model class.
        table_name (str): Name for the DuckDB table.

    Returns:
        str: A ``CREATE TABLE IF NOT EXISTS`` statement.

    Example:
        >>> from pydantic import BaseModel
        >>> from openaivec.duckdb_ext import pydantic_to_duckdb_ddl
        >>> class Review(BaseModel):
        ...     sentiment: str
        ...     rating: int
        ...     tags: list[str]
        >>> print(pydantic_to_duckdb_ddl(Review, "reviews"))
        CREATE TABLE IF NOT EXISTS "reviews" (
            "sentiment" VARCHAR,
            "rating" BIGINT,
            "tags" VARCHAR[]
        )
    """
    table = _quote_table_name(table_name)
    columns: list[str] = []
    for field_name, field_info in model.model_fields.items():
        col_type = _field_type(field_info)
        columns.append(f"    {_quote_identifier(field_name)} {col_type}")
    body = ",\n".join(columns)
    return f"CREATE TABLE IF NOT EXISTS {table} (\n{body}\n)"
