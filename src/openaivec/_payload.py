"""Keep user-supplied SDK options separate from the planned request payload."""

from collections.abc import Mapping
from copy import copy
from typing import Any, Protocol, TypeVar

__all__ = []

_COMMON = frozenset({"input", "model"})
_RESPONSES = _COMMON | {"instructions", "text_format"}
_RESPONSES_BODY = _RESPONSES | {"text", "max_output_tokens"}


def _request_options(api_kwargs: dict[str, Any], *, responses: bool) -> dict[str, Any]:
    """Snapshot the mappings that can replace planned values, before any I/O."""
    options = dict(api_kwargs)
    for key in options:
        if key in (_RESPONSES if responses else _COMMON):
            raise ValueError(f"Cannot override protected request field {key}")

    extra = options.get("extra_body")
    if extra is not None:
        if not isinstance(extra, Mapping):
            raise TypeError("extra_body must be a mapping or None")
        # SDK extra_body replaces whole top-level values, including text.format.
        body = dict(extra)
        for key in body:
            if key in (_RESPONSES_BODY if responses else _COMMON):
                raise ValueError(f"Cannot override protected request field extra_body.{key}")
        options["extra_body"] = body

    text = options.get("text")
    if responses and text is not None:
        if not isinstance(text, Mapping):
            raise TypeError("text must be a mapping or None")
        config = dict(text)
        if "format" in config:
            raise ValueError("Cannot override protected request field text.format")
        options["text"] = config
    return options


class _HasOptions(Protocol):
    @property
    def api_kwargs(self) -> dict[str, Any]: ...


_Wrapper = TypeVar("_Wrapper", bound=_HasOptions)


def _for_call(wrapper: _Wrapper, *, responses: bool) -> _Wrapper:
    """Plan and dispatch every split and retry with the same checked options.

    A shallow copy retains the caller's client, cache and admission semaphore.
    Running the dataclass constructor again would allocate a separate limiter.
    """
    options = _request_options(wrapper.api_kwargs, responses=responses)
    bound = copy(wrapper)
    object.__setattr__(bound, "api_kwargs", options)
    return bound
