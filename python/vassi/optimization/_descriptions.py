"""Describe a value with numbers, strings, lists and dicts, as JSON has them."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from types import FunctionType

import numpy as np

from vassi.optimization.params import Suggestion

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None
"""A value that a journal stores unchanged."""


def described(value: object, *, other: Callable[[object], Json]) -> Json:
    """Describe a value, with the fields of a dataclass or the parameters of a model.

    The description stays the same when a script is started again. ``other`` is
    called for a value for which this is not certain, such as a lambda.
    """
    describe = partial(described, other=other)
    if isinstance(value, Suggestion):
        return describe(value.value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, np.ndarray | np.generic):
        converted: object = value.tolist()
        # Python does not have a type for some numbers of numpy.
        return (
            other(value) if isinstance(converted, np.generic) else describe(converted)
        )
    if isinstance(value, int | float):
        return value
    if isinstance(value, list | tuple):
        return [describe(entry) for entry in value]
    if isinstance(value, set | frozenset):
        # The order of strings in a set is another one after a new start.
        return sorted((describe(entry) for entry in value), key=json.dumps)
    if isinstance(value, Enum):
        return [str(value), describe(value.value)]
    if isinstance(value, Mapping):
        return {
            key if isinstance(key, str) else json.dumps(describe(key)): describe(entry)
            for key, entry in value.items()
        }
    if isinstance(value, type | FunctionType):
        name = value.__qualname__
        return other(value) if "<" in name else f"{defining_module(value)}.{name}"
    if is_dataclass(value):
        return {
            "class": type(value).__qualname__,
            "fields": {
                field.name: describe(getattr(value, field.name))
                for field in fields(value)
            },
        }
    get_params = getattr(value, "get_params", None)
    if callable(get_params):
        return {
            "class": describe(type(value)),
            "params": describe(get_params(deep=False)),
        }
    return other(value)


def defining_module(value: object) -> str:
    """Return the name of the module that defines a function or a class."""
    module = getattr(value, "__module__", "<unknown>")
    # A worker imports the script of the caller under this name.
    return "__main__" if module == "__mp_main__" else module
