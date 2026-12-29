"""Check an argument that is a sequence of mappings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def checked_mappings(
    argument: str, values: Sequence[object], *, keys: str
) -> list[dict[str, object]]:
    """Return ``values`` as dicts, or raise an error that names the wrong entry.

    Args:
        argument: Name of the argument, for the error message.
        values: The mappings that the caller passed.
        keys: Plural noun for the keys, for the error message.

    Raises:
        TypeError: If ``values`` is not a sequence of mappings with strings as
            keys.
    """
    if isinstance(values, Mapping | str):
        msg = (
            f"{argument} must be a sequence of mappings, got {type(values).__name__}. "
            "Put a single mapping in a list."
        )
        raise TypeError(msg)
    return [
        _checked_mapping(f"{argument}[{index}]", value, keys=keys)
        for index, value in enumerate(values)
    ]


def _checked_mapping(given: str, value: object, *, keys: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        msg = (
            f"{given} must be a mapping from the names of {keys} to values, got "
            f"{type(value).__name__}"
        )
        raise TypeError(msg)
    checked: dict[str, object] = {}
    for key, entry in value.items():
        if not isinstance(key, str):
            msg = f"{given} has the key {key!r}. Use the names of {keys}, as strings."
            raise TypeError(msg)
        checked[key] = entry
    return checked
