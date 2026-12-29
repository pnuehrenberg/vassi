"""The table, the filters and the order with which the page opens."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Literal, TypedDict

from vassi.columnar_store.dtype import CategoricalDType, IntDType

from ._tables import IDENTITY_COLUMNS, Table

# The values that a column may have, or both limits of a range. ``None`` leaves a side
# open.
type Selection = Iterable[int | str] | tuple[float | None, float | None]
type Direction = Literal["asc", "desc"]

# The page computes this column if the table does not have it.
DURATION = "duration"


class ValuesFilter(TypedDict):
    """Numbers, or codes of labels, that a column may have."""

    type: Literal["values"]
    selected: list[int]


class RangeFilter(TypedDict):
    """Limits of a column, both included. ``None`` leaves a side open."""

    type: Literal["range"]
    lower: float | None
    upper: float | None


class SortKey(TypedDict):
    """A column that sorts the rows."""

    key: str
    descending: bool


class ViewState(TypedDict):
    """The start of the page, with the codes that the labels have now."""

    table: str
    filters: dict[str, ValuesFilter | RangeFilter]
    order: list[SortKey]


@dataclass(frozen=True)
class View:
    """The start of the page as it was requested, with labels in place of codes."""

    table: str
    values: dict[str, list[str]]
    ranges: dict[str, RangeFilter]
    order: list[SortKey]


def _check_column(name: str, table: Table, key: str) -> None:
    columns = [*table.columns, DURATION]
    if key not in columns:
        raise ValueError(
            f"the table {name} does not have the column {key!r}. "
            + f"Its columns are {', '.join(dict.fromkeys(columns))}"
        )


def _categories(table: Table, key: str) -> list[str] | None:
    """Labels of a column, or ``None`` for a column of numbers."""
    dtype = table.dtype_for(key) if key in table.columns else None
    return dtype.categories if isinstance(dtype, CategoricalDType) else None


def _has_values(table: Table, key: str) -> bool:
    """Whether the filter selects values. The numbers of individuals are names."""
    return _categories(table, key) is not None or (
        key in IDENTITY_COLUMNS and isinstance(table.dtype_for(key), IntDType)
    )


def _selected(table: Table, key: str, selection: Selection) -> list[str]:
    """The labels or ids of a filter as text."""
    if isinstance(selection, str):
        raise TypeError(
            f"the filter of {key} needs a list, got the single string {selection!r}. "
            + f"Pass [{selection!r}]"
        )
    values = [str(value) for value in selection]
    known = _categories(table, key)
    if known is None:
        known = [str(number) for number in sorted(set(table.column(key).tolist()))]
    for value in values:
        if value not in known:
            raise ValueError(
                f"the column {key} does not contain {value!r}. "
                + f"Its values are {', '.join(known)}"
            )
    return values


def _limits(key: str, selection: Selection) -> RangeFilter:
    """The range of a column of numbers."""
    limits = selection if isinstance(selection, tuple) else ()
    # The numbers of numpy are among them.
    numbers = [float(limit) for limit in limits if isinstance(limit, Real)]
    if len(limits) != 2 or len(numbers) + limits.count(None) != 2:
        raise TypeError(
            f"{key} is a column of numbers. Its filter needs a tuple with two limits, "
            + "such as (1, 5) or (1, None)"
        )
    if not all(map(math.isfinite, numbers)) or numbers != sorted(numbers):
        raise ValueError(f"the limits of {key} are not a range")
    lower, upper = (None if limit is None else float(limit) for limit in limits)
    return RangeFilter(type="range", lower=lower, upper=upper)


def create_view(
    name: str,
    table: Table,
    filters: Mapping[str, Selection],
    sort: Mapping[str, Direction],
) -> View:
    """Compare the filters and the order with the columns of the table.

    Raises:
        TypeError: If the values of a column are a single string, or if a column of
            numbers does not have two limits.
        ValueError: If the table does not have a column or a value.
    """
    for key in (*filters, *sort):
        _check_column(name, table, key)
    values: dict[str, list[str]] = {}
    ranges: dict[str, RangeFilter] = {}
    for key, selection in filters.items():
        if _has_values(table, key):
            values[key] = _selected(table, key, selection)
        else:
            ranges[key] = _limits(key, selection)
    for key, direction in sort.items():
        if direction not in ("asc", "desc"):
            raise ValueError(
                f"{key} is sorted by {direction!r}, expected 'asc' or 'desc'"
            )
    order = [SortKey(key=key, descending=sort[key] == "desc") for key in sort]
    return View(name, values, ranges, order)


def _parse_range(key: str, text: str) -> tuple[float | None, float | None]:
    """Read ``1..5``, ``1..``, ``..5``, or a single number."""
    lower, dots, upper = text.partition("..")
    try:
        if not dots:
            return float(text), float(text)
        if lower or upper:
            return float(lower) if lower else None, float(upper) if upper else None
    except ValueError:
        pass
    raise ValueError(
        f"{key} is a column of numbers. {text!r} is not a number or a range "
        + "such as 1..5, 1.. or ..5"
    )


def parse_filters(
    name: str, table: Table, texts: Sequence[str]
) -> dict[str, Selection]:
    """Read filters such as ``category=attack`` or ``start=100..500``.

    Several values of one column are alternatives.
    """
    values: dict[str, list[int | str]] = {}
    ranges: dict[str, Selection] = {}
    for text in texts:
        key, equals, value = text.partition("=")
        if not equals:
            raise ValueError(f"{text!r} is not a filter such as category=attack")
        _check_column(name, table, key)
        if _has_values(table, key):
            values.setdefault(key, []).append(value)
        elif key in ranges:
            raise ValueError(
                f"the column {key} has two ranges. Write one, such as 1..5"
            )
        else:
            ranges[key] = _parse_range(key, value)
    return {**ranges, **values}


def parse_sort(texts: Sequence[str]) -> dict[str, Direction]:
    """Read columns such as ``start``, ``start:asc`` or ``start:desc``."""
    order: dict[str, Direction] = {}
    for text in texts:
        key, _, direction = text.rpartition(":")
        if not key or direction not in ("asc", "desc"):
            key, direction = text, "asc"
        if key in order:
            raise ValueError(f"the column {key} sorts the table twice")
        order[key] = direction
    return order


def view_state(view: View, table: Table) -> ViewState:
    """The start of the page. Labels that were removed since then are left out."""
    filters: dict[str, ValuesFilter | RangeFilter] = {**view.ranges}
    for key, values in view.values.items():
        categories = _categories(table, key)
        selected = (
            [int(value) for value in values]
            if categories is None
            else [categories.index(value) for value in values if value in categories]
        )
        filters[key] = ValuesFilter(type="values", selected=selected)
    return ViewState(table=view.table, filters=filters, order=view.order)
