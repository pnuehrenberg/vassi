"""Interval tables of vassi: reading, writing, and tables with other columns."""

from __future__ import annotations

import csv
import re
from collections.abc import Collection, Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from vassi.columnar_store.dtype import CategoricalDType, IntDType
from vassi.columnar_store.store import Column, ColumnBuffer
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable

from ._files import read_text

Table = IntervalTable | QuantizedIntervalTable
Values = NDArray[np.int64] | NDArray[np.float64] | Column
IDENTITY_COLUMNS = ("group", "actor", "recipient")
BOUNDARIES = ("start", "stop")
LEADING_COLUMNS = (*IDENTITY_COLUMNS, "category", *BOUNDARIES)
REQUIRED_COLUMNS = ("group", "actor", "category", *BOUNDARIES)
MAX_LABELS = 256
# Other digits, such as 007 or 2024_01_15, are a name. They would change if they were a
# number.
WHOLE_NUMBER = re.compile(r"0|-?[1-9]\d{0,17}")
NUMBER = re.compile(
    r"[+-]?((0|[1-9]\d*)(\.\d*)?|\.\d+)(e[+-]?\d+)?|[+-]?inf|nan|", re.IGNORECASE
)


class ColumnData(TypedDict):
    """One column for the browser.

    Categorical values are codes, the positions in ``categories``.
    """

    key: str
    kind: Literal["int", "float", "category"]
    categories: list[str]
    values: list[int] | list[float]


def ordered_columns(table: Table) -> list[str]:
    """Columns that describe an observation, then the others in alphabetical order."""
    leading = [key for key in LEADING_COLUMNS if key in table.columns]
    return leading + sorted(set(table.columns) - set(leading))


def column_data(table: Table, key: str) -> ColumnData:
    """The values of one column."""
    dtype = table.dtype_for(key)
    values = table.column(key).tolist()
    if isinstance(dtype, CategoricalDType):
        return ColumnData(
            key=key, kind="category", categories=dtype.categories, values=values
        )
    kind = "int" if isinstance(dtype, IntDType) else "float"
    return ColumnData(key=key, kind=kind, categories=[], values=values)


def column_values(data: ColumnData) -> Values:
    """The reverse of `column_data`."""
    if data["kind"] == "category":
        return labels_from_codes(
            data["categories"], np.array(data["values"], dtype=np.int64)
        )
    if data["kind"] == "int":
        return np.array(data["values"], dtype=np.int64)
    return np.array(data["values"], dtype=np.float64)


def labels_from_codes(categories: list[str], codes: NDArray[np.int64]) -> Column:
    """A column of labels.

    If there are too many categories, the unused ones are removed.
    """
    if len(categories) > MAX_LABELS:
        used, codes = np.unique(codes, return_inverse=True)
        categories = [categories[code] for code in used]
    if len(categories) > MAX_LABELS:
        raise ValueError(f"a column can have at most {MAX_LABELS} different texts")
    buffer = ColumnBuffer(CategoricalDType(categories), (len(codes),))
    buffer.extend(np.ascontiguousarray(codes, dtype=np.uint8))
    return buffer.into_column()


def label_column(labels: Sequence[str]) -> Column:
    """A column of labels, with the categories in alphabetical order."""
    categories = sorted(set(labels))
    codes = {label: code for code, label in enumerate(categories)}
    return labels_from_codes(
        categories, np.array([codes[label] for label in labels], np.int64)
    )


def with_columns[TableT: (IntervalTable, QuantizedIntervalTable)](
    table: TableT, columns: Mapping[str, Values]
) -> TableT:
    """A table with new columns, or with other values in some columns.

    ``start`` and ``stop`` change together, because a new start can be after the old
    stop.
    """
    others = {key: columns[key] for key in columns if key not in BOUNDARIES}
    kept = [key for key in table.columns if key not in (*BOUNDARIES, *others)]
    store = table.select_metadata_columns(kept).as_view().to_store()
    for key in BOUNDARIES:
        if key in columns:
            store = store.with_replaced_column(key, columns[key])
    changed = type(table).from_view(store.as_view())
    for key, values in others.items():
        changed = changed.with_column(key, values)
    return changed


def check_columns(columns: Collection[str]) -> None:
    """Raise an error if a column is missing that every observation needs."""
    missing = [key for key in REQUIRED_COLUMNS if key not in columns]
    if missing:
        raise ValueError(f"the table lacks the columns {', '.join(missing)}")


def parse_column(key: str, texts: Sequence[str]) -> Values:
    """Whole numbers, numbers with ``NaN`` for empty cells, or labels."""
    stripped = [text.strip() for text in texts]
    if key != "category" and all(map(WHOLE_NUMBER.fullmatch, stripped)):
        return np.array(stripped, dtype=np.int64)
    # An id is a name. Decimal numbers would change its text.
    named = key == "category" or key in IDENTITY_COLUMNS
    if not named and any(stripped) and all(map(NUMBER.fullmatch, stripped)):
        return np.array([text or "nan" for text in stripped], dtype=np.float64)
    try:
        return label_column(texts)
    except ValueError as error:
        raise ValueError(f"{key}: {error}") from error


def read_csv(path: Path) -> Table:
    """Read a CSV file with one observation per row."""
    lines = StringIO(read_text(path), newline="")
    rows = [row for row in csv.reader(lines) if row]
    header = rows.pop(0) if rows else []
    check_columns(header)
    if len(set(header)) < len(header):
        raise ValueError("two columns have the same name")
    for number, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(
                f"row {number} has {len(row)} values for {len(header)} columns"
            )
    texts = {
        key: [row[position] for row in rows] for position, key in enumerate(header)
    }
    for key in ("group", "actor"):
        for number, text in enumerate(texts[key], start=1):
            if not text.strip():
                raise ValueError(f"the {key} is missing in row {number}")
    columns = {key: parse_column(key, values) for key, values in texts.items()}
    start, stop = columns.pop("start"), columns.pop("stop")
    if (
        isinstance(start, Column)
        or isinstance(stop, Column)
        or not np.isfinite(start).all()
        or not np.isfinite(stop).all()
    ):
        raise ValueError("start and stop have to be numbers in every row")
    whole = start.dtype == np.int64 and stop.dtype == np.int64
    table: Table = (
        QuantizedIntervalTable(start.astype(np.int64), stop.astype(np.int64))
        if whole
        else IntervalTable(start.astype(np.float64), stop.astype(np.float64))
    )
    for key, column in columns.items():
        table = table.with_column(key, column)
    return table


def read_table(path: Path) -> Table:
    """Read observations from a CSV file or from an Arrow file that vassi wrote."""
    if path.suffix.lower() == ".csv":
        return read_csv(path)
    try:
        return QuantizedIntervalTable.from_file(path, mmap_threshold=None)
    except TypeError:
        return IntervalTable.from_file(path, mmap_threshold=None)


def write_table(table: QuantizedIntervalTable, path: Path) -> None:
    """Write observations to a CSV or an Arrow file."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        table.to_csv(path)
    elif suffix == ".arrow":
        table.to_file(path)
    else:
        raise ValueError("the name of the file must end with .csv or .arrow")
