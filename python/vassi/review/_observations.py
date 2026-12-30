"""Observations that can be edited, with the history of each row."""

from __future__ import annotations

from typing import ClassVar, Literal, TypedDict

import numpy as np
from pydantic import BaseModel, ConfigDict

from vassi.columnar_store.dtype import CategoricalDType, IntDType
from vassi.tabular_intervals import QuantizedIntervalTable

from ._tables import (
    ColumnData,
    Values,
    check_columns,
    column_data,
    column_values,
    labels_from_codes,
    ordered_columns,
    with_columns,
)

Value = int | float | str
# Columns of `predictions_with_true_category` and `annotations_with_predicted_category`
COMPUTED_COLUMNS = (
    "mean_probability",
    "max_probability",
    "true_category",
    "predicted_category",
)
# The group and the actor identify an observation.
READ_ONLY_COLUMNS = ("group", "actor", *COMPUTED_COLUMNS)
CHECKBOX_LABELS = ["False", "True"]


class Change(TypedDict):
    """An edit of one value."""

    column: str
    before: Value
    after: Value


History = dict[int, list[Change]]
ColumnKind = Literal["text", "checkbox"]


class Snapshot(BaseModel):
    """The difference between a table and its saved content.

    ``columns`` contains all values of every column that was added or edited, also
    before the table was saved. The types of the columns are then the same after a
    restart, which a CSV file does not ensure.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(ser_json_inf_nan="constants")

    columns: list[ColumnData]
    history: History
    saved_history: History
    deleted: set[int]


class Observations:
    """A table of observations that can be edited.

    ``history`` contains the edits of each row in their order. The rows in ``deleted``
    stay in the table until it is saved. ``edited`` is true if there are changes that
    were not saved.
    """

    def __init__(self, table: QuantizedIntervalTable) -> None:
        check_columns(table.columns)
        self.table: QuantizedIntervalTable = table
        self.history: History = {}
        self.deleted: set[int] = set()
        self._saved: tuple[list[str], History] = self._state()

    def _state(self) -> tuple[list[str], History]:
        """Columns and edits. They differ from the last saved ones after an edit."""
        return list(self.table.columns), {
            row: list(edits) for row, edits in self.history.items()
        }

    @property
    def edited(self) -> bool:
        return bool(self.deleted) or self._state() != self._saved

    def column(self, key: str) -> ColumnData:
        """The values of one column."""
        return column_data(self.table, key)

    def columns(self) -> list[ColumnData]:
        """The values of all columns."""
        return [self.column(key) for key in ordered_columns(self.table)]

    def unique(self, key: str) -> list[int | str]:
        """The different labels or whole numbers of one column, in ascending order."""
        column = self.column(key)
        values = sorted({int(value) for value in column["values"]})
        if column["kind"] == "category":
            return [column["categories"][value] for value in values]
        return list(values)

    def value(self, row: int, key: str) -> Value:
        """One value of the table."""
        self._check_row(row)
        dtype = self.table.dtype_for(key)
        value = self.table.column(key)[row].item()
        return dtype.categories[value] if isinstance(dtype, CategoricalDType) else value

    def set_value(self, row: int, key: str, value: Value) -> None:
        """Replace one value.

        A new label becomes an additional category of its column.
        """
        before = self.value(row, key)
        if key in READ_ONLY_COLUMNS:
            raise ValueError(f"the column {key} cannot be changed")
        self.table = with_columns(self.table, {key: self._with_value(row, key, value)})
        after = self.value(row, key)
        if after != before:
            change = Change(column=key, before=before, after=after)
            self.history.setdefault(row, []).append(change)

    def revert(self, row: int, keep: int) -> list[str]:
        """Take back all edits of a row but the first ``keep``.

        Return the changed columns.
        """
        changes = self.history.get(row, [])
        # The first edit of a column that is taken back contains the value from before
        # all of them.
        before = {
            change["column"]: change["before"] for change in reversed(changes[keep:])
        }
        columns = {
            key: self._with_value(row, key, value) for key, value in before.items()
        }
        self.table = with_columns(self.table, columns)
        del changes[keep:]
        if not changes:
            _ = self.history.pop(row, None)
        return sorted(columns)

    def remove_label(self, key: str, label: str) -> None:
        """Remove an unused label.

        This is not an edit, because the rows stay the same.
        """
        categories = self.column(key)["categories"]
        if label not in categories:
            raise ValueError(f"{key} does not have the label {label}")
        if label in self.unique(key):
            raise ValueError(f"{label} is still used")
        removed = categories.index(label)
        codes = self.table.column(key).astype(np.int64)
        codes[codes > removed] -= 1
        del categories[removed]
        self.table = with_columns(
            self.table, {key: labels_from_codes(categories, codes)}
        )

    def set_deleted(self, row: int, *, deleted: bool) -> None:
        """Mark a row as deleted, or take the mark back."""
        self._check_row(row)
        if deleted:
            self.deleted.add(row)
        else:
            self.deleted.discard(row)

    def remaining(self) -> QuantizedIntervalTable:
        """The table without the deleted rows."""
        mask = np.ones(len(self.table), dtype=np.bool_)
        mask[list(self.deleted)] = False
        return self.table.select_mask(mask)

    def add_column(self, key: str, kind: ColumnKind) -> None:
        """Add a column of empty texts or of unchecked boxes."""
        if not key.strip():
            raise ValueError("the column needs a name")
        if key in self.table.columns:
            raise ValueError(f"the table already has a column {key}")
        if key in COMPUTED_COLUMNS:
            raise ValueError(f"vassi computes the column {key}. Choose another name")
        categories = CHECKBOX_LABELS if kind == "checkbox" else [""]
        codes = np.zeros(len(self.table), dtype=np.int64)
        self.table = with_columns(
            self.table, {key: labels_from_codes(categories, codes)}
        )

    def mark_saved(self) -> None:
        """Remove the deleted rows, and compare later edits with the present state."""
        remaining = self.remaining()
        kept = [row for row in range(len(self.table)) if row not in self.deleted]
        self.history = {
            position: self.history[row]
            for position, row in enumerate(kept)
            if row in self.history
        }
        self.table, self.deleted = remaining, set()
        self._saved = self._state()

    def snapshot(self) -> Snapshot:
        """The unsaved changes."""
        columns, saved_history = self._saved
        changed = {key for key in self.table.columns if key not in columns}
        for history in (self.history, saved_history):
            changed |= {
                change["column"] for changes in history.values() for change in changes
            }
        return Snapshot(
            columns=[self.column(key) for key in self.table.columns if key in changed],
            history=self.history,
            saved_history=saved_history,
            deleted=self.deleted,
        )

    def restore(self, snapshot: Snapshot) -> None:
        """Apply the changes of a snapshot to the saved table that they belong to."""
        columns = {column["key"]: column_values(column) for column in snapshot.columns}
        self._saved = (list(self.table.columns), snapshot.saved_history)
        self.table = with_columns(self.table, columns)
        self.history, self.deleted = snapshot.history, snapshot.deleted

    def _check_row(self, row: int) -> None:
        if not 0 <= row < len(self.table):
            raise ValueError(f"the table does not have a row {row}")

    def _with_value(self, row: int, key: str, value: Value) -> Values:
        """The values of a column with another one in one row."""
        dtype = self.table.dtype_for(key)
        values = self.table.column(key)
        if isinstance(dtype, CategoricalDType):
            categories = list(dict.fromkeys([*dtype.categories, str(value)]))
            codes = values.astype(np.int64)
            codes[row] = categories.index(str(value))
            return labels_from_codes(categories, codes)
        if isinstance(dtype, IntDType):
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{key} contains whole numbers only")
            numbers = values.astype(np.int64)
            numbers[row] = int(value)
            return numbers
        decimals = values.astype(np.float64)
        decimals[row] = float(value)
        return decimals
