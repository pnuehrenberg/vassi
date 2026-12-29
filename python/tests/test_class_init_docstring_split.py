"""A class and its constructor both have a docstring at run time.

The documentation shows both together. ``help(Cls.__init__)`` and an editor that
shows the arguments of the constructor read the second one alone.
"""

from __future__ import annotations

import pytest

from vassi.columnar_store import Schema as ColumnarStoreSchema
from vassi.columnar_store.store import DataStore
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable
from vassi.trajectory import TimestampTransform

CLASSES: tuple[type, ...] = (
    ColumnarStoreSchema,
    DataStore,
    IntervalTable,
    QuantizedIntervalTable,
    TimestampTransform,
)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_class_doc_populated(cls: type) -> None:
    assert cls.__doc__, f"{cls.__name__}.__doc__ is empty"
    assert isinstance(cls.__doc__, str)
    assert cls.__doc__.strip(), f"{cls.__name__}.__doc__ has no non-whitespace content"


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_init_doc_populated(cls: type) -> None:
    init_doc = cls.__init__.__doc__
    assert init_doc, f"{cls.__name__}.__init__.__doc__ is empty"
    assert isinstance(init_doc, str)
    assert init_doc.strip(), (
        f"{cls.__name__}.__init__.__doc__ has no non-whitespace content"
    )
