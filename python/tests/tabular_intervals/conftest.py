import numpy as np
import pytest
from numpy.typing import NDArray

from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import DType, FloatDType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.tabular_intervals import QuantizedIntervalTable

type BoundValues = NDArray[np.float64] | NDArray[np.int64]

FLOAT_TABLE_REJECTS_INT = (
    "column 'start' has dtype int64, but IntervalTable requires float64 "
    "for start/stop columns"
)
QUANTIZED_TABLE_REJECTS_FLOAT = (
    "column 'start' has dtype float64, but QuantizedIntervalTable requires "
    "int64 for start/stop columns"
)
FLOAT_TABLE_REJECTS_INT_STOP = (
    "column 'stop' has dtype int64, but IntervalTable requires float64 "
    "for start/stop columns"
)


@pytest.fixture
def simple_table() -> QuantizedIntervalTable:
    return QuantizedIntervalTable(
        np.array([0, 10, 20, 40, 50]),
        np.array([5, 15, 25, 45, 55]),
    )


def two_column_store(
    *,
    start: tuple[DType, BoundValues],
    stop: tuple[DType, BoundValues],
) -> DataStore:
    """A store with ``start`` and ``stop`` columns of the given dtypes.

    Built column by column. Every interval-table constructor validates its
    boundaries, so a store an interval table would reject cannot come from
    one.
    """
    store = DataStore(
        Schema().column("start", start[0], None).column("stop", stop[0], None)
    )
    for name, (dtype, values) in (("start", start), ("stop", stop)):
        buffer = ColumnBuffer(dtype, (len(values),))
        buffer.extend(values)
        store = store.with_column(name, buffer.into_column())
    return store


def categorical_column(labels: list[str], codes: NDArray[np.uint8]) -> Column:
    """A categorical column over ``labels``, holding ``codes``."""
    buffer = ColumnBuffer(DType.categorical(labels), (len(codes),))
    buffer.extend(codes)
    return buffer.into_column()


@pytest.fixture
def nan_start_store() -> DataStore:
    """Two float intervals whose first ``start`` is ``NaN``."""
    return two_column_store(
        start=(FloatDType(), np.array([float("nan"), 1.0])),
        stop=(FloatDType(), np.array([0.5, 2.0])),
    )
