import numpy as np
import pytest

from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import DataStore


@pytest.fixture
def scalar_schema() -> Schema:
    return (
        Schema()
        .column("x", DType.float64(), None)
        .column("y", DType.float64(), None)
        .column("id", DType.int64(), None)
    )


@pytest.fixture
def scalar_store(scalar_schema: Schema) -> DataStore:
    return (
        DataStore(scalar_schema)
        .with_column("x", np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        .with_column("y", np.array([10.0, 20.0, 30.0, 40.0, 50.0]))
        .with_column("id", np.array([1, 1, 2, 2, 2], dtype=np.int64))
    )
