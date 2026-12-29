import numpy as np
import pytest

from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import DataStore


class TestRow:
    def _make_store(self):
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("id", DType.int64(), None)
            .column("kp", DType.float64(), (3,))
        )
        return (
            DataStore(schema)
            .with_column("x", np.array([1.0, 2.0]))
            .with_column("id", np.array([10, 20], dtype=np.int64))
            .with_column("kp", np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        )

    def test_schema_property(self):
        store = self._make_store()
        row = store.as_view().row(0)
        assert sorted(row.schema.keys()) == ["id", "kp", "x"]

    def test_get_scalar(self):
        store = self._make_store()
        row = store.as_view().row(0)
        assert row.get("x") == 1.0
        assert row.get("id") == 10

    def test_get_nd(self):
        store = self._make_store()
        row = store.as_view().row(1)
        result = row.get("kp")
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [4.0, 5.0, 6.0])

    def test_get_missing_key(self):
        store = self._make_store()
        row = store.as_view().row(0)
        with pytest.raises(KeyError):
            _ = row.get("nonexistent")

    def test_keys(self):
        store = self._make_store()
        row = store.as_view().row(0)
        assert sorted(row.keys()) == ["id", "kp", "x"]

    def test_to_dict(self):
        store = self._make_store()
        row = store.as_view().row(0)
        d = row.to_dict()
        assert d["x"] == 1.0
        assert d["id"] == 10
        assert isinstance(d["kp"], np.ndarray)

    def test_repr(self):
        store = self._make_store()
        row = store.as_view().row(0)
        r = repr(row)
        assert "Row" in r
