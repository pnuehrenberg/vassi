import numpy as np
import pytest
from numpy.typing import NDArray

from vassi.columnar_store import DTypeError, Schema
from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import DataStore
from vassi.columnar_store.view import CollectionView


def make_store():
    schema = (
        Schema().column("x", DType.float64(), None).column("group", DType.int64(), None)
    )
    return (
        DataStore(schema)
        .with_column("x", np.array([10.0, 20.0, 30.0, 40.0, 50.0]))
        .with_column("group", np.array([1, 2, 1, 2, 1], dtype=np.int64))
    )


class TestCollectionView:
    def test_from_store_as_view(self):
        store = make_store()
        view = store.as_view()
        assert len(view) == 5

    def test_constructor(self):
        store = make_store()
        view = CollectionView(store)
        assert len(view) == 5

    def test_schema_property(self):
        store = make_store()
        view = store.as_view()
        assert "x" in view.schema.keys()
        assert "group" in view.schema.keys()

    def test_column_access(self):
        store = make_store()
        view = store.as_view()
        np.testing.assert_array_equal(view.column("x"), [10.0, 20.0, 30.0, 40.0, 50.0])

    def test_slice(self):
        store = make_store()
        view = store.as_view().slice(1, 4)
        assert len(view) == 3
        np.testing.assert_array_equal(view.column("x"), [20.0, 30.0, 40.0])

    def test_select_indices(self):
        store = make_store()
        view = store.as_view().select_indices(np.array([0, 4, 2], dtype=np.int64))
        assert len(view) == 3
        np.testing.assert_array_equal(view.column("x"), [10.0, 50.0, 30.0])

    def test_select_mask(self):
        store = make_store()
        mask = np.array([True, False, True, False, True])
        view = store.as_view().select_mask(mask)
        assert len(view) == 3

    def test_select_ranges(self):
        store = make_store()
        view = store.as_view().select_ranges([(0, 2), (3, 5)])
        assert len(view) == 4

    @pytest.mark.parametrize("bounds", [(4, 2), (-1, 2), (0, 6), (0, 2**70)])
    def test_range_out_of_bounds(self, bounds: tuple[int, int]):
        view = make_store().as_view()
        with pytest.raises(ValueError):
            _ = view.slice(*bounds)
        with pytest.raises(ValueError):
            _ = view.select_ranges([bounds])
        with pytest.raises(ValueError):
            _ = view.select_composed([[bounds]])

    def test_select_ranges_keeps_the_given_order(self):
        view = make_store().as_view().select_ranges([(3, 5), (0, 2), (1, 3)])
        assert view.column("x").tolist() == [40.0, 50.0, 10.0, 20.0, 20.0, 30.0]
        assert view.slice(1, 4).column("x").tolist() == [50.0, 10.0, 20.0]
        assert view.to_store().column("x").tolist() == view.column("x").tolist()

    def test_relative_selector_in_unordered_ranges(self):
        parent = make_store().as_view().select_ranges([(4, 5), (0, 2), (2, 3), (3, 4)])
        for start in range(len(parent)):
            inner = parent.slice(start, len(parent))
            rebuilt = parent.select_composed([parent.relative_selector(inner)])
            assert rebuilt.column("x").tolist() == inner.column("x").tolist()

    @pytest.mark.parametrize("index", [5, -1, 2**70])
    def test_row_out_of_bounds(self, index: int):
        with pytest.raises(ValueError):
            _ = make_store().as_view().row(index)

    def test_select_columns(self):
        store = make_store()
        view = store.as_view().select_columns(["x"])
        assert view.keys() == ["x"]

    def test_select_columns_unknown_raises(self):
        store = make_store()
        with pytest.raises(KeyError):
            _ = store.as_view().select_columns(["x", "nonexistent"])

    def test_to_store(self):
        store = make_store()
        sliced = store.as_view().slice(1, 3)
        materialized = sliced.to_store()
        assert len(materialized) == 2

    def test_partition_by(self):
        store = make_store()
        groups = store.as_view().partition_by(["group"])
        assert len(groups) == 2
        keys = [g[0] for g in groups]
        assert [1] in keys
        assert [2] in keys

    def test_partition_by_sorted(self):
        schema = (
            Schema().column("x", DType.float64(), None).column("g", DType.int64(), None)
        )
        store = (
            DataStore(schema)
            .with_column("x", np.array([1.0, 2.0, 3.0, 4.0]))
            .with_column("g", np.array([1, 1, 2, 2], dtype=np.int64))
        )
        groups = store.as_view().partition_by_sorted(["g"])
        assert len(groups) == 2
        assert groups[0][0] == [1]
        assert groups[1][0] == [2]

    def test_dtype_error_is_value_error_subclass(self):
        assert issubclass(DTypeError, ValueError)

    def test_partition_by_non_discrete_raises_dtype_error(self):
        store = make_store()  # column "x" is float64
        with pytest.raises(DTypeError) as excinfo:
            _ = store.as_view().partition_by(["x"])
        message = str(excinfo.value)
        assert "x" in message
        assert "FloatDType" in message

    def test_partition_by_non_scalar_raises_dtype_error(self):
        schema = Schema().column("vec", DType.int64(), (2,))
        store = DataStore(schema).with_column(
            "vec", np.array([[1, 2], [3, 4]], dtype=np.int64)
        )
        with pytest.raises(DTypeError):
            _ = store.as_view().partition_by(["vec"])

    def test_concatenate(self):
        store = make_store()
        v1 = store.as_view().slice(0, 2)
        v2 = store.as_view().slice(3, 5)
        combined = CollectionView.concatenate([v1, v2])
        assert isinstance(combined, DataStore)
        assert len(combined) == 4

    def test_row(self):
        store = make_store()
        row = store.as_view().row(0)
        assert row.get("x") == 10.0

    def test_iter(self):
        store = make_store()
        rows = list(store.as_view().slice(0, 2))
        assert len(rows) == 2

    def test_repr_format(self):
        store = make_store()
        view = store.as_view()
        assert repr(view) == 'CollectionView(len=5, keys=["group", "x"])'

    def test_repr_stable_no_memory_address(self):
        store = make_store()
        v1 = store.as_view()
        v2 = store.as_view()
        assert repr(v1) == repr(v2)
        assert "0x" not in repr(v1)
        assert "object at" not in repr(v1)

    def test_repr_reflects_view_state(self):
        store = make_store()
        sliced = store.as_view().slice(1, 4)
        assert repr(sliced) == 'CollectionView(len=3, keys=["group", "x"])'
        projected = store.as_view().select_columns(["x"])
        assert repr(projected) == 'CollectionView(len=5, keys=["x"])'

    def test_relative_selector(self):
        store = make_store()  # 5 rows, x = [10,20,30,40,50]
        parent = store.as_view()
        child = parent.slice(2, 4)  # store-relative Range(2..4)
        rel = parent.relative_selector(child)
        assert rel == [(2, 4)]

    def test_relative_selector_roundtrip(self):
        store = make_store()
        parent = store.as_view()
        child0 = parent.slice(0, 2)
        child1 = parent.slice(3, 5)
        rel0 = parent.relative_selector(child0)
        rel1 = parent.relative_selector(child1)
        result = parent.select_composed([rel0, rel1])
        np.testing.assert_array_equal(result.column("x"), [10.0, 20.0, 40.0, 50.0])

    def test_relative_selector_different_stores(self):
        store1 = make_store()
        store2 = make_store()
        with pytest.raises(ValueError):
            _ = store1.as_view().relative_selector(store2.as_view())


class TestColumnWriteableUniform:
    """`view.column(key)` returns `writeable=False` for every selector variant.

    Backed (zero-copy) paths (``All``, ``Range``) and materialised paths
    (``Indices``, ``Ranges``) must agree on this.
    """

    def test_all_selector(self):
        store = make_store()
        result = store.as_view().column("x")
        assert not result.flags.writeable

    def test_range_selector(self):
        store = make_store()
        result = store.as_view().slice(1, 4).column("x")
        assert not result.flags.writeable

    def test_indices_selector_f64(self):
        store = make_store()
        view = store.as_view().select_indices(np.array([0, 4, 2], dtype=np.int64))
        result = view.column("x")
        assert not result.flags.writeable

    def test_indices_selector_i64(self):
        store = make_store()
        view = store.as_view().select_indices(np.array([0, 4, 2], dtype=np.int64))
        result = view.column("group")
        assert not result.flags.writeable

    def test_ranges_selector_f64(self):
        store = make_store()
        view = store.as_view().select_ranges([(0, 2), (3, 5)])
        result = view.column("x")
        assert not result.flags.writeable

    def test_ranges_selector_i64(self):
        store = make_store()
        view = store.as_view().select_ranges([(0, 2), (3, 5)])
        result = view.column("group")
        assert not result.flags.writeable

    def test_indices_selector_categorical(self):
        schema = Schema().column("label", DType.categorical(["a", "b", "c"]), None)
        codes = np.array([0, 1, 2, 1, 0], dtype=np.uint8)
        store = DataStore(schema).with_column("label", codes)
        view = store.as_view().select_indices(np.array([0, 2, 4], dtype=np.int64))
        result = view.column("label")
        assert not result.flags.writeable


class TestCollectionViewDtypeErrors:
    """A rejected selection array names the parameter and what arrived."""

    def test_select_indices_wrong_dtype(self):
        view = make_store().as_view()
        with pytest.raises(
            TypeError,
            match=(
                r"^indices must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = view.select_indices(np.array([0.0, 2.0]))

    @pytest.mark.parametrize(
        ("mask", "got"),
        [
            (np.array([1, 0, 1, 0, 1]), "a 1-D array of dtype int64"),
            ([True, False, True, False, True], "list"),
        ],
    )
    def test_select_mask_wrong_type(self, mask: NDArray[np.bool_], got: str):
        view = make_store().as_view()
        with pytest.raises(
            TypeError, match=f"^mask must be a 1-D array of dtype bool, got {got}$"
        ):
            _ = view.select_mask(mask)
