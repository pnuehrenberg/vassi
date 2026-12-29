import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tests._columns import as_record_field
from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import DataStore


class TestDataStoreConstruction:
    def test_empty(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema)
        assert len(store) == 0

    def test_with_column_numpy(self):
        schema = Schema().column("x", DType.float64(), None)
        data = np.array([1.0, 2.0, 3.0])
        store = DataStore(schema).with_column("x", data)
        assert len(store) == 3

    def test_column_access_zero_copy(self):
        schema = Schema().column("x", DType.float64(), None)
        data = np.array([1.0, 2.0, 3.0])
        store = DataStore(schema).with_column("x", data)
        result = store.column("x")
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])
        assert not result.flags.writeable

    def test_column_nd(self):
        schema = Schema().column("kp", DType.float64(), (3, 2))
        data = np.arange(12.0).reshape(2, 3, 2)
        store = DataStore(schema).with_column("kp", data)
        result = store.column("kp")
        assert result.shape == (2, 3, 2)

    def test_keys(self):
        schema = (
            Schema().column("a", DType.float64(), None).column("b", DType.int64(), None)
        )
        store = (
            DataStore(schema)
            .with_column("a", np.array([1.0]))
            .with_column("b", np.array([1], dtype=np.int64))
        )
        assert sorted(store.keys()) == ["a", "b"]

    def test_schema_property(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema)
        assert store.schema.keys() == ["x"]


class TestDataStoreBuilders:
    def _make_store(self):
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
        )
        return (
            DataStore(schema)
            .with_column("x", np.array([1.0, 2.0]))
            .with_column("y", np.array([3.0, 4.0]))
        )

    def test_with_replaced_column(self):
        store = self._make_store()
        replaced = store.with_replaced_column("x", np.array([99.0, 100.0]))
        np.testing.assert_array_equal(replaced.column("x"), [99.0, 100.0])
        np.testing.assert_array_equal(store.column("x"), [1.0, 2.0])

    def test_with_schema(self):
        store = self._make_store()
        bigger = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
            .column("z", DType.float64(), None)
        )
        expanded = store.with_schema(bigger)
        assert "z" in expanded.schema.keys()

    def test_with_mmap_policy(self):
        store = self._make_store()
        with_policy = store.with_mmap_policy(1024)
        assert len(with_policy) == 2

    def test_with_mmap_policy_none_clears(self):
        store = self._make_store()
        with_policy = store.with_mmap_policy(1024)
        cleared = with_policy.with_mmap_policy(None)
        assert len(cleared) == 2

    def test_with_mmap_policy_scratch_dir(self, tmp_path: Path):
        store = self._make_store()
        with_policy = store.with_mmap_policy(1024, scratch_dir=tmp_path)
        assert len(with_policy) == 2

    def test_with_extra_metadata(self):
        store = self._make_store()
        with_meta = store.with_extra_metadata({"key": "value"})
        assert len(with_meta) == 2

    def test_buffer_factory(self):
        store = self._make_store()
        buf = store.buffer(DType.float64(), None)
        assert buf.shape == (2,)
        assert buf.remaining == 2

    def test_buffer_factory_nd(self):
        schema = Schema().column("kp", DType.float64(), (3, 2))
        store = DataStore(schema).with_column("kp", np.zeros((5, 3, 2)))
        buf = store.buffer(DType.float64(), (3, 2))
        assert buf.shape == (5, 3, 2)


class TestDataStoreErrors:
    def test_with_column_wrong_dtype(self):
        schema = Schema().column("x", DType.float64(), None)
        with pytest.raises(
            TypeError,
            match=(
                r"^data for column 'x' must be an array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = DataStore(schema).with_column("x", np.array([1, 2, 3], dtype=np.int64))

    def test_with_replaced_column_wrong_dtype(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema).with_column("x", np.array([1.0, 2.0, 3.0]))
        with pytest.raises(
            TypeError,
            match=(
                r"^data for column 'x' must be an array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = store.with_replaced_column("x", np.array([1, 2, 3], dtype=np.int64))

    def test_column_with_negative_strides(self):
        store = DataStore(Schema().column("x", float, None))
        with pytest.raises(
            ValueError,
            match=r"^data for column 'x' cannot .*negative strides.*\.copy\(\)",
        ):
            _ = store.with_column("x", np.arange(3.0)[::-1])

    def test_column_of_unaligned_elements(self):
        store = DataStore(Schema().column("x", float, None))
        field = as_record_field(np.array([1.0, 2.0, 3.0]))
        message = r"^data for column 'x' cannot be used in place: .*\.copy\(\)"
        with pytest.raises(ValueError, match=message):
            _ = store.with_column("x", field)
        store = store.with_column("x", field.copy())
        with pytest.raises(ValueError, match=message):
            _ = store.with_replaced_column("x", field)
        assert store.gather(as_record_field(np.array([2, 0]))).column("x").tolist() == [
            3.0,
            1.0,
        ]

    def test_gather_wrong_index_dtype(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema).with_column("x", np.array([1.0, 2.0, 3.0]))
        with pytest.raises(
            TypeError,
            match=(
                r"^indices must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = store.gather(np.array([0.0, 2.0]))

    def test_with_column_wrong_length(self):
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
        )
        store = DataStore(schema).with_column("x", np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            _ = store.with_column("y", np.array([1.0, 2.0, 3.0]))

    def test_with_column_without_rows_axis(self):
        store = DataStore(Schema().column("x", float, None))
        with pytest.raises(TypeError, match="shape mismatch"):
            _ = store.with_column("x", np.array(1.0))

    def test_column_missing_key(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema).with_column("x", np.array([1.0]))
        with pytest.raises(KeyError):
            _ = store.column("nonexistent")

    def test_as_view(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema).with_column("x", np.array([1.0, 2.0]))
        view = store.as_view()
        assert len(view) == 2


class TestDataStorePersistence:
    def test_roundtrip(self):
        schema = Schema().column("x", DType.float64(), None)
        data = np.array([1.0, 2.0, 3.0])
        store = DataStore(schema).with_column("x", data)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.arrow"
            store.to_file(path)
            loaded = DataStore.from_file(path)
            np.testing.assert_array_equal(loaded.column("x"), [1.0, 2.0, 3.0])

    def test_from_file_no_mmap(self):
        schema = Schema().column("x", DType.float64(), None)
        data = np.array([1.0, 2.0, 3.0])
        store = DataStore(schema).with_column("x", data)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.arrow"
            store.to_file(path)
            loaded = DataStore.from_file(path, mmap_threshold=None)
            np.testing.assert_array_equal(loaded.column("x"), [1.0, 2.0, 3.0])

    def test_roundtrip_strided_column(self):
        schema = Schema().column("x", DType.float64(), None)
        data = np.arange(12.0).reshape(4, 3)[:, 0]
        store = DataStore(schema).with_column("x", data)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strided.arrow"
            store.to_file(path)
            loaded = DataStore.from_file(path)
            np.testing.assert_array_equal(loaded.column("x"), [0.0, 3.0, 6.0, 9.0])

    def test_roundtrip_strided_shaped_column(self):
        schema = Schema().column("kp", DType.float64(), (2,))
        data = np.arange(24.0).reshape(4, 6)[:, :2]
        store = DataStore(schema).with_column("kp", data)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strided_shaped.arrow"
            store.to_file(path)
            loaded = DataStore.from_file(path)
            np.testing.assert_array_equal(
                loaded.column("kp"),
                [[0.0, 1.0], [6.0, 7.0], [12.0, 13.0], [18.0, 19.0]],
            )

    def test_roundtrip_column_major_column(self):
        schema = Schema().column("kp", DType.float64(), (2,))
        data = np.arange(8.0).reshape(2, 4).T
        store = DataStore(schema).with_column("kp", data)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "column_major.arrow"
            store.to_file(path)
            loaded = DataStore.from_file(path)
            np.testing.assert_array_equal(
                loaded.column("kp"),
                [[0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0]],
            )

    @pytest.mark.parametrize("shape", [None, (3, 2)])
    def test_from_file_refuses_null_values(
        self, tmp_path: Path, shape: tuple[int, ...] | None
    ):
        n_rows = 1237
        n_values = n_rows * int(np.prod(shape or ()))
        schema = Schema().column("kp", DType.float64(), shape)
        path = tmp_path / "nulls.arrow"
        store = DataStore(schema).with_column("kp", np.ones((n_rows, *(shape or ()))))
        store.to_file(path)
        # The record batch header stores the length and the null count of the
        # values as two adjacent 64-bit integers.
        content = path.read_bytes()
        assert content.count(struct.pack("<qq", n_values, 0)) == 1
        _ = path.write_bytes(
            content.replace(
                struct.pack("<qq", n_values, 0), struct.pack("<qq", n_values, 1)
            )
        )

        for mmap_threshold in (0, None):
            with pytest.raises(ValueError, match="column kp holds null values"):
                _ = DataStore.from_file(path, mmap_threshold=mmap_threshold)
        with pytest.raises(ValueError, match="column kp holds null values"):
            _ = Schema.from_file(path)

    @pytest.mark.parametrize("mmap_threshold", [0, None])
    def test_overwrite_the_file_of_the_store(
        self, tmp_path: Path, mmap_threshold: int | None
    ):
        n = 200_000
        path = tmp_path / "store.arrow"
        schema = Schema().column("x", float, None)
        DataStore(schema).with_column("x", np.arange(float(n))).to_file(path)
        store = DataStore.from_file(path, mmap_threshold=mmap_threshold)
        store.with_extra_metadata({"a": "b"}).to_file(path)
        np.testing.assert_array_equal(store.column("x"), np.arange(float(n)))
        loaded = DataStore.from_file(path)
        np.testing.assert_array_equal(loaded.column("x"), np.arange(float(n)))
        assert loaded.extra_metadata == {"a": "b"}

    @pytest.mark.parametrize(
        "content",
        [
            b"",
            b"abc",
            b"x" * 500,
            b"\x00" * 20 + struct.pack("<i", 5000) + b"ARROW1",
            b"\x00" * 20 + struct.pack("<i", -1) + b"ARROW1",
        ],
        ids=["empty", "short", "text", "long footer", "negative footer"],
    )
    def test_not_an_arrow_file(self, tmp_path: Path, content: bytes):
        path = tmp_path / "other.arrow"
        _ = path.write_bytes(content)
        with pytest.raises(IOError):
            _ = DataStore.from_file(path)
        with pytest.raises(IOError):
            _ = Schema.from_file(path)


class TestDataStoreDerivation:
    def _make_store(self):
        schema = Schema().column("x", DType.float64(), None)
        return DataStore(schema).with_column(
            "x", np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        )

    def test_reorder(self):
        store = self._make_store()
        reordered = store.reorder(np.array([4, 3, 2, 1, 0], dtype=np.int64))
        np.testing.assert_array_equal(
            reordered.column("x"), [50.0, 40.0, 30.0, 20.0, 10.0]
        )

    def test_slice(self):
        store = self._make_store()
        sliced = store.slice(1, 4)
        np.testing.assert_array_equal(sliced.column("x"), [20.0, 30.0, 40.0])

    @pytest.mark.parametrize("bounds", [(4, 2), (-1, 2), (0, 99), (0, 2**70)])
    def test_slice_out_of_bounds(self, bounds: tuple[int, int]):
        with pytest.raises(ValueError):
            _ = self._make_store().slice(*bounds)

    @pytest.mark.parametrize("index", [99, -1])
    def test_index_out_of_bounds(self, index: int):
        store = self._make_store()
        with pytest.raises(ValueError):
            _ = store.gather(np.array([0, index]))
        with pytest.raises(ValueError):
            _ = store.reorder(np.array([0, index]))

    def test_gather(self):
        store = self._make_store()
        gathered = store.gather(np.array([4, 2, 0], dtype=np.int64))
        np.testing.assert_array_equal(gathered.column("x"), [50.0, 30.0, 10.0])

    def test_select_columns(self):
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
        )
        store = (
            DataStore(schema)
            .with_column("x", np.array([1.0]))
            .with_column("y", np.array([2.0]))
        )
        sub = store.select_columns(["x"])
        assert sub.keys() == ["x"]

    def test_select_columns_unknown_raises(self):
        schema = Schema().column("x", DType.float64(), None)
        store = DataStore(schema).with_column("x", np.array([1.0]))
        with pytest.raises(KeyError):
            _ = store.select_columns(["x", "nonexistent"])

    def test_concatenate(self):
        schema = Schema().column("x", DType.float64(), None)
        s1 = DataStore(schema).with_column("x", np.array([1.0, 2.0]))
        s2 = DataStore(schema).with_column("x", np.array([3.0]))
        combined = DataStore.concatenate([s1, s2])
        np.testing.assert_array_equal(combined.column("x"), [1.0, 2.0, 3.0])

    def test_pin_to_memory(self):
        store = self._make_store()
        pinned = store.pin_to_memory()
        np.testing.assert_array_equal(
            pinned.column("x"), [10.0, 20.0, 30.0, 40.0, 50.0]
        )
