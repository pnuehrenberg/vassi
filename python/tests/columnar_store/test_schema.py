from pathlib import Path

import numpy as np
import pytest

from vassi.columnar_store import Schema
from vassi.columnar_store.dtype import DType, FloatDType, IntDType
from vassi.columnar_store.store import DataStore


class TestSchema:
    def test_empty(self):
        schema = Schema()
        assert schema.keys() == []

    def test_add_columns(self):
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
        )
        assert sorted(schema.keys()) == ["x", "y"]

    def test_shape_scalar_none(self):
        schema = Schema().column("x", DType.float64(), None)
        assert schema.shape_for("x") == ()

    def test_shape_scalar_empty_tuple(self):
        schema = Schema().column("x", DType.float64(), ())
        assert schema.shape_for("x") == ()

    def test_shape_fixed(self):
        schema = Schema().column("x", DType.float64(), (3, 2))
        assert schema.shape_for("x") == (3, 2)

    def test_dtype_for(self):
        schema = Schema().column("x", DType.float64(), None)
        assert schema.dtype_for("x") == FloatDType()

    def test_dtype_for_missing_raises(self):
        schema = Schema()
        with pytest.raises(KeyError):
            _ = schema.dtype_for("x")

    def test_shape_for_missing_raises(self):
        schema = Schema()
        with pytest.raises(KeyError):
            _ = schema.shape_for("x")

    def test_select_keys_unknown_raises(self):
        schema = Schema().column("x", DType.float64(), None)
        with pytest.raises(KeyError):
            _ = schema.select_keys(["x", "nonexistent"])

    def test_select_keys(self):
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
        )
        sub = schema.select_keys(["x"])
        assert sub.keys() == ["x"]

    def test_is_superset_of(self):
        small = Schema().column("x", DType.float64(), None)
        big = (
            Schema()
            .column("x", DType.float64(), None)
            .column("y", DType.float64(), None)
        )
        assert big.is_superset_of(small)
        assert not small.is_superset_of(big)

    def test_duplicate_column_raises(self):
        with pytest.raises(ValueError):
            _ = (
                Schema()
                .column("x", DType.float64(), None)
                .column("x", DType.int64(), None)
            )

    def test_repr(self):
        schema = Schema().column("x", DType.float64(), None)
        assert "Schema" in repr(schema)

    def test_dtype_builtin_float(self):
        """Accept Python float as dtype shorthand."""
        schema = Schema().column("x", float, None)
        assert schema.dtype_for("x") == FloatDType()

    def test_dtype_builtin_int(self):
        """Accept Python int as dtype shorthand."""
        schema = Schema().column("id", int, None)
        assert schema.dtype_for("id") == IntDType()

    def test_dtype_class_float(self):
        """Accept FloatDType class (not instance) as dtype."""
        schema = Schema().column("x", FloatDType, None)
        assert schema.dtype_for("x") == FloatDType()

    def test_dtype_class_int(self):
        """Accept IntDType class (not instance) as dtype."""
        schema = Schema().column("id", IntDType, None)
        assert schema.dtype_for("id") == IntDType()

    def test_dtype_invalid_type_raises(self):
        """Reject invalid dtype."""
        with pytest.raises(TypeError):
            _ = Schema().column("x", str, None)  # pyright: ignore[reportArgumentType]

    def test_buffer_scalar(self):
        schema = Schema().column("x", float, None)
        buf = schema.buffer("x", 100)
        assert buf.shape == (100,)
        assert buf.trailing_shape == ()
        assert buf.remaining == 100

    def test_buffer_nd(self):
        schema = Schema().column("kp", float, (7, 2))
        buf = schema.buffer("kp", 50)
        assert buf.shape == (50, 7, 2)
        assert buf.trailing_shape == (7, 2)

    def test_buffer_categorical(self):
        from vassi.columnar_store.dtype import CategoricalDType

        schema = Schema().column("label", DType.categorical(["a", "b"]), None)
        buf = schema.buffer("label", 10)
        assert buf.shape == (10,)
        assert isinstance(buf.dtype, CategoricalDType)

    def test_buffer_int(self):
        schema = Schema().column("id", int, None)
        buf = schema.buffer("id", 5)
        assert buf.shape == (5,)
        assert isinstance(buf.dtype, IntDType)

    def test_buffer_unknown_key(self):
        schema = Schema().column("x", float, None)
        with pytest.raises(KeyError):
            _ = schema.buffer("nonexistent", 10)

    def test_buffer_with_mmap(self):
        schema = Schema().column("x", float, None)
        buf = schema.buffer("x", 1000, mmap_threshold=1)
        assert buf.shape == (1000,)

    def test_buffer_with_scratch_dir(self, tmp_path: Path):
        schema = Schema().column("x", float, None)
        buf = schema.buffer("x", 1000, mmap_threshold=1, scratch_dir=tmp_path)
        assert buf.shape == (1000,)

    def test_is_subclassable(self):
        """``vassi.trajectory.Schema`` is a subclass."""
        assert hasattr(Schema, "__init__")

    def test_from_file_roundtrip(self, tmp_path: Path):
        """Schema.from_file recovers the column schema without loading data."""
        schema = (
            Schema()
            .column("x", DType.float64(), None)
            .column("id", DType.int64(), None)
            .column("keypoints", DType.float64(), (3, 2))
        )
        store = (
            DataStore(schema)
            .with_column("x", np.array([1.0, 2.0, 3.0], dtype=np.float64))
            .with_column("id", np.array([10, 20, 30], dtype=np.int64))
            .with_column(
                "keypoints",
                np.arange(18, dtype=np.float64).reshape(3, 3, 2),
            )
        )
        path = tmp_path / "schema_from_file.arrow"
        store.to_file(path)

        loaded = Schema.from_file(path)
        assert sorted(loaded.keys()) == ["id", "keypoints", "x"]
        assert loaded.dtype_for("x") == FloatDType()
        assert loaded.dtype_for("id") == IntDType()
        assert loaded.shape_for("keypoints") == (3, 2)
        assert loaded.shape_for("x") == ()

    def test_from_file_preserves_extra_metadata(self, tmp_path: Path):
        """Schema-level extra_metadata must survive the Schema.from_file path
        so subclass metadata (e.g. trajectory keys) round-trips via
        DataStore(loaded_schema)."""
        schema = Schema().column("x", DType.float64(), None)
        store = (
            DataStore(schema)
            .with_column("x", np.array([1.0, 2.0], dtype=np.float64))
            .with_extra_metadata({"foo": "bar"})
        )

        path = tmp_path / "schema_with_meta.arrow"
        store.to_file(path)

        loaded = Schema.from_file(path)
        rebuilt_store = DataStore(loaded).with_column(
            "x", np.array([1.0, 2.0], dtype=np.float64)
        )
        assert rebuilt_store.extra_metadata == {"foo": "bar"}


class TestSchemaEquality:
    """`Schema.__eq__` compares structurally on column names, dtypes, and
    shapes; extra_metadata is intentionally excluded from the comparison
    (it is store-level state, not part of the column schema contract)."""

    def test_equal_schemas(self):
        a = Schema().column("x", DType.float64(), None).column("g", DType.int64(), None)
        b = Schema().column("x", DType.float64(), None).column("g", DType.int64(), None)
        assert a == b
        assert not (a != b)

    def test_different_column_names(self):
        a = Schema().column("x", DType.float64(), None)
        b = Schema().column("y", DType.float64(), None)
        assert a != b

    def test_different_dtypes(self):
        a = Schema().column("x", DType.float64(), None)
        b = Schema().column("x", DType.int64(), None)
        assert a != b

    def test_different_shapes(self):
        a = Schema().column("kp", DType.float64(), (3, 2))
        b = Schema().column("kp", DType.float64(), (2, 3))
        assert a != b

    def test_empty_schemas_equal(self):
        assert Schema() == Schema()

    def test_against_non_schema(self):
        schema = Schema().column("x", DType.float64(), None)
        assert schema != "not a schema"
        assert schema != 42
        assert schema != None  # noqa: E711

    def test_equality_ignores_extra_metadata(self, tmp_path: Path):
        """extra_metadata is store-level, not part of the schema contract.

        Loading a file's schema (which carries extra_metadata) and comparing
        against the in-memory schema (no metadata) must still compare equal."""
        schema = Schema().column("x", DType.float64(), None)
        store = (
            DataStore(schema)
            .with_column("x", np.array([1.0, 2.0], dtype=np.float64))
            .with_extra_metadata({"foo": "bar"})
        )
        path = tmp_path / "schema_eq_meta.arrow"
        store.to_file(path)
        loaded = Schema.from_file(path)
        assert loaded == schema
