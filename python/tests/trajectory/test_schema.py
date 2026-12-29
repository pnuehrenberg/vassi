from pathlib import Path

import numpy as np
import pytest

from vassi.columnar_store import DTypeError
from vassi.columnar_store import Schema as StoreSchema
from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema


class TestSchema:
    def test_empty(self):
        schema = Schema()
        assert schema.keys() == []
        assert schema.timestamp_key is None

    def test_inherits_column(self):
        schema = Schema().column("x", float, None)
        assert schema.keys() == ["x"]
        assert isinstance(schema, Schema)  # not bare columnar_store.Schema

    def test_with_timestamp_key(self):
        schema = Schema().column("t", float, None).with_timestamp_key("t")
        assert schema.timestamp_key == "t"

    def test_with_identity_key(self):
        schema = Schema().column("id", int, None).with_identity_key("id")
        assert schema.identity_key == "id"

    def test_with_group_key(self):
        schema = Schema().column("g", int, None).with_group_key("g")
        assert schema.group_key == "g"

    def test_with_timestep_int(self):
        schema = (
            Schema().column("t", float, None).with_timestamp_key("t").with_timestep(1)
        )
        assert schema.timestep == 1
        assert isinstance(schema.timestep, int)

    def test_with_timestep_float(self):
        schema = (
            Schema().column("t", float, None).with_timestamp_key("t").with_timestep(0.1)
        )
        assert schema.timestep == pytest.approx(0.1)

    def test_select_keys_preserves_type(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .with_timestamp_key("t")
        )
        sub = schema.select_keys(["t"])
        assert isinstance(sub, Schema)
        assert sub.timestamp_key == "t"

    def test_select_keys_drops_missing_metadata(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .with_timestamp_key("t")
        )
        sub = schema.select_keys(["x"])
        assert sub.timestamp_key is None

    def test_isinstance_store_schema(self):
        schema = Schema()
        assert isinstance(schema, StoreSchema)

    def test_from_store_schema(self):
        store_schema = StoreSchema().column("x", float, None)
        schema = Schema.from_store_schema(store_schema)
        assert schema.keys() == ["x"]
        assert isinstance(schema, Schema)

    @pytest.mark.parametrize(("dtype", "shape"), [(int, None), (float, (2,))])
    def test_timestamp_key_needs_a_scalar_float_column(
        self, dtype: type[int] | type[float], shape: tuple[int, ...] | None
    ):
        schema = Schema().column("x", dtype, shape)
        with pytest.raises(ValueError) as error:
            _ = schema.with_timestamp_key("x")
        assert str(error.value) == "timestamp column 'x' must be a scalar float column"

    def test_dtype_error_is_value_error_subclass(self):
        assert issubclass(DTypeError, ValueError)

    def test_with_identity_key_non_discrete_raises_dtype_error(self):
        schema = Schema().column("phase", float, None)
        with pytest.raises(DTypeError) as excinfo:
            _ = schema.with_identity_key("phase")
        message = str(excinfo.value)
        assert "phase" in message
        assert "FloatDType" in message

    def test_with_group_key_non_discrete_raises_dtype_error(self):
        schema = Schema().column("phase", float, None)
        with pytest.raises(DTypeError):
            _ = schema.with_group_key("phase")

    def test_refuses_a_negative_number_in_a_shape(self):
        message = "^a length in shape must not be negative, got -1$"
        with pytest.raises(ValueError, match=message):
            _ = Schema().column("x", float, (2, -1))

    @pytest.mark.parametrize("whole", [1, 2, 40])
    def test_a_whole_float_timestep_is_an_int(self, whole: int):
        schema = Schema().column("t", float, None).with_timestamp_key("t")
        declared = schema.with_timestep(float(whole))
        assert declared.timestep == whole
        assert isinstance(declared.timestep, int)
        assert declared == schema.with_timestep(whole)
        assert repr(declared) == repr(schema.with_timestep(whole))
        assert declared.extra_metadata["timestep_int"] == str(whole)

    @pytest.mark.parametrize("timestep", [0, -1, 0.0, -0.5, float("nan"), float("inf")])
    def test_refuses_a_timestep_that_is_not_positive_and_finite(
        self, timestep: int | float
    ):
        schema = Schema().column("t", float, None).with_timestamp_key("t")
        with pytest.raises(ValueError, match="timestep must be positive and finite"):
            _ = schema.with_timestep(timestep)

    def test_timestep_requires_timestamp_key(self):
        with pytest.raises(ValueError):
            _ = Schema().column("x", float, None).with_timestep(1)

    def test_validate_timestamps(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .with_timestamp_key("t")
        )
        store = (
            DataStore(schema)
            .with_column("t", np.array([1.0, 2.0, 3.0]))
            .with_column("x", np.array([10.0, 20.0, 30.0]))
        )
        schema.validate_timestamps(store)  # should not raise

    @pytest.mark.parametrize("repeated", [[0.0, 1.0, 1.0], [0.0, 1.0, -0.0]])
    def test_validate_timestamps_reads_a_strided_column(self, repeated: list[float]):
        schema = Schema().column("t", float, None).with_timestamp_key("t")

        def store(timestamps: list[float]) -> DataStore:
            table = np.column_stack([timestamps, timestamps])
            return DataStore(schema).with_column("t", table[:, 0])

        schema.validate_timestamps(store([0.0, 1.0, 2.0]))
        with pytest.raises(ValueError, match="have the same timestamp"):
            schema.validate_timestamps(store(repeated))

    def test_repr(self):
        schema = Schema().column("t", float, None).with_timestamp_key("t")
        r = repr(schema)
        assert "Schema" in r
        assert "timestamp_key" in r

    def test_eq(self):
        a = Schema().column("t", float, None).with_timestamp_key("t")
        b = Schema().column("t", float, None).with_timestamp_key("t")
        assert a == b

    def test_neq(self):
        a = Schema().column("t", float, None).with_timestamp_key("t")
        b = Schema().column("t", float, None)
        assert a != b

    def test_from_file_recovers_full_metadata(self, tmp_path: Path):
        """Schema.from_file must recover columns and trajectory metadata
        (timestamp_key, identity_key, group_key, timestep) from an Arrow
        IPC file without going through DataStore.from_file first."""
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("id", int, None)
            .column("g", int, None)
            .with_timestamp_key("t")
            .with_identity_key("id")
            .with_group_key("g")
            .with_timestep(0.5)
        )
        store = (
            DataStore(schema)
            .with_column("t", np.array([0.0, 0.5, 1.0], dtype=np.float64))
            .with_column("x", np.array([10.0, 20.0, 30.0], dtype=np.float64))
            .with_column("id", np.array([1, 1, 1], dtype=np.int64))
            .with_column("g", np.array([0, 0, 0], dtype=np.int64))
        )
        path = tmp_path / "trajectory_schema.arrow"
        store.to_file(path)

        loaded = Schema.from_file(path)
        assert isinstance(loaded, Schema)
        assert sorted(loaded.keys()) == ["g", "id", "t", "x"]
        assert loaded.timestamp_key == "t"
        assert loaded.identity_key == "id"
        assert loaded.group_key == "g"
        assert loaded.timestep == pytest.approx(0.5)
        assert loaded == schema

    def test_from_file_preserves_user_metadata(self, tmp_path: Path):
        """Arbitrary user keys in extra_metadata must survive
        trajectory.Schema.from_file alongside the trajectory keys,
        so the loaded schema can re-seed a DataStore without losing
        custom metadata."""
        schema = (
            Schema().column("t", float, None).with_timestamp_key("t").with_timestep(1)
        )
        store = (
            DataStore(schema)
            .with_column("t", np.array([0.0, 1.0, 2.0], dtype=np.float64))
            .with_extra_metadata(
                {
                    **schema.extra_metadata,
                    "dataset_id": "calms21_task1",
                }
            )
        )
        path = tmp_path / "user_meta.arrow"
        store.to_file(path)

        loaded = Schema.from_file(path)
        # Round-tripping through DataStore must carry the user key through.
        rebuilt = DataStore(loaded).with_column(
            "t", np.array([0.0, 1.0, 2.0], dtype=np.float64)
        )
        assert rebuilt.extra_metadata.get("dataset_id") == "calms21_task1"
        assert rebuilt.extra_metadata.get("timestamp_key") == "t"

    def test_from_file_preserves_int_timestep(self, tmp_path: Path):
        schema = (
            Schema().column("t", float, None).with_timestamp_key("t").with_timestep(2)
        )
        store = DataStore(schema).with_column(
            "t", np.array([0.0, 2.0, 4.0], dtype=np.float64)
        )
        path = tmp_path / "int_timestep.arrow"
        store.to_file(path)

        loaded = Schema.from_file(path)
        assert loaded.timestep == 2
        assert isinstance(loaded.timestep, int)
