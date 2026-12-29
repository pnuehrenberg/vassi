import tempfile
from pathlib import Path

import numpy as np
import pytest

from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.view import TimestampedView


def test_full_workflow(trajectory_schema: Schema, trajectory_store: DataStore):
    """Schema -> store -> sort -> trajectory -> interpolate -> quantize."""
    ts_view = TimestampedView(trajectory_store.as_view(), trajectory_schema)
    sorted_view = ts_view.sort()
    traj = sorted_view.as_trajectory()
    complete = traj.interpolate()
    quantized = complete.map_timestamps_to_grid().try_quantize()

    assert quantized.is_quantized()
    assert len(quantized) >= len(traj)

    # Access by timestamp
    inst = quantized.at(quantized.start_timestamp)
    assert inst.get("x") == 10.0


def test_persistence_roundtrip(trajectory_schema: Schema, trajectory_store: DataStore):
    """Save -> load -> wrap in TimestampedView."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "traj.arrow"
        trajectory_store.to_file(path)
        loaded = DataStore.from_file(path)

        ts_view = TimestampedView(loaded.as_view(), trajectory_schema)
        sorted_view = ts_view.sort()
        np.testing.assert_array_equal(
            sorted_view.timestamps(), [1.0, 2.0, 3.0, 5.0, 6.0]
        )


def test_schema_metadata_survives_ipc_roundtrip():
    """Trajectory Schema metadata (timestamp_key, identity_key, group_key,
    timestep) must be recoverable from a freshly loaded DataStore, without the
    original in-memory Schema."""
    schema = (
        Schema()
        .column("timestamp", float, None)
        .column("x", float, None)
        .column("identity", int, None)
        .column("group", int, None)
        .with_timestamp_key("timestamp")
        .with_identity_key("identity")
        .with_group_key("group")
        .with_timestep(1)
    )
    store = (
        DataStore(schema)
        .with_column("timestamp", np.array([1.0, 2.0, 3.0]))
        .with_column("x", np.array([10.0, 20.0, 30.0]))
        .with_column("identity", np.array([1, 1, 1], dtype=np.int64))
        .with_column("group", np.array([0, 0, 0], dtype=np.int64))
    )

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "roundtrip.arrow"
        store.to_file(path)

        loaded = DataStore.from_file(path)

        # Metadata must be written into extra_metadata by DataStore(schema)
        # construction so it survives the IPC write.
        assert loaded.extra_metadata["timestamp_key"] == "timestamp"
        assert loaded.extra_metadata["identity_key"] == "identity"
        assert loaded.extra_metadata["group_key"] == "group"
        assert loaded.extra_metadata["timestep_int"] == "1"
        assert "timestep_float" not in loaded.extra_metadata

        # Reconstruct a trajectory Schema without touching the original.
        reconstructed = Schema.from_store(loaded)
        assert reconstructed.timestamp_key == "timestamp"
        assert reconstructed.identity_key == "identity"
        assert reconstructed.group_key == "group"
        assert reconstructed.timestep == 1

        # And the reconstructed Schema must wrap a TimestampedView successfully.
        ts_view = TimestampedView(loaded.as_view(), reconstructed)
        np.testing.assert_array_equal(ts_view.column("x"), [10.0, 20.0, 30.0])


def test_schema_extra_metadata_property_reflects_trajectory_fields():
    """Schema.extra_metadata exposes the trajectory metadata dict that would
    be persisted to disk."""
    schema = (
        Schema()
        .column("t", float, None)
        .column("id", int, None)
        .with_timestamp_key("t")
        .with_identity_key("id")
        .with_timestep(0.5)
    )
    assert schema.extra_metadata == {
        "timestamp_key": "t",
        "identity_key": "id",
        "timestep_float": "0.5",
    }


def test_datastore_schema_getter_preserves_extra_metadata():
    """``DataStore(store.schema)`` must roundtrip extra_metadata so users
    who reuse store.schema for derivations don't silently lose subclass
    metadata."""
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
        .with_timestep(1)
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([1.0, 2.0, 3.0]))
        .with_column("x", np.array([10.0, 20.0, 30.0]))
    )
    # Round-tripping through store.schema must preserve metadata.
    derived = (
        DataStore(store.schema)
        .with_column("t", np.array([4.0]))
        .with_column("x", np.array([40.0]))
    )
    assert derived.extra_metadata == store.extra_metadata


def test_timestamped_view_schema_preserves_extra_metadata():
    """``TimestampedView.schema`` must return a trajectory Schema whose
    parent carries the trajectory metadata, so that ``DataStore(ts.schema)``
    roundtrips correctly."""
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
        .with_timestep(1)
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([1.0, 2.0, 3.0]))
        .with_column("x", np.array([10.0, 20.0, 30.0]))
    )
    ts = TimestampedView(store.as_view(), schema)
    derived = (
        DataStore(ts.schema)
        .with_column("t", np.array([4.0]))
        .with_column("x", np.array([40.0]))
    )
    assert derived.extra_metadata["timestamp_key"] == "t"
    assert derived.extra_metadata == store.extra_metadata


def gappy_store(schema: Schema) -> DataStore:
    """Rows at 0, 2 and 6 with a label of the user in the metadata."""
    return (
        DataStore(schema)
        .with_column("t", np.array([0.0, 2.0, 6.0]))
        .with_column("x", np.array([0.0, 20.0, 60.0]))
        .with_extra_metadata({**schema.extra_metadata, "lab": "a"})
    )


@pytest.mark.parametrize("declared", [2, 2.0])
@pytest.mark.parametrize("timestep", [1, 0.5, None])
def test_resampled_rows_keep_their_metadata(
    tmp_path: Path, declared: int | float, timestep: int | float | None
):
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
        .with_timestep(declared)
    )
    trajectory = (
        TimestampedView(gappy_store(schema).as_view(), schema).sort().as_trajectory()
    )
    filled = trajectory.interpolate(timestep)
    path = tmp_path / "filled.arrow"
    filled.to_store().to_file(path)

    loaded = DataStore.from_file(path)
    assert loaded.extra_metadata["lab"] == "a"
    restored = Schema.from_store(loaded)
    assert restored == Schema.from_file(path)
    assert restored.timestamp_key == "t"
    assert restored.timestep == filled.timestep
    assert type(restored.timestep) is type(filled.timestep)
    reloaded = TimestampedView(loaded.as_view(), restored).sort().as_trajectory()
    assert reloaded.is_complete()
    assert reloaded.interpolate().timestamps().tolist() == filled.timestamps().tolist()

    sampled = trajectory.sample(np.array([1.0, 3.0])).to_store()
    assert sampled.extra_metadata == trajectory.to_store().extra_metadata


def test_quantized_rows_keep_the_raw_timestep_in_their_metadata():
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
        .with_timestep(2)
    )
    trajectory = (
        TimestampedView(gappy_store(schema).as_view(), schema).sort().as_trajectory()
    )
    assert Schema.from_store(trajectory.quantize().to_store()).timestep == 1
    halved = trajectory.map_timestamps(TimestampTransform(0.0, 0.5)).quantize()
    assert halved.timestep == 1
    assert halved.raw_timestamps().tolist() == [0.0, 2.0, 4.0, 6.0]
    assert Schema.from_store(halved.to_store()).timestep == 2


def test_only_a_passed_timestep_is_declared_where_the_schema_has_none():
    schema = (
        Schema().column("t", float, None).column("x", float, None)
    ).with_timestamp_key("t")
    store = gappy_store(schema)
    trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
    metadata = {"timestamp_key": "t", "lab": "a"}
    for inferred in (trajectory.interpolate(), trajectory.quantize()):
        assert inferred.schema == schema
        assert inferred.to_store().extra_metadata == metadata
    passed = trajectory.interpolate(0.5)
    assert passed.schema == schema.with_timestep(0.5)
    assert passed.to_store().extra_metadata == {**metadata, "timestep_float": "0.5"}


@pytest.mark.parametrize("declared", [None, 2])
@pytest.mark.parametrize("passed", [1, 0.5])
def test_a_passed_timestep_survives_a_file(
    tmp_path: Path, declared: int | None, passed: int | float
):
    schema = (
        Schema().column("t", float, None).column("x", float, None)
    ).with_timestamp_key("t")
    if declared is not None:
        schema = schema.with_timestep(declared)
    rows = np.arange(5.0) * passed
    store = DataStore(schema).with_column("t", rows).with_column("x", 10.0 * rows)
    trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory(passed)
    views: list[TimestampedView] = [trajectory, trajectory.interpolate()]
    if passed == 1:
        views.append(trajectory.quantize())
    for view in views:
        path = tmp_path / "rows.arrow"
        view.to_store().to_file(path)
        loaded = DataStore.from_file(path)
        assert Schema.from_file(path) == view.schema == schema.with_timestep(passed)
        for restored in (Schema.from_store(loaded), view.schema):
            again = TimestampedView(loaded.as_view(), restored).sort().as_trajectory()
            assert again.timestep == passed
            assert again.interpolate().timestamps().tolist() == rows.tolist()


def test_a_store_describes_the_columns_and_the_schema_of_its_view():
    columns = Schema().column("t", float, None).column("id", int, None)
    schema = (
        columns.with_timestamp_key("t").with_identity_key("id").with_group_key("id")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 1.0, 3.0]))
        .with_column("id", np.full(3, 4))
        .with_extra_metadata({**schema.extra_metadata, "lab": "a"})
    )
    view = TimestampedView(store.as_view(), schema)
    trajectory = view.sort().as_trajectory()
    times = trajectory.select_columns(["t"])
    without_id = {"timestamp_key": "t", "lab": "a"}
    for narrowed in (
        view.select_columns([]).to_store(),
        times.to_store(),
        times.interpolate().to_store(),
        times.sample(np.array([0.5])).to_store(),
        TimestampedView.concatenate([times, times]),
    ):
        assert narrowed.keys() == ["t"]
        assert narrowed.extra_metadata == without_id
        assert Schema.from_store(narrowed).timestamp_key == "t"
    assert trajectory.to_store().extra_metadata == store.extra_metadata

    only_time = columns.with_timestamp_key("t")
    renamed = TimestampedView(store.as_view(), only_time).to_store()
    assert renamed.extra_metadata == without_id


@pytest.mark.parametrize(
    ("timesteps", "declared"),
    [
        ((1, 0.5), None),
        ((0.5, 1), None),
        ((1, None), None),
        ((None, 1), None),
        ((None, None), None),
        ((1, 1, 0.5), None),
        ((1, 1), 1),
        ((1, 1.0), 1),
    ],
)
def test_joined_rows_declare_a_timestep_that_all_views_declare(
    timesteps: tuple[int | float | None, ...], declared: int | None
):
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .column("id", int, None)
        .with_timestamp_key("t")
        .with_identity_key("id")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 0.5, 1.0]))
        .with_column("x", np.array([0.0, 5.0, 10.0]))
        .with_column("id", np.full(3, 4))
        .with_extra_metadata({**schema.extra_metadata, "lab": "a"})
    )
    rows = TimestampedView(store.as_view(), schema).sort()
    views: list[TimestampedView] = [rows.as_trajectory(step) for step in timesteps]
    joined = TimestampedView.concatenate(views)
    expected = schema if declared is None else schema.with_timestep(declared)
    assert Schema.from_store(joined) == expected
    assert joined.extra_metadata == {**expected.extra_metadata, "lab": "a"}
    assert joined.as_view().column("t").tolist() == [0.0, 0.5, 1.0] * len(views)


def test_columnar_store_interop(trajectory_schema: Schema, trajectory_store: DataStore):
    """A TimestampedView is made from a CollectionView and converted back."""
    from vassi.columnar_store.view import CollectionView

    view = trajectory_store.as_view()
    assert isinstance(view, CollectionView)

    ts_view = TimestampedView(view, trajectory_schema)
    coll = ts_view.as_collection()
    assert isinstance(coll, CollectionView)
    assert len(coll) == 5


def test_nd_column_interpolation():
    """N-D columns interpolate element-wise."""
    schema = (
        Schema()
        .column("t", float, None)
        .column("kp", float, (3, 2))
        .with_timestamp_key("t")
    )
    kp_data = np.zeros((3, 3, 2))
    kp_data[0] = [[0, 0], [0, 0], [0, 0]]
    kp_data[1] = [[1, 1], [1, 1], [1, 1]]
    kp_data[2] = [[2, 2], [2, 2], [2, 2]]

    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 2.0, 4.0]))
        .with_column("kp", kp_data)
    )

    ts_view = TimestampedView(store.as_view(), schema)
    traj = ts_view.sort().as_trajectory()
    complete = traj.interpolate()
    assert len(complete) == 5  # t=0,1,2,3,4
    assert complete.column("kp").shape == (5, 3, 2)
