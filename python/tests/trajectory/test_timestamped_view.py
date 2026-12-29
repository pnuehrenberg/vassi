import numpy as np
import pytest

from vassi.columnar_store.store import DataStore
from vassi.columnar_store.view import CollectionView
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.view import Instance, SortedTimestampedView, TimestampedView


def make_ts_view(
    timestamps: tuple[float, ...] = (3.0, 1.0, 2.0, 5.0, 4.0),
) -> TimestampedView:
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
    )
    t = np.array(timestamps)
    store = DataStore(schema).with_column("t", t).with_column("x", 10.0 * t)
    return TimestampedView(store.as_view(), schema)


class TestTimestampedView:
    def test_len(self):
        view = make_ts_view()
        assert len(view) == 5

    def test_keys(self):
        view = make_ts_view()
        assert sorted(view.keys()) == ["t", "x"]

    def test_column(self):
        view = make_ts_view()
        np.testing.assert_array_equal(view.column("x"), [30.0, 10.0, 20.0, 50.0, 40.0])

    def test_timestamps(self):
        view = make_ts_view()
        np.testing.assert_array_equal(view.timestamps(), [3.0, 1.0, 2.0, 5.0, 4.0])

    def test_raw_timestamps(self):
        view = make_ts_view()
        np.testing.assert_array_equal(view.raw_timestamps(), [3.0, 1.0, 2.0, 5.0, 4.0])

    def test_timestamp_key(self):
        view = make_ts_view()
        assert view.timestamp_key == "t"

    def test_is_sorted(self):
        view = make_ts_view()
        assert not view.is_sorted()

    def test_as_collection(self):
        view = make_ts_view()
        coll = view.as_collection()
        assert isinstance(coll, CollectionView)
        assert len(coll) == 5

    def test_sort(self):
        view = make_ts_view()
        sorted_view = view.sort()
        assert isinstance(sorted_view, SortedTimestampedView)
        np.testing.assert_array_equal(
            sorted_view.timestamps(), [1.0, 2.0, 3.0, 4.0, 5.0]
        )

    def test_slice(self):
        view = make_ts_view()
        sliced = view.slice(1, 4)
        assert len(sliced) == 3
        assert isinstance(sliced, TimestampedView)

    def test_select_indices(self):
        view = make_ts_view()
        selected = view.select_indices(np.array([0, 2, 4], dtype=np.int64))
        assert len(selected) == 3
        assert isinstance(selected, TimestampedView)

    def test_map_timestamps(self):
        view = make_ts_view()
        transform = TimestampTransform(offset=1.0, scale=2.0)
        mapped = view.map_timestamps(transform)
        expected = (np.array([3.0, 1.0, 2.0, 5.0, 4.0]) - 1.0) * 2.0
        np.testing.assert_array_almost_equal(mapped.timestamps(), expected)

    def test_sort_refuses_a_negative_scale(self):
        mapped = make_ts_view().map_timestamps(TimestampTransform(0.0, -2.0))
        assert mapped.timestamps().tolist() == [-6.0, -2.0, -4.0, -10.0, -8.0]
        with pytest.raises(ValueError) as error:
            _ = mapped.sort()
        assert str(error.value) == (
            "a sorted view requires a timestamp transform with a positive, finite "
            "scale, got -2"
        )

    def test_to_store(self):
        view = make_ts_view()
        store = view.to_store()
        assert isinstance(store, DataStore)
        assert len(store) == 5

    def test_repr(self):
        view = make_ts_view()
        assert "TimestampedView" in repr(view)

    def test_timestamp_transform_none_initially(self):
        view = make_ts_view()
        assert view.timestamp_transform is None

    def test_timestamp_transform_after_map(self):
        view = make_ts_view()
        transform = TimestampTransform(offset=1.0, scale=2.0)
        mapped = view.map_timestamps(transform)
        assert mapped.timestamp_transform is not None
        assert mapped.timestamp_transform == transform


class TestSortedTimestampedView:
    def _make_sorted(self):
        return make_ts_view().sort()

    def test_is_sorted(self):
        view = self._make_sorted()
        assert view.is_sorted()

    def test_sort_is_noop(self):
        view = self._make_sorted()
        resorted = view.sort()
        assert isinstance(resorted, SortedTimestampedView)
        assert len(resorted) == len(view)

    def test_time_range(self):
        view = self._make_sorted()
        start, stop = view.time_range(2.0, 4.0)
        assert start >= 0
        assert stop <= 5

    def test_slice_window(self):
        view = self._make_sorted()
        windowed = view.slice_window(2.0, 4.0)
        assert isinstance(windowed, SortedTimestampedView)
        ts = windowed.timestamps()
        assert all(2.0 <= t <= 4.0 for t in ts)

    def test_as_trajectory(self):
        from vassi.trajectory.trajectory import TrajectoryView

        view = self._make_sorted()
        traj = view.as_trajectory()
        assert isinstance(traj, TrajectoryView)

    def test_as_trajectory_with_timestep(self):
        from vassi.trajectory.trajectory import TrajectoryView

        view = self._make_sorted()
        traj = view.as_trajectory(timestep=1)
        assert isinstance(traj, TrajectoryView)
        assert traj.timestep == 1

    def test_slice_preserves_sorted(self):
        view = self._make_sorted()
        sliced = view.slice(1, 4)
        assert isinstance(sliced, SortedTimestampedView)

    def test_select_indices_downgrades(self):
        view = self._make_sorted()
        selected = view.select_indices(np.array([4, 2, 0], dtype=np.int64))
        assert isinstance(selected, TimestampedView)
        assert not isinstance(selected, SortedTimestampedView)

    def test_repr(self):
        view = self._make_sorted()
        assert "SortedTimestampedView" in repr(view)


class TestCollectionViewMethods:
    def test_select_mask(self):
        view = make_ts_view()
        mask = np.array([True, False, True, False, True])
        result = view.select_mask(mask)
        assert isinstance(result, TimestampedView)
        assert not isinstance(result, SortedTimestampedView)
        assert len(result) == 3

    def test_select_ranges(self):
        view = make_ts_view()
        result = view.select_ranges([(0, 2), (3, 5)])
        assert isinstance(result, TimestampedView)
        assert len(result) == 4

    def test_select_columns(self):
        view = make_ts_view()
        result = view.select_columns(["t"])
        assert isinstance(result, TimestampedView)
        assert result.keys() == ["t"]

    def test_select_columns_keeps_the_timestamp_column(self):
        selected = make_ts_view().select_columns(["x"])
        assert type(selected) is TimestampedView
        assert selected.keys() == ["t", "x"]
        assert selected.sort().timestamps().tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_sorts_nan_after_every_timestamp(self):
        view = make_ts_view((-np.nan, 2.0, np.nan, 1.0))
        assert not view.is_sorted()
        in_order = view.sort()
        np.testing.assert_array_equal(
            in_order.column("x"), [10.0, 20.0, np.nan, np.nan]
        )
        with pytest.raises(ValueError, match="timestamps must be finite, got NaN"):
            _ = in_order.as_trajectory().interpolate(1)

    def test_refuses_negative_rows(self):
        view = make_ts_view()
        with pytest.raises(ValueError, match="^index must not be negative, got -1$"):
            _ = view.instance(-1)
        with pytest.raises(ValueError, match="^start must not be negative, got -1$"):
            _ = view.slice(-1, 2)
        with pytest.raises(ValueError, match="^stop must not be negative, got -2$"):
            _ = view.slice(0, -2)
        with pytest.raises(ValueError, match="ranges must not be negative, got -1$"):
            _ = view.select_ranges([(-1, 2)])

    def test_select_columns_unknown_raises(self):
        view = make_ts_view()
        with pytest.raises(KeyError):
            _ = view.select_columns(["t", "nonexistent"])

    def test_select_mask_on_sorted_downgrades(self):
        view = make_ts_view().sort()
        mask = np.array([True, False, True, False, True])
        result = view.select_mask(mask)
        assert isinstance(result, TimestampedView)
        assert not isinstance(result, SortedTimestampedView)

    def test_select_columns_on_sorted_preserves_self(self):
        view = make_ts_view().sort()
        result = view.select_columns(["t"])
        assert isinstance(result, SortedTimestampedView)

    def test_select_columns_on_sorted_unknown_raises(self):
        view = make_ts_view().sort()
        with pytest.raises(KeyError):
            _ = view.select_columns(["t", "nonexistent"])

    def test_iter_yields_instance(self):
        view = make_ts_view()
        instances = list(view)
        assert len(instances) == 5
        assert all(isinstance(i, Instance) for i in instances)

    def test_iter_on_sorted(self):
        view = make_ts_view().sort()
        instances = list(view)
        assert len(instances) == 5
        assert all(isinstance(i, Instance) for i in instances)

    def test_instance_on_base(self):
        view = make_ts_view()
        inst = view.instance(0)
        assert isinstance(inst, Instance)

    def test_concatenate(self):
        view = make_ts_view()
        v1 = view.slice(0, 2)
        v2 = view.slice(3, 5)
        result = TimestampedView.concatenate([v1, v2])
        assert isinstance(result, DataStore)

    def test_partition_by_downgrades(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("group", int, None)
            .with_timestamp_key("t")
        )
        store = (
            DataStore(schema)
            .with_column("t", np.array([3.0, 1.0, 2.0, 5.0, 4.0]))
            .with_column("x", np.array([30.0, 10.0, 20.0, 50.0, 40.0]))
            .with_column("group", np.array([0, 0, 0, 1, 1]))
        )
        view = TimestampedView(store.as_view(), schema)
        groups = view.partition_by(["group"])
        assert len(groups) == 2
        for keys, group_view in groups:
            assert isinstance(group_view, TimestampedView)
            assert not isinstance(group_view, SortedTimestampedView)
            assert len(keys) == 1

    def test_partition_by_sorted_preserves_self(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("group", int, None)
            .with_timestamp_key("t")
        )
        # Groups must be contiguous for partition_by_sorted.
        # After sorting by timestamp: t=[1,2,3,4,5], group=[0,0,0,1,1].
        store = (
            DataStore(schema)
            .with_column("t", np.array([3.0, 1.0, 2.0, 5.0, 4.0]))
            .with_column("x", np.array([30.0, 10.0, 20.0, 50.0, 40.0]))
            .with_column("group", np.array([0, 0, 0, 1, 1]))
        )
        view = TimestampedView(store.as_view(), schema).sort()
        groups = view.partition_by_sorted(["group"])
        assert len(groups) > 0
        for _key, group_view in groups:
            assert isinstance(group_view, SortedTimestampedView)


class TestTimestampedViewDtypeErrors:
    """A rejected selection array names the parameter and what arrived."""

    def test_select_indices_wrong_dtype(self):
        view = make_ts_view()
        with pytest.raises(
            TypeError,
            match=(
                r"^indices must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = view.select_indices(np.array([0.0, 2.0]))

    def test_select_mask_wrong_dtype(self):
        view = make_ts_view()
        with pytest.raises(
            TypeError,
            match=(
                r"^mask must be a 1-D array of dtype bool, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = view.select_mask(np.array([1, 0, 1, 0, 1], dtype=np.int64))  # pyright: ignore[reportArgumentType]
