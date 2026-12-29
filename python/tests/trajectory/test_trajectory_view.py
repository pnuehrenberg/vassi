from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from tests._columns import as_record_field
from tests.trajectory.conftest import make_trajectory
from vassi.columnar_store.dtype import CategoricalDType, DType
from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.trajectory import (
    CompleteTrajectoryView,
    QuantizedTrajectoryView,
    TrajectoryView,
)
from vassi.trajectory.view import Instance, SortedTimestampedView, TimestampedView


def as_sorted_view(trajectory: TrajectoryView) -> SortedTimestampedView:
    """Rewrap the rows of a trajectory as a sorted view."""
    return TimestampedView(trajectory.to_store().as_view(), trajectory.schema).sort()


@pytest.fixture(params=["sorted", "trajectory", "complete", "quantized"])
def sorted_view(request: pytest.FixtureRequest) -> SortedTimestampedView:
    """Rows at 1, 2, 3 and 4 as a view of each class that is sorted."""
    trajectory = make_trajectory([1.0, 2.0, 3.0, 4.0])
    views = {
        "sorted": as_sorted_view(trajectory),
        "trajectory": trajectory,
        "complete": trajectory.interpolate(),
        "quantized": trajectory.quantize(),
    }
    return views[request.param]


class TestTrajectoryView:
    def test_len(self):
        traj = make_trajectory()
        assert len(traj) == 4

    def test_is_complete(self):
        traj = make_trajectory()
        assert not traj.is_complete()  # gap at t=3

    def test_is_quantized(self):
        traj = make_trajectory()
        assert not traj.is_quantized()

    def test_timestep(self):
        traj = make_trajectory()
        ts = traj.timestep
        assert ts == pytest.approx(1.0)

    @pytest.mark.parametrize("first", [0, 8_991_000])
    def test_infers_the_timestep_of_an_uneven_rate(self, first: int):
        timestamps = (first + np.arange(900)) / 29.97
        trajectory = make_trajectory(timestamps.tolist())
        assert trajectory.timestep == pytest.approx(1 / 29.97, rel=1e-12)
        assert trajectory.is_complete()
        gappy = make_trajectory(np.delete(timestamps, slice(300, 500)).tolist())
        assert not gappy.is_complete()
        quantized = gappy.interpolate().map_timestamps_to_grid().try_quantize()
        assert (quantized.start_timestamp, quantized.end_timestamp) == (0, 899)

    def test_timestep_of_timestamps_without_a_common_one(self):
        timestamps = np.round(np.arange(901) / 30, 8)
        timestamps[450] += 0.01
        trajectory = make_trajectory(timestamps.tolist())
        message = (
            "timestamps have no common timestep; declare one in the schema or pass one"
        )
        with pytest.raises(ValueError, match=message):
            _ = trajectory.timestep
        with pytest.raises(ValueError, match=message):
            _ = trajectory.interpolated_length()

    def test_interpolated_length(self):
        traj = make_trajectory()
        length = traj.interpolated_length()
        assert length == 5  # t=1,2,3,4,5

    def test_instance(self):
        traj = make_trajectory()
        inst = traj.instance(0)
        assert isinstance(inst, Instance)
        assert inst.get("x") == 10.0

    def test_iter(self):
        traj = make_trajectory()
        instances = list(traj)
        assert len(instances) == 4
        assert all(isinstance(i, Instance) for i in instances)

    def test_interpolate(self):
        traj = make_trajectory()
        complete = traj.interpolate()
        assert isinstance(complete, CompleteTrajectoryView)
        assert complete.is_complete()
        assert len(complete) == 5  # filled gap at t=3

    def test_interpolate_refuses_a_large_fill_at_an_inferred_timestep(self):
        timestamps = np.round(np.arange(3001) / 30, 6)
        timestamps[450] += 0.01
        trajectory = make_trajectory(timestamps.tolist())
        message = (
            "filling 3001 rows at the inferred timestep 1e-6 gives 100000000 rows and "
            "adds more than 1 GiB; declare the timestep in the schema or pass one"
        )
        with pytest.raises(ValueError) as error:
            _ = trajectory.interpolate()
        assert str(error.value) == message
        assert len(trajectory.interpolate(1 / 30)) == 3001

    def test_fills_gaps_of_timestamps_rounded_to_microseconds(self):
        timestamps = np.round(np.arange(3001) / 30, 6)
        gappy = make_trajectory(np.delete(timestamps, slice(300, 500)).tolist())
        assert gappy.timestep == 1 / 30
        assert len(gappy.interpolate()) == 3001

    def test_imprecise_timestep_message(self):
        trajectory = make_trajectory((np.arange(100_000) / 30).tolist())
        message = (
            r"timestep 0\.033333 is not precise enough for timestamps spaced by "
            r"0\.0333333333333\d*: the number of steps differs"
        )
        with pytest.raises(ValueError, match=message):
            _ = trajectory.interpolate(0.033333)

    @pytest.mark.parametrize(
        ("rate", "rows", "timestep"),
        [(30, 100_000, 0.033333), (0.03, 1_000_000, 33.3333)],
    )
    def test_refuses_an_imprecise_timestep_after_a_long_gap(
        self, rate: float, rows: int, timestep: float
    ):
        trajectory = make_trajectory([row / rate for row in (0, 1, 2, rows)])
        for call in (trajectory.interpolated_length, trajectory.interpolate):
            with pytest.raises(ValueError, match="is not precise enough"):
                _ = call(timestep)
        assert trajectory.interpolated_length(1 / rate) == rows + 1

    @pytest.mark.parametrize("timestep", [None, 1])
    @pytest.mark.parametrize(
        "timestamps",
        [[0, 1, np.nan, 3], [0.1, 0.25, 0.7, np.nan], [0, 1, np.inf], [-np.inf, 0, 1]],
    )
    def test_names_a_timestamp_that_is_not_finite(
        self, timestamps: list[float], timestep: int | None
    ):
        trajectory = make_trajectory(timestamps, x=[0.0] * len(timestamps))
        bad = next(t for t in timestamps if not np.isfinite(t))
        message = "timestamps must be finite, got " + (
            "NaN" if np.isnan(bad) else f"{bad}"
        )
        for call in (trajectory.interpolated_length, trajectory.interpolate):
            with pytest.raises(ValueError) as error:
                _ = call(timestep)
            assert str(error.value) == message
        with pytest.raises(ValueError, match=message):
            _ = trajectory.quantize()

    @pytest.mark.parametrize(
        ("timestamps", "kept"),
        [
            ([0, 0, 1, 2], [1, 2, 3]),
            ([0, 1, 1, 2], [0, 2, 3]),
            ([0, 1, 2, 2], [0, 1, 3]),
            ([0, 0, 2, 2], [1, 3]),
            ([0, 1, 1, 1], [0, 3]),
            ([5, 5, 5, 5], [3]),
        ],
    )
    def test_keeps_the_last_of_the_rows_that_share_a_timestamp(
        self, timestamps: list[int], kept: list[int]
    ):
        rows = np.arange(4)
        columns: dict[
            str, NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]
        ] = {
            "t": np.array(timestamps, dtype=np.float64),
            "x": 10.0 * rows.astype(np.float64),
            "point": np.array([rows, 10 * rows], dtype=np.float64).T,
            "count": 10 * rows,
            "pair": np.array([rows, 10 * rows]).T,
            "label": rows.astype(np.uint8),
        }
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("point", float, (2,))
            .column("count", int, None)
            .column("pair", int, (2,))
            .column("label", CategoricalDType(["a", "b", "c", "d"]), None)
            .with_timestamp_key("t")
            .with_timestep(1)
        )
        store = DataStore(schema)
        for name, values in columns.items():
            store = store.with_column(name, values)
        trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
        grid = np.arange(timestamps[0], timestamps[-1] + 1, dtype=np.float64)
        recorded = np.isin(grid, columns["t"])
        for filled in (
            trajectory.interpolate(),
            trajectory.quantize(),
            trajectory.sample(grid),
        ):
            assert filled.timestamps().tolist() == grid.tolist()
            for name, values in columns.items():
                expected = values[kept].tolist()
                assert filled.column(name)[recorded].tolist() == expected, name

    def test_fills_a_gap_towards_the_last_row_of_a_shared_timestamp(self):
        trajectory = make_trajectory([0.0, 2.0, 2.0, 4.0], x=[0.0, 1.0, 2.0, 4.0])
        assert trajectory.interpolate(1).column("x").tolist() == [0, 1, 2, 3, 4]

    def test_uneven_inferred_timestep_message(self):
        trajectory = make_trajectory([0.0, 0.66666667, 1.3022381])
        message = (
            "the rows span 1.302, which is not a whole number of inferred timesteps "
            "of 2.001e-5; declare the timestep in the schema or pass one"
        )
        for call in (trajectory.interpolated_length, trajectory.interpolate):
            with pytest.raises(ValueError) as error:
                _ = call()
            assert str(error.value) == message

    @pytest.mark.parametrize("timestep", [0, -1, -0.5, np.nan, np.inf])
    def test_refuses_a_timestep_that_is_not_positive_and_finite(
        self, timestep: int | float
    ):
        trajectory = make_trajectory()
        quantized = trajectory.quantize()
        for call in (
            as_sorted_view(trajectory).as_trajectory,
            trajectory.interpolated_length,
            trajectory.interpolate,
            quantized.interpolate,
        ):
            with pytest.raises(ValueError, match="must be positive and finite, got"):
                _ = call(timestep=timestep)

    def test_interpolate_undeclared_single_row(self):
        complete = make_trajectory([3.0]).interpolate(0.5)
        assert [(row.get("t"), row.get("x")) for row in complete] == [(3.0, 30.0)]
        assert complete.timestep == 0.5

    def test_quantize(self):
        traj = make_trajectory()
        quantized = traj.quantize()
        assert isinstance(quantized, QuantizedTrajectoryView)
        assert quantized.is_quantized()

    @pytest.mark.parametrize("timestep", [0.5, None])
    def test_filling_a_gap_keeps_the_transform(self, timestep: float | None):
        rows = make_trajectory([0.0, 0.5, 1.5], timestep=timestep)
        mapped = rows.map_timestamps(TimestampTransform.grid(0.0, 0.5))
        for filled in (mapped.quantize(), mapped.interpolate()):
            assert filled.timestamps().tolist() == [0.0, 1.0, 2.0, 3.0]
            assert filled.raw_timestamps().tolist() == [0.0, 0.5, 1.0, 1.5]
            assert filled.timestep == 1

    def test_an_undeclared_view_infers_the_timestep_it_shows(self):
        rows = make_trajectory([0.0, 0.08, 0.16])
        scale = TimestampTransform(0.0, 25.0)
        mapped = rows.map_timestamps(scale)
        assert mapped.timestep == 1
        assert mapped.interpolate().timestamps().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]

        complete = rows.interpolate().map_timestamps(scale)
        assert complete.timestep == 2
        assert complete.slice(1, 2).timestep == 2
        assert complete.select_columns(["t", "x"]).timestep == 2
        gridded = complete.map_timestamps_to_grid()
        assert gridded.timestamps().tolist() == [0.0, 1.0, 2.0]

    def test_sample(self):
        traj = make_trajectory()
        sampled = traj.sample(np.array([1.5, 3.5]))
        assert isinstance(sampled, TrajectoryView)
        assert len(sampled) == 2

    def test_sample_accepts_timestamps_in_any_order(self):
        peak = make_trajectory([0.0, 1.0, 2.0], [0.0, 10.0, 0.0])
        sampled = peak.sample(np.array([1.75, 0.5]))
        assert sampled.timestamps().tolist() == [0.5, 1.75]
        assert [instance.get("x") for instance in sampled] == [5.0, 2.5]

    def test_sample_reads_unaligned_timestamps(self):
        sampled = make_trajectory().sample(as_record_field(np.array([1.5, 3.0, 5.0])))
        assert sampled.timestamps().tolist() == [1.5, 3.0, 5.0]

    def test_sample_rejects_timestamps_without_one_axis(self):
        with pytest.raises(
            TypeError,
            match="^timestamps must be a 1-D array of dtype float64, got a 2-D",
        ):
            _ = make_trajectory().sample(np.array([[1.5, 3.0]]))

    def test_sample_reads_timestamps_on_the_effective_axis(self):
        peak = make_trajectory([10.0, 10.5, 11.0], [0.0, 10.0, 0.0])
        gridded = peak.map_timestamps(TimestampTransform.grid(10.0, 0.5))
        sampled = gridded.sample(np.array([0.5, 1.75]))
        assert sampled.timestamps().tolist() == [0.5, 1.75]
        assert [instance.get("x") for instance in sampled] == [5.0, 2.5]

    def test_sample_quantized_view_at_its_end_timestamp(self):
        timestamps = (np.arange(1000) / 30).tolist()
        complete = make_trajectory(timestamps, timestep=1 / 30).interpolate()
        quantized = complete.map_timestamps_to_grid().try_quantize()
        sampled = quantized.sample(np.array([999.0]))
        assert sampled.timestamps().tolist() == pytest.approx([999.0])

    @pytest.mark.parametrize("length", [0, 1, 3])
    def test_sample_single_row(self, length: int):
        row = make_trajectory().slice(2, 3)
        sampled = row.sample(np.full(length, 4.0))
        assert sampled.timestamps().tolist() == [4.0] * length
        assert [instance.get("x") for instance in sampled] == [40.0] * length

    def test_slice_at(self):
        traj = make_trajectory()
        sliced = traj.slice_at(1.0, 4.0)
        assert isinstance(sliced, TrajectoryView)

    def test_slice_at_refuses_a_start_after_its_stop(self):
        trajectory = make_trajectory()
        for view in (trajectory, trajectory.interpolate()):
            with pytest.raises(ValueError, match="start must not lie after stop"):
                _ = view.slice_at(4.0, 2.0)

    def test_slice_at_between_two_rows_is_empty(self):
        trajectory = make_trajectory()
        for view in (trajectory, trajectory.interpolate()):
            assert view.slice_at(1.2, 1.4).column("x").tolist() == []

    def test_slice(self):
        traj = make_trajectory()
        sliced = traj.slice(0, 2)
        assert isinstance(sliced, TrajectoryView)
        assert len(sliced) == 2


class TestCompleteTrajectoryView:
    def _make_complete(self):
        return make_trajectory().interpolate()

    def test_grid_transform(self):
        complete = self._make_complete()
        gt = complete.grid_transform()
        assert isinstance(gt, TimestampTransform)

    def test_map_timestamps_to_grid(self):
        complete = self._make_complete()
        gridded = complete.map_timestamps_to_grid()
        assert isinstance(gridded, CompleteTrajectoryView)
        ts = gridded.timestamps()
        np.testing.assert_array_almost_equal(ts, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_try_quantize(self):
        complete = self._make_complete()
        gridded = complete.map_timestamps_to_grid()
        quantized = gridded.try_quantize()
        assert isinstance(quantized, QuantizedTrajectoryView)

    @pytest.mark.parametrize("timestep", [0.5, 1.0, 2])
    def test_try_quantize_with_declared_timestep(self, timestep: int | float):
        timestamps = [3.0 + i * timestep for i in range(3)]
        complete = make_trajectory(timestamps, timestep=timestep).interpolate()
        assert complete.timestep == timestep
        gridded = complete.map_timestamps_to_grid()
        assert gridded.timestep == 1
        quantized = gridded.try_quantize()
        assert quantized.timestep == 1
        assert (quantized.start_timestamp, quantized.end_timestamp) == (0, 2)

    @pytest.mark.parametrize(
        "timestamps",
        [
            np.arange(1000) / 30 + 1e6,
            np.arange(1000) / 30 + 1.7e9,
            np.cumsum(np.full(10_000, 1 / 30)),
            np.round(np.arange(900) / 30, 7),
            np.round(np.arange(902) / 30, 8),
        ],
        ids=["late start", "Unix epoch", "cumsum", "7 decimals", "8 decimals"],
    )
    def test_try_quantize_absorbs_float_rounding(self, timestamps: NDArray[np.float64]):
        complete = make_trajectory(timestamps.tolist(), timestep=1 / 30).interpolate()
        quantized = complete.map_timestamps_to_grid().try_quantize()
        assert quantized.start_timestamp == 0
        assert quantized.end_timestamp == len(timestamps) - 1

    @pytest.mark.parametrize(("timestep", "length"), [(0.5, 13), (2, 4)])
    def test_interpolate_to_declared_timestep(self, timestep: int | float, length: int):
        trajectory = make_trajectory([0.0, 2.0, 6.0], timestep=timestep)
        assert not trajectory.is_complete()
        complete = trajectory.interpolate()
        assert len(complete) == trajectory.interpolated_length() == length
        quantized = complete.map_timestamps_to_grid().try_quantize()
        assert quantized.end_timestamp == length - 1

    def test_a_declared_timestep_that_leaves_out_a_row_message(self):
        trajectory = make_trajectory((np.arange(9) * 0.04).tolist(), timestep=0.08)
        message = (
            "the declared timestep 0.08 leaves out row 1 with the stored timestamp "
            "0.04; declare the spacing of the rows, or call interpolate(0.08) on the "
            "trajectory to keep fewer rows"
        )
        rows = as_sorted_view(make_trajectory((np.arange(9) * 0.04).tolist()))
        for declared in (trajectory, rows.as_trajectory(timestep=0.08)):
            for call in (
                declared.interpolated_length,
                declared.interpolate,
                declared.map_timestamps(TimestampTransform(0.0, 12.5)).quantize,
            ):
                with pytest.raises(ValueError) as error:
                    _ = call()
                assert str(error.value) == message
            assert len(declared.interpolate(0.08)) == 5

    def test_grid_transform_of_single_row_with_declared_timestep(self):
        complete = make_trajectory([3.0], timestep=0.5).interpolate()
        transform = complete.grid_transform()
        assert (transform.offset, transform.scale) == (3.0, 2.0)
        assert complete.map_timestamps_to_grid().try_quantize().start_timestamp == 0

    def test_slice_preserves_complete(self):
        complete = self._make_complete()
        sliced = complete.slice(0, 3)
        assert isinstance(sliced, CompleteTrajectoryView)


class TestQuantizedTrajectoryView:
    def _make_quantized(self):
        return make_trajectory().quantize()

    def test_start_end_timestamp(self):
        q = self._make_quantized()
        assert isinstance(q.start_timestamp, int)
        assert isinstance(q.end_timestamp, int)

    def test_at(self):
        q = self._make_quantized()
        inst = q.at(q.start_timestamp)
        assert isinstance(inst, Instance)

    def test_slice_at_int(self):
        q = self._make_quantized()
        sliced = q.slice_at(q.start_timestamp, q.end_timestamp)
        assert isinstance(sliced, QuantizedTrajectoryView)

    def test_slice_preserves_quantized(self):
        q = self._make_quantized()
        sliced = q.slice(0, 2)
        assert isinstance(sliced, QuantizedTrajectoryView)

    def test_interpolate_on_quantized(self):
        """Inherited interpolate() re-interpolates to a different grid."""
        q = self._make_quantized()
        reinterped = q.interpolate(timestep=2)
        assert isinstance(reinterped, CompleteTrajectoryView)

    @pytest.mark.parametrize(
        ("offset", "scale"), [(0.0, 0.5), (0.0, 2.0), (0.5, 1.0), (0.0, 1.0 + 1e-7)]
    )
    def test_refuses_a_transform_off_the_integers(self, offset: float, scale: float):
        quantized = self._make_quantized()
        transform = TimestampTransform(offset, scale)
        with pytest.raises(ValueError, match="can only be shifted by a whole number"):
            _ = quantized.map_timestamps(transform)
        mapped = quantized.interpolate().map_timestamps(transform)
        assert isinstance(mapped, CompleteTrajectoryView)

    @pytest.mark.parametrize("offset", [-3, 2])
    def test_accepts_a_shift_by_whole_timestamps(self, offset: int):
        quantized = self._make_quantized()
        shifted = quantized.map_timestamps(TimestampTransform(float(offset), 1.0))
        assert isinstance(shifted, QuantizedTrajectoryView)
        assert shifted.timestep == 1
        assert shifted.start_timestamp == 1 - offset
        assert shifted.at(3 - offset).get("x") == 30.0

    def test_slice_at_covers_both_bounds(self):
        quantized = self._make_quantized()
        assert quantized.slice_at(2, 4).timestamps().tolist() == [2.0, 3.0, 4.0]
        assert quantized.slice_at(2, 2).timestamps().tolist() == [2.0]

    @pytest.mark.parametrize("stop", [1, -1, -5])
    def test_slice_at_refuses_a_start_after_its_stop(self, stop: int):
        with pytest.raises(ValueError, match="start must not lie after stop"):
            _ = self._make_quantized().slice_at(2, stop)

    @pytest.mark.parametrize(("start", "stop"), [(0, 2), (2, 6), (6, 7), (-3, -2)])
    def test_slice_at_refuses_a_bound_outside_the_view(self, start: int, stop: int):
        with pytest.raises(ValueError, match="must lie between the first timestamp 1 "):
            _ = self._make_quantized().slice_at(start, stop)

    def test_an_empty_view_has_no_timestamps(self):
        empty = self._make_quantized().slice(0, 0)
        assert (empty.start_timestamp, empty.end_timestamp) == (0, 0)
        with pytest.raises(ValueError, match="the view has no rows"):
            _ = empty.at(0)
        with pytest.raises(ValueError, match="the view has no rows"):
            _ = empty.slice_at(0, 0)

    def test_quantize_on_complete_is_cheap(self):
        """Inherited quantize() fast-paths when already at timestep=1."""
        complete = make_trajectory().interpolate()
        gridded = complete.map_timestamps_to_grid()
        q = gridded.quantize()
        assert isinstance(q, QuantizedTrajectoryView)


class TestTrajectoryCollectionViewMethods:
    def test_select_columns_preserves_trajectory(self):
        traj = make_trajectory()
        result = traj.select_columns(["t", "x"])
        assert isinstance(result, TrajectoryView)

    def test_select_mask_downgrades_trajectory(self):
        traj = make_trajectory()
        mask = np.array([True, True, False, True])
        result = traj.select_mask(mask)
        assert isinstance(result, TimestampedView)
        assert not isinstance(result, TrajectoryView)

    def test_select_columns_preserves_complete(self):
        complete = make_trajectory().interpolate()
        result = complete.select_columns(["t", "x"])
        assert isinstance(result, CompleteTrajectoryView)

    def test_select_columns_preserves_quantized(self):
        quantized = make_trajectory().quantize()
        result = quantized.select_columns(["t", "x"])
        assert isinstance(result, QuantizedTrajectoryView)

    def test_select_columns_traj_unknown_raises(self):
        traj = make_trajectory()
        with pytest.raises(KeyError):
            _ = traj.select_columns(["t", "nonexistent"])

    def test_select_columns_complete_unknown_raises(self):
        complete = make_trajectory().interpolate()
        with pytest.raises(KeyError):
            _ = complete.select_columns(["t", "nonexistent"])

    def test_select_columns_quantized_unknown_raises(self):
        quantized = make_trajectory().quantize()
        with pytest.raises(KeyError):
            _ = quantized.select_columns(["t", "nonexistent"])

    def test_select_mask_downgrades_quantized(self):
        quantized = make_trajectory().quantize()
        mask = np.ones(len(quantized), dtype=bool)
        mask[0] = False
        result = quantized.select_mask(mask)
        assert isinstance(result, TimestampedView)
        assert not isinstance(result, QuantizedTrajectoryView)

    def test_iter_on_trajectory(self):
        traj = make_trajectory()
        instances = list(traj)
        assert all(isinstance(i, Instance) for i in instances)

    def test_partition_by_sorted_preserves_trajectory(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("category", int, None)
            .with_timestamp_key("t")
        )
        store = (
            DataStore(schema)
            .with_column("t", np.array([1.0, 2.0, 3.0, 4.0]))
            .with_column("x", np.array([10.0, 20.0, 30.0, 40.0]))
            .with_column("category", np.array([0, 0, 1, 1]))
        )
        sorted_view = TimestampedView(store.as_view(), schema).sort()
        traj = sorted_view.as_trajectory()
        groups = traj.partition_by_sorted(["category"])
        assert len(groups) == 2
        for _keys, group_view in groups:
            assert isinstance(group_view, TrajectoryView)

    def test_partition_by_sorted_preserves_complete(self):
        complete = make_trajectory().interpolate()
        # Single group (no group column), should return one group preserving type
        groups = complete.partition_by_sorted([])
        assert len(groups) == 1
        assert isinstance(groups[0][1], CompleteTrajectoryView)

    def test_partition_by_sorted_preserves_quantized(self):
        quantized = make_trajectory().quantize()
        groups = quantized.partition_by_sorted([])
        assert len(groups) == 1
        assert isinstance(groups[0][1], QuantizedTrajectoryView)

    def test_partition_by_downgrades_trajectory(self):
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("category", int, None)
            .with_timestamp_key("t")
        )
        # Sorted by t, but category alternates -> partition_by_sorted would
        # see boundaries at every row. partition_by (hash-based) groups by
        # category regardless of timestamp order.
        store = (
            DataStore(schema)
            .with_column("t", np.array([1.0, 2.0, 3.0, 4.0]))
            .with_column("x", np.array([10.0, 20.0, 30.0, 40.0]))
            .with_column("category", np.array([0, 1, 0, 1]))
        )
        traj = TimestampedView(store.as_view(), schema).sort().as_trajectory()
        groups = traj.partition_by(["category"])
        assert len(groups) == 2
        for _keys, group_view in groups:
            assert isinstance(group_view, TimestampedView)
            assert not isinstance(group_view, SortedTimestampedView)
            assert not isinstance(group_view, TrajectoryView)
            assert len(group_view) == 2

    def test_partition_by_downgrades_complete(self):
        complete = make_trajectory().interpolate()
        groups = complete.partition_by([])
        assert len(groups) == 1
        _keys, group_view = groups[0]
        assert isinstance(group_view, TimestampedView)
        assert not isinstance(group_view, SortedTimestampedView)
        assert not isinstance(group_view, CompleteTrajectoryView)

    def test_partition_by_downgrades_quantized(self):
        quantized = make_trajectory().quantize()
        groups = quantized.partition_by([])
        assert len(groups) == 1
        _keys, group_view = groups[0]
        assert isinstance(group_view, TimestampedView)
        assert not isinstance(group_view, SortedTimestampedView)
        assert not isinstance(group_view, QuantizedTrajectoryView)


@pytest.mark.parametrize(
    ("dtype", "identities"),
    [
        (int, np.array([1, 1, 2, 2])),
        (DType.categorical(["a", "b"]), np.array([0, 0, 1, 1], dtype=np.uint8)),
    ],
)
def test_resampling_a_partition_keeps_its_identity(
    dtype: type[int] | CategoricalDType,
    identities: NDArray[np.int64] | NDArray[np.uint8],
):
    schema = (
        Schema()
        .column("t", float, None)
        .column("id", dtype, None)
        .with_timestamp_key("t")
        .with_identity_key("id")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 1.0, 0.0, 1.0]))
        .with_column("id", identities)
    )
    for key, view in TimestampedView(store.as_view(), schema).partition_by(["id"]):
        trajectory = view.sort().as_trajectory()
        for resampled in (
            trajectory.interpolate(0.5),
            trajectory.sample(np.array([0.5])),
        ):
            assert [k for k, _ in resampled.partition_by(["id"])] == [key]


class TestTrajectoryViewDtypeErrors:
    """A rejected array names the parameter, the dtype wanted, and what arrived."""

    def test_sample_wrong_dtype(self):
        traj = make_trajectory()
        with pytest.raises(
            TypeError,
            match=(
                r"^timestamps must be a 1-D array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = traj.sample(np.array([1, 3], dtype=np.int64))  # pyright: ignore[reportArgumentType]

    def test_sample_not_an_array(self):
        traj = make_trajectory()
        with pytest.raises(
            TypeError,
            match=r"^timestamps must be a 1-D array of dtype float64, got list$",
        ):
            _ = traj.sample([1.5, 3.5])  # pyright: ignore[reportArgumentType]


class TestEverySortedView:
    @pytest.mark.parametrize("scale", [-2.0, 0.0, np.nan, np.inf, -np.inf])
    def test_refuses_a_scale_that_is_not_positive_and_finite(
        self, sorted_view: SortedTimestampedView, scale: float
    ):
        with pytest.raises(ValueError, match="requires a timestamp transform with a"):
            _ = sorted_view.map_timestamps(TimestampTransform(0.0, scale))

    def test_only_a_quantized_view_refuses_a_scale_below_one(
        self, sorted_view: SortedTimestampedView
    ):
        halve = TimestampTransform(0.0, 0.5)
        if isinstance(sorted_view, QuantizedTrajectoryView):
            with pytest.raises(
                ValueError, match="can only be shifted by a whole number"
            ):
                _ = sorted_view.map_timestamps(halve)
            return
        mapped = sorted_view.map_timestamps(halve)
        assert type(mapped) is type(sorted_view)
        assert mapped.timestamps().tolist() == [0.5, 1.0, 1.5, 2.0]

    @pytest.mark.parametrize("keys", [["x"], ["x", "t"], ["t", "x"]])
    def test_select_columns_keeps_the_timestamp_column(
        self, sorted_view: SortedTimestampedView, keys: list[str]
    ):
        selected = sorted_view.select_columns(keys)
        assert type(selected) is type(sorted_view)
        assert selected.keys() == ["t", "x"]
        assert selected.timestamp_key == "t"
        assert selected.timestamps().tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_slice_window_keeps_the_class(self, sorted_view: SortedTimestampedView):
        window = sorted_view.slice_window(2.0, 3.0)
        assert type(window) is type(sorted_view)
        assert window.timestamps().tolist() == [2.0, 3.0]

    @pytest.mark.parametrize(
        ("start", "stop", "message"),
        [
            (3.0, 1.0, "start must not lie after stop, got 3 and 1"),
            (2.0, np.nan, "stop must lie between"),
            (np.nan, 2.0, "start must lie between"),
        ],
    )
    def test_refuses_a_window_that_is_not_in_order(
        self,
        sorted_view: SortedTimestampedView,
        start: float,
        stop: float,
        message: str,
    ):
        for call in (sorted_view.time_range, sorted_view.slice_window):
            with pytest.raises(ValueError, match=message):
                _ = call(start, stop)

    def test_accepts_a_window_between_two_rows(
        self, sorted_view: SortedTimestampedView
    ):
        assert sorted_view.time_range(1.2, 1.4) == (1, 1)
        assert sorted_view.slice_window(1.2, 1.4).column("x").tolist() == []

    def test_refuses_negative_rows(self, sorted_view: SortedTimestampedView):
        with pytest.raises(ValueError, match="^index must not be negative, got -1$"):
            _ = sorted_view.instance(-1)
        with pytest.raises(ValueError, match="^start must not be negative, got -1$"):
            _ = sorted_view.slice(-1, 2)
        with pytest.raises(ValueError, match="^stop must not be negative, got -2$"):
            _ = sorted_view.slice(0, -2)
        with pytest.raises(ValueError, match="ranges must not be negative, got -1$"):
            _ = sorted_view.select_ranges([(-1, 2)])

    def test_becomes_a_trajectory(self, sorted_view: SortedTimestampedView):
        window = sorted_view.slice_window(2.0, 3.0)
        for rows in (sorted_view, sorted_view.sort(), window):
            trajectory = rows.as_trajectory()
            assert type(trajectory) is TrajectoryView
            assert trajectory.timestamps().tolist() == rows.timestamps().tolist()

    def test_sort_accepts_any_later_scale(self, sorted_view: SortedTimestampedView):
        resorted = sorted_view.sort()
        assert type(resorted) is SortedTimestampedView
        mapped = resorted.map_timestamps(TimestampTransform(0.0, 0.5))
        assert mapped.timestamps().tolist() == [0.5, 1.0, 1.5, 2.0]


class TestAsTrajectoryOfATrajectory:
    def test_keeps_a_given_timestep(self):
        halves = as_sorted_view(make_trajectory([0.0, 1.0])).as_trajectory(timestep=0.5)
        for rows in (halves, halves.sort(), halves.interpolate(), halves.slice(0, 2)):
            assert rows.as_trajectory().timestep == 0.5
            assert rows.as_trajectory(timestep=1).timestep == 1

    def test_reads_a_timestep_after_the_transform(self):
        doubled = make_trajectory([0.0, 1.0, 2.0]).map_timestamps(
            TimestampTransform(0.0, 2.0)
        )
        trajectory = doubled.as_trajectory(timestep=2)
        assert trajectory.timestep == 2
        assert trajectory.is_complete()

    def test_infers_again_what_completed_the_rows(self):
        complete = make_trajectory([0.0, 0.08, 0.16]).interpolate()
        scaled = complete.map_timestamps(TimestampTransform(0.0, 25.0))
        assert scaled.timestep == 2
        assert scaled.as_trajectory().timestep == 1


class TestTimestepOfAsTrajectory:
    @pytest.mark.parametrize("declared", [None, 1])
    @pytest.mark.parametrize("scale", [1.0, 0.5])
    @pytest.mark.parametrize(
        "derive",
        [
            lambda view: view.partition_by(["id"])[0][1].sort(),
            lambda view: view.partition_by_sorted(["id"])[0][1],
            lambda view: view.select_mask(np.ones(4, dtype=np.bool_)).sort(),
            lambda view: view.select_indices(np.arange(4)).sort(),
            lambda view: view.select_ranges([(0, 2), (2, 4)]).sort(),
            lambda view: view.select_columns(["t"]),
            lambda view: view.slice(0, 4),
            lambda view: view.sort(),
        ],
    )
    def test_is_declared_by_the_schema_of_every_view_made_from_it(
        self,
        derive: Callable[[TrajectoryView], SortedTimestampedView],
        scale: float,
        declared: int | None,
    ):
        schema = (
            Schema()
            .column("t", float, None)
            .column("id", int, None)
            .with_timestamp_key("t")
        )
        if declared is not None:
            schema = schema.with_timestep(declared)
        store = (
            DataStore(schema)
            .with_column("t", np.array([0.0, 2.0, 6.0, 8.0]))
            .with_column("id", np.zeros(4, dtype=np.int64))
        )
        rows = TimestampedView(store.as_view(), schema).map_timestamps(
            TimestampTransform(0.0, scale)
        )
        trajectory = rows.sort().as_trajectory(2.0 * scale)
        assert trajectory.schema == schema.with_timestep(2)
        again = derive(trajectory).as_trajectory()
        assert again.timestep == 2.0 * scale
        assert again.schema.timestep == 2
        assert again.interpolate().raw_timestamps().tolist() == [0, 2, 4, 6, 8]


class TestColumnsOfAStridedArray:
    """Columns that are views of a larger array resample like their copies."""

    @pytest.mark.parametrize("rows", ["all", "range", "indices"])
    @pytest.mark.parametrize("row_count", [1, 3])
    def test_resamples_like_a_copy(self, rows: str, row_count: int):
        labels = DType.categorical(["a", "b"])
        schema = (
            Schema()
            .column("t", float, None)
            .column("x", float, None)
            .column("points", float, (2,))
            .column("count", int, None)
            .column("label", labels, None)
            .column("id", int, None)
            .with_timestamp_key("t")
            .with_identity_key("id")
        )
        numbers = np.array([[0.0, 5.0, 1.0], [1.0, 7.0, 4.0], [3.0, 6.0, 9.0]])
        counts = np.array([[0, 2, 0], [4, 2, 0], [9, 2, 0]])
        codes = np.array([[0, 1], [1, 1], [1, 0]], dtype=np.uint8)
        columns: dict[
            str, NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]
        ] = {
            "t": numbers[:, 0],
            "x": numbers[:, 1],
            "points": numbers[:, 1:],
            "count": counts[:, 0],
            "label": codes[:, 0],
            "id": counts[:, 1],
        }

        def resampled(is_copied: bool) -> list[list[object]]:
            store = DataStore(schema)
            for key, column in columns.items():
                store = store.with_column(key, column.copy() if is_copied else column)
            view = TimestampedView(store.as_view(), schema)
            if rows == "range":
                view = view.slice(0, row_count)
            elif rows == "indices":
                view = view.select_indices(np.arange(row_count))
            trajectory = view.slice(0, row_count).sort().as_trajectory()
            last = trajectory.timestamps()[-1]
            samples = np.array([last / 4, last])
            return [
                [filled.column(key).tolist() for key in schema.keys()]
                for filled in (trajectory.interpolate(1), trajectory.sample(samples))
            ]

        assert resampled(is_copied=False) == resampled(is_copied=True)
