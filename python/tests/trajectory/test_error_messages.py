"""The texts of the errors, which name the argument, the value and what to do."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.trajectory.conftest import make_trajectory
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.view import TimestampedView

nan = float("nan")


def assert_raises(
    error_type: type[Exception], message: str, *calls: Callable[[], object]
) -> None:
    """Each of ``calls`` raises ``error_type`` itself with the text ``message``."""
    for call in calls:
        with pytest.raises(error_type) as error:
            _ = call()
        assert error.type is error_type
        assert error.value.args == (message,)


class TestSchema:
    def test_no_timestamp_key(self, trajectory_store: DataStore):
        schema = Schema.from_store_schema(trajectory_store.schema)
        assert_raises(
            ValueError,
            (
                "the schema has no timestamp key; "
                "call with_timestamp_key(...) on it first"
            ),
            lambda: schema.with_timestep(1),
            lambda: TimestampedView(trajectory_store.as_view(), schema),
        )

    def test_other_columns_than_the_view(self):
        shared = Schema().column("t", float, None).with_timestamp_key("t")
        view = DataStore(shared.column("x", float, (2,))).as_view()
        for schema, difference in [
            (shared, "column 'x' is in the view and not in the schema"),
            (
                shared.column("x", int, (2,)),
                "column 'x' has dtype int64 in the schema and float64 in the view",
            ),
            (
                shared.column("x", float, (3,)),
                (
                    "column 'x' has the trailing shape (3,) in the schema "
                    "and (2,) in the view"
                ),
            ),
            (
                shared.column("x", float, (2,)).column("y", int, None),
                "column 'y' is in the schema and not in the view",
            ),
        ]:
            assert_raises(
                ValueError,
                f"the schema and the view must have the same columns: {difference}",
                lambda: TimestampedView(view, schema),
            )

    def test_unknown_key_column(self):
        schema = Schema().column("t", float, None)
        assert_raises(
            KeyError,
            "no column 'q'; the schema has the column 't'",
            lambda: schema.with_timestamp_key("q"),
            lambda: schema.with_identity_key("q"),
            lambda: schema.with_group_key("q"),
        )

    @pytest.mark.parametrize(
        ("metadata", "key", "reason"),
        [
            (
                {"timestamp_key": "t", "timestep_int": "1.5"},
                "timestep_int",
                "'1.5' is not an int64 number",
            ),
            (
                {"timestamp_key": "t", "timestep_int": str(2**63)},
                "timestep_int",
                "'9223372036854775808' is not an int64 number",
            ),
            (
                {"timestamp_key": "t", "timestep_float": "a"},
                "timestep_float",
                "'a' is not a float64 number",
            ),
            (
                {"timestep_int": "1"},
                "timestep_int",
                "the entry 'timestamp_key' is missing",
            ),
        ],
    )
    def test_stored_timestep(self, metadata: dict[str, str], key: str, reason: str):
        store = DataStore(Schema().column("t", float, None))
        assert_raises(
            ValueError,
            f"invalid stored metadata for key '{key}': {reason}",
            lambda: Schema.from_store(store.with_extra_metadata(metadata)),
        )

    @pytest.mark.parametrize(
        ("timestamps", "message"),
        [
            ([3.0, 0.5, 0.5, 3.0], "rows 1 and 2 have the same timestamp 0.5"),
            ([0.0, 1.0, -0.0], "rows 0 and 2 have the same timestamp 0"),
            ([0.0, nan, nan], "rows 1 and 2 have the same timestamp NaN"),
        ],
    )
    def test_repeated_timestamp(self, timestamps: list[float], message: str):
        schema = Schema().column("t", float, None).with_timestamp_key("t")
        store = DataStore(schema).with_column("t", np.array(timestamps))
        assert_raises(
            ValueError,
            (
                f"{message}; if the store has several individuals, "
                "check the rows of each one separately"
            ),
            lambda: schema.validate_timestamps(store),
        )


class TestTimeWindow:
    @pytest.mark.parametrize(
        ("start", "stop", "argument", "value"),
        [
            (0.5, 3.0, "start", "0.5"),
            (2.0, 10.0, "stop", "10"),
            (nan, 2.0, "start", "NaN"),
            (2.0, nan, "stop", "NaN"),
            (nan, nan, "start", "NaN"),
        ],
    )
    def test_bound_outside(self, start: float, stop: float, argument: str, value: str):
        trajectory = make_trajectory()
        assert_raises(
            ValueError,
            outside(argument, value),
            lambda: trajectory.time_range(start, stop),
            lambda: trajectory.slice_window(start, stop),
            lambda: trajectory.slice_at(start, stop),
            lambda: trajectory.interpolate().slice_at(start, stop),
        )

    @pytest.mark.parametrize(
        ("start", "stop", "argument", "value"),
        [(0, 3, "start", "0"), (2, 10, "stop", "10")],
    )
    def test_whole_bound_outside(
        self, start: int, stop: int, argument: str, value: str
    ):
        quantized = make_trajectory().quantize()
        assert_raises(
            ValueError,
            outside(argument, value),
            lambda: quantized.slice_at(start, stop),
        )

    @pytest.mark.parametrize(("value", "text"), [(5.1, "5.1"), (nan, "NaN")])
    def test_sampled_timestamp_outside(self, value: float, text: str):
        assert_raises(
            ValueError,
            outside("timestamps", text),
            lambda: make_trajectory().sample(np.array([1.5, value])),
        )

    def test_timestamp_outside(self):
        quantized = make_trajectory().quantize()
        assert_raises(ValueError, outside("timestamp", "6"), lambda: quantized.at(6))


def outside(argument: str, value: str) -> str:
    """The error for an argument outside of the timestamps from 1 to 5."""
    return (
        f"{argument} must lie between the first timestamp 1 and the last timestamp 5 "
        f"of the view, got {value}"
    )


def test_no_rows():
    empty = make_trajectory([], timestep=1)
    complete = empty.interpolate()
    quantized = make_trajectory().quantize().slice(0, 0)
    assert_raises(
        ValueError,
        "the view has no rows; at least one is needed",
        lambda: empty.time_range(0.0, 1.0),
        lambda: empty.slice_at(0.0, 1.0),
        lambda: empty.sample(np.array([0.0])),
        lambda: empty.interpolate(2),
        lambda: make_trajectory([]).quantize(),
        complete.grid_transform,
        complete.map_timestamps_to_grid,
        lambda: quantized.at(0),
        lambda: quantized.slice_at(0, 0),
    )


@pytest.mark.parametrize(
    ("timestamps", "timestep", "message"),
    [
        (
            [0.0, 0.033, 1.467],
            0.0333,
            "the rows span 1.467, which is not a whole number of timesteps of 0.0333",
        ),
        (
            [1.0, 3.5],
            1,
            "the rows span 2.5, which is not a whole number of timesteps of 1",
        ),
    ],
)
def test_rows_between_two_timesteps(
    timestamps: list[float], timestep: int | float, message: str
):
    declared = make_trajectory(timestamps, timestep=timestep)
    passed = make_trajectory(timestamps)
    assert_raises(
        ValueError,
        (
            f"{message}; use unrounded times and the unrounded spacing of the rows as "
            "timestep, or whole-number timestamps with a timestep of 1"
        ),
        lambda: declared.interpolate(),
        lambda: declared.interpolated_length(),
        lambda: passed.interpolate(timestep),
        lambda: passed.interpolated_length(timestep),
    )


def test_too_few_rows_for_a_timestep():
    row = make_trajectory([3.0])
    complete = row.interpolate()
    assert_raises(
        ValueError,
        (
            "a timestep cannot be inferred from fewer than two rows; "
            "declare the timestep in the schema or pass one"
        ),
        lambda: row.timestep,
        lambda: make_trajectory([]).timestep,
        complete.grid_transform,
        complete.map_timestamps_to_grid,
        complete.try_quantize,
    )
    assert make_trajectory([3.0], timestep=1).interpolate().try_quantize().at(3)
    assert row.interpolate(1).try_quantize().at(3)


@pytest.mark.parametrize(
    ("dtype", "identities", "listed"),
    [
        (int, np.array([3, 3, 7, 5]), "3 and 7"),
        (
            CategoricalDType(["ada", "bob"]),
            np.array([1, 1, 0, 0], dtype=np.uint8),
            "'bob' and 'ada'",
        ),
    ],
)
def test_several_individuals(
    dtype: type[int] | CategoricalDType,
    identities: NDArray[np.int64] | NDArray[np.uint8],
    listed: str,
):
    schema = (
        Schema()
        .column("t", float, None)
        .column("mouse", dtype, None)
        .with_timestamp_key("t")
        .with_identity_key("mouse")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 1.0, 2.0, 4.0]))
        .with_column("mouse", identities)
    )
    trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
    assert_raises(
        ValueError,
        (
            f"the identity column 'mouse' has several individuals, such as {listed}; "
            "call partition_by(['mouse']) first, then sort().as_trajectory() on the "
            "view of each one"
        ),
        trajectory.interpolate,
        trajectory.quantize,
        lambda: trajectory.sample(np.array([0.5])),
    )
    for _, rows in trajectory.partition_by(["mouse"]):
        _ = rows.sort().as_trajectory().interpolate()


class TestQuantization:
    @pytest.mark.parametrize(
        ("timestamps", "timestep"), [([0.0, 0.5, 1.0], 0.5), ([0.0, 2.0, 4.0], 2)]
    )
    def test_another_timestep(self, timestamps: list[float], timestep: int | float):
        complete = make_trajectory(timestamps, timestep=timestep).interpolate()
        assert_raises(
            ValueError,
            (
                f"a quantized view needs a timestep of 1, got {timestep}; "
                "call map_timestamps_to_grid() first"
            ),
            complete.try_quantize,
        )
        assert complete.map_timestamps_to_grid().try_quantize().end_timestamp == 2

    @pytest.mark.parametrize(
        ("timestamps", "timestamp"),
        [
            ([0.3, 1.3, 2.3], "0.3"),
            ([0.0, 0.5, 1.0, 1.5], "1.5"),
            ([0.0, 1.0, 2.5], "2.5"),
            ([3.5], "3.5"),
        ],
    )
    def test_first_or_last_timestamp(self, timestamps: list[float], timestamp: str):
        assert_raises(
            ValueError,
            not_whole(timestamp),
            make_trajectory(timestamps).quantize,
        )

    def test_shifted_timestamps(self):
        shifted = make_trajectory([0.3, 1.3, 2.3]).interpolate()
        assert_raises(ValueError, not_whole("0.3"), shifted.try_quantize)
        mapped = shifted.map_timestamps(TimestampTransform.grid(0.3, 1.0))
        assert mapped.try_quantize().end_timestamp == 2

    @pytest.mark.parametrize(
        ("transform", "got"),
        [
            (TimestampTransform(0.5, 1.0), "offset 0.5 and scale 1"),
            (TimestampTransform(0.0, 0.5), "offset 0 and scale 0.5"),
        ],
    )
    def test_transform_of_a_quantized_view(
        self, transform: TimestampTransform, got: str
    ):
        quantized = make_trajectory().quantize()
        assert_raises(
            ValueError,
            (
                f"a quantized view can only be shifted by a whole number, got {got}; "
                "call interpolate() first to apply any other transform"
            ),
            lambda: quantized.map_timestamps(transform),
        )
        assert len(quantized.interpolate().map_timestamps(transform)) == 5


def not_whole(timestamp: str) -> str:
    """The error for a view that cannot be quantized because of ``timestamp``."""
    return (
        f"a quantized view needs whole-number timestamps, got {timestamp}; map them "
        "first, for example with map_timestamps(TimestampTransform.grid(start, "
        "timestep))"
    )


@pytest.mark.parametrize(
    ("timestep", "got"),
    [(0.0, "0"), (-0.0, "-0"), (nan, "NaN"), (np.inf, "inf"), (-np.inf, "-inf")],
)
def test_timestep_of_a_grid(timestep: float, got: str):
    assert_raises(
        ValueError,
        f"timestep must be finite and not zero, got {got}",
        lambda: TimestampTransform.grid(start=0.0, timestep=timestep),
    )
