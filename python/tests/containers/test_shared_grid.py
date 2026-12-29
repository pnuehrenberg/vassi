"""The individuals of a group share one integer time grid."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from tests.containers.conftest import make_quantized, make_track
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView

ANIMALS = CategoricalDType(["mouse", "rat"])
SECONDS = [float(t) for t in range(10)]
HALF_SECONDS = [t / 2 for t in range(20)]
ONE_HZ = make_track(SECONDS)
TWO_HZ = make_track(HALF_SECONDS, TimestampTransform(0.0, 2.0))
LATE = make_track([100.0 + t for t in SECONDS], TimestampTransform(100.0, 1.0))


def _trajectories(
    other: QuantizedTrajectoryView,
) -> dict[int | str, QuantizedTrajectoryView]:
    return {"mouse": ONE_HZ, "rat": other}


@pytest.mark.parametrize("other", [TWO_HZ, LATE], ids=["faster", "shifted"])
def test_different_grids_are_refused(other: QuantizedTrajectoryView) -> None:
    named = "individual 'mouse' and individual 'rat' are on different time grids"
    for element_type in ("individual", "dyad"):
        with pytest.raises(ValueError, match=named):
            _ = Group.from_trajectories(
                _trajectories(other),
                actor_dtype=ANIMALS,
                element_type=element_type,
            )
        with pytest.raises(ValueError, match=f"group 'cage_2': .*{named}"):
            _ = Dataset.from_trajectories(
                {"cage_1": _trajectories(ONE_HZ), "cage_2": _trajectories(other)},
                group_dtype=CategoricalDType(["cage_1", "cage_2"]),
                actor_dtype=ANIMALS,
                element_type=element_type,
            )
    with pytest.raises(ValueError, match="the actor and the recipient"):
        _ = Dyad(ONE_HZ, other)


def test_groups_may_have_grids_of_their_own() -> None:
    dataset = Dataset.from_trajectories(
        {1: {1: ONE_HZ, 2: ONE_HZ}, 2: {1: TWO_HZ, 2: TWO_HZ}},
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    assert dataset.num_samples == 60


def test_equal_grids_from_other_transforms_are_accepted() -> None:
    # Every second row of a 2 Hz track, and a track that starts later.
    late = make_track(HALF_SECONDS[6:], TimestampTransform(0.0, 2.0))
    composed = make_track(
        HALF_SECONDS, TimestampTransform(-1.0, 2.0), TimestampTransform(2.0, 1.0)
    )
    empty = TWO_HZ.slice(0, 0)
    dyad = Dyad(TWO_HZ, late)
    assert dyad.num_samples == 14
    np.testing.assert_array_equal(
        dyad.trajectory.raw_timestamps(), dyad.trajectory_other.raw_timestamps()
    )
    assert Dyad(TWO_HZ, composed).num_samples == 20
    assert Dyad(empty, ONE_HZ).num_samples == 0


def test_raw_integer_timestamps_need_no_transform() -> None:
    assert Dyad(ONE_HZ, make_quantized([5.0, 6.0], [0.0, 0.0])).num_samples == 2


#: Seconds since 1970, where a float resolves about 2e-7 seconds.
EPOCH = 1.7e9


def _on_own_grid(
    seconds: np.ndarray[tuple[int], np.dtype[np.float64]],
    first: int,
    timestep: float | None = None,
) -> QuantizedTrajectoryView:
    """Rows on a grid inferred from them alone, the first one on position `first`."""
    schema = Schema().column("t", float, None).with_timestamp_key("t")
    if timestep is not None:
        schema = schema.with_timestep(timestep)
    store = DataStore(schema).with_column("t", seconds)
    track = TimestampedView(store.as_view(), schema).sort().as_trajectory()
    offset = TimestampTransform(-float(first), 1.0)
    grid = track.interpolate().map_timestamps_to_grid().map_timestamps(offset)
    return grid.try_quantize()


def _mapped_alone(
    start: float, rate: float, first: int, n_rows: int, *, at: int | None = None
) -> QuantizedTrajectoryView:
    """Rows from number `first` on, on a grid inferred from these rows alone.

    The first row gets the position `at`, which is `first` by default.
    """
    rows = np.arange(first, first + n_rows)
    return _on_own_grid(start + rows / rate, first if at is None else at)


def _is_accepted(tracks: list[QuantizedTrajectoryView]) -> bool:
    """Whether a group takes the tracks. Fails if that depends on their order."""

    def loads(ordered: tuple[QuantizedTrajectoryView, ...]) -> bool:
        try:
            _ = Group.from_trajectories(
                dict(enumerate(ordered)), actor_dtype=int, element_type="individual"
            )
        except ValueError as error:
            assert "different time grids" in str(error)
            return False
        return True

    verdicts = {loads(ordered) for ordered in permutations(tracks)}
    assert len(verdicts) == 1
    return verdicts.pop()


@pytest.mark.parametrize("rate", [25.0, 29.97, 30.0, 59.94, 100.0])
@pytest.mark.parametrize("start", [0.0, 3600.0, EPOCH])
def test_tracks_mapped_alone_share_the_grid_of_their_rows(
    start: float, rate: float
) -> None:
    rng = np.random.default_rng(0)
    # At the largest span the tracks are far apart for their length.
    for span in (0, 2_000, 100_000):
        for _ in range(5):
            sizes = [int(rng.integers(5, 60)), *rng.integers(500, 3_000, 2).tolist()]
            tracks = [
                _mapped_alone(start, rate, int(rng.integers(0, span + 1)), n_rows)
                for n_rows in sizes
            ]
            assert _is_accepted(tracks)


@pytest.mark.parametrize("start", [0.0, EPOCH])
@pytest.mark.parametrize("n_rows", [5, 2_000])
def test_tracks_on_other_grids_are_refused_in_any_order(
    start: float, n_rows: int
) -> None:
    long = _mapped_alone(start, 30.0, 0, 2_000)
    short = _mapped_alone(start, 30.0, 100, 10)
    assert _is_accepted([long, short])
    others = {
        "rate": _mapped_alone(start, 29.97, 0, n_rows),
        "double rate": _mapped_alone(start, 60.0, 0, n_rows),
        "half a step": _mapped_alone(start + 0.5 / 30.0, 30.0, 0, n_rows),
        "one step": _mapped_alone(start, 30.0, 50, n_rows, at=51),
        "many steps": _mapped_alone(start, 30.0, 50, n_rows, at=0),
        "late, half a step": _mapped_alone(start + 0.5 / 30.0, 30.0, 9_000, n_rows),
    }
    for name, other in others.items():
        assert not _is_accepted([long, short, other]), name
        assert not _is_accepted([short, other]), name


@pytest.mark.parametrize("start", [0.0, EPOCH])
def test_another_rate_is_refused_at_any_distance(start: float) -> None:
    long = _mapped_alone(start, 30.0, 100_000, 500)
    assert _is_accepted([long, _mapped_alone(start, 30.0, 0, 20)])
    assert not _is_accepted([long, _mapped_alone(start, 29.97, 0, 20)])


@pytest.mark.parametrize(
    ("rate", "rows"),
    [
        # The error of a rate inferred from few rows grows with the distance.
        (30.0, [(0, 5), (9_000, 6), (19_000, 4)]),
        # The float resolution of the timestamps is a large part of a step.
        (2_000.0, [(0, 3_000), (300, 1_000)]),
        # Of two tracks of one length, only one accepts the other.
        (25.0, [(3, 2), (163_669, 2)]),
    ],
)
def test_tracks_that_place_each_other_with_an_error(
    rate: float, rows: list[tuple[int, int]]
) -> None:
    tracks = [_mapped_alone(EPOCH, rate, first, n_rows) for first, n_rows in rows]
    assert _is_accepted(tracks)


def test_one_step_is_refused_at_any_distance() -> None:
    early = _mapped_alone(EPOCH, 30.0, 0, 5)
    assert not _is_accepted([early, _mapped_alone(EPOCH, 30.0, 100_000, 4, at=100_001)])


def test_the_deviations_of_two_tracks_add_up() -> None:
    # Row 122 is rounded down and row 124 up.
    rounded = [
        _on_own_grid(np.round(np.arange(first, first + 100) / 30, 5), first, 1 / 30)
        for first in (122, 124)
    ]
    assert _is_accepted(rounded)
    steps = np.arange(-5.0, 6.0)
    assert _is_accepted([_on_own_grid(5 + steps * f, 0) for f in (0.999985, 1.000015)])


def test_the_error_names_the_tracks_in_their_order() -> None:
    long = _mapped_alone(0.0, 30.0, 0, 2_000)
    other = _mapped_alone(0.0, 29.97, 0, 10)
    for tracks in ([long, other], [other, long]):
        with pytest.raises(ValueError, match="individual 1 and individual 3 are"):
            _ = Group.from_trajectories(
                {1: tracks[0], 2: ONE_HZ.slice(0, 0), 3: tracks[1]},
                actor_dtype=int,
                element_type="dyad",
            )
