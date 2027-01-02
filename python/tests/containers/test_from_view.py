"""Tests for Group.from_view, Group.from_file, Dataset.from_view, Dataset.from_file."""

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from tests.containers.conftest import (
    CHASE_CONFIG,
    make_chase_labels,
    make_quantized,
    make_track_dataset,
    make_track_view,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import DataStore
from vassi.containers.dataset import Dataset
from vassi.containers.group import Group
from vassi.tabular_intervals import IntervalTable
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.view import TimestampedView


def make_multi_actor_view() -> TimestampedView:
    """Two actors (id=1, id=2), sorted by actor_id then timestamp.
    Schema: identity_key="actor_id", timestep=1 (integer).
    """
    cfg = (
        Schema()
        .column("timestamp", float, None)
        .column("x", float, None)
        .column("actor_id", int, None)
        .with_timestamp_key("timestamp")
        .with_identity_key("actor_id")
        .with_timestep(1)
    )
    store = (
        DataStore(cfg)
        .with_column("timestamp", np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))
        .with_column("x", np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_column("actor_id", np.array([1, 1, 1, 2, 2, 2], dtype=np.int64))
    )
    return TimestampedView(store.as_view(), cfg)


def make_multi_group_view() -> TimestampedView:
    """Two groups (id=1, id=2), each with two actors.

    Sorted by (group_id, actor_id, timestamp).
    Schema: group_key="group_id", identity_key="actor_id", timestep=1.
    """
    cfg = (
        Schema()
        .column("timestamp", float, None)
        .column("x", float, None)
        .column("actor_id", int, None)
        .column("group_id", int, None)
        .with_timestamp_key("timestamp")
        .with_identity_key("actor_id")
        .with_group_key("group_id")
        .with_timestep(1)
    )
    store = (
        DataStore(cfg)
        .with_column(
            "timestamp",
            np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
        )
        .with_column(
            "x",
            np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
        )
        .with_column(
            "actor_id",
            np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int64),
        )
        .with_column(
            "group_id",
            np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int64),
        )
    )
    return TimestampedView(store.as_view(), cfg)


# ---------------------------------------------------------------------------
# Group.from_view
# ---------------------------------------------------------------------------


def test_group_from_view_individual_basic():
    view = make_multi_actor_view()
    group = Group.from_view(view, element_type="individual")
    assert len(group) == 2


def test_group_from_view_dyad_basic():
    view = make_multi_actor_view()
    group = Group.from_view(view, element_type="dyad")
    # 2 actors → 2 ordered dyads
    assert len(group) == 2


def test_a_group_refuses_several_groups(tmp_path: Path):
    message = (
        "^the column 'group_id' has more than one group, and a Group takes one. Use "
        "Dataset.from_view or Dataset.from_file$"
    )
    view = make_multi_group_view()
    path = tmp_path / "tracks.arrow"
    view.to_store().to_file(path)
    with pytest.raises(ValueError, match=message):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(ValueError, match=message):
        _ = Group.from_file(path, element_type="dyad")


def test_group_from_view_errors_invalid_element_type():
    view = make_multi_actor_view()
    with pytest.raises(ValueError, match="element_type"):
        _ = Group.from_view(view, element_type="invalid")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("container", [Dataset, Group])
def test_a_sorted_view_is_refused(container: type[Dataset] | type[Group]):
    view = make_multi_group_view().sort()
    message = (
        "^view must be a TimestampedView, got SortedTimestampedView. Pass the view "
        "without sorting it by timestamp: the rows of each individual have to be next "
        "to each other$"
    )
    with pytest.raises(TypeError, match=message):
        _ = container.from_view(view, element_type="individual")


# ---------------------------------------------------------------------------
# Group.from_file
# ---------------------------------------------------------------------------


def test_group_from_file_individual(tmp_path: Path):
    # Round-trip the store through an Arrow IPC file, then load via from_file.
    view = make_multi_actor_view()
    path = tmp_path / "group.arrow"
    # CollectionView.to_store() is cheap here: SelectorRepr::All returns
    # Arc::clone(&store), and SelectorRepr::Range uses DataStore::slice_range
    # which is also zero-copy (ArcArray bump + metadata slice). Both paths
    # preserve extra_metadata, so the trajectory config survives the round-trip.
    # DataStore.to_file then writes Arrow IPC.
    view.as_collection().to_store().to_file(path)
    group = Group.from_file(path, element_type="individual")
    assert len(group) == 2


@pytest.mark.parametrize("container", [Dataset, Group])
def test_from_file_names_a_negative_threshold(
    container: type[Dataset] | type[Group], tmp_path: Path
):
    path = tmp_path / "tracks.arrow"
    make_track_view([(1, 1, [0.0, 1.0]), (1, 2, [0.0, 1.0])]).to_store().to_file(path)
    for threshold in (-1, -(2**70)):
        message = f"^mmap_threshold must not be negative, got {threshold}$"
        with pytest.raises(ValueError, match=message):
            _ = container.from_file(
                path, element_type="individual", mmap_threshold=threshold
            )
    for threshold in (None, 0, 10**9):
        loaded = container.from_file(
            path, element_type="individual", mmap_threshold=threshold
        )
        assert loaded.num_samples == 4


# ---------------------------------------------------------------------------
# Dataset.from_view
# ---------------------------------------------------------------------------


def test_dataset_from_view_individual_basic():
    view = make_multi_group_view()
    ds = Dataset.from_view(view, element_type="individual")
    assert len(ds) == 2


def test_dataset_from_view_dyad_basic():
    view = make_multi_group_view()
    ds = Dataset.from_view(view, element_type="dyad")
    assert len(ds) == 2


def test_a_missing_key_names_the_method_that_sets_it():
    without_keys = Schema().column("timestamp", float, None)
    without_keys = without_keys.with_timestamp_key("timestamp")
    store = DataStore(without_keys).with_column("timestamp", np.array([0.0, 1.0]))
    view = TimestampedView(store.as_view(), without_keys)
    message = "^the schema has no {0} key; call with_{0}_key\\(...\\) on it first$"
    with pytest.raises(ValueError, match=message.format("identity")):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(ValueError, match=message.format("group")):
        _ = Dataset.from_view(make_multi_actor_view(), element_type="individual")


def test_mixed_rows_name_the_columns_to_sort_by():
    tracks = [(1, 1, [0.0]), (1, 2, [0.0]), (1, 1, [1.0])]
    view = make_track_view(tracks, 1)
    advice = "are not next to each other. Sort the rows by {} first$"
    with pytest.raises(ValueError, match="'?1'? " + advice.format("'actor'")):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(
        ValueError, match="actor 1 " + advice.format("'group', 'actor'")
    ):
        _ = Dataset.from_view(view, element_type="individual")


@pytest.mark.parametrize("timestep", [None, 0.5])
def test_a_start_between_timesteps_names_the_individual(timestep: float | None):
    view = make_track_view([(2, 5, [1.0, 1.5]), (2, 7, [1.25, 1.75])], timestep)
    message = (
        "individual 7: the first timestamp 1.25 is not a whole number of timesteps of "
        "0.5 after 1.0, the earliest timestamp of the group"
    )
    if timestep is None:
        message += (
            ". Declare the timestep of the stored timestamps with Schema.with_timestep "
            "if it is not 0.5"
        )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(ValueError, match=f"^group 2: {re.escape(message)}$"):
        _ = Dataset.from_view(view, element_type="individual")


def test_a_start_between_timesteps_of_a_mapped_view_shows_the_stored_timestep():
    view = make_track_view([(2, 5, [1.0, 1.5]), (2, 7, [1.25, 1.75])])
    message = r"timesteps of 1 after 2.0, .* stored timestamps .* if it is not 0.5$"
    with pytest.raises(ValueError, match=message):
        _ = Group.from_view(
            view.map_timestamps(TimestampTransform(0.0, 2.0)), element_type="individual"
        )


def test_a_timestep_that_does_not_fit_names_the_individual():
    view = make_track_view([(2, 5, [0.0, 1.0]), (2, 7, [0.0, 2.5])], 1)
    message = (
        "individual 7: the rows span 2.5, which is not a whole number of timesteps"
    )
    with pytest.raises(ValueError, match=f"^{message}"):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(ValueError, match=f"^group 2: {message}"):
        _ = Dataset.from_view(view, element_type="individual")


@pytest.mark.parametrize("timestep", [None, 0.5])
@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), float("-inf")])
def test_a_timestamp_that_is_not_finite_names_the_individual(
    timestamp: float, timestep: float | None
):
    view = make_track_view([(2, 5, [0.0, 0.5]), (2, 7, [timestamp])], timestep)
    message = "individual 7: timestamps must be finite, got (NaN|-?inf)"
    with pytest.raises(ValueError, match=f"^{message}$"):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(ValueError, match=f"^group 2: {message}$"):
        _ = Dataset.from_view(view, element_type="individual")


# ---------------------------------------------------------------------------
# Dataset.from_file
# ---------------------------------------------------------------------------


def test_dataset_from_file_individual(tmp_path: Path):
    view = make_multi_group_view()
    path = tmp_path / "dataset.arrow"
    view.as_collection().to_store().to_file(path)
    ds = Dataset.from_file(path, element_type="individual")
    assert len(ds) == 2


# ---------------------------------------------------------------------------
# Timestamps of loaded data
# ---------------------------------------------------------------------------


def arange(start: float, stop: float, step: float = 1.0) -> list[float]:
    return np.arange(start, stop, step).tolist()


@pytest.mark.parametrize("element_type", ["individual", "dyad"])
@pytest.mark.parametrize("first", [0, 3, 20])
def test_labels_land_on_their_own_timestamps(
    element_type: Literal["individual", "dyad"], first: int
):
    # The labeled group starts at `first`; the other one always starts at 0.
    dataset = make_track_dataset(
        [
            (0, 0, arange(first, first + 10)),
            (0, 1, arange(first, first + 10)),
            (1, 0, arange(0, 10)),
            (1, 1, arange(0, 10)),
        ],
        element_type,
    )

    recipients = [1] if element_type == "dyad" else None
    annotated = dataset.with_annotations(
        make_chase_labels([(first + 2, first + 4)], recipients),
        category_config=CHASE_CONFIG,
    )

    assert np.flatnonzero(annotated.y).tolist() == [2, 3, 4]
    intervals = annotated.annotations
    assert intervals.start.tolist()[:3] == [first, first + 2, first + 5]
    assert intervals.stop.tolist()[:3] == [first + 1, first + 4, first + 9]


def test_label_in_seconds_lands_after_quantizing_by_the_timestep():
    dataset = make_track_dataset([(0, 0, arange(3, 8, 0.5))], "individual")
    seconds = IntervalTable(np.array([4.0]), np.array([5.5]))
    positions, _ = seconds.quantize(0.5)

    annotated = dataset.with_annotations(
        make_chase_labels([(int(positions.start[0]), int(positions.stop[0]))]),
        category_config=CHASE_CONFIG,
    )

    # Timestamps 4.0, 4.5, 5.0 and 5.5 of a track that starts at 3.0.
    assert np.flatnonzero(annotated.y).tolist() == [2, 3, 4, 5]


@pytest.mark.parametrize("timestep", [0.5, 2])
def test_a_declared_timestep_fills_gaps_and_places_labels(timestep: float):
    timestamps = np.arange(2.0, 14.0, timestep)
    tracks = [
        (0, 0, timestamps[timestamps != 6.0].tolist()),
        (0, 1, [8.0]),
    ]
    dataset = make_track_dataset(tracks, "individual", timestep=timestep)
    positions, _ = IntervalTable(np.array([4.0]), np.array([8.0])).quantize(timestep)

    annotated = dataset.with_annotations(
        make_chase_labels([(int(positions.start[0]), int(positions.stop[0]))]),
        category_config=CHASE_CONFIG,
    )

    labeled = (timestamps >= 4.0) & (timestamps <= 8.0)
    assert annotated.y.tolist() == [*labeled.astype(int).tolist(), 0]


@pytest.mark.parametrize("element_type", ["individual", "dyad"])
@pytest.mark.parametrize(
    ("times", "unused"),
    [([0.0, 0.04, 0.08, 0.12, 0.16], 0.04), ([0.0, 0.079, 0.08, 0.16], 0.079)],
    ids=["twice the spacing", "one extra row"],
)
def test_a_row_that_the_declared_timestep_leaves_out_is_refused(
    element_type: Literal["individual", "dyad"],
    times: list[float],
    unused: float,
    tmp_path: Path,
) -> None:
    on_grid = [0.0, 0.08, 0.16]
    message = (
        "the declared timestep 0.08 leaves out the row of individual 7 at the stored "
        f"timestamp {unused}. Declare the spacing of the rows with "
        "Schema.with_timestep, or load without the rows that are not a whole number of "
        "timesteps after the first row of the individual"
    )
    stored = make_track_view([(2, 5, on_grid), (2, 7, times)], 0.08)
    path = tmp_path / "tracks.arrow"
    stored.to_store().to_file(path)
    for view in (stored, stored.map_timestamps(TimestampTransform(-3.0, 25.0))):
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            _ = Group.from_view(view, element_type=element_type)
        with pytest.raises(ValueError, match=f"^group 2: {re.escape(message)}$"):
            _ = Dataset.from_view(view, element_type=element_type)
    for container in (Group, Dataset):
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = container.from_file(path, element_type=element_type)

    removed = [t for t in times if t in on_grid]
    kept = make_track_dataset([(2, 5, on_grid), (2, 7, removed)], element_type, 0.08)
    assert kept.num_samples == 6


@pytest.mark.parametrize("container", [Dataset, Group])
def test_a_tiny_inferred_timestep_is_refused(container: type[Dataset] | type[Group]):
    # With 5 decimals, sixtieths of a second have a common timestep of 1e-5.
    coarse = np.round(np.arange(24_001) / 60, 5).tolist()
    with pytest.raises(ValueError, match="adds more than 1 GiB; declare the timestep"):
        _ = container.from_view(
            make_track_view([(0, 0, coarse)]), element_type="individual"
        )

    microseconds = np.round(np.arange(3001) / 30, 6).tolist()
    declared = container.from_view(
        make_track_view([(0, 0, microseconds)], timestep=1 / 30),
        element_type="individual",
    )
    assert declared.num_samples == 3001


@pytest.mark.parametrize("container", [Dataset, Group])
@pytest.mark.parametrize("first", [0, 8_991_000])
def test_an_undeclared_uneven_rate_keeps_its_rows(
    container: type[Dataset] | type[Group], first: int
):
    # 8,991,000 steps at 29.97 per second are 300,000 s.
    timestamps = ((first + np.arange(900)) / 29.97).tolist()
    loaded = container.from_view(
        make_track_view([(0, 0, timestamps)]), element_type="individual"
    )
    assert loaded.num_samples == 900


type _Key = int | str | tuple[int | str, int | str]
type _Loaded = dict[_Key, tuple[list[float], list[float]]]
type _Tracks = list[tuple[int, int, list[float]]]


def _loaded(view: TimestampedView) -> _Loaded:
    """Timestamps and ``x`` of each individual, equal for a group and a dataset."""
    group, dataset = (
        {
            key: (
                element.trajectory.timestamps().tolist(),
                element.trajectory.as_collection().column("x").tolist(),
            )
            for key, element in elements
        }
        for elements in (
            Group.from_view(view, element_type="individual"),
            Dataset.from_view(view, element_type="individual").get(0),
        )
    )
    assert group == dataset
    return group


COMPLETE: _Tracks = [(0, 1, [0.0, 1.0, 2.0]), (0, 2, [1.0, 2.0])]
GAPS: _Tracks = [(0, 1, [0.0, 1.0, 3.0, 4.0]), (0, 2, [2.0, 4.0]), (0, 3, [3.0])]
EVERY_40TH: _Tracks = [(0, 1, [0.0, 40.0, 120.0]), (0, 2, [40.0, 80.0])]
LATE: _Tracks = [(0, 1, [10.0, 10.5, 11.5]), (0, 2, [10.5, 11.0])]


@pytest.mark.parametrize("is_declared", [True, False], ids=["declared", "inferred"])
@pytest.mark.parametrize(
    ("tracks", "timestep"),
    [(COMPLETE, 1.0), (GAPS, 1.0), (EVERY_40TH, 40.0), (LATE, 0.5)],
    ids=["complete", "gaps", "every-40th", "late"],
)
@pytest.mark.parametrize(
    "transform",
    [
        TimestampTransform(-100.0, 1.0),
        TimestampTransform(-100.25, 1.0),
        TimestampTransform(10.0, 2.0),
        TimestampTransform(0.0, 0.5),
        TimestampTransform(0.0, 1 / 40),
        TimestampTransform(-3.0, 25.0),
    ],
    ids=["later", "remainder", "row-numbers", "half", "1/40", "x25"],
)
def test_a_mapped_view_loads_like_mapped_timestamps(
    tracks: _Tracks, timestep: float, transform: TimestampTransform, is_declared: bool
) -> None:
    def mapped(t: float) -> float:
        return (t - transform.offset) * transform.scale

    stored = [
        (group, actor, [mapped(t) for t in times]) for group, actor, times in tracks
    ]
    view = make_track_view(tracks, timestep if is_declared else None)
    spacing = timestep * transform.scale if is_declared else None
    actual = _loaded(view.map_timestamps(transform))
    expected = _loaded(make_track_view(stored, spacing))
    assert actual.keys() == expected.keys()
    for key, (timestamps, x) in expected.items():
        np.testing.assert_allclose(actual[key][0], timestamps, rtol=1e-12)
        np.testing.assert_allclose(actual[key][1], x, rtol=1e-12)


def test_loading_counts_the_mapped_timestamps() -> None:
    def positions(view: TimestampedView) -> dict[_Key, list[float]]:
        return {key: timestamps for key, (timestamps, _) in _loaded(view).items()}

    # Shown as 0, 1, 3 and 1, 2.
    by_40 = TimestampTransform(0.0, 1 / 40)
    for timestep in (40.0, None):
        view = make_track_view(EVERY_40TH, timestep).map_timestamps(by_40)
        assert positions(view) == {1: [0.0, 1.0, 2.0, 3.0], 2: [1.0, 2.0]}

    # Shown as 100, 101, 102 and 101, 102. A remainder is subtracted.
    for offset in (-100.0, -100.25):
        view = make_track_view(COMPLETE)
        late = view.map_timestamps(TimestampTransform(offset, 1.0))
        assert positions(late) == {1: [100.0, 101.0, 102.0], 2: [101.0, 102.0]}

    # Shown as 0, 2, 4 and 2, 4, of which 2 is the declared timestep.
    twice = make_track_view(COMPLETE, 1.0).map_timestamps(TimestampTransform(0.0, 2.0))
    assert positions(twice) == {1: [0.0, 1.0, 2.0], 2: [1.0, 2.0]}


@pytest.mark.parametrize("timestep", [49.0, 93.0, 98.0])
def test_a_mapped_view_keeps_the_recorded_values(timestep: float) -> None:
    assert 1 / (1 / timestep) != timestep
    view = make_track_view([(0, 1, [timestep * row for row in (0, 1, 3, 4)])])
    mapped = view.map_timestamps(TimestampTransform(0.0, 1 / timestep))
    _, x = _loaded(mapped)[1]
    assert x == [0.0, 1.0, 1.5, 2.0, 3.0]


def test_a_declared_timestep_shown_as_one_keeps_the_transform() -> None:
    by_49 = TimestampTransform(0.0, 1 / 49)
    assert 49 * by_49.scale != 1
    view = make_track_view([(0, 1, [0.0, 49.0, 147.0])], 49.0).map_timestamps(by_49)
    ((_, loaded),) = Group.from_view(view, element_type="individual")
    transform = loaded.trajectory.timestamp_transform
    assert transform is not None
    assert transform.scale == by_49.scale


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_loading_refuses_the_scale_that_sorting_refuses(scale: float) -> None:
    view = make_track_view([(0, 1, [0.0, 1.0])]).map_timestamps(
        TimestampTransform(0.0, scale)
    )
    with pytest.raises(ValueError, match="scale"):
        _ = view.sort()
    with pytest.raises(ValueError, match="^individual 1: .* scale"):
        _ = Group.from_view(view, element_type="individual")
    with pytest.raises(ValueError, match="^group 0: individual 1: .* scale"):
        _ = Dataset.from_view(view, element_type="individual")


def test_a_dyad_needs_two_individuals() -> None:
    times = [0.0, 1.0]
    needs_two = "a dyad needs two individuals, got 1"
    with pytest.raises(ValueError, match=needs_two):
        _ = Group.from_view(make_track_view([(0, 1, times)]), element_type="dyad")
    with pytest.raises(ValueError, match=f"group 2: {needs_two}"):
        _ = make_track_dataset([(1, 1, times), (1, 2, times), (2, 1, times)], "dyad")

    one, two = make_quantized(times, times), make_quantized(times, times)
    with pytest.raises(ValueError, match=needs_two):
        _ = Group.from_trajectories({1: one}, actor_dtype=int, element_type="dyad")
    with pytest.raises(ValueError, match=f"group 'cage_2': {needs_two}"):
        _ = Dataset.from_trajectories(
            {"cage_1": {1: one, 2: two}, "cage_2": {1: one}},
            group_dtype=CategoricalDType(["cage_1", "cage_2"]),
            actor_dtype=int,
            element_type="dyad",
        )
    with pytest.raises(ValueError, match="group 1: .* got 0"):
        _ = Dataset.from_trajectories(
            {1: {}}, group_dtype=int, actor_dtype=int, element_type="dyad"
        )
    with pytest.raises(
        ValueError, match="group 1: trajectories contains no individual$"
    ):
        _ = Dataset.from_trajectories(
            {1: {}}, group_dtype=int, actor_dtype=int, element_type="individual"
        )
