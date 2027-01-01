"""Distances and pins of the draws by neighbor rank."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from tests._columns import build_dyad_annotations, make_keypoint_track
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.group import AnnotatedGroup
from vassi.containers.sampling import DistanceMatrix, Sampler
from vassi.containers.scoping import interaction_scope
from vassi.postural_features.expressions.temporal import Point
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Rows = np.ndarray[tuple[int], np.dtype[np.uint64]]
type _Pins = np.ndarray[tuple[int], np.dtype[np.int64]]
type _Distances = DistanceMatrix | dict[int | str, DistanceMatrix] | None
type _Container = AnnotatedGroup | AnnotatedDataset
type _Points = dict[str, npt.NDArray[np.float64]]

N_TIMESTAMPS = 10
#: The x position of each actor, by column. The nearest actor differs.
POSITIONS = {
    "a": {1: 0.0, 2: 1.0, 3: 3.0},
    "b": {1: 0.0, 2: 3.0, 3: 1.0},
}


def _points() -> _Points:
    """The keypoints of the actors, by column: one row per actor."""
    points = {column: np.zeros((3, N_TIMESTAMPS, 1, 2)) for column in POSITIONS}
    for column, positions in POSITIONS.items():
        for actor, x in positions.items():
            points[column][actor - 1, ..., 0] = x
    return points


def _dataset(points: _Points) -> AnnotatedDataset:
    """Two groups in which actor 1 acts on 2, 2 on 3 and 3 on 1.

    Actors 2 and 3 exchange their tracks in group 2, which changes the ranks.
    """
    rows: list[tuple[int | str, int | str, int, int, str]] = [
        (actor, recipient, 2, 6, "act") for actor, recipient in ((1, 2), (2, 3), (3, 1))
    ]
    table = build_dyad_annotations(
        rows * 2,
        ["bg", "act"],
        group_values=[group for group in (1, 2) for _ in rows],
    )
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        actor: make_keypoint_track(
            np.arange(N_TIMESTAMPS, dtype=float),
            {column: of_actors[actor - 1] for column, of_actors in points.items()},
        )
        for actor in (1, 2, 3)
    }
    dataset = Dataset.from_trajectories(
        {
            1: trajectories,
            2: {1: trajectories[1], 2: trajectories[3], 3: trajectories[2]},
        },
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    return dataset.with_annotations(
        table, category_config=CategoryConfig(["bg", "act"], "bg")
    )


DATASET = _dataset(_points())
CONTAINERS: dict[str, _Container] = {"group": DATASET.get(1), "dataset": DATASET}
every_container = pytest.mark.parametrize(
    "container", CONTAINERS.values(), ids=CONTAINERS
)


def _where(
    sampler: Sampler, column: str, dm: _Distances = None
) -> tuple[_Rows, _Distances]:
    return sampler.where(neighbor_rank=[0], keypoint_key=column, dm=dm)


def _draw(
    sampler: Sampler, column: str, dm: _Distances = None
) -> tuple[_Rows, _Distances]:
    rows, distances, _ = sampler.subsample_foreground_with_other(
        {0: 1.0}, keypoint_key=column, dm=dm, random_state=0
    )
    return rows, distances


type _Call = Callable[[Sampler, str, _Distances], tuple[_Rows, _Distances]]
every_call = pytest.mark.parametrize("call", [_where, _draw], ids=["where", "draw"])


def _sampler(container: _Container) -> Sampler:
    return Sampler(container, random_state=0)


@every_container
def test_an_unknown_category_is_named_before_the_column(container: _Container) -> None:
    with pytest.raises(ValueError, match="'typo' is no category"):
        _ = _sampler(container).where(
            category=interaction_scope.AnyDyad("typo"),
            neighbor_rank=[0],
            keypoint_key="missing",
        )


@every_container
@every_call
def test_each_column_has_its_own_distances(container: _Container, call: _Call) -> None:
    by_a, _ = call(_sampler(container), "a", None)
    by_b, _ = call(_sampler(container), "b", None)
    assert not np.array_equal(by_a, by_b)

    sampler = _sampler(container)
    _ = call(sampler, "a", None)
    np.testing.assert_array_equal(call(sampler, "b", None)[0], by_b)
    np.testing.assert_array_equal(call(sampler, "a", None)[0], by_a)


@every_call
def test_each_group_has_its_own_distances(call: _Call) -> None:
    first, second = (call(_sampler(DATASET.get(g)), "a", None)[0] for g in (1, 2))
    assert not np.array_equal(first, second)
    rows, _ = call(_sampler(DATASET), "a", None)
    offset = DATASET.get(1).num_samples
    assert rows.tolist() == [*first.tolist(), *(second + offset).tolist()]


@every_call
def test_a_numpy_integer_names_a_group(call: _Call) -> None:
    of_b = DATASET.distance_matrix("b")
    groups = cast("list[int]", list(np.unique(np.array([1, 2, 1]))))
    by_b, _ = call(_sampler(DATASET), "a", {group: of_b[group] for group in groups})
    np.testing.assert_array_equal(by_b, call(_sampler(DATASET), "a", {**of_b})[0])


@every_call
def test_distances_of_a_number_without_a_group_are_ignored(call: _Call) -> None:
    of_b = DATASET.distance_matrix("b")
    rows, distances = call(_sampler(DATASET), "a", {**of_b, 9: of_b[1]})
    np.testing.assert_array_equal(rows, call(_sampler(DATASET), "a", {**of_b})[0])
    assert isinstance(distances, dict)
    assert list(distances) == [1, 2]


@every_call
def test_distances_of_a_label_without_a_group_are_ignored(
    call: _Call, annotated_three_actor_dataset_with_named_groups: AnnotatedDataset
) -> None:
    whole = annotated_three_actor_dataset_with_named_groups
    selected = whole.with_selection(
        [("session_a", actor) for actor in ("alice", "bob", "carol")]
    )
    dm: _Distances = whole.distance_matrix("keypoints")
    rows, distances = call(_sampler(selected), "keypoints", dm)
    assert rows.size > 0
    np.testing.assert_array_equal(rows, call(_sampler(selected), "keypoints", None)[0])
    assert isinstance(distances, dict)
    assert list(distances) == ["session_a"]


def test_refused_distances_leave_the_generator_as_it_is() -> None:
    generator = np.random.default_rng(0)
    before = generator.bit_generator.state
    refused: list[tuple[_Container, _Distances]] = [
        (DATASET, {"1": DATASET.distance_matrix("b")[1]}),
        (DATASET.get(1), {}),
    ]
    for container, dm in refused:
        with pytest.raises(TypeError):
            _ = Sampler(container).subsample_foreground_with_other(
                {0: 1.0}, keypoint_key="a", dm=dm, random_state=generator
            )
        assert generator.bit_generator.state == before


@pytest.mark.parametrize("key", ["1", True])
@every_call
def test_a_numbered_group_is_named_by_a_number(key: int | str, call: _Call) -> None:
    dm: _Distances = {key: DATASET.distance_matrix("b")[1]}
    expected = f"^dm: {key!r} is no group id; the group ids are integers$"
    with pytest.raises(TypeError, match=expected):
        _ = call(_sampler(DATASET), "a", dm)


@pytest.mark.parametrize("whole", [False, True], ids=["group", "dataset"])
@every_call
def test_the_distances_of_a_column_are_computed_once(whole: bool, call: _Call) -> None:
    points = _points()
    dataset = _dataset(points)
    container = dataset if whole else dataset.get(1)
    sampler = _sampler(container)
    chained = sampler.with_excluded(np.array([], dtype=np.int64))
    before, _ = call(sampler, "a", None)

    # The store shares this memory: distances computed from here on differ.
    points["a"][...] = points["b"]
    np.testing.assert_array_equal(call(sampler, "a", None)[0], before)
    np.testing.assert_array_equal(call(chained, "a", None)[0], before)
    assert not np.array_equal(call(_sampler(container), "a", None)[0], before)


@every_container
@every_call
def test_an_unknown_column_is_refused_next_to_cached_distances(
    container: _Container, call: _Call
) -> None:
    sampler = _sampler(container)
    _ = call(sampler, "a", None)
    with pytest.raises(KeyError, match="no column 'zz'"):
        _ = call(sampler, "zz", None)


@every_container
@every_call
def test_passed_distances_hold_for_one_call(container: _Container, call: _Call) -> None:
    by_a, _ = call(_sampler(container), "a", None)
    by_b, of_b = call(_sampler(container), "b", None)

    sampler = _sampler(container)
    np.testing.assert_array_equal(call(sampler, "a", of_b)[0], by_b)
    np.testing.assert_array_equal(call(sampler, "a", None)[0], by_a)


@pytest.mark.parametrize("whole", [False, True], ids=["group", "dataset"])
@every_call
def test_directed_distances_hold_for_one_call(whole: bool, call: _Call) -> None:
    # Actor 2 is the nearest to actor 1. Actor 3 is the nearest to its first keypoint.
    pose = np.zeros((3, N_TIMESTAMPS, 2, 2))
    pose[..., 0] = np.array([[0.0, 10.0], [11.0, 20.0], [-3.0, -20.0]])[:, None]
    dataset = _dataset({"pose": pose})
    container = dataset if whole else dataset.get(1)
    directed = container.distance_matrix(Point("pose", 2).select([0]), "pose")
    of_group = directed[1] if isinstance(directed, dict) else directed
    assert of_group.rank()[0].tolist() == [[-1, 1, 0], [0, -1, 1], [0, 1, -1]]

    by_default, _ = call(_sampler(container), "pose", None)
    by_directed, _ = call(_sampler(container), "pose", directed)
    assert not np.array_equal(by_directed, by_default)

    sampler = _sampler(container)
    for _ in range(2):
        np.testing.assert_array_equal(call(sampler, "pose", directed)[0], by_directed)
        np.testing.assert_array_equal(call(sampler, "pose", None)[0], by_default)


@every_container
def test_chained_samplers_keep_columns_apart(container: _Container) -> None:
    by_b, _ = _where(_sampler(container), "b")
    first = _sampler(container)
    _ = _where(first, "a")
    chained = first.with_excluded(np.array([], dtype=np.int64))
    np.testing.assert_array_equal(_where(chained, "b")[0], by_b)
    np.testing.assert_array_equal(_where(first, "b")[0], by_b)


@every_container
def test_an_empty_mapping_does_not_keep_passed_distances(
    container: _Container,
) -> None:
    by_a, _ = _where(_sampler(container), "a")
    _, of_b = _where(_sampler(container), "b")
    sampler = _sampler(container)
    rows, _, after = sampler.subsample_foreground_with_other(
        {}, keypoint_key="a", dm=of_b
    )
    assert rows.size == 0
    np.testing.assert_array_equal(_where(after, "a")[0], by_a)


SIZES: dict[int | tuple[int, ...], int | float] = {0: 2, 1: 2}


def _pools(container: _Container) -> tuple[_Rows, _Rows]:
    """The rows that a draw with rank 0 and with rank 1 chooses from."""
    whole = [
        _sampler(container).subsample_foreground_with_other(
            {rank: 1.0}, keypoint_key="a"
        )[0]
        for rank in (0, 1)
    ]
    return whole[0], whole[1]


def _drawn_with(container: _Container, pins: _Pins) -> tuple[set[int], Sampler]:
    sampler = _sampler(container).with_pinned(pins)
    rows, _, after = sampler.subsample_foreground_with_other(SIZES, keypoint_key="a")
    assert rows.tolist() == sorted(set(rows.tolist()))
    assert set(pins.tolist()) <= set(rows.tolist())
    return set(rows.tolist()), after


@every_container
def test_a_pin_counts_toward_the_key_that_covers_it(container: _Container) -> None:
    rank_0, rank_1 = (set(pool.tolist()) for pool in _pools(container))
    assert not rank_0 & rank_1

    two_of_rank_0 = np.array(sorted(rank_0)[:2])
    rows, _ = _drawn_with(container, two_of_rank_0)
    assert rows & rank_0 == set(two_of_rank_0.tolist())
    assert len(rows & rank_1) == 2

    one_of_each = np.array([min(rank_0), min(rank_1)])
    rows, _ = _drawn_with(container, one_of_each)
    assert (len(rows & rank_0), len(rows & rank_1)) == (2, 2)


@every_container
def test_a_pin_of_no_key_counts_toward_none(container: _Container) -> None:
    rank_0, rank_1 = (set(pool.tolist()) for pool in _pools(container))
    rows, _ = _drawn_with(container, np.array([0, 1]))
    assert not {0, 1} & (rank_0 | rank_1)
    assert (len(rows & rank_0), len(rows & rank_1), len(rows)) == (2, 2, 6)


@every_container
def test_a_pin_counts_toward_one_key_only(container: _Container) -> None:
    rank_0, _ = _pools(container)
    sampler = _sampler(container).with_pinned(rank_0[:1])
    rows, _, _ = sampler.subsample_foreground_with_other(
        {0: 1, (0, 1): 1}, keypoint_key="a"
    )
    assert len(rows) == 2


@every_container
def test_pins_are_used_up_by_the_draw(container: _Container) -> None:
    pins = np.array([0, 1])
    rows, after = _drawn_with(container, pins)
    assert after.pinned.size == 0
    assert set(after.excluded.tolist()) == rows
    again, _, _ = after.subsample_foreground_with_other(SIZES, keypoint_key="a")
    assert not rows & set(again.tolist())


@every_container
def test_an_empty_mapping_leaves_the_pins(container: _Container) -> None:
    sampler = _sampler(container).with_pinned(np.array([0, 1]))
    rows, _, after = sampler.subsample_foreground_with_other({}, keypoint_key="a")
    assert rows.size == 0
    assert after.pinned.tolist() == [0, 1]
