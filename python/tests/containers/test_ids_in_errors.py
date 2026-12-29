"""Errors name the ids of a categorical type by their labels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest

from tests._columns import make_quantized_with_keypoints
from tests.containers.conftest import (
    make_categorical_annotations,
    make_trajectory_with_annotation,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.group import AnnotatedGroup, Group
from vassi.containers.sampling import (
    DistanceMatrix,
    KernelExtractor,
    NeighborExtractor,
    Sampler,
)
from vassi.containers.scoping import source_scope
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView

type _ByGroup = dict[int | str, DistanceMatrix]
type _Distances = DistanceMatrix | _ByGroup
type _Call = Callable[[Sampler, _Distances], _Distances]

ANIMALS = CategoricalDType(["mouse", "rat", "vole"])
CAGES = CategoricalDType(["cage_1", "cage_2"])
CONFIG = CategoryConfig(["bg", "chase"], "bg")

_Speed = np.ndarray[tuple[int, int], np.dtype[np.float64]]
SpeedScope = (
    source_scope.Actor[_Speed]
    | source_scope.Recipient[_Speed]
    | source_scope.Dyad[_Speed]
    | source_scope.Group[_Speed]
)


def _trajectory(num_keypoints: int, x: float = 0.0) -> QuantizedTrajectoryView:
    points = [(x, 0.0)] * (2 * num_keypoints)
    return make_quantized_with_keypoints([0.0, 1.0], points, num_keypoints)


def _group(keypoints: dict[str, int]) -> Group:
    """The dyads of animals with this number of keypoints each."""
    return Group.from_trajectories(
        {animal: _trajectory(count) for animal, count in keypoints.items()},
        actor_dtype=ANIMALS,
        element_type="dyad",
    )


def _view(starts: list[float], cages: list[str]) -> TimestampedView:
    """One animal per entry, with three rows from its start on."""
    schema = (
        Schema()
        .column("t", float, None)
        .column("animal", ANIMALS, None)
        .column("cage", CAGES, None)
        .with_timestamp_key("t")
        .with_identity_key("animal")
        .with_group_key("cage")
        .with_timestep(1)
    )
    animals = ["mouse", "rat"] * (len(starts) // 2)
    animal_codes = ANIMALS.encode_array(np.repeat(animals, 3))
    cage_codes = CAGES.encode_array(np.repeat(cages, 3))
    store = (
        DataStore(schema)
        .with_column("t", np.concatenate([start + np.arange(3.0) for start in starts]))
        .with_column("animal", animal_codes)
        .with_column("cage", cage_codes)
    )
    return TimestampedView(store.as_view(), schema)


def test_distances_of_other_individuals() -> None:
    def annotated(animals: tuple[str, str]) -> AnnotatedGroup:
        group = _group(dict.fromkeys(animals, 1))
        chase = np.tile([0.0, 1.0], (group.num_samples, 1))
        predicted = group.with_predictions(chase, category_config=CONFIG).discretize()
        table = predicted.predictions.select_metadata_columns(
            ["category", "actor", "recipient"]
        )
        return group.with_annotations(table, category_config=CONFIG)

    distances = annotated(("mouse", "rat")).distance_matrix("keypoints")
    assert isinstance(distances, DistanceMatrix)
    sampler = annotated(("mouse", "vole")).sampler(random_state=0)
    with pytest.raises(KeyError, match="individual 'vole' "):
        _ = sampler.where(neighbor_rank=[0], keypoint_key="keypoints", dm=distances)


def test_distances_between_different_numbers_of_keypoints() -> None:
    expected = "^individual 'rat' has 3 keypoints in column 'keypoints', expected 2$"
    with pytest.raises(ValueError, match=expected):
        _ = _group({"mouse": 2, "rat": 3}).distance_matrix("keypoints")


def test_individuals_between_the_steps_of_a_shared_grid() -> None:
    view = _view([0.0, 0.0, 0.0, 0.5], ["cage_1", "cage_1", "cage_2", "cage_2"])
    with pytest.raises(ValueError, match="group 'cage_2'"):
        _ = Dataset.from_view(view, element_type="individual")


#: The distance between the mouse and the vole of each cage.
APART = {"cage_1": 1.0, "cage_2": 2.0}


def _two_cages(
    element_type: Literal["individual", "dyad"],
    animals: CategoricalDType = ANIMALS,
    cages: CategoricalDType = CAGES,
) -> Dataset:
    """A mouse and a vole in each cage of ``APART`` that ``cages`` lists, with two
    timestamps."""
    return Dataset.from_trajectories(
        {
            cage: {"mouse": _trajectory(1), "vole": _trajectory(1, distance)}
            for cage, distance in APART.items()
            if cage in cages.categories
        },
        group_dtype=cages,
        actor_dtype=animals,
        element_type=element_type,
    )


def _dyads(
    animals: CategoricalDType = ANIMALS, cages: CategoricalDType = CAGES
) -> Dataset:
    return _two_cages("dyad", animals, cages)


SPEED = np.zeros((2, 1))
MISSING_ARRAYS = [
    (source_scope.Actor({"mouse": SPEED}), "actor 'vole'"),
    (source_scope.Recipient({"vole": SPEED}), "recipient 'mouse'"),
    (source_scope.Dyad({("mouse", "vole"): SPEED}), "dyad ('vole', 'mouse')"),
    (source_scope.Group({"cage_1": SPEED}), "group 'cage_2'"),
    (
        source_scope.Actor({("cage_1", "mouse"): SPEED}),
        "actor 'vole' in group 'cage_1'",
    ),
    (
        source_scope.Group(
            {"cage_1": SPEED, "cage_2": source_scope.Dyad({("vole", "mouse"): SPEED})}
        ),
        "dyad ('mouse', 'vole') in group 'cage_2'",
    ),
]


def _speed_extractor(scope: SpeedScope) -> KernelExtractor:
    kernel = concatenate([Point("pose", 1).flatten(), Scalar("speed", 1)]).compile()
    return KernelExtractor(
        kernel, {"keypoints": "pose"}, additional_sources={"speed": scope}
    )


@pytest.mark.parametrize(("scope", "subject"), MISSING_ARRAYS)
def test_an_element_without_an_array(scope: SpeedScope, subject: str) -> None:
    with pytest.raises(ValueError, match="no array") as raised:
        _ = Sampler(_dyads()).sample(1.0, _speed_extractor(scope))
    assert str(raised.value) == f"source 'speed' has no array for {subject}"


@pytest.mark.parametrize(
    "scope",
    [
        source_scope.Recipient({"mouse": SPEED}),
        source_scope.Dyad({("mouse", "vole"): SPEED}),
    ],
)
def test_an_array_per_recipient_for_individuals(scope: SpeedScope) -> None:
    mouse = Group.from_trajectories(
        {"mouse": _trajectory(1)}, actor_dtype=ANIMALS, element_type="individual"
    )
    expected = "^source 'speed' has an array per (recipient|dyad), but the elements are"
    with pytest.raises(ValueError, match=expected):
        _ = Sampler(mouse).sample(1.0, _speed_extractor(scope))


def test_an_array_for_a_neighbor() -> None:
    pairs: dict[tuple[int | str, int | str], _Speed] = {
        ("mouse", "vole"): SPEED,
        ("vole", "mouse"): SPEED,
    }
    in_cage = source_scope.Dyad({**pairs, ("vole", "mouse"): np.zeros((3, 1))})
    in_cages = source_scope.Group(
        {"cage_1": source_scope.Dyad(pairs), "cage_2": in_cage}
    )
    individuals = _two_cages("individual")
    for container, scope, prefix in [
        (individuals, in_cages, "group 'cage_2': "),
        (individuals.get("cage_2"), in_cage, ""),
    ]:
        extractor = NeighborExtractor(
            _speed_extractor(scope), keypoint_key="keypoints", k=1
        )
        with pytest.raises(ValueError, match="spans 3") as raised:
            _ = Sampler(container).sample(1.0, extractor)
        assert str(raised.value) == (
            f"{prefix}dyad ('vole', 'mouse'): source 'speed' spans 3 timestamp(s), "
            "but the element spans 2"
        )


def test_a_result_of_another_length() -> None:
    dyads = _dyads()
    proba = np.full((dyads.num_samples, 2), 0.5)
    predicted = dyads.with_predictions(proba, category_config=CONFIG)
    of_dyad = "actor 'mouse', recipient 'vole'"
    for container, element in (
        (predicted, f"(group 'cage_1', {of_dyad})"),
        (predicted.get("cage_1"), f"({of_dyad})"),
    ):
        with pytest.raises(ValueError, match="expected length 2, got 1") as raised:
            _ = container.smooth_with(lambda column: column[:1])
        expected = f"smooth_with result for element {element} category 'bg': "
        assert str(raised.value).startswith(expected)


@pytest.mark.parametrize(
    ("scope", "role"),
    [
        (source_scope.Actor({"dog": SPEED}), "actor"),
        (source_scope.Actor({("cage_1", "dog"): SPEED}), "actor"),
        (source_scope.Recipient({"dog": SPEED}), "recipient"),
        (source_scope.Dyad({("mouse", "dog"): SPEED}), "recipient"),
        (source_scope.Group({"dog": SPEED}), "group"),
        (source_scope.Group({"cage_1": source_scope.Actor({"dog": SPEED})}), "actor"),
    ],
)
def test_an_array_for_an_unknown_id(scope: SpeedScope, role: str) -> None:
    with pytest.raises(ValueError, match="of source 'speed': 'dog' is no") as raised:
        _ = Sampler(_dyads()).sample(1.0, _speed_extractor(scope))
    ids = "'cage_1', 'cage_2'" if role == "group" else "'mouse', 'rat', 'vole'"
    expected = f": 'dog' is no {role} id; the {role} ids are {ids}"
    assert str(raised.value).endswith(expected)


def test_distances_of_an_unknown_group() -> None:
    dyads = _chasing_mouse()
    distances = dyads.distance_matrix("keypoints")["cage_1"]
    expected = "^dm: 'cage_9' is no group id; the group ids are 'cage_1', 'cage_2'$"
    with pytest.raises(ValueError, match=expected):
        _ = Sampler(dyads).where(
            neighbor_rank=[0], keypoint_key="keypoints", dm={"cage_9": distances}
        )


def _where(sampler: Sampler, dm: _Distances) -> _Distances:
    _, used = sampler.where(neighbor_rank=[0], keypoint_key="keypoints", dm=dm)
    assert used is not None
    return used


def _draw(sampler: Sampler, dm: _Distances) -> _Distances:
    _, used, _ = sampler.subsample_foreground_with_other(
        {}, keypoint_key="keypoints", dm=dm
    )
    return used


every_call = pytest.mark.parametrize("call", [_where, _draw], ids=["where", "draw"])


def _chasing_mouse() -> AnnotatedDataset:
    return _dyads().with_annotations(_chase(["mouse"]), category_config=CONFIG)


def _assert_refused(call: Callable[[], object], got: str) -> None:
    with pytest.raises(ValueError, match="^dm has another list") as raised:
        _ = call()
    assert str(raised.value) == (
        "dm has another list of individual ids than the container: expected 'mouse', "
        f"'rat', 'vole', got {got}. Compute dm for the same container, or leave it out"
    )


@pytest.mark.parametrize(
    ("animals", "difference"),
    [
        (
            ["vole", "rat", "mouse"],
            "index 0: expected 'mouse', got 'vole'",
        ),
        (["mouse", "vole"], "index 1: expected 'rat', got 'vole'"),
    ],
    ids=["order", "fewer"],
)
@every_call
def test_distances_with_another_list_of_individuals(
    call: _Call, animals: list[str], difference: str
) -> None:
    listed = ", ".join(f"'{animal}'" for animal in animals)
    got = f"{listed}. The first difference is at {difference}"
    dyads = _chasing_mouse()
    dm: _ByGroup = _dyads(CategoricalDType(animals)).distance_matrix("keypoints")
    _assert_refused(lambda: call(Sampler(dyads), dm), got)
    in_cage = Sampler(dyads.get("cage_2"))
    _assert_refused(lambda: call(in_cage, dm["cage_2"]), got)


@pytest.mark.parametrize(
    "lists",
    [
        [["cage_2", "cage_1"]],
        [["cage_0", "cage_1", "cage_2"]],
        [["cage_1"], ["cage_2"]],
    ],
    ids=["order", "more", "two datasets"],
)
@every_call
def test_distances_are_looked_up_by_the_name_of_the_group(
    call: _Call, lists: list[list[str]]
) -> None:
    given: _ByGroup = {}
    for cages in lists:
        given |= _dyads(cages=CategoricalDType(cages)).distance_matrix("keypoints")
    dyads = _chasing_mouse()
    used = call(Sampler(dyads), given)
    assert isinstance(used, dict)
    assert {cage: used[cage].matrix[0, 0, 1] for cage in used} == APART
    _ = call(Sampler(dyads.get("cage_2")), given["cage_2"])


@every_call
def test_distances_with_ids_of_another_type(call: _Call) -> None:
    dyads = _chasing_mouse()
    numbered = Group.from_trajectories(
        {0: _trajectory(1), 2: _trajectory(1)}, actor_dtype=int, element_type="dyad"
    )
    dm = numbered.distance_matrix("keypoints")
    _assert_refused(lambda: call(Sampler(dyads), {"cage_2": dm}), "integers")
    in_cage = Sampler(dyads.get("cage_2"))
    _assert_refused(lambda: call(in_cage, dm), "integers")


@every_call
def test_distances_with_an_equal_list_of_ids(call: _Call) -> None:
    dyads = _chasing_mouse()
    lists = (CategoricalDType(dtype.categories) for dtype in (ANIMALS, CAGES))
    dm: _ByGroup = _dyads(*lists).distance_matrix("keypoints")
    _ = call(Sampler(dyads), dm)
    _ = call(Sampler(dyads.get("cage_2")), dm["cage_2"])


def _column(dtype: CategoricalDType, labels: list[str]) -> Column:
    buffer = ColumnBuffer(dtype, (len(labels),))
    buffer.extend(dtype.encode_array(np.array(labels)))
    return buffer.into_column()


def _chase(
    actors: list[str],
    intervals: list[tuple[int, int]] | None = None,
    animals: CategoricalDType = ANIMALS,
) -> QuantizedIntervalTable:
    """Intervals of these actors toward the other animal in the second cage."""
    starts, stops = zip(*(intervals or [(0, 0)] * len(actors)), strict=True)
    others = ["vole" if actor == "mouse" else "mouse" for actor in actors]
    return (
        make_categorical_annotations(
            list(starts), list(stops), ["chase"] * len(actors), CONFIG.categories
        )
        .with_column("actor", _column(animals, actors))
        .with_column("recipient", _column(animals, others))
        .with_column("group", _column(CAGES, ["cage_2"] * len(actors)))
    )


def test_overlapping_intervals() -> None:
    """The error shows the intervals as the element has them, from 10 to 29."""
    points = [(0.0, 0.0)] * 20
    track = make_quantized_with_keypoints([10.0 + t for t in range(20)], points, 1)
    animals: dict[int | str, QuantizedTrajectoryView] = {"mouse": track, "vole": track}
    dyads = Dataset.from_trajectories(
        {"cage_2": animals},
        group_dtype=CAGES,
        actor_dtype=ANIMALS,
        element_type="dyad",
    )
    intervals = [(12, 14), (0, 3), (5, 8), (12, 15), (14, 18)]
    chase = _chase(["vole"] + ["mouse"] * 4, intervals)
    of_dyad = "actor 'mouse', recipient 'vole'"
    shown = "overlap within its timestamps: 12 to 15 and 14 to 18. "
    with pytest.raises(ValueError, match=f"of group 'cage_2', {of_dyad} {shown}"):
        _ = dyads.with_annotations(chase, category_config=CONFIG)
    of_group = chase.select_metadata_columns(["category", "actor", "recipient"])
    with pytest.raises(ValueError, match=f"the intervals of {of_dyad} {shown}"):
        _ = dyads.get("cage_2").with_annotations(of_group, category_config=CONFIG)


def test_an_id_column_with_fewer_labels() -> None:
    chase = _chase(["mouse"], animals=CategoricalDType(["mouse", "vole"]))
    message = (
        "column 'actor' .*: expected 'mouse', 'rat', 'vole', got 'mouse', 'vole'. "
        "The first difference is at index 1: expected 'rat', got 'vole'$"
    )
    with pytest.raises(ValueError, match=message):
        _ = _dyads().with_annotations(chase, category_config=CONFIG)


@pytest.mark.parametrize("divide", ["split", "k_fold"])
def test_a_category_of_one_actor(divide: str) -> None:
    annotated = _dyads().with_annotations(_chase(["vole"]), category_config=CONFIG)
    actor = r"1 actor \(actor 'vole' of group 'cage_2'\)"
    with pytest.raises(ValueError, match=f"'chase' occurs only for {actor}, but each"):
        _ = (
            annotated.split(0.5, random_state=0)
            if divide == "split"
            else annotated.k_fold(2, random_state=0)
        )


@pytest.mark.parametrize(
    ("column", "problem"),
    [
        ("annotation", "dtype categorical, expected float64$"),
        ("x", r"shape \(2,\), expected \(T, N, 2\): "),
    ],
)
def test_distances_of_a_column_without_points(column: str, problem: str) -> None:
    track = make_trajectory_with_annotation([0.0, 1.0], [0, 1], ["bg", "chase"])
    group = Group.from_trajectories(
        {"mouse": track, "vole": track}, actor_dtype=ANIMALS, element_type="dyad"
    )
    with pytest.raises(ValueError, match=f"^column '{column}' has {problem}"):
        _ = group.distance_matrix(column)
