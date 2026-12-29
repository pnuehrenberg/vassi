"""Features toward the nearest neighbors, compared with the features of dyads."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, Self, cast, override

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from tests._columns import make_keypoint_track
from tests.containers.conftest import make_categorical_annotations
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
)
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.containers.protocols import ensure_valid_classifier
from vassi.containers.sampling import (
    BaseExtractor,
    CombinedExtractor,
    KernelExtractor,
    NeighborExtractor,
)
from vassi.containers.scoping import source_scope
from vassi.postural_features import concatenate
from vassi.postural_features.common import distance, speed
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.postural_features.kernel import Kernel
from vassi.postural_features.window import WindowAggregator, WindowedKernel
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Kind = Literal["individual", "dyad"]
type _Pair = tuple[int | str, int | str]
type _Key = tuple[int | str, int | str | _Pair]
type _Floats = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type _Tracks = dict[int | str, dict[int | str, QuantizedTrajectoryView]]

POINTS = 3
BODY = Point("keypoints", POINTS)
HEAD = BODY.select([0])
ACTOR, RECIPIENT = Point("actor", POINTS), Point("recipient", POINTS)
CONFIG = CategoryConfig(["a", "b"], "b")


def _walk(rng: np.random.Generator, start: int, rows: int) -> QuantizedTrajectoryView:
    """Whole numbers, which give equal distances often, with missing points and rows."""
    center = rng.integers(-1, 2, size=(rows, 1, 2)).cumsum(axis=0)
    points = np.asarray(center + rng.integers(0, 2, size=(rows, POINTS, 2)), np.float64)
    points[rng.random((rows, POINTS)) < 0.1] = np.nan
    points[rng.random(rows) < 0.1] = np.nan
    timestamps = np.arange(start, start + rows, dtype=np.float64)
    return make_keypoint_track(timestamps, {"keypoints": points})


def _tracks(sizes: dict[int, int]) -> _Tracks:
    """Tracks with different spans. That of individual 2 is empty in each group."""
    rng = np.random.default_rng(0)

    def track(individual: int) -> QuantizedTrajectoryView:
        if individual == 2:
            return Dyad(_walk(rng, 0, 5), _walk(rng, 10, 5)).trajectory
        return _walk(rng, int(rng.integers(0, 20)), int(rng.integers(10, 40)))

    return {group: {i: track(i) for i in range(n)} for group, n in sizes.items()}


def _dataset(tracks: _Tracks, kind: _Kind) -> Dataset:
    return Dataset.from_trajectories(
        tracks, group_dtype=int, actor_dtype=int, element_type=kind
    )


@dataclass
class World:
    """The elements that are tested, and all dyads of their groups."""

    elements: Dataset
    dyads: Dataset


@pytest.fixture(params=["individual", "dyad"])
def world(request: pytest.FixtureRequest) -> World:
    dyads = _dataset(_tracks({0: 6, 1: 2, 3: 5}), "dyad")
    if request.param == "dyad":
        return World(dyads, dyads)
    # Group 4 has one individual, which does not have neighbors.
    tracks = _tracks({0: 6, 1: 2, 3: 5, 4: 1})
    return World(_dataset(tracks, "individual"), dyads)


def _elements(
    dataset: Dataset,
) -> Iterator[tuple[_Key, Individual | Dyad, slice]]:
    for key, first, last in dataset.element_ranges():
        yield key, dataset.get(key[0]).get(key[1]), slice(first, last)


def _features(container: Dataset | Group, extractor: BaseExtractor) -> _Floats:
    return container.sampler().sample(1.0, extractor)[0]


def _by_element(dataset: Dataset, extractor: BaseExtractor) -> dict[_Key, _Floats]:
    features = _features(dataset, extractor)
    return {key: features[rows] for key, _, rows in _elements(dataset)}


def _expected(
    world: World,
    pair: BaseExtractor,
    k: int,
    keypoints: str | Point = "keypoints",
    keypoints_other: str | Point | None = None,
) -> _Floats:
    """Look up the features of each dyad with one of the nearest individuals."""
    pairs = _by_element(world.dyads, pair)
    starts = {
        key: dyad.trajectory.start_timestamp
        for key, dyad, rows in _elements(world.dyads)
        if rows.start < rows.stop
    }
    matrices = world.dyads.distance_matrix(keypoints, keypoints_other)
    nearest = {
        group: matrix.nearest(len(matrix.individuals))[1]
        for group, matrix in matrices.items()
    }
    shape = (world.elements.num_samples, k, pair.num_features)
    expected = np.full(shape, np.nan)
    for (group, key), element, rows in _elements(world.elements):
        actor, recipient = key if isinstance(key, tuple) else (key, None)
        matrix = matrices.get(group)
        if matrix is None or actor not in matrix.individuals:
            continue
        ids = list(matrix.individuals)
        for index, row in enumerate(range(rows.start, rows.stop)):
            timestamp = element.trajectory.start_timestamp + index
            if not matrix.start <= timestamp <= matrix.stop:
                continue
            indices = nearest[group][timestamp - matrix.start, ids.index(actor)]
            others = [ids[index] for index in indices if index >= 0]
            others = [other for other in others if other != recipient]
            for place, other in enumerate(others[:k]):
                dyad = (group, (actor, other))
                expected[row, place] = pairs[dyad][timestamp - starts[dyad]]
    return expected.reshape(len(expected), -1)


GAP = distance(ACTOR, RECIPIENT, cross=False)


def _own() -> KernelExtractor:
    return KernelExtractor(ACTOR.flatten().compile(), {"keypoints": "actor"})


def _toward(
    kernel: Kernel | WindowedKernel, order: Literal["C", "F", "auto"] = "auto"
) -> KernelExtractor:
    return KernelExtractor(
        kernel,
        {"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
        order=order,
    )


def _raw(_: Dataset | None = None) -> KernelExtractor:
    return _toward(concatenate([GAP, RECIPIENT.flatten()]).compile())


def _windowed(order: Literal["C", "F"]) -> Callable[[Dataset], KernelExtractor]:
    def extractor(_: Dataset) -> KernelExtractor:
        aggregator = WindowAggregator(5, ["mean", "max"])
        return _toward(WindowedKernel(GAP.compile(), aggregator), order)

    return extractor


def _gradients(_: Dataset) -> KernelExtractor:
    speeds = speed(RECIPIENT, windows=[5], fill="edge", cross=False)
    return _toward(concatenate([GAP, speeds]).compile())


def _light_by_dyad(dyads: Dataset) -> dict[int | str, dict[_Pair, _Floats]]:
    """Random values for the timestamps of each dyad."""
    rng = np.random.default_rng(1)
    light: dict[int | str, dict[_Pair, _Floats]] = {}
    for (group, key), _, rows in _elements(dyads):
        values = rng.random((rows.stop - rows.start, 1))
        light.setdefault(group, {})[cast(_Pair, key)] = values
    return light


def _with_light(
    light: source_scope.Group[_Floats] | source_scope.Dyad[_Floats],
) -> KernelExtractor:
    kernel = concatenate([GAP, Scalar("light", 1), StaticScalar("size", 1)]).compile()
    sizes = {individual: np.array([10.0 + individual]) for individual in range(6)}
    return KernelExtractor(
        kernel,
        {"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
        additional_sources={"light": light},
        static_sources={"size": source_scope.Recipient(sizes)},
    )


def _with_light_by_group(
    light: dict[int | str, dict[_Pair, _Floats]],
) -> KernelExtractor:
    scopes = {group: source_scope.Dyad(arrays) for group, arrays in light.items()}
    return _with_light(source_scope.Group(scopes))


def _scoped(dyads: Dataset) -> KernelExtractor:
    return _with_light_by_group(_light_by_dyad(dyads))


PAIRS = {
    "raw": _raw,
    "windowed": _windowed("F"),
    "windowed C": _windowed("C"),
    "gradients": _gradients,
    "scoped": _scoped,
}


@pytest.mark.parametrize("name", PAIRS)
def test_columns_are_those_of_the_dyads_with_the_nearest(
    world: World, name: str
) -> None:
    pair = PAIRS[name](world.dyads)
    expected = _expected(world, pair, 3)
    found = ~np.isnan(expected.reshape(len(expected), 3, -1)).all(axis=2)
    assert set(found.sum(axis=1)) == {0, 1, 2, 3}
    extractor = NeighborExtractor(pair, keypoint_key="keypoints", k=3)
    # The mean of a window is rounded differently if other rows are drawn.
    np.testing.assert_allclose(
        _features(world.elements, extractor), expected, rtol=1e-12
    )


def test_the_keypoints_give_the_order(world: World) -> None:
    pair = _raw()
    orders = []
    for sides in [(BODY, None), (HEAD, BODY), (BODY, HEAD)]:
        extractor = NeighborExtractor(
            pair, keypoint_key=sides[0], keypoint_key_other=sides[1], k=2
        )
        features = _features(world.elements, extractor)
        np.testing.assert_array_equal(features, _expected(world, pair, 2, *sides))
        orders.append(features)
    for left, right in [(0, 1), (0, 2), (1, 2)]:
        assert not np.array_equal(orders[left], orders[right], equal_nan=True)


@pytest.mark.parametrize(
    ("name", "is_fortran"), [("raw", False), ("windowed", True), ("windowed C", False)]
)
def test_the_matrix_has_the_memory_order_of_the_extractor_for_dyads(
    world: World, name: str, is_fortran: bool
) -> None:
    pair = PAIRS[name](world.dyads)
    for extractor in [pair, NeighborExtractor(pair, keypoint_key="keypoints", k=2)]:
        flags = _features(world.dyads, extractor).flags
        assert (flags.c_contiguous, flags.f_contiguous) == (not is_fortran, is_fortran)


def test_k_can_be_larger_than_a_group(world: World) -> None:
    pair = _raw()
    features = _features(
        world.elements, NeighborExtractor(pair, keypoint_key=BODY, k=9)
    )
    np.testing.assert_array_equal(features, _expected(world, pair, 9))


def test_the_recipient_of_a_dyad_is_no_neighbor() -> None:
    tracks = _tracks({0: 6})
    dyads = _dataset(tracks, "dyad")
    extractor = NeighborExtractor(_windowed("F")(dyads), keypoint_key="keypoints", k=3)
    compared = 0
    for (group, key), features in _by_element(dyads, extractor).items():
        actor, recipient = cast(tuple[int, int], key)
        others = {i: track for i, track in tracks[group].items() if i != recipient}
        alone = _by_element(_dataset({group: others}, "individual"), extractor)
        track = others[actor]
        start = dyads.get(group).get((actor, recipient)).trajectory.start_timestamp
        first = start - track.start_timestamp
        expected = alone[(group, actor)][first : first + len(features)]
        np.testing.assert_allclose(features, expected, rtol=1e-12)
        compared += len(features)
    assert compared == dyads.num_samples


def _labels(dataset: Dataset) -> AnnotatedDataset:
    """Both categories in turn, for all timestamps of each element."""
    rows: list[tuple[int, int, str]] = []
    ids: dict[str, list[int]] = {"group": [], "actor": [], "recipient": []}
    for (group, key), element, samples in _elements(dataset):
        start = element.trajectory.start_timestamp
        for index in range(samples.stop - samples.start):
            rows.append((start + index, start + index, "ab"[index % 2]))
            places = key if isinstance(key, tuple) else (key,)
            for column, id_ in zip(ids, (group, *places), strict=False):
                ids[column].append(cast(int, id_))
    starts, stops, categories = [list(column) for column in zip(*rows, strict=True)]
    table = make_categorical_annotations(starts, stops, categories, ["a", "b"])
    for column, values in ids.items():
        if values:
            table = table.with_column(column, np.array(values, dtype=np.int64))
    return dataset.with_annotations(table, category_config=CONFIG)


class _Recorder(DecisionTreeClassifier):
    """Keeps the features that it predicts from."""

    seen: list[_Floats]

    @classmethod
    def for_features(cls, num_features: int) -> Self:
        model = cls()
        model.seen = []
        _ = model.fit(np.zeros((2, num_features)), [0, 1])
        return model

    @override
    def predict_proba(self, X: _Floats) -> _Floats:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.seen.append(X.copy())
        return cast(_Floats, super().predict_proba(X))


@pytest.mark.parametrize("name", ["windowed", "scoped"])
def test_a_row_has_the_same_features_everywhere(world: World, name: str) -> None:
    dataset = world.elements
    pair = PAIRS[name](world.dyads)
    extractor = NeighborExtractor(pair, keypoint_key="keypoints", k=2)
    whole = _by_element(dataset, extractor)

    labeled = _labels(dataset)
    model = ensure_valid_classifier(_Recorder.for_features(extractor.num_features))
    predicted = labeled.predict(model, extractor, category_config=CONFIG)
    table = labeled.annotations
    targets = dataset.with_annotations(
        {"one": table, "two": table}, category_config={"one": CONFIG, "two": CONFIG}
    )
    parts: list[Dataset] = [
        dataset.with_selection([(0, 0), (3, 4)]),
        dataset.with_selection([0], discard=True),
        *dataset.split(0.5, random_state=0),
        *[part for fold in dataset.k_fold(2, random_state=0) for part in fold],
        labeled,
        labeled.with_selection([(3, 1)]),
        predicted,
        targets.target("two"),
        targets.with_selection([(0, 3)]).target("one"),
    ]
    for part in parts:
        features = _by_element(part, extractor)
        assert features
        for key, rows in features.items():
            np.testing.assert_array_equal(rows, whole[key])


@pytest.mark.parametrize("name", ["windowed", "raw"])
def test_a_group_and_its_elements_have_the_features_of_the_dataset(
    world: World, name: str
) -> None:
    pair = PAIRS[name](world.dyads)
    extractor = NeighborExtractor(pair, keypoint_key="keypoints", k=2)
    whole = _by_element(world.elements, extractor)
    for group_id, group in world.elements:
        expected = [rows for key, rows in whole.items() if key[0] == group_id]
        np.testing.assert_array_equal(_features(group, extractor), np.vstack(expected))
    selected = _labels(world.elements).with_selection([(3, 1)])
    for key, element, rows in [*_elements(world.elements), *_elements(selected)]:
        recorder = _Recorder.for_features(extractor.num_features)
        model = ensure_valid_classifier(recorder)
        _ = element.predict(model, extractor, category_config=CONFIG)
        assert len(recorder.seen) == (rows.start < rows.stop)
        for features in recorder.seen:
            np.testing.assert_array_equal(features, whole[key])


def test_an_element_of_a_group_has_the_arrays_of_its_ids(world: World) -> None:
    group = world.elements.get(0)
    pair = _with_light(source_scope.Dyad(_light_by_dyad(world.dyads)[0]))
    extractor = NeighborExtractor(pair, keypoint_key="keypoints", k=2)
    expected = _features(group, extractor)
    recorder = _Recorder.for_features(extractor.num_features)
    model = ensure_valid_classifier(recorder)
    for _, element in group:
        _ = element.predict(model, extractor, category_config=CONFIG)
    np.testing.assert_array_equal(np.vstack(recorder.seen), expected)


def test_predictions_are_those_of_the_model_on_the_drawn_features(
    world: World,
) -> None:
    labeled = _labels(world.elements)
    extractor = CombinedExtractor(
        {
            "own": _own(),
            "near": NeighborExtractor(
                _gradients(world.dyads), keypoint_key="keypoints", k=2
            ),
        }
    )

    def draw(
        train: AnnotatedDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None = None,
    ):
        sampler = train.sampler(random_state=random_state)
        return sampler.sample_by_categories({"a": 1.0, "b": 1.0}, extractor)[0]

    def unfitted() -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(max_iter=3, early_stopping=False)

    def fitted(train: AnnotatedDataset) -> HistGradientBoostingClassifier:
        features, labels, _ = draw(train, extractor)
        return unfitted().fit(features, labels)

    def assert_predicted_by(
        model: HistGradientBoostingClassifier, dataset: AnnotatedPredictedDataset
    ) -> None:
        features = _features(dataset, extractor)
        assert np.isnan(features).any()
        np.testing.assert_allclose(dataset.y_proba, model.predict_proba(features))

    model = fitted(labeled)
    predicted = labeled.predict(
        ensure_valid_classifier(model), extractor, category_config=CONFIG
    )
    assert_predicted_by(model, predicted)
    held_out = labeled.k_fold_predict(
        3,
        ensure_valid_classifier(unfitted()),
        extractor,
        draw,
        balance_sample_weights=False,
        random_state=0,
    )
    for train, test in labeled.k_fold(3, random_state=0):
        assert_predicted_by(fitted(train), held_out.with_selection(test.actors))


def _two_nearest() -> NeighborExtractor:
    return NeighborExtractor(_toward(GAP.compile()), keypoint_key="keypoints", k=2)


def test_names_begin_with_the_position_of_the_neighbor() -> None:
    extractor = _two_nearest()
    for depth in [2, None]:
        names = _toward(GAP.compile()).names(depth=depth)
        assert extractor.names(depth=depth) == [
            f"neighbor {position}: {name}" for position in range(2) for name in names
        ]
    assert len(extractor.names()) == extractor.num_features == 2 * POINTS
    assert repr(extractor) == "NeighborExtractor(num_features=6, k=2)"


@pytest.mark.parametrize("k", [0, -1])
def test_at_least_one_neighbor_is_needed(k: int) -> None:
    with pytest.raises(ValueError, match=f"^k must be at least 1, got {k}$"):
        _ = NeighborExtractor(_raw(), keypoint_key="keypoints", k=k)


def _reads_light(
    light: source_scope.Actor[_Floats]
    | source_scope.Recipient[_Floats]
    | source_scope.Group[_Floats],
) -> KernelExtractor:
    kernel = Scalar("light", 1).compile()
    return KernelExtractor(kernel, {}, additional_sources={"light": light})


def test_the_features_have_to_depend_on_the_neighbor() -> None:
    arrays = {0: np.zeros((5, 1))}
    actor = source_scope.Actor(arrays)
    recipient = source_scope.Recipient(arrays)
    message = "^the extractor reads no data of the recipient, and the columns of all "
    for extractor in [
        _own(),
        _reads_light(actor),
        _reads_light(source_scope.Group({0: actor})),
        CombinedExtractor({"own": _own()}),
    ]:
        with pytest.raises(ValueError, match=message):
            _ = NeighborExtractor(extractor, keypoint_key="keypoints", k=1)
    for extractor in [
        _reads_light(recipient),
        _reads_light(source_scope.Group({0: recipient})),
        CombinedExtractor({"own": _own(), "pair": _raw()}),
        _two_nearest(),
    ]:
        neighbors = NeighborExtractor(extractor, keypoint_key="keypoints", k=2)
        assert neighbors.num_features == 2 * extractor.num_features


def test_the_extractor_has_to_be_one() -> None:
    kernel = cast(BaseExtractor, cast(object, GAP.compile()))
    message = (
        "^extractor must be a KernelExtractor, a NeighborExtractor or a "
        "CombinedExtractor, got Kernel$"
    )
    with pytest.raises(TypeError, match=message):
        _ = NeighborExtractor(kernel, keypoint_key="keypoints", k=1)


def _raised(call: Callable[[], object]) -> tuple[type[Exception], str]:
    with pytest.raises(Exception) as raised:  # noqa: PT011
        _ = call()
    return raised.type, str(raised.value)


@pytest.mark.parametrize("side", ["keypoint_key", "keypoint_key_other"])
@pytest.mark.parametrize("keypoints", ["pose", Point("keypoints", 4)])
def test_unsuitable_keypoints_raise_the_errors_of_the_matrix(
    world: World, side: str, keypoints: str | Point
) -> None:
    sides = {"keypoint_key": "keypoints", side: keypoints}
    # The pair extractor does not fit either. The keypoints are checked first.
    pair = KernelExtractor(
        GAP.compile(),
        actor_sources={"missing": "actor"},
        recipient_sources={"keypoints": "recipient"},
    )
    extractor = NeighborExtractor(pair, k=1, **sides)
    raised = _raised(lambda: _features(world.elements, extractor))
    assert raised == _raised(lambda: world.dyads.distance_matrix(**sides))


def test_every_possible_neighbor_needs_the_keypoints() -> None:
    tracks = _tracks({0: 4})
    timestamps = np.arange(60.0)
    points = np.zeros((60, POINTS + 1, 2))
    tracks[0][3] = make_keypoint_track(timestamps, {"keypoints": points})
    dataset = _dataset(tracks, "individual")
    expected = _raised(lambda: dataset.distance_matrix("keypoints"))
    assert "3" in expected[1]
    selected = dataset.with_selection([0])
    assert _raised(lambda: _features(selected, _two_nearest())) == expected


@pytest.mark.parametrize("kind", ["individual", "dyad"])
def test_an_individual_without_a_shared_timestamp_can_have_other_columns(
    kind: _Kind,
) -> None:
    tracks = _tracks({0: 4})
    expected = _features(_dataset(tracks, kind), _two_nearest())
    points = np.zeros((5, POINTS + 1, 2))
    apart = make_keypoint_track(np.arange(90.0, 95.0), {"keypoints": points})
    tracks[0][4] = apart
    dataset = _dataset(tracks, kind)
    assert 4 not in dataset.distance_matrix("keypoints")[0].individuals
    features = _features(dataset, _two_nearest())
    assert len(features) == dataset.num_samples
    np.testing.assert_array_equal(features[: len(expected)], expected)
    assert np.isnan(features[len(expected) :]).all()


def test_the_columns_of_a_group_without_distances_are_not_checked() -> None:
    dataset = _dataset(_tracks({0: 1}), "individual")
    assert dataset.distance_matrix("absent") == {}
    extractor = NeighborExtractor(_raw(), keypoint_key="absent", k=1)
    assert np.isnan(_features(dataset, extractor)).all()


def test_an_element_that_was_created_alone_has_no_neighbors() -> None:
    track = _tracks({0: 1})[0][0]
    recorder = _Recorder.for_features(2 * POINTS)
    model = ensure_valid_classifier(recorder)
    message = "^a NeighborExtractor needs the other individuals of the group, but "
    for element in [Individual(track), Dyad(track, track)]:
        with pytest.raises(ValueError, match=message):
            _ = element.predict(model, _two_nearest(), category_config=CONFIG)
    assert recorder.seen == []


def _shared_light(dyads: Dataset) -> dict[int | str, dict[_Pair, _Floats]]:
    """The values of the dyads with timestamps."""
    return {
        group: {pair: values for pair, values in arrays.items() if len(values) > 0}
        for group, arrays in _light_by_dyad(dyads).items()
    }


def test_only_the_pairs_of_a_sampled_actor_need_an_array(world: World) -> None:
    light = {
        pair: values
        for pair, values in _shared_light(world.dyads)[0].items()
        if pair[0] == 0
    }
    assert len(light) < 5
    sampled = world.elements.with_selection([(0, 0)])
    extractor = NeighborExtractor(
        _with_light(source_scope.Dyad(light)), keypoint_key="keypoints", k=1
    )
    assert len(_features(sampled, extractor)) == sampled.num_samples


def test_every_pair_with_a_shared_timestamp_needs_its_array(world: World) -> None:
    light = _shared_light(world.dyads)
    if world.elements is world.dyads:
        # The only other individual of group 1 is the recipient, which is no neighbor.
        del light[1]

    def assert_raised(expected: str) -> None:
        extractor = NeighborExtractor(
            _with_light_by_group(light), keypoint_key="keypoints", k=1
        )
        raised = _raised(lambda: _features(world.elements, extractor))
        assert raised == (ValueError, expected)

    for group, arrays in light.items():
        for pair, values in list(arrays.items()):
            named = f"group {group}: dyad {pair}: source 'light'"
            del arrays[pair]
            assert_raised(f"{named} has no array for dyad {pair} in group {group}")
            rows = len(values)
            arrays[pair] = np.zeros((rows + 1, 1))
            assert_raised(
                f"{named} spans {rows + 1} timestamp(s), but the element spans {rows}"
            )
            arrays[pair] = values
