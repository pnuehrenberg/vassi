"""The classes of extractors, and the methods that take one."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.tree import DecisionTreeClassifier

from tests._columns import make_quantized_with_keypoints
from tests.containers.conftest import (
    make_two_group_annotations_with_background,
    make_two_group_keypoint_dataset,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import AnnotatedGroup, Group
from vassi.containers.individual import Individual
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.protocols import MultiTargetClassifier, ensure_valid_classifier
from vassi.containers.sampling import (
    BaseExtractor,
    CombinedExtractor,
    KernelExtractor,
    NeighborExtractor,
    Sampler,
)
from vassi.containers.scoping import source_scope
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.postural_features.kernel import Kernel
from vassi.postural_features.window import WindowAggregator, WindowedKernel

POSITION = Point("actor", 1).flatten().compile()
WINDOWED = WindowedKernel(POSITION, WindowAggregator(3, ["mean", "max"]))
SIZES: dict[str | tuple[str, ...], float] = {"a": 1.0, "b": 1.0, "bg": 1.0}

type _Call = Callable[[BaseExtractor], object]


def _position() -> KernelExtractor:
    return KernelExtractor(POSITION, {"keypoints": "actor"})


def _neighbors() -> NeighborExtractor:
    """The position of the nearest neighbor."""
    kernel = Point("recipient", 1).flatten().compile()
    sources = {"keypoints": "recipient"}
    position = KernelExtractor(kernel, {}, recipient_sources=sources)
    return NeighborExtractor(position, keypoint_key="keypoints", k=1)


@pytest.fixture
def methods(
    annotated: AnnotatedDataset,
    annotated_dyad_group_with_keypoints: AnnotatedGroup,
    raw_dyad_group: Group,
    category_config: CategoryConfig,
) -> dict[str, _Call]:
    """Each method with the argument ``extractor``, for features in two columns."""
    rows, labels = np.zeros((3, 2)), np.arange(3)
    tree = DecisionTreeClassifier(random_state=0)
    model = ensure_valid_classifier(tree.fit(rows, labels))

    def predict(container: Individual | Dyad | Group | Dataset) -> _Call:
        return lambda extractor: container.predict(
            model, extractor, category_config=category_config
        )

    def draw(
        train: AnnotatedDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None = None,
    ):
        sampler = train.sampler(random_state=random_state)
        return sampler.sample_by_categories(SIZES, extractor)[0]

    def k_fold_predict(dataset: AnnotatedDataset) -> _Call:
        return lambda extractor: dataset.k_fold_predict(
            2, model, extractor, draw, random_state=0
        )

    raw = make_two_group_keypoint_dataset()
    group = annotated.get(0)
    sampler = Sampler(annotated, random_state=0)
    predicted = annotated.predict(model, _position(), category_config=category_config)

    table = make_two_group_annotations_with_background()
    configs = {"one": category_config, "two": category_config}
    targets = raw.with_annotations(
        {"one": table, "two": table}, category_config=configs
    )
    tree = DecisionTreeClassifier(random_state=0)
    tree = tree.fit(rows, np.column_stack([labels, labels]))
    joint_model = cast(MultiTargetClassifier, cast(object, tree))

    def draw_targets(
        train: MultiTargetDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None = None,
    ):
        sizes = {"one": SIZES, "two": SIZES}
        return train.sample_by_categories(sizes, extractor, random_state=random_state)

    return {
        "Sampler.sample": lambda extractor: sampler.sample(1.0, extractor),
        "Sampler.sample_from": lambda extractor: sampler.sample_from(
            np.arange(4), 1.0, extractor
        ),
        "Sampler.sample_by_categories": lambda extractor: sampler.sample_by_categories(
            SIZES, extractor
        ),
        "Individual.predict": predict(raw.get(0).get(0)),
        "AnnotatedIndividual.predict": predict(group.get(0)),
        "Dyad.predict": predict(raw_dyad_group.get((1, 2))),
        "AnnotatedDyad.predict": predict(
            annotated_dyad_group_with_keypoints.get((1, 2))
        ),
        "Group.predict": predict(raw.get(0)),
        "AnnotatedGroup.predict": predict(group),
        "Dataset.predict": predict(raw),
        "AnnotatedDataset.k_fold_predict": k_fold_predict(annotated),
        "AnnotatedPredictedDataset.k_fold_predict": k_fold_predict(predicted),
        "MultiTargetDataset.sample_by_categories": lambda extractor: draw_targets(
            targets, extractor
        ),
        "MultiTargetDataset.predict": lambda extractor: targets.predict(
            joint_model, extractor, category_config=configs
        ),
        "MultiTargetDataset.k_fold_predict": lambda extractor: targets.k_fold_predict(
            2,
            joint_model,
            extractor,
            draw_targets,
            balance_sample_weights=False,
            random_state=0,
        ),
    }


def _raised(call: _Call, extractor: BaseExtractor) -> str:
    """The error of ``call``, with its class."""
    try:
        _ = call(extractor)
    except Exception as error:
        return f"{type(error).__name__}: {error.args[0]}"
    return "no error"


@pytest.mark.parametrize(
    "extractor",
    [_position(), _neighbors(), CombinedExtractor({"own": _position()})],
    ids=["kernel", "neighbors", "combined"],
)
def test_every_method_takes_an_extractor(
    methods: dict[str, _Call], extractor: BaseExtractor
) -> None:
    raised = {name: _raised(call, extractor) for name, call in methods.items()}
    assert raised == dict.fromkeys(methods, "no error")


def test_every_method_names_the_class_that_is_no_extractor(
    methods: dict[str, _Call],
) -> None:
    kernel = cast(BaseExtractor, cast(object, POSITION))
    raised = {name: _raised(call, kernel) for name, call in methods.items()}
    message = (
        "TypeError: extractor must be a KernelExtractor, a NeighborExtractor or a"
        " CombinedExtractor, got Kernel"
    )
    assert raised == dict.fromkeys(methods, message)


def test_the_base_class_has_no_constructor() -> None:
    assert isinstance(_position(), BaseExtractor)
    with pytest.raises(TypeError, match="BaseExtractor"):
        _ = BaseExtractor()


@pytest.mark.parametrize("kernel", [POSITION, WINDOWED], ids=["raw", "windowed"])
def test_a_kernel_extractor_has_the_names_of_its_kernel(
    kernel: Kernel | WindowedKernel,
) -> None:
    extractor = KernelExtractor(kernel, {"keypoints": "actor"})
    assert len(extractor.names()) == extractor.num_features
    assert extractor.names() == kernel.names()


def test_each_limit_of_the_names_applies_to_the_kernel() -> None:
    kernel = Scalar("light", 6).sum().define("total").compile()
    extractor = KernelExtractor(kernel, {"light": "light"})
    assert extractor.names() == kernel.names()
    assert extractor.names(depth=None) == kernel.names(depth=None)
    assert extractor.names(max_args=1) == kernel.names(max_args=1)
    shorter = extractor.names(depth=None, max_reduce_args=2)
    assert shorter == kernel.names(depth=None, max_reduce_args=2)
    different = [extractor.names(), extractor.names(max_args=1), shorter]
    assert len({name for names in different for name in names}) == 3


@pytest.mark.parametrize("limit", ["depth", "max_args", "max_reduce_args"])
def test_a_limit_of_the_names_must_not_be_negative(limit: str) -> None:
    with pytest.raises(ValueError, match=f"^{limit} must not be negative, got -1$"):
        _ = _position().names(**{limit: -1})


SOURCES: dict[str, dict[str, object]] = {
    "actor_sources": {"keypoints": "actor"},
    "recipient_sources": {"keypoints": "recipient"},
    "additional_sources": {"light": np.arange(10.0).reshape(10, 1)},
    "static_sources": {"size": np.array([3.0])},
}


def _four_sources(**sources: object) -> KernelExtractor:
    features = [
        Point("actor", 1).flatten(),
        Point("recipient", 1).flatten(),
        Scalar("light", 1),
        StaticScalar("size", 1),
    ]
    return KernelExtractor(concatenate(features).compile(), **sources)  # pyright: ignore[reportArgumentType]


def test_the_columns_of_a_dyad_are_those_of_the_actor_and_the_recipient() -> None:
    first = make_quantized_with_keypoints([0.0, 1.0], [(1.0, 2.0), (3.0, 4.0)])
    second = make_quantized_with_keypoints([0.0, 1.0], [(5.0, 6.0), (7.0, 8.0)])
    dataset = Dataset.from_trajectories(
        {0: {1: first, 2: second}},
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    positions = [Point("actor", 1).flatten(), Point("recipient", 1).flatten()]
    extractor = KernelExtractor(
        concatenate(positions).compile(),
        {"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
    )
    features, _ = dataset.sampler().sample(1.0, extractor)
    first_to_second = [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]
    second_to_first = [[5.0, 6.0, 1.0, 2.0], [7.0, 8.0, 3.0, 4.0]]
    assert features.tolist() == first_to_second + second_to_first


def test_sources_can_be_any_mapping(raw_dyad_group: Group) -> None:
    sampler = Sampler(raw_dyad_group)
    features, _ = sampler.sample(1.0, _four_sources(**SOURCES))
    views = {name: MappingProxyType(sources) for name, sources in SOURCES.items()}
    from_views, _ = sampler.sample(1.0, _four_sources(**views))
    np.testing.assert_array_equal(from_views, features)


@pytest.mark.parametrize(
    ("argument", "by"),
    [
        ("actor_sources", "column"),
        ("recipient_sources", "column"),
        ("additional_sources", "source"),
        ("static_sources", "source"),
    ],
)
def test_sources_that_are_no_mapping_are_named(argument: str, by: str) -> None:
    message = f"^{argument} must be a mapping by {by}, got list$"
    with pytest.raises(TypeError, match=message):
        _ = _four_sources(**{**SOURCES, argument: ["keypoints"]})
    message = f"^the keys of {argument} must be strings, got int$"
    with pytest.raises(TypeError, match=message):
        _ = _four_sources(**{**SOURCES, argument: {1: "actor"}})


def _windowed(order: Literal["C", "F"]) -> KernelExtractor:
    return KernelExtractor(WINDOWED, {"keypoints": "actor"}, order=order)


def _light(arrays: dict[int, np.ndarray[tuple[int, int]]]) -> KernelExtractor:
    """Reads one value per timestamp, from the array of the actor."""
    kernel = Scalar("light", 1).compile()
    sources = {"light": source_scope.Actor(arrays)}
    return KernelExtractor(kernel, {}, additional_sources=sources)


@pytest.mark.parametrize("element", ["individual", "dyad"])
def test_combined_columns_are_those_of_the_extractors(
    element: str, raw_dyad_group: Group
) -> None:
    group = raw_dyad_group
    if element == "individual":
        group = make_two_group_keypoint_dataset().get(0)
    inner = CombinedExtractor({"C": _windowed("C"), "own": _position()})
    parts = {"F": _windowed("F"), "inner": inner, "own": _position()}
    combined = CombinedExtractor(parts)

    def draw(extractor: BaseExtractor) -> npt.NDArray[np.float64]:
        return group.sampler(random_state=0).sample(0.5, extractor)[0]

    columns = [draw(part) for part in (parts["F"], _windowed("C"), _position())]
    expected = np.hstack([*columns, columns[-1]])
    assert expected.shape[1] == combined.num_features
    np.testing.assert_array_equal(draw(combined), expected)


def test_a_part_reads_the_array_of_each_actor() -> None:
    group = make_two_group_keypoint_dataset().get(0)
    light = {0: np.full((5, 1), 3.0), 1: np.full((5, 1), 4.0)}
    part = _light(light)
    combined = CombinedExtractor({"own": _position(), "light": part})
    features, _ = group.sampler().sample(1.0, combined)
    np.testing.assert_array_equal(features[:, -1], np.repeat([3.0, 4.0], 5))


def test_combined_names_begin_with_the_names_in_the_mapping() -> None:
    inner = CombinedExtractor({"b": _position()})
    combined = CombinedExtractor({"z": _windowed("F"), "a": inner})
    windowed = [f"z: {name}" for name in WINDOWED.names()]
    assert combined.names() == [*windowed, "a: b: actor.0.x", "a: b: actor.0.y"]
    expanded = WINDOWED.names(depth=None, max_args=1)
    assert combined.names(depth=None, max_args=1)[0] == f"z: {expanded[0]}"


def test_a_combined_extractor_shows_the_columns_of_each_part() -> None:
    combined = CombinedExtractor({"z": _windowed("F"), "own": _position()})
    expected = "CombinedExtractor(num_features=6, extractors={'z': 4, 'own': 2})"
    assert repr(combined) == expected


def test_the_mapping_of_a_combined_extractor_is_copied() -> None:
    extractors: dict[str, BaseExtractor] = {"own": _position()}
    combined = CombinedExtractor(MappingProxyType(extractors))
    extractors["other"] = _position()
    assert combined.num_features == 2


@pytest.mark.parametrize(
    ("extractors", "message"),
    [
        ({}, "ValueError: extractors must not be empty"),
        ([_position()], "TypeError: extractors must be a mapping by name, got list"),
        (
            {1: _position()},
            "TypeError: the keys of extractors must be strings, got int",
        ),
        (
            {"own": POSITION},
            (
                "TypeError: extractors['own'] must be a KernelExtractor, a"
                " NeighborExtractor or a CombinedExtractor, got Kernel"
            ),
        ),
    ],
    ids=["empty", "list", "key", "kernel"],
)
def test_a_combined_extractor_names_the_wrong_argument(
    extractors: object, message: str
) -> None:
    def combine(_: BaseExtractor) -> object:
        return CombinedExtractor(cast(dict[str, BaseExtractor], extractors))

    assert _raised(combine, _position()) == message


def test_an_error_names_the_part_and_keeps_its_class(raw_dyad_group: Group) -> None:
    dataset = make_two_group_keypoint_dataset()
    missing = KernelExtractor(POSITION, {"pose": "actor"})
    pair = _four_sources(
        **{**SOURCES, "additional_sources": {"light": np.ones((3, 1))}}
    )
    light = _light({1: np.ones((5, 1))})

    def raised(container: Dataset | Group, extractor: BaseExtractor) -> tuple[str, str]:
        def sample(extractor: BaseExtractor) -> object:
            return container.sampler().sample(1.0, extractor)

        combined = CombinedExtractor({"own": _position(), "part": extractor})
        name, message = _raised(sample, extractor).split(": ", 1)
        return _raised(sample, combined), f"{name}: extractor 'part': {message}"

    of_combined, expected = raised(dataset, missing)
    assert of_combined == expected
    assert of_combined.startswith("KeyError: ")
    for container, extractor in [
        (dataset, pair),
        (raw_dyad_group, pair),
        (dataset, light),
    ]:
        of_combined, expected = raised(container, extractor)
        assert of_combined == expected
        assert of_combined.startswith("ValueError: ")


def test_an_error_before_the_features_are_read_names_the_part() -> None:
    individual = Individual(make_two_group_keypoint_dataset().get(0).get(0).trajectory)
    model = ensure_valid_classifier(
        DecisionTreeClassifier().fit(np.zeros((3, 3)), np.arange(3))
    )
    light = _light({0: np.ones((5, 1))})
    combined = CombinedExtractor({"own": _position(), "light": light})
    config = CategoryConfig(["a", "b", "bg"], "bg")
    message = "^extractor 'light': source 'light' has one array per id"
    with pytest.raises(ValueError, match=message):
        _ = individual.predict(model, combined, category_config=config)
