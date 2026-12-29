"""Filling short gaps and dropping short intervals with `clean_predictions`."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import signature
from types import EllipsisType
from typing import Literal, get_args

import numpy as np
import pytest

from tests.containers.conftest import (
    make_chase_labels,
    make_proba_with_argmax,
    make_track_dataset,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    PredictedDataset,
)
from vassi.containers.dyad import AnnotatedPredictedDyad, PredictedDyad
from vassi.containers.group import AnnotatedPredictedGroup, PredictedGroup
from vassi.containers.individual import (
    AnnotatedPredictedIndividual,
    PredictedIndividual,
)
from vassi.containers.protocols import OverlapPriority
from vassi.tabular_intervals import QuantizedIntervalTable

type Limit = int | Mapping[str, int] | None
type ElementType = Literal["individual", "dyad"]
type Collection = (
    PredictedGroup
    | AnnotatedPredictedGroup
    | PredictedDataset
    | AnnotatedPredictedDataset
)
type Element = (
    PredictedIndividual
    | AnnotatedPredictedIndividual
    | PredictedDyad
    | AnnotatedPredictedDyad
)
type Codes = np.ndarray[tuple[int], np.dtype[np.uint8]]

COLLECTIONS = (
    PredictedGroup,
    AnnotatedPredictedGroup,
    PredictedDataset,
    AnnotatedPredictedDataset,
)
ELEMENTS = (
    PredictedIndividual,
    AnnotatedPredictedIndividual,
    PredictedDyad,
    AnnotatedPredictedDyad,
)

ANNOTATED = (
    AnnotatedPredictedIndividual,
    AnnotatedPredictedDyad,
    AnnotatedPredictedGroup,
    AnnotatedPredictedDataset,
)

# One character per category code: a dot is the background.
SYMBOLS = ".cg"
CONFIG = CategoryConfig(["background", "chase", "groom"], background="background")


def _dataset(
    labels: list[str], element_type: ElementType, *, actors: int = 2
) -> PredictedDataset:
    """Predictions that discretize to ``labels``, one string per element.

    Every group holds ``actors`` actors tracked over the same timestamps.
    """
    per_group = actors if element_type == "individual" else actors * (actors - 1)
    timestamps = np.arange(float(len(labels[0]))).tolist()
    tracks = [
        (group, actor, timestamps)
        for group in range(len(labels) // per_group)
        for actor in range(actors)
    ]
    dataset = make_track_dataset(tracks, element_type, timestep=1.0)
    codes = [SYMBOLS.index(symbol) for symbol in "".join(labels)]
    return dataset.with_predictions(
        make_proba_with_argmax(codes, len(SYMBOLS)), category_config=CONFIG
    )


def _annotated(
    predicted: PredictedDataset, element_type: ElementType
) -> AnnotatedPredictedDataset:
    table = make_chase_labels([(0, 0)], None if element_type == "individual" else [1])
    annotated = predicted.with_annotations(
        table, category_config=CategoryConfig(["background", "chase"], "background")
    )
    assert isinstance(annotated, AnnotatedPredictedDataset)
    return annotated


def _at_level(
    dataset: PredictedDataset | AnnotatedPredictedDataset, level: str
) -> Collection | Element:
    """The dataset, its first group, or the first element of that group."""
    if level == "dataset":
        return dataset
    _, group = next(iter(dataset))
    assert isinstance(group, PredictedGroup | AnnotatedPredictedGroup)
    if level == "group":
        return group
    _, element = next(iter(group))
    assert isinstance(element, ELEMENTS)
    return element


ELEMENT_TYPES: tuple[ElementType, ...] = ("individual", "dyad")
SHAPES: list[tuple[str, ElementType, bool]] = [
    (level, element_type, annotated)
    for level in ("element", "group", "dataset")
    for element_type in ELEMENT_TYPES
    for annotated in (False, True)
]
ANNOTATED_DYAD_DATASET: tuple[str, ElementType, bool] = ("dataset", "dyad", True)


def _container(
    label: str, shape: tuple[str, ElementType, bool], *, discretized: bool = True
) -> Collection | Element:
    """A container of one shape whose every element is predicted as ``label``."""
    level, element_type, annotated = shape
    dataset = _dataset([label] * 4, element_type)
    if discretized:
        dataset = dataset.discretize()
    return _at_level(_annotated(dataset, element_type) if annotated else dataset, level)


def _clean(
    container: Collection | Element, max_gap: Limit = None, min_duration: Limit = None
) -> Collection | Element:
    """Clean without resolving overlaps."""
    if isinstance(container, COLLECTIONS):
        return container.clean_predictions(
            max_gap=max_gap, min_duration=min_duration, priority=None
        )
    return container.clean_predictions(max_gap=max_gap, min_duration=min_duration)


def _codes(container: Collection | Element) -> Codes:
    assert container.y_pred is not None
    return container.y_pred


def _text(container: Collection | Element) -> str:
    return "".join(SYMBOLS[code] for code in _codes(container))


def _rows(table: QuantizedIntervalTable) -> dict[str, object]:
    rows = {name: table.column(name).tolist() for name in table.columns}
    return {"start": table.start.tolist(), "stop": table.stop.tolist(), **rows}


def test_the_shapes_cover_every_predicted_class() -> None:
    classes = {type(_container("c", shape)) for shape in SHAPES}
    assert classes == {*COLLECTIONS, *ELEMENTS}


@pytest.mark.parametrize(
    ("max_gap", "min_duration", "before", "after"),
    [
        pytest.param(2, None, "cc..cc...c", "cccccc...c", id="gap at and over limit"),
        pytest.param(1, None, "c.c.c", "ccccc", id="gaps in sequence"),
        pytest.param(0, None, "c.c", "c.c", id="gap limit zero"),
        pytest.param(5, None, "c.g.c", "c.g.c", id="gap with another category"),
        pytest.param(5, None, "c.g", "c.g", id="gap between two categories"),
        pytest.param(5, None, ".c.", ".c.", id="background at the ends"),
        pytest.param(5, None, "...", "...", id="background only"),
        pytest.param({"chase": 1}, None, "c.c.g.g", "ccc.g.g", id="gap per category"),
        pytest.param(
            {"chase": 1, "groom": 2}, None, "c..c.g..g", "c..c.gggg", id="two gaps"
        ),
        pytest.param({}, None, "c.c", "c.c", id="no category given"),
        pytest.param(None, 3, "cc.ccc.g", "...ccc..", id="duration at and under"),
        pytest.param(None, 2, "c.c", "...", id="elements are never joined"),
        pytest.param(None, 0, "c.g", "c.g", id="duration limit zero"),
        pytest.param(None, 1, "c.g", "c.g", id="duration limit one"),
        pytest.param(None, 3, "c.ggg", "..ggg", id="short background"),
        pytest.param(None, 2, "ccgcc", "cc.cc", id="short between long"),
        pytest.param(
            None, {"groom": 2}, "c.g.gg", "c...gg", id="duration per category"
        ),
        pytest.param(1, 4, "cc.c..g.g", "cccc.....", id="fill before drop"),
        pytest.param(1, 3, "cc.g.cc", ".......", id="no fill after drop"),
        pytest.param(3, 2, "c", ".", id="one row dropped"),
        pytest.param(3, 1, "c", "c", id="one row kept"),
    ],
)
def test_rules(max_gap: Limit, min_duration: Limit, before: str, after: str) -> None:
    container = _container(before, ANNOTATED_DYAD_DATASET)
    cleaned = _clean(container, max_gap, min_duration)
    assert type(cleaned) is type(container)
    assert _text(cleaned) == after * (len(_codes(container)) // len(before))
    assert set(_text(container)) == set(before)


@pytest.mark.parametrize("shape", SHAPES)
def test_everything_but_the_labels_stays(shape: tuple[str, ElementType, bool]) -> None:
    container = _container("cc.c.g", shape)
    # Tables and scores read before the cleaning must not reach its result.
    _ = container.predictions
    if isinstance(container, ANNOTATED):
        _ = container.f1_score_predictions()

    cleaned = _clean(container, max_gap=1, min_duration=2)
    expected = _container("cccc..", shape)
    rows, expected_rows = _rows(cleaned.predictions), _rows(expected.predictions)
    # Every element holds chase over its first four timestamps, then background.
    of_intervals = [
        proba
        for element in container.y_proba.reshape(-1, 6, len(SYMBOLS))
        for proba in (element[:4, 1], element[4:, 0])
    ]
    expected_rows["mean_probability"] = pytest.approx(
        [proba.mean() for proba in of_intervals]
    )
    expected_rows["max_probability"] = [proba.max() for proba in of_intervals]
    assert rows == expected_rows
    assert (
        cleaned.num_samples_by_predicted_category()
        == expected.num_samples_by_predicted_category()
    )
    assert np.array_equal(cleaned.y_proba, container.y_proba)
    assert cleaned.prediction_category_config == container.prediction_category_config
    if isinstance(container, COLLECTIONS):
        assert isinstance(cleaned, COLLECTIONS)
        assert isinstance(expected, COLLECTIONS)
        assert cleaned.element_ranges() == container.element_ranges()
        for (_, element), (_, other) in zip(cleaned, expected, strict=True):
            assert isinstance(element, COLLECTIONS + ELEMENTS)
            assert isinstance(other, COLLECTIONS + ELEMENTS)
            assert _text(element) == _text(other)
            assert (
                _rows(element.predictions)["start"]
                == (_rows(other.predictions)["start"])
            )
    if isinstance(container, ANNOTATED):
        assert isinstance(cleaned, ANNOTATED)
        assert isinstance(expected, ANNOTATED)
        assert np.array_equal(cleaned.y, container.y)
        assert cleaned.category_config == container.category_config
        assert _rows(cleaned.annotations) == _rows(container.annotations)
        for score in (
            "f1_score_timestamps",
            "f1_score_annotations",
            "f1_score_predictions",
        ):
            assert np.array_equal(getattr(cleaned, score)(), getattr(expected, score)())


@pytest.mark.parametrize("shape", SHAPES)
def test_no_argument_changes_nothing(shape: tuple[str, ElementType, bool]) -> None:
    container = _container("c.c.g", shape)
    cleaned = container.clean_predictions()
    assert _text(cleaned) == _text(container)
    assert np.array_equal(cleaned.y_proba, container.y_proba)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(
    ("max_gap", "min_duration"), [(None, None), (-1, {"background": 1})]
)
def test_undiscretized_predictions_are_refused(
    shape: tuple[str, ElementType, bool], max_gap: Limit, min_duration: Limit
) -> None:
    container = _container("c.c", shape, discretized=False)
    unset = "predicted category labels are unset"
    with pytest.raises(ValueError, match=unset):
        _ = container.clean_predictions(max_gap=max_gap, min_duration=min_duration)
    if isinstance(container, COLLECTIONS):
        for priority in ("duration", None):
            with pytest.raises(ValueError, match=unset):
                _ = container.clean_predictions(
                    max_gap=max_gap, min_duration=min_duration, priority=priority
                )


@pytest.mark.parametrize("argument", ["max_gap", "min_duration"])
@pytest.mark.parametrize(
    ("limit", "message"),
    [
        (-1, "{argument} must not be negative, got -1"),
        ({"chase": 1, "groom": -2}, "{argument} must not be negative, got -2"),
        ({"typo": 1}, "{argument}: 'typo' is no category; "),
        (
            {"background": 1},
            "{argument} has the background 'background', but applies to the other "
            + "categories only. Leave 'background' out",
        ),
    ],
)
def test_invalid_limits(argument: str, limit: Limit, message: str) -> None:
    container = _container("c.c", ANNOTATED_DYAD_DATASET)
    with pytest.raises(ValueError, match=message.format(argument=argument)):
        if argument == "max_gap":
            _ = _clean(container, max_gap=limit)
        else:
            _ = _clean(container, min_duration=limit)


# Six dyads of three actors in one group. Actor 0 has two recipients.
GAP_OVER_RECIPIENT = ["cccc..cc", "....gg..", *["........"] * 4]


def _dyads(labels: list[str], level: str, *, annotated: bool) -> Collection:
    dataset = _dataset(labels, "dyad", actors=3).discretize()
    container = _at_level(_annotated(dataset, "dyad") if annotated else dataset, level)
    assert isinstance(container, COLLECTIONS)
    return container


def _first_dyads(container: Collection) -> list[str]:
    text = _text(container)
    return [text[:8], text[8:16]]


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("level", ["group", "dataset"])
def test_a_filled_gap_is_resolved(level: str, annotated: bool) -> None:
    container = _dyads(GAP_OVER_RECIPIENT, level, annotated=annotated)
    cleaned = container.clean_predictions(max_gap=2, priority="duration")
    assert _first_dyads(cleaned) == ["cccccccc", "........"]


def test_none_keeps_the_overlap() -> None:
    container = _dyads(GAP_OVER_RECIPIENT, "dataset", annotated=True)
    cleaned = container.clean_predictions(max_gap=2, priority=None)
    assert _first_dyads(cleaned) == ["cccccccc", "....gg.."]


@pytest.mark.parametrize(
    ("level", "annotated", "max_gap"),
    [
        ("group", False, 2),
        ("group", True, 2),
        ("dataset", False, 2),
        ("dataset", True, 2),
        ("dataset", True, 0),
        ("dataset", True, {}),
    ],
)
def test_a_gap_needs_a_stated_priority(
    level: str, annotated: bool, max_gap: Limit
) -> None:
    container = _dyads(GAP_OVER_RECIPIENT, level, annotated=annotated)
    with pytest.raises(ValueError, match="pass a priority .* or priority=None"):
        _ = container.clean_predictions(max_gap=max_gap)


def test_without_a_gap_overlaps_stay() -> None:
    labels = ["cccc....", "...ggg.c", *GAP_OVER_RECIPIENT[2:]]
    container = _dyads(labels, "dataset", annotated=True)
    cleaned = container.clean_predictions(min_duration=2)
    assert _first_dyads(cleaned) == ["cccc....", "...ggg.."]


def test_a_cut_interval_can_become_too_short() -> None:
    labels = ["cccccc..", "....ggg.", *GAP_OVER_RECIPIENT[2:]]
    container = _dyads(labels, "dataset", annotated=True)
    resolved = container.clean_predictions(priority="duration")
    assert _first_dyads(resolved) == ["cccccc..", "......g."]
    cleaned = container.clean_predictions(min_duration=2, priority="duration")
    assert _first_dyads(cleaned) == ["cccccc..", "........"]


def test_a_callable_scores_the_filled_intervals() -> None:
    scored: list[tuple[list[int], str]] = []

    def shortest(
        table: QuantizedIntervalTable, *rest: object
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        lengths = table.stop - table.start + 1
        scored.append((lengths.tolist(), str(rest[-1])))
        return -lengths.astype(np.float64)

    container = _dyads(GAP_OVER_RECIPIENT, "dataset", annotated=True)
    cleaned = container.clean_predictions(max_gap=2, min_duration=3, priority=shortest)
    assert scored == [([8, 2], "interval")]
    assert _first_dyads(cleaned) == ["cccc....", "........"]


def test_the_priority_types_resolve_at_runtime() -> None:
    _, scorer = get_args(OverlapPriority.__value__)
    parameters, _ = get_args(scorer)
    assert parameters[0] is QuantizedIntervalTable
    for collection in COLLECTIONS:
        priority = signature(collection.clean_predictions).parameters["priority"]
        rule, omitted, no_rule = get_args(priority.annotation)
        assert (rule, no_rule) == (OverlapPriority, type(None))
        assert omitted.__value__ is EllipsisType
        assert priority.default is Ellipsis


def test_an_unknown_name_is_refused() -> None:
    container = _dyads(GAP_OVER_RECIPIENT, "dataset", annotated=True)
    with pytest.raises(ValueError, match="^priority must be .*, got 'longest'$"):
        _ = container.clean_predictions(
            priority="longest"  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("level", ["group", "dataset"])
def test_individuals_have_no_overlaps_to_resolve(level: str, annotated: bool) -> None:
    container = _container("c.c", (level, "individual", annotated))
    assert isinstance(container, COLLECTIONS)
    message = (
        f"^this {level} has individuals as elements, and their predictions do not "
        "overlap; priority is only for dyads$"
    )
    with pytest.raises(TypeError, match=message):
        _ = container.resolve_overlapping_predictions("duration")
    with pytest.raises(TypeError, match=message):
        _ = container.clean_predictions(min_duration=1, priority="duration")
    cleaned = container.clean_predictions(max_gap=1)
    assert set(_text(cleaned)) == {"c"}


@pytest.mark.parametrize("seed", range(5))
def test_one_call_equals_the_separate_steps(seed: int) -> None:
    generator = np.random.default_rng(seed)
    # Random runs of one to five timestamps, half of them background.
    runs = generator.choice(3, size=720, p=[0.5, 0.25, 0.25])
    drawn = np.repeat(runs, generator.integers(1, 6, size=720))[:720]
    text = "".join(SYMBOLS[code] for code in drawn)
    labels = [text[i : i + 60] for i in range(0, 720, 60)]
    dataset = _dataset(labels, "dyad", actors=3).discretize()

    gaps = {"chase": int(generator.integers(5)), "groom": int(generator.integers(5))}
    durations = {name: int(generator.integers(2, 6)) for name in gaps}
    filled = dataset.clean_predictions(max_gap=gaps, priority=None)
    resolved = filled.resolve_overlapping_predictions("duration")
    expected = resolved.clean_predictions(min_duration=durations)
    for step, before in ((filled, dataset), (resolved, filled), (expected, resolved)):
        assert not np.array_equal(_codes(step), _codes(before))

    cleaned = dataset.clean_predictions(
        max_gap=gaps, min_duration=durations, priority="duration"
    )
    assert np.array_equal(_codes(cleaned), _codes(expected))


def test_annotating_after_cleaning_keeps_the_labels() -> None:
    dataset = _dataset(["c.c"] * 4, "individual").discretize()
    cleaned = dataset.clean_predictions(max_gap=1)
    assert isinstance(cleaned, PredictedDataset)
    annotated = _annotated(cleaned, "individual")
    assert isinstance(annotated, AnnotatedDataset)
    assert _text(annotated) == "c" * 12
