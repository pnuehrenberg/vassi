"""Labels of containers annotated with ``gaps="unlabeled"``."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest

from tests.containers.conftest import (
    make_proba_with_argmax,
    make_trajectory_with_annotation,
    rows_by_category,
)
from vassi.containers import CategoryConfig, extract_observations
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.containers.dyad import AnnotatedDyad, AnnotatedPredictedDyad, Dyad
from vassi.containers.group import AnnotatedGroup, AnnotatedPredictedGroup, Group
from vassi.containers.individual import (
    AnnotatedIndividual,
    AnnotatedPredictedIndividual,
    Individual,
)
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoring import compute_balanced_weights, f1_score
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _ElementType = Literal["individual", "dyad"]
type _Raw = Individual | Dyad | Group | Dataset
type _Annotated = (
    AnnotatedIndividual | AnnotatedDyad | AnnotatedGroup | AnnotatedDataset
)

COLUMN_CATEGORIES = ["groom", "undefined", "bg", "approach"]
UNDEFINED = 1
CATEGORIES = ["groom", "bg", "approach"]
#: The code in ``CATEGORIES`` of each code in ``COLUMN_CATEGORIES``.
RECODED = np.array([0.0, np.nan, 1.0, 2.0])
COLUMNS = ([1, 0, 0, 1, 2, 2, 3, 1], [2, 2, 1, 1, 3, 1, 0, 0])


def _config() -> CategoryConfig:
    return CategoryConfig(CATEGORIES, "bg")


def _trajectories() -> dict[int | str, QuantizedTrajectoryView]:
    return {
        actor: make_trajectory_with_annotation(
            [float(t) for t in range(8)], codes, COLUMN_CATEGORIES
        )
        for actor, codes in enumerate(COLUMNS)
    }


def _group(element_type: _ElementType) -> Group:
    return Group.from_trajectories(
        _trajectories(), actor_dtype=int, element_type=element_type
    )


def _dataset(element_type: _ElementType) -> Dataset:
    return Dataset.from_trajectories(
        {5: _trajectories()},
        group_dtype=int,
        actor_dtype=int,
        element_type=element_type,
    )


def _containers() -> list[tuple[_Raw, list[int]]]:
    """Each kind of container, and the code its column has at each sample."""
    everything = [*COLUMNS[0], *COLUMNS[1]]
    pairs: list[tuple[_Raw, list[int]]] = []
    keys: dict[_ElementType, int | tuple[int, int]] = {"individual": 0, "dyad": (0, 1)}
    for element_type, key in keys.items():
        group = _group(element_type)
        pairs += [
            (group.get(key), COLUMNS[0]),
            (group, everything),
            (_dataset(element_type), everything),
        ]
    return pairs


CONTAINERS = _containers()
every_container = pytest.mark.parametrize(
    ("container", "codes"), CONTAINERS, ids=[repr(c) for c, _ in CONTAINERS]
)


def _labeled_part(container: _Raw) -> QuantizedIntervalTable:
    return extract_observations(container, column="annotation", exclude=["undefined"])


def _sparse(container: _Raw) -> _Annotated:
    return container.with_annotations(
        _labeled_part(container), category_config=_config(), gaps="unlabeled"
    )


def _predicted(annotated: _Annotated) -> AnnotatedPredictedDataset:
    assert isinstance(annotated, AnnotatedDataset)
    argmax = [i // 2 % len(CATEGORIES) for i in range(annotated.num_samples)]
    proba = make_proba_with_argmax(argmax, len(CATEGORIES))
    predicted = annotated.with_predictions(proba, category_config=_config())
    return predicted.discretize()


@every_container
def test_the_labeled_part_of_a_column_comes_back(
    container: _Raw, codes: list[int]
) -> None:
    annotated = _sparse(container)
    expected = RECODED[codes]
    assert annotated.y.dtype == np.float32
    assert annotated.labeled.dtype == np.bool_
    np.testing.assert_array_equal(annotated.y, expected)
    np.testing.assert_array_equal(annotated.labeled, ~np.isnan(expected))
    labels = annotated.y[annotated.labeled].astype(np.uint8)
    assert labels.tolist() == expected[~np.isnan(expected)].tolist()


@every_container
def test_gaps_are_background_by_default(container: _Raw, codes: list[int]) -> None:
    table = _labeled_part(container)
    expected = np.nan_to_num(RECODED[codes], nan=CATEGORIES.index("bg"))
    for annotated in (
        container.with_annotations(table, category_config=_config()),
        container.with_annotations(table, category_config=_config(), gaps="background"),
    ):
        assert annotated.y.dtype == np.uint8
        np.testing.assert_array_equal(annotated.y, expected)
        assert annotated.labeled.dtype == np.bool_
        assert annotated.labeled.shape == annotated.y.shape
        assert annotated.labeled.all()


@every_container
def test_other_gaps_are_refused(container: _Raw, codes: list[int]) -> None:
    del codes
    table = _labeled_part(container)
    for gaps in ("bg", "Unlabeled", None):
        with pytest.raises(ValueError, match="gaps must be"):
            _ = container.with_annotations(  # pyright: ignore[reportCallIssue]
                table,
                category_config=_config(),
                gaps=gaps,  # pyright: ignore[reportArgumentType]
            )


def test_at_most_255_categories_next_to_unlabeled_gaps() -> None:
    names = [f"category {i}" for i in range(256)]
    trajectory = make_trajectory_with_annotation([0.0, 1.0], [0, 255], names)
    individual = Individual(trajectory)
    table = extract_observations(individual, column="annotation")
    config = CategoryConfig(names, names[0])
    with pytest.raises(ValueError, match="at most 255 categories"):
        _ = individual.with_annotations(table, category_config=config, gaps="unlabeled")
    annotated = individual.with_annotations(table, category_config=config)
    assert annotated.y.tolist() == [0, 255]


@every_container
def test_unlabeled_time_has_no_interval(container: _Raw, codes: list[int]) -> None:
    annotated = _sparse(container)
    runs = annotated.describe()
    assert sum(run["len"] or 0 for run in runs) == len(codes)
    n_labeled = sum(run["category_code"] is not None for run in runs)
    assert n_labeled < len(runs)
    assert len(annotated.annotations) == n_labeled
    counts = annotated.num_samples_by_category()
    assert sum(counts.values()) == int(annotated.labeled.sum())
    assert set(counts) <= set(CATEGORIES)
    intervals = annotated.num_intervals_by_category()
    assert intervals == rows_by_category(annotated.annotations)
    assert list(intervals) == list(counts)


@every_container
def test_predictions_cover_unlabeled_time(container: _Raw, codes: list[int]) -> None:
    argmax = [i % len(CATEGORIES) for i in range(len(codes))]
    proba = make_proba_with_argmax(argmax, len(CATEGORIES))
    predicted = container.with_predictions(proba, category_config=_config())
    annotated = predicted.discretize().with_annotations(
        _labeled_part(container), category_config=_config(), gaps="unlabeled"
    )
    assert isinstance(
        annotated,
        AnnotatedPredictedIndividual
        | AnnotatedPredictedDyad
        | AnnotatedPredictedGroup
        | AnnotatedPredictedDataset,
    )
    y_pred = annotated.y_pred
    assert y_pred is not None
    assert y_pred.dtype == np.uint8
    np.testing.assert_array_equal(y_pred, argmax)
    np.testing.assert_array_equal(annotated.y, RECODED[codes])
    np.testing.assert_array_equal(annotated.labeled, ~np.isnan(RECODED[codes]))
    intervals = annotated.num_intervals_by_predicted_category()
    assert intervals == rows_by_category(annotated.predictions)
    assert sum(intervals.values()) == len(codes)


def test_scores_count_labeled_time_only() -> None:
    annotated = _sparse(_dataset("dyad"))
    predicted = _predicted(annotated)
    labeled = predicted.labeled
    y_pred = predicted.y_pred
    assert y_pred is not None
    expected = f1_score(
        predicted.y[labeled].astype(np.uint8), y_pred[labeled], len(CATEGORIES)
    )
    np.testing.assert_array_equal(predicted.f1_score_timestamps(), expected)

    table = predicted.predictions_with_true_category()
    assert len(table) < len(predicted.predictions)
    assert predicted.confusion_predictions().sum() == len(table)


@pytest.mark.parametrize("n_kept", [1, 2])
def test_a_selection_keeps_its_labels(n_kept: int) -> None:
    annotated = _sparse(_dataset("individual"))
    assert isinstance(annotated, AnnotatedDataset)
    selected = annotated.with_selection(range(n_kept))
    np.testing.assert_array_equal(selected.y, annotated.y[: 8 * n_kept])
    assert selected.y.dtype == np.float32


def test_a_pinned_index_needs_a_label(
    annotated: AnnotatedDataset,
    keypoint_extractor_and_sampling_fn: tuple[KernelExtractor, object],
) -> None:
    extractor, _ = keypoint_extractor_and_sampling_fn
    config = annotated.category_config
    sparse = annotated.with_annotations(
        annotated.annotations.select_indices(np.array([0, 1, 2])),
        category_config=config,
        gaps="unlabeled",
    )
    unlabeled = np.flatnonzero(~sparse.labeled)
    sampler = Sampler(sparse, random_state=0).with_pinned(unlabeled[:1])
    sizes: dict[str | tuple[str, ...], int | float] = dict.fromkeys(
        config.categories, 1.0
    )
    with pytest.raises(ValueError, match=f"pinned index {unlabeled[0]} is unlabeled"):
        _ = sampler.sample_by_categories(sizes, extractor)
    indices, _, _ = sampler.subsample_indices_by_categories(sizes)
    expected = [unlabeled[0], *np.flatnonzero(sparse.labeled)]
    assert indices.tolist() == sorted(expected)


def test_functions_of_category_codes_point_to_the_labeled_rows() -> None:
    labels: npt.NDArray[np.float32] = np.array([0, np.nan, 1], dtype=np.float32)
    codes = np.array([0, 0, 1], dtype=np.uint8)
    hint = r"got a 1-D array of dtype float32.*y\[labeled\]\.astype\(np\.uint8\)"
    with pytest.raises(TypeError, match=hint):
        _ = compute_balanced_weights(labels, n_categories=2)  # pyright: ignore[reportCallIssue, reportArgumentType]
    with pytest.raises(TypeError, match=hint):
        _ = f1_score(labels, codes, 2)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match=hint):
        _ = f1_score(codes, labels, 2)  # pyright: ignore[reportArgumentType]


def test_a_raw_container_has_no_labels() -> None:
    dataset = _dataset("individual")
    assert not hasattr(dataset, "labeled")
    predicted = dataset.with_predictions(
        make_proba_with_argmax([0] * 16, 3), category_config=_config()
    )
    assert isinstance(predicted, PredictedDataset)
    assert not hasattr(predicted, "labeled")


def test_labels_as_codes_in_typed_code() -> None:
    """The conversions a strictly typed caller writes, for each kind of labels."""
    group = _group("individual")
    dense = group.with_annotations(_labeled_part(group), category_config=_config())
    every: np.ndarray[tuple[int], np.dtype[np.uint8]] = dense.y.astype(np.uint8)
    np.testing.assert_array_equal(every, dense.y)

    sparse = group.with_annotations(
        _labeled_part(group), category_config=_config(), gaps="unlabeled"
    )
    codes = sparse.y[sparse.labeled].astype(np.uint8)
    weights = compute_balanced_weights(codes, n_categories=len(CATEGORIES))
    assert weights.shape == codes.shape
