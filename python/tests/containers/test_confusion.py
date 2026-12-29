"""Tests for the interval-level confusion matrices and assignment columns.

Three scenarios run through every container level. ``MUTUAL`` swaps approach and
groom between the annotation and the prediction, so both categories are missed
and over-predicted in equal measure. The per-category F1 scores report the same
totals whichever category absorbed the miss, and the confusion matrix tells the
two cases apart. ``ASYMMETRIC`` confuses in one direction only, so none of its
three matrices equals its own transpose, which pins the row and column contract
the docstrings state. ``UNUSED_CATEGORY`` leaves groom out of both the
annotation and the prediction, which empties its F1 denominator at every
resolution and pins the ``zero_division`` contract.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest

from tests.containers.conftest import (
    make_proba_with_argmax,
    make_trajectory_with_annotation,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig, extract_observations
from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
)
from vassi.containers.dyad import AnnotatedDyad, AnnotatedPredictedDyad, Dyad
from vassi.containers.group import AnnotatedGroup, AnnotatedPredictedGroup, Group
from vassi.containers.individual import (
    AnnotatedIndividual,
    AnnotatedPredictedIndividual,
    Individual,
)
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

CATEGORIES = ["background", "approach", "groom"]
BACKGROUND, APPROACH, GROOM = 0, 1, 2
ELEMENT_LENGTH = 20


type ConfusionContainer = (
    AnnotatedPredictedIndividual
    | AnnotatedPredictedDyad
    | AnnotatedPredictedGroup
    | AnnotatedPredictedDataset
)


@dataclass(frozen=True)
class Scenario:
    """One element's annotated labels and the prediction laid over them."""

    annotation_codes: tuple[int, ...]
    prediction_codes: tuple[int, ...]


def _codes(spans: dict[range, int]) -> tuple[int, ...]:
    codes = [BACKGROUND] * ELEMENT_LENGTH
    for span, code in spans.items():
        for sample in span:
            codes[sample] = code
    return tuple(codes)


#: Approach and groom annotated, and the two swapped in the prediction, so both
#: categories are missed and over-predicted in equal measure.
MUTUAL = Scenario(
    annotation_codes=_codes({range(0, 5): APPROACH, range(10, 15): GROOM}),
    prediction_codes=_codes({range(0, 5): GROOM, range(10, 15): APPROACH}),
)

#: Approach lost to background and groom predicted as approach, with no
#: confusion in the reverse direction. No resolution's matrix equals its own
#: transpose here, so this scenario is what pins the row and column contract.
ASYMMETRIC = Scenario(
    annotation_codes=_codes({range(0, 4): APPROACH, range(10, 15): GROOM}),
    prediction_codes=_codes({range(10, 15): APPROACH}),
)

#: Groom neither annotated nor predicted: it has no timestamp and no interval
#: on either side, which empties its F1 denominator at every resolution.
UNUSED_CATEGORY = Scenario(
    annotation_codes=_codes({range(0, 5): APPROACH}),
    prediction_codes=_codes({range(0, 5): APPROACH}),
)


def _config() -> CategoryConfig:
    return CategoryConfig(CATEGORIES, background="background")


def _trajectory(first_timestamp: int, scenario: Scenario) -> QuantizedTrajectoryView:
    stop = first_timestamp + len(scenario.annotation_codes)
    return make_trajectory_with_annotation(
        [float(t) for t in range(first_timestamp, stop)],
        list(scenario.annotation_codes),
        CATEGORIES,
    )


def _proba(
    scenario: Scenario, n_elements: int
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    return make_proba_with_argmax(
        list(scenario.prediction_codes) * n_elements, len(CATEGORIES)
    )


def individual(scenario: Scenario) -> AnnotatedPredictedIndividual:
    element = Individual(_trajectory(1, scenario))
    annotated = element.with_annotations(
        extract_observations(element, column="annotation"),
        category_config=_config(),
    )
    return annotated.with_predictions(
        _proba(scenario, 1), category_config=_config()
    ).discretize()


def dyad(scenario: Scenario) -> AnnotatedPredictedDyad:
    element = Dyad(_trajectory(1, scenario), _trajectory(1, scenario))
    annotated = element.with_annotations(
        extract_observations(element, column="annotation"),
        category_config=_config(),
    )
    return annotated.with_predictions(
        _proba(scenario, 1), category_config=_config()
    ).discretize()


def _plain_group(scenario: Scenario) -> Group:
    # Disjoint timestamp ranges keep the concatenated annotation table sorted,
    # which the annotation join requires.
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        1: _trajectory(1, scenario),
        2: _trajectory(1 + ELEMENT_LENGTH, scenario),
    }
    return Group.from_trajectories(
        trajectories, actor_dtype=int, element_type="individual"
    )


def group(scenario: Scenario) -> AnnotatedPredictedGroup:
    container = _plain_group(scenario)
    annotated = container.with_annotations(
        extract_observations(container, column="annotation"),
        category_config=_config(),
    )
    return annotated.with_predictions(
        _proba(scenario, 2), category_config=_config()
    ).discretize()


def _plain_dataset(scenario: Scenario) -> Dataset:
    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        "cage_1": {1: _trajectory(1, scenario)},
        "cage_2": {2: _trajectory(1 + ELEMENT_LENGTH, scenario)},
    }
    return Dataset.from_trajectories(
        trajectories,
        group_dtype=CategoricalDType(["cage_1", "cage_2"]),
        actor_dtype=int,
        element_type="individual",
    )


def dataset(scenario: Scenario) -> AnnotatedPredictedDataset:
    container = _plain_dataset(scenario)
    annotated = container.with_annotations(
        extract_observations(container, column="annotation"),
        category_config=_config(),
    )
    return annotated.with_predictions(
        _proba(scenario, 2), category_config=_config()
    ).discretize()


def dyads_with_sparse_labels() -> AnnotatedPredictedDataset:
    """Two groups of two ordered dyads, predicted right wherever labeled.

    Every dyad is annotated none, approach, undefined, approach for two
    timestamps each. The prediction configuration omits undefined, and approach
    is predicted on the undefined timestamps.
    """
    categories = ["undefined", "none", "approach"]
    trajectory = make_trajectory_with_annotation(
        [float(t) for t in range(1, 9)], [1, 1, 2, 2, 0, 0, 2, 2], categories
    )
    container = Dataset.from_trajectories(
        {group: {1: trajectory, 2: trajectory} for group in (1, 2)},
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    annotated = container.with_annotations(
        extract_observations(container, column="annotation"),
        category_config=CategoryConfig(categories, background="undefined"),
    )
    return annotated.with_predictions(
        make_proba_with_argmax([0, 0, 1, 1, 1, 1, 1, 1] * 4, 2),
        category_config=CategoryConfig(["none", "approach"], background="none"),
    ).discretize()


def individual_with_a_narrower_prediction_config() -> AnnotatedPredictedIndividual:
    """An individual whose prediction config omits an annotated category.

    Annotated under ``CATEGORIES``, predicted under a two-category
    configuration that omits groom and lists its two shared categories in the
    opposite order, so the two encodings disagree on every code. A column
    decoded against the wrong one of the two reads wrong.
    """
    narrowed = CategoryConfig(["approach", "background"], background="background")
    element = Individual(_trajectory(1, ASYMMETRIC))
    annotated = element.with_annotations(
        extract_observations(element, column="annotation"),
        category_config=_config(),
    )
    # Codes in the narrowed configuration: approach 0, background 1.
    narrowed_codes = [
        0 if code == APPROACH else 1 for code in ASYMMETRIC.prediction_codes
    ]
    return annotated.with_predictions(
        make_proba_with_argmax(narrowed_codes, 2), category_config=narrowed
    ).discretize()


BUILDERS = [
    pytest.param(individual, id="individual"),
    pytest.param(dyad, id="dyad"),
    pytest.param(group, id="group"),
    pytest.param(dataset, id="dataset"),
]
ELEMENT_COUNTS = {"individual": 1, "dyad": 1, "group": 2, "dataset": 2}


def _f1_from_matrix(
    matrix: np.ndarray[tuple[int, int], np.dtype[np.uint64]],
    zero_division: float = 0.0,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Reduce a confusion matrix to per-category F1 the way the scorers do."""
    true_positives = np.diag(matrix).astype(np.int64)
    false_positives = matrix.sum(axis=0).astype(np.int64) - true_positives
    false_negatives = matrix.sum(axis=1).astype(np.int64) - true_positives
    denominator = 2 * true_positives + false_positives + false_negatives
    return np.where(
        denominator == 0,
        zero_division,
        2 * true_positives / np.where(denominator == 0, 1, denominator),
    )


#: Each confusion matrix paired with the scorer that reduces it.
RESOLUTIONS = [
    ("confusion_timestamps", "f1_score_timestamps"),
    ("confusion_annotations", "f1_score_annotations"),
    ("confusion_predictions", "f1_score_predictions"),
]


class TestMatrixAgreesWithTheScores:
    @pytest.mark.parametrize("build", BUILDERS)
    def test_every_resolution_reduces_to_its_f1_scores(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(MUTUAL)
        for matrix_name, score_name in RESOLUTIONS:
            matrix = getattr(container, matrix_name)()
            scores = getattr(container, score_name)()
            np.testing.assert_array_equal(_f1_from_matrix(matrix), scores)

    @pytest.mark.parametrize("build", BUILDERS)
    def test_the_matrix_is_square_over_the_prediction_categories(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(MUTUAL)
        n_categories = len(CATEGORIES)
        for name, _ in RESOLUTIONS:
            matrix = getattr(container, name)()
            assert matrix.shape == (n_categories, n_categories)
            assert matrix.dtype == np.uint64

    @pytest.mark.parametrize("build", BUILDERS)
    def test_every_matrix_lands_on_the_documented_axis(
        self,
        request: pytest.FixtureRequest,
        build: Callable[[Scenario], ConfusionContainer],
    ) -> None:
        """Pin the row and column contract with a fixture that is not symmetric.

        Codes are background 0, approach 1, groom 2. Annotated: approach over
        the first four samples, groom over samples 10 to 14. Predicted:
        approach over samples 10 to 14 only. Every matrix below differs from
        its own transpose, so a transposed implementation cannot pass.
        """
        elements = ELEMENT_COUNTS[request.node.callspec.id]
        container = build(ASYMMETRIC)

        # Four approach timestamps predicted background, eleven background on
        # both sides, five groom timestamps predicted approach.
        timestamps = np.array([[11, 0, 0], [4, 0, 0], [0, 5, 0]], dtype=np.uint64)
        # The approach interval assigned background, two background intervals
        # assigned background, the groom interval assigned approach.
        annotations = np.array([[2, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.uint64)
        # The predicted approach interval assigned groom, two background
        # intervals assigned background.
        predictions = np.array([[2, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.uint64)

        for expected, name in [
            (timestamps, "confusion_timestamps"),
            (annotations, "confusion_annotations"),
            (predictions, "confusion_predictions"),
        ]:
            assert not np.array_equal(expected, expected.T), (
                f"the {name} fixture is symmetric and pins nothing"
            )
            np.testing.assert_array_equal(
                getattr(container, name)(),
                expected * elements,
                err_msg=f"{name} is transposed or miscounted",
            )

    @pytest.mark.parametrize("build", BUILDERS)
    def test_the_asymmetric_matrices_reduce_to_their_f1_scores(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(ASYMMETRIC)
        for matrix_name, score_name in RESOLUTIONS:
            matrix = getattr(container, matrix_name)()
            scores = getattr(container, score_name)()
            np.testing.assert_array_equal(_f1_from_matrix(matrix), scores)

    def test_the_timestamp_matrix_matches_a_hand_computed_tally(self) -> None:
        matrix = individual(MUTUAL).confusion_timestamps()
        # Five timestamps annotated approach and predicted groom, five the
        # other way around, and ten background on both sides.
        expected = np.zeros((3, 3), dtype=np.uint64)
        expected[APPROACH, GROOM] = 5
        expected[GROOM, APPROACH] = 5
        expected[BACKGROUND, BACKGROUND] = 10
        np.testing.assert_array_equal(matrix, expected)

    def test_the_annotation_matrix_names_what_absorbed_a_missed_interval(
        self,
    ) -> None:
        matrix = individual(MUTUAL).confusion_annotations()
        # The off-diagonal cells the per-category scores cannot express: each
        # foreground interval went to the other foreground category, not to
        # background.
        assert matrix[APPROACH, GROOM] == 1
        assert matrix[GROOM, APPROACH] == 1
        assert matrix[APPROACH, BACKGROUND] == 0
        assert matrix[GROOM, BACKGROUND] == 0

    def test_the_prediction_matrix_names_what_a_predicted_interval_covered(
        self,
    ) -> None:
        matrix = individual(MUTUAL).confusion_predictions()
        assert matrix[GROOM, APPROACH] == 1
        assert matrix[APPROACH, GROOM] == 1

    def test_a_container_sums_its_elements(self) -> None:
        one = individual(MUTUAL).confusion_annotations()
        two = group(MUTUAL).confusion_annotations()
        np.testing.assert_array_equal(two, 2 * one)


def _labels(table: QuantizedIntervalTable, column: str) -> list[str]:
    dtype = table.dtype_for(column)
    assert isinstance(dtype, CategoricalDType)
    return [dtype.categories[code] for code in table.column(column)]


class TestAssignmentColumns:
    def test_the_annotation_table_gains_one_aligned_column(self) -> None:
        container = individual(MUTUAL)
        decorated = container.annotations_with_predicted_category()
        plain = container.annotations

        assert len(decorated) == len(plain)
        np.testing.assert_array_equal(decorated.start, plain.start)
        np.testing.assert_array_equal(decorated.stop, plain.stop)
        np.testing.assert_array_equal(
            decorated.column("category"), plain.column("category")
        )
        assert set(decorated.columns) - set(plain.columns) == {"predicted_category"}

    def test_the_prediction_table_gains_one_aligned_column(self) -> None:
        container = individual(MUTUAL)
        decorated = container.predictions_with_true_category()
        plain = container.predictions

        assert len(decorated) == len(plain)
        np.testing.assert_array_equal(decorated.start, plain.start)
        np.testing.assert_array_equal(decorated.stop, plain.stop)
        np.testing.assert_array_equal(
            decorated.column("category"), plain.column("category")
        )
        assert set(decorated.columns) - set(plain.columns) == {"true_category"}

    def test_the_added_columns_decode_to_label_strings(self) -> None:
        container = individual(MUTUAL)
        decorated = container.annotations_with_predicted_category()
        assert _labels(decorated, "category") == [
            "approach",
            "background",
            "groom",
            "background",
        ]
        assert _labels(decorated, "predicted_category") == [
            "groom",
            "background",
            "approach",
            "background",
        ]

        decorated = container.predictions_with_true_category()
        assert _labels(decorated, "category") == [
            "groom",
            "background",
            "approach",
            "background",
        ]
        assert _labels(decorated, "true_category") == [
            "approach",
            "background",
            "groom",
            "background",
        ]

    @pytest.mark.parametrize("build", BUILDERS)
    def test_the_assignment_column_tallies_to_the_matrix(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(MUTUAL)
        decorated = container.annotations_with_predicted_category()
        tallied = np.zeros((len(CATEGORIES), len(CATEGORIES)), dtype=np.uint64)
        for annotated_code, assigned_code in zip(
            decorated.column("category"),
            decorated.column("predicted_category"),
            strict=True,
        ):
            tallied[annotated_code, assigned_code] += 1
        np.testing.assert_array_equal(tallied, container.confusion_annotations())

    @pytest.mark.parametrize("build", BUILDERS)
    def test_a_repeated_call_returns_the_same_table(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(MUTUAL)
        for name in (
            "annotations_with_predicted_category",
            "predictions_with_true_category",
        ):
            first = getattr(container, name)()
            second = getattr(container, name)()
            np.testing.assert_array_equal(first.start, second.start)
            np.testing.assert_array_equal(first.stop, second.stop)
            assert first.columns == second.columns

    def test_the_identity_columns_survive_the_added_column(self) -> None:
        decorated = group(MUTUAL).annotations_with_predicted_category()
        assert "actor" in decorated.columns


class TestCodeSpaces:
    """The prediction configuration need not list every annotated category."""

    def test_an_omitted_category_counts_in_the_background_column(self) -> None:
        container = individual_with_a_narrower_prediction_config()
        matrix = container.confusion_predictions()
        assert matrix.shape == (2, 2)
        # Codes in the narrowed configuration: approach 0, background 1. The
        # predicted approach interval covers the annotated groom, which that
        # configuration does not list, so it lands in the background column.
        np.testing.assert_array_equal(
            matrix, np.array([[0, 1], [0, 2]], dtype=np.uint64)
        )

    def test_the_true_category_column_names_the_omitted_category(self) -> None:
        container = individual_with_a_narrower_prediction_config()
        decorated = container.predictions_with_true_category()
        # The matrix counted this interval as background; the column names it.
        assert _labels(decorated, "true_category") == [
            "background",
            "groom",
            "background",
        ]

    def test_the_predicted_category_column_uses_the_prediction_config(self) -> None:
        container = individual_with_a_narrower_prediction_config()
        decorated = container.annotations_with_predicted_category()
        assert _labels(decorated, "category") == [
            "approach",
            "background",
            "groom",
            "background",
        ]
        # Decoding these codes against the annotation configuration instead
        # would read "approach" three times.
        assert _labels(decorated, "predicted_category") == [
            "background",
            "background",
            "approach",
            "background",
        ]

    def test_the_matrices_still_reduce_to_the_f1_scores(self) -> None:
        container = individual_with_a_narrower_prediction_config()
        for matrix_name, score_name in RESOLUTIONS:
            np.testing.assert_array_equal(
                _f1_from_matrix(getattr(container, matrix_name)()),
                getattr(container, score_name)(),
            )


class TestZeroDivision:
    @pytest.mark.parametrize("build", BUILDERS)
    @pytest.mark.parametrize("scorer", [name for _, name in RESOLUTIONS])
    def test_an_empty_denominator_scores_zero_by_default(
        self, build: Callable[[Scenario], ConfusionContainer], scorer: str
    ) -> None:
        container = build(UNUSED_CATEGORY)
        assert getattr(container, scorer)()[GROOM] == 0.0

    @pytest.mark.parametrize("build", BUILDERS)
    @pytest.mark.parametrize("scorer", [name for _, name in RESOLUTIONS])
    def test_an_empty_denominator_takes_the_requested_value(
        self, build: Callable[[Scenario], ConfusionContainer], scorer: str
    ) -> None:
        container = build(UNUSED_CATEGORY)
        assert getattr(container, scorer)(zero_division=1.0)[GROOM] == 1.0

    @pytest.mark.parametrize("build", BUILDERS)
    def test_the_matrices_reduce_with_the_requested_value(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(UNUSED_CATEGORY)
        for matrix_name, score_name in RESOLUTIONS:
            matrix = getattr(container, matrix_name)()
            np.testing.assert_array_equal(
                _f1_from_matrix(matrix, zero_division=0.25),
                getattr(container, score_name)(zero_division=0.25),
            )


def _random_scenario(seed: int) -> Scenario:
    """Intervals of one to six timestamps with independent random codes per side."""
    rng = np.random.default_rng(seed)

    def codes() -> tuple[int, ...]:
        intervals = rng.integers(len(CATEGORIES), size=60)
        return tuple(np.repeat(intervals, rng.integers(1, 7, size=60))[:60].tolist())

    return Scenario(annotation_codes=codes(), prediction_codes=codes())


IGNORED_SETS = [
    ["background"],
    ["approach"],
    ["groom"],
    ["background", "groom"],
]


SCORING_METHODS = [name for resolution in RESOLUTIONS for name in resolution]


class TestIgnore:
    @pytest.mark.parametrize(
        ("scorer", "counting_everything"),
        [
            ("f1_score_timestamps", [0.667, 0.8]),
            ("f1_score_annotations", [0.667, 0.8]),
            ("f1_score_predictions", [1.0, 1.0]),
        ],
    )
    def test_sparse_labels_score_on_the_labeled_timestamps_alone(
        self, scorer: str, counting_everything: list[float]
    ) -> None:
        score = getattr(dyads_with_sparse_labels(), scorer)
        assert score().round(3).tolist() == counting_everything
        assert score(ignore=["undefined"]).tolist() == [1.0, 1.0]

    @pytest.mark.parametrize("build", BUILDERS)
    def test_every_matrix_leaves_the_ignored_category_out(
        self,
        request: pytest.FixtureRequest,
        build: Callable[[Scenario], ConfusionContainer],
    ) -> None:
        elements = ELEMENT_COUNTS[request.node.callspec.id]
        container = build(ASYMMETRIC)
        for expected, name in [
            ([[11, 0, 0], [4, 0, 0], [0, 0, 0]], "confusion_timestamps"),
            ([[2, 0, 0], [1, 0, 0], [0, 0, 0]], "confusion_annotations"),
            # The predicted approach interval lies on groom alone.
            ([[2, 0, 0], [0, 0, 0], [0, 0, 0]], "confusion_predictions"),
        ]:
            np.testing.assert_array_equal(
                getattr(container, name)(ignore=["groom"]),
                np.array(expected) * elements,
                err_msg=name,
            )

    @pytest.mark.parametrize("build", BUILDERS)
    def test_the_matrices_reduce_to_the_f1_scores(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(MUTUAL)
        for matrix_name, score_name in RESOLUTIONS:
            matrix = getattr(container, matrix_name)(ignore=["groom"])
            np.testing.assert_array_equal(
                _f1_from_matrix(matrix, zero_division=0.25),
                getattr(container, score_name)(ignore=["groom"], zero_division=0.25),
            )

    @pytest.mark.parametrize("build", BUILDERS)
    def test_nothing_ignored_equals_the_call_without_it(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        for name in SCORING_METHODS:
            # A fresh container per method starts from empty caches.
            method = getattr(build(ASYMMETRIC), name)
            plain = method()
            np.testing.assert_array_equal(method(ignore=None), plain, err_msg=name)
            np.testing.assert_array_equal(method(ignore=[]), plain, err_msg=name)
            assert not np.array_equal(method(ignore=["background"]), plain), name
            np.testing.assert_array_equal(method(), plain, err_msg=name)

    @pytest.mark.parametrize("build", BUILDERS)
    def test_an_unknown_name_raises(
        self, build: Callable[[Scenario], ConfusionContainer]
    ) -> None:
        container = build(MUTUAL)
        for name in SCORING_METHODS:
            with pytest.raises(ValueError, match="missing"):
                _ = getattr(container, name)(ignore=["groom", "missing"])

    def test_names_come_from_the_annotation_configuration(self) -> None:
        container = dyads_with_sparse_labels()
        # The prediction configuration does not list undefined.
        with pytest.raises(ValueError, match="undefined"):
            _ = container.f1_score_timestamps(categories=["undefined"])
        scores = container.f1_score_timestamps(
            categories=["approach"], ignore=["undefined"]
        )
        assert scores.tolist() == [1.0]

    @pytest.mark.parametrize("ignored", IGNORED_SETS)
    @pytest.mark.parametrize("seed", range(5))
    def test_timestamps_equal_the_plain_matrix_without_those_timestamps(
        self, seed: int, ignored: list[str]
    ) -> None:
        scenario = _random_scenario(seed)
        kept = [
            sample
            for sample, code in enumerate(scenario.annotation_codes)
            if CATEGORIES[code] not in ignored
        ]
        remaining = Scenario(
            annotation_codes=tuple(scenario.annotation_codes[i] for i in kept),
            prediction_codes=tuple(scenario.prediction_codes[i] for i in kept),
        )
        np.testing.assert_array_equal(
            individual(scenario).confusion_timestamps(ignore=ignored),
            individual(remaining).confusion_timestamps(),
        )

    @pytest.mark.parametrize("ignored", IGNORED_SETS)
    @pytest.mark.parametrize("seed", range(5))
    def test_predictions_match_by_the_remaining_timestamps(
        self, seed: int, ignored: list[str]
    ) -> None:
        scenario = _random_scenario(seed)
        container = individual(scenario)
        codes = np.array(scenario.annotation_codes)
        expected = np.zeros((3, 3), dtype=np.uint64)
        predictions = container.predictions
        for start, stop, predicted in zip(
            predictions.start,
            predictions.stop,
            predictions.column("category"),
            strict=True,
        ):
            # The trajectory starts at timestamp 1.
            overlap = np.bincount(codes[start - 1 : stop], minlength=3)
            overlap[[CATEGORIES.index(name) for name in ignored]] = 0
            if overlap.any():
                expected[predicted, overlap.argmax()] += 1
        np.testing.assert_array_equal(
            container.confusion_predictions(ignore=ignored), expected
        )


ANNOTATED_COUNTS = ("num_samples_by_category", "num_intervals_by_category")
PREDICTED_COUNTS = (
    "num_samples_by_predicted_category",
    "num_intervals_by_predicted_category",
)

type NameMethod = Callable[..., object]


def _name_parameters() -> list[tuple[str, NameMethod, str]]:
    """Every method that takes category names, once per parameter."""
    parameters: list[tuple[str, NameMethod, str]] = []

    def add(container: object, name: str, keyword: str) -> None:
        label = f"{type(container).__name__}.{name}-{keyword}"
        parameters.append((label, getattr(container, name), keyword))

    scenario = MUTUAL
    for build in (individual, dyad, group, dataset):
        container = build(scenario)
        for matrix, scorer in RESOLUTIONS:
            add(container, matrix, "ignore")
            add(container, scorer, "ignore")
            add(container, scorer, "categories")
        for name in (*ANNOTATED_COUNTS, *PREDICTED_COUNTS):
            add(container, name, "categories")

    plain = Individual(_trajectory(1, scenario))
    pair = Dyad(_trajectory(1, scenario), _trajectory(1, scenario))
    predictions = _proba(scenario, 1), _proba(scenario, 2)
    for predicted in (
        plain.with_predictions(predictions[0], category_config=_config()),
        pair.with_predictions(predictions[0], category_config=_config()),
        _plain_group(scenario).with_predictions(
            predictions[1], category_config=_config()
        ),
        _plain_dataset(scenario).with_predictions(
            predictions[1], category_config=_config()
        ),
    ):
        for name in PREDICTED_COUNTS:
            add(predicted.discretize(), name, "categories")

    for annotated_type, build in (
        (AnnotatedIndividual, individual),
        (AnnotatedDyad, dyad),
        (AnnotatedGroup, group),
        (AnnotatedDataset, dataset),
    ):
        # The annotated-only class binds these methods too.
        for name in ANNOTATED_COUNTS:
            method = partial(getattr(annotated_type, name), build(scenario))
            label = f"{annotated_type.__name__}.{name}-categories"
            parameters.append((label, method, "categories"))
    return parameters


NAME_PARAMETERS = [
    pytest.param(method, keyword, id=label)
    for label, method, keyword in _name_parameters()
]


class TestCategoryNames:
    """Every ``Iterable[str]`` parameter reads its names by one conversion."""

    @pytest.mark.parametrize(("method", "keyword"), NAME_PARAMETERS)
    def test_every_parameter_takes_a_generator_and_refuses_a_bare_string(
        self, method: NameMethod, keyword: str
    ) -> None:
        names = ["groom", "background"]
        np.testing.assert_equal(
            method(**{keyword: (name for name in names)}), method(**{keyword: names})
        )
        with pytest.raises(TypeError, match=f"'{keyword}'.*pass a list of names"):
            _ = method(**{keyword: "groom"})

    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param(tuple, id="tuple"),
            pytest.param(set, id="set"),
            pytest.param(dict.fromkeys, id="dict"),
            pytest.param(lambda names: dict.fromkeys(names).keys(), id="dict-keys"),
            pytest.param(iter, id="iterator"),
            pytest.param(lambda names: (name for name in names), id="generator"),
            pytest.param(np.array, id="array"),
        ],
    )
    def test_any_iterable_equals_the_list_in_its_order(
        self, kind: Callable[[list[str]], Iterable[str]]
    ) -> None:
        # The scores follow the order of the names.
        score = individual(ASYMMETRIC).f1_score_timestamps
        names = ["groom", "background"]
        in_order = [str(name) for name in kind(names)]
        np.testing.assert_array_equal(
            score(categories=kind(names)), score(categories=in_order)
        )

    @pytest.mark.parametrize("value", [["groom", 1], {1}, b"groom", 3])
    def test_anything_but_names_is_a_type_error(self, value: object) -> None:
        score = individual(MUTUAL).f1_score_timestamps
        with pytest.raises(TypeError, match="categories"):
            _ = score(categories=value)  # pyright: ignore[reportArgumentType]

    def test_an_error_raised_while_iterating_reaches_the_caller(self) -> None:
        def names() -> Iterable[str]:
            yield "groom"
            raise LookupError("no more names")

        with pytest.raises(LookupError, match="no more names"):
            _ = individual(MUTUAL).f1_score_timestamps(categories=names())


class TestBeforeDiscretize:
    @pytest.mark.parametrize(
        "name",
        [
            "confusion_timestamps",
            "confusion_annotations",
            "confusion_predictions",
            "annotations_with_predicted_category",
            "predictions_with_true_category",
        ],
    )
    def test_reading_before_discretize_raises(self, name: str) -> None:
        element = Individual(_trajectory(1, MUTUAL))
        annotated = element.with_annotations(
            extract_observations(element, column="annotation"),
            category_config=_config(),
        )
        undiscretized = annotated.with_predictions(
            _proba(MUTUAL, 1), category_config=_config()
        )
        with pytest.raises(ValueError, match="discretize"):
            _ = getattr(undiscretized, name)()
