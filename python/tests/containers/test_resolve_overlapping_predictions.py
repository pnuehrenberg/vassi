"""The priority callable's Python surface on `resolve_overlapping_predictions`."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal, overload

import numpy as np
import pytest

from tests._columns import build_dyad_annotations
from tests.containers.conftest import make_quantized
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import (
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from vassi.containers.group import AnnotatedPredictedGroup, Group, PredictedGroup
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

CATEGORIES = ["approach", "background", "chase"]
APPROACH = CATEGORIES.index("approach")
BACKGROUND = CATEGORIES.index("background")
CHASE = CATEGORIES.index("chase")
CONFIG = CategoryConfig(categories=CATEGORIES, background="background")
TIMESTAMPS = 12
CHASE_WINDOW = slice(4, 8)
CONTESTED_CHASE = slice(0, 6)
CONTESTED_APPROACH = slice(3, TIMESTAMPS)


def _trajectories(
    actors: tuple[int, ...],
) -> dict[int | str, QuantizedTrajectoryView]:
    return {
        actor: make_quantized([float(t) for t in range(TIMESTAMPS)], [0.0] * TIMESTAMPS)
        for actor in actors
    }


def _dyad_group(
    actors: tuple[int, ...],
) -> tuple[Group, list[tuple[int | str, int | str]]]:
    """A dyad group over ``actors``, with its keys in iteration order."""
    group = Group.from_trajectories(
        _trajectories(actors), actor_dtype=int, element_type="dyad"
    )
    # A dyad group keys on (actor, recipient); the iterator's key type also
    # admits the bare actor id an individual group uses, so narrow before
    # unpacking.
    keys: list[tuple[int | str, int | str]] = []
    for key, _ in group:
        assert isinstance(key, tuple)
        keys.append(key)
    return group, keys


def _probabilities(
    num_blocks: int, category: int
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """A probability matrix predicting ``category`` at every sample."""
    y_proba = np.full((num_blocks * TIMESTAMPS, len(CATEGORIES)), 0.1)
    y_proba[:, category] = 0.8
    return y_proba


@overload
def _predicted(
    container: Group, y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]]
) -> PredictedGroup: ...
@overload
def _predicted(
    container: Dataset, y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]]
) -> PredictedDataset: ...
def _predicted(
    container: Group | Dataset,
    y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]],
) -> PredictedGroup | PredictedDataset:
    """Attach ``y_proba`` and discretize it into per-timestamp predictions."""
    return container.with_predictions(y_proba, category_config=CONFIG).discretize()


def three_actor_predicted_group() -> PredictedGroup:
    """Three actors, six dyads, one contested actor.

    Actor 1 predicts "approach" toward 2 over the whole span and, more
    confidently, "chase" toward 3 over ``CHASE_WINDOW``, so actor 1's approach
    bout loses that stretch and its one source interval is clipped into two
    rows. Every other dyad stays background.
    """
    group, keys = _dyad_group((1, 2, 3))
    assert keys == [(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)]

    y_proba = _probabilities(len(keys), BACKGROUND)
    for block, key in enumerate(keys):
        base = block * TIMESTAMPS
        if key == (1, 2):
            y_proba[base : base + TIMESTAMPS, APPROACH] = 0.7
            y_proba[base : base + TIMESTAMPS, BACKGROUND] = 0.2
        elif key == (1, 3):
            window = slice(base + CHASE_WINDOW.start, base + CHASE_WINDOW.stop)
            y_proba[window, CHASE] = 0.9
            y_proba[window, BACKGROUND] = 0.05
    return _predicted(group, y_proba)


def contested_categories_group() -> PredictedGroup:
    """Two channels of actor 1 that the tie-break and the categories split apart.

    Actor 1 chases 2 over ``[0, 5]`` and approaches 3 over ``[3, 11]``, so the
    two contest ``[3, 5]``. The approach is the later row over that stretch, so
    a priority tie awards it there, while a rule ranking chases above approaches
    awards it to the chase. The two outcomes differ over three timestamps in
    each channel, which is what makes a category rule's effect measurable.
    """
    group, keys = _dyad_group((1, 2, 3))
    y_proba = _probabilities(len(keys), BACKGROUND)
    for block, key in enumerate(keys):
        base = block * TIMESTAMPS
        if key == (1, 2):
            chase = slice(base + CONTESTED_CHASE.start, base + CONTESTED_CHASE.stop)
            y_proba[chase, CHASE] = 0.9
            y_proba[chase, BACKGROUND] = 0.05
        elif key == (1, 3):
            approach = slice(
                base + CONTESTED_APPROACH.start, base + CONTESTED_APPROACH.stop
            )
            y_proba[approach, APPROACH] = 0.7
            y_proba[approach, BACKGROUND] = 0.2
    return _predicted(group, y_proba)


def _dyad_container(
    kind: str, annotated: bool
) -> (
    PredictedGroup
    | PredictedDataset
    | AnnotatedPredictedGroup
    | AnnotatedPredictedDataset
):
    """A dyad container of three actors, every dyad predicting "chase" throughout."""
    group, keys = _dyad_group((1, 2, 3))
    y_proba = _probabilities(len(keys), CHASE)
    if kind == "group":
        predicted = _predicted(group, y_proba)
    else:
        dataset = Dataset.from_trajectories(
            {0: _trajectories((1, 2, 3))},
            group_dtype=int,
            actor_dtype=int,
            element_type="dyad",
        )
        predicted = _predicted(dataset, y_proba)
    if not annotated:
        return predicted
    annotations = build_dyad_annotations(
        [(1, 2, 0, 5, "chase")],
        CATEGORIES,
        group_values=[0] if kind == "dataset" else None,
    )
    both = predicted.with_annotations(annotations, category_config=CONFIG)
    assert isinstance(both, AnnotatedPredictedGroup | AnnotatedPredictedDataset)
    return both


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("container", ["group", "dataset"])
def test_max_bout_gap_scores_bouts_and_then_intervals(
    container: str, annotated: bool
) -> None:
    levels: list[str] = []

    def record(
        table: QuantizedIntervalTable,
        _y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        _sample_index: np.ndarray[tuple[int], np.dtype[np.int64]],
        _sample_category: np.ndarray[tuple[int], np.dtype[np.uint8]],
        _row_offsets: np.ndarray[tuple[int], np.dtype[np.int64]],
        level: Literal["bout", "interval"],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        levels.append(level)
        return np.ones(len(table))

    predicted = _dyad_container(container, annotated)
    _ = predicted.resolve_overlapping_predictions(record, max_bout_gap=0)
    assert levels == ["bout", "interval"]


def test_callable_receives_the_documented_arguments() -> None:
    seen: list[tuple[list[str], int, tuple[int, ...], str]] = []

    def record(
        table: QuantizedIntervalTable,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        sample_index: np.ndarray[tuple[int], np.dtype[np.int64]],
        sample_category: np.ndarray[tuple[int], np.dtype[np.uint8]],
        row_offsets: np.ndarray[tuple[int], np.dtype[np.int64]],
        level: Literal["bout", "interval"],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        assert sample_index.dtype == np.int64
        assert sample_category.dtype == np.uint8
        assert row_offsets.dtype == np.int64
        assert y_proba.ndim == 2
        assert row_offsets.shape == (len(table) + 1,)
        assert int(row_offsets[0]) == 0
        assert int(row_offsets[-1]) == sample_index.shape[0]
        assert np.all(np.diff(row_offsets) > 0)
        assert sample_category.shape == sample_index.shape
        seen.append((table.columns, len(table), y_proba.shape, level))
        probability = y_proba[sample_index, sample_category]
        return np.add.reduceat(probability, row_offsets[:-1]) / np.diff(row_offsets)

    _ = three_actor_predicted_group().resolve_overlapping_predictions(
        record, max_bout_gap=1
    )

    assert [level for _, _, _, level in seen] == ["bout", "interval"]
    bout_columns, _, _, _ = seen[0]
    interval_columns, _, _, _ = seen[1]
    assert "category" not in bout_columns
    assert "category" in interval_columns
    for columns in (bout_columns, interval_columns):
        assert "mean_probability" in columns
        assert "max_probability" in columns


def test_reduced_probability_reproduces_mean_probability() -> None:
    def mean_over_covered_samples(
        _table: QuantizedIntervalTable,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        sample_index: np.ndarray[tuple[int], np.dtype[np.int64]],
        sample_category: np.ndarray[tuple[int], np.dtype[np.uint8]],
        row_offsets: np.ndarray[tuple[int], np.dtype[np.int64]],
        _level: Literal["bout", "interval"],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        probability = y_proba[sample_index, sample_category]
        return np.add.reduceat(probability, row_offsets[:-1]) / np.diff(row_offsets)

    predicted = three_actor_predicted_group()
    from_callable = predicted.resolve_overlapping_predictions(mean_over_covered_samples)
    from_builtin = predicted.resolve_overlapping_predictions("mean_probability")
    assert from_callable.y_pred is not None
    assert from_builtin.y_pred is not None
    assert np.array_equal(from_callable.y_pred, from_builtin.y_pred)


def test_a_clipped_row_carries_only_its_clipped_samples() -> None:
    """A clipped interval's sample slice covers only the span the clipping keeps."""
    covered: dict[str, int] = {}

    def check(
        table: QuantizedIntervalTable,
        _y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        _sample_index: np.ndarray[tuple[int], np.dtype[np.int64]],
        _sample_category: np.ndarray[tuple[int], np.dtype[np.uint8]],
        row_offsets: np.ndarray[tuple[int], np.dtype[np.int64]],
        level: Literal["bout", "interval"],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        if level == "interval":
            assert np.array_equal(np.diff(row_offsets), table.stop - table.start + 1)
        covered[level] = int(row_offsets[-1])
        return np.ones(len(table))

    _ = three_actor_predicted_group().resolve_overlapping_predictions(
        check, max_bout_gap=1
    )

    # Without this the length equality above passes vacuously on a run where
    # nothing was clipped. The bout pass takes CHASE_WINDOW away from actor
    # 1's approach bout, so the interval level covers strictly fewer samples
    # than the bout level did.
    assert covered["interval"] < covered["bout"]


def test_a_raising_callable_propagates_its_own_exception() -> None:
    class Sentinel(Exception):
        pass

    def raiser(*_: object) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        raise Sentinel("from the callable")

    with pytest.raises(Sentinel, match="from the callable"):
        _ = three_actor_predicted_group().resolve_overlapping_predictions(raiser)


def _resolved_with(result: Callable[[int], object]) -> object:
    """Resolve with a rule that returns ``result(number of rows)``."""

    def rule(table: QuantizedIntervalTable, *_: object) -> object:
        return result(len(table))

    return three_actor_predicted_group().resolve_overlapping_predictions(
        rule  # pyright: ignore[reportArgumentType]
    )


def test_a_wrong_number_of_values_is_named() -> None:
    message = (
        r"^priority returned 99 values for a table with \d+ rows. It must return one "
        "value per row$"
    )
    with pytest.raises(ValueError, match=message):
        _ = _resolved_with(lambda _: np.ones(99))


def test_a_nan_from_the_rule_names_its_row() -> None:
    def last_is_nan(rows: int) -> list[float]:
        return [1.0] * (rows - 1) + [float("nan")]

    message = (
        r"^priority returned NaN for row \d+ of the table. Every row needs a number$"
    )
    with pytest.raises(ValueError, match=message):
        _ = _resolved_with(last_is_nan)


@pytest.mark.parametrize(
    ("result", "shown"),
    [
        ("high", "str"),
        (None, "NoneType"),
        (3, "int"),
        (np.ones((2, 2)), "a 2-D array of dtype float64"),
    ],
)
def test_a_rule_that_returns_no_values_is_named(result: object, shown: str) -> None:
    message = (
        "the result of priority must be a 1-D array with one number per row of the "
        f"table, got {shown}"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        _ = _resolved_with(lambda _: result)


@pytest.mark.parametrize(
    ("priority", "error"), [("longest", ValueError), (3, TypeError), (None, TypeError)]
)
def test_an_unknown_priority_names_the_known_ones(
    priority: object, error: type[Exception]
) -> None:
    message = (
        "priority must be 'mean_probability', 'max_probability', 'duration' or a "
        f"function, got {priority!r}"
    )
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        _ = three_actor_predicted_group().resolve_overlapping_predictions(
            priority  # pyright: ignore[reportArgumentType]
        )


def test_an_empty_table_never_invokes_the_callable() -> None:
    """A stream that is background everywhere leaves nothing to score."""
    group, keys = _dyad_group((1, 2))
    predicted = _predicted(group, _probabilities(len(keys), BACKGROUND))

    def never(*_: object) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        raise AssertionError("the callable must not be invoked for an empty table")

    _ = predicted.resolve_overlapping_predictions(never, max_bout_gap=1)


def test_a_geometry_only_rule_absorbs_the_rest() -> None:
    def longest_wins(
        table: QuantizedIntervalTable, *_: object
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return (table.stop - table.start + 1).astype(np.float64)

    resolved = three_actor_predicted_group().resolve_overlapping_predictions(
        longest_wins, max_bout_gap=2
    )
    assert resolved.y_pred is not None


def test_a_category_keyed_rule_resolves_the_label_to_its_code() -> None:
    """Comparing the category codes against a label string decides nothing.

    ``column("category")`` returns the codes, so ``== "chase"`` is all-``False``
    and every row ties at 1.0. The fixture is built so that the tie-break and
    the category rule award the contested stretch to different channels, which
    is what the exact assertions below separate.
    """

    def chases_outrank_approaches(
        table: QuantizedIntervalTable,
        _y_proba: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        _sample_index: np.ndarray[tuple[int], np.dtype[np.int64]],
        _sample_category: np.ndarray[tuple[int], np.dtype[np.uint8]],
        _row_offsets: np.ndarray[tuple[int], np.dtype[np.int64]],
        level: Literal["bout", "interval"],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        if level == "bout":
            return (table.stop - table.start + 1).astype(np.float64)
        dtype = table.dtype_for("category")
        assert isinstance(dtype, CategoricalDType)
        chase = dtype.categories.index("chase")
        return np.where(table.column("category") == chase, 2.0, 1.0)

    predicted = contested_categories_group()

    # The bout table carries no ``category`` column, so the rule's guard on
    # ``level`` keeps the bout pass from raising.
    with_bouts = predicted.resolve_overlapping_predictions(
        chases_outrank_approaches, max_bout_gap=1
    )
    assert with_bouts.y_pred is not None

    # Without a gap the two channels reach the interval pass still overlapping,
    # so the category ranking is what splits them: the chase keeps all of
    # [0, 5] and the approach is clipped to [6, 11]. A rule that ties every row
    # leaves the split to row order, which puts it at 3 instead.
    resolved = predicted.resolve_overlapping_predictions(chases_outrank_approaches)
    assert resolved.y_pred is not None
    assert np.array_equal(
        resolved.y_pred[:TIMESTAMPS], np.array([CHASE] * 6 + [BACKGROUND] * 6)
    )
    assert np.array_equal(
        resolved.y_pred[TIMESTAMPS : 2 * TIMESTAMPS],
        np.array([BACKGROUND] * 6 + [APPROACH] * 6),
    )


@pytest.mark.parametrize("max_bout_gap", [-1, -(2**63)])
def test_a_negative_bout_gap_is_refused(max_bout_gap: int) -> None:
    group, keys = _dyad_group((1, 2))
    dataset = Dataset.from_trajectories(
        {1: _trajectories((1, 2))},
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    for category in (APPROACH, BACKGROUND):
        y_proba = _probabilities(len(keys), category)
        for predicted in (_predicted(group, y_proba), _predicted(dataset, y_proba)):
            with pytest.raises(ValueError, match="max_bout_gap must not be negative"):
                _ = predicted.resolve_overlapping_predictions(
                    "duration", max_bout_gap=max_bout_gap
                )
