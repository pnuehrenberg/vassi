"""Integration tests for .smooth_with on all 8 Predicted container variants.

Covers:
- OneForAll (single callable) and Mapping (per-category) dispatch forms
- Identity / simple-smoother / per-category behavior
- Error paths (wrong dtype, wrong length, callable raises, mapping with unknown key)
- y_pred dropped after smoothing
- Read-only contract on the input numpy view
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.containers.conftest import make_quantized
from vassi.containers import CategoryConfig
from vassi.containers.dyad import Dyad, PredictedDyad
from vassi.containers.individual import (
    AnnotatedPredictedIndividual,
    Individual,
    PredictedIndividual,
)
from vassi.tabular_intervals import QuantizedIntervalTable


def _make_predicted_individual(
    individual: Individual,
    category_config: CategoryConfig,
    seed: int = 42,
) -> PredictedIndividual:
    """The individual with random probabilities as its predictions."""
    n = individual.num_samples
    n_cats = len(category_config.categories)
    rng = np.random.default_rng(seed)
    y_proba = rng.random((n, n_cats))
    y_proba /= y_proba.sum(axis=1, keepdims=True)
    return individual.with_predictions(y_proba, category_config=category_config)


def _make_annotated_predicted_individual(
    individual: Individual,
    annotations: QuantizedIntervalTable,
    category_config: CategoryConfig,
) -> AnnotatedPredictedIndividual:
    annotated = individual.with_annotations(
        annotations, category_config=category_config
    )
    n = individual.num_samples
    n_cats = len(category_config.categories)
    rng = np.random.default_rng(42)
    y_proba = rng.random((n, n_cats))
    y_proba /= y_proba.sum(axis=1, keepdims=True)
    return annotated.with_predictions(y_proba, category_config=category_config)


def _make_predicted_dyad(
    dyad: Dyad, category_config: CategoryConfig, seed: int = 42
) -> PredictedDyad:
    n = dyad.num_samples
    n_cats = len(category_config.categories)
    rng = np.random.default_rng(seed)
    y_proba = rng.random((n, n_cats))
    y_proba /= y_proba.sum(axis=1, keepdims=True)
    return dyad.with_predictions(y_proba, category_config=category_config)


# ----------------------------------------------------------------------------
# OneForAll (single callable) tests on PredictedIndividual
# ----------------------------------------------------------------------------


def test_smooth_with_identity_callable_preserves_y_proba(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with(lambda x: x.copy())
    np.testing.assert_array_equal(result.y_proba, original)
    assert result.y_pred is None  # always dropped


def test_smooth_with_one_for_all_scales_all_columns(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with(lambda x: x * 0.5)
    np.testing.assert_allclose(result.y_proba, original * 0.5)


# ----------------------------------------------------------------------------
# Mapping (per-category) tests
# ----------------------------------------------------------------------------


def test_smooth_with_mapping_per_category(
    individual: Individual, category_config: CategoryConfig
) -> None:
    # category_config = CategoryConfig(["bg", "a", "b"], "bg")
    predicted = _make_predicted_individual(individual, category_config)
    original = predicted.y_proba.copy()
    mapping = {
        "bg": lambda x: x * 0.0,
        "a": lambda x: x * 0.5,
        # "b" omitted → pass-through
    }
    result = predicted.smooth_with(mapping)

    # Lookup column indices via the category config order.
    cats = category_config.categories
    bg_idx = cats.index("bg")
    a_idx = cats.index("a")
    b_idx = cats.index("b")

    np.testing.assert_allclose(result.y_proba[:, bg_idx], 0.0)
    np.testing.assert_allclose(result.y_proba[:, a_idx], original[:, a_idx] * 0.5)
    np.testing.assert_array_equal(result.y_proba[:, b_idx], original[:, b_idx])


def test_smooth_with_empty_mapping_passes_through_all_categories(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with({})
    np.testing.assert_array_equal(result.y_proba, original)
    assert result.y_pred is None  # still dropped


# ----------------------------------------------------------------------------
# Dtype handling
# ----------------------------------------------------------------------------


def test_smooth_with_callable_returns_f32_is_cast_to_f64(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with(lambda x: (x * 0.5).astype(np.float32))
    assert result.y_proba.dtype == np.float64
    np.testing.assert_allclose(result.y_proba, original * 0.5, rtol=1e-6)


# ----------------------------------------------------------------------------
# Error paths
# ----------------------------------------------------------------------------


def test_smooth_with_callable_returns_wrong_length_raises_value_error(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    with pytest.raises(ValueError, match="expected length"):
        _ = predicted.smooth_with(lambda x: x[:-1])  # off-by-one


def test_smooth_with_callable_returns_wrong_dtype_raises_type_error(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    with pytest.raises(
        TypeError,
        match=(
            r"^smooth_with result for element category '\w+' must be a 1-D array "
            r"of dtype float32 or float64, got a 1-D array of dtype int32$"
        ),
    ):
        _ = predicted.smooth_with(lambda x: x.astype(np.int32))  # pyright: ignore[reportArgumentType]


def test_smooth_with_callable_returns_2d_raises_type_error(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    with pytest.raises(TypeError, match="1-D"):
        _ = predicted.smooth_with(lambda x: np.stack([x, x]))


def test_smooth_with_callable_raises_propagates_with_context(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)

    def boom(_x: np.ndarray) -> np.ndarray:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _ = predicted.smooth_with(boom)


def test_smooth_with_callable_preserves_exception_type(
    individual: Individual, category_config: CategoryConfig
) -> None:
    """Exception types raised by user callables survive the Rust round-trip.

    Verifies the Error::PythonError(PyErr) threading: a KeyError raised
    inside the callable must surface as KeyError on the Python side, not
    be flattened to RuntimeError.
    """
    predicted = _make_predicted_individual(individual, category_config)

    def raise_key_error(_x: np.ndarray) -> np.ndarray:
        raise KeyError("missing_key")

    with pytest.raises(KeyError, match="missing_key"):
        _ = predicted.smooth_with(raise_key_error)

    def raise_value_error(_x: np.ndarray) -> np.ndarray:
        raise ValueError("bad value")

    with pytest.raises(ValueError, match="bad value"):
        _ = predicted.smooth_with(raise_value_error)

    class CustomError(Exception):
        pass

    def raise_custom(_x: np.ndarray) -> np.ndarray:
        raise CustomError("custom message")

    with pytest.raises(CustomError, match="custom message"):
        _ = predicted.smooth_with(raise_custom)


def test_smooth_with_mapping_unknown_key_raises_key_error_before_processing(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    invocations: list[int] = []

    def recorder(x: np.ndarray) -> np.ndarray:
        invocations.append(len(x))
        return x

    with pytest.raises(KeyError, match="zzz"):
        _ = predicted.smooth_with({"zzz": recorder})

    # The error is raised before the first call.
    assert invocations == []


def test_smooth_with_mapping_non_callable_value_raises_type_error(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    with pytest.raises(TypeError, match="callable"):
        _ = predicted.smooth_with({"bg": 42})  # pyright: ignore[reportArgumentType]


def test_smooth_with_mapping_non_string_key_raises_type_error(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    with pytest.raises(TypeError):
        _ = predicted.smooth_with({0: lambda x: x})  # pyright: ignore[reportArgumentType]


def test_smooth_with_non_callable_non_mapping_raises_type_error(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    with pytest.raises(TypeError):
        _ = predicted.smooth_with(42)  # pyright: ignore[reportArgumentType]


# ----------------------------------------------------------------------------
# Read-only contract
# ----------------------------------------------------------------------------


def test_smooth_with_callable_input_is_read_only(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    captured: list[bool] = []

    def check_readonly(x: np.ndarray) -> np.ndarray:
        captured.append(bool(x.flags.writeable))
        return x.copy()

    _ = predicted.smooth_with(check_readonly)
    assert all(flag is False for flag in captured)


def test_smooth_with_callable_attempting_mutation_raises(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)

    def mutate(x: np.ndarray) -> np.ndarray:
        x[0] = 999.0  # should raise ValueError: read-only
        return x

    with pytest.raises(ValueError, match="read-only"):
        _ = predicted.smooth_with(mutate)


# ----------------------------------------------------------------------------
# y_pred drop semantics
# ----------------------------------------------------------------------------


def test_smooth_with_drops_y_pred_after_discretize(
    individual: Individual, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_individual(individual, category_config)
    discretized = predicted.discretize()
    assert discretized.y_pred is not None  # sanity
    smoothed = discretized.smooth_with(lambda x: x.copy())
    assert smoothed.y_pred is None


# ----------------------------------------------------------------------------
# AnnotatedPredictedIndividual coverage
# ----------------------------------------------------------------------------


def test_annotated_predicted_individual_smooth_with_identity(
    individual: Individual,
    annotations: QuantizedIntervalTable,
    category_config: CategoryConfig,
) -> None:
    ap = _make_annotated_predicted_individual(individual, annotations, category_config)
    original = ap.y_proba.copy()
    result = ap.smooth_with(lambda x: x.copy())
    np.testing.assert_array_equal(result.y_proba, original)
    assert result.y_pred is None
    assert isinstance(result, AnnotatedPredictedIndividual)


# ----------------------------------------------------------------------------
# Dyad coverage
# ----------------------------------------------------------------------------


def test_dyad_smooth_with_identity_preserves_y_proba(
    dyad: Dyad, category_config: CategoryConfig
) -> None:
    predicted = _make_predicted_dyad(dyad, category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with(lambda x: x.copy())
    np.testing.assert_array_equal(result.y_proba, original)
    assert result.y_pred is None


# ----------------------------------------------------------------------------
# Group / Dataset coverage
# ----------------------------------------------------------------------------


def _make_predicted_individual_group(category_config: CategoryConfig, seed: int = 42):
    """Build a small PredictedGroup using the test_group.py pattern."""
    from vassi.containers.group import Group
    from vassi.trajectory.trajectory import QuantizedTrajectoryView

    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        0: make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]),
        1: make_quantized([6.0, 7.0, 8.0, 9.0, 10.0], [50.0, 40.0, 30.0, 20.0, 10.0]),
    }
    group = Group.from_trajectories(
        trajectories, actor_dtype=int, element_type="individual"
    )
    n = group.num_samples
    n_cats = len(category_config.categories)
    rng = np.random.default_rng(seed)
    y_proba = rng.random((n, n_cats))
    y_proba /= y_proba.sum(axis=1, keepdims=True)
    return group.with_predictions(y_proba, category_config=category_config)


def test_group_smooth_with_identity_preserves_y_proba_per_element(
    category_config: CategoryConfig,
) -> None:
    predicted = _make_predicted_individual_group(category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with(lambda x: x.copy())
    np.testing.assert_array_equal(result.y_proba, original)


def test_group_smooth_with_one_for_all_scales_all_elements(
    category_config: CategoryConfig,
) -> None:
    predicted = _make_predicted_individual_group(category_config)
    original = predicted.y_proba.copy()
    result = predicted.smooth_with(lambda x: x * 0.5)
    np.testing.assert_allclose(result.y_proba, original * 0.5)


def test_group_smooth_with_per_element_boundary_preservation(
    category_config: CategoryConfig,
) -> None:
    """A length-recording closure should be invoked once per (element, category)
    with the per-element row count, never the concatenated length."""
    predicted = _make_predicted_individual_group(category_config)
    n_cats = len(category_config.categories)
    expected_lengths: list[int] = []

    def length_recorder(x: np.ndarray) -> np.ndarray:
        expected_lengths.append(len(x))
        return x.copy()

    _ = predicted.smooth_with(length_recorder)
    # 2 individuals × n_cats categories = 2*n_cats invocations,
    # each with length 5 (each individual has 5 samples).
    assert len(expected_lengths) == 2 * n_cats
    assert all(length == 5 for length in expected_lengths)


def test_group_smooth_with_mapping_unknown_key_raises_before_processing(
    category_config: CategoryConfig,
) -> None:
    predicted = _make_predicted_individual_group(category_config)
    invocations: list[int] = []

    def recorder(x: np.ndarray) -> np.ndarray:
        invocations.append(len(x))
        return x

    with pytest.raises(KeyError, match="zzz"):
        _ = predicted.smooth_with({"zzz": recorder})

    assert invocations == []


# ----------------------------------------------------------------------------
# Cross-container consistency
# ----------------------------------------------------------------------------


def test_cross_container_individual_group_consistency(
    category_config: CategoryConfig,
) -> None:
    """Same y_proba data, same callable: an Individual and a 1-element Group
    must produce element-wise identical smoothed output (per-element view)."""
    # Build an Individual and a 1-element Group with the same trajectory.
    timestamps = [1.0, 2.0, 3.0, 4.0, 5.0]
    x_values = [10.0, 20.0, 30.0, 40.0, 50.0]
    traj = make_quantized(timestamps, x_values)

    from vassi.containers.group import Group
    from vassi.trajectory.trajectory import QuantizedTrajectoryView

    individual = Individual(traj)
    trajectories: dict[int | str, QuantizedTrajectoryView] = {0: traj}
    group = Group.from_trajectories(
        trajectories, actor_dtype=int, element_type="individual"
    )

    n = individual.num_samples
    n_cats = len(category_config.categories)
    rng = np.random.default_rng(123)
    y_proba = rng.random((n, n_cats))
    y_proba /= y_proba.sum(axis=1, keepdims=True)

    pred_ind = individual.with_predictions(y_proba, category_config=category_config)
    pred_grp = group.with_predictions(y_proba, category_config=category_config)

    # Use a non-trivial per-category smoother that varies the output based
    # on both the input and the category index, so we catch broadcast bugs
    # and per-category independence bugs. Mapping dispatch forces each
    # category through a distinct callable.
    smoother_map = {
        category_config.categories[0]: lambda x: x.copy(),  # pass-through
        category_config.categories[1]: lambda x: np.clip(x + 0.1, 0.0, 1.0),
        category_config.categories[2]: lambda x: np.clip(x - 0.1, 0.0, 1.0),
    }

    res_ind = pred_ind.smooth_with(smoother_map)
    res_grp = pred_grp.smooth_with(smoother_map)

    # Group with 1 element should yield per-element y_proba matching the
    # standalone Individual's y_proba exactly.
    np.testing.assert_allclose(res_ind.y_proba, res_grp.y_proba)


def test_smooth_with_after_group_with_selection_indexed_selector(
    category_config: CategoryConfig,
) -> None:
    """Groups built via with_selection use indexed selectors when the
    chosen actor subset is non-contiguous. smooth_with must transparently
    materialize through column_slice_to_numpy and produce per-element
    output matching the selected actors' original rows (scaled by the
    test's callable)."""
    from vassi.containers.group import Group
    from vassi.trajectory.trajectory import QuantizedTrajectoryView

    # Build a 5-individual group with distinct per-actor trajectories.
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        i: make_quantized(
            [float(i * 10 + t) for t in range(5)],
            [float(i * 100 + t * 10) for t in range(5)],
        )
        for i in range(5)
    }
    group = Group.from_trajectories(
        trajectories, actor_dtype=int, element_type="individual"
    )
    n = group.num_samples
    n_cats = len(category_config.categories)
    rng = np.random.default_rng(7)
    y_proba = rng.random((n, n_cats))
    y_proba /= y_proba.sum(axis=1, keepdims=True)
    predicted = group.with_predictions(y_proba, category_config=category_config)

    # The actors {0, 2, 4} are not contiguous, which forces an indexed selector.
    selected = predicted.with_selection({0, 2, 4})
    assert selected.num_samples == 15  # 3 actors × 5 samples each

    # Apply smooth_with via the indexed selector path.
    result = selected.smooth_with(lambda x: x * 2.0)

    # The doubled y_proba of `selected` must equal `result.y_proba` exactly.
    np.testing.assert_allclose(result.y_proba, selected.y_proba * 2.0)
