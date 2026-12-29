"""``with_predictions`` accepts f32 arrays.

One class of each kind of container is tested, because all of them read the array
with the same function.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.containers.conftest import make_quantized
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.trajectory.trajectory import QuantizedTrajectoryView


@pytest.fixture
def small_individual() -> Individual:
    traj = make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0])
    return Individual(traj)


@pytest.fixture
def small_dyad() -> Dyad:
    traj_a = make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0])
    traj_b = make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [50.0, 40.0, 30.0, 20.0, 10.0])
    return Dyad(traj_a, traj_b)


@pytest.fixture
def small_individual_group() -> Group:
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        0: make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]),
        1: make_quantized([6.0, 7.0, 8.0, 9.0, 10.0], [50.0, 40.0, 30.0, 20.0, 10.0]),
    }
    return Group.from_trajectories(
        trajectories, actor_dtype=int, element_type="individual"
    )


def test_individual_with_predictions_accepts_f32(
    small_individual: Individual, category_config: CategoryConfig
) -> None:
    n = small_individual.num_samples
    n_cats = len(category_config.categories)
    y_proba_f32 = np.full((n, n_cats), 1.0 / n_cats, dtype=np.float32)
    predicted = small_individual.with_predictions(
        y_proba_f32,
        category_config=category_config,
    )
    assert predicted.y_proba.dtype == np.float64
    assert predicted.y_proba.shape == (n, n_cats)
    np.testing.assert_allclose(predicted.y_proba, 1.0 / n_cats, atol=1e-7)


def test_individual_with_predictions_f64_regression(
    small_individual: Individual, category_config: CategoryConfig
) -> None:
    n = small_individual.num_samples
    n_cats = len(category_config.categories)
    y_proba_f64 = np.full((n, n_cats), 0.5, dtype=np.float64)
    predicted = small_individual.with_predictions(
        y_proba_f64, category_config=category_config
    )
    assert predicted.y_proba.dtype == np.float64
    np.testing.assert_array_equal(predicted.y_proba, np.full((n, n_cats), 0.5))


def test_individual_with_predictions_int_dtype_rejected(
    small_individual: Individual, category_config: CategoryConfig
) -> None:
    n = small_individual.num_samples
    n_cats = len(category_config.categories)
    y_proba_int = np.zeros((n, n_cats), dtype=np.int32)
    with pytest.raises(
        TypeError,
        match=(
            r"^y_proba must be a 2-D array of dtype float32 or float64, "
            r"got a 2-D array of dtype int32$"
        ),
    ):
        _ = small_individual.with_predictions(
            y_proba_int,  # pyright: ignore[reportArgumentType]
            category_config=category_config,
        )


def test_dyad_with_predictions_accepts_f32(
    small_dyad: Dyad, category_config: CategoryConfig
) -> None:
    n = small_dyad.num_samples
    n_cats = len(category_config.categories)
    y_proba_f32 = np.full((n, n_cats), 1.0 / n_cats, dtype=np.float32)
    predicted = small_dyad.with_predictions(
        y_proba_f32,
        category_config=category_config,
    )
    assert predicted.y_proba.dtype == np.float64
    assert predicted.y_proba.shape == (n, n_cats)


def test_group_with_predictions_accepts_f32(
    small_individual_group: Group, category_config: CategoryConfig
) -> None:
    n = small_individual_group.num_samples
    n_cats = len(category_config.categories)
    y_proba_f32 = np.full((n, n_cats), 1.0 / n_cats, dtype=np.float32)
    predicted = small_individual_group.with_predictions(
        y_proba_f32,
        category_config=category_config,
    )
    assert predicted.y_proba.dtype == np.float64
    assert predicted.y_proba.shape == (n, n_cats)
    smoothed = predicted.smooth_with(lambda column: column.astype(np.float32))
    assert smoothed.y_proba.dtype == np.float64


def test_dataset_with_predictions_accepts_f32(
    category_config: CategoryConfig,
) -> None:
    # Build a 2-group Dataset via the nested-dict constructor.
    # Dataset.from_trajectories takes
    # dict[group_key, dict[actor_key, QuantizedTrajectoryView]].
    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        0: {
            0: make_quantized([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]),
            1: make_quantized([4.0, 5.0, 6.0], [40.0, 50.0, 60.0]),
        },
        1: {
            2: make_quantized([7.0, 8.0, 9.0], [70.0, 80.0, 90.0]),
        },
    }
    dataset = Dataset.from_trajectories(
        trajectories,
        group_dtype=int,
        actor_dtype=int,
        element_type="individual",
    )

    n = dataset.num_samples
    n_cats = len(category_config.categories)
    y_proba_f32 = np.full((n, n_cats), 1.0 / n_cats, dtype=np.float32)
    predicted = dataset.with_predictions(y_proba_f32, category_config=category_config)
    assert predicted.y_proba.dtype == np.float64
    assert predicted.y_proba.shape == (n, n_cats)
    smoothed = predicted.smooth_with(lambda column: column.astype(np.float32))
    assert smoothed.y_proba.dtype == np.float64
