"""The probability matrices that every container accepts and refuses."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from tests.containers.conftest import make_categorical_annotations, make_quantized
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.containers.multi_target import MultiTargetDataset
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Floats = npt.NDArray[np.float64]
type _Container = Individual | Dyad | Group | Dataset

CONFIG = CategoryConfig(["approach", "background"], "background")
N_TIMESTAMPS = 6


def _containers() -> dict[str, _Container]:
    times = [float(t) for t in range(N_TIMESTAMPS)]
    trajectory = make_quantized(times, times)
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        1: trajectory,
        2: trajectory,
    }
    return {
        "Individual": Individual(trajectory),
        "Dyad": Dyad(trajectory, trajectory),
        "Group": Group.from_trajectories(
            trajectories, actor_dtype=int, element_type="dyad"
        ),
        "Dataset": Dataset.from_trajectories(
            {1: trajectories}, group_dtype=int, actor_dtype=int, element_type="dyad"
        ),
    }


CONTAINERS = _containers()
every_container = pytest.mark.parametrize("name", CONTAINERS)


def _proba(num_samples: int) -> _Floats:
    approach = np.linspace(0.1, 0.9, num_samples)
    return np.stack([approach, 1.0 - approach], axis=1)


def _targets() -> MultiTargetDataset:
    dataset = CONTAINERS["Dataset"]
    assert isinstance(dataset, Dataset)
    table = make_categorical_annotations([0], [2], ["approach"], CONFIG.categories)
    for column, value in {"group": 1, "actor": 1, "recipient": 2}.items():
        table = table.with_column(column, np.array([value], dtype=np.int64))
    return dataset.with_annotations(
        {"first": table, "second": table},
        category_config={"first": CONFIG, "second": CONFIG},
    )


@every_container
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "arrange",
    [
        np.asfortranarray,
        lambda proba: np.stack([proba[:, 0], proba[:, 1]]).T,
        lambda proba: proba[::-1].copy()[::-1],
        lambda proba: np.repeat(proba, 2, axis=0)[::2],
        lambda proba: proba[:, ::-1].copy()[:, ::-1],
    ],
    ids=["fortran", "transposed", "reversed", "strided", "reversed-columns"],
)
def test_any_memory_order_is_accepted(
    name: str,
    dtype: type[np.float64 | np.float32],
    arrange: Callable[[_Floats], _Floats],
) -> None:
    container = CONTAINERS[name]
    proba = _proba(container.num_samples).astype(dtype)
    predicted = container.with_predictions(
        arrange(proba),  # pyright: ignore[reportArgumentType]
        category_config=CONFIG,
    )
    np.testing.assert_array_equal(predicted.y_proba, proba)


def test_a_matrix_without_rows_is_accepted() -> None:
    dyad = Dyad(make_quantized([0.0, 1.0], [0.0, 0.0]), make_quantized([5.0], [0.0]))
    predicted = dyad.with_predictions(_proba(4)[:0], category_config=CONFIG)
    assert predicted.y_proba.shape == (0, 2)


@every_container
def test_nan_from_a_filter_is_refused(name: str) -> None:
    container = CONTAINERS[name]
    proba = _proba(container.num_samples)
    predicted = container.with_predictions(proba, category_config=CONFIG)
    message = (
        "^the new y_proba contains NaN, first in row 0 for the category 'approach'. "
    )
    with pytest.raises(ValueError, match=message):
        _ = predicted.smooth_with(lambda values: np.full(len(values), np.nan))


@every_container
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    ("value", "written"),
    [(-0.5, "-0.5"), (np.inf, "inf"), (-np.inf, "-inf"), (np.nan, "NaN")],
)
def test_values_that_are_no_probability_are_refused(
    name: str, dtype: type[np.float64 | np.float32], value: float, written: str
) -> None:
    container = CONTAINERS[name]
    proba = _proba(container.num_samples).astype(dtype)
    predicted = container.with_predictions(proba, category_config=CONFIG)
    proba[3, 1] = proba[5, 0] = value
    message = (
        f"^y_proba contains {written}, first in row 3 for the category 'background'\\."
        " Pass finite values that are at least 0$"
    )
    for receiver in (container, predicted):
        with pytest.raises(ValueError, match=message):
            _ = receiver.with_predictions(proba, category_config=CONFIG)


@every_container
def test_a_filter_can_give_values_below_zero(name: str) -> None:
    container = CONTAINERS[name]
    proba = _proba(container.num_samples)
    predicted = container.with_predictions(proba, category_config=CONFIG)
    shifted = predicted.smooth_with(lambda values: values - 0.5)
    np.testing.assert_array_equal(shifted.y_proba, proba - 0.5)
    _ = shifted.smooth(3, "mean").discretize()


@every_container
def test_zeros_of_either_sign_are_accepted(name: str) -> None:
    container = CONTAINERS[name]
    proba = np.tile([0.0, -0.0], (container.num_samples, 1))
    predicted = container.with_predictions(proba, category_config=CONFIG)
    np.testing.assert_array_equal(predicted.y_proba, proba)


@pytest.mark.parametrize(
    ("value", "message"),
    [(np.nan, "NaN, first in row 1"), (-0.25, "-0.25, first in row 1")],
)
def test_a_refused_value_names_the_target(value: float, message: str) -> None:
    targets = _targets()
    proba = _proba(targets.num_samples)
    broken = proba.copy()
    broken[1, 0] = value
    with pytest.raises(
        ValueError, match=f'target "second": y_proba contains {message}'
    ):
        _ = targets.with_predictions(
            {"first": proba, "second": broken},
            category_config={"first": CONFIG, "second": CONFIG},
        )


@every_container
def test_values_above_one_are_ordered(name: str) -> None:
    container = CONTAINERS[name]
    proba = np.tile([3.0, 2.0], (container.num_samples, 1))
    predicted = container.with_predictions(proba, category_config=CONFIG).discretize()
    assert predicted.y_pred is not None
    assert not predicted.y_pred.any()


@every_container
def test_a_matrix_of_another_shape_is_refused_with_both_shapes(name: str) -> None:
    container = CONTAINERS[name]
    rows = container.num_samples
    meaning = "one row per timestamp and one column per category of category_config"
    for shape in [(rows, 3), (rows - 1, 2)]:
        message = (
            rf"^y_proba has shape \({shape[0]}, {shape[1]}\), "
            rf"expected \({rows}, 2\): {meaning}$"
        )
        with pytest.raises(ValueError, match=message):
            _ = container.with_predictions(np.zeros(shape), category_config=CONFIG)
    message = rf"^y_proba has shape \({rows},\), expected {meaning}$"
    with pytest.raises(ValueError, match=message):
        _ = container.with_predictions(
            np.zeros(rows),  # pyright: ignore[reportArgumentType]
            category_config=CONFIG,
        )
