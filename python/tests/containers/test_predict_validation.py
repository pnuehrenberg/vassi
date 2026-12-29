"""`predict` refuses features it cannot read, whatever holds the trajectories."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from tests.containers.conftest import (
    make_categorical_annotations,
    make_quantized_with_keypoints_and_identity,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.containers.protocols import Classifier
from vassi.containers.sampling import KernelExtractor
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.trajectory.trajectory import QuantizedTrajectoryView

N_TIMESTAMPS = 8
CONFIG = CategoryConfig(["bg", "a"], "bg")
MODEL = cast(
    Classifier, cast(object, DummyClassifier().fit(np.zeros((2, 1)), np.arange(2)))
)
type _Container = Individual | Dyad | Group | Dataset


def _containers() -> dict[str, _Container]:
    trajectory = make_quantized_with_keypoints_and_identity(
        [float(t) for t in range(N_TIMESTAMPS)],
        [(float(t), 0.0) for t in range(N_TIMESTAMPS)],
        [1] * N_TIMESTAMPS,
    )
    trajectories: dict[int | str, QuantizedTrajectoryView] = {
        1: trajectory,
        2: trajectory,
    }
    containers: dict[str, _Container] = {
        "Individual": Individual(trajectory),
        "Dyad": Dyad(trajectory, trajectory),
    }
    for element_type in ("individual", "dyad"):
        containers[f"Group[{element_type}]"] = Group.from_trajectories(
            trajectories, actor_dtype=int, element_type=element_type
        )
        containers[f"Dataset[{element_type}]"] = Dataset.from_trajectories(
            {1: trajectories},
            group_dtype=int,
            actor_dtype=int,
            element_type=element_type,
        )
    table = make_categorical_annotations([0], [3], ["a"], CONFIG.categories)
    of_actor = table.with_column("actor", np.array([1]))
    tables = {
        "Individual": table,
        "Dyad": table,
        "Group[individual]": of_actor,
        "Group[dyad]": of_actor.with_column("recipient", np.array([2])),
    }
    for name, observations in tables.items():
        containers[f"Annotated{name}"] = containers[name].with_annotations(
            observations, category_config=CONFIG
        )
    return containers


CONTAINERS = _containers()
every_container = pytest.mark.parametrize("name", CONTAINERS)


def _additional(n_timestamps: int) -> KernelExtractor:
    return KernelExtractor(
        Scalar("speed", 1).compile(),
        {},
        additional_sources={"speed": np.zeros((n_timestamps, 1))},
    )


@every_container
@pytest.mark.parametrize(
    ("extractor", "error", "message"),
    [
        (
            KernelExtractor(Point("pose", 1).flatten().compile(), {"zz": "pose"}),
            KeyError,
            "zz",
        ),
        (
            KernelExtractor(Point("pose", 1).flatten().compile(), {"identity": "pose"}),
            TypeError,
            "column 'identity' has dtype int64, expected float64",
        ),
        (_additional(3), ValueError, "spans 3 timestamp"),
        (_additional(30), ValueError, "spans 30 timestamp"),
    ],
    ids=["missing", "integer", "short", "long"],
)
def test_predict_refuses_a_source_it_cannot_read(
    name: str, extractor: KernelExtractor, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _ = CONTAINERS[name].predict(MODEL, extractor, category_config=CONFIG)


@every_container
def test_predict_refuses_a_column_of_another_shape(name: str) -> None:
    three_points = KernelExtractor(
        Point("pose", 3).flatten().compile(), {"keypoints": "pose"}
    )
    with pytest.raises(ValueError, match="keypoints"):
        _ = CONTAINERS[name].predict(MODEL, three_points, category_config=CONFIG)


@pytest.mark.parametrize("name", ["Dyad", "Group[dyad]", "Dataset[dyad]"])
def test_predict_refuses_a_missing_column_of_the_recipient(name: str) -> None:
    extractor = KernelExtractor(
        Point("actor", 1).to(Point("recipient", 1), cross=False).flatten().compile(),
        {"keypoints": "actor"},
        recipient_sources={"zz": "recipient"},
    )
    with pytest.raises(KeyError, match="zz"):
        _ = CONTAINERS[name].predict(MODEL, extractor, category_config=CONFIG)


@every_container
def test_an_array_with_one_row_per_timestamp_is_read(name: str) -> None:
    container = CONTAINERS[name]
    predicted = container.predict(
        MODEL, _additional(N_TIMESTAMPS), category_config=CONFIG
    )
    assert predicted.y_proba.shape == (container.num_samples, 2)


@every_container
def test_predict_names_the_call_for_several_targets(name: str) -> None:
    call = (
        'dataset.with_annotations({}, category_config=configs, gaps="unlabeled")'
        ".predict(model, extractor, category_config=configs)"
    )
    configs = {"chase": CONFIG}
    predict = cast(Callable[..., object], CONTAINERS[name].predict)
    with pytest.raises(TypeError, match=f"^category_config .*{re.escape(call)}$"):
        _ = predict(MODEL, _additional(N_TIMESTAMPS), category_config=configs)


class _Returning:
    """A classifier whose ``predict_proba`` returns zeros of one shape per row."""

    def __init__(self, columns: tuple[int, ...], *, fitted: bool = True) -> None:
        self.columns: tuple[int, ...] = columns
        if fitted:
            self.classes_: list[int] = [0, 1]

    def fit(self, _x: object, _y: object, _sample_weight: object = None) -> _Returning:
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.zeros((len(x), *self.columns))

    def get_params(self, *, _deep: bool = True) -> dict[str, object]:
        return {"columns": self.columns}


def _predict(name: str, model: _Returning) -> object:
    extractor = KernelExtractor(
        Point("pose", 1).flatten().compile(), {"keypoints": "pose"}
    )
    return CONTAINERS[name].predict(
        cast(Classifier, cast(object, model)), extractor, category_config=CONFIG
    )


@every_container
def test_predict_names_the_shapes_of_a_wrong_matrix(name: str) -> None:
    meaning = "one row per timestamp and one column per category of category_config"
    shown = rf"^the result of predict_proba has shape \({N_TIMESTAMPS}, 3\), "
    message = rf"{shown}expected \({N_TIMESTAMPS}, 2\): {meaning}$"
    with pytest.raises(ValueError, match=message):
        _ = _predict(name, _Returning((3,)))
    shown = rf"^the result of predict_proba has shape \({N_TIMESTAMPS},\), "
    with pytest.raises(ValueError, match=f"{shown}expected {meaning}$"):
        _ = _predict(name, _Returning(()))


@every_container
def test_predict_says_that_a_model_is_not_fitted(name: str) -> None:
    message = (
        "^model is not fitted: it has no attribute classes_, which fit sets. Call "
        "fit first$"
    )
    with pytest.raises(ValueError, match=message):
        _ = _predict(name, _Returning((2,), fitted=False))
