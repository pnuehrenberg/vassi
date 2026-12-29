"""Arrays with unaligned elements, such as a field of a packed record array."""

from __future__ import annotations

from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
import pytest

from tests._columns import as_record_field
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoring import compute_balanced_weights
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Floats = npt.NDArray[np.float64]

every_float = pytest.mark.parametrize("dtype", [np.float32, np.float64])


def _probabilities(num_samples: int) -> _Floats:
    proba = np.random.default_rng(0).random((num_samples, 3))
    return proba / proba.sum(axis=1, keepdims=True)


@every_float
def test_probabilities(
    individual: Individual,
    category_config: CategoryConfig,
    dtype: type[np.float32 | np.float64],
) -> None:
    proba = _probabilities(individual.num_samples).astype(dtype)
    predicted = individual.with_predictions(
        as_record_field(proba), category_config=category_config
    )
    np.testing.assert_array_equal(predicted.y_proba, proba)


@every_float
def test_smoothed_probabilities(
    individual: Individual,
    category_config: CategoryConfig,
    dtype: type[np.float32 | np.float64],
) -> None:
    proba = _probabilities(individual.num_samples)
    predicted = individual.with_predictions(proba, category_config=category_config)
    smoothed = predicted.smooth_with(lambda x: as_record_field((x * 0.5).astype(dtype)))
    np.testing.assert_array_equal(smoothed.y_proba, (proba * 0.5).astype(dtype))


@pytest.mark.parametrize("dtype", ["u2", "i2", "u4", "i4", "u8", "i8"])
def test_category_codes(dtype: str) -> None:
    codes = np.array([0, 0, 1, 0, 1, 0], dtype=np.uint8)
    np.testing.assert_array_equal(
        compute_balanced_weights(as_record_field(codes.astype(dtype)), n_categories=2),
        compute_balanced_weights(codes, n_categories=2),
    )


class _Recording:
    """Keeps the features and the weights that ``fit`` receives."""

    fits: ClassVar[list[tuple[_Floats, _Floats | None]]] = []

    def __init__(self, random_state: int | None = None) -> None:
        self.random_state: int | None = random_state
        self.classes_: npt.NDArray[np.int64] = np.arange(3)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return {"random_state": self.random_state}

    def set_params(self, **kwargs: object) -> Self:
        for name, value in kwargs.items():
            setattr(self, name, value)
        return self

    def fit(
        self,
        X: _Floats,
        y: npt.NDArray[np.int64],
        *,
        sample_weight: _Floats | None = None,
    ) -> Self:
        del y
        self.fits.append((X.copy(), sample_weight))
        return self

    def predict_proba(self, X: _Floats) -> _Floats:
        return np.full((X.shape[0], 3), 1.0 / 3.0)


def test_drawn_features_and_their_weights(
    annotated: AnnotatedDataset, category_config: CategoryConfig
) -> None:
    features = np.arange(6.0).reshape(3, 2)
    weights = np.array([1.0, 2.0, 3.0])
    _Recording.fits.clear()
    _ = annotated.k_fold_predict(
        2,
        _Recording(),
        KernelExtractor(Point("actor", 1).flatten().compile(), {"keypoints": "actor"}),
        lambda dataset, extractor, /, *, random_state: (
            as_record_field(features),
            np.arange(3, dtype=np.uint8),
            category_config,
        ),
        balance_sample_weights=lambda labels, /, *, category_config: as_record_field(
            weights
        ),
        random_state=0,
    )
    assert len(_Recording.fits) == 2
    for fitted_features, fitted_weights in _Recording.fits:
        np.testing.assert_array_equal(fitted_features, features)
        assert fitted_weights is not None
        np.testing.assert_array_equal(fitted_weights, weights)


def test_sources_of_an_extractor(quantized_trajectory: QuantizedTrajectoryView) -> None:
    group = Group.from_trajectories(
        {0: quantized_trajectory}, actor_dtype=int, element_type="individual"
    )
    kernel = concatenate([Scalar("light", 2), StaticScalar("box", 2)]).compile()
    light = np.arange(10.0).reshape(5, 2)
    box = np.array([20.0, 30.0])
    extractor = KernelExtractor(
        kernel,
        {},
        additional_sources={"light": as_record_field(light)},
        static_sources={"box": as_record_field(box)},
    )
    features, _ = Sampler(group).sample(1.0, extractor)
    np.testing.assert_array_equal(features, np.c_[light, np.tile(box, (5, 1))])
