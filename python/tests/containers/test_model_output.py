"""The probabilities a model returns for the elements of a container."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast, override

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.base import BaseEstimator

from tests._columns import build_dyad_annotations, make_quantized_with_keypoints
from tests.containers.conftest import CHASE_CONFIG
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.protocols import Classifier, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.postural_features.expressions.temporal import Point

_Features = npt.NDArray[np.float64]

# First and last timestamp per actor. Actors 0 and 1 share none, which leaves
# the first dyad of the dataset without rows.
_SPANS = {0: (0, 9), 1: (12, 20), 2: (0, 20), 3: (0, 20)}


@pytest.fixture
def annotated() -> AnnotatedDataset:
    """One group of dyads in which a sample's features name its actor."""
    dataset = Dataset.from_trajectories(
        {
            0: {
                actor: make_quantized_with_keypoints(
                    [float(t) for t in range(first, last + 1)],
                    [(float(actor), 0.0)] * (last - first + 1),
                )
                for actor, (first, last) in _SPANS.items()
            }
        },
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )
    group_values: list[int | str] = [0] * len(_SPANS)
    labels = build_dyad_annotations(
        [
            (actor, 3 if actor == 2 else 2, first + 2, first + 4, "chase")
            for actor, (first, _) in _SPANS.items()
        ],
        ["background", "chase"],
        group_values=group_values,
    )
    return dataset.with_annotations(labels, category_config=CHASE_CONFIG)


@pytest.fixture
def extractor() -> KernelExtractor:
    return KernelExtractor(
        Point("actor", 1).flatten().compile(), {"keypoints": "actor"}
    )


def _every_sample(
    dataset: AnnotatedDataset,
    extractor: KernelExtractor,
    /,
    *,
    random_state: int | None = None,
) -> tuple[_Features, npt.NDArray[np.uint8], CategoryConfig]:
    batch, _ = Sampler(dataset, random_state=random_state).sample_by_categories(
        {"background": 1.0, "chase": 1.0}, extractor
    )
    return batch


class _SeenActors(BaseEstimator):
    """Predicts category 1 for the samples of actors it was fitted on."""

    def __init__(self, random_state: int | None = None) -> None:
        self.random_state: int | None = random_state
        self.classes_: npt.NDArray[np.int64] = np.arange(0)
        self.actors_: _Features = np.empty(0)

    def fit(self, X: _Features, y: npt.NDArray[np.int64]) -> _SeenActors:
        self.classes_ = np.unique(y)
        self.actors_ = np.unique(X[:, 0])
        return self

    def predict_proba(self, X: _Features) -> _Features:
        seen = np.isin(X[:, 0], self.actors_).astype(np.float64)
        return np.column_stack([1.0 - seen, seen])


def test_every_element_is_predicted_by_the_model_that_held_it_out(
    annotated: AnnotatedDataset, extractor: KernelExtractor
) -> None:
    keys, starts, stops = zip(*annotated.element_ranges(), strict=True)
    assert (keys[0], starts[0], stops[0]) == ((0, (0, 1)), 0, 0)

    # With one fold per actor, every other fold's model has seen the actor.
    predicted = annotated.k_fold_predict(
        len(_SPANS),
        ensure_valid_classifier(_SeenActors()),
        extractor,
        _every_sample,
        balance_sample_weights=False,
        random_state=0,
    )

    assert predicted.num_samples > 0
    assert predicted.y_proba[:, 1].tolist() == [0.0] * predicted.num_samples


class _Shaped(BaseEstimator):
    """Returns ones in the shape `shape_for` gives for an input."""

    def __init__(
        self,
        shape_for: Callable[[_Features], tuple[int, int]],
        random_state: int | None = None,
    ) -> None:
        self.shape_for: Callable[[_Features], tuple[int, int]] = shape_for
        self.random_state: int | None = random_state
        self.classes_: npt.NDArray[np.int64] = np.arange(2)

    def fit(self, X: _Features, y: npt.NDArray[np.int64]) -> _Shaped:
        del X, y
        return self

    def predict_proba(self, X: _Features) -> _Features:
        return np.ones(self.shape_for(X))


def _is_last_actor(X: _Features) -> bool:
    return bool(X[0, 0] == max(_SPANS))


@pytest.mark.parametrize(
    ("shape_for", "message"),
    [
        (lambda X: (1, 2), r"shape \(1, 2\), expected \(10, 2\)"),
        (lambda X: (len(X), 1), r"shape \(10, 1\), expected \(10, 2\)"),
        (
            lambda X: (len(X), 1 if _is_last_actor(X) else 2),
            r"shape \(10, 1\), expected \(10, 2\)",
        ),
        (
            lambda X: (len(X), 3 if _is_last_actor(X) else 2),
            r"shape \(10, 3\), expected \(10, 2\)",
        ),
    ],
    ids=["one row", "one column", "one column later", "three columns later"],
)
@pytest.mark.parametrize("cross_validated", [False, True])
def test_probabilities_of_the_wrong_shape_are_refused(
    annotated: AnnotatedDataset,
    extractor: KernelExtractor,
    shape_for: Callable[[_Features], tuple[int, int]],
    message: str,
    cross_validated: bool,
) -> None:
    model = ensure_valid_classifier(_Shaped(shape_for))

    with pytest.raises(ValueError, match=message):
        if cross_validated:
            _ = annotated.k_fold_predict(
                2,
                model,
                extractor,
                _every_sample,
                balance_sample_weights=False,
                random_state=0,
            )
        else:
            _ = annotated.predict(model, extractor, category_config=CHASE_CONFIG)


class _NotSure(_SeenActors):
    """Has no probability of category 1 for one row of every element."""

    @override
    def predict_proba(self, X: _Features) -> _Features:
        proba = super().predict_proba(X)
        proba[3, 1] = np.nan
        return proba


def test_nan_from_a_classifier_is_refused(
    annotated: AnnotatedDataset, extractor: KernelExtractor
) -> None:
    message = "^the new y_proba contains NaN, first in row 3 for the category 'chase'. "
    fitted = _NotSure().fit(np.zeros((2, 2)), np.arange(2))
    with pytest.raises(ValueError, match=message):
        _ = annotated.predict(
            ensure_valid_classifier(fitted), extractor, category_config=CHASE_CONFIG
        )
    with pytest.raises(ValueError, match=message):
        _ = annotated.k_fold_predict(
            2,
            ensure_valid_classifier(_NotSure()),
            extractor,
            _every_sample,
            balance_sample_weights=False,
            random_state=0,
        )


class _FitReturnsNone(_SeenActors):
    @override
    def fit(self, X: _Features, y: npt.NDArray[np.int64]) -> _SeenActors:
        _ = super().fit(X, y)
        return cast(_SeenActors, cast(object, None))


def test_a_model_has_to_be_an_instance_whose_fit_returns_it(
    annotated: AnnotatedDataset, extractor: KernelExtractor
) -> None:
    n_draws = 0

    def counted(
        dataset: AnnotatedDataset,
        extractor: KernelExtractor,
        /,
        *,
        random_state: int | None = None,
    ) -> tuple[_Features, npt.NDArray[np.uint8], CategoryConfig]:
        nonlocal n_draws
        n_draws += 1
        return _every_sample(dataset, extractor, random_state=random_state)

    def cross_predict(model: object) -> None:
        _ = annotated.k_fold_predict(
            2,
            cast(Classifier, model),
            extractor,
            counted,
            balance_sample_weights=False,
            random_state=0,
        )

    with pytest.raises(TypeError, match=r"the class _SeenActors: .*_SeenActors\(\)"):
        cross_predict(_SeenActors)
    assert n_draws == 0
    message = "^fold 1: fit must return the fitted classifier with `classes_`$"
    with pytest.raises(ValueError, match=message):
        cross_predict(_FitReturnsNone())
    assert n_draws == 1
