"""``fit`` trains a model on a whole dataset as ``k_fold_predict`` does in a fold."""

from __future__ import annotations

import re
import typing
from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from tests.containers.training_flies import (
    ACTORS,
    CONFIGS,
    EXTRACTOR,
    Case,
    Flies,
    draw_half,
    every_case,
    recording_classifier,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.containers.protocols import SamplingFn
from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoring import compute_balanced_weights
from vassi.postural_features.expressions.temporal import Point

type _Array = npt.NDArray[np.float64]
type _Draw = Callable[..., object]
type _Predicted = AnnotatedPredictedDataset | PredictedMultiTargetDataset

CHASERS = ACTORS[:5]


def _fit[M](
    dataset: Flies,
    model: M,
    draw: _Draw = draw_half,
    *,
    extractor: KernelExtractor = EXTRACTOR,
    weights: object = True,
    seed: int | np.random.Generator | None = 0,
) -> tuple[M, object]:
    fit = cast("Callable[..., tuple[M, object]]", dataset.fit)
    return fit(
        model, extractor, draw, balance_sample_weights=weights, random_state=seed
    )


def _probabilities(dataset: Flies, model: object, config: object) -> _Array:
    """The probabilities of all targets, one after the other."""
    predict = cast("Callable[..., _Predicted]", dataset.predict)
    predicted = predict(model, EXTRACTOR, category_config=config)
    if isinstance(predicted, AnnotatedPredictedDataset):
        return predicted.y_proba
    names = predicted.category_configs
    return np.hstack([predicted.target(name).y_proba for name in names])


def _twice_the_code(
    labels: npt.NDArray[np.uint8], /, *, category_config: CategoryConfig
) -> _Array:
    del category_config
    return 2.0 * labels.astype(np.float64) + 1.0


@every_case
@pytest.mark.parametrize("weights", [True, False, _twice_the_code])
def test_a_model_is_trained_on_the_same_rows_and_weights_as_in_a_fold(
    case: Case, weights: object
) -> None:
    dataset = case.dataset(CHASERS)

    def draw(
        train: Flies, extractor: KernelExtractor, /, *, random_state: int | None
    ) -> object:
        """Draws the same rows for every seed."""
        del random_state
        return draw_half(train, extractor, random_state=0)

    k_fold_predict = cast("Callable[..., object]", dataset.k_fold_predict)
    model, in_folds = recording_classifier()
    _ = k_fold_predict(
        2, model, EXTRACTOR, draw, balance_sample_weights=weights, random_state=0
    )
    model, fits = recording_classifier()
    for train, _ in dataset.k_fold(2, random_state=0):
        _ = _fit(train, model, draw, weights=weights)

    for (_, *received), (_, *in_fold) in zip(fits, in_folds, strict=True):
        assert (received[-1] is None) == (weights is False)
        for got, expected in zip(received, in_fold, strict=True):
            np.testing.assert_array_equal(got, expected)


@every_case
def test_the_draw_and_the_model_get_seeds_from_the_random_state(case: Case) -> None:
    dataset = case.dataset(CHASERS)

    def seeds(random_state: int | np.random.Generator | None) -> list[int | None]:
        drawn_with: list[int | None] = []

        def draw(
            train: Flies, extractor: KernelExtractor, /, *, random_state: int | None
        ) -> object:
            drawn_with.append(random_state)
            return draw_half(train, extractor, random_state=random_state)

        model, fits = recording_classifier()
        _ = _fit(dataset, model, draw, seed=random_state)
        return [*drawn_with, *(fit.random_state for fit in fits)]

    from_integer = seeds(7)
    from_generator = seeds(np.random.default_rng(7))
    assert from_integer == seeds(7)
    assert from_generator == seeds(np.random.default_rng(7))
    every_seed = [*from_integer, *from_generator, *seeds(8), *seeds(None)]
    assert len(set(every_seed)) == len(every_seed) == 8
    for seed in every_seed:
        assert type(seed) is int
        assert 0 <= seed < 2**32


@every_case
def test_a_trained_model_predicts_other_actors(case: Case) -> None:
    train, test = case.dataset(CHASERS).split(0.5, random_state=0)
    forest = RandomForestClassifier(n_estimators=5, random_state=3)
    # A forest takes one weight per row, which several targets do not have.
    weights = not case.several
    model, config = _fit(train, forest, weights=weights)
    assert type(model) is RandomForestClassifier
    assert forest.get_params()["random_state"] == 3
    assert not hasattr(forest, "classes_")
    probabilities = _probabilities(test, model, config)

    again, _ = _fit(train, forest, weights=weights)
    np.testing.assert_array_equal(_probabilities(test, again, config), probabilities)

    recording, fits = recording_classifier()
    _ = _fit(train, recording, weights=weights)
    [(seed, X, y, sample_weight)] = fits
    assert (sample_weight is None) == case.several
    if sample_weight is not None:
        expected = compute_balanced_weights(y.astype(np.uint8), n_categories=2)
        np.testing.assert_array_equal(sample_weight, expected)
    by_hand = RandomForestClassifier(n_estimators=5, random_state=seed)
    by_hand = by_hand.fit(X, y, sample_weight=sample_weight)
    np.testing.assert_array_equal(_probabilities(test, by_hand, config), probabilities)


@every_case
def test_a_dataset_with_predictions_trains_the_same_model(case: Case) -> None:
    dataset = case.dataset(CHASERS)
    model, fits = recording_classifier()
    fitted, config = _fit(dataset, model)
    predict = cast("Callable[..., _Predicted]", dataset.predict)
    _ = _fit(predict(fitted, EXTRACTOR, category_config=config), model)
    first, second = fits
    for got, expected in zip(first, second, strict=True):
        np.testing.assert_array_equal(got, expected)


@every_case
def test_the_configuration_is_that_of_the_drawn_rows(case: Case) -> None:
    def draw(
        train: Flies, extractor: KernelExtractor, /, *, random_state: int | None
    ) -> object:
        return draw_half(train, extractor, random_state=random_state, undrawn=["chase"])

    model, _ = recording_classifier()
    _, config = _fit(case.dataset(CHASERS), model, draw)
    without_chase = CategoryConfig(["none"], "none")
    expected = {"walk": CONFIGS["walk"], "chase": without_chase}
    assert config == (expected if case.several else without_chase)


@every_case
def test_an_error_does_not_name_a_fold(case: Case) -> None:
    without_chase = case.dataset([ACTORS[0]]).with_selection([ACTORS[0]], discard=True)
    target = 'target "chase": ' if case.several else ""
    message = (
        f"{target}sampling_fn did not draw samples of 'chase'. Every draw needs samples"
        " of all categories in the category_config that it returns. If the training"
        " data lack samples of a category, return labels and a category_config without"
        " it. In a cross-validation, do this in every fold"
    )
    model, fits = recording_classifier()
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _ = _fit(without_chase, model)
    assert fits == []

    def fails(*_: object, random_state: int | None) -> object:
        raise KeyError("no such file", random_state)

    with pytest.raises(KeyError, match="no such file") as raised:
        _ = _fit(without_chase, model, fails)
    assert not hasattr(raised.value, "__notes__")

    def one_too_few(labels: _Array, /, *, category_config: CategoryConfig) -> _Array:
        del category_config
        return np.ones(len(labels) - 1)

    first = 'target "walk": ' if case.several else ""
    with pytest.raises(ValueError, match=f"^{first}balance_sample_weights returned"):
        _ = _fit(case.dataset(CHASERS), model, weights=one_too_few)


@every_case
def test_every_drawn_row_needs_a_label(case: Case) -> None:
    def one_label_too_few(
        train: Flies, extractor: KernelExtractor, /, *, random_state: int | None
    ) -> object:
        drawn = draw_half(train, extractor, random_state=random_state)
        features, labels, config = cast("tuple[_Array, _Array, object]", drawn)
        return features, labels[:-1], config

    model, fits = recording_classifier()
    with pytest.raises(ValueError, match="one (label per row|row per sample)"):
        _ = _fit(case.dataset(CHASERS), model, one_label_too_few)
    assert fits == []


@every_case
def test_arguments_are_checked_before_the_draw(case: Case) -> None:
    dataset = case.dataset(CHASERS)

    def never(*args: object, **kwargs: object) -> object:
        raise AssertionError("drew rows", args, kwargs)

    model, _ = recording_classifier()
    with pytest.raises(TypeError, match="random_state"):
        _ = _fit(dataset, KNeighborsClassifier(), never)
    with pytest.raises(TypeError, match=r"the class Recording: .*Recording\(\)"):
        _ = _fit(dataset, type(model), never)
    with pytest.raises(TypeError, match="balance_sample_weights must be"):
        _ = _fit(dataset, model, never, weights="balanced")
    kernel = Point("actor", 1).flatten().compile()
    with pytest.raises(KeyError, match="nose"):
        extractor = KernelExtractor(kernel, {"nose": "actor"})
        _ = _fit(dataset, model, never, extractor=extractor)
    if case.several:
        with pytest.raises(ValueError, match="balance_sample_weights=False"):
            _ = _fit(dataset, RandomForestClassifier(), never)


def test_the_type_of_the_model_stays(
    annotated: AnnotatedDataset,
    keypoint_extractor_and_sampling_fn: tuple[
        KernelExtractor, SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]
    ],
) -> None:
    extractor, sampling_fn = keypoint_extractor_and_sampling_fn
    model, config = annotated.fit(
        RandomForestClassifier(n_estimators=5), extractor, sampling_fn
    )
    _ = typing.assert_type(model, RandomForestClassifier)
    _ = typing.assert_type(config, CategoryConfig)
    predicted = annotated.predict(model, extractor, category_config=config)
    assert predicted.prediction_category_config == config
