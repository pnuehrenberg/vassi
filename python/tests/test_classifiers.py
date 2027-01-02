"""Tests for vassi.optimization.classifiers."""

from __future__ import annotations

import json
import pickle
import sys
from collections.abc import Callable
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest
import xgboost
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from vassi.containers.protocols import Classifier, ensure_valid_classifier
from vassi.optimization.classifiers import (
    OneClassifierPerTarget,
    SharedTreesClassifier,
)

type Model = OneClassifierPerTarget | SharedTreesClassifier
type Features = npt.NDArray[np.float64]
type Labels = npt.NDArray[np.float32]
type Weights = npt.NDArray[np.float64]


def _forest() -> Classifier:
    return ensure_valid_classifier(
        RandomForestClassifier(n_estimators=8, max_depth=4, n_jobs=1)
    )


def _boosted() -> Classifier:
    return ensure_valid_classifier(
        XGBClassifier(n_estimators=8, max_depth=3, subsample=0.7, n_jobs=1)
    )


def _per_target() -> OneClassifierPerTarget:
    return OneClassifierPerTarget(_forest(), random_state=7)


def _shared_trees() -> SharedTreesClassifier:
    return SharedTreesClassifier(
        n_estimators=8, max_depth=3, subsample=0.7, n_jobs=1, random_state=7
    )


def _clone[T: Model](model: T) -> T:
    # The stubs of scikit-learn accept only its own estimators.
    return cast(T, clone(cast(BaseEstimator, cast(object, model))))


def _learned(
    model: Model, X: Features, y: Labels, weights: Weights | None = None
) -> list[Features]:
    """Probabilities for the rows of `_inputs` after fitting the given ones."""
    return model.fit(X, y, sample_weight=weights).predict_proba(_inputs()[0])


both_classifiers = pytest.mark.parametrize("build", [_per_target, _shared_trees])


def _inputs() -> tuple[Features, Labels, Weights]:
    """240 rows and three yes-or-no targets, partly unlabeled or with weight 0."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((240, 5))
    y = (X[:, :3] + 0.5 * rng.standard_normal((240, 3)) > 0).astype(np.float32)
    weights = rng.uniform(0.2, 2.0, y.shape)
    y[rng.random(y.shape) < 0.3] = np.nan
    weights[rng.random(y.shape) < 0.1] = 0.0
    return X, y, weights


def _assert_same(actual: list[Features], expected: list[Features]) -> None:
    assert len(actual) == len(expected) > 0
    for one, other in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("seed", [0, 11])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("inner", [_forest, _boosted])
def test_per_target_equals_separately_fitted_models(
    inner: Callable[[], Classifier], weighted: bool, seed: int
) -> None:
    X, y, weights = _inputs()
    # A third category, which only this classifier accepts.
    y[(y[:, 1] == 1) & (X[:, 3] > 0), 1] = 2
    model = OneClassifierPerTarget(inner(), random_state=seed)
    actual = _learned(model, X, y, weights if weighted else None)

    expected: list[Features] = []
    for target in range(3):
        rows = ~np.isnan(y[:, target])
        if weighted:
            rows &= weights[:, target] > 0
        single = inner().set_params(random_state=seed)
        single = single.fit(
            X[rows],
            y[rows, target].astype(np.int64),
            sample_weight=weights[rows, target] if weighted else None,
        )
        expected.append(single.predict_proba(X).astype(np.float64))
    _assert_same(actual, expected)
    assert [block.shape for block in expected] == [(240, 2), (240, 3), (240, 2)]


def test_per_target_without_a_seed_keeps_the_seed_of_the_classifier() -> None:
    X, y, _ = _inputs()
    seeded = OneClassifierPerTarget(_forest().set_params(random_state=3))
    other = OneClassifierPerTarget(_forest(), random_state=3)
    _assert_same(_learned(seeded, X, y), _learned(other, X, y))


def test_per_target_leaves_the_given_classifier_alone() -> None:
    X, y, _ = _inputs()
    inner = _forest()
    _ = OneClassifierPerTarget(inner, random_state=3).fit(X, y)
    assert inner.get_params()["random_state"] is None
    assert not hasattr(inner, "classes_")


# Probabilities of yes for the first six rows of `_inputs`, from a standalone
# XGBoost script with the same objective: 300 shared trees of depth 6, learning
# rate 0.3, both sampling fractions 0.8, seed 7, trained on the 229 rows that have
# a positive weight for some target.
_REFERENCE = np.array(
    [
        [0.5948015, 0.96242255, 0.92823786],
        [0.9677124, 0.99745756, 0.99367464],
        [0.4344997, 0.9784849, 0.02115987],
        [0.00722495, 0.03219361, 0.17002207],
        [0.02239428, 0.9815524, 0.00182592],
        [0.91916925, 0.0015748, 0.01051662],
    ]
)


@pytest.mark.skipif(
    sys.platform != "linux", reason="XGBoost draws other rows with the same seed"
)
def test_shared_trees_equal_the_reference() -> None:
    X, y, weights = _inputs()
    model = SharedTreesClassifier(
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=1,
        random_state=7,
    ).fit(X, y, sample_weight=weights)
    blocks = model.predict_proba(X[:6])
    yes = np.column_stack([block[:, 1] for block in blocks])
    np.testing.assert_allclose(yes, _REFERENCE, rtol=1e-5)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_estimators", 4),
        ("max_depth", 1),
        ("learning_rate", 0.1),
        ("subsample", 1.0),
        ("colsample_bytree", 0.4),
    ],
)
def test_shared_trees_parameters_take_effect(name: str, value: float) -> None:
    X, y, weights = _inputs()
    expected = _learned(_shared_trees(), X, y, weights)
    changed = _learned(_shared_trees().set_params(**{name: value}), X, y, weights)
    assert not np.array_equal(changed[0], expected[0])


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_shared_trees_use_the_given_threads(n_jobs: int) -> None:
    X, y, _ = _inputs()
    model = _shared_trees().set_params(n_jobs=n_jobs).fit(X, y)
    config = model._booster.save_config()  # pyright: ignore[reportPrivateUsage]
    assert json.loads(config)["learner"]["generic_param"]["nthread"] == str(n_jobs)


@pytest.mark.parametrize(
    "build",
    [_per_target, lambda: OneClassifierPerTarget(_boosted()), _shared_trees],
    ids=["forest", "boosted", "shared_trees"],
)
@pytest.mark.parametrize("n_features", [4, 6])
def test_another_number_of_features_raises(
    build: Callable[[], Model], n_features: int
) -> None:
    X, y, _ = _inputs()
    model = build().fit(X, y)
    with pytest.raises(ValueError, match=str(n_features)):
        _ = model.predict_proba(np.zeros((3, n_features)))


@both_classifiers
def test_probabilities_and_classes(build: Callable[[], Model]) -> None:
    X, y, weights = _inputs()
    model = build()
    assert model.supports_unlabeled
    assert not hasattr(model, "classes_")
    assert model.fit(X, y, sample_weight=weights) is model
    assert [codes.tolist() for codes in model.classes_] == [[0, 1]] * 3
    for block in model.predict_proba(X[:10]):
        assert block.shape == (10, 2)
        assert block.dtype == np.float64
        np.testing.assert_allclose(block.sum(axis=1), 1.0)


@both_classifiers
def test_missing_weights_equal_weights_of_one(build: Callable[[], Model]) -> None:
    X, y, _ = _inputs()
    ones = _learned(build(), X, y, np.ones(y.shape))
    _assert_same(_learned(build(), X, y), ones)


@both_classifiers
def test_labels_as_unsigned_integers_equal_labels_as_floats(
    build: Callable[[], Model],
) -> None:
    X, y, weights = _inputs()
    codes = np.nan_to_num(y).astype(np.uint8)
    expected = _learned(build(), X, codes.astype(np.float32), weights)
    actual = build().fit(X, codes, sample_weight=weights).predict_proba(X)
    _assert_same(actual, expected)


@both_classifiers
def test_weights_of_unlabeled_cells_have_no_influence(
    build: Callable[[], Model],
) -> None:
    X, y, weights = _inputs()
    expected = _learned(build(), X, y, weights)
    for value in (0.0, 100.0, -1.0, np.inf, np.nan):
        changed = np.where(np.isnan(y), value, weights)
        _assert_same(_learned(build(), X, y, changed), expected)


@both_classifiers
def test_labeled_cells_of_weight_zero_have_no_influence(
    build: Callable[[], Model],
) -> None:
    X, y, weights = _inputs()
    expected = _learned(build(), X, y, weights)
    unlabeled = np.where(weights == 0, np.nan, y).astype(np.float32)
    flipped = np.where(weights == 0, 1 - y, y).astype(np.float32)
    assert not np.array_equal(flipped, y, equal_nan=True)
    for labels in (unlabeled, flipped):
        _assert_same(_learned(build(), X, labels, weights), expected)


@both_classifiers
def test_rows_without_a_used_label_have_no_influence(
    build: Callable[[], Model],
) -> None:
    X, y, weights = _inputs()
    expected = _learned(build(), X, y, weights)
    used = np.where(np.isnan(y), 0, weights).any(axis=1)
    assert not used.all()
    _assert_same(_learned(build(), X[used], y[used], weights[used]), expected)


@pytest.mark.parametrize("order", ["C", "F"])
def test_shared_trees_copy_no_features_if_every_row_is_used(
    monkeypatch: pytest.MonkeyPatch, order: Literal["C", "F"]
) -> None:
    features, labels, weights = _inputs()
    given = np.array(features, order=order)
    labels, weights = np.nan_to_num(labels), np.maximum(weights, 0.5)
    expected = _learned(_shared_trees(), features, labels, weights)
    passed: list[Features] = []
    build_matrix = cast(Callable[..., xgboost.DMatrix], xgboost.DMatrix)

    def recorded(data: Features, **settings: object) -> xgboost.DMatrix:
        passed.append(data)
        return build_matrix(data, **settings)

    monkeypatch.setattr(xgboost, "DMatrix", recorded)
    _assert_same(_learned(_shared_trees(), given, labels, weights), expected)
    assert passed[0] is given


@both_classifiers
def test_one_target(build: Callable[[], Model]) -> None:
    X, y, weights = _inputs()
    model = build().fit(X, y[:, :1], sample_weight=weights[:, :1])
    (block,) = model.predict_proba(X)
    assert block.shape == (240, 2)
    labeled = ~np.isnan(y[:, 0])
    assert np.mean((block[labeled, 1] > 0.5) == y[labeled, 0]) > 0.7


@both_classifiers
def test_refit_forgets_the_first_fit(build: Callable[[], Model]) -> None:
    X, y, weights = _inputs()
    model = build().fit(X[:, :4], y, sample_weight=weights)
    refitted = _learned(model, X, y[:, :2], weights[:, :2])
    assert len(model.classes_) == 2
    _assert_same(refitted, _learned(build(), X, y[:, :2], weights[:, :2]))


@both_classifiers
def test_clone_is_unfitted_and_equal(build: Callable[[], Model]) -> None:
    X, y, weights = _inputs()
    model = build().fit(X, y, sample_weight=weights)
    copy = _clone(model)
    assert not hasattr(copy, "classes_")
    _assert_same(_learned(copy, X, y, weights), model.predict_proba(X))


@both_classifiers
def test_pickle_keeps_the_fit(build: Callable[[], Model]) -> None:
    X, y, weights = _inputs()
    model = build().fit(X, y, sample_weight=weights)
    loaded: object = pickle.loads(pickle.dumps(model))
    assert isinstance(loaded, type(model))
    _assert_same(loaded.predict_proba(X), model.predict_proba(X))


@both_classifiers
def test_reseeding_as_cross_validation_does(build: Callable[[], Model]) -> None:
    X, y, weights = _inputs()
    model = build()
    unchanged = model.get_params()

    def reseeded(seed: int) -> list[Features]:
        copy = _clone(model)
        _ = copy.set_params(**{**model.get_params(), "random_state": seed})
        assert copy.get_params()["random_state"] == seed
        return _learned(copy, X, y, weights)

    largest_seed = 2**32 - 1
    first = reseeded(largest_seed)
    _assert_same(reseeded(largest_seed), first)
    assert not np.array_equal(reseeded(1)[0], first[0])
    assert model.get_params() == unchanged


@both_classifiers
def test_satisfies_the_checks_of_a_classifier(build: Callable[[], Model]) -> None:
    model = build()
    assert ensure_valid_classifier(model) is model


def test_parameters_of_the_inner_classifier() -> None:
    model = _per_target()
    assert set(model.get_params(deep=False)) == {"classifier", "random_state"}
    assert model.get_params()["classifier__max_depth"] == 4
    assert model.set_params(classifier__max_depth=2, classifier__n_jobs=2) is model
    assert model.get_params()["classifier__max_depth"] == 2
    assert model.get_params()["classifier__n_jobs"] == 2


def test_inner_parameters_apply_to_a_classifier_set_in_the_same_call() -> None:
    model = _per_target()
    replacement = _boosted()
    _ = model.set_params(classifier__max_depth=2, classifier=replacement)
    assert model.classifier is replacement
    assert replacement.get_params()["max_depth"] == 2


@both_classifiers
@pytest.mark.parametrize("name", ["depth", "random_state__depth"])
def test_unknown_parameter_raises(build: Callable[[], Model], name: str) -> None:
    model = build()
    with pytest.raises(ValueError, match=name):
        _ = model.set_params(**{"random_state": 99, name: 1})
    assert model.random_state == 7


@both_classifiers
@pytest.mark.parametrize(
    ("features", "labels", "weights", "message"),
    [
        ((240,), (240, 3), None, "X"),
        ((240, 5), (240,), None, "y"),
        ((240, 5), (240, 0), None, "y"),
        (
            (240, 5),
            (239, 3),
            None,
            (
                "^X and y must have the same number of rows, one per sample, got 240"
                " and 239$"
            ),
        ),
        ((240, 5), (240, 3), (240,), "sample_weight"),
        ((240, 5), (240, 3), (240, 2), "sample_weight"),
    ],
)
def test_wrong_shapes_raise(
    build: Callable[[], Model],
    features: tuple[int, ...],
    labels: tuple[int, ...],
    weights: tuple[int, ...] | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = build().fit(
            np.zeros(features),
            np.zeros(labels, dtype=np.float32),
            sample_weight=None if weights is None else np.ones(weights),
        )


@both_classifiers
@pytest.mark.parametrize("label", [0.5, -1.0, np.inf])
def test_labels_that_are_no_codes_raise(
    build: Callable[[], Model], label: float
) -> None:
    X, y, _ = _inputs()
    y[4, 1] = label
    with pytest.raises(ValueError, match="target 1.*whole number"):
        _ = build().fit(X, y)


@both_classifiers
@pytest.mark.parametrize("weight", [-1.0, np.inf, np.nan])
def test_invalid_weights_raise(build: Callable[[], Model], weight: float) -> None:
    X, y, weights = _inputs()
    y[4, 1] = 1
    weights[4, 1] = weight
    message = (
        f"^target 1 has the weight {weight} for a labeled sample\\. A weight must be"
        " finite and not negative$"
    )
    with pytest.raises(ValueError, match=message):
        _ = build().fit(X, y, sample_weight=weights)


@both_classifiers
def test_target_without_a_label_raises(build: Callable[[], Model]) -> None:
    X, y, _ = _inputs()
    y[:, 2] = np.nan
    message = "^target 2 does not have a labeled sample with a positive weight$"
    with pytest.raises(ValueError, match=message):
        _ = build().fit(X, y)


def _without_samples(category: int) -> str:
    return (
        f"^target 1 does not have a labeled sample of category {category} with a"
        " positive weight$"
    )


@both_classifiers
@pytest.mark.parametrize("category", [0, 1])
def test_missing_category_raises(build: Callable[[], Model], category: int) -> None:
    X, y, _ = _inputs()
    y[y[:, 1] == category, 1] = np.nan
    with pytest.raises(ValueError, match=_without_samples(category)):
        _ = build().fit(X, y)


def test_skipped_category_raises() -> None:
    X, y, _ = _inputs()
    y[y[:, 1] == 1, 1] = 2
    with pytest.raises(ValueError, match=_without_samples(1)):
        _ = _per_target().fit(X, y)


@both_classifiers
@pytest.mark.parametrize("category", [0, 1])
def test_category_without_a_positive_weight_raises(
    build: Callable[[], Model], category: int
) -> None:
    X, y, weights = _inputs()
    weights[y[:, 1] == category, 1] = 0
    with pytest.raises(ValueError, match=_without_samples(category)):
        _ = build().fit(X, y, sample_weight=weights)


@both_classifiers
def test_highest_category_with_weight_zero_only_raises(
    build: Callable[[], Model],
) -> None:
    X, y, weights = _inputs()
    y[:20, 1] = 2
    weights[:20, 1] = 0
    with pytest.raises(ValueError, match=_without_samples(2)):
        _ = build().fit(X, y, sample_weight=weights)


def test_shared_trees_refuse_a_third_category() -> None:
    X, y, _ = _inputs()
    y[:20, 1] = 2
    with pytest.raises(ValueError, match="target 1 .*OneClassifierPerTarget"):
        _ = _shared_trees().fit(X, y)


def test_inner_classifier_without_random_state_raises() -> None:
    X, y, _ = _inputs()
    pipeline = make_pipeline(RandomForestClassifier())
    model = OneClassifierPerTarget(pipeline)
    with pytest.raises(ValueError, match="Pipeline.*random_state"):
        _ = model.fit(X, y)


@both_classifiers
def test_probabilities_before_a_fit_raise(build: Callable[[], Model]) -> None:
    X, _, _ = _inputs()
    with pytest.raises(RuntimeError, match="fit"):
        _ = build().predict_proba(X)


def test_per_target_without_sklearn_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y, _ = _inputs()
    model = _per_target()
    monkeypatch.setitem(sys.modules, "sklearn", None)
    with pytest.raises(RuntimeError, match="scikit-learn, which is not installed"):
        _ = model.fit(X, y)


def test_shared_trees_without_xgboost_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y, _ = _inputs()
    monkeypatch.setitem(sys.modules, "xgboost", None)
    with pytest.raises(RuntimeError, match=r"xgboost 3\.2 .*not installed"):
        _ = _shared_trees().fit(X, y)


def test_shared_trees_with_an_older_xgboost_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y, _ = _inputs()
    monkeypatch.setattr("xgboost.__version__", "3.1.3")
    with pytest.raises(RuntimeError, match=r"xgboost 3\.2 .*3\.1\.3"):
        _ = _shared_trees().fit(X, y)
