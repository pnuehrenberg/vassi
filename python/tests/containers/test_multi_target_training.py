"""Training for several targets: folds, draws, classifiers and scores.

The data are pairs of flies in twelve groups. Fourteen behaviors are targets
of their own, and each group is scored for a few of them only.
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable, Mapping
from functools import cache
from typing import Self

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from tests._columns import (
    as_record_field,
    build_dyad_annotations,
    make_quantized_with_keypoints,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.protocols import (
    Classifier,
    MultiTargetClassifier,
    MultiTargetSamplingFn,
    per_category_weighting,
)
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoping import grouping_scope, source_scope
from vassi.containers.scoring import compute_balanced_weights
from vassi.postural_features.expressions.temporal import Point, Scalar
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory.trajectory import QuantizedTrajectoryView

type _Floats = npt.NDArray[np.float64]
type _Labels = npt.NDArray[np.float32]
type _Draw = MultiTargetSamplingFn[MultiTargetDataset, KernelExtractor, CategoryConfig]
type _Drawn = tuple[
    _Floats,
    npt.NDArray[np.uint8 | np.float32],
    Mapping[str, CategoryConfig],
]

BEHAVIORS = [f"behavior_{i}" for i in range(14)]
CONFIGS = {name: CategoryConfig(["none", name], "none") for name in BEHAVIORS}
GROUPS = range(12)
FLIES = range(3)
N_TIMESTAMPS = 40
#: Three blocks of four groups. Each block has one group scored for a behavior.
BLOCKS = grouping_scope.Group({group: group // 4 for group in GROUPS})


def _is_scored(behavior: int, group: int) -> bool:
    return behavior % 4 == group % 4


@cache
def _signals() -> npt.NDArray[np.float64]:
    """Group, actor, timestamp, behavior: positive while the actor behaves."""
    rng = np.random.default_rng(0)
    n_stretches = N_TIMESTAMPS // 5
    shape = (len(GROUPS), len(FLIES), n_stretches, len(BEHAVIORS))
    signs = rng.choice([-1.0, 1.0], size=shape)
    # Every fly shows and stops every behavior.
    signs[:, :, 0] = -1.0
    signs[:, :, 1] = 1.0
    strength = rng.uniform(0.5, 1.5, (*shape[:2], N_TIMESTAMPS, shape[3]))
    return np.repeat(signs, 5, axis=2) * strength


def _trajectory(group: int, fly: int) -> QuantizedTrajectoryView:
    """The signal of every behavior is the x of one keypoint."""
    signals = _signals()[group, fly]
    timestamps = [float(t) for t in range(N_TIMESTAMPS)]
    xy_values = [(float(x), 0.0) for x in signals.flat]
    return make_quantized_with_keypoints(timestamps, xy_values, len(BEHAVIORS))


def _table(behavior: int, groups: list[int]) -> QuantizedIntervalTable:
    """Intervals of the behavior and its absence, for every pair in ``groups``."""
    name = BEHAVIORS[behavior]
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    group_values: list[int | str] = []
    for group in groups:
        for actor in FLIES:
            holds = _signals()[group, actor, :, behavior] > 0
            starts = [0, *(np.flatnonzero(np.diff(holds)) + 1).tolist()]
            stops = [*(start - 1 for start in starts[1:]), N_TIMESTAMPS - 1]
            for recipient in FLIES:
                if recipient != actor:
                    for start, stop in zip(starts, stops, strict=True):
                        label = name if holds[start] else "none"
                        rows.append((actor, recipient, start, stop, label))
                        group_values.append(group)
    return build_dyad_annotations(rows, ["none", name], group_values=group_values)


@cache
def _flies() -> Dataset:
    return Dataset.from_trajectories(
        {group: {fly: _trajectory(group, fly) for fly in FLIES} for group in GROUPS},
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )


@cache
def _labeled() -> MultiTargetDataset:
    """Every behavior scored in a quarter of the groups."""
    tables = {
        name: _table(i, [group for group in GROUPS if _is_scored(i, group)])
        for i, name in enumerate(BEHAVIORS)
    }
    return _flies().with_annotations(tables, category_config=CONFIGS, gaps="unlabeled")


@cache
def _dense(n_targets: int = 3) -> MultiTargetDataset:
    """The first behaviors scored in every group."""
    names = BEHAVIORS[:n_targets]
    tables = {name: _table(i, list(GROUPS)) for i, name in enumerate(names)}
    configs = {name: CONFIGS[name] for name in names}
    return _flies().with_annotations(tables, category_config=configs)


def _extractor() -> KernelExtractor:
    kernel = Point("actor", len(BEHAVIORS)).flatten().compile()
    return KernelExtractor(kernel, {"keypoints": "actor"})


def _draw(
    train: MultiTargetDataset,
    extractor: KernelExtractor,
    /,
    *,
    random_state: int | None,
) -> _Drawn:
    sizes = {name: {name: 1.0, "none": 200} for name in train.category_configs}
    return train.sample_by_categories(sizes, extractor, random_state=random_state)


def _changed(
    change: Callable[[_Drawn], object],
    check: Callable[[MultiTargetDataset], None] | None = None,
) -> _Draw:
    """Draws whose rows go through ``change``, after ``check`` saw the data."""

    def draw(
        train: MultiTargetDataset,
        extractor: KernelExtractor,
        /,
        *,
        random_state: int | None,
    ) -> _Drawn:
        if check is not None:
            check(train)
        drawn = _draw(train, extractor, random_state=random_state)
        return typing.cast(_Drawn, change(drawn))

    return draw


class _ByTarget:
    """One tree per target, fitted to the rows labeled for it."""

    supports_unlabeled: typing.ClassVar[bool] = True
    # Absent until `fit`.
    models_: list[DecisionTreeClassifier]  # pyright: ignore[reportUninitializedInstanceVariable]
    classes_: list[_Floats]  # pyright: ignore[reportUninitializedInstanceVariable]

    def __init__(self, max_depth: int = 2, random_state: int | None = None) -> None:
        self.max_depth: int = max_depth
        self.random_state: int | None = random_state

    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return {"max_depth": self.max_depth, "random_state": self.random_state}

    def set_params(self, **kwargs: object) -> Self:
        for name, value in kwargs.items():
            setattr(self, name, value)
        return self

    def fit(
        self, X: _Floats, y: _Labels, *, sample_weight: _Floats | None = None
    ) -> Self:
        assert y.dtype == np.float32
        weights = np.ones(y.shape) if sample_weight is None else sample_weight
        assert (weights[np.isnan(y)] == 0).all() or sample_weight is None
        self.models_ = []
        for labels, weight in zip(y.T, weights.T, strict=True):
            rows = ~np.isnan(labels)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth, random_state=self.random_state
            )
            self.models_.append(
                tree.fit(X[rows], labels[rows], sample_weight=weight[rows])
            )
        self.classes_ = [np.asarray(tree.classes_) for tree in self.models_]
        return self

    def predict_proba(self, X: _Floats) -> list[_Floats]:
        return [np.asarray(tree.predict_proba(X)) for tree in self.models_]


class _Shared(_ByTarget):
    """One logistic model for all targets, fitted to all labels at once."""

    coefficients_: _Floats  # pyright: ignore[reportUninitializedInstanceVariable]
    classes_: list[_Floats]

    @typing.override
    def fit(
        self, X: _Floats, y: _Labels, *, sample_weight: _Floats | None = None
    ) -> Self:
        labeled = ~np.isnan(y)
        weights = labeled * (1.0 if sample_weight is None else sample_weight)
        labels = np.where(labeled, y, 0.0)
        self.coefficients_ = np.zeros((X.shape[1], y.shape[1]))
        for _ in range(200):
            error = weights * (self._yes(X) - labels)
            self.coefficients_ -= X.T @ error / weights.sum(axis=0)
        self.classes_ = [np.arange(2.0)] * y.shape[1]
        return self

    def _yes(self, X: _Floats) -> _Floats:
        return 1.0 / (1.0 + np.exp(-X @ self.coefficients_))

    @typing.override
    def predict_proba(self, X: _Floats) -> list[_Floats]:
        return [np.column_stack([1.0 - yes, yes]) for yes in self._yes(X).T]


every_classifier = pytest.mark.parametrize("model", [_ByTarget(), _Shared()])


def _assert_same_predictions(
    a: PredictedMultiTargetDataset, b: PredictedMultiTargetDataset
) -> None:
    assert list(a.category_configs) == list(b.category_configs)
    for name in a.category_configs:
        np.testing.assert_array_equal(a.target(name).y_proba, b.target(name).y_proba)


def test_each_group_is_scored_for_a_few_behaviors() -> None:
    labeled = _labeled().labeled.reshape(len(GROUPS), -1, len(BEHAVIORS))
    for group in GROUPS:
        expected = [_is_scored(behavior, group) for behavior in range(len(BEHAVIORS))]
        assert labeled[group].all(axis=0).tolist() == expected
        assert labeled[group].any(axis=0).tolist() == expected


@every_classifier
def test_from_tables_to_scores(model: MultiTargetClassifier) -> None:
    labeled = _labeled()
    trained_on: list[set[int | str]] = []

    def check(train: MultiTargetDataset) -> None:
        assert type(train) is MultiTargetDataset
        trained_on.append({group for group, _ in train.actors})
        for name in BEHAVIORS:
            assert set(train.target(name).num_samples_by_category()) == {"none", name}
            assert min(train.target(name).num_samples_by_category().values()) > 0

    draw = _changed(lambda drawn: drawn, check)
    predicted = labeled.k_fold_predict(
        3, model, _extractor(), draw, group_by=BLOCKS, random_state=0
    )
    _ = typing.assert_type(predicted, PredictedMultiTargetDataset)
    assert type(predicted) is PredictedMultiTargetDataset
    assert predicted.category_configs == CONFIGS
    assert not hasattr(model, "classes_")
    np.testing.assert_array_equal(predicted.y, labeled.y)

    folds = labeled.k_fold(3, group_by=BLOCKS, random_state=0)
    for groups, (train, test) in zip(trained_on, folds, strict=True):
        assert {group for group, _ in train.actors} == groups
        assert len({group for group, _ in test.actors}) == 4
        for name in BEHAVIORS:
            assert min(test.target(name).num_samples_by_category().values()) > 0

    # The same threshold as argmax, for one behavior only.
    result = predicted.discretize({BEHAVIORS[0]: {"none": 0.5}})
    for scores in (result.f1_score_timestamps(), result.f1_score_annotations()):
        assert list(scores) == BEHAVIORS
        for score in scores.values():
            assert score.shape == (2,)
            assert (score > 0.9).all()
    _, first_test = folds[0]
    of_fold = result.with_selection(first_test.actors)
    assert of_fold.num_samples == first_test.num_samples
    assert min(score[1] for score in of_fold.f1_score_annotations().values()) > 0.9

    # A threshold holds for its target only.
    strict = predicted.discretize({BEHAVIORS[0]: {"none": 0.9}})
    alone = predicted.target(BEHAVIORS[0]).discretize({"none": 0.9})
    np.testing.assert_array_equal(strict.target(BEHAVIORS[0]).y_pred, alone.y_pred)
    np.testing.assert_array_equal(
        strict.target(BEHAVIORS[1]).y_pred, result.target(BEHAVIORS[1]).y_pred
    )


@every_classifier
def test_a_loop_over_the_folds_can_use_labels_and_weights_of_its_own(
    model: _ByTarget,
) -> None:
    labeled, extractor = _labeled(), _extractor()
    y_proba = {name: np.zeros((labeled.num_samples, 2)) for name in BEHAVIORS}
    ranges = labeled.target(BEHAVIORS[0]).element_ranges()
    for train, test in labeled.k_fold(3, group_by=BLOCKS, random_state=1):
        features, y, configs = _draw(train, extractor, random_state=0)
        weights = np.where(np.isnan(y), 0.0, np.where(y == 0, 0.5, 2.0))
        fitted = type(model)().fit(
            features, y.astype(np.float32), sample_weight=weights
        )
        predicted = test.predict(fitted, extractor, category_config=configs)
        rows = np.zeros(labeled.num_samples, dtype=bool)
        for (group, pair), start, stop in ranges:
            assert isinstance(pair, tuple)
            rows[start:stop] = (group, pair[0]) in test.actors
        for name in BEHAVIORS:
            y_proba[name][rows] = predicted.target(name).y_proba
    result = labeled.with_predictions(y_proba, category_config=CONFIGS).discretize()
    for score in result.f1_score_timestamps().values():
        assert (score > 0.9).all()


def test_rows_are_drawn_by_behavior() -> None:
    labeled = _labeled()
    # Behaviors 0 and 4 are scored in the same groups.
    a, b, elsewhere = BEHAVIORS[0], BEHAVIORS[4], BEHAVIORS[1]
    y = labeled.y
    both = (y[:, 0] == 1) & (y[:, 4] == 1)
    assert both.sum() > 20

    sizes = {a: {a: 1.0}, b: {b: 20}}
    features, drawn, configs = labeled.sample_by_categories(
        sizes, _extractor(), random_state=0
    )
    assert configs == CONFIGS
    assert list(configs) == BEHAVIORS
    assert features.shape == (len(drawn), 2 * len(BEHAVIORS))
    # The rows with both behaviors are enough for the size of the second.
    np.testing.assert_array_equal(drawn, y[y[:, 0] == 1])
    assert np.isnan(drawn[:, BEHAVIORS.index(elsewhere)]).all()

    pinned = np.flatnonzero(np.isnan(y[:, 0]))[:3]
    _, drawn, _ = labeled.sample_by_categories(
        {a: {(a, "none"): 5}}, _extractor(), pinned=pinned, random_state=0
    )
    assert np.isnan(drawn[:, 0]).sum() == 3
    assert (~np.isnan(drawn[:, 0])).sum() == 5

    _, drawn, _ = _dense().sample_by_categories(
        {a: {a: 7}}, _extractor(), random_state=0
    )
    assert drawn.dtype == np.uint8

    with pytest.raises(ValueError, match="category_sizes .* names .*approach"):
        _ = labeled.sample_by_categories({"approach": {"none": 1}}, _extractor())
    with pytest.raises(ValueError, match=f'target "{a}": .*approach'):
        _ = labeled.sample_by_categories({a: {"approach": 1}}, _extractor())
    with pytest.raises(IndexError):
        _ = labeled.sample_by_categories(
            {a: {a: 1}}, _extractor(), pinned=np.array([labeled.num_samples])
        )


def test_splits_hold_the_required_categories() -> None:
    labeled = _labeled()
    train, test = labeled.split(24, random_state=0)
    assert type(train) is type(test) is MultiTargetDataset
    assert len(train.actors) == 24
    assert train.actors | test.actors == labeled.actors
    for part in (train, test):
        for name in BEHAVIORS:
            assert min(part.target(name).num_samples_by_category().values()) > 0

    # Nine actors are scored for a behavior.
    with pytest.raises(
        ValueError, match="category 'none' of target \"behavior_0\" .* 9 actor"
    ):
        _ = labeled.k_fold(10)
    folds = labeled.k_fold(10, categories={}, random_state=0)
    assert len(folds) == 10
    with pytest.raises(
        ValueError, match="category 'behavior_1' of target \"behavior_1\""
    ):
        _ = labeled.k_fold(10, categories={BEHAVIORS[1]: [BEHAVIORS[1]]})
    with pytest.raises(ValueError, match="categories .* names .*approach"):
        _ = labeled.split(0.5, categories={"approach": ["none"]})

    predicted = labeled.with_predictions(
        {name: np.full((labeled.num_samples, 2), 0.5) for name in BEHAVIORS},
        category_config=CONFIGS,
    )
    train, _ = predicted.split(0.5, random_state=0)
    _ = typing.assert_type(train, PredictedMultiTargetDataset)
    assert type(train) is PredictedMultiTargetDataset


def test_each_argument_of_a_split_counts() -> None:
    labeled = _labeled()
    # Each behavior is scored in one of four groups, which takes four actors.
    train, _ = labeled.split(1, random_state=0)
    assert len(train.actors) >= 4
    train, _ = labeled.split(1, categories={}, random_state=0)
    assert len(train.actors) == 1

    train, test = labeled.split(12, group_by=BLOCKS, random_state=0)
    for part, n_blocks in ((train, 1), (test, 2)):
        blocks = {int(group) // 4 for group, _ in part.actors}
        assert len(blocks) == n_blocks
        assert len(part.actors) == 12 * n_blocks

    sides = [labeled.split(18, random_state=seed)[0].actors for seed in (0, 0, 1, 2)]
    assert sides[0] == sides[1]
    assert len({frozenset(side) for side in sides}) == 3


def test_a_seed_and_a_reserve_reach_the_draw() -> None:
    dataset, name = _dense(1), BEHAVIORS[0]

    def draw(random_state: int, min_per_stratum: int = 1) -> _Floats:
        features, _, _ = dataset.sample_by_categories(
            {name: {name: 400}},
            _extractor(),
            min_per_stratum=min_per_stratum,
            random_state=random_state,
        )
        assert len(features) == 400
        return features

    np.testing.assert_array_equal(draw(0), draw(0))
    assert not np.array_equal(draw(0), draw(1))

    assert not np.array_equal(draw(0), draw(0, min_per_stratum=2))
    for min_per_stratum in (1, 2):
        (expected, _, _), _ = Sampler(
            dataset.target(name), random_state=0
        ).sample_by_categories(
            {name: 400},
            _extractor(),
            background=name,
            min_per_stratum=min_per_stratum,
        )
        np.testing.assert_array_equal(draw(0, min_per_stratum), expected)


def test_a_numpy_integer_is_a_count() -> None:
    size = typing.cast(int, typing.cast(object, np.int64(1)))
    name = BEHAVIORS[0]
    features, _, _ = _dense(1).sample_by_categories(
        {name: {name: size}}, _extractor(), random_state=0
    )
    assert len(features) == 1
    train, _ = _labeled().split(size, categories={}, random_state=0)
    assert len(train.actors) == 1
    rows, _ = Sampler(_dense(1).target(name), random_state=0).subsample_indices(size)
    assert len(rows) == 1


def _cross_predict(
    dataset: MultiTargetDataset,
    model: object,
    draw: _Draw = _draw,
    *,
    weights: bool | Callable[..., _Floats] = True,
) -> PredictedMultiTargetDataset:
    return dataset.k_fold_predict(
        2,
        typing.cast(MultiTargetClassifier, model),
        _extractor(),
        draw,
        balance_sample_weights=weights,
        random_state=0,
    )


@pytest.mark.filterwarnings("ignore:A column-vector y was passed")
def test_a_random_forest_learns_dense_labels_without_weights() -> None:
    forest = RandomForestClassifier(n_estimators=20)
    predicted = _cross_predict(_dense(), forest, weights=False).discretize()
    for score in predicted.f1_score_timestamps().values():
        assert (score > 0.9).all()
    # scikit-learn returns one array for one target.
    one = _cross_predict(_dense(1), forest, weights=False)
    assert one.target(BEHAVIORS[0]).y_proba.shape == (one.num_samples, 2)

    names = "OneClassifierPerTarget or SharedTreesClassifier"
    with pytest.raises(ValueError, match=f"balance_sample_weights=False.*{names}"):
        _ = _cross_predict(_dense(), forest)
    with pytest.raises(ValueError, match=f"no unlabeled samples: use {names}"):
        _ = _cross_predict(_labeled(), forest, weights=False)


def test_weights_are_computed_for_each_target() -> None:
    seen: list[tuple[CategoryConfig, int]] = []

    def weigh(
        labels: npt.NDArray[np.uint8], /, *, category_config: CategoryConfig
    ) -> _Floats:
        assert labels.dtype == np.uint8
        seen.append((category_config, labels.size))
        return np.ones(labels.size)

    by_callable = _cross_predict(_labeled(), _ByTarget(), weights=weigh)
    assert [config for config, _ in seen] == list(CONFIGS.values()) * 2
    _assert_same_predictions(
        by_callable, _cross_predict(_labeled(), _ByTarget(), weights=False)
    )

    same_name = per_category_weighting({"none": 1.0, BEHAVIORS[0]: 2.0})
    with pytest.raises(ValueError, match=BEHAVIORS[0]):
        _ = _cross_predict(_labeled(), _ByTarget(), weights=same_name)


def test_an_error_in_a_weighting_function_tells_the_target_and_the_fold() -> None:
    calls = 0

    def weigh(
        labels: npt.NDArray[np.uint8], /, *, category_config: CategoryConfig
    ) -> _Floats:
        del category_config
        nonlocal calls
        calls += 1
        if calls == 5:
            raise KeyError("no weight")
        return np.ones(labels.size)

    with pytest.raises(KeyError, match="no weight") as raised:
        _ = _cross_predict(_dense(3), _ByTarget(), weights=weigh)
    assert raised.value.__notes__ == [
        'raised for target "behavior_1"',
        "raised in fold 2",
    ]


def test_fit_receives_balanced_weights_and_a_seed_per_fold() -> None:
    fits: list[tuple[_Labels, _Floats | None, int | None]] = []

    class Recording(_ByTarget):
        @typing.override
        def fit(
            self, X: _Floats, y: _Labels, *, sample_weight: _Floats | None = None
        ) -> Self:
            fits.append((y, sample_weight, self.random_state))
            return super().fit(X, y, sample_weight=sample_weight)

    _ = _cross_predict(_labeled(), Recording())
    for y, weights, _ in fits:
        assert weights is not None
        for labels, of_target in zip(y.T, weights.T, strict=True):
            is_labeled = ~np.isnan(labels)
            expected = compute_balanced_weights(
                labels[is_labeled].astype(np.uint8), n_categories=2
            )
            np.testing.assert_array_equal(of_target[is_labeled], expected)
            assert (of_target[~is_labeled] == 0).all()

    _ = _cross_predict(_labeled(), Recording(), weights=False)
    seeds = [seed for _, _, seed in fits]
    assert all(type(seed) is int for seed in seeds)
    assert seeds[0] != seeds[1]
    assert seeds[:2] == seeds[2:]
    assert [weights for _, weights, _ in fits[2:]] == [None, None]


@pytest.mark.parametrize("returns", ["nothing", "itself without classes_"])
def test_fit_has_to_return_a_fitted_classifier(returns: str) -> None:
    class Unfitted(_ByTarget):
        @typing.override
        def fit(
            self, X: _Floats, y: _Labels, *, sample_weight: _Floats | None = None
        ) -> Self:
            return (
                typing.cast(Self, typing.cast(object, None))
                if returns == "nothing"
                else self
            )

    message = "fit must return the fitted classifier with `classes_`"
    with pytest.raises(ValueError, match=f"^fold 1: {message}$"):
        _ = _cross_predict(_labeled(), Unfitted())


def test_probabilities_have_to_come_by_target() -> None:
    class YesOnly(_Shared):
        @typing.override
        def predict_proba(self, X: _Floats) -> list[_Floats]:
            yes = np.column_stack([proba[:, 1] for proba in super().predict_proba(X)])
            return typing.cast(list[_Floats], typing.cast(object, yes))

    with pytest.raises(TypeError, match="one matrix .* per target.*OneClassifierPerT"):
        _ = _cross_predict(_labeled(), YesOnly())

    class OneTooFew(_Shared):
        @typing.override
        def predict_proba(self, X: _Floats) -> list[_Floats]:
            return super().predict_proba(X)[1:]

    with pytest.raises(ValueError, match="expected 14, got 13"):
        _ = _cross_predict(_labeled(), OneTooFew())

    class Integers(_Shared):
        @typing.override
        def predict_proba(self, X: _Floats) -> list[_Floats]:
            first, *others = super().predict_proba(X)
            wrong = typing.cast(object, first.astype(np.int64))
            return [typing.cast(_Floats, wrong), *others]

    with pytest.raises(TypeError, match='target "behavior_0": .*int64'):
        _ = _cross_predict(_labeled(), Integers())


def test_a_classifier_is_checked_before_the_first_draw() -> None:
    def fail(_: _Drawn) -> _Drawn:
        raise AssertionError("drew rows")

    never = _changed(fail)

    class NoSeed(_ByTarget):
        @typing.override
        def get_params(self, deep: bool = True) -> dict[str, object]:
            return {"max_depth": self.max_depth}

    with pytest.raises(TypeError, match="random_state"):
        _ = _cross_predict(_labeled(), NoSeed(), never)
    with pytest.raises(TypeError, match="predict_proba"):
        _ = _cross_predict(_labeled(), object(), never)
    with pytest.raises(TypeError, match=r"the class _ByTarget: .*_ByTarget\(\)"):
        _ = _cross_predict(_labeled(), _ByTarget, never)

    class DenseOnly(_ByTarget):
        supports_unlabeled: typing.ClassVar[bool] = False

    with pytest.raises(ValueError, match="balance_sample_weights=False"):
        _ = _cross_predict(_labeled(), DenseOnly(), never)
    with pytest.raises(ValueError, match="no unlabeled samples"):
        _ = _cross_predict(_labeled(), DenseOnly(), weights=False)
    with pytest.raises(ValueError, match="fit"):
        _ = _dense().predict(
            _ByTarget(), _extractor(), category_config=_dense().category_configs
        )


def test_an_extractor_is_checked_before_the_first_draw() -> None:
    """The draws use an extractor that reads every group."""
    light: dict[int | str, _Floats] = {
        group: np.zeros((N_TIMESTAMPS, 1)) for group in GROUPS[:-1]
    }
    without_last_group = KernelExtractor(
        Scalar("light", 1).compile(),
        {},
        additional_sources={"light": source_scope.Group(light)},
    )
    name, draws = BEHAVIORS[0], list[int | None]()

    def draw(
        train: MultiTargetDataset,
        _: KernelExtractor,
        /,
        *,
        random_state: int | None,
    ) -> _Drawn:
        draws.append(random_state)
        return _draw(train, _extractor(), random_state=random_state)

    def draw_one(
        train: AnnotatedDataset, _: KernelExtractor, /, *, random_state: int | None
    ) -> tuple[_Floats, npt.NDArray[np.uint8], CategoryConfig]:
        draws.append(random_state)
        sampler = train.sampler(random_state=random_state)
        return sampler.sample_by_categories({name: 1.0, "none": 200}, _extractor())[0]

    def several(k: int) -> object:
        return _dense().k_fold_predict(k, _ByTarget(), without_last_group, draw)

    def one(k: int) -> object:
        tree = typing.cast(Classifier, typing.cast(object, DecisionTreeClassifier()))
        target = _dense().target(name)
        return target.k_fold_predict(k, tree, without_last_group, draw_one)

    for cross_predict in (several, one):
        with pytest.raises(ValueError, match="^source 'light' has no array for group"):
            _ = cross_predict(2)
        with pytest.raises(ValueError, match="^k=99 is invalid"):
            _ = cross_predict(99)
    assert draws == []


def test_an_error_in_fit_tells_the_names_of_the_targets() -> None:
    class Failing(_ByTarget):
        @typing.override
        def fit(
            self, X: _Floats, y: _Labels, *, sample_weight: _Floats | None = None
        ) -> Self:
            raise ValueError("target 1 does not have a labeled sample")

    with pytest.raises(
        ValueError, match="target 1 does not have a labeled sample"
    ) as raised:
        _ = _cross_predict(_dense(2), Failing())
    assert raised.value.__notes__ == [
        'target 0 is "behavior_0", 1 is "behavior_1"',
        "raised in fold 1",
    ]


def test_nan_from_a_classifier_names_the_target() -> None:
    class NotSure(_ByTarget):
        @typing.override
        def predict_proba(self, X: _Floats) -> list[_Floats]:
            first, second = super().predict_proba(X)
            second[3, 1] = np.nan
            return [first, second]

    dataset = _dense(2)
    message = "target \"behavior_1\": .*first in row 3 for the category 'behavior_1'"
    with pytest.raises(ValueError, match=message):
        _ = _cross_predict(dataset, NotSure())
    features, labels, configs = _draw(dataset, _extractor(), random_state=0)
    fitted = NotSure().fit(features, labels.astype(np.float32))
    with pytest.raises(ValueError, match=message):
        _ = dataset.predict(fitted, _extractor(), category_config=configs)


def test_the_configurations_for_a_prediction_have_the_order_of_the_targets() -> None:
    dataset = _dense(2)
    features, labels, configs = _draw(dataset, _extractor(), random_state=0)
    fitted = _ByTarget().fit(features, labels.astype(np.float32))
    first, second = configs
    reverse = {second: configs[second], first: configs[first]}
    with pytest.raises(ValueError, match="category_config .* in the order .*, got "):
        _ = dataset.predict(fitted, _extractor(), category_config=reverse)


@pytest.mark.parametrize(
    ("groups", "flies"),
    [((30, 31), (7, 8, 9)), (("arena_c", "arena_d"), ("x", "y", "z"))],
    ids=["integers", "labels"],
)
def test_a_dataset_with_new_ids_is_predicted_without_tables(
    groups: tuple[int | str, ...], flies: tuple[int | str, ...]
) -> None:
    """The new dataset has the tracks of the first groups."""

    def dtype(ids: tuple[int | str, ...]) -> type[int] | CategoricalDType:
        labels = [name for name in ids if isinstance(name, str)]
        return CategoricalDType(labels) if labels else int

    new = Dataset.from_trajectories(
        {
            name: {fly: _trajectory(group, i) for i, fly in enumerate(flies)}
            for group, name in enumerate(groups)
        },
        group_dtype=dtype(groups),
        actor_dtype=dtype(flies),
        element_type="dyad",
    )
    annotated, extractor = _dense(), _extractor()
    features, y, configs = _draw(annotated, extractor, random_state=0)
    model = _ByTarget().fit(features, y.astype(np.float32))

    predicted = new.with_annotations(
        {}, category_config=configs, gaps="unlabeled"
    ).predict(model, extractor, category_config=configs)
    assert predicted.actors == {(group, fly) for group in groups for fly in flies}
    assert not predicted.labeled.any()
    first_groups = annotated.with_selection(
        [(group, fly) for group in range(len(groups)) for fly in FLIES]
    )
    known = first_groups.predict(model, extractor, category_config=configs)
    _assert_same_predictions(predicted, known)


def test_a_draw_has_to_fit_the_targets() -> None:
    cases: list[tuple[type[Exception], str, Callable[[_Drawn], object]]] = [
        (
            TypeError,
            "uint8 or float32.*int64",
            lambda d: (d[0], np.nan_to_num(d[1]).astype(np.int64), d[2]),
        ),
        (TypeError, "uint8 or float32", lambda d: (d[0], d[1][:, 0], d[2])),
        (ValueError, "one column per target", lambda d: (d[0], d[1][:, 1:], d[2])),
        (ValueError, "one row per sample", lambda d: (d[0][1:], d[1], d[2])),
        (TypeError, "category_config must be a mapping", lambda d: (*d[:2], None)),
        (
            ValueError,
            "in this order",
            lambda d: (*d[:2], dict(reversed(list(d[2].items())))),
        ),
        (
            ValueError,
            'target "behavior_0": the label 0.5',
            lambda d: (d[0], np.full(d[1].shape, 0.5, dtype=np.float32), d[2]),
        ),
        (TypeError, "3-tuple", lambda d: d[:2]),
    ]
    for error, message, change in cases:
        with pytest.raises(error, match=message):
            _ = _cross_predict(_labeled(), _ByTarget(), _changed(change))


def test_a_draw_without_rows_names_the_missing_categories() -> None:
    message = "sampling_fn did not draw samples of 'none' or 'behavior_0'"
    with pytest.raises(ValueError, match=f'^fold 1: target "behavior_0": {message}'):
        _ = _cross_predict(
            _dense(),
            _ByTarget(),
            _changed(lambda d: (d[0][:0], d[1][:0], d[2])),
        )


def test_drawn_labels_with_unaligned_elements() -> None:
    aligned = _cross_predict(_labeled(), _ByTarget())
    unaligned = _cross_predict(
        _labeled(),
        _ByTarget(),
        _changed(lambda d: (as_record_field(d[0]), as_record_field(d[1]), d[2])),
    )
    _assert_same_predictions(aligned, unaligned)


def test_an_error_in_a_draw_tells_the_fold() -> None:
    draws = 0

    def raises(drawn: _Drawn) -> _Drawn:
        nonlocal draws
        draws += 1
        if draws == 2:
            raise KeyError("no such file")
        return drawn

    with pytest.raises(KeyError, match="no such file") as raised:
        _ = _cross_predict(_dense(2), _ByTarget(), _changed(raises))
    assert raised.value.__notes__ == ["raised in fold 2"]

    def lacks_a_category(drawn: _Drawn) -> _Drawn:
        features, labels, configs = drawn
        rows = labels[:, 1] != 1
        return features[rows], labels[rows], configs

    message = (
        'fold 1: target "behavior_1": sampling_fn did not draw samples of'
        " 'behavior_1'. "
    )
    with pytest.raises(ValueError, match=message):
        _ = _cross_predict(_labeled(), _ByTarget(), _changed(lacks_a_category))


def test_the_signature_shows_the_protocols() -> None:
    parameters = inspect.signature(MultiTargetDataset.k_fold_predict).parameters
    assert parameters["model"].annotation is MultiTargetClassifier
    sampling_fn = parameters["sampling_fn"].annotation
    assert typing.get_origin(sampling_fn) is MultiTargetSamplingFn
