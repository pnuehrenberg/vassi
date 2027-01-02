"""The argument ``categories`` of ``k_fold_predict``, for one target and for several."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Literal, Self, cast, override

import numpy as np
import numpy.typing as npt
import pytest
from sklearn.tree import DecisionTreeClassifier

from tests.containers.training_flies import (
    ACTORS,
    CONFIGS,
    EXTRACTOR,
    FLIES,
    GROUPS,
    Case,
    Flies,
    draw_half,
    every_case,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoping import grouping_scope

type _Actor = tuple[int | str, int | str]
type _Predicted = AnnotatedPredictedDataset | PredictedMultiTargetDataset
type _Features = npt.NDArray[np.float64]

BLOCKS = grouping_scope.Actor({fly: fly for fly in FLIES})
#: Number of folds. Each has at most two actors, or one block.
K = 4
#: Too few for every fold and too many for a single one.
CHASERS = [(0, 0), (1, 1), (0, 2)]
#: Two flies of different blocks, which one or two folds can test.
CHASER_PAIR = [(0, 0), (1, 1)]
#: A fly that is the only one to chase.
CHASER = (1, 3)


every_grouping = pytest.mark.parametrize(
    "group_by", [None, BLOCKS], ids=["actors", "blocks"]
)


@dataclass(frozen=True)
class _Run:
    """A cross-prediction, with what each fold drew from and its seeds."""

    predicted: _Predicted
    train_actors: list[set[_Actor]]
    draw_seeds: list[int | None]
    model_seeds: list[int | None]

    def probabilities(self) -> list[_Features]:
        if isinstance(self.predicted, AnnotatedPredictedDataset):
            return [self.predicted.y_proba]
        targets = self.predicted.category_configs
        return [self.predicted.target(name).y_proba for name in targets]


def _cross_predict(
    dataset: Flies,
    *,
    categories: object = None,
    group_by: grouping_scope.Actor | None = None,
    seed: int | np.random.Generator = 0,
    k: int = K,
    undrawn: Collection[str] = (),
    fitted: list[int | None] | None = None,
) -> _Run:
    """``undrawn`` names categories that the draws leave out of their labels and
    configurations. ``fitted`` receives the seed of every classifier that is fitted,
    also if the call raises.
    """
    train_actors: list[set[_Actor]] = []
    draw_seeds: list[int | None] = []
    model_seeds: list[int | None] = [] if fitted is None else fitted

    class Tree(DecisionTreeClassifier):
        @override
        def fit(self, X: _Features, y: _Features) -> Self:  # pyright: ignore[reportIncompatibleMethodOverride]
            model_seeds.append(self.get_params()["random_state"])
            _ = super().fit(X, y)
            return self

    def draw(
        train: Flies, extractor: KernelExtractor, /, *, random_state: int | None
    ) -> object:
        train_actors.append(train.actors)
        draw_seeds.append(random_state)
        return draw_half(train, extractor, random_state=random_state, undrawn=undrawn)

    cross_predict = cast("Callable[..., _Predicted]", dataset.k_fold_predict)
    predicted = cross_predict(
        k,
        Tree(),
        EXTRACTOR,
        draw,
        categories=categories,
        group_by=group_by,
        balance_sample_weights=False,
        random_state=seed,
    )
    return _Run(predicted, train_actors, draw_seeds, model_seeds)


def _folds(
    dataset: Flies,
    *,
    categories: object = None,
    group_by: grouping_scope.Actor | None = None,
    seed: int | np.random.Generator = 0,
    k: int = K,
) -> list[tuple[set[_Actor], set[_Actor]]]:
    """The actors of both parts of each fold of ``k_fold``."""
    k_fold = cast("Callable[..., list[tuple[Flies, Flies]]]", dataset.k_fold)
    folds = k_fold(k, categories=categories, group_by=group_by, random_state=seed)
    return [(train.actors, test.actors) for train, test in folds]


@every_case
@every_grouping
def test_a_category_that_is_too_rare_can_be_left_out(
    case: Case, group_by: grouping_scope.Actor | None
) -> None:
    dataset = case.dataset(CHASERS)
    for call in (_folds, _cross_predict):
        with pytest.raises(ValueError, match="^category 'chase' .*occurs only .* 3 "):
            _ = call(dataset, group_by=group_by)
    for categories in case.without_chase:
        for seed in range(5):
            run = _cross_predict(
                dataset, categories=categories, group_by=group_by, seed=seed
            )
            folds = _folds(dataset, categories=categories, group_by=group_by, seed=seed)
            assert run.train_actors == [train for train, _ in folds]
            for proba in run.probabilities():
                assert proba.shape == (dataset.num_samples, 2)


@every_case
@every_grouping
def test_every_train_part_has_a_category_of_two_actors_or_blocks(
    case: Case, group_by: grouping_scope.Actor | None
) -> None:
    dataset = case.dataset(CHASER_PAIR)
    for categories in case.without_chase:
        for k in (2, 3):
            for seed in range(30):
                folds = _folds(
                    dataset, categories=categories, group_by=group_by, seed=seed, k=k
                )
                assert all(train & set(CHASER_PAIR) for train, _ in folds)


@every_case
@every_grouping
@pytest.mark.parametrize("to_random_state", [int, np.random.default_rng])
def test_cross_predictions_have_the_folds_of_k_fold(
    case: Case,
    group_by: grouping_scope.Actor | None,
    to_random_state: Callable[[int], int | np.random.Generator],
) -> None:
    dataset = case.dataset(CHASER_PAIR)
    for categories in case.without_chase:
        for seed in range(5):
            folds = _folds(
                dataset,
                categories=categories,
                group_by=group_by,
                seed=to_random_state(seed),
                k=2,
            )
            run = _cross_predict(
                dataset,
                categories=categories,
                group_by=group_by,
                seed=to_random_state(seed),
                k=2,
            )
            assert run.train_actors == [train for train, _ in folds]


@every_case
@every_grouping
def test_folds_share_the_actors_or_blocks_equally(
    case: Case, group_by: grouping_scope.Actor | None
) -> None:
    dataset = case.dataset(CHASER_PAIR)
    units = len(ACTORS) if group_by is None else len(FLIES)
    for categories in case.without_chase:
        for k in range(2, units + 1):
            shares = [units // k + (i < units % k) for i in range(k)]
            for seed in range(10):
                folds = _folds(
                    dataset, categories=categories, group_by=group_by, seed=seed, k=k
                )
                sizes = [len(test) * units // len(ACTORS) for _, test in folds]
                assert sorted(sizes, reverse=True) == shares


@every_case
def test_new_predictions_replace_those_of_a_dataset_that_has_some(case: Case) -> None:
    dataset = case.dataset(CHASERS)
    categories = case.without_chase[-1]
    first = _cross_predict(dataset, categories=categories)
    second = _cross_predict(dataset, categories=categories, seed=1)
    again = _cross_predict(first.predicted, categories=categories, seed=1)
    assert not np.array_equal(first.probabilities(), second.probabilities())
    assert again.train_actors == second.train_actors
    np.testing.assert_array_equal(again.probabilities(), second.probabilities())


@every_case
def test_a_seed_gives_the_recorded_folds_and_seeds(case: Case) -> None:
    """A study that is run again with the same seed has to get the same result."""
    dataset = case.dataset(ACTORS[:5])
    run = _cross_predict(dataset, seed=7)
    assert [dataset.actors - train for train in run.train_actors] == [
        {(0, 1), (0, 2)},
        {(0, 0), (1, 1)},
        {(1, 0), (1, 3)},
        {(0, 3), (1, 2)},
    ]
    assert run.draw_seeds == [88590261, 365259399, 1605857143, 2700947112]
    assert run.model_seeds == [1690509317, 400456920, 1363027663, 1210644521]

    run = _cross_predict(dataset, group_by=BLOCKS, seed=7)
    held_out = [dataset.actors - train for train in run.train_actors]
    assert held_out == [{(group, fly) for group in GROUPS} for fly in (1, 3, 0, 2)]
    assert run.draw_seeds == [1170366893, 4085077839, 753601963, 1102801312]
    assert run.model_seeds == [2657231286, 3165678560, 2560095442, 3193626250]


@every_case
def test_every_category_is_required_by_default(case: Case) -> None:
    dataset = case.dataset(ACTORS[:5])
    every = {name: config.categories for name, config in CONFIGS.items()}
    named = _cross_predict(
        dataset, categories=every if case.several else every["chase"]
    )
    default = _cross_predict(dataset)
    assert default.train_actors == named.train_actors
    assert default.draw_seeds == named.draw_seeds
    assert default.model_seeds == named.model_seeds
    np.testing.assert_array_equal(default.probabilities(), named.probabilities())


@every_case
@every_grouping
def test_a_draw_without_a_category_fails_before_the_first_fit(
    case: Case, group_by: grouping_scope.Actor | None
) -> None:
    dataset = case.dataset([CHASER])
    target = 'target "chase": ' if case.several else ""
    for categories in case.without_chase:
        for seed in range(5):
            folds = _folds(dataset, categories=categories, group_by=group_by, seed=seed)
            fold = 1 + [CHASER in test for _, test in folds].index(True)
            message = (
                f"fold {fold}: {target}sampling_fn did not draw samples of 'chase'."
                " Every draw needs samples of all categories in the category_config"
                " that it returns. If the training data lack samples of a category,"
                " return labels and a category_config without it. In a"
                " cross-validation, do this in every fold"
            )
            fitted: list[int | None] = []
            with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
                _ = _cross_predict(
                    dataset,
                    categories=categories,
                    group_by=group_by,
                    seed=seed,
                    fitted=fitted,
                )
            assert fitted == []


@pytest.mark.parametrize("element_type", ["individual", "dyad"])
def test_every_draw_that_can_fail_comes_before_the_first_fit(
    element_type: Literal["individual", "dyad"],
) -> None:
    """Two folds test the only fly with a category, and one of the draws fails."""
    walker = (0, 1)
    dataset = Case(element_type, several=True).dataset([CHASER], [walker])
    apart = 0
    for seed in range(10):
        folds = _folds(dataset, categories={}, seed=seed)
        apart += not any({CHASER, walker} <= test for _, test in folds)
        for undrawn in ("walk", "chase"):
            fitted: list[int | None] = []
            with pytest.raises(ValueError, match="sampling_fn did not draw samples of"):
                _ = _cross_predict(
                    dataset, categories={}, seed=seed, undrawn=[undrawn], fitted=fitted
                )
            assert fitted == []
        run = _cross_predict(
            dataset, categories={}, seed=seed, undrawn=["walk", "chase"]
        )
        assert [proba.shape[1] for proba in run.probabilities()] == [1, 1]
    assert apart > 0


@every_case
def test_the_draws_can_leave_out_a_category_of_one_actor(case: Case) -> None:
    """The second fold tests this actor. It is drawn first and keeps its seeds."""
    dataset = case.dataset([CHASER])
    categories = case.without_chase[-1]
    folds = _folds(dataset, categories=categories, seed=7)
    assert CHASER in folds[1][1]
    run = _cross_predict(dataset, categories=categories, seed=7, undrawn=["chase"])
    assert run.train_actors == [folds[i][0] for i in (1, 0, 2, 3)]
    assert run.draw_seeds == [3067190, 969062190, 1550436103, 522813770]
    assert run.model_seeds == [1776057704, 1624921800, 2056569157, 3380155440]
    assert run.probabilities()[-1].shape == (dataset.num_samples, 1)


@every_case
def test_wrong_categories_raise_as_in_k_fold(case: Case) -> None:
    dataset = case.dataset(ACTORS)
    wrong: list[object] = [["typo"], "none", 1, {"typo": ["none"]}]
    if case.several:
        wrong += [{"chase": ["typo"]}, {"chase": "none"}, {"chase": ["walk"]}]
    for categories in wrong:
        errors: list[tuple[type[Exception], str]] = []
        for call in (_folds, _cross_predict):
            with pytest.raises((ValueError, TypeError)) as raised:
                _ = call(dataset, categories=categories)
            errors.append((raised.type, str(raised.value)))
        assert errors[0] == errors[1]
