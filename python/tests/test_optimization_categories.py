"""The argument ``categories`` of an experiment, a collector and a search."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import optuna
import pytest

from tests._optimization_fixtures import (
    PLAIN_PARAMS,
    IntParams,
    PerTargetStub,
    StubClassifier,
    by_group,
    rare_category_dataset,
    rare_category_targets,
    sample_without_b,
    seeded_sample_of_targets,
    tiny_factory,
    tiny_kernel_extractor,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.optimization import (
    KFoldExperiment,
    MetricsSpec,
    as_factory,
    load_metrics,
    load_study,
    macro_f1_timestamp,
    run_optuna_hyperparameter_search,
)

type _Categories = list[str] | Mapping[str, Iterable[str]] | None

_K = 3
_WITHOUT_B = ["background", "a"]
_TARGETS_WITHOUT_B = {"state": _WITHOUT_B}


def _experiment(
    categories: _Categories, *, params: IntParams = PLAIN_PARAMS, random_state: int = 0
) -> KFoldExperiment:
    return KFoldExperiment(
        params=params,
        dataset=rare_category_dataset(),
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=_K,
        sampling_function_factory=as_factory(sample_without_b),
        scoring_function=macro_f1_timestamp,
        metrics_collector=MetricsSpec(per_fold=True),
        categories=categories,
        random_state=random_state,
    )


def _experiment_on_targets(
    categories: _Categories, *, params: IntParams = PLAIN_PARAMS, random_state: int = 0
) -> KFoldExperiment:
    return KFoldExperiment(
        params=params,
        dataset=rare_category_targets(),
        extractor_factory=tiny_factory,
        classifier_cls=PerTargetStub,
        k=_K,
        sampling_function_factory=as_factory(seeded_sample_of_targets),
        scoring_function=macro_f1_timestamp,
        metrics_collector=MetricsSpec(per_fold=True),
        categories=categories,
        group_by=by_group(),
        random_state=random_state,
    )


def _search(
    storage_path: Path | None = None,
    *,
    categories: _Categories = None,
    num_trials: int = 2,
    several: bool = False,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        IntParams,
        rare_category_targets if several else rare_category_dataset,
        tiny_factory,
        PerTargetStub if several else StubClassifier,
        num_trials=num_trials,
        k=_K,
        sampling_function_factory=as_factory(
            seeded_sample_of_targets if several else sample_without_b
        ),
        scoring_function=macro_f1_timestamp,
        metrics_collector=MetricsSpec(per_fold=True),
        categories=categories,
        group_by=by_group() if several else None,
        random_state=0,
        n_jobs=1 if storage_path is None else 2,
        storage_path=storage_path,
    )


def _fold_scores(
    predicted: AnnotatedPredictedDataset | PredictedMultiTargetDataset,
    actors: Iterable[set[tuple[int | str, int | str]]],
) -> list[float]:
    """The score of each fold, computed from its actors."""
    return [
        macro_f1_timestamp(predicted.with_selection(sorted(fold, key=repr)))
        for fold in actors
    ]


def test_an_experiment_without_the_argument_requires_every_category() -> None:
    with pytest.raises(ValueError, match="category 'b' occurs only for 2 actors"):
        _ = _experiment(None).run()


def test_an_experiment_scores_the_folds_of_its_categories() -> None:
    dataset = rare_category_dataset()
    predicted = dataset.k_fold_predict(
        _K,
        StubClassifier(),
        tiny_kernel_extractor(),
        sample_without_b,
        categories=_WITHOUT_B,
        random_state=0,
    ).discretize()
    result = _experiment(_WITHOUT_B).run()
    assert result.score == macro_f1_timestamp(predicted)
    folds = dataset.k_fold(_K, categories=_WITHOUT_B, random_state=0)
    scores = [s.macro_all for s in result.metrics["raw"]["timestamp"].per_fold]
    assert scores == _fold_scores(predicted, [test.actors for _, test in folds])


def test_an_experiment_takes_the_categories_of_each_target() -> None:
    dataset = rare_category_targets()
    with pytest.raises(ValueError, match="'b' of target \"state\""):
        _ = _experiment_on_targets(None).run()
    result = _experiment_on_targets(_TARGETS_WITHOUT_B).run()
    predicted = dataset.k_fold_predict(
        _K,
        PerTargetStub(),
        tiny_kernel_extractor(),
        seeded_sample_of_targets,
        categories=_TARGETS_WITHOUT_B,
        group_by=by_group(),
        random_state=0,
    ).discretize()
    assert result.score == macro_f1_timestamp(predicted)
    folds = dataset.k_fold(
        _K, categories=_TARGETS_WITHOUT_B, group_by=by_group(), random_state=0
    )
    scores = [s.macro_all for s in result.metrics["raw"]["timestamp"].per_fold]
    assert scores == _fold_scores(predicted, [test.actors for _, test in folds])


def test_names_that_can_be_read_once_reach_the_folds_and_the_collector() -> None:
    once = _experiment_on_targets({"state": iter(_WITHOUT_B)}).run()
    assert once == _experiment_on_targets(_TARGETS_WITHOUT_B).run()


@pytest.mark.parametrize(
    ("categories", "given"),
    [("a", "categories"), ({"state": "a"}, "categories of the target 'state'")],
)
def test_a_single_string_is_refused(categories: _Categories, given: str) -> None:
    message = f"^{given}: expected an iterable of names, got the single string 'a'"
    with pytest.raises(TypeError, match=message):
        _ = _experiment(categories)
    with pytest.raises(TypeError, match=message):
        _ = _search(categories=categories)


# The search


@pytest.mark.parametrize("several", [False, True])
def test_every_trial_of_a_search_has_the_folds_of_its_categories(
    several: bool, tmp_path: Path
) -> None:
    categories = _TARGETS_WITHOUT_B if several else _WITHOUT_B
    study = _search(tmp_path / "study.log", categories=categories, several=several)
    assert study.user_attrs["categories"] == categories
    experiment = _experiment_on_targets if several else _experiment
    for trial in study.trials:
        repeated = experiment(
            categories,
            params=IntParams.init_from(trial),
            random_state=trial.user_attrs["random_state"],
        )
        assert repeated.run().score == trial.value
    folds = load_metrics(study).drop_nulls("fold")
    assert np.unique(folds["fold"]).tolist() == list(range(_K))


def test_the_names_of_a_set_are_recorded_in_alphabetical_order() -> None:
    study = _search(categories={"state": {"background", "a"}}, several=True)
    assert study.user_attrs["categories"] == {"state": ["a", "background"]}


@pytest.mark.parametrize(
    ("second", "described"),
    [
        (["a"], r"\['background', 'a'\], but categories is \['a'\]"),
        (
            ["a", "background"],
            r"\['background', 'a'\], but categories is \['a', 'background'\]",
        ),
        (None, r"\['background', 'a'\], but categories is None"),
    ],
)
def test_a_resumed_study_refuses_other_categories(
    tmp_path: Path, second: list[str] | None, described: str
) -> None:
    path = tmp_path / "study.log"
    recorded = _search(path, categories=_WITHOUT_B).user_attrs
    with pytest.raises(ValueError, match=f"the required categories {described}"):
        _ = _search(path, categories=second, num_trials=3)
    assert load_study(path).user_attrs == recorded
    assert len(_search(path, categories=_WITHOUT_B, num_trials=3).trials) == 3
