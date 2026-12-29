"""``KFoldExperiment`` and the search on datasets with several targets."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import override

import numpy as np
import optuna
import polars as pl
import pytest

from tests._optimization_fixtures import (
    PerTargetStub,
    folds_as_blocks,
    recording_sample_of_targets,
    seeded_sample_of_targets,
    tiny_factory,
    tiny_kernel_extractor,
    two_target_dataset,
)
from tests._rats_fixtures import actor_keypoint_extractor, partly_scored_rats
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.containers.scoping import grouping_scope
from vassi.optimization import (
    LEVELS,
    KFoldExperiment,
    LevelMetrics,
    MetricsSpec,
    MetricsTree,
    ParameterSpace,
    Params,
    ParamsCategoryOutput,
    ParamsPipeline,
    ParamsSmoothing,
    SamplingFnFactory,
    Scores,
    SharedTreesClassifier,
    Stage,
    as_factory,
    load_metrics,
    load_study,
    load_trials,
    macro_f1_all_levels,
    make_category_smoother,
    run_optuna_hyperparameter_search,
    summarize_study,
    without_postprocessing,
)
from vassi.optimization.distributed import per_trial_seed

type _Fold = frozenset[tuple[int | str, int | str]]

_K = 3
_POSTPROCESSED = ("state/a", "contact/near/touch")
_CATEGORIES = [
    "state/background",
    "state/a",
    "state/b",
    "contact/apart",
    "contact/near/touch",
]


class ByTargetParams(ParamsPipeline):
    """Postprocessing settings for one category of each target."""

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("balance_sample_weights", True)
        space.assign("use_sliding_window_features", False)
        space.assign(
            "params_category_output",
            {
                name: ParamsCategoryOutput.init_from(space.subspace(name))
                for name in _POSTPROCESSED
            },
        )


class FewTrees(Params):
    n_estimators: int
    n_jobs: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("n_estimators", 5)
        space.assign("n_jobs", 1)


class FewTreesParams(ParamsPipeline):
    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("balance_sample_weights", True)
        space.assign("use_sliding_window_features", False)
        space.assign("params_classifier", FewTrees.init_from(space))


PARAMS = ByTargetParams(
    balance_sample_weights=True,
    use_sliding_window_features=False,
    params_category_output={
        name: ParamsCategoryOutput(
            use_quantile_range_filter=False,
            use_smoothing=True,
            use_thresholding=True,
            params_smoothing=ParamsSmoothing(sliding_metric="mean", window_size=9),
            threshold=0.4,
        )
        for name in _POSTPROCESSED
    },
)


def refine(
    result: PredictedMultiTargetDataset,
    *,
    params: ParamsPipeline,
    on_stage: Callable[[Stage, PredictedMultiTargetDataset], None] | None = None,
) -> PredictedMultiTargetDataset:
    settings: dict[str, dict[str, ParamsCategoryOutput]] = {}
    for name, output in (params.params_category_output or {}).items():
        target, category = name.split("/", 1)
        settings.setdefault(target, {})[category] = output

    def smooth(
        name: str, target: AnnotatedPredictedDataset
    ) -> AnnotatedPredictedDataset:
        smoothers = {
            category: smoother
            for category, output in settings[name].items()
            if (smoother := make_category_smoother(output)) is not None
        }
        return target.smooth_with(smoothers) if smoothers else target

    if on_stage is not None:
        on_stage("raw", result.discretize())
    out = result.map_targets(smooth).discretize(
        {
            target: {
                category: output.threshold
                for category, output in outputs.items()
                if output.threshold is not None
            }
            for target, outputs in settings.items()
        }
    )
    if on_stage is not None:
        on_stage("thresholded", out)
    return out


def foreground_f1(result: PredictedMultiTargetDataset, /) -> float:
    return float(
        np.mean([f1[1:].mean() for f1 in result.f1_score_timestamps().values()])
    )


def count_timestamps(
    stages: Mapping[Stage, PredictedMultiTargetDataset],
    /,
    *,
    k: int | None = None,
    random_state: int | None = None,
    categories: list[str] | Mapping[str, Iterable[str]] | None = None,
    group_by: grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
    | None = None,
) -> MetricsTree[Stage]:
    """A collector of the caller, for several targets."""
    del k, random_state, categories, group_by
    return {
        stage: {"timestamp": LevelMetrics(Scores(float(result.num_samples), 0.0))}
        for stage, result in stages.items()
    }


def test_an_experiment_cross_validates_every_target() -> None:
    dataset = two_target_dataset()
    outcome = KFoldExperiment(
        params=PARAMS,
        dataset=dataset,
        extractor_factory=tiny_factory,
        classifier_cls=PerTargetStub,
        k=_K,
        sampling_function_factory=as_factory(seeded_sample_of_targets),
        scoring_function=foreground_f1,
        postprocessing_function=refine,
        metrics_collector=MetricsSpec.full(),
        random_state=0,
    ).run()

    predicted = dataset.k_fold_predict(
        _K,
        PerTargetStub(),
        tiny_kernel_extractor(),
        seeded_sample_of_targets,
        random_state=0,
    )
    stages: dict[Stage, PredictedMultiTargetDataset] = {}
    refined = refine(predicted, params=PARAMS, on_stage=stages.__setitem__)
    assert outcome.score == foreground_f1(refined)
    assert outcome.metrics == MetricsSpec.full()(stages, k=_K, random_state=0)
    assert list(outcome.metrics) == ["raw", "thresholded"]
    scores = outcome.metrics["thresholded"]["timestamp"]
    assert scores.overall.macro_foreground == pytest.approx(outcome.score)
    assert list(scores.overall.per_category) == _CATEGORIES
    assert len(scores.per_fold) == _K


def _search(
    *,
    num_trials: int = 3,
    n_jobs: int = 1,
    storage_path: Path | None = None,
    group_by: grouping_scope.Actor | None = None,
    sampling_function_factory: SamplingFnFactory | None = None,
    postprocessing_function: Callable[..., PredictedMultiTargetDataset] = refine,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        ByTargetParams,
        two_target_dataset,
        tiny_factory,
        PerTargetStub,
        num_trials=num_trials,
        k=_K,
        sampling_function_factory=sampling_function_factory
        or as_factory(seeded_sample_of_targets),
        scoring_function=macro_f1_all_levels,
        postprocessing_function=postprocessing_function,
        metrics_collector=MetricsSpec.full(),
        random_state=0,
        n_jobs=n_jobs,
        storage_path=storage_path,
        group_by=group_by,
    )


def _check_metrics(study: optuna.Study) -> None:
    """Each trial has the metrics of every target, and its value is their mean."""
    metrics = load_metrics(study)
    assert set(metrics["stage"]) == {"raw", "thresholded"}
    assert set(metrics["target"]) == {"macro_all", "macro_foreground", *_CATEGORIES}
    assert set(metrics["fold"]) == {None, *range(_K)}
    overall = metrics.filter(
        pl.col("fold").is_null(),
        stage="thresholded",
        target="macro_all",
    )
    for trial in study.trials:
        levels = overall.filter(trial=trial.number)["value"]
        assert len(levels) == 3
        assert trial.value == pytest.approx(levels.mean())
    means = load_trials(study).select(
        pl.mean_horizontal([f"f1_{level}" for level in LEVELS])
    )
    assert means.to_series().to_list() == pytest.approx(
        [trial.value for trial in study.trials]
    )


def test_a_trial_equals_an_experiment_with_its_seed() -> None:
    study = _search()
    _check_metrics(study)
    for trial in study.trials:
        outcome = KFoldExperiment(
            params=ByTargetParams.init_from(trial),
            dataset=two_target_dataset(),
            extractor_factory=tiny_factory,
            classifier_cls=PerTargetStub,
            k=_K,
            sampling_function_factory=as_factory(seeded_sample_of_targets),
            scoring_function=macro_f1_all_levels,
            postprocessing_function=refine,
            random_state=per_trial_seed(0, 0, 0, trial.number),
        ).run()
        assert trial.value == outcome.score


def test_the_labels_of_a_function_without_on_stage_are_recorded() -> None:
    def refine_only(
        result: PredictedMultiTargetDataset, *, params: ParamsPipeline
    ) -> PredictedMultiTargetDataset:
        return refine(result, params=params)

    recorded = load_metrics(_search(postprocessing_function=refine_only))
    assert recorded.equals(load_metrics(_search()).filter(stage="thresholded"))


def test_two_workers_write_and_resume_a_journal(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    first = _search(num_trials=2, n_jobs=2, storage_path=path)
    values = [trial.value for trial in first.trials]
    assert len(values) == 2
    _ = _search(num_trials=4, n_jobs=2, storage_path=path)
    study = load_study(path)
    assert [trial.value for trial in study.trials[:2]] == values
    assert len(study.trials) == 4
    assert all(trial.state.name == "COMPLETE" for trial in study.trials)
    _check_metrics(study)


def test_a_summary_keeps_the_names_of_targets_and_categories(tmp_path: Path) -> None:
    study = _search()
    summary, trials = tmp_path / "summary.yaml", tmp_path / "trials.csv"
    best = summarize_study(study, summary_file=summary, trials_file=trials)
    switches = {f"{name}-use_quantile_range_filter" for name in _POSTPROCESSED}
    assert switches <= best.keys()
    assert switches <= set(pl.read_csv(trials).columns)
    assert ByTargetParams.from_summary(summary) == ByTargetParams.init_from(
        study.best_trial
    )


def test_a_search_with_shared_trees_on_partly_labeled_groups(tmp_path: Path) -> None:
    dataset = partly_scored_rats(tmp_path)
    assert not dataset.labeled.all()
    study = run_optuna_hyperparameter_search(
        FewTreesParams,
        lambda: dataset,
        lambda params: actor_keypoint_extractor(),
        SharedTreesClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(seeded_sample_of_targets),
        scoring_function=foreground_f1,
        postprocessing_function=without_postprocessing,
        metrics_collector=count_timestamps,
        random_state=0,
    )
    assert study.best_value > 0.8
    counted = load_metrics(study).filter(target="macro_all")["value"]
    assert counted.to_list() == [dataset.num_samples] * 2


# Folds that stay the same in every trial


def _folds_of_trials(group_by: grouping_scope.Actor | None) -> list[list[_Fold]]:
    """The train actors of each fold in the order of the folds, for five trials."""
    train_sides: list[_Fold] = []
    _ = _search(
        num_trials=5,
        group_by=group_by,
        sampling_function_factory=as_factory(recording_sample_of_targets(train_sides)),
    )
    return [train_sides[i : i + _K] for i in range(0, 5 * _K, _K)]


def test_as_many_blocks_as_folds_fix_the_folds_of_every_trial() -> None:
    blocks = folds_as_blocks(two_target_dataset(), _K, random_state=7)
    expected = {
        frozenset(train.actors)
        for train, _ in two_target_dataset().k_fold(_K, random_state=7)
    }
    trials = _folds_of_trials(blocks)
    assert [set(folds) for folds in trials] == [expected] * 5
    assert len({tuple(folds) for folds in trials}) > 1, "the numbers of the folds"
    assert len({frozenset(folds) for folds in _folds_of_trials(None)}) > 1
