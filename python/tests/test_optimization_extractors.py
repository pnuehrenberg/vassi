"""A search over the number of neighbors toward which features are computed."""

from __future__ import annotations

from collections.abc import Callable
from typing import override

import optuna

from tests._optimization_fixtures import (
    PerTargetStub,
    StubClassifier,
    close_to,
    crowded_individuals,
    seeded_sample,
    seeded_sample_of_targets,
    tiny_kernel_extractor,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.sampling import (
    BaseExtractor,
    CombinedExtractor,
    KernelExtractor,
    NeighborExtractor,
)
from vassi.containers.scoping import grouping_scope
from vassi.optimization import (
    ParameterSpace,
    ParamsPipeline,
    SamplingFnFactory,
    as_factory,
    macro_f1_timestamp,
    run_optuna_hyperparameter_search,
    without_postprocessing,
)
from vassi.optimization.distributed import per_trial_seed
from vassi.postural_features.expressions.temporal import Point

_K = 2
# Two blocks for two folds: every trial has the same folds.
_GROUPS_OF_FOLDS = grouping_scope.Group({0: 0, 1: 0, 2: 1, 3: 1})


class NeighborParams(ParamsPipeline):
    num_neighbors: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("balance_sample_weights", True)
        space.assign("use_sliding_window_features", False)
        _ = space.suggest_int("num_neighbors", 1, 2)


def with_neighbors(num_neighbors: int) -> BaseExtractor:
    own = Point("actor_pose", 2).flatten().compile()
    return CombinedExtractor(
        {
            "own": KernelExtractor(own, {"keypoints": "actor_pose"}),
            "nearest": NeighborExtractor(
                tiny_kernel_extractor(), keypoint_key="keypoints", k=num_neighbors
            ),
        }
    )


def extractor_factory(params: ParamsPipeline) -> BaseExtractor:
    assert isinstance(params, NeighborParams)
    return with_neighbors(params.num_neighbors)


def in_company_and_close() -> MultiTargetDataset:
    """One target depends on the second nearest neighbor, the other on the nearest."""
    dataset = crowded_individuals()
    return dataset.with_annotations(
        {
            "company": close_to(dataset, "in company", 1, 6.0),
            "contact": close_to(dataset, "close", 0, 3.0),
        },
        category_config={
            "company": CategoryConfig(["background", "in company"], "background"),
            "contact": CategoryConfig(["background", "close"], "background"),
        },
    )


def in_company() -> AnnotatedDataset:
    return in_company_and_close().target("company")


def _search(
    dataset_factory: Callable[[], AnnotatedDataset] | Callable[[], MultiTargetDataset],
    classifier_cls: type[StubClassifier | PerTargetStub],
    sampling_function_factory: SamplingFnFactory,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        NeighborParams,
        dataset_factory,
        extractor_factory,
        classifier_cls,
        num_trials=6,
        k=_K,
        sampling_function_factory=sampling_function_factory,
        scoring_function=macro_f1_timestamp,
        postprocessing_function=without_postprocessing,
        group_by=_GROUPS_OF_FOLDS,
        random_state=0,
    )


def _check(
    study: optuna.Study,
    predicted: AnnotatedPredictedDataset | PredictedMultiTargetDataset,
) -> None:
    """Two neighbors are better than one, and ``predicted`` has the best value."""
    best: dict[int, float] = {}
    for trial in study.trials:
        assert trial.value is not None
        number = trial.params["num_neighbors"]
        best[number] = max(trial.value, best.get(number, 0.0))
    assert best[2] > best[1]
    assert study.best_params == {"num_neighbors": 2}
    assert study.best_value == macro_f1_timestamp(predicted.discretize())


def _seed_of_the_best_trial(study: optuna.Study) -> int:
    return per_trial_seed(0, 0, 0, study.best_trial.number)


def test_a_search_chooses_the_number_of_neighbors() -> None:
    study = _search(in_company, StubClassifier, as_factory(seeded_sample))
    predicted = in_company().k_fold_predict(
        _K,
        StubClassifier(),
        with_neighbors(2),
        seeded_sample,
        group_by=_GROUPS_OF_FOLDS,
        random_state=_seed_of_the_best_trial(study),
    )
    _check(study, predicted)


def test_a_search_for_several_targets_chooses_the_number_of_neighbors() -> None:
    study = _search(
        in_company_and_close, PerTargetStub, as_factory(seeded_sample_of_targets)
    )
    predicted = in_company_and_close().k_fold_predict(
        _K,
        PerTargetStub(),
        with_neighbors(2),
        seeded_sample_of_targets,
        group_by=_GROUPS_OF_FOLDS,
        random_state=_seed_of_the_best_trial(study),
    )
    _check(study, predicted)
