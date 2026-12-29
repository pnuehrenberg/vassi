"""``same_folds`` of a search: one division into folds for all of its trials."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import optuna
import pytest

from tests._optimization_fixtures import (
    ContinuousParams,
    FoldRecordingSampler,
    PerTargetStub,
    SeededSamplerFactory,
    StubClassifier,
    by_animal,
    folds_as_blocks,
    rare_category_dataset,
    recording_sample_of_targets,
    repeat_trial,
    sample_without_b,
    seeded_sample,
    tiny_dataset_factory,
    tiny_factory,
    train_actors,
    two_target_dataset,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.sampling import BaseExtractor
from vassi.containers.scoping import grouping_scope
from vassi.optimization import (
    MetricsSpec,
    ParamsPipeline,
    SamplingFn,
    SamplingFnFactory,
    as_factory,
    load_metrics,
    load_study,
    macro_f1_all_levels,
    run_optuna_hyperparameter_search,
)
from vassi.optimization._records import StudyRecord, fold_seed_record, pin_records

_K = 2
_SEED = 3


def _search(
    storage_path: Path | None = None,
    *,
    same_folds: bool = True,
    num_trials: int = 4,
    random_state: int | None = _SEED,
    group_by: grouping_scope.Actor | None = None,
    sampling: SamplingFnFactory | None = None,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        ContinuousParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=_K,
        sampling_function_factory=sampling or SeededSamplerFactory(),
        scoring_function=macro_f1_all_levels,
        metrics_collector=MetricsSpec(per_fold=True),
        group_by=group_by,
        same_folds=same_folds,
        random_state=random_state,
        n_jobs=1 if storage_path is None else 2,
        storage_path=storage_path,
    )


@pytest.mark.parametrize("workers", [False, True])
@pytest.mark.parametrize("group_by", [None, by_animal()], ids=["actors", "animals"])
def test_all_trials_have_the_folds_of_the_seed(
    tmp_path: Path, workers: bool, group_by: grouping_scope.Actor | None
) -> None:
    folds = tmp_path / "folds"
    folds.mkdir()
    sampler = FoldRecordingSampler(folds)
    path = tmp_path / "study.log" if workers else None
    study = _search(path, group_by=group_by, sampling=sampler)
    assert study.user_attrs["same_folds"] is True
    assert study.user_attrs["fold_seed"] == _SEED
    assert sampler.recorded() == train_actors([_SEED] * 4, k=_K, group_by=group_by)


def test_the_rows_and_the_models_differ_between_the_trials() -> None:
    draw_seeds: list[int | None] = []

    def recorded(
        dataset: AnnotatedDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
        draw_seeds.append(random_state)
        return seeded_sample(dataset, extractor, random_state=random_state)

    study = _search(sampling=as_factory(recorded))
    assert len(draw_seeds) == len(set(draw_seeds)) == 4 * _K
    assert len({trial.user_attrs["random_state"] for trial in study.trials}) == 4


def test_a_search_without_the_argument_divides_the_actors_anew(tmp_path: Path) -> None:
    sampler = FoldRecordingSampler(tmp_path)
    study = _search(same_folds=False, sampling=sampler)
    assert study.user_attrs["same_folds"] is False
    assert study.user_attrs["fold_seed"] is None
    assert len(set(sampler.recorded())) > _K


def test_the_metrics_per_fold_belong_to_the_shared_folds() -> None:
    study = _search(group_by=by_animal())
    # The steps that load_study describes for a study with a fold_seed.
    blocks = folds_as_blocks(
        tiny_dataset_factory(),
        _K,
        random_state=study.user_attrs["fold_seed"],
        group_by=by_animal(),
    )
    metrics = load_metrics(study).filter(target="macro_all", level="timestamp")
    for trial in study.trials:
        repeated = repeat_trial(
            trial,
            ContinuousParams,
            macro_f1_all_levels,
            metrics_collector=MetricsSpec(per_fold=True),
            group_by=blocks,
        )
        assert repeated.score == trial.value
        rows = metrics.filter(trial=trial.number).drop_nulls("fold").sort("fold")
        level = repeated.metrics["raw"]["timestamp"]
        assert rows["value"].to_list() == [s.macro_all for s in level.per_fold]


def test_the_folds_have_the_required_categories() -> None:
    study = run_optuna_hyperparameter_search(
        ContinuousParams,
        rare_category_dataset,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=3,
        sampling_function_factory=as_factory(sample_without_b),
        scoring_function=macro_f1_all_levels,
        categories=["background", "a"],
        same_folds=True,
        random_state=_SEED,
    )
    assert len(study.trials) == 2


def test_the_trials_over_several_targets_share_their_folds() -> None:
    train_sides: list[frozenset[tuple[int | str, int | str]]] = []
    study = run_optuna_hyperparameter_search(
        ContinuousParams,
        two_target_dataset,
        tiny_factory,
        PerTargetStub,
        num_trials=3,
        k=_K,
        sampling_function_factory=as_factory(recording_sample_of_targets(train_sides)),
        scoring_function=macro_f1_all_levels,
        same_folds=True,
        random_state=_SEED,
    )
    folds = two_target_dataset().k_fold(_K, random_state=_SEED)
    assert len(study.trials) == 3
    assert len(train_sides) == 3 * _K
    assert set(train_sides) == {frozenset(train.actors) for train, _ in folds}


# Resuming


@pytest.mark.parametrize("random_state", [None, 8])
def test_a_resumed_search_has_the_folds_of_the_study(
    tmp_path: Path, random_state: int | None
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, num_trials=2)
    folds = tmp_path / "folds"
    folds.mkdir()
    sampler = FoldRecordingSampler(folds)
    study = _search(path, random_state=random_state, sampling=sampler)
    assert study.user_attrs["seed"] == (random_state or _SEED)
    assert study.user_attrs["fold_seed"] == _SEED
    assert sampler.recorded() == train_actors([_SEED] * 2, k=_K, group_by=None)


@pytest.mark.parametrize("first", [False, True])
def test_a_resumed_study_refuses_the_other_choice(tmp_path: Path, first: bool) -> None:
    path = tmp_path / "study.log"
    recorded = _search(path, same_folds=first, num_trials=2).user_attrs
    message = f"records same_folds {first}, but same_folds is {not first}"
    with pytest.raises(ValueError, match=message):
        _ = _search(path, same_folds=not first)
    assert load_study(path).user_attrs == recorded


def test_a_study_without_a_completed_trial_takes_the_seed_of_the_next_run(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    assert _search(path, num_trials=0).user_attrs["fold_seed"] == _SEED
    study = _search(path, num_trials=2, random_state=8)
    assert study.user_attrs["fold_seed"] == 8


def test_a_trial_fails_if_another_job_records_other_folds_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    studies: list[optuna.Study] = []

    def record(study: optuna.Study, records: list[StudyRecord]) -> None:
        pin_records(study, records)
        studies.append(study)

    def sampling_of_a_slow_trial(params: ParamsPipeline) -> SamplingFn:
        del params
        pin_records(studies[0], [fold_seed_record(8)])
        return seeded_sample

    monkeypatch.setattr("vassi.optimization.search.pin_records", record)
    with pytest.raises(ValueError, match="fold seed 8, but .* seed 3.*one at a time"):
        _ = _search(sampling=sampling_of_a_slow_trial)
