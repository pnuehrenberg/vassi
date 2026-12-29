"""The trials of a search with one seed, for the arguments that have a default.

The numbers were recorded once. An argument that is left out must not change
them.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import optuna
import pytest

from tests._optimization_fixtures import (
    Actors,
    ContinuousParams,
    FoldRecordingSampler,
    PerTargetStub,
    RankOfTwo,
    StubClassifier,
    by_animal,
    seeded_sample_of_targets,
    tiny_dataset_factory,
    tiny_factory,
    two_target_dataset,
)
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.scoping import grouping_scope
from vassi.optimization import (
    as_factory,
    macro_f1_all_levels,
    run_optuna_hyperparameter_search,
)

_SEED = 7
_WEIGHTS = [
    0.9779895119966027,
    0.49988250082555996,
    0.28814559930799355,
    0.024899227550348013,
]
_WEIGHTS_OF_A_WORKER = [
    0.4952267071390841,
    0.21069959903339353,
    0.6803258479868048,
    0.556058665578898,
]
_VALUES = [
    0.44347445613007125,
    0.4339743124802804,
    0.534901667303278,
    0.5118859749495196,
]
_FOLDS: list[Actors] = [
    ((0, 0), (0, 1), (1, 0)),
    ((0, 0), (0, 1), (2, 0)),
    ((0, 0), (1, 0), (2, 1)),
    ((0, 0), (1, 1), (2, 0)),
    ((0, 1), (1, 0), (2, 1)),
    ((0, 1), (1, 1), (2, 0)),
    ((1, 0), (1, 1), (2, 1)),
    ((1, 1), (2, 0), (2, 1)),
]
_VALUES_BY_ANIMAL = [
    0.4419680116894549,
    0.46645083441189583,
    0.4553112469054454,
    0.4962933630466444,
]
_FOLDS_BY_ANIMAL: list[Actors] = [
    ((0, 0), (0, 1), (1, 1), (2, 0)),
    ((0, 0), (0, 1), (1, 1), (2, 0)),
    ((0, 0), (1, 0), (1, 1), (2, 1)),
    ((0, 0), (1, 1)),
    ((0, 1), (1, 0), (2, 0), (2, 1)),
    ((0, 1), (2, 0)),
    ((1, 0), (2, 1)),
    ((1, 0), (2, 1)),
]


def _weights(study: optuna.Study) -> list[float]:
    return [trial.params["weight"] for trial in study.trials]


def _values(study: optuna.Study) -> list[float | None]:
    return [trial.value for trial in study.trials]


def _search(
    directory: Path,
    *,
    dataset: AnnotatedDataset | Callable[[], AnnotatedDataset] = tiny_dataset_factory,
    num_trials: int = 4,
    group_by: grouping_scope.Actor | None = None,
    storage_path: Path | None = None,
) -> tuple[optuna.Study, list[Actors]]:
    sampler = FoldRecordingSampler(directory)
    study = run_optuna_hyperparameter_search(
        ContinuousParams,
        dataset,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=sampler,
        scoring_function=macro_f1_all_levels,
        random_state=_SEED,
        group_by=group_by,
        storage_path=storage_path,
    )
    return study, sampler.recorded()


def test_a_search_in_one_process(tmp_path: Path) -> None:
    study, folds = _search(tmp_path)
    assert _weights(study) == pytest.approx(_WEIGHTS, rel=1e-12)
    assert _values(study) == pytest.approx(_VALUES, rel=1e-12)
    assert folds == _FOLDS


def test_the_dataset_itself_gives_the_trials_of_its_function(tmp_path: Path) -> None:
    study, folds = _search(tmp_path, dataset=tiny_dataset_factory())
    assert _values(study) == pytest.approx(_VALUES, rel=1e-12)
    assert folds == _FOLDS


def test_a_search_with_a_grouping(tmp_path: Path) -> None:
    study, folds = _search(tmp_path, group_by=by_animal())
    assert _weights(study) == pytest.approx(_WEIGHTS, rel=1e-12)
    assert _values(study) == pytest.approx(_VALUES_BY_ANIMAL, rel=1e-12)
    assert folds == _FOLDS_BY_ANIMAL


@pytest.mark.parametrize(
    ("ranks", "weights"), [(1, _WEIGHTS), (2, _WEIGHTS_OF_A_WORKER)]
)
def test_the_trials_of_one_rank_with_a_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranks: int, weights: list[float]
) -> None:
    monkeypatch.setattr(
        "vassi.optimization.search.Environment", lambda: RankOfTwo(size=ranks)
    )
    folds_directory = tmp_path / "folds"
    folds_directory.mkdir()
    study, folds = _search(
        folds_directory, num_trials=4 * ranks, storage_path=tmp_path / "study.log"
    )
    assert _weights(study) == pytest.approx(weights, rel=1e-12)
    assert _values(study) == pytest.approx(_VALUES, rel=1e-12)
    assert folds == _FOLDS


@pytest.mark.parametrize("dataset", [two_target_dataset, two_target_dataset()])
def test_a_search_over_several_targets(
    dataset: MultiTargetDataset | Callable[[], MultiTargetDataset],
) -> None:
    study = run_optuna_hyperparameter_search(
        ContinuousParams,
        dataset,
        tiny_factory,
        PerTargetStub,
        num_trials=3,
        k=2,
        sampling_function_factory=as_factory(seeded_sample_of_targets),
        scoring_function=macro_f1_all_levels,
        random_state=_SEED,
    )
    assert _weights(study) == pytest.approx(_WEIGHTS[:3], rel=1e-12)
    assert _values(study) == pytest.approx(
        [0.35755158216872995, 0.4137627222549023, 0.4127240371911615], rel=1e-12
    )
