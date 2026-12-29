"""Which seed a resumed search runs under, and what it proposes with it."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import optuna
import pytest

from tests._optimization_fixtures import (
    ContinuousParams,
    SeededSamplerFactory,
    SeedRecordingCollector,
    StubClassifier,
    recorded_trial_seed,
    recorded_trial_seeds,
    tiny_dataset_factory,
    tiny_factory,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.optimization import (
    ScoringFn,
    load_study,
    macro_f1_timestamp,
    run_optuna_hyperparameter_search,
)
from vassi.optimization.distributed import per_trial_seed


def _search(
    storage_path: Path,
    *,
    num_trials: int,
    random_state: int | None,
    scoring_function: ScoringFn = macro_f1_timestamp,
    n_jobs: int = 1,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        ContinuousParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=scoring_function,
        random_state=random_state,
        n_jobs=n_jobs,
        storage_path=storage_path,
        metrics_collector=SeedRecordingCollector(),
    )


class _InterruptedInTrial:
    """A scorer that fails once, as a job killed in its ``trial``-th trial does.

    The first call is that of the test run.
    """

    __name__: str = "interrupted_in_trial"

    def __init__(self, trial: int) -> None:
        self.trial: int = trial
        self.calls: int = 0

    def __call__(self, result: AnnotatedPredictedDataset, /) -> float:
        del result
        self.calls += 1
        if self.calls == self.trial + 1:
            raise KeyboardInterrupt
        return 0.5


def _interrupted_then_resumed(
    path: Path, *, trial: int, num_trials: int, random_state: int | None
) -> optuna.Study:
    search = partial(
        _search,
        path,
        num_trials=num_trials,
        random_state=random_state,
        scoring_function=_InterruptedInTrial(trial),
    )
    with pytest.raises(KeyboardInterrupt):
        _ = search()
    return search()


def _weights(study: optuna.Study) -> list[float]:
    return [float(trial.params["weight"]) for trial in study.trials]


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_resumed_search_proposes_new_points(tmp_path: Path, n_jobs: int) -> None:
    path = tmp_path / "study.log"
    first = _weights(_search(path, num_trials=3, random_state=1, n_jobs=n_jobs))
    both = _weights(_search(path, num_trials=6, random_state=1, n_jobs=n_jobs))
    assert both[:3] == first
    assert len(set(both)) == 6


@pytest.mark.parametrize("trial", [1, 3])
def test_a_trial_without_a_score_counts_as_proposed(tmp_path: Path, trial: int) -> None:
    """The interrupted trial is proposed once, also where it is the only one."""
    study = _interrupted_then_resumed(
        tmp_path / "study.log", trial=trial, num_trials=4, random_state=1
    )
    assert len(study.trials) == 5
    assert len(set(_weights(study))) == 5


def test_an_interrupted_run_continues_under_the_seed_it_drew(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    study = _interrupted_then_resumed(path, trial=3, num_trials=4, random_state=None)
    seed = study.user_attrs["seed"]
    assert study.user_attrs["seeds"] == {"0": seed}
    completed = [trial for trial in study.trials if trial.value is not None]
    assert [trial.number for trial in completed] == [0, 1, 3, 4]
    for trial in completed:
        assert recorded_trial_seed(trial) == per_trial_seed(seed, 0, 0, trial.number)


def test_a_resume_without_a_seed_keeps_the_one_passed_before(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, num_trials=1, random_state=5)
    study = _search(path, num_trials=3, random_state=None)
    assert study.user_attrs["seed"] == 5
    assert study.user_attrs["seeds"] == {"0": 5}
    assert recorded_trial_seeds(study) == {
        number: per_trial_seed(5, 0, 0, number) for number in range(3)
    }


def test_a_new_seed_is_recorded_from_its_first_trial_on(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, num_trials=1, random_state=5)
    _ = _search(path, num_trials=3, random_state=7)
    study = _search(path, num_trials=4, random_state=None)
    assert study.user_attrs["seed"] == 7
    assert study.user_attrs["seeds"] == {"0": 5, "1": 7}
    seeds = [5, 7, 7, 7]
    assert recorded_trial_seeds(study) == {
        number: per_trial_seed(seed, 0, 0, number) for number, seed in enumerate(seeds)
    }


def test_a_run_without_trials_records_no_seed(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, num_trials=1, random_state=5)
    study = _search(path, num_trials=1, random_state=7)
    assert study.user_attrs["seed"] == 5
    assert study.user_attrs["seeds"] == {"0": 5}


def test_a_seed_recorded_without_its_trials_is_reused(tmp_path: Path) -> None:
    """Nothing is claimed about trials whose seed the journal does not name."""
    path = tmp_path / "study.log"
    _ = _search(path, num_trials=1, random_state=5)
    load_study(path).set_user_attr("seeds", {})
    study = _search(path, num_trials=3, random_state=None)
    assert study.user_attrs["seed"] == 5
    assert study.user_attrs["seeds"] == {"1": 5}
