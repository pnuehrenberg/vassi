"""``num_trials`` is the completed-trial count to reach, not a budget to add."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.optimization.experiment import as_factory
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import (
    _completed_trials,  # pyright: ignore[reportPrivateUsage]
    run_optuna_hyperparameter_search,
)


def _study_with(states: list[optuna.trial.TrialState]) -> optuna.Study:
    """An in-memory study holding one trial per requested state.

    ``create_trial`` rejects a value on a FAIL or RUNNING trial, so only
    COMPLETE trials carry one.
    """
    study = optuna.create_study(direction="maximize")
    for state in states:
        if state == optuna.trial.TrialState.COMPLETE:
            study.add_trial(optuna.trial.create_trial(value=0.0, state=state))
        else:
            study.add_trial(optuna.trial.create_trial(state=state))
    return study


@pytest.mark.parametrize("completed", [0, 1, 5])
def test_completed_trials_counts_only_complete(completed: int) -> None:
    study = _study_with([optuna.trial.TrialState.COMPLETE] * completed)
    assert _completed_trials(study) == completed


def test_completed_trials_ignores_failed_and_running() -> None:
    """A job killed at the wall leaves RUNNING trials that produced nothing."""
    study = _study_with(
        [
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.RUNNING,
        ]
    )
    assert _completed_trials(study) == 1


def _search(tmp_path: Path, num_trials: int) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        storage_path=tmp_path / "study.log",
        study_name="resume-target",
    )


def test_resume_at_the_target_runs_nothing_further(tmp_path: Path) -> None:
    _ = _search(tmp_path, num_trials=3)
    study = _search(tmp_path, num_trials=3)
    assert len(study.trials) == 3


def test_resume_past_the_target_does_not_delete_trials(tmp_path: Path) -> None:
    _ = _search(tmp_path, num_trials=4)
    study = _search(tmp_path, num_trials=2)
    assert len(study.trials) == 4
