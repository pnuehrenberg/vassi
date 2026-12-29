"""Linear (n_jobs=1, single rank) integration test."""

from __future__ import annotations

import math
from pathlib import Path

import optuna
import pytest

from tests._optimization_fixtures import (
    OPTIMUM_PARAMS,
    ConstantClassifier,
    IntParams,
    StubClassifier,
    constant_scorer,
    crowded_individuals,
    objective_postprocessing,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.optimization.experiment import as_factory
from vassi.optimization.helpers import default_category_postprocessing
from vassi.optimization.metrics import MetricsSpec
from vassi.optimization.scoring import (
    macro_f1_all_levels,
    macro_f1_foreground_all_levels,
)
from vassi.optimization.search import load_study, run_optuna_hyperparameter_search


def test_linear_search_runs_three_trials() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=3,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=1,
    )
    assert len(study.trials) == 3
    assert study.best_value is not None
    assert math.isfinite(study.best_value)


def test_linear_search_completes_with_random_state_none() -> None:
    """random_state=None path: completes AND records the auto-derived seed.

    Spec compliance: when ``random_state=None``,
    ``run_optuna_hyperparameter_search`` records the actually-used seed in
    ``study.user_attrs["seed"]`` so later runs can reproduce the result.
    """
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=None,
        n_jobs=1,
    )
    assert len(study.trials) == 2
    assert "seed" in study.user_attrs
    assert isinstance(study.user_attrs["seed"], int)


def test_a_linear_run_records_the_seed_it_was_given() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=constant_scorer,
        random_state=5,
    )
    assert study.user_attrs["seed"] == 5
    assert study.user_attrs["seeds"] == {"0": 5}


def _search_in_one_process(
    num_trials: int,
    *,
    storage_path: Path | None = None,
    study_name: str | None = None,
    resume: bool = True,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=constant_scorer,
        random_state=0,
        storage_path=storage_path,
        study_name=study_name,
        resume=resume,
    )


def test_a_study_in_memory_has_the_given_name() -> None:
    assert _search_in_one_process(1, study_name="given").study_name == "given"


def test_a_search_in_one_process_continues_its_journal(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    first = _search_in_one_process(2, storage_path=path, study_name="given")
    assert len(first.trials) == 2
    assert len(_search_in_one_process(3, storage_path=path).trials) == 3
    stored = load_study(path)
    assert (stored.study_name, len(stored.trials)) == ("given", 3)
    assert "threads_per_worker" not in stored.user_attrs
    again = _search_in_one_process(1, storage_path=path, resume=False)
    assert len(again.trials) == 1


def test_a_dataset_without_annotations_is_refused() -> None:
    message = "dataset has to be an annotated dataset or a function .* got Dataset"
    with pytest.raises(TypeError, match=message):
        _ = run_optuna_hyperparameter_search(
            IntParams,
            crowded_individuals(),  # pyright: ignore[reportArgumentType]
            tiny_factory,
            StubClassifier,
            num_trials=1,
            k=2,
            sampling_function_factory=as_factory(tiny_sampling_fn),
            scoring_function=constant_scorer,
        )


def test_the_search_finds_the_known_optimum() -> None:
    """The search maximizes; verified against an objective with no learning.

    ``objective_postprocessing`` scores exactly 1.0 at one point of
    ``IntParams``' four-point space and lower everywhere else, so the
    expected result is derivable rather than measured. Eight trials with a
    fixed sampler seed reach it; four do not, which is what gives this
    test teeth.
    """
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        ConstantClassifier,
        num_trials=8,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_all_levels,
        postprocessing_function=objective_postprocessing,
        random_state=0,
        n_jobs=1,
    )
    assert study.best_value == pytest.approx(1.0)
    assert study.best_params == OPTIMUM_PARAMS


def test_linear_search_stamps_metrics_on_each_trial() -> None:
    """A configured collector reaches every trial and survives the journal."""
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        postprocessing_function=default_category_postprocessing,
        random_state=0,
        n_jobs=1,
        metrics_collector=MetricsSpec(stages=True, per_category=True),
    )
    for trial in study.trials:
        metrics = trial.user_attrs["metrics"]
        assert isinstance(metrics, dict)
        assert set(metrics) == {"raw", "smoothed", "thresholded"}


def test_no_collector_stamps_nothing() -> None:
    """Without a collector, a trial records no metrics."""
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=constant_scorer,
        random_state=0,
        n_jobs=1,
    )
    assert "metrics" not in study.trials[0].user_attrs
    assert study.trials[0].value == pytest.approx(0.5)
