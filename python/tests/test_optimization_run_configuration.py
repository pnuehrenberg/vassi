"""What a run records about the configuration it ran under.

A study read back long after the run answers for the sampler that proposed
its trials, and for the thread budget its workers ran under, only where the
run wrote them into ``study.user_attrs``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import optuna
import pytest
import yaml
from optuna.samplers import TPESampler

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.optimization.distributed import resolve_threads_per_worker
from vassi.optimization.experiment import as_factory
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import (
    _sampler_startup_trials,  # pyright: ignore[reportPrivateUsage]  # tests own the contract
    load_study,
    run_optuna_hyperparameter_search,
    summarize_study,
)


def _linear_run() -> optuna.Study:
    """Run every trial in this process, against an in-memory study."""
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=1,
    )


def _parallel_run(
    storage_path: Path | None = None, threads_per_worker: int | None = None
) -> optuna.Study:
    """Run two spawned workers against a journal."""
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        threads_per_worker=threads_per_worker,
        storage_path=storage_path,
        study_name=None if storage_path is None else "recorded-configuration",
    )


# -- the sampler ------------------------------------------------------------


def test_a_linear_run_names_the_sampler_that_proposed_its_trials() -> None:
    study = _linear_run()
    assert study.user_attrs["sampler"] == TPESampler.__qualname__


def test_a_journal_backed_run_names_its_sampler() -> None:
    """A journal records trials and never the sampler that proposed them."""
    study = _parallel_run()
    assert study.user_attrs["sampler"] == TPESampler.__qualname__


def test_the_recorded_startup_count_is_the_one_the_sampler_holds() -> None:
    """The count decides how many proposals precede the modeled search space."""
    expected = _sampler_startup_trials(TPESampler())
    assert isinstance(expected, int)
    assert expected > 0
    assert _linear_run().user_attrs["sampler_n_startup_trials"] == expected


def test_the_recorded_sampler_reaches_the_summary(tmp_path: Path) -> None:
    """``summarize_study`` writes the study's user attributes, all of them."""
    summary_file = tmp_path / "summary.yaml"
    _ = summarize_study(
        _linear_run(),
        summary_file=summary_file,
        trials_file=tmp_path / "trials.csv",
    )
    summary = yaml.safe_load(summary_file.read_text())
    assert summary["sampler"] == TPESampler.__qualname__
    assert summary["sampler_n_startup_trials"] == _sampler_startup_trials(TPESampler())


# -- the thread budget ------------------------------------------------------


def test_a_parallel_run_records_the_budget_it_was_given() -> None:
    assert _parallel_run(threads_per_worker=1).user_attrs["threads_per_worker"] == 1


def test_a_parallel_run_records_the_budget_it_derived() -> None:
    """The default divides the rank's allocation, so only the record reports it."""
    study = _parallel_run()
    assert study.user_attrs["threads_per_worker"] == resolve_threads_per_worker(2, None)


def test_a_run_that_spawned_no_worker_records_no_budget() -> None:
    """Linear mode runs its trials in the rank's own process, opening no pool."""
    assert "threads_per_worker" not in _linear_run().user_attrs


def test_a_rank_names_itself_in_its_pool_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The search hands the pool the rank it runs on."""
    with caplog.at_level(logging.INFO, logger="vassi.optimization.distributed"):
        _ = _parallel_run(threads_per_worker=2)
    assert "rank 0: starting 2 worker processes, 2 threads each" in caplog.text


def test_both_recordings_survive_to_disk(tmp_path: Path) -> None:
    """The reader this exists for opens the journal a run left behind."""
    storage_path = tmp_path / "study.log"
    _ = _parallel_run(storage_path, threads_per_worker=2)
    reopened = load_study(storage_path)
    assert reopened.user_attrs["sampler"] == TPESampler.__qualname__
    assert reopened.user_attrs["sampler_n_startup_trials"] == _sampler_startup_trials(
        TPESampler()
    )
    assert reopened.user_attrs["threads_per_worker"] == 2
