"""Local-parallel (n_jobs=2, single rank) integration test.

This is a "tiny setup" integration test: it verifies the orchestration
machinery (spawn-based worker pool, journal storage, dataset_factory
re-materialization in workers) wires up correctly. It is NOT an
"optimization actually works" test; the StubClassifier learns trivial
means and the search only needs to complete.
"""

from __future__ import annotations

import multiprocessing
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping
from functools import partial
from multiprocessing.connection import wait
from pathlib import Path
from typing import override

import pytest
from optuna.storages.journal import JournalFileOpenLock
from optuna.trial import TrialState

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    WindowParams,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.sampling import KernelExtractor
from vassi.optimization._workers import workers_end_with_an_error
from vassi.optimization.distributed import limited_process_pool
from vassi.optimization.experiment import ExtractorFactory, as_factory
from vassi.optimization.metrics import MetricsSpec
from vassi.optimization.pipeline import PARAM_DEFAULTS, ParamsPipeline
from vassi.optimization.scoring import ScoringFn, macro_f1_foreground_all_levels
from vassi.optimization.search import load_study, run_optuna_hyperparameter_search


def test_local_parallel_search_runs_n_trials() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=4,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
    )
    assert len(study.trials) == 4


def test_local_parallel_search_with_custom_storage_path(tmp_path: Path) -> None:
    storage_path = tmp_path / "study.log"
    study = run_optuna_hyperparameter_search(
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
        storage_path=storage_path,
        study_name="custom-name",
    )
    assert len(study.trials) == 2
    assert storage_path.exists()


def _failing_scorer(_result: AnnotatedPredictedDataset) -> float:
    raise RuntimeError("scoring exploded")


def test_local_parallel_worker_exception_surfaces() -> None:
    """An exception in a worker propagates to the caller.

    With the spawn-based ``ProcessPoolExecutor``, the worker's
    ``RuntimeError`` is re-raised by ``Future.result()`` in the parent.
    """
    with pytest.raises(RuntimeError, match="scoring exploded"):
        _ = run_optuna_hyperparameter_search(
            IntParams,
            tiny_dataset_factory,
            tiny_factory,
            StubClassifier,
            num_trials=2,
            k=2,
            sampling_function_factory=as_factory(tiny_sampling_fn),
            scoring_function=_failing_scorer,
            random_state=0,
            n_jobs=2,
        )


def test_resume_true_reaches_the_completed_trial_target(tmp_path: Path) -> None:
    """``resume=True`` (the default) runs only the completed-trial shortfall."""
    storage_path = tmp_path / "study.log"
    _ = run_optuna_hyperparameter_search(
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
        storage_path=storage_path,
        study_name="resume-true",
    )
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
        n_jobs=2,
        storage_path=storage_path,
        study_name="resume-true",
    )
    assert len(study.trials) == 3


def test_resume_false_nukes_stale_journal(tmp_path: Path) -> None:
    """``resume=False`` deletes the prior journal so the new study starts empty."""
    storage_path = tmp_path / "study.log"
    _ = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=4,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        storage_path=storage_path,
        study_name="resume-false",
    )
    study = run_optuna_hyperparameter_search(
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
        storage_path=storage_path,
        study_name="resume-false",
        resume=False,
    )
    # Fresh start: only the second run's trials are present.
    assert len(study.trials) == 2


def test_n_jobs_minus_one_resolves(tmp_path: Path) -> None:
    """n_jobs=-1 must resolve to a positive worker count and run successfully."""
    storage_path = tmp_path / "study.log"
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=-1,
        storage_path=storage_path,
    )
    assert len(study.trials) == 2


def test_metrics_cross_the_process_boundary(tmp_path: Path) -> None:
    """A spawned worker writes the attribute; the study must see it."""
    study = run_optuna_hyperparameter_search(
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
        storage_path=tmp_path / "study.log",
        study_name="metrics-spawn",
        metrics_collector=MetricsSpec.full(),
    )
    assert study.trials
    for trial in study.trials:
        assert trial.user_attrs["metrics"]


def test_workers_sample_from_the_bounds_the_caller_assigned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assigned at run time, as a notebook or a ``main`` function does."""
    bounds = PARAM_DEFAULTS.aggregator.window_size
    monkeypatch.setattr(bounds, "min", 101)
    monkeypatch.setattr(bounds, "max", 121)
    study = run_optuna_hyperparameter_search(
        WindowParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=4,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
    )
    windows = [trial.params["window_size"] for trial in study.trials]
    assert len(windows) == 4
    assert min(windows) >= 101


def _search_with(
    extractor_factory: ExtractorFactory = tiny_factory,
    *,
    dataset: AnnotatedDataset | Callable[[], AnnotatedDataset] = tiny_dataset_factory,
    params_cls: type[ParamsPipeline] = IntParams,
    scoring_function: ScoringFn = macro_f1_foreground_all_levels,
    n_jobs: int = 2,
    threads_per_worker: int | None = None,
    storage_path: Path | None = None,
    resume: bool = True,
) -> None:
    _ = run_optuna_hyperparameter_search(
        params_cls,
        dataset,
        extractor_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=scoring_function,
        random_state=0,
        n_jobs=n_jobs,
        threads_per_worker=threads_per_worker,
        storage_path=storage_path,
        resume=resume,
    )


class _FactoryWithSocket:
    """An extractor factory that only the serializer of a pool can send."""

    def __init__(self, connection: socket.socket) -> None:
        self.connection: socket.socket = connection

    def __call__(self, params: ParamsPipeline) -> KernelExtractor:
        assert self.connection.fileno() >= 0
        return tiny_factory(params)


def test_an_open_socket_is_sent_to_the_workers() -> None:
    with socket.socket() as connection:
        _search_with(_FactoryWithSocket(connection))


def test_a_bound_that_cannot_be_sent_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    choices = dict.fromkeys(PARAM_DEFAULTS.aggregator.preset_choices).keys()
    monkeypatch.setattr(PARAM_DEFAULTS.aggregator, "preset_choices", choices)
    with pytest.raises(TypeError, match="PARAM_DEFAULTS.*dict_keys") as error:
        _search_with(tiny_factory)
    assert "top level" not in str(error.value)


def test_an_argument_that_cannot_be_sent_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raised before a pool opens: one that fails to send a task may never exit."""

    def no_pool(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("a pool was opened")

    monkeypatch.setattr("vassi.optimization.search.limited_process_pool", no_pool)
    with pytest.raises(TypeError, match="extractor_factory.*lambda") as error:
        _search_with(lambda params: tiny_factory(params))
    assert "PARAM_DEFAULTS" not in str(error.value)


def test_workers_need_a_function_that_loads_the_dataset() -> None:
    message = (
        "dataset is an annotated dataset, which cannot be sent to a worker process.*"
        "    def load_dataset"
    )
    with pytest.raises(TypeError, match=f"(?s){message}"):
        _search_with(dataset=tiny_dataset_factory())


def _finished_journal(tmp_path: Path) -> Path:
    path = tmp_path / "study.log"
    _search_with(tiny_factory, storage_path=path)
    return path


@pytest.mark.parametrize(
    ("restart", "error"),
    [
        (partial(_search_with, lambda params: tiny_factory(params)), TypeError),
        (partial(_search_with, scoring_function=lambda result: 0.5), ValueError),
        (partial(_search_with, threads_per_worker=0), ValueError),
        (partial(_search_with, dataset=tiny_dataset_factory()), TypeError),
    ],
)
def test_a_wrong_argument_does_not_cost_the_old_journal(
    tmp_path: Path, restart: Callable[..., None], error: type[Exception]
) -> None:
    path = _finished_journal(tmp_path)
    finished = path.read_bytes()
    with pytest.raises(error):
        restart(storage_path=path, resume=False)
    assert path.read_bytes() == finished


def test_more_workers_than_windows_allows_do_not_cost_the_old_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _finished_journal(tmp_path)
    finished = path.read_bytes()
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="61"):
        _search_with(n_jobs=62, storage_path=path, resume=False)
    assert path.read_bytes() == finished


def test_a_finished_study_opens_whatever_the_workers_could_not_receive(
    tmp_path: Path,
) -> None:
    path = _finished_journal(tmp_path)
    _search_with(lambda params: tiny_factory(params), storage_path=path)


# == an error in one of two workers ==


def _journal_in(folder: Path) -> Path:
    return folder / "study.log"


def _is_first(folder: Path) -> bool:
    """Return whether the other worker has not called this function yet."""
    try:
        (folder / "first").mkdir()
    except FileExistsError:
        return False
    return True


def _wait_for(mark: Path) -> None:
    end = time.monotonic() + 60
    while not mark.exists():
        if time.monotonic() > end:
            raise TimeoutError(mark)
        time.sleep(0.01)


def _load_one_later(folder: Path) -> AnnotatedDataset:
    if not _is_first(folder):
        _wait_for(folder / "next search")
    return tiny_dataset_factory()


def _load_during_a_write(folder: Path) -> AnnotatedDataset:
    """Fail in one worker while the other one has locked the journal."""
    if not _is_first(folder):
        _wait_for(folder / "locked")
        raise RuntimeError("a typo")
    lock = JournalFileOpenLock(str(_journal_in(folder)))
    _ = lock.acquire()
    (folder / "locked").touch()
    time.sleep(1)
    lock.release()
    return tiny_dataset_factory()


def _fail(params: ParamsPipeline) -> KernelExtractor:
    del params
    raise RuntimeError("a typo")


def _fail_during_a_trial(folder: Path, params: ParamsPipeline) -> KernelExtractor:
    """Fail in one worker while the other one runs a long trial."""
    if not _is_first(folder):
        return _fail(params)
    _wait_for(folder / "next search")
    return tiny_factory(params)


def _search_with_an_error(
    folder: Path,
    extractor_factory: ExtractorFactory = tiny_factory,
    dataset: Callable[[], AnnotatedDataset] = tiny_dataset_factory,
) -> None:
    with pytest.raises(RuntimeError, match="a typo"):
        _search_with(
            extractor_factory, dataset=dataset, storage_path=_journal_in(folder)
        )


_ERRORS: Mapping[str, Callable[[Path], None]] = {
    "while the other loads the data": lambda folder: _search_with_an_error(
        folder, _fail, partial(_load_one_later, folder)
    ),
    "while the other runs a trial": lambda folder: _search_with_an_error(
        folder, partial(_fail_during_a_trial, folder)
    ),
}


def _outlast_the_workers(folder: Path, params: ParamsPipeline) -> KernelExtractor:
    """Let the other workers continue, and return after all of them have ended."""
    (folder / "next search").touch()
    for worker in multiprocessing.active_children():
        worker.join()
    return tiny_factory(params)


def _states_in(folder: Path) -> list[TrialState]:
    return sorted(trial.state for trial in load_study(_journal_in(folder)).trials)


@pytest.mark.parametrize("fail", _ERRORS.values(), ids=_ERRORS)
def test_a_failed_search_does_not_write_to_the_journal_of_the_next_one(
    tmp_path: Path, fail: Callable[[Path], None]
) -> None:
    fail(tmp_path)
    _search_with(
        partial(_outlast_the_workers, tmp_path),
        n_jobs=1,
        storage_path=_journal_in(tmp_path),
        resume=False,
    )
    # A second study in the journal is an error here.
    assert _states_in(tmp_path) == [TrialState.COMPLETE] * 2


def test_the_next_search_replaces_a_trial_that_an_error_has_ended(
    tmp_path: Path,
) -> None:
    _search_with_an_error(tmp_path, partial(_fail_during_a_trial, tmp_path))
    assert _states_in(tmp_path) == [TrialState.RUNNING, TrialState.FAIL]
    _search_with(
        partial(_outlast_the_workers, tmp_path),
        n_jobs=1,
        storage_path=_journal_in(tmp_path),
    )
    completed = [TrialState.COMPLETE] * 2
    assert _states_in(tmp_path) == [TrialState.RUNNING, *completed, TrialState.FAIL]


class _FailingLock(JournalFileOpenLock):
    """A lock that cannot be acquired, for example in a folder without write access."""

    def __init__(self, error: BaseException) -> None:
        super().__init__("study.log")
        self._error: BaseException = error

    @override
    def acquire(self) -> bool:
        raise self._error


@pytest.mark.parametrize(
    ("error", "of_lock", "raised"),
    [
        (RuntimeError, None, RuntimeError),
        (KeyboardInterrupt, None, KeyboardInterrupt),
        (RuntimeError, PermissionError, RuntimeError),
        (RuntimeError, KeyboardInterrupt, KeyboardInterrupt),
    ],
)
def test_all_errors_end_the_workers(
    tmp_path: Path,
    error: type[BaseException],
    of_lock: type[BaseException] | None,
    raised: type[BaseException],
) -> None:
    path = _journal_in(tmp_path)
    lock = _FailingLock(of_lock()) if of_lock else JournalFileOpenLock(str(path))
    with limited_process_pool(1, threads_per_worker=1) as pool:
        _ = pool.submit(time.sleep, 60)
        workers = multiprocessing.active_children()
        assert workers
        with pytest.raises(raised), workers_end_with_an_error(pool, lock):
            raise error
        # `is_alive` can still be true if the pool has collected the worker first.
        assert len(wait([worker.sentinel for worker in workers], 0)) == len(workers)


def test_a_worker_is_not_ended_during_a_write(tmp_path: Path) -> None:
    """Its lock would stay, and every other process would wait for it."""
    _search_with_an_error(tmp_path, dataset=partial(_load_during_a_write, tmp_path))
    assert not os.path.lexists(f"{_journal_in(tmp_path)}.lock")
