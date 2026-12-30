"""Local-parallel (n_jobs=2, single rank) integration test.

This is a "tiny setup" integration test: it verifies the orchestration
machinery (spawn-based worker pool, journal storage, dataset_factory
re-materialization in workers) wires up correctly. It is NOT an
"optimization actually works" test; the StubClassifier learns trivial
means and the search only needs to complete.
"""

from __future__ import annotations

import socket
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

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
from vassi.optimization.experiment import ExtractorFactory, as_factory
from vassi.optimization.metrics import MetricsSpec
from vassi.optimization.pipeline import PARAM_DEFAULTS, ParamsPipeline
from vassi.optimization.scoring import ScoringFn, macro_f1_foreground_all_levels
from vassi.optimization.search import run_optuna_hyperparameter_search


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
