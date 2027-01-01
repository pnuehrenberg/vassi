"""Run a hyperparameter search with Optuna and read its results.

:func:`~vassi.optimization.run_optuna_hyperparameter_search` runs the search and
returns the study, the `Optuna <https://optuna.org>`__ object that contains all
trials. :func:`~vassi.optimization.load_trials` returns a table of the trials with
their scores and parameters, and :func:`~vassi.optimization.load_metrics` one of
all recorded metrics. :func:`~vassi.optimization.summarize_study` writes the trials
and the best parameters to two files, and :func:`~vassi.optimization.load_study`
opens a stored study in a later session.

With a ``storage_path``, the trials are written to a journal, the file in which
Optuna stores a study. Without one, the returned study is in memory. Several
workers or MPI ranks, the processes that ``mpiexec`` starts, then share a journal
in a temporary file. It is copied into memory at the end.

Two kinds of seeds are derived from the seed of a run:

- Each sampler has a seed. The sampler is the part of Optuna that proposes the
  parameters of a trial. A new search in a single process has one sampler, which
  gets the seed of the run itself. If the search has several workers or ranks, or
  continues a study, each process that runs trials creates a sampler, because a
  journal stores the trials but not the sampler that proposed them.
  :func:`~vassi.optimization.distributed.per_worker_sampler_seed` derives its
  seed from the seed of the run, the rank and index of the worker, and the
  number of trials that the study contained when the run started. Two workers
  of one run have different seeds, and so do two runs of one worker. A proposal
  depends on the seed and on the trials that the study contains. A second
  search with the same seed proposes the same parameters if each of the two runs
  in a single process and does not continue a study. This requires that the
  functions of the caller and the classifier do not use other random numbers.
  If several workers or ranks write one journal, their speed decides which
  trials each proposal is based on. The proposals and the best trial can then
  differ between two searches.
- Each trial has a seed. It decides the fold split and the rows drawn for
  training. :func:`~vassi.optimization.distributed.per_trial_seed` derives it
  from the seed of the run, the rank and index of the worker, and the number of
  the trial. :class:`~vassi.optimization.KFoldExperiment` gets it as
  ``random_state``. In a single process, rank and index are always 0 and the
  trials are numbered in order. A second search then has the same seeds. With
  several workers, their speed decides which of them runs trial N. The seed is
  recorded in ``trial.user_attrs["random_state"]``. With ``same_folds``, the
  folds have the seed of the run and are the same in all trials, and only the
  drawn rows and the models depend on the seed of the trial.

The processes of a search share only the journal. Every rank and every worker
opens it separately. Rank 0 creates the study in it and releases the file before
it starts workers or sends the path to the other ranks.

A search takes the dataset or a function that returns it. Every process that runs
trials calls this function once. This is the rank itself if it has one job, and
otherwise each of its workers. Workers need the function. Python pickles an object
to send it to another process, and an object of the compiled extension cannot be
pickled. Workers start as new Python processes (``spawn``), because the thread pool
of the extension does not work in a copy of a process (``fork``).
"""

from __future__ import annotations

import gc
import json
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, as_completed
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, NamedTuple, final

import numpy as np
import optuna
import polars as pl
import yaml
from optuna.samplers import TPESampler
from optuna.storages import InMemoryStorage, JournalStorage
from optuna.storages.journal import (
    JournalFileBackend,
    JournalFileOpenLock,
    JournalFileSymlinkLock,
)

from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.protocols import Classifier, MultiTargetClassifier
from vassi.containers.scoping import grouping_scope
from vassi.optimization._first_trials import (
    checked_first_trials,
    queue_first_trials,
    require_valid_queue,
    unfinished_first_trials,
)
from vassi.optimization._messages import warn_caller
from vassi.optimization._paths import file_path, temporary_journal
from vassi.optimization._records import (
    StudyRecord,
    categories_record,
    fold_count_record,
    fold_seed_record,
    grouping_record,
    metric_record,
    params_class_record,
    pin_records,
    postprocessing_options_record,
    require_recorded,
    same_folds_record,
    storable_options,
)
from vassi.optimization._same_settings import record_settings, require_same_settings
from vassi.optimization._sendable import require_sendable
from vassi.optimization._workers import workers_end_with_an_error
from vassi.optimization.distributed import (
    Environment,
    limited_process_pool,
    per_trial_seed,
    per_worker_sampler_seed,
    resolve_n_jobs,
    resolve_threads_per_worker,
    to_int_seed,
)
from vassi.optimization.experiment import (
    DatasetFactory,
    ExperimentSpec,
    ExtractorFactory,
    SamplingFnFactory,
    as_dataset_factory,
)
from vassi.optimization.helpers import (
    PostprocessingFn,
    checked_postprocessing_options,
    without_postprocessing,
)
from vassi.optimization.metrics import (
    MetricsCollector,
    MetricsTree,
    RawMetricsTree,
    Stage,
    fold_actors,
    metrics_from_user_attr,
    metrics_to_long_rows,
    metrics_to_user_attr,
    required_categories,
)
from vassi.optimization.pipeline import (
    PARAM_DEFAULTS,
    ParamsPipeline,
    set_param_defaults,
)
from vassi.optimization.scoring import ScoringFn
from vassi.optimization.snapshot import snapshot_search_space

LockKind = Literal["symlink", "open"]
"""How the journal is locked, with a symbolic link or with a new file."""

DEFAULT_LOCK: Final[LockKind] = "open" if sys.platform == "win32" else "symlink"
"""On Windows, most users are not allowed to create symbolic links."""


@final
@dataclass(frozen=True, kw_only=True)
class _SearchSpec(ExperimentSpec):
    """The arguments of a search that are the same for all of its trials.

    ``_run_linear``, ``_run_optuna_worker`` and ``_run_local_parallel`` take
    them as one object. ``rank`` and ``worker_idx`` are passed separately,
    because they differ between workers. ``param_defaults`` contains the
    bounds as the caller assigned them. A worker imports the package again and
    would otherwise sample from the default bounds.
    """

    params_cls: type[ParamsPipeline]
    same_folds: bool
    param_defaults: Mapping[str, object]


def _records_of(spec: _SearchSpec, *, fold_seed: int | None) -> list[StudyRecord]:
    """Return the arguments that have to be the same for all trials of a study.

    ``fold_seed`` is the seed of the folds that all trials share, if they do.

    Raises:
        ValueError: If the scoring function does not have a usable name, or if
            ``k`` is below 2.
        TypeError: If ``group_by`` is neither ``None`` nor a grouping scope.
    """
    return [
        params_class_record(spec.params_cls),
        metric_record(spec.scoring_function),
        fold_count_record(spec.k),
        categories_record(spec.categories),
        grouping_record(spec.group_by),
        same_folds_record(spec.same_folds),
        fold_seed_record(fold_seed),
        postprocessing_options_record(spec.postprocessing_options),
    ]


class _RunStart(NamedTuple):
    """What the root rank determines before the first trial of a run starts.

    ``fold_seed`` is the seed of the folds that all trials share, or ``None`` if
    each trial has other folds.

    ``existing_trials`` is the number of all trials in the study, and
    ``completed`` the number of those with a value. A failed trial counts only
    for the first number. It used a proposal, but another trial has to be run
    to get to ``num_trials``.
    """

    run_seed: int
    fold_seed: int | None
    completed: int
    existing_trials: int


def _make_objective(
    spec: _SearchSpec,
    dataset: AnnotatedDataset | MultiTargetDataset,
    *,
    start: _RunStart,
    rank: int,
    worker_idx: int,
) -> Callable[[optuna.trial.Trial], float]:
    """Return the function that ``study.optimize`` calls for each trial.

    Each process that runs trials calls this once, and only the first trial of
    the returned function has a test run of the caller's functions.
    """
    records = _records_of(spec, fold_seed=start.fold_seed)
    if start.fold_seed is not None:
        spec = replace(spec, group_by=_folds_as_blocks(spec, dataset, start.fold_seed))
    tested = False

    def _objective(trial: optuna.trial.Trial) -> float:
        nonlocal tested
        test_functions = not tested
        tested = True
        return _run_k_fold_experiment(
            spec,
            dataset,
            records=records,
            base_seed=start.run_seed,
            rank=rank,
            worker_idx=worker_idx,
            trial=trial,
            test_functions=test_functions,
        )

    return _objective


def _folds_as_blocks(
    spec: _SearchSpec,
    dataset: AnnotatedDataset | MultiTargetDataset,
    fold_seed: int,
) -> grouping_scope.Actor:
    """Return a grouping in which each fold of ``fold_seed`` is a block.

    A cross-validation with as many folds as blocks has these folds for every
    ``random_state``.
    """
    folds = fold_actors(
        dataset,
        spec.k,
        categories=spec.categories,
        group_by=spec.group_by,
        random_state=fold_seed,
    )
    return grouping_scope.Actor(
        {actor: fold for fold, actors in enumerate(folds) for actor in actors}
    )


def _record_seed(study: optuna.Study, run_seed: int) -> None:
    """Record the seed of the trials that are run from now on in ``user_attrs``.

    ``seed`` is the seed of the latest run. A resumed run without a
    ``random_state`` uses it again. ``seeds`` maps the first trial of a run to
    its seed and gets a new entry only if the seed changes. Its keys are
    strings, because a journal stores them as strings.

    The seed is written before the first trial. An interrupted run has
    recorded it too.
    """
    seeds = study.user_attrs.get("seeds")
    if seeds and study.user_attrs["seed"] == run_seed:
        return
    # A trial that was queued by an earlier run, or by hand, is run first.
    waiting = study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.WAITING])
    first_trial = min((t.number for t in waiting), default=len(study.trials))
    study.set_user_attr("seed", run_seed)
    study.set_user_attr("seeds", {**(seeds or {}), str(first_trial): run_seed})


def _sampler_startup_trials(sampler: optuna.samplers.BaseSampler) -> int | None:
    """Return how many completed trials a sampler needs before it uses their results.

    Until then, it draws the parameters at random. The number is read from the
    sampler, because it can be the default of the constructor. Optuna stores it
    in a private attribute. The result is ``None`` for a sampler without this
    attribute.
    """
    value = getattr(sampler, "_n_startup_trials", None)
    return value if isinstance(value, int) else None


def _record_sampler(study: optuna.Study, sampler: optuna.samplers.BaseSampler) -> None:
    """Record the sampler that proposes the trials in ``user_attrs``.

    A journal stores the trials but not the sampler that proposed them. A study
    that is opened later can name its sampler only if the run recorded it.
    ``sampler`` is the name of the class. ``sampler_n_startup_trials`` is the
    number of completed trials that the sampler needs before it uses their
    results.

    Recorded values are not changed. A worker can open a study whose sampler
    is already recorded, and a resumed study keeps the values of its first run.
    """
    if "sampler" not in study.user_attrs:
        study.set_user_attr("sampler", type(sampler).__qualname__)
    startup_trials = _sampler_startup_trials(sampler)
    if startup_trials is None or "sampler_n_startup_trials" in study.user_attrs:
        return
    study.set_user_attr("sampler_n_startup_trials", startup_trials)


def _record_threads_per_worker(
    study: optuna.Study, threads_per_worker: int | None, *, is_root: bool
) -> None:
    """Record the number of threads of each worker in ``user_attrs``.

    If the caller of the search passes ``None``, the number is computed from the
    CPUs of the rank. The record lets a reader of the finished study find it.
    Ranks on nodes with different numbers of CPUs can compute different numbers.
    The study contains that of the root rank.

    ``threads_per_worker`` is ``None`` if a run with a journal did not start
    worker processes, and the study is then not changed. This is the case if
    the rank has one job, or if all of its trials were completed already. A
    search without a journal does not call this function.

    A later run overwrites the value. It describes the run that last started
    workers.
    """
    if is_root and threads_per_worker is not None:
        study.set_user_attr("threads_per_worker", threads_per_worker)


def _completed_trials(study: optuna.Study) -> int:
    """Return the number of trials in ``study`` that finished with a value.

    A failed trial does not have a value. The same is true of a trial that an
    interrupted job left in the state ``RUNNING``. If these trials counted, a
    resumed study would end with too few values.
    """
    completed = [optuna.trial.TrialState.COMPLETE]
    return len(study.get_trials(deepcopy=False, states=completed))


def _lock_of_journal(
    path: Path, lock: LockKind
) -> JournalFileSymlinkLock | JournalFileOpenLock:
    """Return the lock that a process acquires before it writes to the journal.

    The symlink lock is the default of Optuna. It works on all versions of NFS, but not
    on drives without symbolic links. The open lock creates a file with ``O_EXCL``,
    which needs version 3 or later of NFS.
    """
    # Optuna accepts only a string, to which it appends ``.lock``. The symbolic link
    # leads to this path. A relative one would start at the folder of the link.
    journal = str(path.absolute())
    return (
        JournalFileSymlinkLock(journal)
        if lock == "symlink"
        else JournalFileOpenLock(journal)
    )


def _make_storage(path: Path, lock: LockKind) -> JournalStorage:
    """Open the journal at ``path`` with the given kind of lock."""
    lock_obj = _lock_of_journal(path, lock)
    return JournalStorage(JournalFileBackend(str(path.absolute()), lock_obj=lock_obj))


def _studies_in(path: Path, names: list[str]) -> str:
    """Say in an error message which studies the journal at ``path`` contains."""
    if not names:
        return f"journal '{path}' does not contain a study"
    noun = "study" if len(names) == 1 else "studies"
    listed = ", ".join(repr(name) for name in sorted(names))
    return f"journal '{path}' contains {len(names)} {noun}: {listed}"


def _resolve_resume_target(storage_path: Path, lock: LockKind, *, fallback: str) -> str:
    """Return the name of the study to continue if the caller gave none.

    A search with one study per journal can then be resumed without a name. A
    generated name differs from the one in the journal. With it,
    ``load_if_exists`` would create a second study next to the first, and the
    search would start again from zero.

    Args:
        storage_path: The journal to read.
        lock: The kind of lock to open it with.
        fallback: The name for a new study, if the journal does not contain
            one yet.

    Returns:
        The name of the only study in the journal, or ``fallback`` if the
        journal does not exist or is empty.

    Raises:
        ValueError: If the journal contains more than one study. The function
            cannot decide which of them to continue.
    """
    if not storage_path.is_file():
        return fallback
    names = optuna.get_all_study_names(storage=_make_storage(storage_path, lock))
    if not names:
        return fallback
    if len(names) == 1:
        return names[0]
    msg = (
        f"{_studies_in(storage_path, names)}. Pass study_name to choose the one "
        "to continue, or resume=False to delete the journal and start again."
    )
    raise ValueError(msg)


def _start_run(
    study: optuna.Study,
    spec: _SearchSpec,
    *,
    first_trials: list[dict[str, object]],
    num_trials: int,
    run_seed: int,
    reuse_recorded_seed: bool,
) -> _RunStart:
    """Compare a run with its study, record its arguments, and return its start.

    The settings in ``first_trials`` that the study has not completed are queued.

    With ``reuse_recorded_seed``, a seed that the study records replaces
    ``run_seed``. If ``num_trials`` trials are already completed, the run does
    not start any, and its seed is not recorded.

    The folds that all trials share have the seed of the run with the first
    completed trial.

    Raises:
        ValueError: If the completed trials were run with other arguments, or if
            ``num_trials`` does not leave enough trials for ``first_trials``.
    """
    recorded = study.user_attrs
    completed = _completed_trials(study)
    if reuse_recorded_seed:
        run_seed = recorded.get("seed", run_seed)
    fold_seed: int | None = None
    if spec.same_folds:
        fold_seed = recorded.get("fold_seed", run_seed) if completed else run_seed
    pin_records(study, _records_of(spec, fold_seed=fold_seed))
    require_same_settings(study, spec.params_cls)
    require_valid_queue(study, spec.params_cls)
    missing = unfinished_first_trials(study, first_trials, num_trials=num_trials)
    start = _RunStart(
        run_seed=run_seed,
        fold_seed=fold_seed,
        completed=completed,
        existing_trials=len(study.trials),
    )
    if completed < num_trials:
        _record_seed(study, run_seed)
    queue_first_trials(study, missing)
    return start


def _initialize_journal_on_disk(
    storage_path: Path,
    study_name: str,
    lock: LockKind,
    *,
    spec: _SearchSpec,
    first_trials: list[dict[str, object]],
    num_trials: int,
    run_seed: int,
    reuse_recorded_seed: bool,
) -> _RunStart:
    """Create or open the study in the journal and determine how the run starts.

    Only rank 0 calls this function, before it starts workers. The local
    variables are gone after the return. The rank then does not keep the storage
    open during the broadcast and the barrier that follow.

    The study is created without a sampler, because it does not run trials here.
    Each worker creates and seeds a sampler, and a journal would not pass a
    sampler on to them.
    """
    storage = _make_storage(storage_path, lock)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    return _start_run(
        study,
        spec,
        first_trials=first_trials,
        num_trials=num_trials,
        run_seed=run_seed,
        reuse_recorded_seed=reuse_recorded_seed,
    )


def _wait_for_path_visible(
    path: Path, *, rank: int, timeout_seconds: float = 30.0
) -> None:
    """Wait on a rank other than the root until the journal at ``path`` is visible.

    On a shared file system, a file that the root rank has written can appear
    later on other nodes. The rank checks repeatedly whether the file exists and
    is not empty. A new journal contains at least one record. By default, it
    waits up to 30 seconds. The attribute caches of NFS often last 30 to 60
    seconds, and a slower mount can need a larger ``timeout_seconds``.

    ``rank`` is an argument. The error message then does not need another
    ``Environment()``.
    """
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if path.stat().st_size > 0:
                return
        except FileNotFoundError:
            pass
        time.sleep(0.1)
    msg = (
        f"journal '{path}' is missing or empty on rank {rank} after a wait of "
        f"{timeout_seconds:g} s. Pass a storage_path on a file system that all "
        "ranks can access."
    )
    raise RuntimeError(msg)


def _run_k_fold_experiment(
    spec: _SearchSpec,
    dataset: AnnotatedDataset | MultiTargetDataset,
    *,
    records: Sequence[StudyRecord],
    base_seed: int,
    rank: int,
    worker_idx: int,
    trial: optuna.trial.Trial,
    test_functions: bool,
) -> float:
    """Run the cross-validation of one trial and record its metrics.

    ``records`` are compared with those of the study, which is also checked when
    it is opened. The check in each trial finds a rank or a second job with other
    arguments. The results alone would not show this.

    ``trial.user_attrs`` gets the seed of the trial, the metrics from a collector
    and the postprocessing option of the value. The worker that runs the trial
    writes them to the journal, and the study reads them from there. They do not
    change the returned value.

    Returns:
        The value of the trial, which the search maximizes.
    """
    require_recorded(trial.study, records)
    seed = per_trial_seed(base_seed, rank, worker_idx, trial.number)
    trial.set_user_attr("random_state", seed)
    params = spec.params_cls.init_from(trial)
    record_settings(trial, params)
    experiment = spec.experiment(params, dataset, seed)
    outcome = experiment._run(  # pyright: ignore[reportPrivateUsage]
        test_functions=test_functions
    )
    # Another job may have recorded other arguments during the trial.
    require_recorded(trial.study, records)
    if outcome.metrics:
        trial.set_user_attr("metrics", metrics_to_user_attr(outcome.metrics))
    if outcome.postprocessing_option is not None:
        trial.set_user_attr("postprocessing_option", outcome.postprocessing_option)
    return outcome.score


def _run_linear(
    *,
    spec: _SearchSpec,
    dataset_factory: DatasetFactory,
    first_trials: list[dict[str, object]],
    num_trials: int,
    run_seed: int,
    study_name: str | None,
) -> optuna.Study:
    """Run all trials in this process, with a study in memory.

    One sampler proposes all trials, and this process alone writes to the study.
    The sampler gets the seed of the run itself. The seed for the sampler of a
    worker is derived from a rank and a worker index, which do not exist here.
    """
    dataset = dataset_factory()
    sampler = TPESampler(seed=run_seed)
    study = optuna.create_study(
        study_name=study_name,
        sampler=sampler,
        direction="maximize",
    )
    start = _start_run(
        study,
        spec,
        first_trials=first_trials,
        num_trials=num_trials,
        run_seed=run_seed,
        reuse_recorded_seed=False,
    )
    _record_sampler(study, sampler)
    study.optimize(
        _make_objective(spec, dataset, start=start, rank=0, worker_idx=0),
        n_trials=num_trials,
    )
    return study


def _run_optuna_worker(
    *,
    spec: _SearchSpec,
    dataset_factory: DatasetFactory,
    study_name: str,
    storage_path: Path,
    lock: LockKind,
    rank: int,
    worker_idx: int,
    start: _RunStart,
    num_trials: int,
    sampler_seed: int | None = None,
) -> None:
    """Run ``num_trials`` trials and write them to the journal.

    With ``n_jobs >= 2`` this function runs in a worker process. With
    ``n_jobs == 1`` it runs in the process of the rank. It opens a separate
    ``JournalStorage``.

    Without a ``sampler_seed``, the seed of the sampler is derived from the seed of
    the run, the ``(rank, worker_idx)`` of this worker and the number of trials in
    the study when the run started. The root rank reads this number once for all
    workers. If each worker counted the trials here, the number would depend on the
    progress of the other workers.

    The dataset is created here, with ``dataset_factory``. Do not create an
    :class:`~vassi.optimization.Environment` in a worker process. It would import
    mpi4py and initialize MPI in a process that ``mpiexec`` has not started. A
    worker also does not belong to a communicator that could give it a rank.
    """
    set_param_defaults(spec.param_defaults)
    dataset = dataset_factory()
    storage = _make_storage(storage_path, lock)
    if sampler_seed is None:
        sampler_seed = per_worker_sampler_seed(
            start.run_seed, rank, worker_idx, existing_trials=start.existing_trials
        )
    sampler = TPESampler(seed=sampler_seed)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )
    _record_sampler(study, sampler)
    study.optimize(
        _make_objective(spec, dataset, start=start, rank=rank, worker_idx=worker_idx),
        n_trials=num_trials,
    )


def _run_local_parallel(
    *,
    spec: _SearchSpec,
    dataset_factory: DatasetFactory,
    study_name: str,
    storage_path: Path,
    lock: LockKind,
    rank: int,
    start: _RunStart,
    n_jobs: int,
    threads_per_worker: int | None,
    num_trials_for_rank: int,
) -> int:
    """Run the trials of one rank in ``n_jobs`` worker processes.

    ``num_trials_for_rank`` trials are divided among the workers of
    ``limited_process_pool``, which start as new Python processes. The
    arguments are pickled and sent to them. ``dataset_factory`` is sent as a
    function, and each worker calls it once at the start.

    An exception in a worker is raised here by ``Future.result()``. With
    ``as_completed`` this happens as soon as the first worker fails, whatever
    the order in which the workers were submitted. The other workers are ended
    first, also during a trial. They would otherwise write to the journal of the
    next search at the same path.

    Returns:
        The number of threads that each worker got. It is computed here, before
        the pool opens, because the caller records it.
    """
    trials_per_worker = num_trials_for_rank // n_jobs
    remainder = num_trials_for_rank % n_jobs
    counts = [trials_per_worker + (1 if i < remainder else 0) for i in range(n_jobs)]
    threads = resolve_threads_per_worker(n_jobs, threads_per_worker)
    require_sendable({**vars(spec), "dataset": dataset_factory})

    with (
        limited_process_pool(n_jobs, threads_per_worker=threads, rank=rank) as pool,
        workers_end_with_an_error(pool, _lock_of_journal(storage_path, lock)),
    ):
        futures: list[Future[None]] = []
        for widx, count in enumerate(counts):
            if count == 0:
                continue
            futures.append(
                pool.submit(
                    _run_optuna_worker,
                    spec=spec,
                    dataset_factory=dataset_factory,
                    study_name=study_name,
                    storage_path=storage_path,
                    lock=lock,
                    rank=rank,
                    worker_idx=widx,
                    start=start,
                    num_trials=count,
                )
            )
        for future in as_completed(futures):
            _ = future.result()
    return threads


def run_optuna_hyperparameter_search(
    params_cls: type[ParamsPipeline],
    dataset: AnnotatedDataset
    | MultiTargetDataset
    | Callable[[], AnnotatedDataset | MultiTargetDataset],
    extractor_factory: ExtractorFactory,
    classifier_cls: type[Classifier] | type[MultiTargetClassifier],
    *,
    num_trials: int,
    k: int,
    sampling_function_factory: SamplingFnFactory,
    scoring_function: ScoringFn | Callable[[PredictedMultiTargetDataset], float],
    postprocessing_function: PostprocessingFn
    | Callable[
        ..., AnnotatedPredictedDataset | PredictedMultiTargetDataset
    ] = without_postprocessing,
    postprocessing_options: Sequence[Mapping[str, object]] | None = None,
    random_state: np.random.Generator | int | None = None,
    n_jobs: int | None = 1,
    threads_per_worker: int | None = None,
    storage_path: Path | str | None = None,
    study_name: str | None = None,
    lock: LockKind = DEFAULT_LOCK,
    resume: bool = True,
    capture_search_space: bool = True,
    metrics_collector: MetricsCollector
    | Callable[[Mapping[Stage, PredictedMultiTargetDataset]], MetricsTree[Stage]]
    | None = None,
    categories: list[str] | Mapping[str, Iterable[str]] | None = None,
    group_by: grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
    | None = None,
    same_folds: bool = False,
    first_trials: Sequence[Mapping[str, object]] = (),
) -> optuna.Study:
    """Run a hyperparameter search with Optuna and return the study.

    Each trial takes one set of parameters from the search space of
    ``params_cls`` and evaluates it in a cross-validation with ``k``
    :term:`folds <Fold>`, each a split into training and test data.
    :class:`~vassi.optimization.KFoldExperiment` describes the steps of a
    trial. The value of a trial is the result of ``scoring_function``, and the
    search looks for the highest value.

    The dataset can have several :term:`targets <Target>`. Pass a classifier such
    as :class:`~vassi.optimization.SharedTreesClassifier` and a sampling function
    that calls
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`.
    The functions for the postprocessing, the score and the metrics then receive
    a :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`.
    :func:`~vassi.optimization.without_postprocessing`, the scoring functions of
    this package and :class:`~vassi.optimization.MetricsSpec` accept both kinds
    of predictions.

    Before each process trains its first model, it tests the functions for the
    postprocessing, the score and the metrics with random probabilities.
    :class:`~vassi.optimization.KFoldExperiment` describes this test run.

    By default, the trials run one after another in the calling process.
    ``n_jobs`` starts several worker processes. On a cluster, ``mpiexec`` starts
    the script several times. Each of these processes is called a rank, and each
    can start ``n_jobs`` workers. The trials are divided among all ranks and
    workers.

    With ``n_jobs`` above 1, the classes and functions that you pass are sent
    to the workers. Define each at the top level of a module. A lambda or a
    function that is defined inside another function cannot be sent. In a
    script, call this function inside an ``if __name__ == "__main__":`` block,
    because each worker imports the script again. The workers use the bounds
    that :data:`~vassi.optimization.PARAM_DEFAULTS` has in the calling process.

    Pass ``storage_path`` to keep the study after the call. The trials are then
    written to a journal, the file in which `Optuna <https://optuna.org>`__
    stores a study. Every rank and every worker must be able to open it. Without
    a ``storage_path``, the study is in memory. Several workers or ranks then
    share a temporary journal on the computer of the root rank.

    To continue a search, call this function again with the same
    ``storage_path``. ``num_trials`` includes the completed trials that the
    study already has, and only the missing ones are run. ``resume=False``
    starts again from zero.

    A search continues if ``params_cls`` still gives every completed trial the
    settings that it ran with. You can change the range of a parameter, but not a
    fixed value or the names of the parameters, and you cannot add or remove a
    setting. A parameter also has to stay an int or a float and keep its ``log``
    and its choices, even if only failed trials have it.

    The earlier trials still guide the search. If you narrow a range and the best
    trials are outside of it, most new trials can get values at its edge. Start a
    new study in this case.

    The study also records the names of ``params_cls`` and ``scoring_function``,
    ``k``, ``categories``, ``group_by``, ``same_folds`` and
    ``postprocessing_options``, and refuses to continue with other ones. Until a
    trial completes, you can change them and the fixed values. The search does not
    notice changes in the dataset, in ``classifier_cls``, in
    ``PARAM_DEFAULTS.sampling.max_count``, in the other functions that you pass, or
    in the code of your functions and classes. Start a new study after such a
    change.

    An exception in one of the functions that you pass is raised by the call at
    once. It ends all workers of the rank, even during a trial. With several ranks,
    an exception that you do not catch also ends the other ranks and their workers.
    A journal at ``storage_path`` keeps the trials that were completed. Without a
    ``storage_path``, all trials are lost.

    ``random_state`` is the seed of the run. It decides which parameters are
    proposed and how the folds of each trial are split. The sampling function
    and the classifier get seeds that are derived from it. In a single process,
    a second search with the same seed gives the same trials, if neither continues
    an earlier study, and if your functions and the classifier do not use other
    random numbers. With several workers or ranks, it can propose other
    parameters, because each proposal depends on the trials that the others had
    finished by then. :mod:`vassi.optimization.distributed` describes the seeds of
    the workers and trials.

    ``study.user_attrs`` describes the run and ``trial.user_attrs`` each trial.
    :func:`~vassi.optimization.load_study` opens a journal again to read them. Its
    page lists the entries and describes how to repeat a trial with its seed.
    :func:`~vassi.optimization.summarize_study` writes the entries of the study
    and its best trial to a YAML file.

    Every rank returns an equivalent study. Write files and log messages only on
    the root rank. To find it, create an :class:`~vassi.optimization.Environment`
    and test ``env.is_root``.

    Args:
        params_cls: The :class:`~vassi.optimization.ParamsPipeline` subclass
            that defines the search space. Each trial creates one instance
            with the parameters that were proposed for it.
        dataset: The annotated dataset, with one target or with several, or a
            function that returns it. With ``n_jobs`` above 1, pass a function,
            because each worker loads the data itself. If this function splits
            the data, the split needs a fixed ``random_state``. Otherwise the
            workers get different parts.
        extractor_factory: Returns the :term:`extractor <Extractor>`, the object
            that computes the features, for the parameters of a trial.
        classifier_cls: Class of the classifier. Each trial creates one instance
            with the classifier parameters that were proposed for it.
        num_trials: Number of completed trials that the study should have at the
            end. Failed trials and those that an interrupted job left unfinished
            do not count, and a resumed run replaces them. The study can then
            contain more trials in total. A trial with the value ``nan`` is
            recorded as failed. The call that ran it does not replace it.
        k: Number of cross-validation folds per trial. At least 2 and at most
            the number of :term:`actors <Actor>` in the dataset, each an
            individual in one group, or of blocks with ``group_by``.
        sampling_function_factory: Returns the
            :term:`sampling function <Sampling function>`, which draws the
            training rows of each fold, for the parameters of a trial. If your
            function does not depend on the parameters, wrap it with
            :func:`~vassi.optimization.as_factory`.
        scoring_function: Computes the value of a trial from its postprocessed
            predictions. The study records the ``__module__`` and
            ``__name__`` of the function. A function defined with ``def`` that
            you move to another module no longer matches a study that was
            started with it.
        postprocessing_function: Applied to the predictions of each trial before
            they are evaluated. Defaults to
            :func:`~vassi.optimization.without_postprocessing`, with which the
            raw predictions are evaluated.
        postprocessing_options: Keyword arguments for the
            ``postprocessing_function``, one mapping for each option to compare,
            for example ``[{"threshold": 0.3}, {"threshold": 0.5}]``. Each trial
            trains its models once, evaluates its predictions with every option,
            and gets the value and the metrics of the best one, as in
            :class:`~vassi.optimization.KFoldExperiment`.
            ``trial.user_attrs["postprocessing_option"]`` contains this option.
            The highest of several scores is too high as an estimate for new
            data, more so with many options. The values of an option have to be
            numbers, strings, booleans, ``None``, or lists and dicts of them.
            Defaults to ``None``, which calls the function once.
        random_state: Seed of the run, an int in ``[0, 2**32)`` or a
            :class:`np.random.Generator <numpy.random.Generator>`. From a
            generator, a child seed is derived, which does not change the numbers
            that you draw from the generator later. Defaults to ``None``, which
            draws a seed. If a study is resumed, ``None`` uses
            ``study.user_attrs["seed"]`` again.
        n_jobs: Number of worker processes per rank. Defaults to 1, which runs
            the trials in the process of the rank. ``None`` means 1 too. ``-1``
            uses every CPU that the rank may use, as counted by
            :func:`~vassi.optimization.distributed.resolve_n_jobs`.
        threads_per_worker: Number of threads for each worker. Defaults to
            ``None``, which divides the CPUs of the rank by the number of its
            workers. The number is not used if the rank has one job.
        storage_path: Path of the journal. Defaults to ``None``. The study is
            then not on disk after the call.
        study_name: Name of the study in the journal. The study with this name
            is continued, or created if it does not exist. Defaults to ``None``.
            A resumed search then takes the name from the journal if it contains
            one study, and raises an error if it contains several. If the
            journal does not exist or is empty, the new study gets a generated
            name. This is also the case without a ``storage_path`` and with
            ``resume=False``.
        lock: How a process locks the journal while it writes. ``"symlink"``
            creates a symbolic link, which works on every network drive with
            NFS. If a process crashes, computers or containers that see the
            journal at another path cannot remove its link and wait without end.
            ``"open"`` creates a file, which needs version 3 or later of NFS. Pass
            ``"open"`` for a journal on a drive without symbolic links, for example
            with exFAT. The default is ``"open"`` on Windows, where most users
            cannot create symbolic links, and ``"symlink"`` on other systems.
        resume: Whether to continue the study in an existing journal at
            ``storage_path``. Defaults to ``True``. With ``False``, the root rank
            deletes the journal, with every study in it, and its ``.lock`` file. The
            arguments are checked first, but an error that needs the dataset or
            a call of your functions is raised after the journal is deleted.
        capture_search_space: Whether to copy the module that defines
            ``params_cls`` to ``search_space_source.py`` next to the journal, and
            to describe it in ``search_space_metadata.json``. Defaults to
            ``True``. The files are written only with a ``storage_path`` and
            describe the latest run that had trials to run. Their names do not
            depend on the name of the journal. Use a separate directory for each
            search. :func:`~vassi.optimization.snapshot_search_space` describes
            their content.
        metrics_collector: Computes metrics of each trial in addition to its
            value, for example the F1 of each postprocessing stage, fold, level
            and category. :class:`~vassi.optimization.MetricsSpec` is the
            collector that vassi provides. The metrics do not influence the
            search. :func:`~vassi.optimization.load_metrics` reads them from the
            study. Defaults to ``None``, which does not compute metrics.
            :class:`~vassi.optimization.PostprocessingFn` describes how the
            ``postprocessing_function`` can report its stages. The result of a
            function without ``on_stage`` is recorded as the stage ``thresholded``.
        categories: The :term:`categories <Category>` that every fold must have,
            as in :class:`~vassi.optimization.KFoldExperiment`. For several
            targets, a mapping from a target to its categories. Pass it if some
            categories occur for too few actors. Defaults to ``None``, which
            requires every category.
        group_by: Blocks of actors that the folds of every trial keep
            together, as in :class:`~vassi.optimization.KFoldExperiment`.
            Pass it if one animal is tracked in several groups. With a
            :class:`~vassi.containers.sampling.NeighborExtractor`, pass a
            :class:`~vassi.containers.scoping.grouping_scope.Group`. Defaults to
            ``None``, which assigns each actor separately. A resumed search needs
            a grouping of the same class and with the same form of keys. The
            order of the keys and the names of the blocks can differ.
        same_folds: Whether all trials have the same folds. Defaults to
            ``False``, which divides the actors anew for each trial. A long
            search then does not fit its parameters to a single division. With
            ``True``, the actors are divided once, with the seed of the first
            run. Values of two trials then do not differ because of the folds,
            but the best parameters can depend on this one division. The training
            rows and the models still have other seeds in each trial. A resumed
            search with the same dataset has the folds of the study, also with
            another ``random_state``.
        first_trials: Settings that run before the search proposes any, for
            example the ``best_params`` of an earlier study or the settings that
            you use now. The names and values are those of
            ``study.best_params``, and an entry has to contain every parameter
            that ``params_cls`` uses with these settings. The entries count
            toward ``num_trials``, and their scores influence the later proposals
            like those of other trials. A resumed search runs only the ones that
            the study has not completed. If you narrow a range, leave out completed
            entries with a value outside of it, because all entries are checked.
            Entries that a failed or interrupted search has not started stay in the
            study. The next search runs them too, also if you pass other ones.
            ``resume=False`` starts without them. Defaults to ``()``.

    Returns:
        The study, on every rank. With a ``storage_path`` it reads from and
        writes to the journal. Without one, it is in memory.

    Raises:
        ValueError: If ``random_state`` is an int outside ``[0, 2**32)``.
        ValueError: If ``n_jobs`` is 0 or below ``-1``, or more than 61 on Windows.
        ValueError: If ``threads_per_worker`` is below 1 and worker processes
            are started.
        ValueError: If ``scoring_function`` does not have a usable
            ``__name__`` that the study can record, as for a bare
            :class:`functools.partial` or a lambda. Use a function defined with
            ``def`` or :func:`~vassi.optimization.make_scorer`.
        ValueError: If the trials of the study were run with another value of an
            argument that the study records. The message names the argument.
            Trials also fail with this error if the MPI ranks have different values,
            or if a second job with another value uses the study at the same time.
        ValueError: If ``params_cls`` gives a completed trial of the study other
            settings than it ran with, if Optuna refuses a new range, or if an entry
            of ``first_trials`` that an earlier run has queued does not fit.
        ValueError: If an entry of ``first_trials`` has a missing or unknown
            parameter or a value outside its range, or if ``num_trials`` is too
            low for all entries to run.
        ValueError: If ``postprocessing_options`` has one of the errors that
            :class:`~vassi.optimization.KFoldExperiment` describes.
        ValueError: If ``k`` is below 2, or if the actors cannot be divided into
            ``k`` folds with ``categories`` and ``group_by``, as in
            :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`.
        ValueError: If a study is resumed without a ``study_name`` and the
            journal contains more than one study.
        TypeError: If ``n_jobs`` is above 1 and ``dataset`` is not a function.
        TypeError: If worker processes are started and a class, a function,
            a value of :data:`~vassi.optimization.PARAM_DEFAULTS` or
            ``group_by`` cannot be sent to them. The message names it.
        TypeError: If ``group_by`` is not one of the
            :mod:`~vassi.containers.scoping.grouping_scope` classes, or the names
            in ``categories`` are a single string.
        TypeError: If ``first_trials`` or ``postprocessing_options`` is not a
            sequence of mappings, or a journal cannot store the value of an
            option unchanged.
        FileNotFoundError: If ``storage_path`` is an empty string or its
            directory does not exist.
        OSError: If the copy of the source file or the metadata cannot be
            written next to the journal.
        RuntimeError: If ``storage_path`` is still missing or empty on another
            rank 30 seconds after the root rank wrote it. The file system is
            then probably not shared between the ranks.
        ImportError: If mpi4py is installed but cannot load its MPI library, as for
            :class:`~vassi.optimization.Environment`.

    Example:
        >>> from sklearn.dummy import DummyClassifier
        >>> import vassi.doc_fixtures.optimization as fixtures
        >>> import vassi.optimization as opt
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> sampling = opt.as_factory(fixtures.sampling_function_by_categories())
        >>> study = opt.run_optuna_hyperparameter_search(
        ...     type(fixtures.params_pipeline_one_trial()), annotated_dataset_two_cages,
        ...     fixtures.extractor_factory_keypoints(), DummyClassifier,
        ...     num_trials=3, k=2, sampling_function_factory=sampling,  # toy settings
        ...     scoring_function=opt.macro_f1_timestamp, random_state=0)
        >>> len(study.trials), study.user_attrs["seed"]
        (3, 0)

    Warning:
        A study from an earlier version of vassi can lack a record of its
        ``scoring_function``, ``params_cls`` or ``k``, or of the fixed values of its
        trials. It is then continued without this check, and a warning is given. If
        its earlier trials had another value, the best trial is not comparable with
        all others.

    Warning:
        Start only one job per journal at a time. Two jobs that start together
        on one journal count the same number of trials. With the same seed,
        their workers propose the same parameters. Until a trial completes, a
        second job with other fixed values is not refused.
    """
    n_jobs_resolved = resolve_n_jobs(n_jobs)
    dataset_factory = as_dataset_factory(dataset, n_jobs=n_jobs_resolved)
    env = Environment()
    run_seed = to_int_seed(random_state)
    spec = _SearchSpec(
        params_cls=params_cls,
        extractor_factory=extractor_factory,
        classifier_cls=classifier_cls,
        sampling_function_factory=sampling_function_factory,
        postprocessing_function=postprocessing_function,
        postprocessing_options=storable_options(
            checked_postprocessing_options(
                postprocessing_options, postprocessing_function
            )
        ),
        scoring_function=scoring_function,
        metrics_collector=metrics_collector,
        k=k,
        categories=required_categories(categories),
        group_by=group_by,
        same_folds=same_folds,
        param_defaults=vars(PARAM_DEFAULTS),
    )
    # Raises an error on every rank, and before an old journal is deleted.
    _ = _records_of(spec, fold_seed=None)
    checked_settings = checked_first_trials(
        params_cls, first_trials, num_trials=num_trials
    )

    if storage_path is None and env.size == 1 and n_jobs_resolved == 1:
        return _run_linear(
            spec=spec,
            dataset_factory=dataset_factory,
            first_trials=checked_settings,
            num_trials=num_trials,
            run_seed=run_seed,
            study_name=study_name,
        )

    resolved_study_name = study_name or f"vassi-opt-{uuid.uuid4().hex[:12]}"
    user_storage_path = storage_path is not None
    # Without a ``storage_path``, rank 0 replaces this with a temporary file.
    journal_path = (
        file_path("storage_path", storage_path) if user_storage_path else Path()
    )
    start = _RunStart(run_seed=run_seed, fold_seed=None, completed=0, existing_trials=0)

    temporary: AbstractContextManager[Path | None] = (
        nullcontext() if user_storage_path or not env.is_root else temporary_journal()
    )
    with temporary as temporary_path:
        if env.is_root:
            if temporary_path is not None:
                journal_path = temporary_path
            elif not resume:
                # An old journal stays if one of these arguments is wrong.
                if n_jobs_resolved > 1:
                    _ = resolve_threads_per_worker(n_jobs_resolved, threads_per_worker)
                    require_sendable({**vars(spec), "dataset": dataset_factory})
                # The symlink lock can leave a ``.lock`` symlink.
                for sibling in (journal_path, Path(f"{journal_path}.lock")):
                    sibling.unlink(missing_ok=True)
            if study_name is None and user_storage_path and resume:
                resolved_study_name = _resolve_resume_target(
                    journal_path, lock, fallback=resolved_study_name
                )
            start = _initialize_journal_on_disk(
                journal_path,
                resolved_study_name,
                lock,
                spec=spec,
                first_trials=checked_settings,
                num_trials=num_trials,
                run_seed=run_seed,
                reuse_recorded_seed=random_state is None,
            )
            has_trials_to_run = start.completed < num_trials
            if user_storage_path and capture_search_space and has_trials_to_run:
                _ = snapshot_search_space(params_cls, journal_path.parent)
            # Releases the storage before the broadcast and before workers start.
            _ = gc.collect()

        journal_path = env.bcast(journal_path)
        resolved_study_name = env.bcast(resolved_study_name)
        start = env.bcast(start)
        env.barrier()

        if not env.is_root:
            _wait_for_path_visible(journal_path, rank=env.rank, timeout_seconds=30.0)

        residual = max(0, num_trials - start.completed)
        trials_for_rank = residual // env.size + (
            1 if env.rank < residual % env.size else 0
        )
        threads_used: int | None = None

        if trials_for_rank > 0:
            if n_jobs_resolved > 1:
                threads_used = _run_local_parallel(
                    spec=spec,
                    dataset_factory=dataset_factory,
                    study_name=resolved_study_name,
                    storage_path=journal_path,
                    lock=lock,
                    rank=env.rank,
                    start=start,
                    n_jobs=n_jobs_resolved,
                    threads_per_worker=threads_per_worker,
                    num_trials_for_rank=trials_for_rank,
                )
            else:
                # The trials are then those of a search without a storage_path.
                is_alone = env.size == 1 and start.existing_trials == 0
                _run_optuna_worker(
                    spec=spec,
                    dataset_factory=dataset_factory,
                    study_name=resolved_study_name,
                    storage_path=journal_path,
                    lock=lock,
                    rank=env.rank,
                    worker_idx=0,
                    start=start,
                    num_trials=trials_for_rank,
                    sampler_seed=start.run_seed if is_alone else None,
                )

        env.barrier()
        journal_storage = _make_storage(journal_path, lock)
        study = optuna.load_study(
            study_name=resolved_study_name, storage=journal_storage
        )
        _record_threads_per_worker(study, threads_used, is_root=env.is_root)
        # No rank reads the attributes before the root rank has written them.
        env.barrier()
        if user_storage_path:
            return study
        # The temporary directory is deleted at the end of the block. The copy in
        # memory can still be read after that.
        in_memory_storage = InMemoryStorage()
        optuna.copy_study(
            from_study_name=resolved_study_name,
            from_storage=journal_storage,
            to_storage=in_memory_storage,
        )
        # The journal is in the temporary directory of rank 0, which is deleted
        # when rank 0 leaves the block. All ranks have to finish the copy first.
        env.barrier()
        return optuna.load_study(
            study_name=resolved_study_name, storage=in_memory_storage
        )


def load_study(
    storage_path: Path | str,
    study_name: str | None = None,
    *,
    lock: LockKind = DEFAULT_LOCK,
) -> optuna.Study:
    """Open the study that a search has stored in a journal.

    The journal is the file that
    :func:`~vassi.optimization.run_optuna_hyperparameter_search` got as
    ``storage_path``. You can open it in a later session or from another
    script. The study contains the trials, among them the best one.
    :func:`~vassi.optimization.load_trials` and
    :func:`~vassi.optimization.load_metrics` return tables of the trials and of
    their metrics.

    ``study.user_attrs`` describes the search:

    - ``objective_metric``: module and name of the ``scoring_function``.
    - ``params_class``: name of ``params_cls``.
    - ``k``: number of folds.
    - ``categories``: the categories that every fold must have. It is a list, a
      mapping from a target to a list, or ``None`` if all are required.
    - ``group_by``: the grouping of the folds. It is ``None`` or a mapping with
      the class of the scope (``scope``), the number of blocks (``blocks``) and
      a digest of the keys in each block (``sha256``).
    - ``same_folds``: whether all trials have the same folds.
    - ``fold_seed``: the ``random_state`` of these folds, or ``None`` if each
      trial has other folds.
    - ``postprocessing_options``: the options of the ``postprocessing_function``,
      or ``None``.
    - ``seed``: seed of the latest run that had trials to run.
    - ``seeds``: all seeds of the study. The key of a seed is the number of the
      first trial that was run under it, written as a string.
      ``{"0": 5, "40": 7}`` means seed 5 up to trial 39 and seed 7 from trial 40
      on. If a journal contained only ``seed`` before it was resumed, the
      mapping starts at the first trial of the resumed run.
    - ``sampler``: class name of the sampler.
    - ``sampler_n_startup_trials``: number of completed trials that the sampler
      needs before it uses their results. Until then, it draws the parameters
      at random.
    - ``threads_per_worker``: number of threads of each worker of the root rank,
      which is rank 0. The entry is missing if the root rank has not started any
      workers.

    If ``categories``, ``group_by``, ``same_folds`` or
    ``postprocessing_options`` is missing, the trials were run with the default
    of this argument.

    ``trial.user_attrs`` describes a trial:

    - ``settings``: all settings of the trial, including the fixed ones that are
      missing in ``trial.params``. A classifier has the values of its
      ``get_params`` method, a function its name, an enum member its name and
      value, and a set or an array is a list. For other objects that JSON cannot
      store, the entry is their ``repr``, as Python prints it. If this text contains
      a memory address, as for a random generator, the entry is only the name of the
      type, and a resumed search does not notice a change of the object. Trials from
      earlier versions of vassi do not have the entry ``settings``. A resumed search
      then compares their parameters but not the fixed values, and gives a warning.
    - ``random_state``: seed of the trial.
    - ``metrics``: the scores from the ``metrics_collector``, as one mapping that
      can be written as JSON. The entry is missing without a collector, or if the
      collector returned an empty result.
    - ``postprocessing_option``: the entry of ``postprocessing_options`` that the
      value and the metrics belong to. It is missing in a search without options.
    - ``first_trial``: the settings, if they come from ``first_trials``.

    To repeat a trial, pass its parameters, its ``random_state`` and the other
    arguments of the search to :class:`~vassi.optimization.KFoldExperiment`. If
    the study has a ``fold_seed``, also pass its folds as ``group_by``, a
    :class:`~vassi.containers.scoping.grouping_scope.Actor` with one block for
    the test actors of each fold. The method
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold` returns these folds
    if you pass it the ``fold_seed`` as ``random_state``, and the ``k``,
    ``categories`` and ``group_by`` of the search.

    Args:
        storage_path: Path of the journal.
        study_name: Name of the study to open. Defaults to ``None``, which opens
            the only study in the journal. If the journal contains several, a
            name is required, and the error message lists all of them.
        lock: How a process locks the journal while it writes. Pass the value
            that the search used. The default is ``"open"`` on Windows and
            ``"symlink"`` on other systems, as for
            :func:`~vassi.optimization.run_optuna_hyperparameter_search`.

    Returns:
        The study, connected to the journal. Changes to it, for example with
        ``study.set_user_attr``, are written to the file.

    Raises:
        FileNotFoundError: If ``storage_path`` is not an existing file. Only a
            search creates a journal.
        ValueError: If the journal does not contain a study.
        ValueError: If ``study_name`` is not given and the journal contains more
            than one study. Pass the name of one of them.
        KeyError: If the journal does not contain a study named ``study_name``.

    Example:
        >>> import optuna
        >>> from tempfile import TemporaryDirectory
        >>> from optuna.storages import JournalStorage
        >>> from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
        >>> from vassi.optimization import load_study
        >>> with TemporaryDirectory() as directory:
        ...     path = f"{directory}/study.log"
        ...     lock = JournalFileOpenLock(path)
        ...     storage = JournalStorage(JournalFileBackend(path, lock_obj=lock))
        ...     study = optuna.create_study(storage=storage)
        ...     study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=3)
        ...     len(load_study(path).trials)
        3
    """
    path = file_path("storage_path", storage_path)
    if not path.is_file():
        msg = (
            f"no journal at '{path}'. Check the path. A search creates the file "
            "at its storage_path before the first trial."
        )
        raise FileNotFoundError(msg)
    storage = _make_storage(path, lock)
    names = optuna.get_all_study_names(storage=storage)
    if study_name is None:
        if not names:
            msg = (
                f"{_studies_in(path, names)}. A search that is interrupted before "
                "its first trial can leave such a file. Run the search again."
            )
            raise ValueError(msg)
        if len(names) > 1:
            msg = f"{_studies_in(path, names)}. Pass study_name to choose one."
            raise ValueError(msg)
        study_name = names[0]
    elif study_name not in names:
        msg = f"no study {study_name!r}; {_studies_in(path, names)}"
        raise KeyError(msg)
    return optuna.load_study(study_name=study_name, storage=storage)


def _recorded_with(
    trial: optuna.trial.FrozenTrial, *, option_as_text: bool
) -> dict[str, object]:
    """Return the seed and the postprocessing option of a trial, if it has them."""
    recorded = {
        name: trial.user_attrs[name]
        for name in ("random_state", "postprocessing_option")
        if name in trial.user_attrs
    }
    if option_as_text and "postprocessing_option" in recorded:
        option = json.dumps(recorded["postprocessing_option"])
        recorded["postprocessing_option"] = option
    return recorded


def summarize_study(
    study: optuna.Study,
    *,
    summary_file: Path | str = "optimization-summary.yaml",
    trials_file: Path | str = "optimization-trials.csv",
) -> dict[str, object]:
    """Write the trials of a study to a CSV file and its best trial to a YAML file.

    The YAML file contains the number (``trial``), the ``value``, the parameters,
    the seed (``random_state``) and the ``postprocessing_option`` of the best
    trial, and all entries of ``study.user_attrs``, which
    :func:`~vassi.optimization.load_study` lists. A seed or an option that the
    trial does not record is left out.
    :meth:`~vassi.optimization.Params.from_summary` reads the parameters back. If
    names collide, a parameter takes precedence over the other entries of the
    trial, and these take precedence over an entry of ``study.user_attrs``. If the
    study does not have a completed trial, ``trial`` and ``value`` are ``null`` and
    the file does not contain parameters.

    ``seed`` is the seed of the latest run. The best trial may have run under
    another one. The seed of its run is the entry of ``seeds`` with the largest
    trial number that is not above the number of the best trial.

    After a search with several ranks, call this function only on the root rank.
    To find it, create an :class:`~vassi.optimization.Environment` and test
    ``env.is_root``.

    Args:
        study: The study to summarize.
        summary_file: Path of the YAML file. Defaults to
            ``optimization-summary.yaml`` in the current working directory. Pass
            an absolute path to write to a fixed output directory.
        trials_file: Path of the CSV file. It contains the table that
            :func:`~vassi.optimization.load_trials` returns, with an empty cell for
            each null. For a study without trials, the file contains only the
            header row. Defaults to ``optimization-trials.csv`` in the current
            working directory.

    Returns:
        The parameters of the best trial, empty if the study does not have a
        completed trial.

    Raises:
        FileNotFoundError: If ``summary_file`` or ``trials_file`` is an empty
            string or its directory does not exist.
        OSError: If one of the files cannot be written.
        RuntimeError: If the study optimizes several objectives.

    Example:
        >>> import optuna
        >>> from pathlib import Path
        >>> from tempfile import mkdtemp
        >>> from vassi.optimization import summarize_study
        >>> study = optuna.create_study(direction="maximize")
        >>> study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=3)
        >>> out = Path(mkdtemp())
        >>> best = summarize_study(
        ...     study, summary_file=out / "best.yaml", trials_file=out / "trials.csv"
        ... )
        >>> sorted(best)
        ['x']
    """
    summary_path = file_path("summary_file", summary_file)
    trials_path = file_path("trials_file", trials_file)
    load_trials(study).write_csv(trials_path)
    if _completed_trials(study):
        best = study.best_trial
        summary: dict[str, object] = {
            **study.user_attrs,
            "trial": best.number,
            "value": best.value,
            **_recorded_with(best, option_as_text=False),
            **best.params,
        }
        best_params: dict[str, object] = dict(best.params)
    else:
        summary = {
            **study.user_attrs,
            "trial": None,
            "value": None,
        }
        best_params = {}
    _ = summary_path.write_text(
        yaml.safe_dump(summary, sort_keys=True), encoding="utf-8"
    )
    return best_params


_METRICS_SCHEMA: Final[Mapping[str, pl.DataType]] = {
    "trial": pl.Int64(),
    "stage": pl.Utf8(),
    "fold": pl.Int64(),
    "level": pl.Utf8(),
    "target": pl.Utf8(),
    "value": pl.Float64(),
}
"""Names and types of the columns in every table that
:func:`~vassi.optimization.load_metrics` returns, also in an empty one."""


def _trials_with_metrics(
    study: optuna.Study,
) -> Iterator[tuple[optuna.trial.FrozenTrial, RawMetricsTree]]:
    """Yield each trial with its metrics, which are empty if they cannot be read.

    A warning reports metrics that cannot be read. It names the line outside of
    this package that asked for the table.
    """
    for trial in study.get_trials(deepcopy=False):
        tree: RawMetricsTree = {}
        try:
            tree = metrics_from_user_attr(trial.user_attrs.get("metrics"))
        except ValueError as error:
            msg = (
                f"the metrics of trial {trial.number} of study {study.study_name!r} "
                f"are left out of the table, because they cannot be read: {error}"
            )
            warn_caller(msg)
        yield trial, tree


def load_metrics(study: optuna.Study) -> pl.DataFrame:
    """Read the recorded metrics of a study into a table.

    The table has one row per score. :func:`~vassi.optimization.load_trials`
    returns one with a row per trial. The function needs only the study, for
    example one that :func:`~vassi.optimization.load_study` has opened from the
    journal of an earlier search. You do not have to know how the search was
    configured or which collector it used. If the trials do not have the
    attribute ``metrics``, for example after a search without a collector, the
    table is empty and has the same columns and types.

    If the metrics of a trial cannot be read, they are left out of the table. A
    warning from :mod:`warnings` gives the number of the trial and the error.

    The postprocessing function decides which stages a trial reports. The
    collector then selects the stages to evaluate.
    :func:`~vassi.optimization.default_category_postprocessing` always reports
    ``raw``, ``smoothed`` and ``thresholded``. If the parameters of a trial turn
    off one of the steps, its stage has the same scores as the stage before it.
    :func:`~vassi.optimization.without_postprocessing` reports only ``raw``. The
    result of a function without ``on_stage`` has the stage ``thresholded``. A
    :class:`~vassi.optimization.MetricsSpec` evaluates every reported stage if
    ``stages`` is ``True``, and otherwise only the last one.

    After a search with several ranks, call this function only on the root rank,
    as with :func:`~vassi.optimization.summarize_study`. To find it, create an
    :class:`~vassi.optimization.Environment` and test ``env.is_root``.

    Args:
        study: The study to read.

    Returns:
        One row per score, with the columns ``trial``, ``stage``, ``fold``,
        ``level``, ``target`` and ``value``. The rows follow the order of the
        trials in the study. ``stage`` is the postprocessing stage
        (:class:`~vassi.optimization.Stage`) of the score. In a study from this
        version of vassi, it is ``raw``, ``smoothed`` or ``thresholded``. The
        ``raw`` scores are the baseline. They come from the predictions of the
        classifier before smoothing and thresholds. ``fold`` is the index of the
        fold, or null for a score of the whole dataset. The same index can stand
        for other actors in another trial, also with ``same_folds`` or if
        ``group_by`` fixes the folds of the search. ``target`` is ``macro_all``,
        ``macro_foreground`` or a category, as named in ``per_category`` of
        :class:`~vassi.optimization.Scores`.

    Example:
        >>> import optuna
        >>> from vassi.optimization import load_metrics
        >>> study = optuna.create_study(direction="maximize")
        >>> load_metrics(study).columns
        ['trial', 'stage', 'fold', 'level', 'target', 'value']
    """
    rows: list[dict[str, object]] = [
        {"trial": trial.number, **row}
        for trial, tree in _trials_with_metrics(study)
        for row in metrics_to_long_rows(tree)
    ]
    return pl.DataFrame(rows, schema=_METRICS_SCHEMA)


_TRIALS_SCHEMA: Final[Mapping[str, pl.DataType]] = {
    "trial": pl.Int64(),
    "value": pl.Float64(),
    "state": pl.String(),
}
"""Names and types of the columns that :func:`~vassi.optimization.load_trials`
returns for every study."""


def _scores_of_last_stage(tree: RawMetricsTree) -> dict[str, float]:
    """Return the macro scores of the whole dataset, by the name of their column."""
    if not tree:
        return {}
    levels = list(tree.values())[-1]
    return {
        **{f"f1_{level}": of.overall.macro_all for level, of in levels.items()},
        **{
            f"f1_foreground_{level}": of.overall.macro_foreground
            for level, of in levels.items()
        },
    }


def load_trials(study: optuna.Study) -> pl.DataFrame:
    """Read the trials of a study into a table with their scores and parameters.

    To find the best trials, sort the table by ``value``, the result of the scoring
    function. :meth:`~vassi.optimization.Params.from_best_trials` returns their
    parameters for :func:`~vassi.optimization.compare_settings`.
    :func:`~vassi.optimization.summarize_study` writes the same table to a file.

    The macro F1 scores come from the metrics that a search records if you pass a
    ``metrics_collector``, for example a :class:`~vassi.optimization.MetricsSpec`.
    Without one, the table does not have these columns. The scores are those of the
    whole dataset after the last recorded stage of the postprocessing. F1 is computed
    for timestamps (``timestamp``), for annotated intervals (``annotation``) and for
    predicted intervals (``prediction``):

    - ``f1_timestamp``, ``f1_annotation`` and ``f1_prediction``: the mean over all
      categories, equal to the results of
      :data:`~vassi.optimization.macro_f1_timestamp`,
      :data:`~vassi.optimization.macro_f1_annotations` and
      :data:`~vassi.optimization.macro_f1_predictions`.
    - ``f1_foreground_timestamp``, ``f1_foreground_annotation`` and
      ``f1_foreground_prediction``: the mean over all categories except the
      background, equal to the results of
      :data:`~vassi.optimization.macro_f1_foreground_timestamp`,
      :data:`~vassi.optimization.macro_f1_foreground_annotations` and
      :data:`~vassi.optimization.macro_f1_foreground_predictions`.

    A :class:`~vassi.optimization.MetricsSpec` with ``ignore`` or a collector of
    your own can record other scores under these names.

    With several :term:`targets <Target>`, sets of exclusive categories with separate
    labels, each score is the mean over the targets.
    :func:`~vassi.optimization.load_metrics` returns all recorded metrics, for
    example the F1 of each category.

    If the metrics of a trial cannot be read, its F1 scores are null. A warning from
    :mod:`warnings` gives the number of the trial and the error.

    Args:
        study: The study to read, for example from
            :func:`~vassi.optimization.load_study`.

    Returns:
        One row per trial in the order of the study, with the columns ``trial``,
        ``value``, ``state``, ``random_state`` (the seed),
        ``postprocessing_option`` (as JSON), the F1 scores, and one per parameter
        in the order in which the trials first sampled them. ``value`` is null for
        a trial that failed or was interrupted, and a parameter is null if the
        trial did not sample it. The columns of the seed, the option and the F1
        scores are missing if no trial records them. In a trial that sampled a
        parameter with the name of another column, the cell contains the parameter.

    Raises:
        RuntimeError: If the study optimizes several objectives.

    Example:
        >>> from sklearn.dummy import DummyClassifier
        >>> import vassi.doc_fixtures.optimization as fixtures
        >>> import vassi.optimization as opt
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> sampling = opt.as_factory(fixtures.sampling_function_by_categories())
        >>> study = opt.run_optuna_hyperparameter_search(  # toy settings
        ...     type(fixtures.params_pipeline_one_trial()), annotated_dataset_two_cages,
        ...     fixtures.extractor_factory_keypoints(), DummyClassifier, num_trials=3,
        ...     sampling_function_factory=sampling, metrics_collector=opt.MetricsSpec(),
        ...     k=2, scoring_function=opt.macro_f1_timestamp, random_state=0)
        >>> top = opt.load_trials(study).sort("value", descending=True, nulls_last=True)
        >>> top["f1_foreground_timestamp"].round(2).to_list()
        [0.5, 0.31, 0.0]
    """
    rows: list[dict[str, object]] = []
    recorded: dict[str, None] = {}
    sampled: dict[str, None] = {}
    for trial, tree in _trials_with_metrics(study):
        further = {
            **_recorded_with(trial, option_as_text=True),
            **_scores_of_last_stage(tree),
        }
        recorded |= dict.fromkeys(further)
        sampled |= dict.fromkeys(trial.params)
        rows.append(
            {
                "trial": trial.number,
                "value": trial.value,
                "state": trial.state.name,
                **further,
                **trial.params,
            }
        )
    # The rows alone would give another order if the first trial failed. A column
    # with the type None gets the type of its values.
    schema = {**_TRIALS_SCHEMA, **recorded, **sampled}
    return pl.DataFrame(rows, schema=schema, infer_schema_length=None)
