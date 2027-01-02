"""Processes, threads and seeds of a search that runs trials in parallel.

A search can run several trials at the same time in two ways, which can be
combined. On one computer, it starts worker processes, separate Python
processes that each run trials. On several computers, for example on a cluster,
the command ``mpiexec`` starts the same script many times. It belongs to MPI, a
standard for software that runs on several computers. Each of these copies of
the script is a rank and has an index, and each rank can start workers.

:class:`~vassi.optimization.Environment` gives a script the index of its rank
and exchanges data between the ranks. If the package mpi4py is not installed,
the script is the only rank.
:func:`~vassi.optimization.distributed.limited_process_pool` starts the workers
of a rank and gives each of them a part of its CPUs.

Three functions derive seeds, which are integers in ``[0, 2**32)``.
:func:`~vassi.optimization.distributed.to_int_seed` makes the seed of the run
from the ``random_state`` of the caller.
:func:`~vassi.optimization.distributed.per_trial_seed` derives the seed of each
trial from the seed of the run, the rank, the worker and the number of the
trial. :func:`~vassi.optimization.distributed.per_worker_sampler_seed` derives
the seed of the sampler, which proposes the parameters of the trials of a
worker. It also depends on the number of trials that the study contained when the
run started. A resumed run therefore proposes new parameters with the same seed of
the run. In a new search with a single process, the sampler has the seed of the run
itself. A trial of a second search has the same seed again if the same rank and
worker run it.

A worker starts as a new Python process and not as a copy of its rank. If vassi
has already computed in parallel in the rank, a copy would wait forever in its
first parallel computation. A new process does not have the objects in the
memory of the rank. In place of a dataset, pass a function that loads the
dataset from its file in the worker. All other arguments have to be picklable.
This means that the module :mod:`pickle` can convert them to bytes.

A worker can compute with several threads, parallel computations within one
process. By default, their number is the number of CPUs of the rank divided by
the number of workers, rounded down, and at least 1. With 20 CPUs and 3 workers,
each worker has 6 threads. A worker starts with this number in the environment
variables ``RAYON_NUM_THREADS``, ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``,
``MKL_NUM_THREADS``, ``NUMEXPR_NUM_THREADS``, ``POLARS_MAX_THREADS`` and
``LOKY_MAX_CPU_COUNT``. Before its first task, it also limits the libraries that
are already loaded. If you export ``OMP_NUM_THREADS`` for the whole rank, the
workers do not use that value. Pass ``threads_per_worker`` to choose another
number. The start of the workers is logged at ``INFO`` by the logger
``vassi.optimization.distributed``, with the number of threads and the rank.

Many classifiers of scikit-learn, such as a random forest, have an argument
``n_jobs``. With ``n_jobs=-1``, they use at most the threads of their worker. A
positive ``n_jobs`` is not limited. With ``n_jobs=8``, a random forest starts 8
threads in every worker.

In a job with several ranks, an :class:`~vassi.optimization.Environment` also
stops all ranks if the script ends with an exception in one of them. The others
would otherwise wait forever at the next exchange of data. An exception in a
worker does not stop the ranks. It is raised in the rank that started the task,
when this rank reads the result.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import threading
from collections.abc import Callable, Generator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from types import TracebackType
from typing import TYPE_CHECKING, Final, override

import numpy as np
from threadpoolctl import threadpool_limits

if TYPE_CHECKING:
    # mpi4py is optional. This import is only for type checkers.
    from mpi4py.MPI import Intracomm

_LOGGER: Final[logging.Logger] = logging.getLogger(__name__)

# == Seeds ==


def to_int_seed(source: np.random.Generator | int | None) -> int:
    """Convert a generator, an integer or ``None`` to an integer seed.

    The result is always in ``[0, 2**32)``. This is the range of
    :class:`np.random.RandomState <numpy.random.RandomState>`, which Optuna's
    ``TPESampler`` and others use.

    An :class:`int` is checked and returned unchanged. For a
    :class:`np.random.Generator <numpy.random.Generator>`, the numbers that it
    draws later stay the same. Each call with the same generator returns another
    seed. For ``None``, every call returns a random seed.

    Args:
        source: The generator, integer or ``None`` to derive the seed from. An
            integer has to be in the range already. To derive one from a name,
            use :func:`zlib.crc32`. The builtin :func:`hash` of a string
            differs between Python processes.

    Returns:
        An integer in ``[0, 2**32)``.

    Raises:
        ValueError: If ``source`` is an integer outside ``[0, 2**32)``.

    Example:
        >>> import zlib
        >>> from vassi.optimization.distributed import to_int_seed
        >>> to_int_seed(zlib.crc32(b"cage-a"))
        1770147834
    """
    if source is None:
        return int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])
    if isinstance(source, np.random.Generator):
        child_seed_seq = source.bit_generator.spawn(1)[0].seed_seq
        return int(child_seed_seq.generate_state(1, dtype=np.uint32)[0])
    if not 0 <= source < 2**32:
        msg = (
            f"random_state must be in [0, 2**32), got {source}. Use "
            f"{source} % 2**32 to get a seed in this range."
        )
        raise ValueError(msg)
    return int(source)


def _seed_from_spawn_key(int_seed: int, spawn_key: tuple[int, ...]) -> int:
    """Derive a 32-bit seed from the seed of the run and a few indices.

    The seeds of the trials and of the samplers both come from this function.
    They are in ``[0, 2**32)``, the range of ``to_int_seed`` and of
    ``RandomState``.

    Args:
        int_seed: The seed of the run.
        spawn_key: The indices that the seed belongs to, such as those of a
            rank, a worker and a trial.

    Returns:
        An integer in ``[0, 2**32)``.
    """
    ss = np.random.SeedSequence(int_seed, spawn_key=spawn_key)
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def per_trial_seed(int_seed: int, rank: int, worker_idx: int, trial_number: int) -> int:
    """Derive the seed of a trial from the run seed, rank, worker and trial number.

    The result depends only on the four arguments. The same arguments give the
    same seed in a later run.

    Args:
        int_seed: The seed of the run.
        rank: Index of the MPI rank that runs the trial.
        worker_idx: Index of the worker process within the rank.
        trial_number: Number of the trial in the study.

    Returns:
        An integer in ``[0, 2**32)``.

    Example:
        >>> from vassi.optimization.distributed import per_trial_seed
        >>> per_trial_seed(0, rank=0, worker_idx=0, trial_number=5)
        646613169

    Note:
        The trials of one worker all have different seeds. Two trials of
        different workers can have the same seed, and then the same folds and
        training samples. This is rare. Among ``n`` trials, about
        ``n**2 / 2**33`` pairs have the same seed. For 1,000 trials, this
        number is about 0.0001.
    """
    return _seed_from_spawn_key(int_seed, (rank, worker_idx, trial_number))


_SAMPLER_SEED_TAG: Final[int] = 0xFFFF_FFFF
"""First index of the seeds of the samplers.

The first index of a trial seed is the rank, which is always smaller than this
number.
"""


def per_worker_sampler_seed(
    int_seed: int, rank: int, worker_idx: int, *, existing_trials: int = 0
) -> int:
    """Derive the seed of the sampler of one worker, for one run of a study.

    The sampler proposes the parameters of the trials. Its seed depends only on
    the four arguments. The number of workers and the order in which they start
    do not change it. Different workers of a run get different seeds, with a
    rare exception that the note describes. A resumed run gets other seeds than
    the runs before it, because a sampler with the same seed would propose the
    parameters of the first run again.

    The seeds of the samplers are derived separately from the seeds of the trials
    (:func:`~vassi.optimization.distributed.per_trial_seed`).

    Args:
        int_seed: The seed of the run.
        rank: Index of the MPI rank of the worker.
        worker_idx: Index of the worker process within the rank.
        existing_trials: Number of trials in the study before the run started,
            whatever their state. All workers of a run have to pass the same
            number. Defaults to ``0``, for a new study.

    Returns:
        An integer in ``[0, 2**32)``.

    Example:
        >>> from vassi.optimization.distributed import per_worker_sampler_seed
        >>> per_worker_sampler_seed(0, rank=0, worker_idx=1)
        3204856495
        >>> per_worker_sampler_seed(0, rank=0, worker_idx=1, existing_trials=20)
        1530498170

    Note:
        The workers of one rank all have different seeds. Two workers of
        different ranks can have the same seed. Among ``n`` workers, about
        ``n**2 / 2**33`` pairs do.
    """
    spawn_key = (_SAMPLER_SEED_TAG, rank, worker_idx)
    if existing_trials > 0:
        spawn_key += (existing_trials,)
    return _seed_from_spawn_key(int_seed, spawn_key)


# == Number of workers ==

_MAX_WINDOWS_WORKERS: Final[int] = 61
"""Limit of :class:`~concurrent.futures.ProcessPoolExecutor` on Windows."""


def _cpu_count() -> int:
    """Count the CPUs that this process may use."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def resolve_n_jobs(n_jobs: int | None) -> int:
    """Convert ``n_jobs`` to a number of worker processes.

    Args:
        n_jobs: A positive number, ``-1`` for all CPUs that this process may
            use, or ``None`` for one worker.

    Returns:
        The number of worker processes, at least ``1``. For ``-1``, this is the
        number of CPUs that the operating system lets the process run on (its
        CPU affinity). ``taskset`` and the cpuset of a cluster job change this
        number. On a platform that does not provide it, the result is the number
        of CPUs of the machine. A limit on the CPU time, such as the ``cpus``
        option of Docker, is not included. In that case, pass the number of CPUs
        yourself. On Windows, the result for ``-1`` is at most 61, because Python
        does not start more workers there.

    Raises:
        ValueError: If ``n_jobs`` is ``0``, or negative and not ``-1``, or more than
            61 on Windows.

    Example:
        >>> from vassi.optimization.distributed import resolve_n_jobs
        >>> resolve_n_jobs(4), resolve_n_jobs(None)
        (4, 1)
    """
    if n_jobs is None:
        return 1
    if n_jobs == -1:
        count = _cpu_count()
        return min(count, _MAX_WINDOWS_WORKERS) if sys.platform == "win32" else count
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1 or -1, got {n_jobs}")
    if sys.platform == "win32" and n_jobs > _MAX_WINDOWS_WORKERS:
        raise ValueError(
            f"n_jobs must be at most {_MAX_WINDOWS_WORKERS} on Windows, got {n_jobs}"
        )
    return n_jobs


# == MPI ranks ==


_MPI_ABORT_EXCEPTHOOK_SENTINEL = "_vassi_mpi_abort_installed_"


def _install_mpi_abort_excepthook(comm: Intracomm) -> None:
    """Stop all ranks after an exception that this rank does not catch.

    A second call in the same process does not install a second handler.

    Args:
        comm: The MPI communicator, which connects the ranks to stop.
    """
    if getattr(sys.excepthook, _MPI_ABORT_EXCEPTHOOK_SENTINEL, False):
        return
    original = sys.excepthook

    def _hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        tb: TracebackType | None,
    ) -> None:
        try:
            original(exc_type, exc_value, tb)
        finally:
            comm.Abort(1)

    setattr(_hook, _MPI_ABORT_EXCEPTHOOK_SENTINEL, True)
    sys.excepthook = _hook


def _reset_excepthook_in_worker() -> None:
    """Restore the default handler for uncaught exceptions in a worker.

    A worker that starts as a new Python process has the default handler already.
    A worker that starts as a copy of its rank has the handler of the rank and
    would stop all ranks.
    """
    sys.excepthook = sys.__excepthook__


class Environment:
    """The rank of this process in an MPI job, and data exchange between ranks.

    ``mpiexec`` starts several copies of a script, the ranks. Create an
    :class:`~vassi.optimization.Environment` in the script to find out which one
    it is. This imports mpi4py if it is installed. Without mpi4py, or with one
    rank, the script is the only rank.
    :attr:`~vassi.optimization.Environment.size` is then ``1`` and
    :attr:`~vassi.optimization.Environment.rank` is ``0``.
    :meth:`~vassi.optimization.Environment.bcast` returns its argument,
    :meth:`~vassi.optimization.Environment.gather` and
    :meth:`~vassi.optimization.Environment.allgather` return a list that contains
    only their argument, and :meth:`~vassi.optimization.Environment.barrier`
    returns at once.

    Example:
        >>> from vassi.optimization import Environment
        >>> env = Environment()
        >>> env.size, env.rank, env.is_root
        (1, 0, True)

    Warning:
        With more than one rank, an exception that the main thread does not
        catch stops all ranks. The other ranks would otherwise wait forever at
        the next exchange of data. This applies to the whole script from the
        moment an :class:`~vassi.optimization.Environment` is created. Catch
        the exceptions after which the job should continue. An exception in
        another thread and ``sys.exit`` do not stop the other ranks.
    """

    def __init__(self, *, require_mpi: bool = False) -> None:
        """Connect to the other ranks, or act as the only one.

        Args:
            require_mpi: When ``True``, a missing mpi4py raises an error.
                Defaults to ``False``, which makes this process the only rank
                in that case.

        Raises:
            RuntimeError: If ``require_mpi`` is ``True`` and mpi4py is not
                installed.
            ImportError: If mpi4py is installed but cannot load its MPI library,
                for example because the module of the library is not loaded. Some
                installations of mpi4py raise :exc:`RuntimeError` in this case.
                If you do not use MPI, uninstall mpi4py.
        """
        self._comm: Intracomm | None = None
        self._size: int = 1
        self._rank: int = 0
        try:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
            self._comm = comm
            self._size = int(comm.Get_size())
            self._rank = int(comm.Get_rank())
        except (ImportError, RuntimeError) as error:
            if isinstance(error, ModuleNotFoundError) and error.name == "mpi4py":
                if require_mpi:
                    msg = f"Environment(require_mpi=True) cannot import mpi4py: {error}"
                    raise RuntimeError(msg) from error
                return
            # Every rank of a job can get here, and none of them is the only one.
            note = (
                "mpi4py is installed, but MPI does not start. On a cluster, load the "
                "module with the MPI library, for example with `module load openmpi`. "
                "If you do not use MPI, run `pip uninstall mpi4py`."
            )
            error.add_note(note)
            raise
        if self._size > 1:
            _install_mpi_abort_excepthook(self._comm)

    @property
    def size(self) -> int:
        """Number of ranks in the job, ``1`` without MPI."""
        return self._size

    @property
    def rank(self) -> int:
        """Index of this rank in the job, ``0`` without MPI."""
        return self._rank

    @property
    def is_root(self) -> bool:
        """Whether this is rank ``0``, which writes the files of the whole job."""
        return self._rank == 0

    def bcast[T](self, value: T) -> T:
        """Send a value from rank ``0`` to every rank.

        All ranks have to call this method at the same point of the script. The
        value that another rank than ``0`` passes is ignored. Without MPI, or with
        one rank, the argument is returned unchanged.

        Args:
            value: The value to send. Only the value of rank ``0`` is used, and
                the other ranks can pass ``None``. It has to be picklable.

        Returns:
            The value of rank ``0``, on every rank.

        Example:
            >>> from vassi.optimization import Environment
            >>> Environment().bcast({"study": "trial-sweep"})
            {'study': 'trial-sweep'}
        """
        if self._comm is None or self._size == 1:
            return value
        result: T = self._comm.bcast(value, root=0)
        return result

    def gather[T](self, value: T) -> list[T] | None:
        """Collect one value from every rank on rank ``0``.

        All ranks have to call this method at the same point of the script.
        Without MPI, or with one rank, the result is a list that contains only
        the argument.

        The collected values are only in memory. If the job is stopped before
        this call, the values of all ranks are lost. In a long run, write each
        result to a file as soon as it is computed, and combine the files at the
        end.

        Args:
            value: The value of this rank. It has to be picklable.

        Returns:
            On rank ``0``, a list with one entry per rank. Entry ``i`` is the
            value of rank ``i``. On every other rank, ``None``.

        Example:
            >>> from vassi.optimization import Environment
            >>> env = Environment()
            >>> env.gather({"rank": env.rank, "score": 0.91})
            [{'rank': 0, 'score': 0.91}]

        Note:
            Each value is pickled, sent and unpickled. This takes time for large
            values.
        """
        if self._comm is None or self._size == 1:
            return [value]
        result: list[T] | None = self._comm.gather(value, root=0)
        return result

    def allgather[T](self, value: T) -> list[T]:
        """Collect one value from every rank on every rank.

        All ranks have to call this method at the same point of the script.
        Without MPI, or with one rank, the result is a list that contains only
        the argument.

        Use this method if every rank needs the values.
        :meth:`~vassi.optimization.Environment.gather` followed by
        :meth:`~vassi.optimization.Environment.bcast` gives the same list, but
        sends all values through rank ``0`` twice.

        Args:
            value: The value of this rank. It has to be picklable.

        Returns:
            A list with one entry per rank, the same on every rank. Entry ``i``
            is the value of rank ``i``.

        Example:
            >>> from vassi.optimization import Environment
            >>> env = Environment()
            >>> env.allgather(env.rank)
            [0]

        Note:
            Each value is pickled, sent and unpickled. This takes time for large
            values.
        """
        if self._comm is None or self._size == 1:
            return [value]
        result: list[T] = self._comm.allgather(value)
        return result

    def barrier(self) -> None:
        """Wait until all ranks have called this method.

        All ranks have to call this method at the same point of the script.
        If one of them does not, the others wait forever. Without MPI, or with
        one rank, the method returns at once.

        Example:
            >>> from vassi.optimization import Environment
            >>> Environment().barrier()
        """
        if self._comm is None or self._size == 1:
            return
        self._comm.Barrier()


# == Threads ==


@contextmanager
def pinned_to_one_thread() -> Generator[None]:
    """Limit BLAS and OpenMP to one thread inside the ``with`` block.

    numpy, scikit-learn and other packages use the libraries BLAS and OpenMP for
    parallel computations. By default, these often start one thread per CPU core.
    Use this function around such computations in a script that already runs
    several processes or threads. The threads of vassi are not affected. Their
    number is fixed when vassi first computes in parallel.

    :class:`~vassi.optimization.KFoldExperiment` does not use this function. A
    worker of a search gets its number of threads at its start, and the limit
    here would replace this number by one in every fit.

    Yields:
        ``None``. The limit applies inside the ``with`` block and is removed at
        its end.

    Example:
        >>> import numpy as np
        >>> from vassi.optimization.distributed import pinned_to_one_thread
        >>> with pinned_to_one_thread():
        ...     product = np.eye(4) @ np.eye(4)
        >>> float(product.trace())
        4.0
    """
    with threadpool_limits(limits=1):
        yield


_THREAD_ENV_KEYS: tuple[str, ...] = (
    # vassi reads this once, at its first parallel computation.
    "RAYON_NUM_THREADS",
    # BLAS, OpenMP and numexpr read these when they are loaded, and some of
    # them again at the first call. Existing values are overwritten. A value for
    # the whole rank, such as OMP_NUM_THREADS=64, is too large for one worker.
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    # polars reads this once, at its first computation.
    "POLARS_MAX_THREADS",
    # joblib, which scikit-learn uses, reads this at every call with a negative
    # n_jobs. A positive n_jobs is not limited.
    "LOKY_MAX_CPU_COUNT",
)


# Two threads that submit tasks would restore the values of each other.
_ENVIRONMENT_LOCK: Final = threading.Lock()


def _write_thread_variables(threads: int) -> None:
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = str(threads)


@contextmanager
def _thread_variables(threads: int) -> Generator[None]:
    """Write the variables, and restore them at the end of the block."""
    with _ENVIRONMENT_LOCK:
        before = {key: os.environ.get(key) for key in _THREAD_ENV_KEYS}
        try:
            _write_thread_variables(threads)
            yield
        finally:
            for key, value in before.items():
                if value is None:
                    _ = os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class _LimitedPool(ProcessPoolExecutor):
    """A pool whose workers inherit the variables with their number of threads.

    A worker imports the script before its initializer runs. If the script computes
    with vassi at its top level, the threads of vassi start during this import.
    """

    def __init__(self, n_jobs: int, threads_per_worker: int) -> None:
        super().__init__(
            max_workers=n_jobs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_pin_threads_in_worker,
            initargs=(threads_per_worker,),
        )
        self._threads_per_worker: int = threads_per_worker

    @override
    def submit[**P, T](
        self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        # The pool starts its workers in this method.
        with _thread_variables(self._threads_per_worker):
            return super().submit(fn, *args, **kwargs)


def _end_with_the_rank() -> None:
    """Wait until the rank has ended, and then end this worker.

    An idle worker reads its next task from a pipe. The writing end of this pipe is
    open in the rank and in every worker. It stays open if the rank is killed, and
    the workers would wait forever.

    A busy worker ends during its task. A computation that does not release the
    global interpreter lock, such as one of vassi, is finished first.
    """
    rank = multiprocessing.parent_process()
    if rank is not None:
        rank.join()
        # sys.exit would end only this thread.
        os._exit(1)


def _pin_threads_in_worker(threads_per_worker: int) -> None:
    """Prepare a new worker process.

    This function runs once per worker, before the first task is unpickled:

    1. It starts a thread that ends the worker if the rank is killed, also during a
       task. The thread is a daemon and does not delay the normal end of the worker.
    2. It restores the default handler for uncaught exceptions. An exception in
       the worker then does not stop the ranks.
    3. It writes the variables of ``_THREAD_ENV_KEYS`` again. The import of the script
       can have changed the inherited values.
    4. It sets the same limit with ``threadpool_limits`` for the libraries that
       are already loaded.

    Args:
        threads_per_worker: Number of threads that this worker may use.
    """
    threading.Thread(target=_end_with_the_rank, daemon=True).start()
    _reset_excepthook_in_worker()
    _write_thread_variables(threads_per_worker)
    _ = threadpool_limits(limits=threads_per_worker)


def resolve_threads_per_worker(n_jobs: int, threads_per_worker: int | None) -> int:
    """Compute the number of threads of each worker.

    :func:`~vassi.optimization.distributed.limited_process_pool` does this for its
    arguments. Call the function yourself to set the ``n_jobs`` of a
    classifier or to record the number.

    Args:
        n_jobs: Number of worker processes that share the CPUs.
        threads_per_worker: The number of threads, which is returned as given.
            Pass ``None`` to divide the CPUs of this process by ``n_jobs``,
            rounded down. The workers together then have at most one thread per
            CPU. The CPUs are counted as in
            :func:`~vassi.optimization.distributed.resolve_n_jobs`, but without
            the limit on Windows.

    Returns:
        The number of threads per worker, at least ``1``. With more workers
        than CPUs, the workers together have more threads than CPUs.

    Raises:
        ValueError: If ``n_jobs`` is less than ``1``.
        ValueError: If ``threads_per_worker`` is given and is less
            than ``1``.

    Example:
        >>> from vassi.optimization.distributed import resolve_threads_per_worker
        >>> resolve_threads_per_worker(4, 3)
        3
        >>> resolve_threads_per_worker(1_000_000, None)
        1
    """
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
    if threads_per_worker is not None:
        if threads_per_worker < 1:
            raise ValueError(
                f"threads_per_worker must be >= 1, got {threads_per_worker}"
            )
        return threads_per_worker
    return max(1, _cpu_count() // n_jobs)


# == Worker processes ==


@contextmanager
def limited_process_pool(
    n_jobs: int, *, threads_per_worker: int | None = None, rank: int | None = None
) -> Generator[ProcessPoolExecutor]:
    """Start worker processes that each have a limited number of threads.

    A worker starts as a new Python process and not as a copy of this one. If
    vassi has already computed in parallel in this process, a copy would wait
    forever in its first parallel computation.

    A new process does not have the objects of this one. Every submitted
    function, its arguments and its result are pickled and sent. Take this
    into account in your script:

    - A dataset cannot be sent. Pass a function that loads the dataset in the
      worker, usually with :meth:`~vassi.containers.dataset.Dataset.from_file`.
    - Define the submitted function, the factory for the extractor, the classes
      of the classifier and the parameters, and the functions for sampling,
      postprocessing and evaluation at the top level of a module. A lambda, a
      function defined inside another function or one from a notebook cell does
      not work in a worker.
    - A value that you assign to a module while the script runs is not changed
      in the workers. This includes the bounds in
      :data:`~vassi.optimization.PARAM_DEFAULTS`. Pass such a value as an
      argument, or assign it at the top level of the module that defines the
      submitted function.
      :func:`~vassi.optimization.run_optuna_hyperparameter_search` passes the
      bounds to its workers itself.

    Args:
        n_jobs: Number of worker processes to start.
        threads_per_worker: Number of threads that each worker may use. The
            worker starts with it in ``RAYON_NUM_THREADS``, ``OMP_NUM_THREADS``,
            ``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS``,
            ``NUMEXPR_NUM_THREADS``, ``POLARS_MAX_THREADS`` and
            ``LOKY_MAX_CPU_COUNT``, and applies it with ``threadpool_limits``. A
            classifier of scikit-learn with ``n_jobs=-1`` uses at most this
            number, but a positive ``n_jobs`` is not limited. Defaults to
            ``None``, which divides the CPUs of this process by the number of
            workers, as in
            :func:`~vassi.optimization.distributed.resolve_threads_per_worker`.
        rank: Index of the MPI rank that starts the workers. It is written to
            the log, and you can then tell the messages of several ranks
            apart. Defaults to ``None``, for a script without MPI. The message
            then does not name a rank.

    Yields:
        A :class:`~concurrent.futures.ProcessPoolExecutor` with these workers.

    Raises:
        ValueError: If ``n_jobs`` is less than ``1``, or more than 61 on Windows.
        ValueError: If ``threads_per_worker`` is given and is less
            than ``1``.

    Example:
        >>> from vassi.optimization.distributed import limited_process_pool
        >>> with limited_process_pool(2, threads_per_worker=1) as pool:
        ...     magnitudes = list(pool.map(abs, [-1, -2, -3]))
        >>> magnitudes
        [1, 2, 3]

    Note:
        In a script, call this function inside an
        ``if __name__ == "__main__":`` block. Each worker imports the script
        again when it starts. Without the block, it would start workers itself.
        The script then ends with a ``BrokenProcessPool`` error.

    Note:
        The number of threads per worker is logged at ``INFO`` by the logger
        ``vassi.optimization.distributed``, with the ``rank`` if you pass it.
        Set :mod:`logging` to ``INFO`` to read the number that was computed for
        ``threads_per_worker=None``.

    Warning:
        Read all results before the ``with`` block ends. The end of the block
        does not wait for the workers and does not raise their exceptions. It
        cancels the waiting tasks, apart from the first few in the queue. The
        workers still finish these few and the running tasks. Call
        :meth:`~concurrent.futures.Future.result` on every
        :class:`~concurrent.futures.Future` inside the block. This waits for
        the task and raises its exception.
    """
    threads = resolve_threads_per_worker(n_jobs, threads_per_worker)
    _LOGGER.info(
        "%sstarting %d worker processes, %d threads each",
        "" if rank is None else f"rank {rank}: ",
        n_jobs,
        threads,
    )
    pool = _LimitedPool(n_jobs, threads)
    try:
        yield pool
    except BrokenProcessPool as error:
        note = (
            "If the output above contains 'An attempt has been made to start a new "
            "process', the script starts the workers outside of an "
            '`if __name__ == "__main__":` block. Put the call inside such a block, '
            "because each worker imports the script. Otherwise, a worker crashed or "
            "was stopped, for example because the memory was full."
        )
        error.add_note(note)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
