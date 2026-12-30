"""Unit tests for vassi.optimization.distributed."""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from copy import copy
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import override

import numpy as np
import pytest
from joblib import effective_n_jobs
from threadpoolctl import threadpool_info

from tests._paths import PYTHON
from vassi.optimization.distributed import (
    _THREAD_ENV_KEYS,  # pyright: ignore[reportPrivateUsage]  # tests own the contract
    Environment,
    limited_process_pool,
    per_trial_seed,
    per_worker_sampler_seed,
    pinned_to_one_thread,
    resolve_n_jobs,
    resolve_threads_per_worker,
    to_int_seed,
)

# -- to_int_seed ------------------------------------------------------------


def test_to_int_seed_int_passthrough() -> None:
    assert to_int_seed(42) == 42


def test_to_int_seed_generator_does_not_mutate_state() -> None:
    """The generator of the caller continues as if it had not been passed."""
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    _ = to_int_seed(rng_b)
    assert rng_a.uniform() == rng_b.uniform()


def test_to_int_seed_none_returns_int() -> None:
    seed = to_int_seed(None)
    assert isinstance(seed, int)
    assert seed > 0


def test_to_int_seed_int_rejects_out_of_range() -> None:
    """Int seed >= 2**32 raises rather than silently masking."""
    message = "random_state must be in [0, 2**32), got 1099511627776."
    with pytest.raises(ValueError, match=re.escape(message)):
        _ = to_int_seed(2**40)


def test_to_int_seed_int_rejects_negative() -> None:
    """Negative int seed raises rather than folding via two's complement."""
    message = "random_state must be in [0, 2**32), got -1."
    with pytest.raises(ValueError, match=re.escape(message)):
        _ = to_int_seed(-1)


# -- per_trial_seed --------------------------------------------------------


def test_per_trial_seed_collision_free_grid() -> None:
    """Exhaustive 4x4x16 = 256 grid; verify all distinct."""
    seeds = {
        per_trial_seed(0, r, w, t)
        for r in range(4)
        for w in range(4)
        for t in range(16)
    }
    assert len(seeds) == 256


def test_per_trial_seed_deterministic() -> None:
    a = per_trial_seed(42, 1, 2, 3)
    b = per_trial_seed(42, 1, 2, 3)
    assert a == b


def test_per_trial_seed_normalizes_like_any_other_seed() -> None:
    """A trial seed must survive ``to_int_seed`` unchanged.

    ``to_int_seed`` rejects anything outside ``[0, 2**32)``, so a wider
    per-trial seed would force every consumer that normalizes its seed to
    make an exception for this one source. Sweeps the same grid as the
    collision check, and from the largest base seed in range, because the
    width is a property of the generator rather than of one coordinate.
    """
    for rank in range(4):
        for worker in range(4):
            for trial in range(16):
                seed = per_trial_seed(2**32 - 1, rank, worker, trial)
                assert to_int_seed(seed) == seed


# -- per_worker_sampler_seed -----------------------------------------------


def test_per_worker_sampler_seed_differs_per_slot() -> None:
    """Exhaustive 8x8 grid of slots; every sampler seed is its own.

    Two workers seeded alike would propose the same points and cover
    half the space the run asked for, which is the failure this
    derivation exists to prevent.
    """
    seeds = {
        per_worker_sampler_seed(0, rank, worker)
        for rank in range(8)
        for worker in range(8)
    }
    assert len(seeds) == 64


def test_per_worker_sampler_seed_depends_on_nothing_but_the_slot() -> None:
    """A slot's seed is the same value on a later run of the same search.

    Purity is what makes the derivation survive a resume: it reads the
    run seed and the slot, so neither the number of workers around it
    nor the order they attached in can move it. The second call is
    therefore made after other slots have been derived and after the
    global numpy generator has been reseeded, the two kinds of state a
    resumed run cannot reproduce.
    """
    first = per_worker_sampler_seed(42, 1, 2)
    for rank in range(3):
        for worker in range(3):
            _ = per_worker_sampler_seed(42, rank, worker)
            _ = per_trial_seed(42, rank, worker, 0)
    np.random.seed(1234)
    assert per_worker_sampler_seed(42, 1, 2) == first


@pytest.mark.parametrize(
    ("int_seed", "rank", "worker_idx", "expected"),
    [
        (0, 0, 0, 214406649),
        (12345, 0, 0, 454515211),
        (12345, 1, 3, 3558800719),
        (2**32 - 1, 7, 2, 1098221482),
    ],
)
def test_the_sampler_seed_of_a_fresh_study_is_fixed(
    int_seed: int, rank: int, worker_idx: int, expected: int
) -> None:
    """A search repeated from its recorded seed proposes the same points."""
    assert per_worker_sampler_seed(int_seed, rank, worker_idx) == expected


def test_per_worker_sampler_seed_differs_per_number_of_existing_trials() -> None:
    """Each resumed run of a slot gets a stream of its own."""
    seeds = {
        per_worker_sampler_seed(0, rank, worker, existing_trials=existing)
        for rank in range(4)
        for worker in range(4)
        for existing in range(8)
    }
    assert len(seeds) == 128


def test_per_worker_sampler_seed_is_not_a_trial_seed() -> None:
    """The sampler stream and the per-trial stream share no coordinate.

    Reusing ``per_trial_seed(seed, rank, worker, 0)`` for the sampler
    would seed it with the fold seed of the worker's own first trial,
    tying two streams that decide different things. Sweeps the slot grid
    against the first sixteen trial numbers of each of its slots.
    """
    sampler_seeds = {
        per_worker_sampler_seed(7, rank, worker)
        for rank in range(4)
        for worker in range(4)
    }
    trial_seeds = {
        per_trial_seed(7, rank, worker, trial)
        for rank in range(4)
        for worker in range(4)
        for trial in range(16)
    }
    assert not sampler_seeds & trial_seeds


def test_per_worker_sampler_seed_normalizes_like_any_other_seed() -> None:
    """A sampler seed must survive ``to_int_seed`` unchanged.

    ``TPESampler`` forwards its seed to ``RandomState``, which is the
    consumer ``to_int_seed``'s range is drawn from, so a wider value
    would not reach the sampler at all.
    """
    for rank in range(4):
        for worker in range(4):
            seed = per_worker_sampler_seed(2**32 - 1, rank, worker)
            assert to_int_seed(seed) == seed


# -- resolve_n_jobs --------------------------------------------------------


def test_resolve_n_jobs_passthrough() -> None:
    assert resolve_n_jobs(1) == 1
    assert resolve_n_jobs(4) == 4


def test_resolve_n_jobs_none() -> None:
    assert resolve_n_jobs(None) == 1


def test_resolve_n_jobs_minus_one() -> None:
    n = resolve_n_jobs(-1)
    assert n >= 1


@pytest.mark.parametrize(("system", "workers"), [("win32", 61), ("linux", 128)])
def test_minus_one_does_not_exceed_the_limit_of_windows(
    system: str, workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    assert resolve_n_jobs(-1) == workers
    # The workers share all CPUs, also those above the limit.
    assert resolve_threads_per_worker(workers, None) == 128 // workers


def test_the_pool_has_the_limit_of_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    # The pool starts its workers with the first task.
    with limited_process_pool(61):
        pass
    with pytest.raises(ValueError, match="61"), limited_process_pool(62):
        pass


def test_more_workers_than_windows_allows_are_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert resolve_n_jobs(62) == 62
    monkeypatch.setattr(sys, "platform", "win32")
    assert resolve_n_jobs(61) == 61
    with pytest.raises(ValueError, match="at most 61 on Windows, got 62"):
        _ = resolve_n_jobs(62)


def test_resolve_n_jobs_invalid() -> None:
    with pytest.raises(ValueError):
        _ = resolve_n_jobs(0)
    with pytest.raises(ValueError):
        _ = resolve_n_jobs(-2)


# -- Environment ------------------------------------------------------------


def test_environment_single_rank_stub() -> None:
    """Environment() with size==1 (no multi-rank MPI launcher) behaves as a stub."""
    env = Environment()
    assert env.size == 1
    assert env.rank == 0
    assert env.is_root is True
    assert env.bcast(42) == 42
    env.barrier()  # no-op


def test_environment_bcast_round_trip_types() -> None:
    env = Environment()
    assert env.bcast(1) == 1
    assert env.bcast("hello") == "hello"
    assert env.bcast((1, 2)) == (1, 2)
    assert env.bcast({"a": 1}) == {"a": 1}


def test_environment_gather_single_rank_returns_a_one_element_list() -> None:
    """The lone rank is the root, so it receives its own value in a list.

    The list is the point: a script written against ``gather`` iterates
    what it gets back, and a single-rank run that returned the bare value
    would iterate a dict's keys or a string's characters instead.
    """
    env = Environment()
    assert env.is_root is True
    assert env.gather({"score": 0.5}) == [{"score": 0.5}]
    assert env.gather(1) == [1]
    assert env.gather("hello") == ["hello"]
    assert env.gather((1, 2)) == [(1, 2)]


def test_environment_allgather_single_rank_returns_a_one_element_list() -> None:
    env = Environment()
    assert env.allgather({"score": 0.5}) == [{"score": 0.5}]
    assert env.allgather(1) == [1]
    assert env.allgather("hello") == ["hello"]
    assert env.allgather((1, 2)) == [(1, 2)]


def test_environment_without_mpi4py_is_the_single_rank_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking the mpi4py import leaves every collective on its stub path.

    ``None`` in :data:`sys.modules` makes ``from mpi4py import MPI``
    raise :exc:`ImportError`, which is the branch an interpreter without
    mpi4py installed takes.
    """
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    env = Environment()
    assert env._comm is None  # pyright: ignore[reportPrivateUsage]  # the stub path
    assert env.size == 1
    assert env.rank == 0
    assert env.is_root is True
    assert env.bcast(42) == 42
    assert env.gather(42) == [42]
    assert env.allgather(42) == [42]


def test_environment_requires_mpi_raises_without_mpi4py(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    message = r"Environment\(require_mpi=True\) cannot import mpi4py: .*sys\.modules"
    with pytest.raises(RuntimeError, match=message):
        _ = Environment(require_mpi=True)


@pytest.mark.parametrize("require_mpi", [False, True])
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("cannot load MPI library"),
        ImportError("libmpi.so.40: cannot open shared object file"),
        ModuleNotFoundError("No module named 'mpi4py.libs'", name="mpi4py.libs"),
    ],
)
def test_environment_without_an_mpi_library_names_the_solutions(
    error: Exception, require_mpi: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mpi4py raises such an error at the import of ``mpi4py.MPI``."""

    class WithoutLibrary(ModuleType):
        @override
        def __getattr__(self, name: str) -> object:
            if name == "MPI":
                raise copy(error)
            raise AttributeError(name)

    monkeypatch.setitem(sys.modules, "mpi4py", WithoutLibrary("mpi4py"))
    with pytest.raises(type(error), match=re.escape(str(error))) as raised:
        _ = Environment(require_mpi=require_mpi)
    (note,) = raised.value.__notes__
    assert "module load" in note
    assert "pip uninstall mpi4py" in note


# -- pinned_to_one_thread ---------------------------------------------------


def test_pinned_to_one_thread_pins_threadpool() -> None:
    with pinned_to_one_thread():
        info = threadpool_info()
        for entry in info:
            assert entry["num_threads"] == 1, f"unpinned: {entry}"


# -- resolve_threads_per_worker -------------------------------------------


def test_resolve_threads_per_worker_explicit_passthrough() -> None:
    assert resolve_threads_per_worker(4, 3) == 3
    assert resolve_threads_per_worker(1, 8) == 8


def test_resolve_threads_per_worker_explicit_invalid() -> None:
    with pytest.raises(ValueError):
        _ = resolve_threads_per_worker(2, 0)
    with pytest.raises(ValueError):
        _ = resolve_threads_per_worker(2, -1)


def test_resolve_threads_per_worker_rejects_zero_n_jobs() -> None:
    """n_jobs < 1 raises with a clearer message than ZeroDivisionError."""
    with pytest.raises(ValueError, match="n_jobs must be >= 1"):
        _ = resolve_threads_per_worker(0, None)


def _rank_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def test_resolve_threads_per_worker_default_divides_cpu_by_n_jobs() -> None:
    """Contract pin: default formula is ``max(1, cpu_count // n_jobs)``.

    Replicates the production formula intentionally, so it fails if the
    formula or the docs drift apart. Pair with the invariants test
    below, which verifies the *properties* the formula must satisfy.
    """
    cpu = _rank_cpu_count()
    assert resolve_threads_per_worker(2, None) == max(1, cpu // 2)
    assert resolve_threads_per_worker(cpu * 4, None) == 1


def test_resolve_threads_per_worker_default_invariants() -> None:
    """Structural properties any correct default must satisfy."""
    cpu = _rank_cpu_count()
    results = [resolve_threads_per_worker(n, None) for n in range(1, cpu * 4 + 1)]

    # Never zero, never exceeds the rank's CPU budget.
    assert all(1 <= r <= cpu for r in results)
    # Monotone non-increasing: more workers give a smaller (or equal) budget.
    assert all(a >= b for a, b in pairwise(results))
    # Saturates at 1 once n_jobs >= cpu (budget cannot subdivide further).
    assert all(r == 1 for r in results[cpu - 1 :])
    # Total worker thread budget never exceeds cpu when n_jobs <= cpu.
    for n_jobs, r in enumerate(results[:cpu], start=1):
        assert r * n_jobs <= cpu, (
            f"over-subscription at n_jobs={n_jobs}: {r} * {n_jobs} > {cpu}"
        )


# -- limited_process_pool ---------------------------------------------------


def _assert_worker_initialized(expected_threads: str) -> None:
    """Worker probe: excepthook reset + every variable for the threads pinned."""
    if sys.excepthook is not sys.__excepthook__:
        raise RuntimeError("worker did not reset sys.excepthook")
    for key in _THREAD_ENV_KEYS:
        value = os.environ.get(key)
        if value != expected_threads:
            raise RuntimeError(
                f"worker did not pin {key}={expected_threads}, got {value!r}"
            )


def test_limited_process_pool_initializes_worker_state() -> None:
    """Explicit threads_per_worker=1 sets every variable and resets excepthook."""
    with limited_process_pool(2, threads_per_worker=1) as pool:
        f1 = pool.submit(_assert_worker_initialized, "1")
        f2 = pool.submit(_assert_worker_initialized, "1")
        _ = f1.result()
        _ = f2.result()


def test_limited_process_pool_passes_explicit_thread_budget() -> None:
    """Explicit threads_per_worker=3 propagates to every variable."""
    with limited_process_pool(2, threads_per_worker=3) as pool:
        f1 = pool.submit(_assert_worker_initialized, "3")
        f2 = pool.submit(_assert_worker_initialized, "3")
        _ = f1.result()
        _ = f2.result()


def test_limited_process_pool_overwrites_parent_thread_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers do not inherit a number that is exported for the whole rank."""
    for key in _THREAD_ENV_KEYS:
        monkeypatch.setenv(key, "99")
    with limited_process_pool(2, threads_per_worker=2) as pool:
        f1 = pool.submit(_assert_worker_initialized, "2")
        f2 = pool.submit(_assert_worker_initialized, "2")
        _ = f1.result()
        _ = f2.result()


def test_all_cpus_of_scikit_learn_are_the_threads_of_the_worker() -> None:
    """joblib counts them for the ``n_jobs`` of a classifier of scikit-learn."""
    with limited_process_pool(1, threads_per_worker=1) as pool:
        jobs = list(pool.map(effective_n_jobs, [-1, 4, None]))
    assert jobs == [1, 4, 1]


def _compute_for_minutes() -> None:
    end = time.monotonic() + 300
    while time.monotonic() < end:
        pass


def _kill_the_main_process() -> None:
    """Kill this process while one of its workers computes and the other one waits."""
    with limited_process_pool(2, threads_per_worker=1) as pool:
        _ = pool.submit(_compute_for_minutes)
        # The other worker runs this task, because the first one is still busy.
        _ = pool.submit(abs, -1).result()
        os.kill(os.getpid(), signal.SIGKILL)


_PLAIN_SCRIPT = """\
from vassi.optimization.distributed import limited_process_pool

with limited_process_pool(1) as pool:
    print(pool.submit(abs, -1).result())
"""


_SCRIPT_WITH_VARIABLES = """\
import os

from vassi.optimization.distributed import _THREAD_ENV_KEYS, limited_process_pool

at_import = {os.environ.get(key) for key in _THREAD_ENV_KEYS}


def variables(_):
    return at_import | {os.environ.get(key) for key in _THREAD_ENV_KEYS}


if __name__ == "__main__":
    with limited_process_pool(2, threads_per_worker=3) as pool:
        print(*pool.map(variables, range(2)))
    print({os.environ.get(key) for key in _THREAD_ENV_KEYS} == at_import)
else:
    os.environ["OMP_NUM_THREADS"] = "64"
"""


def _run_script(folder: Path, text: str) -> subprocess.CompletedProcess[str]:
    script = folder / "script.py"
    _ = script.write_text(text)
    return subprocess.run(
        [sys.executable, script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_a_worker_has_its_limit_when_it_imports_the_script(tmp_path: Path) -> None:
    """vassi starts its threads once, and the script can already compute with it."""
    done = _run_script(tmp_path, _SCRIPT_WITH_VARIABLES)
    assert done.stdout.splitlines() == ["{'3'} {'3'}", "True"], done.stderr


@pytest.fixture
def frequent_thread_switches() -> Generator[None]:
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(interval)


@pytest.mark.usefixtures("frequent_thread_switches")
def test_threads_that_submit_at_the_same_time_leave_the_variables_unchanged() -> None:
    before = dict(os.environ)
    with (
        limited_process_pool(1, threads_per_worker=3) as pool,
        ThreadPoolExecutor(4) as threads,
    ):
        tasks = list(threads.map(lambda n: pool.submit(abs, -n), range(400)))
        assert [task.result() for task in tasks] == list(range(400))
    assert dict(os.environ) == before


def test_the_error_of_a_plain_script_names_the_missing_block(tmp_path: Path) -> None:
    done = _run_script(tmp_path, _PLAIN_SCRIPT)
    above, _, last = done.stderr.rpartition("BrokenProcessPool: ")
    assert 'if __name__ == "__main__":' in last
    cause = "An attempt has been made to start a new process"
    assert cause in above
    assert cause in last


def test_the_error_of_a_killed_worker_names_other_causes() -> None:
    with (
        pytest.raises(BrokenProcessPool) as raised,
        limited_process_pool(1, threads_per_worker=1) as pool,
    ):
        pool.submit(os._exit, 1).result()
    (note,) = raised.value.__notes__
    assert note.startswith("If the output above contains 'An attempt has been made")
    assert "Otherwise, a worker crashed or was stopped" in note


@pytest.mark.skipif(
    sys.platform == "win32", reason="workers do not inherit the pipe on Windows"
)
def test_the_workers_end_with_a_main_process_that_is_killed() -> None:
    function = _kill_the_main_process.__name__
    command = f"from {__name__} import {function}; {function}()"
    with subprocess.Popen(
        [sys.executable, "-c", command],
        cwd=PYTHON,
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as main:
        try:
            # The workers inherit the pipe. It closes when all of them have ended.
            _ = main.communicate(timeout=60)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(main.pid, signal.SIGKILL)
    assert main.returncode == -signal.SIGKILL


def test_install_mpi_abort_excepthook_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated _install_... calls do not nest the wrapper hook."""
    from unittest.mock import Mock

    from vassi.optimization.distributed import (
        _install_mpi_abort_excepthook,  # pyright: ignore[reportPrivateUsage]  # tests own the contract
    )

    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    comm = Mock()
    _install_mpi_abort_excepthook(comm)
    first = sys.excepthook
    _install_mpi_abort_excepthook(comm)
    assert sys.excepthook is first  # not re-wrapped


def test_limited_process_pool_pins_the_budget_it_derived() -> None:
    """A caller that passes none gets the divided allocation in every worker."""
    expected = str(resolve_threads_per_worker(2, None))
    with limited_process_pool(2) as pool:
        f1 = pool.submit(_assert_worker_initialized, expected)
        f2 = pool.submit(_assert_worker_initialized, expected)
        _ = f1.result()
        _ = f2.result()


def test_the_pool_log_names_the_rank_it_belongs_to(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A log merged from several ranks is read one rank at a time."""
    with caplog.at_level(logging.INFO, logger="vassi.optimization.distributed"):
        with limited_process_pool(2, threads_per_worker=2, rank=3) as pool:
            _ = pool.submit(abs, -1).result()
    assert "rank 3: starting 2 worker processes, 2 threads each" in caplog.text


def test_opening_the_pool_logs_the_thread_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The log line is where a standalone caller reads the derived budget."""
    with caplog.at_level(logging.INFO, logger="vassi.optimization.distributed"):
        with limited_process_pool(2, threads_per_worker=3) as pool:
            _ = pool.submit(abs, -1).result()
    assert "2 worker processes, 3 threads each" in caplog.text
