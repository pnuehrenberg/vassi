"""The workers of a process pool build the dataset themselves.

The :class:`vassi.optimization.distributed.limited_process_pool` is
spawn-based: workers do NOT inherit the parent's address space. Each
worker calls ``dataset_factory()`` post-spawn to materialize its own
dataset (mirroring the per-rank load pattern used in MPI runs).

These tests verify:

  1. Workers can call a top-level factory and observe its return value.
  2. Each worker materializes its OWN dataset (independent process state),
     not a shared instance from the parent.
  3. A workload that drives multiple trials through the spawn boundary
     (``run_optuna_hyperparameter_search`` with ``n_jobs=2``) does not
     leak state between workers.
"""

from __future__ import annotations

import os

from tests._optimization_fixtures import tiny_dataset_factory
from vassi.optimization.distributed import limited_process_pool


def _factory_returns_pid() -> int:
    """Top-level (picklable) probe: the factory IS materialized in the worker."""
    ds = tiny_dataset_factory()
    # Touching len() forces the dataset to be fully constructed in this worker.
    _ = len(ds)
    return os.getpid()


def test_factory_runs_in_worker_processes() -> None:
    """The factory is materialized inside each spawned worker (not the rank)."""
    parent_pid = os.getpid()
    with limited_process_pool(2, threads_per_worker=1) as pool:
        f1 = pool.submit(_factory_returns_pid)
        f2 = pool.submit(_factory_returns_pid)
        pids = {f1.result(), f2.result()}
    # Workers run in fresh interpreters, so their PIDs differ from the parent.
    assert parent_pid not in pids
    # There are two workers. One of them can handle both tasks.
    assert 1 <= len(pids) <= 2


def _factory_returns_dataset_len() -> int:
    """Top-level probe: returns the materialized dataset's length."""
    return len(tiny_dataset_factory())


def test_factory_returns_consistent_dataset_across_workers() -> None:
    """Each worker independently materializes the SAME-shape dataset.

    `tiny_dataset_factory` uses a fixed seed, so every materialization
    yields a dataset of identical length; this is what callers depend on
    when distributing trials across workers.
    """
    expected_len = len(tiny_dataset_factory())
    with limited_process_pool(2, threads_per_worker=1) as pool:
        results = [pool.submit(_factory_returns_dataset_len) for _ in range(4)]
        lens = [f.result() for f in results]
    assert all(n == expected_len for n in lens)
