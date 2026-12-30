"""Opt-in MPI integration test for the optimization search.

The environment variable ``VASSI_RUN_MPI_TESTS=1`` requests these tests. They fail
without mpi4py or ``mpiexec``.

Spawns a child ``mpiexec -n 2 python -m tests._mpi._mpi_test_runner`` and inspects
the runner's JSON output. Nine cases:
  1. ``test_mpi_pure_two_ranks``, ``n_jobs=1`` on each of 2 ranks.
  2. ``test_mpi_hybrid_two_ranks_two_jobs``, ``n_jobs=2`` on each of 2
     ranks.
  3. ``test_mpi_rank_failure_aborts_quickly``, rank 1 raises before
     the collective; the MPI Abort excepthook should tear down rank 0.
  4. ``test_mpi_seeds_every_trial_from_a_rank_slot``, the distributed
     row of the per-trial-seed column.
  5. ``test_mpi_ranks_suggest_different_parameters``, the distributed
     row of the suggested-parameter column.
  6. ``test_mpi_resumed_ranks_suggest_new_parameters``, the seed of a
     resumed launch.
  7. ``test_mpi_every_rank_returns_the_same_attributes``, the record of
     the run without a ``storage_path``.
  8. ``test_mpi_ranks_keep_the_blocks_of_a_grouping_together``, with one
     and with two jobs per rank.
  9. ``test_mpi_ranks_share_the_folds_and_the_first_trials``, with one
     and with two jobs per rank.

Cases 4 and 5 are this file's half of the reproducibility matrix; the
other four rows, and the mechanism behind this one, are in
``test_optimization_reproducibility.py``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

from tests._mpi._launch import launch, needs_mpi
from tests._optimization_fixtures import FoldRecordingSampler, by_animal, train_actors
from vassi.optimization.distributed import per_trial_seed

pytestmark = needs_mpi

_RANKS: Final[int] = 2
"""How many ranks every launch below uses."""

_SEARCH_SEED: Final[int] = 12345
"""The ``random_state`` every launch runs under."""


def _run_mpi(
    tmp_path: Path,
    n_jobs: int,
    num_trials: int,
    *,
    force_failure: bool = False,
    storage_path: Path | None = None,
    folds_directory: Path | None = None,
    same_folds: bool = False,
    first_weights: Sequence[float] = (),
    timeout_seconds: float = 120.0,
) -> tuple[int, dict[str, object] | None]:
    """Launch ``mpiexec -n 2`` and read the runner's JSON output."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    args_path = tmp_path / "args.json"
    result_path = tmp_path / "result.json"
    _ = args_path.write_text(
        json.dumps(
            {
                "n_jobs": n_jobs,
                "num_trials": num_trials,
                "random_state": _SEARCH_SEED,
                "force_rank1_failure": force_failure,
                "storage_path": None if storage_path is None else str(storage_path),
                "folds_directory": folds_directory and str(folds_directory),
                "same_folds": same_folds,
                "first_weights": list(first_weights),
            }
        )
    )
    returncode = launch(
        "_mpi_test_runner",
        args_path,
        result_path,
        ranks=_RANKS,
        timeout_seconds=timeout_seconds,
    )
    result: dict[str, object] | None = None
    if result_path.exists():
        result = json.loads(result_path.read_text())
    return returncode, result


def test_mpi_pure_two_ranks(tmp_path: Path) -> None:
    """n_jobs=1 across 2 ranks: each rank runs a slice; total 4 trials."""
    rc, result = _run_mpi(tmp_path, n_jobs=1, num_trials=4)
    assert rc == 0
    assert result is not None
    assert result["n_trials"] == 4


def test_mpi_hybrid_two_ranks_two_jobs(tmp_path: Path) -> None:
    """n_jobs=2 on each of 2 ranks: 4 concurrent workers, total 4 trials."""
    rc, result = _run_mpi(tmp_path, n_jobs=2, num_trials=4)
    assert rc == 0
    assert result is not None
    assert result["n_trials"] == 4


def test_mpi_rank_failure_aborts_quickly(tmp_path: Path) -> None:
    """Rank 1 raises, so the excepthook tears down rank 0 without a deadlock.

    A successful test here means the run terminates within the timeout
    and with a non-zero exit code. If the excepthook were missing or
    broken, rank 0 would block on the next collective forever and the
    run would hit the ``timeout`` parameter of ``subprocess.run``.
    """
    rc, _result = _run_mpi(
        tmp_path, n_jobs=1, num_trials=4, force_failure=True, timeout_seconds=30.0
    )
    assert rc != 0, "expected non-zero exit when rank 1 raises"


def _seed_pairs(result: dict[str, object]) -> list[tuple[int, int]]:
    """The runner's ``[trial_number, seed]`` pairs, as ints."""
    raw = result["seeds"]
    assert isinstance(raw, list)
    return [(int(entry[0]), int(entry[1])) for entry in raw]


def _weights(result: dict[str, object]) -> list[float]:
    """The runner's continuous dimension, one value per trial."""
    raw = result["weights"]
    assert isinstance(raw, list)
    return [float(value) for value in raw]


def _rank_of_each_trial(result: dict[str, object]) -> dict[int, int]:
    """Recover the rank each trial's seed came from.

    Each rank runs its slice with ``worker_idx`` fixed at 0, so trial
    ``n``'s seed is ``per_trial_seed(random_state, rank, 0, n)`` for one
    of the ranks. A trial's seed is matched against the candidates of
    its own trial number, never against another trial's, so a seed that
    is derivable but from the wrong number fails rather than being
    attributed to some rank. The counterpart of
    ``test_optimization_reproducibility.py``'s ``_slot_of_each_trial``,
    over the runner's JSON rather than a study.

    Raises:
        AssertionError: If a trial's seed matches no rank, which means
            it was not derived from ``random_state`` and that trial
            number.
    """
    ranks: dict[int, int] = {}
    for number, seed in _seed_pairs(result):
        candidates = {
            per_trial_seed(_SEARCH_SEED, rank, 0, number): rank
            for rank in range(_RANKS)
        }
        assert seed in candidates, f"trial {number} ran under an unrelated seed {seed}"
        ranks[number] = candidates[seed]
    return ranks


def test_mpi_seeds_every_trial_from_a_rank_slot(tmp_path: Path) -> None:
    """A rank's per-trial seed comes from its own slot of the grid.

    Which rank picks up which trial number is decided by the race to the
    journal and is not asserted; that every seed is derivable from
    ``random_state`` and the trial's own number is. The grid holds two
    candidates per trial, so a seed drawn from anywhere else would land
    in it with probability ``2 / 2**32``.
    """
    rc, result = _run_mpi(tmp_path, n_jobs=1, num_trials=4)
    assert rc == 0
    assert result is not None
    assert sorted(_rank_of_each_trial(result)) == [0, 1, 2, 3]


def _weights_by_rank(result: dict[str, object]) -> dict[int, list[float]]:
    """Group the continuous dimension by the rank that proposed it.

    The runner writes its seed pairs and its weights in trial order, so
    the two at one position belong to one trial. Values are sorted per
    rank because the order the journal recorded them in is a race and
    carries no claim.
    """
    grouped: dict[int, list[float]] = {}
    ranks = _rank_of_each_trial(result)
    numbers = [number for number, _ in _seed_pairs(result)]
    for number, weight in zip(numbers, _weights(result), strict=True):
        grouped.setdefault(ranks[number], []).append(weight)
    return {rank: sorted(values) for rank, values in grouped.items()}


def test_mpi_ranks_suggest_different_parameters(tmp_path: Path) -> None:
    """The two ranks of one launch propose from two different seeds.

    Each rank seeds its sampler from ``random_state`` and its own
    ``(rank, worker_idx)`` slot, because the journal carries no sampler
    from the rank that created the study. Two ranks seeded alike would
    propose the same two points and cover half the space the launch
    asked for; ``float64`` draws from two seeds agree by chance with
    probability on the order of ``2**-53``.

    What two *launches* propose is deliberately not asserted: each
    proposal follows from the rank's seed and the trials the journal
    held when it asked, and the race between the ranks decides the
    latter.
    """
    rc, result = _run_mpi(tmp_path, n_jobs=1, num_trials=4)
    assert rc == 0
    assert result is not None
    by_rank = _weights_by_rank(result)
    assert sorted(by_rank) == [0, 1]
    assert by_rank[0] != by_rank[1]


def test_mpi_resumed_ranks_suggest_new_parameters(tmp_path: Path) -> None:
    """Every rank mixes in the trial count rank 0 read before the first trial."""
    storage_path = tmp_path / "study.log"
    weights: list[float] = []
    for num_trials in (4, 8):
        rc, result = _run_mpi(
            tmp_path, n_jobs=1, num_trials=num_trials, storage_path=storage_path
        )
        assert rc == 0
        assert result is not None
        weights = _weights(result)
    assert len(weights) == 8
    assert len(set(weights)) == 8


def test_mpi_every_rank_returns_the_same_attributes(tmp_path: Path) -> None:
    rc, result = _run_mpi(tmp_path, n_jobs=2, num_trials=4)
    assert rc == 0
    assert result is not None
    by_rank = result["user_attrs"]
    assert isinstance(by_rank, list)
    assert len(by_rank) == _RANKS
    assert by_rank[0]["seed"] == _SEARCH_SEED
    assert by_rank[0]["threads_per_worker"] >= 1
    assert by_rank[1] == by_rank[0]


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_mpi_ranks_keep_the_blocks_of_a_grouping_together(
    tmp_path: Path, n_jobs: int
) -> None:
    folds_directory = tmp_path / "folds"
    folds_directory.mkdir()
    rc, result = _run_mpi(
        tmp_path, n_jobs=n_jobs, num_trials=4, folds_directory=folds_directory
    )
    assert rc == 0
    assert result is not None
    seeds = [seed for _, seed in _seed_pairs(result)]
    folds = FoldRecordingSampler(folds_directory).recorded()
    assert len(folds) == 4 * 2
    assert folds == train_actors(seeds, k=2, group_by=by_animal())


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_mpi_ranks_share_the_folds_and_the_first_trials(
    tmp_path: Path, n_jobs: int
) -> None:
    folds_directory = tmp_path / "folds"
    folds_directory.mkdir()
    rc, result = _run_mpi(
        tmp_path,
        n_jobs=n_jobs,
        num_trials=4,
        folds_directory=folds_directory,
        same_folds=True,
        first_weights=[0.25, 0.5],
    )
    assert rc == 0
    assert result is not None
    weights = _weights(result)
    assert len(weights) == 4
    assert weights[:2] == [0.25, 0.5]
    folds = FoldRecordingSampler(folds_directory).recorded()
    assert folds == train_actors([_SEARCH_SEED] * 4, k=2, group_by=by_animal())
