"""Opt-in test of ``compare_settings`` with several MPI ranks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

from tests._mpi._launch import launch, needs_mpi
from tests._mpi._mpi_comparison_runner import tables_as_csv
from tests._optimization_fixtures import (
    WEIGHTS,
    FoldRecordingSampler,
    compare_weights,
    no_dataset,
    train_actors,
)

pytestmark = needs_mpi

_RANKS: Final = 2


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_mpi_ranks_share_the_runs_and_all_return_the_tables_of_one_process(
    tmp_path: Path, n_jobs: int
) -> None:
    result_path, of_ranks, of_one = (tmp_path / name for name in ("json", "a", "b"))
    of_ranks.mkdir()
    of_one.mkdir()
    returncode = launch(
        "_mpi_comparison_runner", result_path, of_ranks, n_jobs, ranks=_RANKS
    )
    assert returncode == 0
    sampler = FoldRecordingSampler(of_one)
    expected = compare_weights(sampling_function_factory=sampler)
    assert json.loads(result_path.read_text()) == [tables_as_csv(expected)] * _RANKS
    assert FoldRecordingSampler(of_ranks).recorded() == sampler.recorded()


def test_mpi_ranks_compute_and_store_only_the_missing_runs(tmp_path: Path) -> None:
    result_path, folder, stored = (tmp_path / name for name in ("json", "a", "b"))
    folder.mkdir()
    _ = compare_weights(seeds=[4], storage_path=stored)
    returncode = launch(
        "_mpi_comparison_runner", result_path, folder, 1, stored, ranks=_RANKS
    )
    assert returncode == 0
    computed = FoldRecordingSampler(folder).recorded()
    assert computed == sorted(train_actors([3, 5], k=2, group_by=None) * len(WEIGHTS))
    expected = compare_weights(storage_path=stored, dataset=no_dataset)
    assert json.loads(result_path.read_text()) == [tables_as_csv(expected)] * _RANKS
