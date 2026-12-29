"""Opt-in MPI integration test for the Environment collectives.

Gated by:
  - ``mpi4py`` importable
  - ``mpiexec`` on PATH
  - ``VASSI_RUN_MPI_TESTS=1`` env var

Spawns a child ``mpiexec -n 3 python -m tests._mpi._mpi_collectives_runner`` and
inspects the runner's JSON output. Three cases:
  1. ``test_mpi_gather_is_indexed_by_rank``, the ordering guarantee both
     collectives promise.
  2. ``test_mpi_gather_returns_none_off_the_root``, the half of
     ``gather`` a rank-0-only report cannot show.
  3. ``test_mpi_allgather_gives_every_rank_the_same_list``.

Three ranks rather than two: a three-element list pins the rank order
against a rotation as well as against a reversal, where a two-element
list rules out only the reversal.

The single-rank and no-mpi4py halves of the same contract are unit
tests in ``test_optimization_distributed.py``. The gate here matches
``test_optimization_search_mpi.py``'s, so a machine with no MPI runtime
runs neither.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from tests._mpi._launch import launch, needs_mpi
from tests._mpi._mpi_collectives_runner import contribution

pytestmark = needs_mpi

_RANKS: Final[int] = 3
"""How many ranks every launch below uses."""


def _run_collectives(tmp_path: Path) -> dict[str, object]:
    """Launch ``mpiexec -n 3`` and read the runner's JSON output."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    result_path = tmp_path / "result.json"
    returncode = launch(
        "_mpi_collectives_runner", result_path, ranks=_RANKS, timeout_seconds=60.0
    )
    assert returncode == 0
    assert result_path.exists()
    result: dict[str, object] = json.loads(result_path.read_text())
    assert result["size"] == _RANKS
    return result


def test_mpi_gather_is_indexed_by_rank(tmp_path: Path) -> None:
    """Rank 0 receives one entry per rank, entry ``i`` from rank ``i``.

    Each rank contributes ``contribution(rank)``, which differs from the
    rank index, so a list built in launch order or filled with rank
    indices fails here.
    """
    result = _run_collectives(tmp_path)
    assert result["gathered"] == [contribution(rank) for rank in range(_RANKS)]


def test_mpi_gather_returns_none_off_the_root(tmp_path: Path) -> None:
    """Only rank 0 receives the collection; the other ranks receive ``None``.

    The runner allgathers each rank's answer, so this reads what ranks 1
    and 2 got rather than inferring it from rank 0's return.
    """
    result = _run_collectives(tmp_path)
    assert result["gather_is_none"] == [False] + [True] * (_RANKS - 1)


def test_mpi_allgather_gives_every_rank_the_same_list(tmp_path: Path) -> None:
    """Every rank receives the same rank-indexed collection."""
    result = _run_collectives(tmp_path)
    expected = [contribution(rank) for rank in range(_RANKS)]
    assert result["allgathered"] == [expected] * _RANKS
