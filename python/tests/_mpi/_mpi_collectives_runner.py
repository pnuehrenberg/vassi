"""MPI runner for the Environment collectives.

Invoked with ``mpiexec -n N python -m tests._mpi._mpi_collectives_runner
<result.json>``. Every rank contributes ``contribution(rank)``, calls
:meth:`vassi.optimization.Environment.gather` and
:meth:`vassi.optimization.Environment.allgather`, and rank 0 writes a
``result.json`` with ``{"size": int, "gathered": list[int],
"gather_is_none": list[bool], "allgathered": list[list[int]]}``.

Only rank 0 writes the file. What another rank received is therefore
reported through a collective of its own: ``gather_is_none`` is an
allgather of each rank's answer to "did my gather return ``None``", and
``allgathered`` is an allgather of each rank's own allgather result.
Both are indexed by rank, which is how the parent test sees the
off-root half of ``gather`` and the every-rank half of ``allgather``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from vassi.optimization.distributed import Environment


def contribution(rank: int) -> int:
    """The value one rank contributes to a collective.

    Distinct per rank and different from the rank itself, so a list of
    contributions read back in the wrong order, or one filled with rank
    indices, fails the parent test's comparison.

    Args:
        rank: Index of the rank contributing the value.

    Returns:
        An integer derived from ``rank``.
    """
    return rank * 100 + 7


def main() -> None:
    result_path = Path(sys.argv[1])
    env = Environment(require_mpi=True)

    value = contribution(env.rank)
    gathered = env.gather(value)
    allgathered = env.allgather(value)

    every_gather_is_none = env.allgather(gathered is None)
    every_allgathered = env.allgather(allgathered)

    if env.is_root:
        out: dict[str, object] = {
            "size": env.size,
            "gathered": gathered,
            "gather_is_none": every_gather_is_none,
            "allgathered": every_allgathered,
        }
        _ = result_path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
