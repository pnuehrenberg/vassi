"""MPI runner for ``compare_settings``.

Invoked with ``mpiexec -n N python -m tests._mpi._mpi_comparison_runner <result.json>
<folder> <n_jobs> [<storage_path>]``.
Every rank calls :func:`_optimization_fixtures.compare_weights`. Rank 0 writes
``result.json`` with one list per rank, which contains the tables of the
comparison as CSV. The train actors of every fold are written to ``folder``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests._optimization_fixtures import (
    FoldRecordingSampler,
    compare_weights,
    tiny_dataset_factory,
)
from vassi.optimization import Environment, SettingsComparison


def tables_as_csv(comparison: SettingsComparison) -> list[str]:
    tables = (comparison.summary, comparison.scores, comparison.option_scores)
    return [table.write_csv() for table in tables]


def main() -> None:
    result_path, folder, n_jobs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    comparison = compare_weights(
        # A rank that runs its cross-validations itself takes the dataset.
        dataset=tiny_dataset_factory() if n_jobs == 1 else tiny_dataset_factory,
        n_jobs=n_jobs,
        storage_path=sys.argv[4] if len(sys.argv) > 4 else None,
        sampling_function_factory=FoldRecordingSampler(folder),
    )
    env = Environment(require_mpi=True)
    of_ranks = env.gather(tables_as_csv(comparison))
    if env.is_root:
        _ = result_path.write_text(json.dumps(of_ranks))


if __name__ == "__main__":
    main()
