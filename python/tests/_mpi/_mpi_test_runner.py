"""MPI test runner.

Invoked with ``mpiexec -n N python -m tests._mpi._mpi_test_runner <args.json>
<result.json>``.
Reads run config from args.json, runs
:func:`vassi.optimization.search.run_optuna_hyperparameter_search`, and on
rank 0 writes a ``result.json`` with ``{"n_trials": int, "best_value":
float | None, "trial_states": list[str], "seeds": list[list[int]],
"weights": list[float], "user_attrs": list[dict]}``.

``seeds`` is one ``[trial_number, seed]`` pair per trial, read back from
what :class:`_optimization_fixtures.SeedRecordingCollector` stamped on
the trial: it is the only per-trial channel that survives both a spawned
worker and the journal, so it is how the parent test sees the seed a
rank derived. ``weights`` is the continuous dimension of every trial, in
trial order, which is what lets the parent compare two runs without
reading agreement into two booleans that coincide often. ``user_attrs``
holds the attributes of the study each rank returned, in rank order.
With ``folds_directory`` in args.json, the search is grouped by animal
and writes the train actors of every fold to that directory. The
values in ``first_weights`` are the ``weight`` of the ``first_trials``.

The non-trivial part is the ``force_rank1_failure`` path: rank 1 raises
*before* entering the search, so the parent test can verify that the MPI
Abort excepthook installed by ``Environment.__init__`` tears down rank 0
without a collective deadlock.

``ContinuousParams`` is imported and not defined in ``main()``. With ``n_jobs > 1``,
each rank starts worker processes, which import the class by its module and name.
They find ``tests`` because ``python/`` is on ``PYTHONPATH``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests._optimization_fixtures import (
    ContinuousParams,
    FoldRecordingSampler,
    SeededSamplerFactory,
    SeedRecordingCollector,
    StubClassifier,
    by_animal,
    recorded_trial_seeds,
    tiny_dataset_factory,
    tiny_factory,
)
from vassi.optimization.distributed import Environment
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import run_optuna_hyperparameter_search


def main() -> None:
    args_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])
    config = json.loads(args_path.read_text())

    # One Environment for the whole runner. A second one would call Get_size and
    # Get_rank again.
    env = Environment(require_mpi=True)

    if bool(config.get("force_rank1_failure")) and env.rank == 1:
        raise RuntimeError("forced failure on rank 1 for excepthook test")

    folds_directory = config["folds_directory"]
    n_jobs = int(config["n_jobs"])
    study = run_optuna_hyperparameter_search(
        ContinuousParams,
        # A rank that runs its trials itself takes the dataset.
        tiny_dataset_factory() if n_jobs == 1 else tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=int(config["num_trials"]),
        k=2,
        sampling_function_factory=(
            SeededSamplerFactory()
            if folds_directory is None
            else FoldRecordingSampler(Path(folds_directory))
        ),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=int(config["random_state"]),
        n_jobs=n_jobs,
        storage_path=config["storage_path"],
        metrics_collector=SeedRecordingCollector(),
        group_by=None if folds_directory is None else by_animal(),
        same_folds=bool(config["same_folds"]),
        first_trials=[
            {
                "balance_sample_weights": True,
                "use_sliding_window_features": False,
                "weight": weight,
            }
            for weight in config["first_weights"]
        ],
    )

    user_attrs = env.gather(dict(study.user_attrs))
    if env.is_root:
        out: dict[str, object] = {
            "n_trials": len(study.trials),
            "best_value": study.best_value,
            "trial_states": [t.state.name for t in study.trials],
            "seeds": [
                [number, seed] for number, seed in recorded_trial_seeds(study).items()
            ],
            "weights": [float(t.params["weight"]) for t in study.trials],
            "user_attrs": user_attrs,
        }
        _ = result_path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
