"""Scorer naming and identity, and the study-level pinning built on them."""

from __future__ import annotations

import functools
import os
import pickle
import subprocess
import sys
from pathlib import Path

import optuna
import pytest

import vassi.optimization.scoring as scoring_module
from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from tests._paths import PYTHON
from vassi.optimization._records import metric_record, pin_records, scorer_identity
from vassi.optimization.experiment import as_factory
from vassi.optimization.helpers import without_postprocessing
from vassi.optimization.pipeline import PARAM_DEFAULTS
from vassi.optimization.scoring import (
    ScoringFn,
    macro_f1_all_levels,
    macro_f1_foreground_all_levels,
    macro_f1_timestamp,
    make_scorer,
)
from vassi.optimization.search import (
    _run_k_fold_experiment,  # pyright: ignore[reportPrivateUsage]
    _SearchSpec,  # pyright: ignore[reportPrivateUsage]
    run_optuna_hyperparameter_search,
)


def test_every_builtin_scorer_is_named_after_its_binding() -> None:
    """The pair confused on a prior run differ only by ``foreground_only``."""
    assert macro_f1_all_levels.__name__ == "macro_f1_all_levels"
    assert macro_f1_foreground_all_levels.__name__ == "macro_f1_foreground_all_levels"
    assert macro_f1_timestamp.__name__ == "macro_f1_timestamp"


def test_named_scorers_survive_pickling() -> None:
    """Spawned workers deserialize the scorer by module and qualified name."""
    restored = pickle.loads(pickle.dumps(macro_f1_all_levels))
    assert restored.__name__ == "macro_f1_all_levels"


def test_make_scorer_is_public_and_names_what_it_builds() -> None:
    scorer = make_scorer(name="custom_macro", on="timestamp", foreground_only=False)
    assert scorer.__name__ == "custom_macro"


def test_a_plain_function_satisfies_the_protocol() -> None:
    """The documented extension path: a plain def carries __name__ already."""

    def my_metric(result: object) -> float:
        del result
        return 0.5

    scorer: ScoringFn = my_metric
    assert scorer.__name__ == "my_metric"


def test_every_exported_scorer_name_matches_its_binding() -> None:
    """Guards against a copy-paste slip in the eight scorer definitions."""
    exported = {
        name: value
        for name, value in vars(scoring_module).items()
        if name.startswith("macro_f1_")
    }
    assert len(exported) == 8
    for name, scorer in exported.items():
        assert scorer.__name__ == name, f"{name} is named {scorer.__name__!r}"


def test_identity_includes_the_defining_module() -> None:
    identity = scorer_identity(macro_f1_timestamp)
    assert identity == "vassi.optimization.scoring.macro_f1_timestamp"


def test_identity_distinguishes_scorers_differing_only_by_foreground() -> None:
    """The exact pair confused on a prior run."""
    assert scorer_identity(macro_f1_all_levels) != scorer_identity(
        macro_f1_foreground_all_levels
    )


_ANOTHER_METRIC = (
    "records the metric '.*', but scoring_function is '.*'. Scores of different "
    "metrics are not comparable. Pass the original scoring_function, or start a "
    "new study."
)


def test_pinning_a_fresh_study_records_the_identity() -> None:
    study = optuna.create_study(direction="maximize")
    pin_records(study, [metric_record(macro_f1_timestamp)])
    assert study.user_attrs["objective_metric"] == scorer_identity(macro_f1_timestamp)


def test_pinning_is_idempotent_for_the_same_scorer() -> None:
    study = optuna.create_study(direction="maximize")
    pin_records(study, [metric_record(macro_f1_timestamp)])
    pin_records(study, [metric_record(macro_f1_timestamp)])
    assert study.user_attrs["objective_metric"] == scorer_identity(macro_f1_timestamp)


def test_a_study_with_trials_and_the_same_metric_does_not_warn(
    recwarn: pytest.WarningsRecorder,
) -> None:
    study = optuna.create_study(direction="maximize")
    pin_records(study, [metric_record(macro_f1_timestamp)])
    study.add_trial(optuna.trial.create_trial(value=0.0))
    pin_records(study, [metric_record(macro_f1_timestamp)])
    assert not recwarn.list


def test_a_study_without_a_completed_trial_takes_another_scorer() -> None:
    study = optuna.create_study(direction="maximize")
    pin_records(study, [metric_record(macro_f1_timestamp)])
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    pin_records(study, [metric_record(macro_f1_all_levels)])
    identity = scorer_identity(macro_f1_all_levels)
    assert study.user_attrs["objective_metric"] == identity


def test_a_study_with_a_completed_trial_rejects_a_different_scorer() -> None:
    study = optuna.create_study(direction="maximize")
    pin_records(study, [metric_record(macro_f1_timestamp)])
    study.add_trial(optuna.trial.create_trial(value=0.0))
    with pytest.raises(ValueError, match=_ANOTHER_METRIC):
        pin_records(study, [metric_record(macro_f1_all_levels)])


def test_a_study_with_trials_and_without_their_metric_does_not_record_one() -> None:
    """The metric of the running search can differ from that of the trials."""
    study = optuna.create_study(direction="maximize")
    study.add_trial(
        optuna.trial.create_trial(value=0.0, state=optuna.trial.TrialState.COMPLETE)
    )
    with pytest.warns(UserWarning, match="does not record the metric of its trials"):
        pin_records(study, [metric_record(macro_f1_timestamp)])
    assert "objective_metric" not in study.user_attrs


@pytest.mark.parametrize(
    ("unnamed", "described"),
    [
        (functools.partial(macro_f1_timestamp), "an object of type partial"),
        (lambda result: 0.0, "a lambda"),
    ],
    ids=["partial", "lambda"],
)
def test_an_unnamed_callable_is_rejected_with_a_useful_message(
    unnamed: ScoringFn, described: str
) -> None:
    study = optuna.create_study(direction="maximize")
    message = f"scoring_function needs a name.*got {described}.*make_scorer"
    with pytest.raises(ValueError, match=message):
        pin_records(study, [metric_record(unnamed)])


def test_linear_mode_records_the_metric() -> None:
    """Linear mode is the default configuration and must be pinned too."""
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_timestamp,
        random_state=0,
        n_jobs=1,
    )
    assert study.user_attrs["objective_metric"] == scorer_identity(macro_f1_timestamp)


def test_journal_mode_records_the_metric(tmp_path: Path) -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_timestamp,
        random_state=0,
        n_jobs=2,
        storage_path=tmp_path / "study.log",
        study_name="metric-identity",
    )
    assert study.user_attrs["objective_metric"] == scorer_identity(macro_f1_timestamp)


_SCRIPT = """\
import sys

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.optimization import as_factory, run_optuna_hyperparameter_search


def constant_scorer(result):
    return 0.5


if __name__ == "__main__":
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=int(sys.argv[2]),
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=constant_scorer,
        random_state=0,
        n_jobs=2,
        storage_path=sys.argv[1],
    )
    print(len(study.trials), study.user_attrs["objective_metric"])
"""


def test_a_scorer_defined_in_the_script_runs_in_its_workers(tmp_path: Path) -> None:
    """A spawned worker knows the script under another module name."""
    script = tmp_path / "script.py"
    _ = script.write_text(_SCRIPT)
    path = f"{PYTHON}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    for num_trials in ("2", "4"):
        done = subprocess.run(
            [sys.executable, script, tmp_path / "study.log", num_trials],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env={**os.environ, "PYTHONPATH": path},
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == [num_trials, "__main__.constant_scorer"]


def test_resuming_with_a_different_scorer_raises(tmp_path: Path) -> None:
    storage_path = tmp_path / "study.log"
    _ = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_timestamp,
        random_state=0,
        n_jobs=2,
        storage_path=storage_path,
        study_name="metric-identity",
    )
    with pytest.raises(ValueError, match=_ANOTHER_METRIC):
        _ = run_optuna_hyperparameter_search(
            IntParams,
            tiny_dataset_factory,
            tiny_factory,
            StubClassifier,
            num_trials=2,
            k=2,
            sampling_function_factory=as_factory(tiny_sampling_fn),
            scoring_function=macro_f1_all_levels,
            random_state=0,
            n_jobs=2,
            storage_path=storage_path,
            study_name="metric-identity",
        )


def test_a_trial_running_the_wrong_scorer_raises() -> None:
    """Catches a scorer swapped after the study recorded its metric."""
    study = optuna.create_study(direction="maximize")
    study.set_user_attr("objective_metric", scorer_identity(macro_f1_all_levels))
    spec = _SearchSpec(
        params_cls=IntParams,
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        postprocessing_function=without_postprocessing,
        postprocessing_options=None,
        scoring_function=macro_f1_timestamp,
        metrics_collector=None,
        k=2,
        categories=None,
        group_by=None,
        same_folds=False,
        param_defaults=vars(PARAM_DEFAULTS),
    )

    def objective(trial: optuna.trial.Trial) -> float:
        return _run_k_fold_experiment(
            spec,
            tiny_dataset_factory(),
            records=[metric_record(spec.scoring_function)],
            base_seed=0,
            rank=0,
            worker_idx=0,
            test_functions=False,
            trial=trial,
        )

    with pytest.raises(ValueError, match=_ANOTHER_METRIC):
        study.optimize(objective, n_trials=1, catch=())
