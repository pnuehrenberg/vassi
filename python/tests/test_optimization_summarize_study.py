"""Integration test for ``summarize_study``.

Round-trip: run a tiny linear search, hand the resulting Study to
``summarize_study``, then re-load both files and verify they reflect the
study's best trial and per-trial state.
"""

from __future__ import annotations

from pathlib import Path
from typing import override

import optuna
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.optimization.experiment import as_factory
from vassi.optimization.metrics import MetricsSpec
from vassi.optimization.params import ParameterSpace, Params
from vassi.optimization.scoring import macro_f1_foreground_all_levels
from vassi.optimization.search import (
    load_trials,
    run_optuna_hyperparameter_search,
    summarize_study,
)


def test_summarize_study_writes_csv_and_yaml(tmp_path: Path) -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=3,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=1,
        metrics_collector=MetricsSpec(),
    )

    summary_file = tmp_path / "summary.yaml"
    trials_file = tmp_path / "trials.csv"
    best_params = summarize_study(
        study, summary_file=summary_file, trials_file=trials_file
    )

    # Returned best_params equals the study's best_params
    assert best_params == study.best_params

    # YAML summary has the best trial number, value, and best params
    with summary_file.open(encoding="utf-8") as f:
        loaded_summary = yaml.safe_load(f)
    assert loaded_summary["trial"] == study.best_trial.number
    assert loaded_summary["value"] == study.best_trial.value
    for key, value in study.best_params.items():
        assert loaded_summary[key] == value

    # CSV trials file has one row per trial with the expected columns
    trials_df = pl.read_csv(trials_file)
    assert trials_df.height == len(study.trials)
    # Trial numbers are 0..n-1
    assert sorted(trials_df["trial"].to_list()) == list(range(len(study.trials)))
    assert_frame_equal(trials_df, load_trials(study))


def test_params_roundtrip_via_from_study_and_from_summary(tmp_path: Path) -> None:
    """``Params.from_study(study)`` and ``Params.from_summary(yaml)`` both
    reconstruct the same instance as ``init_from(best_trial)``.
    """
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=3,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=1,
    )

    summary_file = tmp_path / "summary.yaml"
    trials_file = tmp_path / "trials.csv"
    _ = summarize_study(study, summary_file=summary_file, trials_file=trials_file)

    via_study = IntParams.from_study(study)
    via_summary = IntParams.from_summary(summary_file)
    via_init_from = IntParams.init_from(study.best_trial)

    assert via_study == via_init_from
    assert via_summary == via_init_from


def test_summarize_study_preserves_user_attrs_seed(tmp_path: Path) -> None:
    """Seed planted in user_attrs must survive into the YAML summary."""
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=None,  # forces auto-seed planting
        n_jobs=2,
        storage_path=tmp_path / "study.log",
        study_name="seed-preserved",
    )
    summary_yaml = tmp_path / "summary.yaml"
    _ = summarize_study(
        study,
        summary_file=summary_yaml,
        trials_file=tmp_path / "trials.csv",
    )
    with summary_yaml.open() as f:
        loaded = yaml.safe_load(f)
    assert "seed" in loaded
    assert loaded["seed"] == study.user_attrs["seed"]


def test_summarize_study_handles_no_completed_trials(tmp_path: Path) -> None:
    """Study with zero completed trials must not raise from .best_trial."""
    study = optuna.create_study(direction="maximize")
    _ = summarize_study(
        study,
        summary_file=tmp_path / "summary.yaml",
        trials_file=tmp_path / "trials.csv",
    )
    with (tmp_path / "summary.yaml").open() as f:
        loaded = yaml.safe_load(f)
    assert loaded["value"] is None
    assert loaded["trial"] is None
    assert (tmp_path / "trials.csv").exists()
    # polars raises NoDataError for a file without a header. The file of an empty
    # study therefore has the header trial,value,state.
    trials_df = pl.read_csv(tmp_path / "trials.csv")
    assert trials_df.height == 0
    for col in ("trial", "value", "state"):
        assert col in trials_df.columns


def test_summarize_study_user_attrs_cannot_overwrite_trial_value(
    tmp_path: Path,
) -> None:
    """user_attrs collide cleanly: built-in trial/value keys win."""
    study = optuna.create_study(direction="maximize")
    study.set_user_attr("trial", "should-not-overwrite")
    study.set_user_attr("value", 99.99)
    _ = summarize_study(
        study,
        summary_file=tmp_path / "summary.yaml",
        trials_file=tmp_path / "trials.csv",
    )
    with (tmp_path / "summary.yaml").open() as f:
        loaded = yaml.safe_load(f)
    # Empty study path: built-in keys are None, not the user_attrs values.
    assert loaded["trial"] is None
    assert loaded["value"] is None


def _summarized_trials(study: optuna.Study, tmp_path: Path) -> list[dict[str, object]]:
    trials_file = tmp_path / "trials.csv"
    _ = summarize_study(
        study, summary_file=tmp_path / "summary.yaml", trials_file=trials_file
    )
    return pl.read_csv(trials_file, infer_schema_length=None).to_dicts()


def test_a_parameter_first_sampled_late_has_a_column(tmp_path: Path) -> None:
    """A rare branch of a conditional space opens after many trials."""

    def objective(trial: optuna.Trial) -> float:
        value = trial.suggest_float("early", 0.0, 1.0)
        return value + (trial.suggest_int("late", 1, 9) if trial.number > 110 else 0)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=112)
    rows = _summarized_trials(study, tmp_path)
    assert list(rows[0]) == ["trial", "value", "state", "early", "late"]
    assert rows[0]["late"] is None
    assert rows[111]["late"] == study.trials[111].params["late"]


def test_a_study_whose_first_trials_failed_is_summarized(tmp_path: Path) -> None:
    def objective(trial: optuna.Trial) -> float:
        if trial.number < 110:
            raise RuntimeError
        return trial.suggest_float("x", 0.0, 1.0)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=112, catch=(RuntimeError,))
    rows = _summarized_trials(study, tmp_path)
    assert [row["state"] for row in rows] == ["FAIL"] * 110 + ["COMPLETE"] * 2
    assert rows[111]["value"] == pytest.approx(study.trials[111].value)


class _NamedLikeMetadata(Params):
    """Parameters whose names the summary uses for the best trial as well."""

    trial: int
    value: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_int("trial", 10, 19)
        _ = space.suggest_int("value", 20, 29)


def test_a_parameter_named_like_the_metadata_round_trips(tmp_path: Path) -> None:
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: float(_NamedLikeMetadata.init_from(trial).value), n_trials=2
    )
    summary_file = tmp_path / "summary.yaml"
    _ = summarize_study(
        study, summary_file=summary_file, trials_file=tmp_path / "trials.csv"
    )
    assert _NamedLikeMetadata.from_summary(
        summary_file
    ) == _NamedLikeMetadata.from_study(study)
    table = load_trials(study)
    assert table.columns == ["trial", "value", "state"]
    assert table.select("trial", "value").rows(named=True) == [
        trial.params for trial in study.trials
    ]


def test_the_summary_describes_one_trial_if_a_better_one_finishes_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: trial.suggest_int("x", 1, 1), n_trials=1)

    def _finish_a_better_trial(_: object, *, option_as_text: bool) -> dict[str, object]:
        if not option_as_text:
            study.optimize(lambda trial: trial.suggest_int("x", 2, 2), n_trials=1)
        return {}

    monkeypatch.setattr(
        "vassi.optimization.search._recorded_with", _finish_a_better_trial
    )
    summary_file = tmp_path / "summary.yaml"
    best = summarize_study(
        study, summary_file=summary_file, trials_file=tmp_path / "trials.csv"
    )
    assert best == {"x": 1}
    assert yaml.safe_load(summary_file.read_text()) == {
        "trial": 0,
        "value": 1.0,
        "x": 1,
    }
