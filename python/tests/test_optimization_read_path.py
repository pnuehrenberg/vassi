"""Reading a finished study, and the diagnostics it recorded, back."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import optuna
import polars as pl
import pytest
from optuna.distributions import FloatDistribution

from tests._optimization_fixtures import (
    IntParams,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.optimization.experiment import as_factory
from vassi.optimization.helpers import default_category_postprocessing
from vassi.optimization.metrics import (
    LevelMetrics,
    MetricsSpec,
    MetricsTree,
    RawMetricsTree,
    Scores,
    metrics_from_user_attr,
    metrics_to_user_attr,
)
from vassi.optimization.scoring import (
    ScoringFn,
    macro_f1_annotations,
    macro_f1_foreground_all_levels,
    macro_f1_foreground_annotations,
    macro_f1_foreground_predictions,
    macro_f1_foreground_timestamp,
    macro_f1_predictions,
    macro_f1_timestamp,
)
from vassi.optimization.search import (
    _wait_for_path_visible,  # pyright: ignore[reportPrivateUsage]
    load_metrics,
    load_study,
    load_trials,
    run_optuna_hyperparameter_search,
    summarize_study,
)


def test_an_empty_study_yields_an_empty_frame_with_the_schema() -> None:
    """A study with no metrics attribute reads cleanly, not as an error."""
    study = optuna.create_study(direction="maximize")
    frame = load_metrics(study)
    assert frame.height == 0
    assert frame.columns == ["trial", "stage", "fold", "level", "target", "value"]


def test_a_study_without_diagnostics_yields_an_empty_frame() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=1,
    )
    assert load_metrics(study).height == 0


def test_every_trial_contributes_rows() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        postprocessing_function=default_category_postprocessing,
        random_state=0,
        n_jobs=1,
        metrics_collector=MetricsSpec(stages=True, per_category=True),
    )
    frame = load_metrics(study)
    assert sorted(frame["trial"].unique().to_list()) == [0, 1]
    assert set(frame["stage"].unique().to_list()) == {
        "raw",
        "smoothed",
        "thresholded",
    }
    assert set(frame["level"].unique().to_list()) == {
        "timestamp",
        "annotation",
        "prediction",
    }


def test_the_fold_column_is_null_for_overall_rows() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=1,
        metrics_collector=MetricsSpec(per_fold=True),
    )
    frame = load_metrics(study)
    assert frame.filter(pl.col("fold").is_null()).height > 0
    assert sorted(
        frame.filter(pl.col("fold").is_not_null())["fold"].unique().to_list()
    ) == [0, 1]


def _payload(**macro_all: float) -> dict[str, object]:
    """The journal form of a tree with one level and the given stages.

    ``macro_all`` is what distinguishes one trial's payload from
    another's, so a test can tell which trial a row came from rather
    than only that some trial produced it. The foreground score is half
    of it.
    """
    tree: MetricsTree[str] = {
        stage: {"timestamp": LevelMetrics(Scores(score, macro_foreground=score / 2))}
        for stage, score in macro_all.items()
    }
    return metrics_to_user_attr(tree)


def _trial_recording(metrics: object, **params: float) -> optuna.trial.FrozenTrial:
    """A completed trial that sampled ``params``, with ``metrics`` and a seed."""
    return optuna.trial.create_trial(
        params=params,
        distributions=dict.fromkeys(params, FloatDistribution(0.0, 1.0)),
        value=0.5,
        user_attrs={"metrics": metrics, "random_state": 7},
    )


def test_one_corrupt_trial_does_not_cost_the_rest_of_the_study() -> None:
    """The decode is strict per trial, so the read has to isolate per trial.

    A journal record that will not decode is a defect in one trial, and
    letting it abort the read would lose every other trial in a study
    that may have taken days to produce.
    """
    corrupt = {
        "raw": {"timestamp": {"overall": {"macro_all": None, "macro_foreground": 0.5}}}
    }
    study = optuna.create_study(direction="maximize")
    study.add_trial(_trial_recording(_payload(raw=0.5)))
    study.add_trial(_trial_recording(corrupt))
    study.add_trial(_trial_recording(_payload(raw=0.75)))

    with pytest.warns(UserWarning, match="metrics of trial 1 .* are left out"):
        frame = load_metrics(study)

    assert sorted(frame["trial"].unique().to_list()) == [0, 2]
    # The two surviving trials record different scores, so each row is
    # tied to the trial it came from. A set of trial numbers alone holds
    # just as well when the rows are labeled with the wrong one.
    macro_all = frame.filter(pl.col("target") == "macro_all")
    assert macro_all.filter(pl.col("trial") == 0)["value"].item() == 0.5
    assert macro_all.filter(pl.col("trial") == 2)["value"].item() == 0.75


@pytest.mark.parametrize(
    ("call", "raised"),
    [("metrics_from_user_attr", RuntimeError), ("metrics_to_long_rows", ValueError)],
)
def test_only_a_decode_failure_is_caught(
    monkeypatch: pytest.MonkeyPatch, call: str, raised: type[Exception]
) -> None:
    """The catch is narrow on purpose, in the exception and in the scope.

    Widened either way it would report a defect anywhere in the read as
    a corrupt journal, sending the reader to the one place the defect is
    not. So it names the one exception a decode raises, and it wraps the
    decode alone.

    Each case pairs a call site with a failure the catch as written must
    let through, and it takes both pairings to hold the two apart. The
    decode raising something other than a decode failure is let through
    by the exception the catch names; the row shaping raising that very
    exception is let through by the scope it does not cover.
    """

    def _explode(argument: object) -> object:
        del argument
        raise raised("not a decode failure")

    monkeypatch.setattr(f"vassi.optimization.search.{call}", _explode)
    study = optuna.create_study(direction="maximize")
    study.add_trial(_trial_recording(_payload(raw=0.5)))

    with pytest.raises(raised, match="not a decode failure"):
        _ = load_metrics(study)


@pytest.mark.parametrize("read", [load_metrics, load_trials, summarize_study])
def test_the_warning_names_what_would_not_decode(
    read: Callable[[optuna.Study], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Naming the trial alone leaves the reader to open the journal by hand."""
    monkeypatch.chdir(tmp_path)  # summarize_study writes its files here
    corrupt = {"raw": {"timestamp": {"per_fold": []}}}
    study = optuna.create_study(direction="maximize")
    study.add_trial(_trial_recording(corrupt))

    with pytest.warns(UserWarning, match="omits 'overall'") as warned:
        _ = read(study)
    assert [warning.filename for warning in warned] == [__file__]


def test_it_reads_a_journal_backed_study(tmp_path: Path) -> None:
    """Round-trip through JSON, which is where a typed key would be lost."""
    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        storage_path=tmp_path / "study.log",
        study_name="read-path",
        metrics_collector=MetricsSpec.full(),
    )
    frame = load_metrics(study)
    assert frame.height > 0
    assert frame["value"].dtype == pl.Float64


# -- load_trials ------------------------------------------------------------


def test_a_study_without_trials_yields_an_empty_table_of_trials() -> None:
    table = load_trials(optuna.create_study())
    assert table.schema == {"trial": pl.Int64, "value": pl.Float64, "state": pl.String}
    assert table.height == 0


def test_the_table_of_trials_has_the_results_of_the_scoring_functions() -> None:
    scoring_functions: dict[str, ScoringFn] = {
        "f1_timestamp": macro_f1_timestamp,
        "f1_annotation": macro_f1_annotations,
        "f1_prediction": macro_f1_predictions,
        "f1_foreground_timestamp": macro_f1_foreground_timestamp,
        "f1_foreground_annotation": macro_f1_foreground_annotations,
        "f1_foreground_prediction": macro_f1_foreground_predictions,
    }
    results: list[dict[str, float]] = []

    def _index_of_results(result: AnnotatedPredictedDataset) -> float:
        results.append({name: of(result) for name, of in scoring_functions.items()})
        return len(results) - 1

    study = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=_index_of_results,
        postprocessing_function=default_category_postprocessing,
        random_state=0,
        n_jobs=1,
        metrics_collector=MetricsSpec.full(),
    )
    table = load_trials(study)
    assert table.columns == [
        "trial",
        "value",
        "state",
        "random_state",
        *scoring_functions,
        *study.best_params,
    ]
    assert table.select(*scoring_functions).to_dicts() == [
        pytest.approx(results[int(index)]) for index in table["value"]
    ]


def test_the_scores_in_the_table_of_trials_are_those_of_the_last_stage() -> None:
    study = optuna.create_study(direction="maximize")
    study.add_trial(_trial_recording(_payload(raw=0.25, thresholded=0.5)))
    scores = load_trials(study).select("f1_timestamp", "f1_foreground_timestamp")
    assert scores.rows() == [(0.5, 0.25)]


def test_the_parameters_come_last_also_if_the_first_trial_failed() -> None:
    study = optuna.create_study(direction="maximize")

    def objective(trial: optuna.Trial) -> float:
        value = trial.suggest_float("x", 0.0, 1.0)
        if trial.number == 0:
            raise RuntimeError
        trial.set_user_attr("metrics", _payload(raw=0.5))
        return value

    study.optimize(objective, n_trials=2, catch=(RuntimeError,))
    table = load_trials(study)
    scores = ["f1_timestamp", "f1_foreground_timestamp"]
    assert table.columns == ["trial", "value", "state", *scores, "x"]
    assert table.select(scores).rows() == [(None, None), (0.5, 0.25)]


def test_a_parameter_takes_precedence_over_the_column_with_its_name() -> None:
    study = optuna.create_study(direction="maximize")
    metrics = _payload(raw=0.5)
    study.add_trial(_trial_recording(metrics, random_state=0.25, f1_timestamp=0.75))
    study.add_trial(_trial_recording(metrics))
    table = load_trials(study).select("random_state", "f1_timestamp")
    assert table.rows() == [(0.25, 0.75), (7, 0.5)]


def test_a_study_with_several_objectives_has_no_table_of_trials() -> None:
    study = optuna.create_study(directions=["maximize", "minimize"])
    study.add_trial(optuna.trial.create_trial(values=[0.5, 0.5]))
    with pytest.raises(RuntimeError, match="multi-objective"):
        _ = load_trials(study)


def test_a_trial_with_unreadable_metrics_stays_in_the_table_of_trials() -> None:
    study = optuna.create_study(direction="maximize")
    study.add_trial(_trial_recording(_payload(raw=0.5)))
    study.add_trial(_trial_recording({"raw": {"timestamp": {}}}))

    with pytest.warns(UserWarning, match="metrics of trial 1 .* are left out"):
        table = load_trials(study)

    assert table.select("trial", "value", "f1_timestamp").rows() == [
        (0, 0.5, 0.5),
        (1, 0.5, None),
    ]


def test_a_trial_added_during_the_read_has_a_value_only_with_its_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = optuna.create_study(direction="maximize")
    study.add_trial(_trial_recording(_payload(raw=0.5)))

    def _add_then_read(raw: object) -> RawMetricsTree:
        if len(study.trials) == 1:
            study.add_trial(_trial_recording(_payload(raw=0.75)))
        return metrics_from_user_attr(raw)

    monkeypatch.setattr(
        "vassi.optimization.search.metrics_from_user_attr", _add_then_read
    )
    scores = load_trials(study)["f1_timestamp"]
    assert len(study.trials) == 2
    assert scores.null_count() == 0


# -- load_study -------------------------------------------------------------


def _journal_backed_run(
    storage_path: Path, study_name: str | None = None
) -> optuna.Study:
    """Run a two-worker search over ``storage_path`` and return its study."""
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        random_state=0,
        n_jobs=2,
        storage_path=storage_path,
        study_name=study_name,
    )


def test_a_stored_journal_reopens_as_the_study_the_run_held(tmp_path: Path) -> None:
    """The offline case the read path exists for: reopen, then read."""
    storage_path = tmp_path / "study.log"
    ran = _journal_backed_run(storage_path, "reopened")

    reopened = load_study(storage_path)

    assert reopened.study_name == ran.study_name
    assert len(reopened.trials) == len(ran.trials)
    assert reopened.best_trial.number == ran.best_trial.number
    assert reopened.best_value == ran.best_value
    assert reopened.user_attrs == ran.user_attrs


def test_a_named_study_reopens_by_name(tmp_path: Path) -> None:
    storage_path = tmp_path / "study.log"
    _ = _journal_backed_run(storage_path, "by-name")
    assert load_study(storage_path, "by-name").study_name == "by-name"


def test_a_journal_holding_several_studies_refuses_to_guess(tmp_path: Path) -> None:
    """Trials of the wrong study read like trials of the right one."""
    storage_path = tmp_path / "study.log"
    _ = _journal_backed_run(storage_path, "first")
    _ = _journal_backed_run(storage_path, "second")

    with pytest.raises(ValueError, match="contains 2 studies.*Pass study_name"):
        _ = load_study(storage_path)

    assert load_study(storage_path, "second").study_name == "second"


def test_the_refusal_names_every_study_in_the_journal(tmp_path: Path) -> None:
    """Naming them makes the second call a one-argument fix."""
    storage_path = tmp_path / "study.log"
    _ = _journal_backed_run(storage_path, "first")
    _ = _journal_backed_run(storage_path, "second")

    with pytest.raises(ValueError, match="'first', 'second'"):
        _ = load_study(storage_path)


def test_an_absent_journal_raises_rather_than_creating_one(tmp_path: Path) -> None:
    absent = tmp_path / "never-written.log"
    with pytest.raises(FileNotFoundError, match="no journal at .*Check the path"):
        _ = load_study(absent)
    assert not absent.exists()


def test_a_journal_holding_no_study_raises(tmp_path: Path) -> None:
    """A run interrupted before it created a study leaves the file behind."""
    storage_path = tmp_path / "study.log"
    _ = storage_path.write_text("")
    with pytest.raises(ValueError, match="does not contain a study.*interrupted"):
        _ = load_study(storage_path)


def test_a_rank_that_cannot_see_the_journal_names_the_path(tmp_path: Path) -> None:
    missing = tmp_path / "study.log"
    message = "journal '.*study.log' is missing or empty on rank 1.*storage_path"
    with pytest.raises(RuntimeError, match=message):
        _wait_for_path_visible(missing, rank=1, timeout_seconds=0.0)


def test_an_unknown_study_name_raises(tmp_path: Path) -> None:
    storage_path = tmp_path / "study.log"
    _ = _journal_backed_run(storage_path, "the-one-that-exists")
    message = "no study 'the-one-that-does-not'.*1 study: 'the-one-that-exists'"
    with pytest.raises(KeyError, match=message):
        _ = load_study(storage_path, "the-one-that-does-not")


def test_a_name_is_also_unknown_in_an_empty_journal(tmp_path: Path) -> None:
    storage_path = tmp_path / "study.log"
    _ = storage_path.write_text("")
    with pytest.raises(KeyError, match="no study 'x'.*does not contain a study"):
        _ = load_study(storage_path, "x")


def test_a_reopened_study_reads_its_recorded_diagnostics(tmp_path: Path) -> None:
    """``load_study`` opens the study that ``load_metrics`` then reads."""
    storage_path = tmp_path / "study.log"
    _ = run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=1,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=macro_f1_foreground_all_levels,
        postprocessing_function=default_category_postprocessing,
        random_state=0,
        n_jobs=2,
        storage_path=storage_path,
        study_name="with-diagnostics",
        metrics_collector=MetricsSpec(stages=True),
    )
    assert load_metrics(load_study(storage_path)).height > 0
