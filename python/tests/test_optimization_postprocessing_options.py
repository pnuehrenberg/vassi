"""``postprocessing_options``: the best of several postprocessings in each trial."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import optuna
import polars as pl
import pytest
import yaml

from tests._optimization_fixtures import (
    PLAIN_PARAMS,
    IntParams,
    PerTargetStub,
    SeededSamplerFactory,
    StubClassifier,
    repeat_trial,
    seeded_sample,
    seeded_sample_of_targets,
    tiny_dataset_factory,
    tiny_factory,
    tiny_kernel_extractor,
    two_target_dataset,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.optimization import (
    KFoldExperiment,
    MetricsSpec,
    ParamsPipeline,
    PostprocessingFn,
    ScoringFn,
    Stage,
    StageCallback,
    as_factory,
    load_metrics,
    load_study,
    macro_f1_timestamp,
    run_optuna_hyperparameter_search,
    summarize_study,
)

type _Options = Sequence[Mapping[str, object]]

_THRESHOLDS = (0.3, 0.6, 0.99)
_OPTIONS = [{"threshold": threshold} for threshold in _THRESHOLDS]


def label(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
    threshold: float = 0.5,
    fallback: str | None = None,
) -> AnnotatedPredictedDataset:
    del params, fallback
    out = result.discretize({"background": threshold})
    if on_stage is not None:
        on_stage("raw", result.discretize())
        on_stage("thresholded", out)
    return out


def label_targets(
    result: PredictedMultiTargetDataset,
    *,
    params: ParamsPipeline,
    on_stage: Callable[[Stage, PredictedMultiTargetDataset], None] | None = None,
    threshold: float = 0.5,
) -> PredictedMultiTargetDataset:
    del params, on_stage
    return result.discretize({"contact": {"apart": threshold}})


def _experiment(
    options: _Options | None = _OPTIONS,
    *,
    postprocess: PostprocessingFn = label,
    score: ScoringFn = macro_f1_timestamp,
) -> KFoldExperiment:
    return KFoldExperiment(
        params=PLAIN_PARAMS,
        dataset=tiny_dataset_factory(),
        extractor_factory=tiny_factory,
        classifier_cls=StubClassifier,
        k=2,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=score,
        postprocessing_function=postprocess,
        postprocessing_options=options,
        metrics_collector=MetricsSpec(stages=True),
        random_state=0,
    )


def _scores() -> dict[float, float]:
    """The score of each threshold on the predictions of :func:`_experiment`."""
    predicted = tiny_dataset_factory().k_fold_predict(
        2,
        StubClassifier(),
        tiny_kernel_extractor(),
        seeded_sample,
        balance_sample_weights=PLAIN_PARAMS.balance_sample_weights,
        random_state=0,
    )
    return {
        threshold: macro_f1_timestamp(predicted.discretize({"background": threshold}))
        for threshold in _THRESHOLDS
    }


def test_the_best_option_gives_the_score_and_the_metrics() -> None:
    scores = _scores()
    assert len(set(scores.values())) == len(_THRESHOLDS)
    best = max(scores, key=lambda threshold: scores[threshold])
    for options in (_OPTIONS, _OPTIONS[::-1]):
        result = _experiment(options).run()
        assert result.postprocessing_option == {"threshold": best}
        assert result.score == scores[best]
        stages = result.metrics
        assert stages["thresholded"]["timestamp"].overall.macro_all == result.score
        assert stages == _experiment([{"threshold": best}]).run().metrics


def test_a_result_without_options_does_not_name_one() -> None:
    result = _experiment(None).run()
    assert result.postprocessing_option is None
    assert result.score == _experiment([{"threshold": 0.5}]).run().score


class _GivenScores:
    """A scorer that returns the given numbers in turn, after a test run."""

    __name__: str = "given_scores"

    def __init__(self, *scores: float) -> None:
        self.scores: list[float] = [0.0] * len(scores) + list(scores)

    def __call__(self, result: AnnotatedPredictedDataset, /) -> float:
        del result
        return self.scores.pop(0)


@pytest.mark.parametrize(
    ("scores", "chosen"),
    [
        ((0.5, 0.5, 0.4), 0),
        ((0.4, 0.5, 0.5), 1),
        ((math.nan, 0.1, 0.2), 2),
        ((0.2, math.nan, 0.1), 0),
        ((math.nan, -math.inf, math.nan), 1),
        ((math.nan, math.nan, math.nan), 0),
    ],
)
def test_the_first_of_equal_scores_is_kept_and_nan_loses(
    scores: tuple[float, ...], chosen: int
) -> None:
    result = _experiment(score=_GivenScores(*scores)).run()
    assert result.postprocessing_option == _OPTIONS[chosen]
    assert result.score == pytest.approx(scores[chosen], nan_ok=True)


# The test run


def fails_for_the_last(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
    threshold: float = 0.5,
) -> AnnotatedPredictedDataset:
    if threshold == _THRESHOLDS[-1]:
        raise RuntimeError("the last option fails")
    return label(result, params=params, on_stage=on_stage, threshold=threshold)


def test_the_test_run_covers_every_option_and_names_the_one_that_fails() -> None:
    with pytest.raises(RuntimeError, match="the last option fails") as raised:
        _ = _experiment(postprocess=fails_for_the_last).run()
    note = (
        "raised by postprocessing_function 'fails_for_the_last' with the option "
        "{'threshold': 0.99} in a test run with made-up probabilities, before the "
        "first model was fitted"
    )
    assert note in raised.value.__notes__


# Wrong options


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ([], ValueError, "postprocessing_options is empty"),
        ({"threshold": 0.5}, TypeError, "must be a sequence of mappings, got dict"),
        ([0.5], TypeError, r"postprocessing_options\[0\] must be a mapping .* float"),
        ([{}, {1: 0.5}], TypeError, r"postprocessing_options\[1\] has the key 1"),
        ([{"params": 1}], ValueError, r"postprocessing_options\[0\] .* 'params'"),
        ([{"on_stage": 1}], ValueError, r"postprocessing_options\[0\] .* 'on_stage'"),
    ],
)
def test_wrong_options_are_refused(
    options: _Options, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _ = _experiment(options)
    with pytest.raises(error, match=message):
        _ = _search(options=options)


@pytest.mark.parametrize(
    "value",
    [np.int64(3), (0.4, 0.5), {1: "a"}, math.nan, label],
    ids=["numpy integer", "tuple", "integer key", "nan", "function"],
)
def test_an_option_that_a_journal_cannot_store_is_refused(
    tmp_path: Path, value: object
) -> None:
    path = tmp_path / "study.log"
    message = r"postprocessing_options\[1\]\['fallback'\] cannot be recorded unchanged"
    with pytest.raises((TypeError, ValueError), match=message):
        _ = _search(path, options=[{}, {"fallback": value}])
    assert not path.exists()


def test_options_for_a_function_that_ignores_them_are_refused() -> None:
    message = "without_postprocessing does not use postprocessing_options"
    with pytest.raises(ValueError, match=message):
        _ = run_optuna_hyperparameter_search(
            IntParams,
            tiny_dataset_factory,
            tiny_factory,
            StubClassifier,
            num_trials=1,
            k=2,
            sampling_function_factory=SeededSamplerFactory(),
            scoring_function=macro_f1_timestamp,
            postprocessing_options=_OPTIONS,
        )


# The search


def _search(
    storage_path: Path | None = None,
    *,
    options: _Options | None = _OPTIONS,
    num_trials: int = 2,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        IntParams,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=SeededSamplerFactory(),
        scoring_function=macro_f1_timestamp,
        postprocessing_function=label,
        postprocessing_options=options,
        metrics_collector=MetricsSpec(),
        random_state=0,
        n_jobs=1 if storage_path is None else 2,
        storage_path=storage_path,
    )


@pytest.mark.parametrize("workers", [False, True])
def test_each_trial_records_its_option(tmp_path: Path, workers: bool) -> None:
    study = _search(tmp_path / "study.log" if workers else None)
    assert study.user_attrs["postprocessing_options"] == _OPTIONS
    scores = load_metrics(study).filter(target="macro_all", level="timestamp")
    for trial in study.trials:
        option = trial.user_attrs["postprocessing_option"]
        assert option in _OPTIONS
        assert scores.filter(trial=trial.number)["value"].to_list() == [trial.value]
        repeated = repeat_trial(
            trial,
            IntParams,
            macro_f1_timestamp,
            postprocessing_function=label,
            postprocessing_options=[option],
        )
        assert repeated.score == trial.value


def test_a_search_without_options_records_none() -> None:
    study = _search(options=None)
    assert study.user_attrs["postprocessing_options"] is None
    assert all("postprocessing_option" not in t.user_attrs for t in study.trials)


def test_a_search_over_several_targets_takes_options() -> None:
    study = run_optuna_hyperparameter_search(
        IntParams,
        two_target_dataset,
        tiny_factory,
        PerTargetStub,
        num_trials=2,
        k=2,
        sampling_function_factory=as_factory(seeded_sample_of_targets),
        scoring_function=macro_f1_timestamp,
        postprocessing_function=label_targets,
        postprocessing_options=_OPTIONS,
        random_state=0,
    )
    assert len(study.trials) == 2
    for trial in study.trials:
        assert trial.user_attrs["postprocessing_option"] in _OPTIONS


@pytest.mark.parametrize("second", [None, _OPTIONS[:2], _OPTIONS[::-1]])
def test_a_resumed_study_refuses_other_options(
    tmp_path: Path, second: _Options | None
) -> None:
    path = tmp_path / "study.log"
    recorded = _search(path).user_attrs
    message = r"records the postprocessing options \[.*, but postprocessing_options is"
    with pytest.raises(ValueError, match=message):
        _ = _search(path, options=second, num_trials=3)
    assert load_study(path).user_attrs == recorded
    assert len(_search(path, num_trials=3).trials) == 3


def test_the_summary_contains_the_seeds_and_the_options(tmp_path: Path) -> None:
    study = _search(options=[{"threshold": np.float64(0.3)}, {"threshold": 0.6}])
    summary_file, trials_file = tmp_path / "best.yaml", tmp_path / "trials.csv"
    _ = summarize_study(study, summary_file=summary_file, trials_file=trials_file)
    summary = yaml.safe_load(summary_file.read_text())
    best = study.best_trial.user_attrs
    assert summary["postprocessing_option"] == best["postprocessing_option"]
    assert summary["random_state"] == best["random_state"]
    table = pl.read_csv(trials_file)
    assert table["random_state"].to_list() == [
        trial.user_attrs["random_state"] for trial in study.trials
    ]
    assert [json.loads(option) for option in table["postprocessing_option"]] == [
        trial.user_attrs["postprocessing_option"] for trial in study.trials
    ]
    assert IntParams.from_summary(summary_file) == IntParams.from_study(study)
