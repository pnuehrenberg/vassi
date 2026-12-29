"""``first_trials``: settings that a search runs before it proposes any."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

import numpy as np
import optuna
import pytest
from optuna.trial import TrialState

from tests._optimization_fixtures import (
    ContinuousParams,
    RankOfTwo,
    SeededSamplerFactory,
    StubClassifier,
    tiny_dataset_factory,
    tiny_factory,
)
from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.optimization import (
    PARAM_DEFAULTS,
    ParameterSpace,
    ParamsCategoryOutput,
    ParamsFeatureAggregator,
    ParamsPipeline,
    SamplingFnFactory,
    ScoringFn,
    load_study,
    macro_f1_timestamp,
    run_optuna_hyperparameter_search,
)

type _Settings = Mapping[str, object]


def _settings(weight: float) -> dict[str, object]:
    return {
        "balance_sample_weights": True,
        "use_sliding_window_features": False,
        "weight": weight,
    }


_PRESENT, _OTHER = _settings(0.25), _settings(0.5)


def _search(
    storage_path: Path | None = None,
    *,
    first_trials: Sequence[_Settings] = (_PRESENT, _OTHER),
    num_trials: int = 4,
    params_cls: type[ParamsPipeline] = ContinuousParams,
    scoring_function: ScoringFn = macro_f1_timestamp,
    sampling: SamplingFnFactory | None = None,
    n_jobs: int = 2,
    resume: bool = True,
    random_state: int = 0,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        params_cls,
        tiny_dataset_factory,
        tiny_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=sampling or SeededSamplerFactory(),
        scoring_function=scoring_function,
        first_trials=first_trials,
        random_state=random_state,
        n_jobs=1 if storage_path is None else n_jobs,
        storage_path=storage_path,
        resume=resume,
    )


def _weights(study: optuna.Study) -> list[float]:
    return [trial.params["weight"] for trial in study.trials]


@pytest.mark.parametrize("workers", [False, True])
def test_the_settings_run_before_the_proposals(tmp_path: Path, workers: bool) -> None:
    study = _search(tmp_path / "study.log" if workers else None)
    assert [trial.params for trial in study.trials[:2]] == [_PRESENT, _OTHER]
    assert len(study.trials) == 4
    assert len(set(_weights(study))) == 4
    recorded = [trial.user_attrs.get("first_trial") for trial in study.trials]
    assert recorded == [_PRESENT, _OTHER, None, None]
    assert study.user_attrs["seeds"] == {"0": 0}


def test_the_settings_can_come_from_another_study() -> None:
    best = _search(first_trials=()).best_params
    study = _search(first_trials=[best], num_trials=1, random_state=1)
    assert study.best_params == best


def test_settings_that_are_given_twice_run_twice() -> None:
    study = _search(first_trials=[_PRESENT, _PRESENT], num_trials=2)
    assert _weights(study) == [0.25, 0.25]


def test_numbers_of_numpy_are_recorded_as_those_of_python(tmp_path: Path) -> None:
    given = {**_PRESENT, "balance_sample_weights": np.True_, "weight": np.float32(0.25)}
    study = _search(tmp_path / "study.log", first_trials=[given], num_trials=1)
    assert study.trials[0].params == _PRESENT


# Resuming


def test_a_resumed_search_does_not_run_the_settings_again(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, num_trials=2)
    study = _search(path, num_trials=4)
    assert len(study.trials) == 4
    assert _weights(study)[:2] == [0.25, 0.5]
    assert len(set(_weights(study))) == 4
    # A lower number of trials than the study has does not matter.
    assert len(_search(path, num_trials=2).trials) == 4


def test_a_resumed_search_runs_settings_that_are_new(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    proposed = _search(path, first_trials=(), num_trials=2).trials[0].params
    study = _search(path, first_trials=[_PRESENT, proposed], num_trials=4)
    assert study.trials[2].params == _PRESENT
    assert _weights(study).count(proposed["weight"]) == 1


@pytest.mark.parametrize("num_trials", [2, 3])
def test_a_study_needs_room_for_new_settings(tmp_path: Path, num_trials: int) -> None:
    path = tmp_path / "study.log"
    recorded = _search(path, first_trials=(), num_trials=2)
    message = (
        r"^study '.*' has not completed 2 of the settings in first_trials\. With its 2 "
        rf"completed and 0 queued trials, .* at least 4, but num_trials is {num_trials}"
    )
    with pytest.raises(ValueError, match=message):
        _ = _search(path, num_trials=num_trials, random_state=1)
    study = load_study(path)
    assert len(study.trials) == 2
    assert study.user_attrs == recorded.user_attrs


def test_a_trial_that_was_enqueued_by_hand_needs_room_too(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _search(path, first_trials=(), num_trials=0).enqueue_trial(_OTHER)
    message = "With its 0 completed and 1 queued trials, it needs a num_trials of at "
    with pytest.raises(ValueError, match=f"{message}least 2, but num_trials is 1"):
        _ = _search(path, first_trials=[_PRESENT], num_trials=1)


class _FailsOnce:
    """A scorer that fails in the first trial of the first search."""

    __name__: str = "fails_once"

    def __init__(self) -> None:
        self.calls: int = 0

    def __call__(self, result: AnnotatedPredictedDataset, /) -> float:
        self.calls += 1
        if self.calls == 2:
            raise KeyboardInterrupt
        return macro_f1_timestamp(result)


def test_settings_of_an_interrupted_run_are_completed(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    scorer = _FailsOnce()
    with pytest.raises(KeyboardInterrupt):
        _ = _search(path, num_trials=2, scoring_function=scorer, n_jobs=1)
    states = [trial.state for trial in load_study(path).trials]
    assert states == [TrialState.FAIL, TrialState.WAITING]
    study = _search(path, num_trials=2, scoring_function=scorer, n_jobs=1)
    completed = study.get_trials(states=[TrialState.COMPLETE])
    assert [trial.params for trial in completed] == [_OTHER, _PRESENT]
    assert len(study.trials) == 3


def test_the_seed_of_a_trial_that_was_enqueued_by_hand_is_recorded(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    _search(path, first_trials=(), num_trials=0, n_jobs=1).enqueue_trial(_PRESENT)
    study = _search(path, first_trials=(), n_jobs=1)
    assert study.trials[0].params == _PRESENT
    assert study.user_attrs["seeds"] == {"0": 0}


# Wrong settings


class BranchParams(ParamsPipeline):
    """A window and the postprocessing of one category."""

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("balance_sample_weights", False)
        space.assign("use_sliding_window_features", True)
        window = ParamsFeatureAggregator.init_from(space.subspace("window"))
        space.assign("params_feature_aggregator", window)
        output = ParamsCategoryOutput.init_from(space.subspace("a"))
        space.assign("params_category_output", {"a": output})


_WINDOW = {
    "window-aggregator_preset": "min_mean_max",
    "window-window_size": 21,
    "window-num_slices_per_window": 3,
}
_SWITCHES_OFF = {
    "a-use_quantile_range_filter": False,
    "a-use_quantile_range_filter-False-use_smoothing": False,
    "a-use_quantile_range_filter-False-use_smoothing-False-use_thresholding": False,
}
_THRESHOLD = (
    "a-use_quantile_range_filter-False-use_smoothing-False-use_thresholding"
    "-True-threshold"
)
_BRANCHES = {**_WINDOW, **_SWITCHES_OFF}


def test_settings_have_the_names_of_the_branches_that_they_take() -> None:
    study = _search(params_cls=BranchParams, first_trials=[_BRANCHES], num_trials=1)
    assert study.trials[0].params == _BRANCHES


def _without(name: str) -> dict[str, object]:
    return {key: value for key, value in _BRANCHES.items() if key != name}


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (
            _without("window-window_size"),
            r"first_trials\[1\] does not have the parameter 'window-window_size'",
        ),
        (
            {**_BRANCHES, _THRESHOLD: 0.5, "treshold": 0.5},
            (
                rf"first_trials\[1\] has the parameters '{_THRESHOLD}', 'treshold', "
                "which BranchParams does not use with these settings"
            ),
        ),
        (
            {**_BRANCHES, "window-window_size": 20},
            (
                r"first_trials\[1\] has the value 20 for 'window-window_size', which "
                r"the search cannot propose from IntDistribution\(high=\d+, .* step=2\)"
                r".* leave out an entry that the study has completed"
            ),
        ),
        (
            {**_BRANCHES, "window-window_size": "wide"},
            r"first_trials\[1\] has the value 'wide' for 'window-window_size'",
        ),
        (
            {**_BRANCHES, "window-aggregator_preset": "mode"},
            r"first_trials\[1\] has the value 'mode' for 'window-aggregator_preset'",
        ),
    ],
    ids=["missing", "unknown", "outside the range", "wrong type", "no choice"],
)
def test_wrong_settings_are_refused_before_the_first_trial(
    tmp_path: Path, wrong: _Settings, message: str
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, first_trials=(), num_trials=1)
    finished = path.read_bytes()
    for storage_path in (None, path):
        with pytest.raises(ValueError, match=message):
            _ = _search(
                storage_path,
                params_cls=BranchParams,
                first_trials=[_BRANCHES, wrong],
                resume=False,
            )
    assert path.read_bytes() == finished


def test_the_range_is_that_of_the_calling_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PARAM_DEFAULTS.aggregator.window_size, "max", 121)
    wide = {**_BRANCHES, "window-window_size": 101}
    study = _search(params_cls=BranchParams, first_trials=[wide], num_trials=1)
    assert study.trials[0].params == wide


class StrictParams(ContinuousParams):
    def __post_init__(self) -> None:
        if self.weight > 0.4:
            raise ValueError("the weight is too large")


def test_an_error_of_the_class_names_the_entry() -> None:
    with pytest.raises(ValueError, match="the weight is too large") as raised:
        _ = _search(params_cls=StrictParams)
    assert raised.value.__notes__ == ["raised for first_trials[1]"]


@pytest.mark.parametrize(
    ("first_trials", "error", "message"),
    [
        (_PRESENT, TypeError, "first_trials must be a sequence of mappings, got dict"),
        ([0.5], TypeError, r"first_trials\[0\] must be a mapping .* got float"),
        ([{1: 0.5}], TypeError, r"first_trials\[0\] has the key 1"),
        (
            [_PRESENT] * 5,
            ValueError,
            "first_trials has 5 settings, but num_trials is 4",
        ),
    ],
)
def test_wrong_lists_are_refused(
    first_trials: Sequence[_Settings], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _ = _search(first_trials=first_trials)


def test_wrong_settings_are_refused_on_a_rank_that_does_not_open_the_journal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "vassi.optimization.search.Environment", lambda: RankOfTwo(rank=1)
    )
    with pytest.raises(ValueError, match="does not have the parameter"):
        _ = _search(first_trials=[{"balance_sample_weights": True}])
