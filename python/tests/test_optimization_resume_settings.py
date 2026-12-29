"""Which changes of the settings class a resumed search accepts."""

from __future__ import annotations

from abc import ABC
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from enum import Enum, IntEnum
from functools import partial
from pathlib import Path
from typing import override

import numpy as np
import optuna
import pytest
from optuna.trial import TrialState

from tests._optimization_fixtures import (
    StubClassifier,
    constant_scorer,
    tiny_dataset_factory,
    tiny_factory,
    tiny_sampling_fn,
    without_entry,
)
from vassi.optimization import (
    PARAM_DEFAULTS,
    ExtractorFactory,
    ParameterSpace,
    Params,
    ParamsPipeline,
    ParamsQuantileRangeFilter,
    ParamsSmoothing,
    Suggestion,
    as_factory,
    load_study,
    run_optuna_hyperparameter_search,
)


def _search(
    path: Path,
    params_cls: type[ParamsPipeline],
    *,
    num_trials: int = 2,
    first_trials: Sequence[Mapping[str, object]] = (),
    extractor_factory: ExtractorFactory = tiny_factory,
    n_jobs: int = 1,
) -> optuna.Study:
    return run_optuna_hyperparameter_search(
        params_cls,
        tiny_dataset_factory,
        extractor_factory,
        StubClassifier,
        num_trials=num_trials,
        k=2,
        sampling_function_factory=as_factory(tiny_sampling_fn),
        scoring_function=constant_scorer,
        first_trials=first_trials,
        random_state=0,
        n_jobs=n_jobs,
        storage_path=path,
    )


def _fails(params: ParamsPipeline) -> None:
    del params
    raise RuntimeError("an error of the first draft")


# == changes of a class ==


type _Suggest = Callable[[ParameterSpace, str], Suggestion]


def _depth(space: ParameterSpace, name: str) -> Suggestion:
    return space.suggest_int(name, 2, 30)


def _rate(space: ParameterSpace, name: str) -> Suggestion:
    return space.suggest_float(name, 0.01, 1.0, log=True)


def _criterion(space: ParameterSpace, name: str) -> Suggestion:
    return space.suggest_categorical(name, ["gini", "entropy"])


def _window(space: ParameterSpace, name: str) -> Suggestion:
    return space.suggest_int(name, 3, 31, step=2)


def _space(
    *,
    trees: object = 20,
    max_depth: str = "max_depth",
    depth: _Suggest = _depth,
    rate: _Suggest = _rate,
    criterion: _Suggest = _criterion,
    window: _Suggest = _window,
    further: _Suggest | None = None,
) -> type[ParamsPipeline]:
    """A settings class, as it is after a change of the script."""

    class ForestParams(Params):
        n_estimators: object
        max_depth: object
        rate: object
        criterion: object

        @override
        @classmethod
        def define(cls, space: ParameterSpace) -> None:
            space.assign("n_estimators", trees)
            space.assign("max_depth", depth(space.subspace("tree"), max_depth).value)
            _ = rate(space, "rate")
            _ = criterion(space, "criterion")

    class SearchParams(ParamsPipeline):
        forest: ForestParams
        window: object = None
        further: object = None

        @override
        @classmethod
        def define(cls, space: ParameterSpace) -> None:
            space.assign("balance_sample_weights", False)
            if space.suggest_bool("use_sliding_window_features"):
                branch = space.subspace("features")
                space.assign("window", window(branch, "window").value)
            space.assign("forest", ForestParams.init_from(space.subspace("forest")))
            if further is not None:
                _ = further(space, "further")

    return SearchParams


_WITHOUT_WINDOW: Mapping[str, object] = {
    "use_sliding_window_features": False,
    "forest-tree-max_depth": 9,
    "forest-rate": 0.1,
    "forest-criterion": "gini",
}
_WITH_WINDOW: Mapping[str, object] = {
    **_WITHOUT_WINDOW,
    "use_sliding_window_features": True,
    "features-window": 11,
}


@pytest.mark.parametrize(
    "changed",
    [
        _space(),
        _space(depth=lambda space, name: space.suggest_int(name, 1, 100)),
        _space(depth=lambda space, name: space.suggest_int(name, 12, 14)),
        _space(depth=lambda space, name: space.suggest_int(name, 2, 30, step=4)),
        _space(rate=lambda space, name: space.suggest_float(name, 0.2, 0.3, log=True)),
        _space(window=lambda space, name: space.suggest_int(name, 101, 103)),
    ],
    ids=["none", "wider", "narrower", "step", "float", "branch"],
)
def test_a_search_continues_with_other_ranges(
    tmp_path: Path, changed: type[ParamsPipeline]
) -> None:
    path = tmp_path / "study.log"
    given = [_WITHOUT_WINDOW, _WITH_WINDOW]
    _ = _search(path, _space(), first_trials=given)
    study = _search(path, changed, num_trials=4, first_trials=given[:0])
    assert [trial.state for trial in study.trials] == [TrialState.COMPLETE] * 4
    assert [trial.params for trial in study.trials[:2]] == given


_REFUSED = {
    "a fixed value": (
        _space(trees=200),
        (
            "no longer gives the settings that it ran with: forest.n_estimators was "
            "20, and is now 200"
        ),
    ),
    "the type of a fixed value": (
        _space(trees=20.0),
        "forest.n_estimators was 20, and is now 20.0",
    ),
    "a renamed parameter": (
        _space(max_depth="depth_limit"),
        "does not have the parameter 'forest-tree-depth_limit'",
    ),
    "a new parameter": (
        _space(further=_depth),
        "does not have the parameter 'further', which SearchParams now has",
    ),
    "a fixed value in place of a parameter": (
        _space(criterion=lambda space, name: _fixed(space, name, "entropy")),
        "forest.criterion was 'gini', and is now 'entropy'",
    ),
    "another kind": (
        _space(depth=lambda space, name: space.suggest_float(name, 2, 30)),
        "'forest-tree-max_depth' from IntDistribution.*now has FloatDistribution",
    ),
    "another scale": (
        _space(rate=lambda space, name: space.suggest_float(name, 0.01, 1.0)),
        "'forest-rate' from FloatDistribution.*log=True.*FloatDistribution.*log=False",
    ),
    "other choices": (
        _space(
            criterion=lambda space, name: space.suggest_categorical(
                name, ["gini", "entropy", "log_loss"]
            )
        ),
        "'forest-criterion' from CategoricalDistribution.*log_loss",
    ),
}


def _fixed(space: ParameterSpace, name: str, value: object) -> Suggestion:
    space.assign(name, value)
    return Suggestion(value, space, name)


@pytest.mark.parametrize(("changed", "message"), _REFUSED.values(), ids=_REFUSED)
def test_a_search_does_not_continue_with_other_settings(
    tmp_path: Path, changed: type[ParamsPipeline], message: str
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _space(), first_trials=[_WITHOUT_WINDOW], num_trials=1)
    recorded = load_study(path).user_attrs
    advice = "Undo the change, or start a new study with another storage_path"
    with pytest.raises(
        ValueError, match=f"^trial 0 of study '.*{message}.*{advice}.*in this journal"
    ):
        _ = _search(path, changed)
    study = load_study(path)
    assert (len(study.trials), study.user_attrs) == (1, recorded)


class _ByMean(StubClassifier):
    """A classifier without parameters."""

    @override
    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return {}


class _ByMedian(_ByMean):
    """Another classifier without parameters."""


_SMOOTHING = ParamsSmoothing(sliding_metric="mean", window_size=5)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ({"params": 3}, {"params": 4}, "n_estimators.params was 3, and is now 4"),
        ({"a": 3}, {"b": 3}, "n_estimators.a was 3, and is now missing"),
        (None, {"a": 3}, "n_estimators was None, and is now {'a': 3}"),
        (
            None,
            _SMOOTHING,
            "n_estimators was None, and is now {'class': 'ParamsSmoothing', .*}",
        ),
        (_ByMean(), _ByMedian(), "n_estimators was '.*_ByMean', and is now '.*Median'"),
    ],
    ids=["the name params", "a key", "a new dict", "a new object", "another class"],
)
def test_the_error_names_the_setting(
    tmp_path: Path, before: object, after: object, message: str
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _space(trees=before), num_trials=1)
    with pytest.raises(ValueError, match=rf"ran with: forest\.{message}\. Undo"):
        _ = _search(path, _space(trees=after))


def test_the_error_names_another_class(tmp_path: Path) -> None:
    """The error names the class also if the study does not record it."""
    path = tmp_path / "study.log"
    _ = _search(path, _space(), num_trials=1)
    without_entry(path, "params_class")

    class Renamed(_space(), ABC):
        """The same fields and values under another name."""

    message = "ran with: the class was '.*SearchParams', and is now '.*Renamed'"
    with (
        pytest.warns(UserWarning, match="does not record the parameter class"),
        pytest.raises(ValueError, match=message),
    ):
        _ = _search(path, Renamed)


@pytest.mark.parametrize("conflicting", [0, 1])
def test_every_completed_trial_is_compared(tmp_path: Path, conflicting: int) -> None:
    path = tmp_path / "study.log"
    given = [_WITHOUT_WINDOW, _WITHOUT_WINDOW]
    given[conflicting] = _WITH_WINDOW
    _ = _search(path, _space(), first_trials=given)
    changed = _space(window=lambda space, name: _fixed(space, name, 5))
    message = f"^trial {conflicting} of study .*: window was 11, and is now 5"
    with pytest.raises(ValueError, match=message):
        _ = _search(path, changed)


def test_a_branch_that_no_trial_has_taken_can_change(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _space(), first_trials=[_WITHOUT_WINDOW], num_trials=1)
    changed = _space(window=lambda space, name: space.suggest_float(name, 0.0, 1.0))
    assert len(_search(path, changed, num_trials=4).trials) == 4


class _StrictSpace(ParamsPipeline):
    """A class whose limit can change between two searches."""

    weight: float
    limit: float = 1.0

    def __post_init__(self) -> None:
        if self.weight > PARAM_DEFAULTS.sampling.fraction.max:
            raise ValueError("the weight is too large")

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("balance_sample_weights", False)
        space.assign("use_sliding_window_features", False)
        _ = space.suggest_float("weight", 0.5, 1.0)


def test_an_error_of_the_class_names_the_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _StrictSpace, num_trials=1)
    monkeypatch.setattr(PARAM_DEFAULTS.sampling.fraction, "max", 0.4)
    with pytest.raises(ValueError, match="the weight is too large") as raised:
        _ = _search(path, _StrictSpace)
    assert "raised for the values of trial 0 of study" in raised.value.__notes__[0]


def test_a_new_parameter_is_named_when_its_value_does_not_fit_the_class(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _space(), num_trials=1)

    def strict(space: ParameterSpace, name: str) -> Suggestion:
        suggestion = space.suggest_int(name, 0, 5)
        if suggestion.value == 0:
            raise RuntimeError("the class refuses the lowest value")
        return suggestion

    with pytest.raises(ValueError, match="does not have the parameter 'further'"):
        _ = _search(path, _space(further=strict))


# == ranges that leave earlier values outside ==


class RangeParams(ParamsPipeline):
    """All kinds of ranges, with bounds from ``PARAM_DEFAULTS``.

    The ranges of ``last_slice`` and of the upper quantile start at another value.
    """

    window_size: int
    threshold: float
    fraction: float
    slices: int
    last_slice: int
    quantiles: ParamsQuantileRangeFilter
    params_smoothing: ParamsSmoothing | None = None

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        windows, slices = (
            PARAM_DEFAULTS.aggregator.window_size,
            PARAM_DEFAULTS.aggregator.num_slices_per_window,
        )
        threshold = PARAM_DEFAULTS.postprocess.threshold
        fraction = PARAM_DEFAULTS.sampling.fraction
        space.assign("balance_sample_weights", False)
        _ = space.suggest_int("window_size", windows.min, windows.max, windows.step)
        _ = space.suggest_float("threshold", threshold.min, threshold.max, 0.05)
        _ = space.suggest_float("fraction", fraction.min, fraction.max, log=True)
        first_slice = space.suggest_int("slices", slices.min, slices.max, slices.step)
        _ = space.suggest_int("last_slice", int(first_slice), slices.max)
        quantiles = ParamsQuantileRangeFilter.init_from(space.subspace("quantiles"))
        space.assign("quantiles", quantiles)
        with space.suggest_bool("use_sliding_window_features").choice() as branch:
            space.assign("params_smoothing", ParamsSmoothing.init_from(branch))


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_the_search_proposes_from_the_new_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_jobs: int
) -> None:
    """After ten trials, the sampler starts to use the values of earlier ones."""
    path = tmp_path / "study.log"
    _ = _search(path, RangeParams, num_trials=12, n_jobs=n_jobs)
    aggregator, postprocess = PARAM_DEFAULTS.aggregator, PARAM_DEFAULTS.postprocess
    bounds = {
        "window_size": (aggregator.window_size, 101, 141),
        "threshold": (postprocess.threshold, 0.4, 0.6),
        "fraction": (PARAM_DEFAULTS.sampling.fraction, 0.01, 0.05),
        "slices": (aggregator.num_slices_per_window, 2, 2),
        "last_slice": (aggregator.num_slices_per_window, 2, 2),
        "quantiles-upper": (postprocess.qrf_quantile, 0.1, 0.3),
        "use_sliding_window_features-True-window_size": (
            postprocess.window_size,
            21,
            25,
        ),
    }
    for of_defaults, low, high in bounds.values():
        monkeypatch.setattr(of_defaults, "min", low)
        monkeypatch.setattr(of_defaults, "max", high)
    study = _search(path, RangeParams, num_trials=24, n_jobs=n_jobs)
    assert [trial.state for trial in study.trials] == [TrialState.COMPLETE] * 24
    for name, (_, low, high) in bounds.items():
        values = [t.params[name] for t in study.trials[12:] if name in t.params]
        assert values
        assert low <= min(values) <= max(values) <= high


# == before the first completed trial ==


def test_a_failed_trial_does_not_fix_the_settings(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    with pytest.raises(RuntimeError, match="first draft"):
        _ = _search(path, _space(), extractor_factory=_fails)  # pyright: ignore[reportArgumentType]
    changed = _space(trees=200, max_depth="depth_limit", further=_depth)
    study = _search(path, changed, num_trials=1)
    states = [trial.state for trial in study.trials]
    assert states == [TrialState.FAIL, TrialState.COMPLETE]


def test_a_kind_that_optuna_does_not_change_is_refused_before_a_trial(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    with pytest.raises(RuntimeError, match="first draft"):
        _ = _search(path, _space(), extractor_factory=_fails)  # pyright: ignore[reportArgumentType]
    changed = _space(
        max_depth="depth_limit",
        rate=lambda space, name: space.suggest_int(name, 1, 3),
    )
    with pytest.raises(ValueError, match="trial 0 .*'forest-rate'.*resume=False"):
        _ = _search(path, changed)
    assert len(load_study(path).trials) == 1


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        (_space(max_depth="depth_limit"), "does not have the parameter '.*depth_limit"),
        (
            _space(rate=lambda space, name: _fixed(space, name, 0.1)),
            "has the parameter 'forest-rate', which SearchParams does not use",
        ),
        (
            _space(depth=lambda space, name: space.suggest_int(name, 20, 30)),
            "has the value 9 for 'forest-tree-max_depth', which the search cannot",
        ),
    ],
    ids=["renamed", "removed", "outside"],
)
def test_settings_that_an_earlier_run_has_queued_are_checked(
    tmp_path: Path, changed: type[ParamsPipeline], message: str
) -> None:
    path = tmp_path / "study.log"
    given = [_WITH_WINDOW, _WITHOUT_WINDOW]
    with pytest.raises(RuntimeError, match="first draft"):
        _ = _search(path, _space(), first_trials=given, extractor_factory=_fails)  # pyright: ignore[reportArgumentType]
    queued = "An earlier run has queued this trial.*another storage_path"
    with pytest.raises(ValueError, match=f"^trial 1 of study '.*{message}.*{queued}"):
        _ = _search(path, changed)
    study = _search(path, _space(trees=200))
    assert study.trials[1].params == _WITHOUT_WINDOW


# == recorded settings ==


def test_a_trial_records_its_complete_settings(tmp_path: Path) -> None:
    path = tmp_path / "study.log"
    study = _search(path, _space(), first_trials=[_WITH_WINDOW], num_trials=1)
    settings = study.trials[0].user_attrs["settings"]
    assert settings == {
        "class": "_space.<locals>.SearchParams",
        "fields": {
            "balance_sample_weights": False,
            "use_sliding_window_features": True,
            "params_feature_aggregator": None,
            "params_classifier": None,
            "params_category_output": None,
            "forest": {
                "class": "_space.<locals>.ForestParams",
                "fields": {
                    "n_estimators": 20,
                    "max_depth": 9,
                    "rate": 0.1,
                    "criterion": "gini",
                },
            },
            "window": 11,
            "further": None,
        },
    }


class _Level(Enum):
    ANNOTATION = "annotation"
    PREDICTION = "prediction"


class _Depth(IntEnum):
    LOW = 4
    HIGH = 9


_WITHOUT_JSON: Mapping[str, tuple[object, object]] = {
    "number": (np.int64(3), np.int64(4)),
    "array": (np.zeros(2), np.ones(2)),
    "tuple": ((1, 2), (2, 1)),
    "keys": ({("a", "b"): 1}, {("a", "b"): 2}),
    "function": (tiny_factory, constant_scorer),
    "function of numpy": (np.mean, np.median),
    "class": (StubClassifier, RangeParams),
    "classifier": (StubClassifier(1), StubClassifier(2)),
    "nan": (float("nan"), 0.0),
    "set": ({"walk"}, {"walk", "rest"}),
    "enum": (_Level.ANNOTATION, _Level.PREDICTION),
    "enum of integers": (_Depth.LOW, _Depth.HIGH),
    "keys of an enum": (
        {_Level.ANNOTATION: 1, _Level.PREDICTION: 2},
        {_Level.ANNOTATION: 3, _Level.PREDICTION: 2},
    ),
    "path": (Path("a.json"), Path("b.json")),
    "date": (date(2026, 1, 1), date(2026, 1, 2)),
}


@pytest.mark.parametrize(("value", "other"), _WITHOUT_JSON.values(), ids=_WITHOUT_JSON)
def test_any_fixed_value_is_recorded(
    tmp_path: Path, value: object, other: object
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _space(trees=value), num_trials=1)
    assert len(_search(path, _space(trees=value)).trials) == 2
    with pytest.raises(ValueError, match="forest.n_estimators.* was"):
        _ = _search(path, _space(trees=other), num_trials=3)


@pytest.mark.parametrize(
    ("value", "recorded"),
    [
        (lambda: 1, "<lambda>"),
        (object(), "object"),
        (partial(tiny_factory), "partial"),
        (np.random.default_rng(0), "Generator"),
    ],
    ids=["lambda", "object", "partial", "generator"],
)
def test_an_address_in_memory_is_not_recorded(
    tmp_path: Path, value: object, recorded: str
) -> None:
    study = _search(tmp_path / "study.log", _space(trees=value), num_trials=1)
    settings = study.trials[0].user_attrs["settings"]
    assert settings["fields"]["forest"]["fields"]["n_estimators"] == recorded


def test_choices_that_a_journal_stores_as_lists_do_not_count_as_other_ones(
    tmp_path: Path, recwarn: pytest.WarningsRecorder
) -> None:
    def pairs(space: ParameterSpace, name: str) -> Suggestion:
        pair = space.suggest_categorical(name, [(1, 2)])
        # A list cannot be the key of a dict.
        _ = {(1, 2): "narrow"}[pair.value]  # pyright: ignore[reportArgumentType]
        return pair

    path = tmp_path / "study.log"
    _ = _search(path, _space(criterion=pairs), num_trials=1)
    assert len(_search(path, _space(criterion=pairs)).trials) == 2
    assert all("persistent storage" in str(warning.message) for warning in recwarn)


def test_a_study_without_recorded_settings_is_compared_by_its_parameters(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.log"
    _ = _search(path, _space(), first_trials=[_WITHOUT_WINDOW], num_trials=1)
    without_entry(path, "settings")
    for changed, message in (
        (_space(max_depth="depth_limit"), "does not have the parameter"),
        (
            _space(rate=lambda space, name: _fixed(space, name, 0.1)),
            "has the parameter 'forest-rate', which SearchParams does not use now",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            _ = _search(path, changed)
    message = "does not record the fixed values of 1 of its completed trials"
    with pytest.warns(UserWarning, match=message) as warned:
        study = _search(path, _space(trees=200))
    assert warned[0].filename == _search.__code__.co_filename
    assert len(study.trials) == 2
