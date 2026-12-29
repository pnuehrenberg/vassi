"""Unit tests for vassi.optimization.params."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, override

import numpy as np
import numpy.typing as npt
import optuna
import pytest
from optuna.distributions import IntDistribution
from optuna.trial import TrialState

from vassi.optimization.params import (
    BooleanSuggestion,
    Condition,
    Configurator,
    ParameterSpace,
    Params,
    Suggestion,
)


class _DemoParams(Params):
    a: int
    b: float

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_int("a", 0, 10)
        _ = space.suggest_float("b", 0.0, 1.0)


class _BranchAssignParams(Params):
    """Computes a field from inside a conditional sub-space."""

    flag: bool
    nested_value: int | None = None

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        flag = space.suggest_bool("flag")
        with flag as branch:
            branch.assign("nested_value", 7)


class _ConflictingAssignParams(Params):
    """Assigns one field two different values, at two levels of the tree."""

    flag: bool
    nested_value: int | None = None

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        flag = space.suggest_bool("flag")
        space.assign("nested_value", 1)
        with flag as branch:
            branch.assign("nested_value", 2)


class _BranchShadowParams(Params):
    """Suggests, inside a branch, a parameter whose leaf name is a field."""

    flag: bool
    window_size: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_int("window_size", 3, 31, step=2)
        flag = space.suggest_bool("flag")
        with flag as branch:
            _ = branch.suggest_int("window_size", 100, 200)


class _NestedParams(Params):
    """Inner parameter set, built from a branch of an enclosing tree."""

    window_size: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_int("window_size", 3, 31, step=2)


class _OuterNestingParams(Params):
    """Builds a nested set from a branch and declares the same field name."""

    flag: bool
    window_size: int
    nested: _NestedParams | None = None

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        _ = space.suggest_int("window_size", 3, 31, step=2)
        flag = space.suggest_bool("flag")
        with flag as branch:
            space.assign("nested", _NestedParams.init_from(branch))


class _ArrayAssignParams(Params):
    """Assigns an array-valued field two different arrays."""

    flag: bool
    weights: npt.NDArray[np.float64] | None = None

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        flag = space.suggest_bool("flag")
        space.assign("weights", np.zeros(3))
        with flag as branch:
            branch.assign("weights", np.ones(3))


class _RepeatedAssignParams(Params):
    """Assigns one field the same value at two levels of the tree."""

    flag: bool
    nested_value: int | None = None

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        flag = space.suggest_bool("flag")
        space.assign("nested_value", 7)
        with flag as branch:
            branch.assign("nested_value", 7)


class _AssignThenSuggestParams(Params):
    """Assigns the fields first and suggests them afterwards."""

    window_size: int
    flag: bool

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.assign("window_size", 7)
        space.assign("flag", True)
        _ = space.suggest_int("window_size", 3, 31, step=2)
        _ = space.suggest_bool("flag")


@pytest.mark.parametrize(
    "source, field",
    [
        ({"window_size": 9, "flag": True}, "window_size"),
        ({"window_size": 7, "flag": False}, "flag"),
    ],
)
def test_suggesting_another_value_for_an_assigned_field_raises(
    source: dict[str, object], field: str
) -> None:
    with pytest.raises(ValueError, match=f"Conflicting values for '{field}'"):
        _ = _AssignThenSuggestParams.init_from(source)


def test_suggesting_the_assigned_value_is_allowed() -> None:
    source: dict[str, object] = {"window_size": 7, "flag": True}
    assert _AssignThenSuggestParams.init_from(source).to_dict() == source


def test_assign_on_subspace_reaches_the_enclosing_parameter_set() -> None:
    """A branch assignment fills the field of the set being built."""
    assert _BranchAssignParams.init_from({"flag": True}).nested_value == 7


def test_assign_on_inactive_subspace_records_nothing() -> None:
    """A branch that was not taken leaves the field at its default."""
    assert _BranchAssignParams.init_from({"flag": False}).nested_value is None


def test_repeated_assignment_of_the_same_value_is_allowed() -> None:
    """Two levels agreeing on a value is not a conflict."""
    assert _RepeatedAssignParams.init_from({"flag": True}).nested_value == 7


def test_conflicting_assignment_across_levels_raises() -> None:
    """Two levels disagreeing names the field rather than picking a winner."""
    with pytest.raises(ValueError, match="nested_value"):
        _ = _ConflictingAssignParams.init_from({"flag": True})


def test_conflicting_array_assignment_raises() -> None:
    """An elementwise comparison is no answer, so it counts as a conflict."""
    with pytest.raises(ValueError, match="weights"):
        _ = _ArrayAssignParams.init_from({"flag": True})


def test_subspace_suggestion_does_not_reach_an_enclosing_field() -> None:
    """A branch parameter whose leaf name is a field stays out of the set."""
    src: dict[str, object] = {
        "window_size": 7,
        "flag": True,
        "flag-True-window_size": 150,
    }
    assert _BranchShadowParams.init_from(src).window_size == 7


def test_nested_parameter_set_records_only_into_its_own_fields() -> None:
    """A nested set built from a branch leaves the enclosing set alone."""
    src: dict[str, object] = {
        "window_size": 7,
        "flag": True,
        "flag-True-window_size": 21,
    }
    params = _OuterNestingParams.init_from(src)
    assert params.window_size == 7
    assert params.nested is not None
    assert params.nested.window_size == 21


def test_assign_without_a_parameter_set_raises() -> None:
    """A space built directly has no field buffer to record into."""
    space = ParameterSpace(source={})
    with pytest.raises(ValueError, match="cannot set the field 'label'.*init_from"):
        space.assign("label", "fixed")


def test_init_from_dict_round_trip() -> None:
    src: dict[str, object] = {"a": 5, "b": 0.25}
    p = _DemoParams.init_from(src)
    assert p.a == 5
    assert p.b == 0.25
    assert p.to_dict() == src


def test_float_conversion_accepts_an_integer_value() -> None:
    """A replayed ``0`` reads as a float where a float is expected."""
    space = ParameterSpace(source={"lower": 0})
    assert float(space.suggest_float("lower", 0.0, 1.0)) == 0.0


def test_float_conversion_rejects_a_boolean_value() -> None:
    """A boolean signals a wrong ``suggest_*`` call, not a number."""
    space = ParameterSpace(source={"flag": True})
    with pytest.raises(TypeError, match="not float"):
        _ = float(space.suggest_bool("flag"))


def test_int_conversion_rejects_a_boolean_value() -> None:
    """A boolean signals a wrong ``suggest_*`` call for an int field too."""
    space = ParameterSpace(source={"flag": True})
    with pytest.raises(TypeError, match="not int"):
        _ = int(space.suggest_bool("flag"))


@pytest.mark.parametrize(
    "suggest",
    [
        lambda space: space.suggest_int("x", 0, 10),
        lambda space: space.suggest_bool("x"),
    ],
    ids=["int", "bool"],
)
def test_a_source_of_another_type_is_rejected(
    suggest: Callable[[ParameterSpace], Suggestion],
) -> None:
    source = optuna.create_study()
    space = ParameterSpace(source=source)  # pyright: ignore[reportArgumentType]
    message = "source must be an optuna.trial.Trial, .* or a dict, got Study"
    with pytest.raises(TypeError, match=message):
        _ = suggest(space)


def test_a_trial_records_the_parameters_of_a_subspace_with_its_prefix() -> None:
    trial = optuna.create_study().ask()
    space = ParameterSpace(source=trial).subspace("smoothing")
    size = int(space.suggest_int("size", 3, 3))
    is_on = space.suggest_bool("is_on").value
    assert trial.params == {"smoothing-size": size, "smoothing-is_on": is_on}


def test_boolean_suggestion_shorthand() -> None:
    """`with bs:` should be equivalent to `with bs.matches(True):`."""
    src: dict[str, object] = {"flag": True}
    space = ParameterSpace(source=src)
    bs: BooleanSuggestion = space.suggest_bool("flag")
    with bs as subspace:
        assert isinstance(subspace, ParameterSpace)


def test_configurator_happy_path() -> None:
    src: dict[str, object] = {"a": 1, "b": 2.0}
    space = ParameterSpace(source=src)
    cfg: Configurator[_DemoParams] = space.configure(_DemoParams)
    with cfg as sp:
        _ = sp.suggest_int("a", 0, 10)
        _ = sp.suggest_float("b", 0.0, 10.0)
    inst = cfg.instance
    assert isinstance(inst, _DemoParams)
    assert inst.a == 1
    assert inst.b == 2.0


def test_a_configurator_has_no_instance_before_the_end_of_its_block() -> None:
    cfg = ParameterSpace(source={"a": 1, "b": 2.0}).configure(_DemoParams)
    message = "no instance of _DemoParams yet.*Read instance after the block"
    with pytest.raises(ValueError, match=message):
        _ = cfg.instance
    with cfg as sp:
        _DemoParams.define(sp)
        with pytest.raises(ValueError, match=message):
            _ = cfg.instance
    assert cfg.instance.a == 1


def test_condition_truthiness() -> None:
    src: dict[str, object] = {"choice": "x"}
    space = ParameterSpace(source=src)
    s: Suggestion = space.suggest_categorical("choice", ["x", "y"])
    cond_x: Condition = s.matches("x")
    cond_y: Condition = s.matches("y")
    assert bool(cond_x) is True
    assert bool(cond_y) is False


def test_a_choice_of_none_matches_none() -> None:
    space = ParameterSpace(source={"metric": None})
    metric = space.suggest_categorical("metric", [None, "mean"])
    assert bool(metric.matches(None))
    assert not bool(metric.matches("mean"))
    with metric.matches(None) as branch:
        assert branch.is_active


def test_an_inactive_suggestion_does_not_match_none() -> None:
    space = ParameterSpace(source={}, active=False)
    metric = space.suggest_categorical("metric", [None, "mean"])
    assert not bool(metric.matches(None))


def test_suggest_float_log_with_dict_source_ignored() -> None:
    """Dict source pre-resolves values; bounds + log shape are no-ops."""
    src: dict[str, object] = {"lr": 0.05}
    space = ParameterSpace(source=src)
    out = space.suggest_float("lr", 0.005, 0.5, log=True)
    assert float(out) == 0.05


def test_suggest_float_log_forwards_to_optuna_trial() -> None:
    """log=True forwards to optuna.Trial.suggest_float; value is in-bounds."""
    import optuna

    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0),
        direction="maximize",
    )

    def _objective(trial: optuna.trial.Trial) -> float:
        space = ParameterSpace(source=trial)
        out = space.suggest_float("lr", 0.005, 0.5, log=True)
        v = float(out)
        # In-bounds is the contract optuna guarantees; log shape is
        # optuna's responsibility, we just check forwarding works.
        assert 0.005 <= v <= 0.5
        return v

    study.optimize(_objective, n_trials=4)
    assert len(study.trials) == 4


def test_suggest_float_log_with_step_raises() -> None:
    """optuna disallows step + log; the error surfaces through our wrapper."""
    import optuna

    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=0),
        direction="maximize",
    )

    def _objective(trial: optuna.trial.Trial) -> float:
        space = ParameterSpace(source=trial)
        _ = space.suggest_float("lr", 0.005, 0.5, step=0.01, log=True)
        return 0.0

    with pytest.raises(ValueError):
        study.optimize(_objective, n_trials=1, catch=())


def _study_of(
    trials: Sequence[tuple[int, float | None]],
    *,
    direction: Literal["maximize", "minimize"] = "maximize",
    state_without_value: TrialState = TrialState.FAIL,
) -> optuna.Study:
    """Return a study with a trial for each pair of a window size and a value."""
    study = optuna.create_study(direction=direction)
    for size, value in trials:
        study.add_trial(
            optuna.trial.create_trial(
                state=state_without_value if value is None else TrialState.COMPLETE,
                value=value,
                params={"window_size": size},
                distributions={"window_size": IntDistribution(3, 31, step=2)},
            )
        )
    return study


@pytest.mark.parametrize(
    ("direction", "sizes"),
    [
        ("maximize", {"trial 1": 5, "trial 3": 9, "trial 0": 3}),
        ("minimize", {"trial 2": 7, "trial 0": 3, "trial 1": 5}),
    ],
)
def test_the_best_trials_follow_the_direction_of_the_study(
    direction: Literal["maximize", "minimize"], sizes: dict[str, int]
) -> None:
    study = _study_of([(3, 0.4), (5, 0.6), (7, 0.2), (9, 0.6)], direction=direction)
    best = _NestedParams.from_best_trials(study, 3)
    assert {name: params.window_size for name, params in best.items()} == sizes
    assert list(best) == list(sizes)
    assert next(iter(best.values())) == _NestedParams.from_study(study)


def test_equal_parameters_count_once_among_the_best_trials() -> None:
    study = _study_of([(3, 0.4), (5, 0.6), (5, 0.7), (5, 0.7), (7, 0.1)])
    assert list(_NestedParams.from_best_trials(study, 2)) == ["trial 2", "trial 0"]


@pytest.mark.parametrize(
    "state", [TrialState.FAIL, TrialState.PRUNED, TrialState.RUNNING]
)
def test_all_completed_trials_are_returned_if_there_are_fewer(
    state: TrialState,
) -> None:
    study = _study_of([(3, None), (5, 0.6), (7, 0.7)], state_without_value=state)
    assert list(_NestedParams.from_best_trials(study, 5)) == ["trial 2", "trial 1"]


def test_the_best_trials_of_a_study_without_a_completed_trial_raise() -> None:
    with pytest.raises(ValueError, match="does not have a completed trial"):
        _ = _NestedParams.from_best_trials(_study_of([(3, None)]), 1)


@pytest.mark.parametrize("num_trials", [0, -1])
def test_a_number_of_best_trials_below_one_raises(num_trials: int) -> None:
    with pytest.raises(ValueError, match=f"num_trials is {num_trials}.*at least 1"):
        _ = _NestedParams.from_best_trials(_study_of([(3, 0.4)]), num_trials)


def test_a_best_trial_without_a_parameter_of_the_class_is_named() -> None:
    study = _study_of([(3, 0.4), (5, 0.6)])
    with pytest.raises(KeyError, match="flag") as raised:
        _ = _OuterNestingParams.from_best_trials(study, 1)
    assert raised.value.__notes__ == ["raised for trial 1"]


def test_the_best_trials_of_a_study_with_several_objectives_raise() -> None:
    study = optuna.create_study(directions=["maximize", "minimize"])
    with pytest.raises(RuntimeError, match="multi-objective"):
        _ = _NestedParams.from_best_trials(study, 1)
