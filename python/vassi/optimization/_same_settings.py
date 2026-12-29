"""Check that the completed trials of a study still give their settings.

A score depends on the settings of its trial and not on the ranges from which they
came. A study can continue with other ranges, but not with another fixed value.
"""

from __future__ import annotations

import json
from contextlib import suppress
from typing import Final, override

import optuna
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
    check_distribution_compatibility,
    distribution_to_json,
    json_to_distribution,
)
from optuna.trial import FrozenTrial, TrialState

from vassi.optimization._descriptions import Json, described
from vassi.optimization._given_settings import GivenSettings
from vassi.optimization._messages import noted, warn_caller
from vassi.optimization.params import Params

NEW_STUDY: Final = (
    "Undo the change, or start a new study with another storage_path. With "
    "resume=False, the new study replaces all studies in this journal."
)
"""Last sentences of an error for a study that cannot continue."""

_ENTRY: Final = "settings"
"""Attribute of a trial with all of its settings, including the fixed ones."""


def record_settings(trial: optuna.trial.Trial, params: Params) -> None:
    trial.set_user_attr(_ENTRY, _as_stored(params))


def _as_stored(params: Params) -> Json:
    """Describe settings as a journal gives them back."""
    stored: Json = json.loads(json.dumps(described(params, other=_written)))
    return stored


def _written(value: object) -> Json:
    """Return the name of a function or class, and the ``repr`` of another object."""
    written: str = getattr(value, "__qualname__", repr(value))
    # An address in memory is another one after a new start.
    return type(value).__qualname__ if " at 0x" in written else written


def require_same_settings(study: optuna.Study, params_cls: type[Params]) -> None:
    """Raise an error if a completed trial would have other settings now.

    A warning is given if a completed trial does not record its fixed values.

    Raises:
        ValueError: If ``params_cls`` does not give the settings of a completed trial
            for its values, or if Optuna refuses the new range of a parameter that any
            trial has.
    """
    for trial in study.get_trials(deepcopy=False):
        given = f"trial {trial.number} of study {study.study_name!r}"
        with noted(f"raised for the values of {given}, which the search continues"):
            change = _change(trial, params_cls)
        if change is not None:
            msg = f"{given} {change}. {NEW_STUDY}"
            raise ValueError(msg)
    completed = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
    unrecorded = sum(_ENTRY not in trial.user_attrs for trial in completed)
    if unrecorded:
        msg = (
            f"study {study.study_name!r} does not record the fixed values of "
            f"{unrecorded} of its completed trials, as in earlier versions of vassi. "
            "It is continued without a check of these values. If one of them has "
            "changed, start a new study."
        )
        warn_caller(msg)


def _change(trial: FrozenTrial, params_cls: type[Params]) -> str | None:
    """Say which change keeps the study of a trial from continuing, if any does."""
    values = _ValuesOfTrial(trial)
    # The class can refuse the values of a failed trial, or one that is filled in.
    with suppress(Exception):
        _ = params_cls.init_from(values)
    name = params_cls.__name__
    if values.refused is not None:
        parameter, earlier, present = values.refused
        return (
            f"has {parameter!r} from {earlier}, and {name} now has {present}. Optuna "
            "does not continue a study with another kind of range, another log or "
            "other choices"
        )
    if trial.state != TrialState.COMPLETE:
        return None
    if values.missing is not None:
        return f"does not have the parameter {values.missing!r}, which {name} now has"
    params = params_cls.init_from(values)
    if _ENTRY in trial.user_attrs:
        return _difference(trial.user_attrs[_ENTRY], _as_stored(params))
    # A study from an earlier version of vassi does not have the entry.
    unused = values.unused()
    if unused:
        return f"has the parameter {unused[0]!r}, which {name} does not use now"
    return None


class _ValuesOfTrial(GivenSettings):
    """The values of a trial, for the ranges that a class has now.

    Attributes:
        missing: The first parameter that the trial does not have, if any.
        refused: The first parameter with a new range that Optuna refuses, the range
            in the trial and the new one, if any.
    """

    def __init__(self, trial: FrozenTrial) -> None:
        super().__init__(trial.params, given=f"trial {trial.number}", advice="")
        self._recorded: dict[str, BaseDistribution] = trial.distributions
        self.missing: str | None = None
        self.refused: tuple[str, BaseDistribution, BaseDistribution] | None = None

    @override
    def _highest[N: (int, float)](self, low: N, high: N) -> N:
        # A range that starts at another value of the trial can end below it now.
        return max(low, high)

    @override
    def _checked(self, name: str, distribution: BaseDistribution) -> object:
        """Return the value of a parameter, which can be outside of ``distribution``.

        A parameter without a usable value gets any value of ``distribution``, and the
        parameters after it are then compared too.
        """
        recorded = self._recorded.get(name)
        if recorded is None:
            self.missing = self.missing or name
        elif _optuna_refuses(distribution, after=recorded):
            self.refused = self.refused or (name, recorded, distribution)
        else:
            internal = recorded.to_internal_repr(self._settings[name])
            self.used[name] = distribution.to_external_repr(internal)
            return self.used[name]
        if isinstance(distribution, CategoricalDistribution):
            return distribution.choices[0]
        assert isinstance(distribution, IntDistribution | FloatDistribution)
        return distribution.low


def _optuna_refuses(present: BaseDistribution, *, after: BaseDistribution) -> bool:
    # A journal has lists in place of tuples.
    stored = json_to_distribution(distribution_to_json(present))
    try:
        check_distribution_compatibility(after, stored)
    except ValueError:
        return True
    return False


class _Missing:
    @override
    def __repr__(self) -> str:
        return "missing"


_MISSING: Final = _Missing()


def _difference(
    was: Json | _Missing, now: Json | _Missing, name: str = ""
) -> str | None:
    """Name the first setting that differs, with both values."""
    if isinstance(was, dict) and isinstance(now, dict):
        # The names leave out the keys with which a description divides an object.
        is_object = was.keys() in ({"class", "fields"}, {"class", "params"})
        for key in was | now:
            inner = name if is_object else f"{name}.{key}".removeprefix(".")
            if found := _difference(
                was.get(key, _MISSING), now.get(key, _MISSING), inner
            ):
                return found
    # NaN is not equal to itself, and 1 is equal to 1.0 and True.
    elif repr(was) != repr(now):
        return (
            f"no longer gives the settings that it ran with: {name or 'the class'} "
            f"was {was!r}, and is now {now!r}"
        )
    return None
