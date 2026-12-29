"""Settings that a search runs before it proposes any."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import optuna
from optuna.trial import TrialState

from vassi.optimization._given_settings import GivenSettings
from vassi.optimization._mappings import checked_mappings
from vassi.optimization._same_settings import NEW_STUDY
from vassi.optimization.params import Params

_ENTRY = "first_trial"
"""Attribute of a trial that was queued here, with its settings."""


def checked_first_trials(
    params_cls: type[Params],
    first_trials: Sequence[Mapping[str, object]],
    *,
    num_trials: int,
) -> list[dict[str, object]]:
    """Return the settings with the values that the trials will record.

    Raises:
        TypeError: If ``first_trials`` is not a sequence of mappings with
            strings as keys.
        ValueError: If an entry does not have the parameters of ``params_cls`` or
            has a value that the search cannot propose, or if there are more
            entries than ``num_trials``.
    """
    entries = checked_mappings("first_trials", first_trials, keys="parameters")
    advice = (
        "Correct the entry or the search space, or leave out an entry that the study "
        "has completed. The names are those of study.best_params."
    )
    checked = [
        _checked_settings(
            params_cls, settings, given=f"first_trials[{index}]", advice=advice
        )
        for index, settings in enumerate(entries)
    ]
    if len(checked) > num_trials:
        msg = (
            f"first_trials has {len(checked)} settings, but num_trials is "
            f"{num_trials}, which includes them. Pass a num_trials of at least "
            f"{len(checked)}, or fewer settings."
        )
        raise ValueError(msg)
    return checked


def _checked_settings(
    params_cls: type[Params], settings: Mapping[str, object], *, given: str, advice: str
) -> dict[str, object]:
    source = GivenSettings(settings, given=given, advice=advice)
    try:
        _ = params_cls.init_from(source)
    except Exception as error:
        # An error of the class itself does not say where the values come from.
        if not str(error).startswith(given):
            error.add_note(f"raised for {given}")
        raise
    unused = source.unused()
    if unused:
        noun = "parameter" if len(unused) == 1 else "parameters"
        listed = ", ".join(repr(name) for name in unused)
        msg = (
            f"{given} has the {noun} {listed}, which {params_cls.__name__} does not "
            f"use with these settings. {advice}"
        )
        raise ValueError(msg)
    return source.used


def require_valid_queue(study: optuna.Study, params_cls: type[Params]) -> None:
    """Check the settings that an earlier run has queued and not started.

    Raises:
        ValueError: If ``params_cls`` now has other parameters or ranges.
    """
    for trial in study.get_trials(deepcopy=False, states=[TrialState.WAITING]):
        settings = trial.user_attrs.get(_ENTRY)
        # A trial that was enqueued by hand can leave parameters to the sampler.
        if settings is not None:
            _ = _checked_settings(
                params_cls,
                settings,
                given=f"trial {trial.number} of study {study.study_name!r}",
                advice=f"An earlier run has queued this trial. {NEW_STUDY}",
            )


def unfinished_first_trials(
    study: optuna.Study, first_trials: Sequence[dict[str, object]], *, num_trials: int
) -> list[dict[str, object]]:
    """Return the settings that have to be queued in ``study``.

    The settings of completed trials are left out, and those of trials that an
    earlier run has queued and not started.

    Raises:
        ValueError: If a run up to ``num_trials`` completed trials would end
            before all settings have run.
    """
    completed = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
    waiting = study.get_trials(deepcopy=False, states=[TrialState.WAITING])
    not_completed = _without(first_trials, [trial.params for trial in completed])
    queued = [trial.user_attrs.get(_ENTRY) for trial in waiting]
    missing = _without(not_completed, queued)
    # Every waiting trial runs before a proposed one, also one of another run.
    needed = len(completed) + len(waiting) + len(missing)
    if not_completed and needed > num_trials:
        msg = (
            f"study {study.study_name!r} has not completed {len(not_completed)} of the "
            f"settings in first_trials. With its {len(completed)} completed and "
            f"{len(waiting)} queued trials, it needs a num_trials of at least "
            f"{needed}, but num_trials is {num_trials}. "
            "Raise num_trials, or leave out these settings."
        )
        raise ValueError(msg)
    return missing


def _without(
    settings: Sequence[dict[str, object]], others: Sequence[object]
) -> list[dict[str, object]]:
    """Return ``settings`` without one entry for each equal one in ``others``."""
    remaining = list(others)
    left: list[dict[str, object]] = []
    for entry in settings:
        if entry in remaining:
            remaining.remove(entry)
        else:
            left.append(entry)
    return left


def queue_first_trials(
    study: optuna.Study, first_trials: Sequence[dict[str, object]]
) -> None:
    """Add a waiting trial for each entry, which the next workers run first."""
    for settings in first_trials:
        study.enqueue_trial(settings, user_attrs={_ENTRY: settings})
