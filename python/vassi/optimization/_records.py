"""The arguments of a search that are the same for all trials of a study.

The values of two trials can be compared only if these arguments did not change
between them. A search records each of them in ``study.user_attrs``. It checks
the entries when it opens a study with completed trials, and again in every trial.
"""

from __future__ import annotations

import hashlib
import json
import operator
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final, Literal, final

import optuna
from optuna.trial import TrialState

from vassi.containers.scoping import grouping_scope, selection_scope
from vassi.optimization._descriptions import Json, defining_module
from vassi.optimization._messages import warn_caller

GroupingScope = (
    grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
)


class _Unknown(Enum):
    UNKNOWN = auto()


@final
@dataclass(frozen=True, kw_only=True)
class StudyRecord:
    """The value of an argument, and how a study records it.

    Attributes:
        entry: Name of the entry in ``study.user_attrs``.
        value: The value in the current search.
        noun: What the entry is, for the messages.
        given: Start of the clause that ends with the current value.
        advice: Last sentences of the error for another value.
        without_entry: The value of the trials in a study without the entry.
            Studies from earlier versions of vassi do not have all entries.
        written: Writes a value for the messages.
    """

    entry: str
    value: Json
    noun: str
    given: str
    advice: str
    without_entry: Json | Literal[_Unknown.UNKNOWN] = None
    written: Callable[[Json], str] = repr


def require_recorded(study: optuna.Study, records: Iterable[StudyRecord]) -> None:
    """Raise an error for the first value that is not the one ``study`` records.

    Raises:
        ValueError: If a value differs. A value that the study does not record is
            not compared, unless ``without_entry`` gives it.
    """
    entries = study.user_attrs
    for record in records:
        recorded = entries.get(record.entry, record.without_entry)
        if recorded is not _Unknown.UNKNOWN and recorded != record.value:
            msg = (
                f"study {study.study_name!r} records {record.noun} "
                f"{record.written(recorded)}, but {record.given} "
                f"{record.written(record.value)}. {record.advice}"
            )
            raise ValueError(msg)


def pin_records(study: optuna.Study, records: Iterable[StudyRecord]) -> None:
    """Record the values in ``study``, or raise an error if they are fixed already.

    The first completed trial fixes the values. Before that, the study takes those
    of the current search.

    A value stays unrecorded if ``study`` has completed trials that may have run
    under another one, and a warning is given. An entry with the current value would
    say that all trials had it. If a value is refused, the study is not changed.

    Raises:
        ValueError: If a value differs from the one of the completed trials.
    """
    fixed = bool(study.get_trials(deepcopy=False, states=[TrialState.COMPLETE]))
    records = list(records)
    if fixed:
        require_recorded(study, records)
    entries = study.user_attrs
    for record in records:
        unknown = record.without_entry is _Unknown.UNKNOWN
        if fixed and unknown and record.entry not in entries:
            msg = (
                f"study {study.study_name!r} does not record {record.noun} of its "
                f"trials. It is continued without a check, and {record.given} "
                f"{record.written(record.value)}. If its trials had another one, "
                "start a new study."
            )
            warn_caller(msg)
        elif record.entry not in entries or entries[record.entry] != record.value:
            study.set_user_attr(record.entry, record.value)


def _original(argument: str, reason: str) -> str:
    return f"{reason} Pass the original {argument}, or start a new study."


_OTHER_FOLDS: Final = (
    "Trials whose folds are made in different ways are not comparable."
)


def metric_record(scoring_function: Callable[..., float]) -> StudyRecord:
    """Record a scoring function by its name.

    Raises:
        ValueError: If the function does not have a usable name.
    """
    return StudyRecord(
        entry="objective_metric",
        value=scorer_identity(scoring_function),
        noun="the metric",
        given="scoring_function is",
        advice=_original(
            "scoring_function", "Scores of different metrics are not comparable."
        ),
        without_entry=_Unknown.UNKNOWN,
    )


def params_class_record(params_cls: type) -> StudyRecord:
    """Record a parameter class by its name, without the module.

    A script is ``__main__`` when it runs and has another name when it is
    imported.
    """
    return StudyRecord(
        entry="params_class",
        value=params_cls.__qualname__,
        noun="the parameter class",
        given="params_cls is",
        advice=_original(
            "params_cls", "Trials from different search spaces are not comparable."
        ),
        without_entry=_Unknown.UNKNOWN,
    )


def fold_count_record(k: int) -> StudyRecord:
    """Record the number of folds.

    Raises:
        ValueError: If ``k`` is below 2.
    """
    count = operator.index(k)
    if count < 2:
        msg = f"k is {count}, but a cross-validation needs at least 2 folds"
        raise ValueError(msg)
    return StudyRecord(
        entry="k",
        value=count,
        noun="the number of folds",
        given="k is",
        advice=_original("k", _OTHER_FOLDS),
        without_entry=_Unknown.UNKNOWN,
    )


def categories_record(
    categories: list[str] | dict[str, list[str]] | None,
) -> StudyRecord:
    """Record the required categories in their order, which the folds depend on.

    Raises:
        TypeError: If a journal cannot store the names.
    """
    return StudyRecord(
        entry="categories",
        value=_stored(categories, given="categories"),
        noun="the required categories",
        given="categories is",
        advice=_original("categories", _OTHER_FOLDS),
    )


def same_folds_record(same_folds: bool) -> StudyRecord:
    return StudyRecord(
        entry="same_folds",
        value=same_folds,
        noun="same_folds",
        given="same_folds is",
        advice=_original("same_folds", _OTHER_FOLDS),
        without_entry=False,
    )


def fold_seed_record(fold_seed: int | None) -> StudyRecord:
    """Record the seed of the folds that all trials share, if they do.

    A resumed run takes the seed from the study. It differs in a trial only if
    a second run without completed trials has recorded another one.
    """
    return StudyRecord(
        entry="fold_seed",
        value=fold_seed,
        noun="the fold seed",
        given="the folds of this run have the seed",
        advice=(
            "Another search has started with the same journal. Start only one at a "
            "time."
        ),
    )


def postprocessing_options_record(
    options: list[dict[str, Json]] | None,
) -> StudyRecord:
    """Record the options in their order, which decides between equal scores."""
    return StudyRecord(
        entry="postprocessing_options",
        value=None if options is None else list[Json](options),
        noun="the postprocessing options",
        given="postprocessing_options is",
        advice=_original(
            "postprocessing_options",
            "Trials that choose from different options are not comparable.",
        ),
    )


def storable_options(
    options: list[dict[str, object]] | None,
) -> list[dict[str, Json]] | None:
    """Return the postprocessing options as a journal gives them back.

    Raises:
        TypeError: If this is not an equal value.
    """
    if options is None:
        return None
    return [
        {
            keyword: _stored(
                value, given=f"postprocessing_options[{index}][{keyword!r}]"
            )
            for keyword, value in option.items()
        }
        for index, option in enumerate(options)
    ]


def _stored(value: object, *, given: str) -> Json:
    reason = ""
    try:
        stored: Json = json.loads(json.dumps(value))
        if stored == value:
            return stored
    except (TypeError, ValueError) as error:
        reason = f": {error}"
    msg = (
        f"{given} cannot be recorded unchanged{reason}, got {value!r} of type "
        f"{type(value).__name__}. Use numbers and strings of Python, True, False, "
        "None, lists, and dicts with strings as keys."
    )
    raise TypeError(msg)


def grouping_record(group_by: GroupingScope | None) -> StudyRecord:
    """Record a grouping by its partition of the actors.

    Raises:
        TypeError: If ``group_by`` is neither ``None`` nor a grouping scope.
    """
    return StudyRecord(
        entry="group_by",
        value=grouping_identity(group_by),
        noun="the grouping",
        given="group_by is",
        advice=_original(
            "group_by", "Trials with different groupings are not comparable."
        ),
        written=_written_grouping,
    )


def scorer_identity(scoring_function: Callable[..., float]) -> str:
    """Return the name under which a study records its scoring function.

    The name consists of the module and the name of the function. Two scorers
    with the same name in different modules can then be distinguished when a
    study is resumed. A scorer from :func:`~vassi.optimization.make_scorer`
    reports the module that defines the scorer class. Only its ``name``
    distinguishes it from other scorers.

    Raises:
        ValueError: If the scoring function does not have a usable
            ``__name__``, as for a bare :class:`functools.partial` or a
            lambda.
    """
    name = getattr(scoring_function, "__name__", None)
    if not isinstance(name, str) or not name or name == "<lambda>":
        given = (
            "a lambda"
            if name == "<lambda>"
            else f"an object of type {type(scoring_function).__qualname__}"
        )
        msg = (
            f"scoring_function needs a name that the study can record, got {given}. "
            "Define the function with def, build it with "
            "vassi.optimization.make_scorer, or give your class the attribute "
            "__name__."
        )
        raise ValueError(msg)
    return f"{defining_module(scoring_function)}.{name}"


def _key_ids(key: object) -> list[object]:
    """List the ids that a key of a grouping scope names, however it is written."""
    if isinstance(key, selection_scope.Actor):
        return [key.actor]
    if isinstance(key, selection_scope.SpecificActor):
        return [key.group, key.actor]
    return list(key) if isinstance(key, tuple) else [key]


def grouping_identity(group_by: object) -> dict[str, Json] | None:
    """Describe a grouping by its class and the partition of its keys.

    Folds depend on which keys share a block. They depend neither on the order
    of the mapping nor on the names of the blocks, and both are left out. The
    partition is recorded as a digest, because a mapping can have thousands of
    keys.

    Raises:
        TypeError: If ``group_by`` is neither ``None`` nor a grouping scope.
    """
    if group_by is None:
        return None
    if not isinstance(group_by, GroupingScope):
        msg = (
            "group_by must be a grouping_scope Actor, Recipient, Dyad or Group; "
            f"got {type(group_by).__name__}"
        )
        raise TypeError(msg)
    entries: list[tuple[list[object], Hashable]] = []
    for key, block in group_by.mapping.items():
        ids = _key_ids(key)
        if isinstance(group_by, grouping_scope.Group) and isinstance(
            block, GroupingScope
        ):
            scope = type(block).__name__
            entries += [
                ([*ids, scope, *_key_ids(inner)], inner_block)
                for inner, inner_block in block.mapping.items()
            ]
        else:
            entries.append((ids, block))
    # NumPy integers are ids too. JSON writes them with `operator.index`.
    block_of = {
        json.dumps(ids, default=operator.index): block for ids, block in entries
    }
    keys_of: dict[Hashable, list[str]] = {}
    for key, block in block_of.items():
        keys_of.setdefault(block, []).append(key)
    partition = json.dumps(sorted(sorted(keys) for keys in keys_of.values()))
    return {
        "scope": type(group_by).__name__,
        "blocks": len(keys_of),
        "sha256": hashlib.sha256(partition.encode()).hexdigest(),
    }


def _written_grouping(grouping: Json) -> str:
    if not isinstance(grouping, Mapping):
        return repr(grouping)
    digest = str(grouping["sha256"])[:8]
    return f"{grouping['scope']} with {grouping['blocks']} blocks (sha256 {digest})"
