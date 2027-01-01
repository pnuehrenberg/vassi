"""Record F1 scores of a trial in addition to the value that a search optimizes.

A search optimizes one value per trial, the result of the scoring function.
The metrics of a trial are F1 scores that show how this value came about.
They can be recorded after each postprocessing stage, for each
:term:`fold <Fold>` (one train/test split of the cross-validation), at three
levels and for each category. The search does not use them.

:class:`~vassi.optimization.MetricsSpec` computes these scores.
:func:`~vassi.optimization.metrics_to_user_attr` converts them for the journal,
the file in which `Optuna <https://optuna.org>`__ stores the trials, and
:func:`~vassi.optimization.metrics_from_user_attr` reads them back.
:func:`~vassi.optimization.metrics_to_long_rows` converts them to the rows of a
table.

To record metrics, pass a ``metrics_collector`` to
:class:`~vassi.optimization.KFoldExperiment` or
:func:`~vassi.optimization.run_optuna_hyperparameter_search`. The default is
``None``. The postprocessing function is then called without a callback, and
only the value for the search is computed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, Self, cast, final, get_args

import numpy as np
import numpy.typing as npt

from vassi.containers.dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
)
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.scoping import grouping_scope

type Stage = Literal["raw", "smoothed", "thresholded"]
"""One of the three names of a postprocessing stage.

``raw`` stands for the predictions before any postprocessing, ``smoothed`` for
those after the smoothing of the probabilities, and ``thresholded`` for those
after the threshold of each category. The result of a postprocessing function that
does not accept ``on_stage`` is ``thresholded`` too. The predictions of all three
stages are discretized. All runs use the same names, and their scores can be
compared by stage.
"""

type Level = Literal["timestamp", "annotation", "prediction"]
"""One of the three levels of F1, each computed by one ``f1_score_*`` method."""

STAGES: Final[tuple[Stage, ...]] = get_args(Stage.__value__)
"""The names of the three stages, in the order of the postprocessing."""

RESULT_STAGE: Final[Stage] = "thresholded"
"""The stage of a result if the postprocessing function does not report stages."""

LEVELS: Final[tuple[Level, ...]] = get_args(Level.__value__)
"""The names of the three levels."""


@final
@dataclass(frozen=True, slots=True)
class Scores:
    """F1 scores of one set of actors, at one stage and one level.

    With several :term:`targets <Target>`, the two macro scores are computed for
    each target, and the attributes contain their means over the targets.

    Attributes:
        macro_all: Unweighted mean of the F1 of all categories in the
            prediction configuration.
        macro_foreground: Unweighted mean of the F1 of the foreground
            categories, which are all except the background. It is ``nan`` if
            the configuration, or that of one of the targets, has none.
        per_category: F1 of each category by name, in the order of the
            prediction configuration. With several targets, the name of a
            category follows that of its target, as in ``contact/apart``.
            Empty if scores per category were not requested.
    """

    macro_all: float
    macro_foreground: float
    per_category: Mapping[str, float] = field(default_factory=dict)


@final
@dataclass(frozen=True, slots=True)
class LevelMetrics:
    """Scores at one level, for the whole dataset and optionally for each fold.

    Attributes:
        overall: Scores of all actors in the dataset.
        per_fold: Scores of each fold. ``per_fold[i]`` belongs to fold ``i``
            of the run. Empty if scores per fold were not requested.
    """

    overall: Scores
    per_fold: tuple[Scores, ...] = ()


type MetricsTree[S: str] = Mapping[S, Mapping[Level, LevelMetrics]]
"""Metrics of a trial, by stage name ``S`` and then by level."""

type RawMetricsTree = Mapping[str, Mapping[str, LevelMetrics]]
"""Metrics read from a journal, with the stage and level names stored there."""


def _scores_to_json(scores: Scores) -> dict[str, object]:
    return {
        "macro_all": float(scores.macro_all),
        "macro_foreground": float(scores.macro_foreground),
        "per_category": {k: float(v) for k, v in scores.per_category.items()},
    }


def metrics_to_user_attr[S: str](tree: MetricsTree[S]) -> dict[str, object]:
    """Convert the metrics of a trial to a form that Optuna can store as JSON.

    Each score is converted with :class:`float`. This includes numpy scalars,
    some of which cannot be written as JSON.

    The names of stages and levels are copied as they are. A stage with a
    name that is not in :class:`~vassi.optimization.Stage` is stored too, and
    :func:`~vassi.optimization.metrics_from_user_attr` returns it.

    Args:
        tree: The metrics to convert, by stage and then by level.

    Returns:
        The same metrics as nested dicts and lists of plain numbers, which
        :func:`json.dumps` accepts.

    Example:
        >>> from vassi.optimization import LevelMetrics, Scores, metrics_to_user_attr
        >>> tree = {"raw": {"timestamp": LevelMetrics(Scores(0.8, 0.6))}}
        >>> metrics_to_user_attr(tree)["raw"]["timestamp"]["overall"]
        {'macro_all': 0.8, 'macro_foreground': 0.6, 'per_category': {}}
    """
    return {
        stage: {
            level: {
                "overall": _scores_to_json(metrics.overall),
                "per_fold": [_scores_to_json(s) for s in metrics.per_fold],
            }
            for level, metrics in levels.items()
        }
        for stage, levels in tree.items()
    }


def _as_float(value: object, *, at: str, key: str) -> float:
    """Return one stored score as a float.

    A boolean raises an error, although :class:`bool` is a subclass of
    :class:`int`. This module writes every score with :class:`float`, and
    JSON distinguishes ``true`` from ``1``. A boolean is therefore a sign of a
    damaged journal.

    Args:
        value: The stored score.
        at: Stage and level of the score, for the error message.
        key: Name of the score, for the error message.

    Returns:
        The score as a builtin float.

    Raises:
        ValueError: If the score is not an int or a float, or is a bool.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{at}: {key!r} is not a number, got {type(value).__name__}"
        raise ValueError(msg)
    return float(value)


def _scores_from_json(raw: object, *, at: str) -> Scores:
    """Read one :class:`Scores` from a journal.

    Args:
        raw: The stored scores.
        at: Stage and level of the scores, for the error messages. They then
            say which part of a journal is damaged.

    Returns:
        The scores.

    Raises:
        ValueError: If ``raw`` is not a mapping, lacks ``macro_all`` or
            ``macro_foreground``, or contains a score that is not a number.
            Also if its ``per_category`` is not a mapping.
    """
    if not isinstance(raw, Mapping):
        msg = f"{at}: expected a scores mapping, got {type(raw).__name__}"
        raise ValueError(msg)
    for required in ("macro_all", "macro_foreground"):
        if required not in raw:
            msg = f"{at}: scores mapping omits {required!r}"
            raise ValueError(msg)
    per_category_raw = raw.get("per_category", {})
    if not isinstance(per_category_raw, Mapping):
        msg = (
            f"{at}: expected 'per_category' to be a mapping, got "
            f"{type(per_category_raw).__name__}"
        )
        raise ValueError(msg)
    return Scores(
        macro_all=_as_float(raw["macro_all"], at=at, key="macro_all"),
        macro_foreground=_as_float(
            raw["macro_foreground"], at=at, key="macro_foreground"
        ),
        per_category={
            str(k): _as_float(v, at=f"{at}, per_category", key=str(k))
            for k, v in per_category_raw.items()
        },
    )


def metrics_from_user_attr(raw: object) -> RawMetricsTree:
    """Read the metrics of a trial back from an Optuna journal.

    The names of stages and levels are returned as strings. Unknown names are
    kept, for example those from a journal of another vassi version. An entry
    with a wrong structure raises an error. It is not skipped, because the
    other entries would then look like the complete metrics. ``per_fold`` and
    ``per_category`` are empty if the journal does not have them.

    Args:
        raw: The user attribute ``"metrics"`` of the trial, or ``None`` for a
            trial that does not have it.

    Returns:
        The metrics by stage and then by level, empty for ``None``.

    Raises:
        ValueError: If ``raw`` is neither ``None`` nor a
            :class:`~collections.abc.Mapping`.
        ValueError: If the entry of a stage or a level, a set of scores, or
            a ``per_category`` is not a :class:`~collections.abc.Mapping`.
        ValueError: If a ``per_fold`` is not a
            :class:`~collections.abc.Sequence`, or is a :class:`str` or
            :class:`bytes`.
        ValueError: If the entry of a level lacks ``overall``, or a set of
            scores lacks ``macro_all`` or ``macro_foreground``.
        ValueError: If a score is not an :class:`int` or a :class:`float`,
            or is a :class:`bool`. Scores are written as floats. A ``true``
            in place of a score is a sign of a damaged journal.

    Example:
        >>> from vassi.optimization import metrics_from_user_attr
        >>> scores = {"macro_all": 0.8, "macro_foreground": 0.6}
        >>> tree = metrics_from_user_attr({"raw": {"timestamp": {"overall": scores}}})
        >>> tree["raw"]["timestamp"].overall.macro_all
        0.8
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        msg = f"expected a metrics mapping, got {type(raw).__name__}"
        raise ValueError(msg)
    tree: dict[str, dict[str, LevelMetrics]] = {}
    for stage, levels in raw.items():
        if not isinstance(levels, Mapping):
            msg = (
                f"stage {str(stage)!r}: expected a mapping of levels, got "
                f"{type(levels).__name__}"
            )
            raise ValueError(msg)
        by_level: dict[str, LevelMetrics] = {}
        for level, payload in levels.items():
            at = f"stage {str(stage)!r}, level {str(level)!r}"
            if not isinstance(payload, Mapping):
                msg = f"{at}: expected a level mapping, got {type(payload).__name__}"
                raise ValueError(msg)
            if "overall" not in payload:
                msg = f"{at}: level mapping omits 'overall'"
                raise ValueError(msg)
            folds = payload.get("per_fold", [])
            # str and bytes are sequences too, but not of folds.
            if not isinstance(folds, Sequence) or isinstance(folds, str | bytes):
                msg = (
                    f"{at}: expected 'per_fold' to be a sequence, got "
                    f"{type(folds).__name__}"
                )
                raise ValueError(msg)
            by_level[str(level)] = LevelMetrics(
                overall=_scores_from_json(payload["overall"], at=f"{at}, overall"),
                per_fold=tuple(
                    _scores_from_json(fold, at=f"{at}, fold {index}")
                    for index, fold in enumerate(folds)
                ),
            )
        tree[str(stage)] = by_level
    return tree


def _scores_rows(
    scores: Scores, *, stage: str, level: str, fold: int | None
) -> list[dict[str, object]]:
    """Return one row per score, with the two macro scores first."""
    rows: list[dict[str, object]] = [
        {
            "stage": stage,
            "fold": fold,
            "level": level,
            "target": "macro_all",
            "value": float(scores.macro_all),
        },
        {
            "stage": stage,
            "fold": fold,
            "level": level,
            "target": "macro_foreground",
            "value": float(scores.macro_foreground),
        },
    ]
    rows.extend(
        {
            "stage": stage,
            "fold": fold,
            "level": level,
            "target": category,
            "value": float(value),
        }
        for category, value in scores.per_category.items()
    )
    return rows


def metrics_to_long_rows[S: str, L: str](
    tree: Mapping[S, Mapping[L, LevelMetrics]],
) -> list[dict[str, object]]:
    """Convert the metrics of a trial to a list with one row per score.

    The rows follow the order of the stages and levels in ``tree``. Within a
    level, the scores of the whole dataset come before those of the folds.

    Args:
        tree: The metrics to convert, by stage and then by level. They can
            come from a collector or from
            :func:`~vassi.optimization.metrics_from_user_attr`.

    Returns:
        One dict per score with the keys ``stage``, ``fold``, ``level``,
        ``target`` and ``value``. ``fold`` is the index of the fold, or
        ``None`` for a score of the whole dataset. ``target`` is
        ``macro_all``, ``macro_foreground`` or a category, as named in
        ``per_category`` of :class:`~vassi.optimization.Scores`. The list is
        empty if ``tree`` is.

    Example:
        >>> from vassi.optimization import LevelMetrics, Scores, metrics_to_long_rows
        >>> tree = {"raw": {"timestamp": LevelMetrics(Scores(0.8, 0.6))}}
        >>> [(row["target"], row["value"]) for row in metrics_to_long_rows(tree)]
        [('macro_all', 0.8), ('macro_foreground', 0.6)]
    """
    rows: list[dict[str, object]] = []
    for stage, levels in tree.items():
        for level, metrics in levels.items():
            rows.extend(
                _scores_rows(metrics.overall, stage=stage, level=level, fold=None)
            )
            for index, fold_scores in enumerate(metrics.per_fold):
                rows.extend(
                    _scores_rows(fold_scores, stage=stage, level=level, fold=index)
                )
    return rows


class StageCallback(Protocol):
    """Function that receives the result of each postprocessing stage.

    A :class:`~vassi.optimization.PostprocessingFn` calls it after each stage
    and ignores the return value.
    """

    def __call__(self, stage: Stage, result: AnnotatedPredictedDataset, /) -> None:
        """Receive the result of one postprocessing stage.

        Args:
            stage: The stage that ``result`` comes from.
            result: The dataset with the discretized predictions after this
                stage.
        """
        ...


class MetricsCollector(Protocol):
    """Function that computes the metrics of a trial from the postprocessing stages.

    It returns them as a :class:`~vassi.optimization.MetricsTree`. ``k``,
    ``random_state``, ``categories`` and ``group_by`` are the arguments that the
    run split its folds with. The function has to accept all of them, but it
    needs them only for scores per fold. Leave them out if the predictions do not
    come from folds, for example when you evaluate a test set.

    In a search over several :term:`targets <Target>`, the stages are
    :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset` objects.

    Define a collector of your own at the top level of a module. Worker
    processes import it by its name, and they cannot do this for a function
    that is defined inside another function.
    """

    def __call__(
        self,
        stages: Mapping[Stage, AnnotatedPredictedDataset],
        /,
        *,
        k: int | None = None,
        random_state: int | None = None,
        categories: list[str] | Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
    ) -> MetricsTree[Stage]:
        """Compute the scores of the postprocessing stages.

        Args:
            stages: The result of each stage, in the order of the
                postprocessing.
            k: Number of folds of the run, if the predictions come from
                folds.
            random_state: Seed of the run. Together with ``k``,
                ``categories`` and ``group_by``, it gives a collector the same
                folds again.
            categories: The categories that the run required in every fold, or
                ``None`` if it required all of them.
            group_by: The grouping that the run passed to
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`,
                or ``None`` if the run assigned each actor separately. In a
                search with ``same_folds``, each block is one of the folds.

        Returns:
            The scores by stage and then by level.
        """
        ...


def check_levels(levels: Iterable[Level], *, given: str) -> None:
    """Raise an error for a name that is not in :data:`LEVELS`.

    Args:
        levels: The names to check.
        given: The argument as it was passed, for the error message.

    Raises:
        ValueError: If ``levels`` is a single string or contains a name that is
            not a level.
    """
    choices = ", ".join(repr(known) for known in LEVELS)
    if isinstance(levels, str):
        example = levels if levels in LEVELS else LEVELS[0]
        msg = (
            f"{given} is a single string; pass a tuple such as {(example,)!r}. The"
            f" levels are {choices}"
        )
        raise ValueError(msg)
    for level in levels:
        if level not in LEVELS:
            msg = f"unknown level {level!r} in {given}; the levels are {choices}"
            raise ValueError(msg)


def require_fold_seed(random_state: np.random.Generator | int | None) -> None:
    """Raise an error if the folds of a run cannot be computed again.

    Raises:
        ValueError: If ``random_state`` is ``None``.
    """
    if random_state is None:
        msg = (
            "random_state is None, but metrics per fold need a seed to compute the"
            " folds of the cross-validation again. Pass an integer as random_state,"
            " or set per_fold of the MetricsSpec to False."
        )
        raise ValueError(msg)


def ignored_categories(
    ignore: Iterable[str] | Mapping[str, Iterable[str]] | None,
) -> tuple[str, ...] | dict[str, tuple[str, ...]]:
    """Return the names passed as ``ignore`` as a tuple, or as one tuple per target.

    Unlike a generator, a tuple can be read more than once.

    Raises:
        TypeError: If the names are a single string, because each of its
            characters would be read as a name.
    """
    if isinstance(ignore, Mapping):
        return {
            target: _names(names, given=f"ignore of the target {target!r}")
            for target, names in ignore.items()
        }
    return () if ignore is None else _names(ignore, given="ignore")


def _names(names: Iterable[str], *, given: str) -> tuple[str, ...]:
    if isinstance(names, str):
        msg = (
            f"{given}: expected an iterable of names, got the single string "
            f"{names!r}; pass a list of names"
        )
        raise TypeError(msg)
    return tuple(names)


def required_categories(
    categories: Iterable[str] | Mapping[str, Iterable[str]] | None,
) -> list[str] | dict[str, list[str]] | None:
    """Return the names passed as ``categories`` as a list, or as one per target.

    Raises:
        TypeError: If the names are a single string.
    """
    if categories is None:
        return None
    if isinstance(categories, Mapping):
        return {
            target: _ordered_names(names, given=f"categories of the target {target!r}")
            for target, names in categories.items()
        }
    return _ordered_names(categories, given="categories")


def _ordered_names(names: Iterable[str], *, given: str) -> list[str]:
    checked = _names(names, given=given)
    # The folds depend on the order of the names. The order of a set differs
    # between processes.
    return sorted(checked) if isinstance(names, Set) else list(checked)


def fold_actors(
    dataset: AnnotatedDataset | MultiTargetDataset,
    k: int,
    *,
    categories: Iterable[str] | Mapping[str, Iterable[str]] | None,
    group_by: grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
    | None,
    random_state: int | None,
) -> list[set[tuple[int | str, int | str]]]:
    """Return the test actors of each fold, for one target or for several."""
    # The method takes the same arguments for one target and for several.
    k_fold = cast(
        "Callable[..., Sequence[tuple[Dataset, Dataset | MultiTargetDataset]]]",
        dataset.k_fold,
    )
    folds = k_fold(
        k, categories=categories, group_by=group_by, random_state=random_state
    )
    return [test.actors for _, test in folds]


def scored_targets(
    result: AnnotatedPredictedDataset | PredictedMultiTargetDataset,
    ignore: Iterable[str] | Mapping[str, Iterable[str]] | None,
) -> dict[str | None, tuple[AnnotatedPredictedDataset, Iterable[str] | None]]:
    """Return the dataset of each target, and the categories to ignore in it.

    A dataset with one target has the key ``None``.

    Raises:
        TypeError: If ``ignore`` contains names for several targets, or is a
            mapping by target for one.
        ValueError: If ``ignore`` names a target that ``result`` does not have.
    """
    if isinstance(result, PredictedMultiTargetDataset):
        ignored: dict[str, Iterable[str]] = dict.fromkeys(result.category_configs, ())
        if isinstance(ignore, Mapping):
            ignored |= ignore
        elif ignore:
            msg = (
                "ignore contains names of categories, but the predictions have several"
                " targets; pass a mapping from a target to a list of its categories"
            )
            raise TypeError(msg)
        # `target` raises an error for a key of `ignore` that is not a target.
        return {name: (result.target(name), names) for name, names in ignored.items()}
    if ignore and isinstance(ignore, Mapping):
        msg = (
            "ignore is a mapping by target, but the predictions have one target;"
            " pass a list of names"
        )
        raise TypeError(msg)
    return {None: (result, ignore)}


def f1_scores_at(
    result: AnnotatedPredictedDataset, level: Level, *, ignore: Iterable[str] | None
) -> npt.NDArray[np.float64]:
    """F1 per category at one level, in the order of the prediction configuration."""
    accessors = {
        "timestamp": result.f1_score_timestamps,
        "annotation": result.f1_score_annotations,
        "prediction": result.f1_score_predictions,
    }
    return accessors[level](ignore=ignore)


def foreground_indices(result: AnnotatedPredictedDataset) -> npt.NDArray[np.intp]:
    """Return the positions of the foreground categories in an ``f1_score_*`` array.

    The F1 methods follow the order of ``prediction_category_config``, which
    lists only the categories sampled for training. ``category_config`` also
    lists the others, and its positions can select the wrong column or lie
    outside the array.
    """
    config = result.prediction_category_config
    cats = list(config.categories)
    fg = list(config.foreground)
    return np.array([cats.index(c) for c in fg], dtype=np.intp)


def _score_level(
    result: AnnotatedPredictedDataset | PredictedMultiTargetDataset,
    level: Level,
    *,
    per_category: bool,
    ignore: Iterable[str] | Mapping[str, Iterable[str]] | None,
) -> Scores:
    """Return the scores at one level. Macro scores are means over the targets."""
    of_targets = {
        target: _score_target(dataset, level, ignore=names)
        for target, (dataset, names) in scored_targets(result, ignore).items()
    }
    return Scores(
        macro_all=float(np.mean([s.macro_all for s in of_targets.values()])),
        macro_foreground=float(
            np.mean([s.macro_foreground for s in of_targets.values()])
        ),
        per_category=_scores_by_name(of_targets) if per_category else {},
    )


def _scores_by_name(of_targets: Mapping[str | None, Scores]) -> dict[str, float]:
    """Return the F1 of the categories of all targets.

    With several targets, the name of a category starts with that of its target.

    Raises:
        ValueError: If two categories would have the same name, as for ``b/c`` of
            the target ``a`` and ``c`` of the target ``a/b``.
    """
    by_name: dict[str, float] = {}
    origins: dict[str, str] = {}
    for target, scores in of_targets.items():
        for category, score in scores.per_category.items():
            name = category if target is None else f"{target}/{category}"
            origin = f"{category!r} of the target {target!r}"
            if name in origins:
                msg = (
                    f"{origins[name]} and {origin} would both be recorded as {name!r};"
                    " rename one of them, or set per_category to False"
                )
                raise ValueError(msg)
            by_name[name] = score
            origins[name] = origin
    return by_name


def _score_target(
    result: AnnotatedPredictedDataset, level: Level, *, ignore: Iterable[str] | None
) -> Scores:
    """Return the macro scores and the F1 per category of one target at one level.

    The names come from ``prediction_category_config``, whose order the
    ``f1_score_*`` methods follow. The annotations can have other categories
    or another order.
    """
    values = f1_scores_at(result, level, ignore=ignore)
    config = result.prediction_category_config
    foreground_values = values[foreground_indices(result)]
    return Scores(
        macro_all=float(np.mean(values)),
        macro_foreground=(
            float(foreground_values.mean()) if foreground_values.size else float("nan")
        ),
        per_category=dict(zip(config.categories, values.tolist(), strict=True)),
    )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class MetricsSpec:
    """Collector of F1 scores, in the detail that you choose.

    With the defaults, it records the two macro scores of the last
    postprocessing stage at all three levels. It computes F1 even if the study
    optimizes another ``scoring_function``. To record a score of your own, write
    a :class:`~vassi.optimization.MetricsCollector`. Instances can be pickled,
    which a search in several processes requires.

    It evaluates predictions for one :term:`target <Target>` or for several.
    :class:`~vassi.optimization.Scores` describes the scores of several targets.

    Attributes:
        stages: When ``True``, evaluate all stages that the postprocessing
            function reports. When ``False``, evaluate only the last one, whose
            predictions the ``scoring_function`` receives as well.
        per_fold: When ``True``, evaluate each fold as well as the whole dataset.
            The folds are computed again from ``k``, ``random_state``,
            ``categories`` and ``group_by``.
        per_category: When ``True``, record the F1 of each category in addition
            to the two macro scores.
        levels: The levels to evaluate. Defaults to all three.
        ignore: Names of annotated categories to leave out of every score, or a
            mapping from a target to such names, as in
            :func:`~vassi.optimization.make_scorer`. An ignored category that
            the classifier also predicts still counts in the macro scores,
            usually with a score of 0. Set ``per_category`` to read the scores
            of the other categories. For the same scores as in the search, pass
            the same names to the scoring function. The ignored names are not
            recorded with the scores. Defaults to ``None``, which counts every
            annotation.

    Raises:
        ValueError: If ``levels`` is a single string, or contains a name that is
            not a :class:`~vassi.optimization.Level`.
        TypeError: If ``ignore``, or its value for a target, is a single string.
            Pass a list of names.

    Example:
        >>> from sklearn.dummy import DummyClassifier
        >>> from vassi.containers.sampling import Sampler
        >>> from vassi.doc_fixtures.containers import (
        ...     annotated_dataset_two_cages,
        ...     keypoint_kernel_extractor,
        ... )
        >>> from vassi.optimization import MetricsSpec
        >>> annotated = annotated_dataset_two_cages()
        >>> extractor = keypoint_kernel_extractor()
        >>> def sampling_fn(dataset, extractor, *, random_state=None):
        ...     sampler = Sampler(dataset, random_state=random_state)
        ...     (features, labels, config), _ = sampler.sample_by_categories(
        ...         {"approach": 4, "background": 4}, extractor, background="background"
        ...     )
        ...     return features, labels, config
        >>> # Use more folds and larger samples for real data.
        >>> predicted = annotated.k_fold_predict(
        ...     2, DummyClassifier(strategy="uniform"), extractor, sampling_fn,
        ...     random_state=0,
        ... ).discretize()
        >>> tree = MetricsSpec(per_fold=True)({"raw": predicted}, k=2, random_state=0)
        >>> len(tree["raw"]["timestamp"].per_fold)
        2
    """

    stages: bool = False
    per_fold: bool = False
    per_category: bool = False
    levels: tuple[Level, ...] = LEVELS
    ignore: Iterable[str] | Mapping[str, Iterable[str]] | None = None

    def __post_init__(self) -> None:
        check_levels(self.levels, given=f"levels={self.levels!r}")
        object.__setattr__(self, "ignore", ignored_categories(self.ignore))

    @classmethod
    def full(cls) -> Self:
        """Build a collector that records all scores.

        Returns:
            An instance that evaluates every stage, fold and category at all
            three levels.

        Example:
            >>> from vassi.optimization import MetricsSpec
            >>> spec = MetricsSpec.full()
            >>> spec.stages, spec.per_fold, spec.per_category
            (True, True, True)
        """
        return cls(stages=True, per_fold=True, per_category=True)

    def __call__[S: str](
        self,
        stages: Mapping[S, AnnotatedPredictedDataset | PredictedMultiTargetDataset],
        /,
        *,
        k: int | None = None,
        random_state: int | None = None,
        categories: list[str] | Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
    ) -> MetricsTree[S]:
        """Compute the scores that this instance is set to record.

        A search names the stages as in :class:`~vassi.optimization.Stage`. You
        can also call the collector yourself, for example to compare several
        settings. Build it with ``stages=True`` and pass a mapping with one
        dataset per setting. The keys can be any strings, and the result has
        the same keys.

        The datasets are evaluated as they are. Predictions of one actor can
        overlap between its dyads, and these overlaps are not removed. To
        remove them before the evaluation, call
        :meth:`~vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions`
        on the dataset.

        Args:
            stages: The discretized predictions of each stage, in the order of
                the postprocessing. Only the last one is evaluated if the
                ``stages`` flag of this instance is ``False``.
            k: Number of folds of the run. Required when ``per_fold`` is set,
                ignored otherwise.
            random_state: Seed of the run. Required when ``per_fold`` is set,
                ignored otherwise.
            categories: The ``categories`` of the run, as in
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold`. Other
                categories than in the run can give other folds. Defaults to
                ``None``, for a run that required every category in every fold.
            group_by: The grouping of the run, as in
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold`. It
                determines which actors are in a fold together. Another
                grouping than in the run gives other folds. Defaults to
                ``None``, for a run that assigned each actor separately.

        Returns:
            The scores by stage and then by level. Empty when ``stages`` is
            empty.

        Raises:
            ValueError: If ``per_fold`` is set and ``random_state`` is
                ``None``.
            ValueError: If ``per_fold`` is set and ``k`` is ``None``.
            ValueError: If ``per_fold`` is set and ``k`` is outside
                ``[2, number of actors]``.
            ValueError: If ``per_fold`` is set and ``group_by`` does not
                cover the actors of the dataset in at least ``k`` whole
                blocks, as in
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold`.
            ValueError: If the predictions of a stage are not discretized.
            ValueError: If ``per_category`` is set and the scores of two categories
                would have the same name. This can only happen if the name of a
                target contains a slash.
            ValueError: If ``ignore`` names a target that an evaluated stage does
                not have, or a category that its annotation configuration does
                not list.
            TypeError: If ``ignore`` contains names for predictions with several
                targets, or is a mapping by target for predictions with one.

        Warning:
            To evaluate the folds of a cross-prediction of several targets, pass
            the dataset with all of them. The folds of a single one, from
            :meth:`~vassi.containers.multi_target.MultiTargetDataset.target`,
            can differ from those of the run.
        """
        if not stages:
            return {}
        last_stage = list(stages)[-1]
        selected: Mapping[
            S, AnnotatedPredictedDataset | PredictedMultiTargetDataset
        ] = stages if self.stages else {last_stage: stages[last_stage]}

        fold_actor_sets: list[list[tuple[int | str, int | str]]] = []
        if self.per_fold:
            require_fold_seed(random_state)
            if k is None:
                msg = "per-fold metrics need k, the number of folds."
                raise ValueError(msg)
            reference = next(iter(selected.values()))
            fold_actor_sets = [
                sorted(actors, key=repr)
                for actors in fold_actors(
                    reference,
                    k,
                    categories=categories,
                    group_by=group_by,
                    random_state=random_state,
                )
            ]

        tree: dict[S, dict[Level, LevelMetrics]] = {}
        for stage, result in selected.items():
            fold_results = [result.with_selection(actors) for actors in fold_actor_sets]
            tree[stage] = {
                level: LevelMetrics(
                    overall=_score_level(
                        result,
                        level,
                        per_category=self.per_category,
                        ignore=self.ignore,
                    ),
                    per_fold=tuple(
                        _score_level(
                            fold,
                            level,
                            per_category=self.per_category,
                            ignore=self.ignore,
                        )
                        for fold in fold_results
                    ),
                )
                for level in self.levels
            }
        return tree
