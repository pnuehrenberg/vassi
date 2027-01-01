"""Scoring functions for a search, based on macro F1.

A search maximizes the value that its scoring function returns for a trial. The
functions of this module return a macro F1, the unweighted mean of the F1
scores of the categories.

F1 can be computed at three levels (:class:`~vassi.optimization.Level`). At the
timestamp level, every labeled timestamp counts. At the annotation level, every
annotated interval counts once. At the prediction level, every predicted
interval that overlaps a labeled timestamp counts once.

- :data:`~vassi.optimization.macro_f1_timestamp`,
  :data:`~vassi.optimization.macro_f1_annotations` and
  :data:`~vassi.optimization.macro_f1_predictions` use one level each.
- :data:`~vassi.optimization.macro_f1_all_levels` is the mean of the three.
- Each of these four functions has a variant for the foreground categories,
  such as :data:`~vassi.optimization.macro_f1_foreground_timestamp`. Its mean
  does not contain the F1 of the background.

For predictions with several :term:`targets <Target>`, all of these functions
evaluate each target separately and return the mean over the targets. Every target
has the same weight, whatever the number of its categories.

:func:`~vassi.optimization.make_scorer` builds such a function under a name of
your choice.

Every scoring function has a fixed ``__name__``.
:func:`~vassi.optimization.run_optuna_hyperparameter_search` records it in the
study. If the study is resumed with a scoring function of another name, the
search raises an error.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol, final

import numpy as np

from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.optimization.metrics import (
    LEVELS,
    Level,
    check_levels,
    f1_scores_at,
    foreground_indices,
    ignored_categories,
    scored_targets,
)


class ScoringFn(Protocol):
    """Function that evaluates the predictions of a trial.

    A search maximizes this score. A study records the module and the
    ``__name__`` of its scoring function, and the search raises an error if the
    study is resumed with another one. The function therefore needs a
    ``__name__`` that is not empty and stays the same. Every function defined
    with ``def`` has one. A lambda raises an error. For a scoring function with
    settings, use :func:`~vassi.optimization.make_scorer`.

    In a search over several :term:`targets <Target>`, the function receives a
    :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`. Its F1
    methods return one array per target.
    """

    @property
    def __name__(self) -> str: ...

    def __call__(self, result: AnnotatedPredictedDataset, /) -> float:
        """Evaluate the predictions of one trial.

        Args:
            result: The dataset with the predictions of the trial, already
                discretized.

        Returns:
            The value for the search. Larger values are better.

        Raises:
            ValueError: If the predictions in ``result`` are still
                probabilities. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> from vassi.optimization import macro_f1_timestamp
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> round(macro_f1_timestamp(result), 3)
            0.556
        """
        ...


def beats(score: float, other: float) -> bool:
    """Return whether a score is higher than another one.

    A number is higher than NaN. Two equal scores do not beat each other, and
    neither do two NaN. To find the best of several scores, replace the best one
    so far if the next one beats it. The first of equal ones then stays.
    """
    if math.isnan(other):
        return not math.isnan(score)
    return score > other


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _NamedScorer:
    """Macro F1 as a function with a name.

    The field is called ``__name__`` because
    :class:`~vassi.optimization.ScoringFn` requires this attribute. Instances of
    a dataclass can be pickled and sent to worker processes. This is not possible
    for a function that is defined inside another function.
    """

    __name__: str
    on: Level | None
    foreground_only: bool
    ignore: tuple[str, ...] | Mapping[str, tuple[str, ...]]

    def __call__(
        self, result: AnnotatedPredictedDataset | PredictedMultiTargetDataset, /
    ) -> float:
        targets = scored_targets(result, self.ignore).values()
        return float(
            np.mean([self._score(dataset, names) for dataset, names in targets])
        )

    def _score(
        self, result: AnnotatedPredictedDataset, ignore: Iterable[str] | None
    ) -> float:
        levels = LEVELS if self.on is None else (self.on,)
        scores_per_level = [
            f1_scores_at(result, level, ignore=ignore) for level in levels
        ]

        if self.foreground_only:
            # The positions refer to the scores of one level. Select the
            # foreground in each level before the levels are concatenated.
            fg_idx = foreground_indices(result)
            if fg_idx.size == 0:
                return float("nan")
            scores_per_level = [s[fg_idx] for s in scores_per_level]

        return float(np.concatenate(scores_per_level).mean())


def make_scorer(
    *,
    name: str,
    on: Level | None,
    foreground_only: bool,
    ignore: Iterable[str] | Mapping[str, Iterable[str]] | None = None,
) -> Callable[[AnnotatedPredictedDataset | PredictedMultiTargetDataset], float]:
    """Build a macro F1 scoring function with a name of your choice.

    Args:
        name: The ``__name__`` of the scoring function. A study records it, and
            cannot be resumed under another one. Keep it the same in all runs
            of a study.
        on: The level to evaluate, one of :class:`~vassi.optimization.Level`, or
            ``None`` for the mean of all three.
        foreground_only: When ``True``, the mean contains only the F1 scores of
            the foreground categories, which are all except the background.
        ignore: Names of annotated categories to leave out of the score, as
            listed in
            :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
            For several targets, pass a mapping from the name of a target to
            such names. All categories count for a target that is left out. An
            ignored category that the classifier also predicts still counts
            in the mean, usually with a score of 0. For the mean of the other
            categories only, write a :class:`~vassi.optimization.ScoringFn` that
            passes both ``categories`` and ``ignore`` to the F1 methods. When
            predictions are evaluated, a name that is not listed raises a
            :exc:`ValueError`. A list for several targets or a mapping for one
            raises a :exc:`TypeError`. Defaults to ``None``, which counts every
            annotation.

    Returns:
        A :class:`~vassi.optimization.ScoringFn` with these settings. It takes
        predictions for one target or for several, and returns the mean over the
        targets.

    Raises:
        ValueError: If ``on`` is neither ``None`` nor a
            :class:`~vassi.optimization.Level`.
        TypeError: If ``ignore``, or its value for a target, is a single string.
            Pass a list of names.

    Example:
        >>> from vassi.doc_fixtures.containers import (
        ...     annotated_predicted_dataset_two_cages,
        ... )
        >>> from vassi.optimization import make_scorer
        >>> scorer = make_scorer(
        ...     name="macro_f1_approach", on="annotation", foreground_only=True
        ... )
        >>> round(scorer(annotated_predicted_dataset_two_cages().discretize()), 3)
        0.4

    Note:
        With ``foreground_only`` set, the score is ``nan`` if the prediction
        configuration of a target does not have a foreground category. A search
        records such a trial as failed.

    Warning:
        A study does not record ``on``, ``foreground_only`` or ``ignore``. It
        distinguishes the scoring functions that you build here only by their
        ``name``. If two of them have the same name and different settings, a
        study can be resumed with the wrong one without an error. The same is
        true for the name of a built-in function. A scoring function built as
        ``make_scorer(name="macro_f1_timestamp", on="annotation",
        foreground_only=True)`` is accepted in place of
        :data:`~vassi.optimization.macro_f1_timestamp`. Choose a name that is
        not built in, and a new one whenever you change a setting.
    """
    check_levels(() if on is None else (on,), given=f"on={on!r}")
    return _NamedScorer(
        __name__=name,
        on=on,
        foreground_only=foreground_only,
        ignore=ignored_categories(ignore),
    )


macro_f1_all_levels = make_scorer(
    name="macro_f1_all_levels", on=None, foreground_only=False
)
"""Mean of the macro F1 at the timestamp, annotation and prediction level."""

macro_f1_foreground_all_levels = make_scorer(
    name="macro_f1_foreground_all_levels", on=None, foreground_only=True
)
"""Mean of the macro F1 of the foreground categories at the timestamp, annotation
and prediction level."""

macro_f1_timestamp = make_scorer(
    name="macro_f1_timestamp", on="timestamp", foreground_only=False
)
"""Macro F1 at the timestamp level."""

macro_f1_foreground_timestamp = make_scorer(
    name="macro_f1_foreground_timestamp", on="timestamp", foreground_only=True
)
"""Macro F1 of the foreground categories at the timestamp level."""

macro_f1_predictions = make_scorer(
    name="macro_f1_predictions", on="prediction", foreground_only=False
)
"""Macro F1 at the prediction level."""

macro_f1_foreground_predictions = make_scorer(
    name="macro_f1_foreground_predictions", on="prediction", foreground_only=True
)
"""Macro F1 of the foreground categories at the prediction level."""

macro_f1_annotations = make_scorer(
    name="macro_f1_annotations", on="annotation", foreground_only=False
)
"""Macro F1 at the annotation level."""

macro_f1_foreground_annotations = make_scorer(
    name="macro_f1_foreground_annotations", on="annotation", foreground_only=True
)
"""Macro F1 of the foreground categories at the annotation level."""
