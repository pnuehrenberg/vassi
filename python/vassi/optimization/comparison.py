"""Compare settings after a search, and choose a postprocessing.

The highest of several scores is partly chance and therefore too high.
:func:`~vassi.optimization.compare_settings` runs new cross-validations for a few
settings and compares them seed by seed.
:func:`~vassi.optimization.choose_postprocessing` compares options for the
postprocessing on predictions that you have already.

Both choose between postprocessing options without evaluating the choice on the
actors that made it. The actors of each :term:`fold <Fold>`, one part of the
cross-validation, get the option that is best on the other folds.
"""

from __future__ import annotations

import json
import math
import operator
from collections import ChainMap
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, NamedTuple, TypedDict, cast, final

import numpy as np
import numpy.typing as npt
import polars as pl

from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.protocols import Classifier, MultiTargetClassifier
from vassi.containers.scoping import grouping_scope
from vassi.optimization._messages import noted
from vassi.optimization._paths import file_path
from vassi.optimization._records import (
    GroupingScope,
    fold_count_record,
    grouping_identity,
    scorer_identity,
    storable_options,
)
from vassi.optimization._run_files import run_file, write_result
from vassi.optimization._sendable import require_sendable
from vassi.optimization.distributed import (
    Environment,
    limited_process_pool,
    resolve_n_jobs,
    to_int_seed,
)
from vassi.optimization.experiment import (
    DatasetFactory,
    ExperimentSpec,
    ExtractorFactory,
    Predicted,
    SamplingFnFactory,
    as_dataset_factory,
)
from vassi.optimization.helpers import (
    PostprocessingFn,
    checked_postprocessing_options,
    without_postprocessing,
)
from vassi.optimization.metrics import (
    RESULT_STAGE,
    MetricsCollector,
    MetricsSpec,
    MetricsTree,
    Stage,
    fold_actors,
    metrics_to_long_rows,
    required_categories,
    scored_targets,
)
from vassi.optimization.pipeline import ParamsPipeline
from vassi.optimization.scoring import ScoringFn, beats

# == Scores of one cross-validation ==

type _Rows = list[dict[str, object]]
"""Rows of a table with at least the columns ``level``, ``target`` and ``value``."""

type _Labels = dict[str | None, tuple[npt.NDArray[np.uint8], CategoryConfig]]
"""The predicted codes of each target. A single target has the key ``None``."""


class _FoldArguments(TypedDict):
    """The arguments from which the folds of a cross-validation are made again."""

    k: int
    categories: list[str] | dict[str, list[str]] | None
    group_by: GroupingScope | None
    random_state: int


class _RunScores(NamedTuple):
    """The scores of one cross-validation.

    ``held_out`` has the scores of the labels in which each fold has the option
    chosen by the other folds. ``by_option`` has the scores of every option on all
    actors, with its number as ``option``.
    """

    held_out: _Rows
    by_option: _Rows


def _score_run(
    predicted: Predicted,
    *,
    options: Sequence[Mapping[str, object]],
    label: Callable[..., Predicted],
    score: Callable[..., float],
    collect: Callable[..., MetricsTree[Stage]] | None,
    fold_arguments: _FoldArguments,
) -> _RunScores:
    """Evaluate every option on all actors, and the choice of one on held-out actors.

    The actors of a fold get the labels of the option with the best score on the
    other folds. The labels of all folds are then evaluated together, like those of
    one option. A single option is not chosen, and its scores are those of a trial.
    """

    def rows_of(labeled: Predicted) -> _Rows:
        metrics = collect and collect({RESULT_STAGE: labeled}, **fold_arguments)
        return _score_rows(score(labeled), metrics or {})

    if len(options) == 1:
        rows = rows_of(label(predicted, **options[0]))
        return _RunScores(rows, [{"option": 0, **row} for row in rows])

    folds = fold_actors(predicted, **fold_arguments)
    by_option: _Rows = []
    labels: list[_Labels] = []
    scores_elsewhere: list[list[float]] = []
    for number, option in enumerate(options):
        with noted(f"raised for the postprocessing option {option!r}"):
            labeled = label(predicted, **option)
            by_option += [{"option": number, **row} for row in rows_of(labeled)]
            labels.append(_labels_of(labeled))
            if _configs_of(labels[-1]) != _configs_of(labels[0]):
                msg = (
                    "the postprocessing_function returned other categories or another "
                    "background than with the first of the postprocessing_options. All "
                    "options need the same categories in the same order, and the same "
                    "background."
                )
                raise ValueError(msg)
            scores_elsewhere.append(
                [
                    score(labeled.with_selection(actors, discard=True))
                    for actors in folds
                ]
            )
        # Frees its probabilities before the next option makes new ones.
        del labeled
    chosen = [labels[_best(scores)] for scores in zip(*scores_elsewhere, strict=True)]
    labels_of_actor = {
        actor: of_fold
        for actors, of_fold in zip(folds, chosen, strict=True)
        for actor in actors
    }
    return _RunScores(rows_of(_joined(predicted, labels_of_actor)), by_option)


def _score_rows(score: float, metrics: MetricsTree[Stage]) -> _Rows:
    """Return the value of the scoring function and the metrics of all actors."""
    return [
        {"level": None, "target": "score", "value": float(score)},
        *(
            {column: row[column] for column in ("level", "target", "value")}
            for row in metrics_to_long_rows(metrics)
            if row["fold"] is None
        ),
    ]


def _best(scores: Sequence[float]) -> int:
    """Return the position of the highest score, the first of equal ones."""
    best = 0
    for position, score in enumerate(scores):
        if beats(score, scores[best]):
            best = position
    return best


def _labels_of(labeled: Predicted) -> _Labels:
    """Return the labels of each target, without the probabilities.

    Raises:
        ValueError: If the predictions are not discretized.
    """
    labels: _Labels = {}
    for name, (target, _) in scored_targets(labeled, None).items():
        if target.y_pred is None:
            msg = (
                "the postprocessing_function returned probabilities. To choose between "
                "several postprocessing_options, it has to discretize them."
            )
            raise ValueError(msg)
        labels[name] = (target.y_pred, target.prediction_category_config)
    return labels


def _configs_of(labels: _Labels) -> dict[str | None, CategoryConfig]:
    return {name: config for name, (_, config) in labels.items()}


def _joined(
    predicted: Predicted, labels_of_actor: Mapping[tuple[int | str, int | str], _Labels]
) -> Predicted:
    """Return the dataset in which every actor has the predicted labels given for it."""

    def join(
        name: str | None, target: AnnotatedPredictedDataset
    ) -> AnnotatedPredictedDataset:
        parts: list[npt.NDArray[np.uint8]] = []
        for (group, key), start, stop in target.element_ranges():
            actor = key[0] if isinstance(key, tuple) else key
            codes, _ = labels_of_actor[group, actor][name]
            parts.append(codes[start:stop])
        _, config = next(iter(labels_of_actor.values()))[name]
        one_hot = np.eye(len(config.categories), dtype=np.float32)
        return target.with_predictions(
            one_hot[np.concatenate(parts)], category_config=config
        ).discretize()

    if isinstance(predicted, PredictedMultiTargetDataset):
        return predicted.map_targets(join)
    return join(None, predicted)


# == Tables over several seeds ==

_COLUMNS: Final = {
    "setting": pl.String(),
    "seed": pl.Int64(),
    "option": pl.Int64(),
    "level": pl.String(),
    "target": pl.String(),
    "value": pl.Float64(),
}


class _Task(NamedTuple):
    setting: str
    seed: int


def _tables(runs: Mapping[_Task, _RunScores]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the held-out scores of all runs, and those of their options."""
    held_out: _Rows = []
    by_option: _Rows = []
    for task, run in runs.items():
        held_out += [{**task._asdict(), **row} for row in run.held_out]
        by_option += [{**task._asdict(), **row} for row in run.by_option]
    option_scores = pl.DataFrame(by_option, schema=_COLUMNS)
    scores = pl.DataFrame(held_out, schema=_COLUMNS).drop("option")
    return scores, option_scores


def _best_on_average(option_scores: pl.DataFrame) -> int:
    """Return the number of the option with the highest mean score over the seeds."""
    means = (
        option_scores.filter(pl.col("level").is_null())
        .group_by("option", maintain_order=True)
        .agg(pl.col("value").mean())
    )
    return _best(means["value"].to_list())


def _summary(scores: pl.DataFrame, *, reference: str) -> pl.DataFrame:
    """Return the means over the seeds, and the differences from a setting.

    A difference is paired by seed. ``low`` and ``high`` are the limits of the
    95 % confidence interval of a paired t-test. They are null for one seed or if
    a score is NaN.
    """
    # The import takes longer than that of vassi.optimization.
    from scipy.stats import t

    n_seeds = scores["seed"].n_unique()
    of_reference = pl.col("value").filter(pl.col("setting") == reference).first()
    difference = pl.col("difference")
    margin = difference.std() * float(t.ppf(0.975, n_seeds - 1)) / math.sqrt(n_seeds)
    return (
        scores.with_columns(
            difference=pl.col("value") - of_reference.over("seed", "level", "target")
        )
        .group_by("setting", "level", "target", maintain_order=True)
        .agg(
            pl.col("value").mean(),
            difference=difference.mean(),
            low=(difference.mean() - margin).fill_nan(None),
            high=(difference.mean() + margin).fill_nan(None),
            seeds=pl.len().cast(pl.Int64),
        )
    )


def _checked_seed(seed: int, earlier: Container[int]) -> int:
    """Return a seed as an int.

    Raises:
        TypeError: If ``seed`` is not an integer.
        ValueError: If it is outside ``[0, 2**32)`` or in ``earlier``.
    """
    checked = to_int_seed(operator.index(seed))
    if checked in earlier:
        msg = f"got the seed {checked} twice. Its folds and draws would be the same."
        raise ValueError(msg)
    return checked


# == Choice of a postprocessing ==


@final
@dataclass(frozen=True, slots=True, eq=False)
class PostprocessingChoice:
    """The best option for a postprocessing, and what the choice gains.

    :func:`~vassi.optimization.choose_postprocessing` returns it.

    Attributes:
        option: The option with the highest mean score over the seeds, or the
            first of several with the same mean. Use it for new data.
        summary: The scores of the choice on held-out actors, as a table with
            one row per score. ``level`` and ``target`` name the score as in
            :func:`~vassi.optimization.load_metrics`. The value of the
            ``scoring_function`` is in the row with the target ``score``, and its
            level is null. ``value`` is the mean over the seeds, and ``seeds`` is
            their number. ``difference`` is ``value`` minus the mean of the first
            option. ``low`` and ``high`` are the limits of its 95 % confidence
            interval, from a paired t-test over the seeds. They are null for one
            seed or if a score is NaN. The confidence interval is for new seeds on
            these animals. New animals can differ more.
        option_scores: The scores of every option on all actors, with the columns
            ``seed``, ``option``, ``level``, ``target`` and ``value``. ``option`` is
            the position in ``postprocessing_options``. Do not report the highest
            of these scores, because it is too high.
    """

    option: Mapping[str, object]
    summary: pl.DataFrame
    option_scores: pl.DataFrame


def choose_postprocessing(
    predictions: Mapping[int, AnnotatedPredictedDataset | PredictedMultiTargetDataset]
    | Iterable[tuple[int, AnnotatedPredictedDataset | PredictedMultiTargetDataset]],
    postprocessing_function: Callable[
        ..., AnnotatedPredictedDataset | PredictedMultiTargetDataset
    ],
    postprocessing_options: Sequence[Mapping[str, object]],
    *,
    k: int,
    scoring_function: Callable[[AnnotatedPredictedDataset], float]
    | Callable[[PredictedMultiTargetDataset], float],
    params: ParamsPipeline | None = None,
    metrics_collector: MetricsCollector
    | Callable[[Mapping[Stage, PredictedMultiTargetDataset]], MetricsTree[Stage]]
    | None = MetricsSpec(  # pyright: ignore[reportCallInDefaultInitializer]
        per_category=True
    ),
    group_by: grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
    | None = None,
    categories: list[str] | Mapping[str, Iterable[str]] | None = None,
) -> PostprocessingChoice:
    """Choose the best postprocessing for the predictions of a cross-validation.

    A postprocessing makes labels from the probabilities of a classifier, for
    example with a threshold and a shortest duration. This function finds the best
    of several options for it, and estimates its improvement over the first one. It
    does not fit models. You can therefore compare many options.

    The highest of several scores is partly chance. The option that has it is
    usually not as good for other animals. The summary therefore has the scores of
    the choice on actors that did not take part in it. The :term:`actors <Actor>`,
    the individuals whose behavior is labeled, are divided into the
    :term:`folds <Fold>` of the cross-validation. The actors of a fold were
    predicted by the same model. Each fold gets the option with the highest score on
    the other folds, and the predicted labels of all folds are then evaluated together.
    The choice for a fold does not use its annotations. They were only used to train
    the models that predicted the other folds, as in every cross-validation. If
    ``low`` is above 0 in the row of the summary with the target ``score``, the
    choice is probably better than the first option for these animals.

    One cross-validation shows only one division into folds and one draw of
    training rows. Pass the predictions of several seeds to see how much the
    scores change with them.

    Args:
        predictions: The results of
            :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` or
            :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`,
            not discretized. The keys are the integers that you passed as
            ``random_state``, because the folds are made again from them. A
            generator of pairs ``(seed, predictions)`` works too. If it loads the
            predictions from files, only one of them is in memory at a time.
        postprocessing_function: Called as
            ``postprocessing_function(predictions, params=params, **option)`` for
            each option. It returns the discretized predictions. It must not use the
            annotations, because the scores would then be too high. The function
            that you pass to a search works here. ``on_stage`` is not passed.
        postprocessing_options: Keyword arguments for the
            ``postprocessing_function``, one mapping for each option. The first one
            is the reference for the differences, for example the present one.
        k: Number of folds of the cross-validation.
        scoring_function: Computes the value that decides between the options from
            the discretized predictions, as in a search. With several options, it
            cannot use the probabilities.
        params: Passed on to the ``postprocessing_function``. Defaults to
            ``None``, for a function that does not read them.
        metrics_collector: Computes the other rows of the summary. Defaults to a
            :class:`~vassi.optimization.MetricsSpec` with ``per_category`` set.
            Scores of single folds are left out. With ``None``, the summary has only
            the value of the ``scoring_function``.
        group_by: The ``group_by`` of the cross-validation. Defaults to ``None``.
        categories: The ``categories`` of the cross-validation. Defaults to
            ``None``.

    Returns:
        The best option and the tables with the scores.

    Raises:
        TypeError: If ``predictions`` is a single dataset, a seed is not an integer,
            or ``postprocessing_options`` is not a sequence of mappings.
        ValueError: If ``predictions`` is empty, contains a seed twice or has one
            outside ``[0, 2**32)``.
        ValueError: If ``postprocessing_options`` is empty, or contains ``params``
            or ``on_stage``, or if ``postprocessing_function`` is
            :func:`~vassi.optimization.without_postprocessing`, which does not use
            options.
        ValueError: If there are several options and the ``postprocessing_function``
            returns probabilities, or does not return the same categories and
            background for every option.
        ValueError: If ``k`` is below 2, or if the folds cannot be made, as in
            :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold`.

    Example:
        >>> from vassi.doc_fixtures.containers import (
        ...     annotated_predicted_dataset_two_cages,
        ... )
        >>> from vassi.optimization import choose_postprocessing, macro_f1_timestamp
        >>> def label(result, *, params, threshold):
        ...     return result.discretize({"approach": threshold})
        >>> choice = choose_postprocessing(
        ...     {0: annotated_predicted_dataset_two_cages()}, label,
        ...     [{"threshold": 0.8}, {"threshold": 0.6}, {"threshold": 0.5}],
        ...     k=2, scoring_function=macro_f1_timestamp)
        >>> choice.option, round(choice.summary["difference"][0], 3)
        ({'threshold': 0.5}, 0.09)

    Note:
        Pass the seeds, ``k``, ``group_by`` and ``categories`` of the
        cross-validation. With other folds, the models of the held-out actors have
        also predicted some of the actors that choose, and the score is slightly
        too high.

    Note:
        For several :term:`targets <Target>`, sets of categories with separate
        labels, all targets get the same option. To choose one for each, call this
        function for every target with the predictions that
        :meth:`~vassi.containers.multi_target.MultiTargetDataset.target` returns.
        The folds of a single target can differ from those of the cross-validation.
    """
    if isinstance(predictions, AnnotatedPredictedDataset | PredictedMultiTargetDataset):
        msg = (
            f"predictions is a {type(predictions).__name__}. Pass a mapping "
            "{seed: predictions} with the random_state of the cross-validation as "
            "the seed, for example {0: predictions}."
        )
        raise TypeError(msg)
    options = checked_postprocessing_options(
        postprocessing_options, postprocessing_function
    ) or [{}]
    _ = fold_count_record(k)
    required = required_categories(categories)
    seeds: list[int] = []
    runs: dict[_Task, _RunScores] = {}
    pairs = cast(
        "Iterable[tuple[int, Predicted]]",
        predictions.items() if isinstance(predictions, Mapping) else predictions,
    )
    for given_seed, predicted in pairs:
        seed = _checked_seed(given_seed, seeds)
        seeds.append(seed)
        run = _score_run(
            predicted,
            options=options,
            label=partial(postprocessing_function, params=params),
            score=scoring_function,
            collect=metrics_collector,
            fold_arguments=_FoldArguments(
                k=k, categories=required, group_by=group_by, random_state=seed
            ),
        )
        # A generator loads the next predictions while this name still exists.
        del predicted
        first = [row for row in run.by_option if row["option"] == 0]
        runs[_Task("chosen", seed)] = run
        runs[_Task("first", seed)] = _RunScores(held_out=first, by_option=[])
    if not seeds:
        msg = "predictions is empty. Pass the predictions of at least one seed."
        raise ValueError(msg)
    scores, option_scores = _tables(runs)
    summary = _summary(scores, reference="first").filter(setting="chosen")
    return PostprocessingChoice(
        option=options[_best_on_average(option_scores)],
        summary=summary.drop("setting"),
        option_scores=option_scores.drop("setting"),
    )


# == Comparison of settings ==


@final
@dataclass(frozen=True, slots=True, eq=False)
class SettingsComparison:
    """The scores of several settings, and their differences from the first one.

    :func:`~vassi.optimization.compare_settings` returns it. The tables name a
    score by ``level`` and ``target``, as
    :func:`~vassi.optimization.load_metrics` does. The value of the
    ``scoring_function`` is in the rows with the target ``score``, and their level
    is null.

    Attributes:
        options: For each setting, the postprocessing option with the highest mean
            score over the seeds, or the first of several with the same mean. Use
            it together with the setting for new data. Without
            ``postprocessing_options``, it is an empty mapping.
        summary: One row per setting and score. ``value`` is the mean over the
            seeds, and ``seeds`` is their number. ``difference`` is the mean
            difference from the first setting with the same seeds. ``low`` and
            ``high`` are the limits of its 95 % confidence interval, from a paired
            t-test over the seeds. They are null for one seed or if a score is NaN.
            The confidence interval is for new seeds on these animals. New animals
            can differ more.
        scores: The score of every setting and seed, with the columns ``setting``,
            ``seed``, ``level``, ``target`` and ``value``.
        option_scores: The scores of every option on all actors, with the further
            column ``option``, the position in ``postprocessing_options``. Do not
            report the highest of these scores, because it is too high.
    """

    options: Mapping[str, Mapping[str, object]]
    summary: pl.DataFrame
    scores: pl.DataFrame
    option_scores: pl.DataFrame


def _run_setting(
    spec: ExperimentSpec,
    dataset: AnnotatedDataset | MultiTargetDataset,
    task: _Task,
    params: ParamsPipeline,
) -> _RunScores:
    """Cross-validate a setting with one seed, and evaluate its options.

    The evaluation runs on made-up predictions first. An error in a function of the
    caller is then raised before the first model is fitted.
    """
    score = partial(
        _score_run,
        options=spec.postprocessing_options or [{}],
        label=partial(spec.postprocessing_function, params=params),
        score=spec.scoring_function,
        collect=spec.metrics_collector,
        fold_arguments=_FoldArguments(
            k=spec.k,
            categories=spec.categories,
            group_by=spec.group_by,
            random_state=task.seed,
        ),
    )
    test = noted(
        "raised in a test run with made-up probabilities, before the first fit"
    )(score)
    with noted(f"raised for the setting {task.setting!r} with the seed {task.seed}"):
        experiment = spec.experiment(params, dataset, task.seed)
        return score(
            experiment._predict(test)  # pyright: ignore[reportPrivateUsage]
        )


_dataset_of_worker: list[AnnotatedDataset | MultiTargetDataset] = []
"""The dataset in a worker process, which works for one comparison only."""


def _run_in_worker(
    spec: ExperimentSpec,
    dataset_factory: DatasetFactory,
    task: _Task,
    params: ParamsPipeline,
) -> _RunScores:
    if not _dataset_of_worker:
        _dataset_of_worker.append(dataset_factory())
    return _run_setting(spec, _dataset_of_worker[0], task, params)


def _run_tasks(
    spec: ExperimentSpec,
    dataset_factory: DatasetFactory,
    tasks: Mapping[_Task, ParamsPipeline],
    *,
    n_jobs: int,
    threads_per_worker: int | None,
    rank: int,
) -> Iterator[tuple[_Task, _RunScores]]:
    """Yield the scores of each task as soon as it is finished."""
    if not tasks:
        return
    if n_jobs == 1:
        dataset = dataset_factory()
        for task, params in tasks.items():
            yield task, _run_setting(spec, dataset, task, params)
        return
    require_sendable({**vars(spec), "dataset": dataset_factory, "settings": tasks})
    with limited_process_pool(
        n_jobs, threads_per_worker=threads_per_worker, rank=rank
    ) as pool:
        futures = {
            pool.submit(_run_in_worker, spec, dataset_factory, task, params): task
            for task, params in tasks.items()
        }
        for future in as_completed(futures):
            yield futures[future], future.result()


def _file_of_run(
    folder: Path, spec: ExperimentSpec, params: ParamsPipeline, seed: int
) -> Path:
    """Return the file for the scores of a run.

    Raises:
        TypeError: If an argument cannot be recorded.
        ValueError: If the scoring function does not have a name.
    """
    return run_file(
        folder,
        {
            "settings": params,
            "seeds": seed,
            "classifier_cls": spec.classifier_cls,
            "k": fold_count_record(spec.k).value,
            "categories": spec.categories,
            "group_by": grouping_identity(spec.group_by),
            "postprocessing_options": spec.postprocessing_options,
            "scoring_function": scorer_identity(spec.scoring_function),
            "metrics_collector": spec.metrics_collector,
        },
    )


def compare_settings(
    settings: Mapping[str, ParamsPipeline],
    dataset: AnnotatedDataset
    | MultiTargetDataset
    | Callable[[], AnnotatedDataset | MultiTargetDataset],
    extractor_factory: ExtractorFactory,
    classifier_cls: type[Classifier] | type[MultiTargetClassifier],
    *,
    seeds: Iterable[int],
    k: int,
    sampling_function_factory: SamplingFnFactory,
    scoring_function: ScoringFn | Callable[[PredictedMultiTargetDataset], float],
    postprocessing_function: PostprocessingFn
    | Callable[
        ..., AnnotatedPredictedDataset | PredictedMultiTargetDataset
    ] = without_postprocessing,
    postprocessing_options: Sequence[Mapping[str, object]] | None = None,
    n_jobs: int | None = 1,
    threads_per_worker: int | None = None,
    storage_path: Path | str | None = None,
    metrics_collector: MetricsCollector
    | Callable[[Mapping[Stage, PredictedMultiTargetDataset]], MetricsTree[Stage]]
    | None = MetricsSpec(  # pyright: ignore[reportCallInDefaultInitializer]
        per_category=True
    ),
    group_by: grouping_scope.Actor
    | grouping_scope.Recipient
    | grouping_scope.Dyad
    | grouping_scope.Group
    | None = None,
    categories: list[str] | Mapping[str, Iterable[str]] | None = None,
) -> SettingsComparison:
    """Compare settings in new cross-validations, for example after a search.

    The best trial of a search has the highest of many values. This value is partly
    chance, and it does not show whether the settings of the trial are better than
    the ones that you use now. This function runs a new cross-validation for
    each setting and seed. All settings have the same :term:`folds <Fold>` for the
    same seed, and their scores are compared seed by seed.

    The first setting is the reference, for example the one that you use now. Take
    the others from the best trials of the study. If ``SearchParams`` is your
    parameter class, ``SearchParams.from_best_trials(study, 3)`` returns the
    parameters of the three best trials by name. Compare several trials, because
    the best one of the search is often not the best one with new seeds. Pass the
    functions and the other arguments as in the search.

    Look at ``low`` in the row of a setting with the target ``score``. If it is
    above 0, the setting is probably better than the first one for these animals.
    Each confidence interval is for one setting alone. If you compare five settings
    that are all as good as the first one, at least one of them has a ``low`` above
    0 in about one of ten comparisons. A higher score can hide a loss for one
    category or at one level. Compare these rows of the summary too. To find out how
    well the final model works, predict animals that were not in the search or the
    comparison.

    With ``postprocessing_options``, the actors of each fold get the option with
    the highest score on the other folds, and the predicted labels of all folds are
    then evaluated together. The choice of an option then does not make the scores too
    high. To compare more options without new models, use
    :func:`~vassi.optimization.choose_postprocessing`.

    Several worker processes and MPI ranks can share the cross-validations, as in
    :func:`~vassi.optimization.run_optuna_hyperparameter_search`, which describes
    how to write a script for them. Every rank returns the same result. If one of
    your functions raises an exception in a cross-validation, the call raises it
    with a note that names the setting and the seed. To find such errors early, the
    postprocessing and the evaluation run once with random probabilities before the
    first model of each cross-validation is fitted.

    ``storage_path`` is a folder for the scores, with one file for each finished
    cross-validation. Without it, all scores are lost if the script stops early, for
    example at the time limit of a cluster. With it, the same call runs only the
    missing cross-validations. You can also add seeds or settings later. The scores
    are computed again if you change ``k``, ``classifier_cls``,
    ``scoring_function``, ``postprocessing_options``, ``metrics_collector``,
    ``group_by`` or ``categories``. The call does not notice other changes and
    returns the stored scores. Use a new folder if you change the data, the
    ``extractor_factory``, the ``sampling_function_factory``, the
    ``postprocessing_function``, or the code of a function or class that keeps its
    name.

    Args:
        settings: The parameters of each setting, by a name of your choice. The
            first one is the reference. Settings whose parameters are equal with
            ``==`` share their cross-validations.
        dataset: The annotated dataset, with one target or with several, or a
            function that returns it. With ``n_jobs`` above 1, it has to be a
            function, as in the search.
        extractor_factory: Returns the :term:`extractor <Extractor>`, the object
            that computes the features, for the parameters of a setting.
        classifier_cls: Class of the classifier. Each cross-validation creates one
            instance with the ``params_classifier`` of the setting.
        seeds: The seeds of the cross-validations, for example
            ``range(100, 110)``. A seed decides the folds, the training rows and the
            random numbers of the classifiers. More seeds make the confidence
            interval narrower. Do not use the ``random_state`` of a search with
            ``same_folds``, because the settings were chosen for their scores on
            these folds.
        k: Number of folds, as in the search.
        sampling_function_factory: Returns the
            :term:`sampling function <Sampling function>`, which draws the
            training rows of each fold, for the parameters of a setting.
        scoring_function: Computes the value of the rows with the target
            ``score``, which also decides between the options. With several options,
            it cannot use the probabilities, because they are 0 or 1 in the held-out
            predictions.
        postprocessing_function: Called as
            ``postprocessing_function(predictions, params=params, **option)``. The
            function that you pass to a search works here. ``on_stage`` is not
            passed. If there are several options, the function must not use the
            annotations. Defaults to
            :func:`~vassi.optimization.without_postprocessing`.
        postprocessing_options: Keyword arguments for the
            ``postprocessing_function``, one mapping for each option, as in the
            search. Defaults to ``None``, which calls the function without further
            arguments.
        n_jobs: Number of worker processes per rank, as in the search. Defaults to
            1, which runs all cross-validations in this process.
        threads_per_worker: Number of threads for each worker. Defaults to
            ``None``, which divides the CPUs of the rank by the number of its
            workers.
        storage_path: Path of the folder for the scores. It is created if it does
            not exist, but its parent folder has to exist. All ranks must be able to
            open it. Defaults to ``None``, which does not write files.
        metrics_collector: Computes the other rows of the tables from the final
            labels, which it gets as the stage ``thresholded``. Defaults to a
            :class:`~vassi.optimization.MetricsSpec` with ``per_category`` set.
            Scores of single folds are left out. With ``None``, the tables have only
            the value of the ``scoring_function``.
        group_by: Blocks of actors that the folds keep together, as in the search.
            Defaults to ``None``, which assigns each actor separately.
        categories: The :term:`categories <Category>` that every fold must have, as
            in the search. Defaults to ``None``, which requires every category.

    Returns:
        The best option of each setting and the tables with the scores.

    Raises:
        ValueError: If ``settings`` or ``seeds`` is empty, or a seed occurs twice or
            is outside ``[0, 2**32)``.
        ValueError: If ``postprocessing_options`` has one of the errors that
            :class:`~vassi.optimization.KFoldExperiment` describes.
        ValueError: If there are several options and the ``postprocessing_function``
            returns probabilities, or does not return the same categories and
            background for every option.
        ValueError: If ``k`` is below 2, or if the actors cannot be divided into
            ``k`` folds, as in
            :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`.
        ValueError: If ``n_jobs`` is 0 or below ``-1``, or more than 61 on Windows, or
            if ``threads_per_worker`` is below 1 and worker processes are started.
        TypeError: If a name in ``settings`` is not a string.
        TypeError: If ``n_jobs`` is above 1 and ``dataset`` is not a function.
        TypeError: If worker processes are started and an argument cannot be sent
            to them. The message names it.
        TypeError: If ``postprocessing_options`` is not a sequence of mappings, or a
            value in it is not a number, a string, ``True``, ``False``, ``None``, or
            a list or dict of these.
        TypeError: If ``group_by`` is not one of the
            :mod:`~vassi.containers.scoping.grouping_scope` classes.
        TypeError: If ``storage_path`` is given and a setting or the
            ``metrics_collector`` cannot be recorded. Use a dataclass or a function
            defined with ``def`` for a collector.
        ValueError: If ``storage_path`` is given and the ``scoring_function`` does
            not have a name, as for a lambda.
        FileNotFoundError: If ``storage_path`` is an empty string, or its parent
            folder does not exist.
        FileExistsError: If ``storage_path`` is a file.
        ImportError: If mpi4py is installed but cannot load its MPI library, as for
            :class:`~vassi.optimization.Environment`.

    Example:
        >>> from dataclasses import replace
        >>> from sklearn.dummy import DummyClassifier
        >>> import vassi.doc_fixtures.optimization as fixtures
        >>> import vassi.optimization as opt
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> present = fixtures.params_pipeline_one_trial()
        >>> default = replace(present, params_classifier=None)
        >>> sampling = fixtures.sampling_function_by_categories()
        >>> comparison = opt.compare_settings(  # use more seeds and folds for real data
        ...     {"present": present, "default": default},
        ...     annotated_dataset_two_cages, fixtures.extractor_factory_keypoints(),
        ...     DummyClassifier, seeds=range(3), k=2,
        ...     sampling_function_factory=opt.as_factory(sampling),
        ...     scoring_function=opt.macro_f1_timestamp)
        >>> comparison.summary.filter(target="score")["difference"].round(2).to_list()
        [0.0, -0.17]
    """
    if not settings:
        msg = "settings is empty. Pass the parameters of at least one setting."
        raise ValueError(msg)
    n_jobs_resolved = resolve_n_jobs(n_jobs)
    dataset_factory = as_dataset_factory(dataset, n_jobs=n_jobs_resolved)
    for name in settings:
        if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            msg = f"the names in settings have to be strings, got {name!r}."
            raise TypeError(msg)
    checked_seeds: list[int] = []
    for seed in seeds:
        checked_seeds.append(_checked_seed(seed, checked_seeds))
    if not checked_seeds:
        msg = "seeds is empty. Pass at least one seed, for example seeds=range(10)."
        raise ValueError(msg)
    spec = ExperimentSpec(
        extractor_factory=extractor_factory,
        classifier_cls=classifier_cls,
        sampling_function_factory=sampling_function_factory,
        postprocessing_function=postprocessing_function,
        postprocessing_options=storable_options(
            checked_postprocessing_options(
                postprocessing_options, postprocessing_function
            )
        ),
        scoring_function=scoring_function,
        metrics_collector=metrics_collector,
        k=k,
        categories=required_categories(categories),
        group_by=group_by,
    )
    _ = fold_count_record(k)
    _ = grouping_identity(group_by)
    # Settings with equal parameters share their runs.
    first_equal = {
        name: next(other for other in settings if settings[other] == params)
        for name, params in settings.items()
    }
    tasks = [
        _Task(name, seed)
        for seed in checked_seeds
        for name in dict.fromkeys(first_equal.values())
    ]
    files: dict[_Task, Path] = {}
    if storage_path is not None:
        folder = file_path("storage_path", storage_path)
        files = {
            task: _file_of_run(folder, spec, settings[task.setting], task.seed)
            for task in tasks
        }
        folder.mkdir(exist_ok=True)
    env = Environment()
    # All ranks have to agree on the missing runs.
    stored = env.bcast(
        {
            task: _RunScores(**json.loads(file.read_text(encoding="utf-8")))
            for task, file in files.items()
            if file.exists()
        }
    )
    missing = [task for task in tasks if task not in stored]
    of_rank: dict[_Task, _RunScores] = {}
    for task, run in _run_tasks(
        spec,
        dataset_factory,
        {task: settings[task.setting] for task in missing[env.rank :: env.size]},
        n_jobs=n_jobs_resolved,
        threads_per_worker=threads_per_worker,
        rank=env.rank,
    ):
        of_rank[task] = run
        if task in files:
            write_result(files[task], run._asdict())
    runs = ChainMap(stored, *env.allgather(of_rank))
    scores, option_scores = _tables(
        {
            _Task(name, seed): runs[_Task(equal, seed)]
            for name, equal in first_equal.items()
            for seed in checked_seeds
        }
    )
    options = spec.postprocessing_options or [{}]
    return SettingsComparison(
        options={
            name: options[_best_on_average(option_scores.filter(setting=name))]
            for name in settings
        },
        summary=_summary(scores, reference=next(iter(settings))),
        scores=scores,
        option_scores=option_scores,
    )
