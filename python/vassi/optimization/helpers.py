"""Functions for the sampling and the postprocessing of a trial.

A training :term:`sample <Sample>` is one timestamp of one individual or dyad.
The number of training samples per category can be part of a search.
:func:`~vassi.optimization.category_sampling_fractions` lets the search choose
a fraction of the samples of each category.
:func:`~vassi.optimization.category_sampling_counts` converts these fractions
to numbers of samples and can limit them, for datasets in which some categories
are much more frequent than others.

The postprocessing converts the probabilities of the classifier into
predictions. :func:`~vassi.optimization.default_category_postprocessing`
smooths the probabilities of each category and applies its threshold, with the
parameters of the trial. :func:`~vassi.optimization.without_postprocessing` only
discretizes the probabilities. Start with one of these two and pass it as
``postprocessing_function`` to :class:`~vassi.optimization.KFoldExperiment`. You
can use the same function for all trials, because neither of them stores
anything between calls.

If you write a postprocessing function of your own, give it the interface
:class:`~vassi.optimization.PostprocessingFn`.
:func:`~vassi.optimization.make_category_smoother` builds the function that
smooths one category.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from inspect import signature
from typing import Protocol

import numpy as np
import numpy.typing as npt

from vassi.containers.dataset import AnnotatedPredictedDataset
from vassi.containers.multi_target import PredictedMultiTargetDataset
from vassi.optimization._mappings import checked_mappings
from vassi.optimization.metrics import Stage, StageCallback
from vassi.optimization.params import ParameterSpace
from vassi.optimization.pipeline import (
    PARAM_DEFAULTS,
    ParamsCategoryOutput,
    ParamsCategorySampling,
    ParamsPipeline,
)
from vassi.postural_features.window import sliding_metric


def category_sampling_fractions(
    space: ParameterSpace,
    categories: Iterable[str],
    *,
    max_fraction: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Let a search choose the sampling fraction of each category.

    Each fraction is a parameter of the trial. Its name starts with
    ``sampling-{category}`` and is therefore different from the names of other
    parameters of the category, such as those in ``params_category_output``. The
    bounds are those of ``sampling.fraction`` in
    :data:`~vassi.optimization.PARAM_DEFAULTS`.

    You can pass the result to
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories`, which
    reads a :class:`float` as a fraction of the available samples of the
    category. If some categories are much more frequent than others, set
    ``PARAM_DEFAULTS.sampling.max_count`` and convert the result with
    :func:`~vassi.optimization.category_sampling_counts` first. This limits the
    number of samples per category.

    Args:
        space: The parameter space of the trial. Each category gets a subspace
            in it.
        categories: Names of the categories that need a fraction.
        max_fraction: Upper bound of the fraction by category. Defaults to
            ``None``, which uses the default bound for every category. A
            category that is missing from the mapping also gets the default
            bound. Set a bound if ``PARAM_DEFAULTS.sampling.max_count`` or
            another limit applies to the number of samples. All fractions above
            ``max_count / available`` give the same number of samples, and the
            search would not find a difference between them.
            ``{category: max_count / available[category] for category in categories}``
            is the usual choice.

    Returns:
        The sampling fraction of each category by name.

    Raises:
        ValueError: If a bound in ``max_fraction`` is zero, negative or ``nan``.

    Example:
        >>> from vassi.optimization import ParameterSpace, category_sampling_fractions
        >>> space = ParameterSpace(source={"sampling-walk-subsample_fraction": 0.4})
        >>> category_sampling_fractions(space, ["walk"])
        {'walk': 0.4}
    """
    result: dict[str, float] = {}
    for category in categories:
        upper = max_fraction.get(category) if max_fraction is not None else None
        params = ParamsCategorySampling.init_from_bounded(
            space.subspace(f"sampling-{category}"),
            upper=upper,
        )
        result[category] = params.subsample_fraction
    return result


def category_sampling_counts(
    fractions: Mapping[str, float],
    available: Mapping[str, int],
) -> dict[str, int]:
    """Convert sampling fractions to numbers of samples, with an optional limit.

    Each fraction is multiplied by the number of available samples of its
    category and rounded down. The result is at most ``sampling.max_count`` in
    :data:`~vassi.optimization.PARAM_DEFAULTS`. If ``max_count`` is ``None``,
    the number is not limited. A category with few samples can get 0, which
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories` rejects
    with an error.

    Use this function with a ``max_count`` if some categories are much more
    frequent than others. Without a limit, even a small fraction of a large
    background category can have far more samples than all other categories
    together. Pass the result to
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories`, which
    reads an :class:`int` as a number of samples.

    Args:
        fractions: Sampling fraction of each category, as returned by
            :func:`~vassi.optimization.category_sampling_fractions`.
        available: Number of available samples of each category, as returned by
            :meth:`~vassi.containers.dataset.AnnotatedDataset.num_samples_by_category`.
            It has to contain every category in ``fractions``.

    Returns:
        The number of samples of each category by name.

    Raises:
        KeyError: If a category in ``fractions`` is missing from
            ``available``.

    Example:
        >>> from vassi.optimization import category_sampling_counts
        >>> category_sampling_counts({"walk": 0.5}, {"walk": 100, "rest": 900})
        {'walk': 50}
    """
    cap = PARAM_DEFAULTS.sampling.max_count
    out: dict[str, int] = {}
    for category, fraction in fractions.items():
        if category not in available:
            msg = (
                f"available does not have the category {category!r}. It has to"
                " contain the number of samples of every category in fractions."
            )
            raise KeyError(msg)
        count = int(fraction * available[category])
        if cap is not None:
            count = min(count, cap)
        out[category] = count
    return out


def make_category_smoother(
    params_category: ParamsCategoryOutput,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]] | None:
    """Build the function that smooths the probabilities of one category.

    The function has two steps, and the trial decides which of them are on. The
    first step computes a lower and an upper quantile of the probabilities in a
    window around each timestamp, and limits the probability to the range between
    them. The windows of the two quantiles can have different sizes. The second
    step replaces each probability by the mean or the median of a window around
    the timestamp.

    Args:
        params_category: The parameters of the trial for this category.

    Returns:
        A function that takes a 1-D :class:`np.float64 <numpy.float64>` array of
        probabilities and returns an array of the same shape, or ``None`` if
        both steps are off. In the second case, leave the category out of the
        smoothing.

    Example:
        >>> import numpy as np
        >>> from vassi.optimization import ParamsCategoryOutput, ParamsSmoothing
        >>> from vassi.optimization import make_category_smoother
        >>> params = ParamsCategoryOutput(
        ...     use_quantile_range_filter=False,
        ...     use_smoothing=True,
        ...     use_thresholding=False,
        ...     params_smoothing=ParamsSmoothing(sliding_metric="mean", window_size=3),
        ... )
        >>> smoother = make_category_smoother(params)
        >>> smoother(np.array([0.0, 0.9, 0.3]))
        array([0.45, 0.4 , 0.6 ])
    """
    qrf = params_category.params_quantile_range_filter
    smoothing = params_category.params_smoothing
    use_qrf = params_category.use_quantile_range_filter and qrf is not None
    use_smoothing = params_category.use_smoothing and smoothing is not None
    if not (use_qrf or use_smoothing):
        return None

    # None for a step that is off. smoother() can test these two names
    # without an assert, which ``python -O`` would remove.
    qrf_bound = qrf if use_qrf else None
    smoothing_bound = smoothing if use_smoothing else None

    def smoother(probs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if qrf_bound is not None:
            q_lo = sliding_metric(
                probs,
                window_size=qrf_bound.window_size_lower,
                aggregation=("quantile", qrf_bound.lower),
            )
            q_hi = sliding_metric(
                probs,
                window_size=qrf_bound.window_size_upper,
                aggregation=("quantile", qrf_bound.upper),
            )
            # The two windows can differ. The lower quantile can then be above
            # the upper one, and np.clip would return the upper bound for every
            # probability. Order the two bounds at each timestamp.
            probs = np.clip(probs, np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi))
        if smoothing_bound is not None:
            probs = sliding_metric(
                probs,
                window_size=smoothing_bound.window_size,
                aggregation=smoothing_bound.sliding_metric,
            )
        return probs

    return smoother


class PostprocessingFn(Protocol):
    """Function that converts the probabilities of a trial into predictions.

    The function can have several stages, such as smoothing and a threshold. It
    calls ``on_stage(name, result)`` once for each stage, with the discretized
    predictions after this stage. A metrics collector can then evaluate them. The
    return value of ``on_stage`` is not used. If ``on_stage`` is ``None``, the
    default, do not report stages and do not compute results that only
    ``on_stage`` needs.

    You can leave out the argument ``on_stage`` if you do not need the scores of
    single stages. A metrics collector then receives the result of the function as
    the stage ``thresholded``.

    A function can have further keyword arguments, for example a threshold. The
    ``postprocessing_options`` of a search or a
    :class:`~vassi.optimization.KFoldExperiment` contain their values.

    The names of the stages are those of :class:`~vassi.optimization.Stage`. If a
    function accepts ``on_stage``, or any keyword with ``**kwargs``, and does not
    report a stage, the metrics are empty.

    In a search over several :term:`targets <Target>`, the function receives and
    returns a :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`
    and passes such datasets to ``on_stage``.
    :meth:`~vassi.containers.multi_target.PredictedMultiTargetDataset.map_targets`
    applies steps for one target, such as
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.smooth`, to each of
    them. The guide :doc:`searching_for_settings </guides/searching_for_settings>`
    shows such a function.

    Example:
        >>> from vassi.containers.dataset import AnnotatedPredictedDataset
        >>> from vassi.optimization import ParamsPipeline, StageCallback
        >>> def threshold_only(
        ...     result: AnnotatedPredictedDataset,
        ...     *,
        ...     params: ParamsPipeline,
        ...     on_stage: StageCallback | None = None,
        ... ) -> AnnotatedPredictedDataset:
        ...     out = result.discretize({"approach": 0.6})
        ...     if on_stage is not None:
        ...         on_stage("thresholded", out)
        ...     return out
    """

    def __call__(
        self,
        result: AnnotatedPredictedDataset,
        *,
        params: ParamsPipeline,
        on_stage: StageCallback | None = None,
    ) -> AnnotatedPredictedDataset:
        """Convert the probabilities of one trial into predictions.

        Args:
            result: The probabilities from the cross-validation, for all folds
                together.
            params: The pipeline parameters of the trial.
            on_stage: Function that receives the result of each stage. Defaults
                to ``None``, which does not report the stages.

        Returns:
            The postprocessed and discretized predictions.
        """
        ...


def default_category_postprocessing(
    result: AnnotatedPredictedDataset,
    *,
    params: ParamsPipeline,
    on_stage: StageCallback | None = None,
) -> AnnotatedPredictedDataset:
    """Smooth the probabilities of each category and apply its threshold.

    The settings are those in ``params.params_category_output``, a mapping from
    the name of a category to its parameters. If the trial has switched them on,
    a filter first limits the probabilities of the category to the range between
    two moving quantiles, and a moving mean or median then smooths them.
    :func:`~vassi.optimization.make_category_smoother` builds these steps, and
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.smooth_with`
    applies them. At the end,
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
    applies the thresholds of the same mapping and assigns a category to each
    timestamp.

    The function works with every subclass of
    :class:`~vassi.optimization.ParamsPipeline`, because the field
    :attr:`~vassi.optimization.ParamsPipeline.params_category_output` is defined
    there. If the field is ``None`` or empty, the probabilities are discretized
    as they are.

    The function takes predictions for one :term:`target <Target>`. The settings
    are given by category, and several targets can have categories of the same
    name. :class:`~vassi.optimization.PostprocessingFn` describes a function for
    several targets.

    Args:
        result: The probabilities from the cross-validation.
        params: The pipeline parameters of the trial, with the settings for the
            smoothing and the threshold of each category.
        on_stage: Function that receives the result of each stage. Defaults to
            ``None``. The predictions of the first two stages are then not
            computed.

    Returns:
        The filtered, smoothed, thresholded and discretized predictions.

    Raises:
        TypeError: If ``result`` has several targets.

    Example:
        >>> from vassi.doc_fixtures.containers import (
        ...     annotated_predicted_dataset_two_cages,
        ... )
        >>> from vassi.doc_fixtures.optimization import params_pipeline_one_trial
        >>> from vassi.optimization import default_category_postprocessing
        >>> result = default_category_postprocessing(
        ...     annotated_predicted_dataset_two_cages(),
        ...     params=params_pipeline_one_trial(),
        ... )
        >>> len(result.predictions)
        8

    Note:
        With ``on_stage``, every call reports the three stages ``raw``,
        ``smoothed`` and ``thresholded``, even if the trial uses neither
        smoothing nor thresholds. All trials then have the same stages, and
        their scores can be compared.
    """
    if isinstance(result, PredictedMultiTargetDataset):
        msg = (
            "default_category_postprocessing takes predictions for one target, got a"
            " PredictedMultiTargetDataset. Write a postprocessing function that calls"
            " its method map_targets."
        )
        raise TypeError(msg)
    pco = params.params_category_output or {}

    if on_stage is not None:
        on_stage("raw", result.discretize())

    smoothers: dict[
        str,
        Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    ] = {}
    for category, params_cat in pco.items():
        smoother = make_category_smoother(params_cat)
        if smoother is not None:
            smoothers[category] = smoother
    if smoothers:
        result = result.smooth_with(smoothers)

    if on_stage is not None:
        on_stage("smoothed", result.discretize())

    thresholds: dict[str, float] = {
        category: params_cat.threshold
        for category, params_cat in pco.items()
        if params_cat.use_thresholding and params_cat.threshold is not None
    }
    final = result.discretize(thresholds or None)
    if on_stage is not None:
        on_stage("thresholded", final)
    return final


def without_postprocessing[
    ResultT: (AnnotatedPredictedDataset, PredictedMultiTargetDataset)
](
    result: ResultT,
    *,
    on_stage: Callable[[Stage, ResultT], None] | None = None,
    **_: object,
) -> ResultT:
    """Discretize the probabilities without smoothing or thresholds.

    Each timestamp gets the category with the highest probability, for each of
    the :term:`targets <Target>` if there are several.

    Args:
        result: The probabilities from the cross-validation, as an
            :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` or a
            :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset`.
        on_stage: Function that receives the stage ``raw``, the only stage of
            this function. Defaults to ``None``, which does not report it.
        **_: Other keyword arguments, such as ``params``, which are ignored. You
            can therefore use this function in every place that takes a
            postprocessing function with the parameters of the trial.

    Returns:
        The discretized predictions, of the same class as ``result``.

    Example:
        >>> from vassi.doc_fixtures.containers import (
        ...     annotated_predicted_dataset_two_cages,
        ... )
        >>> from vassi.optimization import without_postprocessing
        >>> result = without_postprocessing(annotated_predicted_dataset_two_cages())
        >>> len(result.predictions)
        16
    """
    out = result.discretize()
    if on_stage is not None:
        on_stage("raw", out)
    return out


def accepts_on_stage(postprocessing_function: Callable[..., object]) -> bool:
    """Return whether a function has the keyword ``on_stage`` or takes any keyword."""
    try:
        _ = signature(postprocessing_function).bind_partial(on_stage=None)
    except (TypeError, ValueError):
        # A ValueError means that a compiled function does not have a signature.
        return False
    return True


def checked_postprocessing_options(
    options: Sequence[object] | None,
    postprocessing_function: Callable[..., object],
) -> list[dict[str, object]] | None:
    """Return the options as dicts, or raise an error if a trial cannot use them.

    Raises:
        TypeError: If ``options`` is not a sequence of mappings with strings as
            keys.
        ValueError: If ``options`` is empty, sets an argument that the trial
            passes itself, or belongs to a function that ignores it.
    """
    if options is None:
        return None
    checked = checked_mappings(
        "postprocessing_options",
        options,
        keys="arguments of the postprocessing_function",
    )
    if not checked:
        msg = (
            "postprocessing_options is empty, and a trial would not have a score. Pass "
            "at least one option, or leave out the argument."
        )
        raise ValueError(msg)
    if postprocessing_function is without_postprocessing:
        msg = (
            "without_postprocessing does not use postprocessing_options. Pass a "
            "postprocessing_function that takes the keywords of the options."
        )
        raise ValueError(msg)
    for index, option in enumerate(checked):
        for keyword in ("params", "on_stage"):
            if keyword in option:
                msg = (
                    f"postprocessing_options[{index}] sets {keyword!r}, which the "
                    "trial passes to the postprocessing_function itself. Remove it "
                    "from the option."
                )
                raise ValueError(msg)
    return checked
