"""Parameter sets for the steps of a classification pipeline.

A search can vary the settings of several steps of a pipeline, and this module
has a parameter set for each of them.
:class:`~vassi.optimization.ParamsFeatureAggregator` is for the features, which
can be aggregated over a sliding window.
:class:`~vassi.optimization.ParamsCategorySampling` sets the fraction of the
samples of a category that is drawn for training, and
:class:`~vassi.optimization.ParamsWeighting` how strongly the categories are
balanced by weights. :class:`~vassi.optimization.ParamsCategoryOutput` is for
the postprocessing of the probabilities of one category. It can contain a
:class:`~vassi.optimization.ParamsQuantileRangeFilter`, a
:class:`~vassi.optimization.ParamsSmoothing` and a threshold.

:class:`~vassi.optimization.ParamsPipeline` is the abstract base class for the
parameters of the whole pipeline. Write a subclass of it to add the parameters
of your classifier.

A search chooses the values of these parameters between the bounds in
:data:`~vassi.optimization.PARAM_DEFAULTS`. To widen or narrow the search,
assign other bounds before it starts.
:data:`~vassi.optimization.AGGREGATOR_PRESETS` contains the lists of
aggregations that a search can choose from. The functions
:func:`~vassi.optimization.category_sampling_fractions` and
:func:`~vassi.optimization.default_category_postprocessing` of this package use
the parameter sets.
"""

from __future__ import annotations

import math
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self, override

import numpy as np
import numpy.typing as npt

from vassi.containers import CategoryConfig
from vassi.containers.scoring import compute_balanced_weights
from vassi.optimization.params import (
    Configurator,
    ParameterSpace,
    Params,
    draws_from_ranges,
)

# A new preset has to be added here and to the mapping AGGREGATOR_PRESETS below.
type AggregatorPreset = Literal["mean", "median", "min_mean_max", "q10_median_q90"]
"""Name of a list of aggregations in :data:`~vassi.optimization.AGGREGATOR_PRESETS`."""

AGGREGATOR_PRESETS: dict[AggregatorPreset, list[str | tuple[str, float]]] = {
    "mean": ["mean"],
    "median": ["median"],
    "min_mean_max": ["min", "mean", "max"],
    "q10_median_q90": [("quantile", 0.1), "median", ("quantile", 0.9)],
}
"""The aggregations of each preset, in the order of the computed features.

An entry is ``"min"``, ``"max"``, ``"mean"``, ``"median"`` or a pair
``("quantile", q)``. To use other combinations, pass them as ``aggregations=``
to :func:`~vassi.optimization.with_aggregator`. The preset is then ignored, and
a search cannot vary the aggregations.
"""


@dataclass
class _IntRange:
    """Integers from ``min`` to at most ``max``, in steps of ``step``."""

    min: int
    max: int
    step: int


@dataclass
class _FloatRange:
    """Floats from ``min`` to ``max``, chosen on a linear scale."""

    min: float
    max: float


@dataclass
class _AggregatorDefaults:
    """Bounds for :class:`~vassi.optimization.ParamsFeatureAggregator`."""

    preset_choices: list[AggregatorPreset]
    window_size: _IntRange
    num_slices_per_window: _IntRange


@dataclass
class _PostprocessDefaults:
    """Bounds for the three parameter sets of the postprocessing.

    These are :class:`~vassi.optimization.ParamsQuantileRangeFilter`,
    :class:`~vassi.optimization.ParamsSmoothing` and
    :class:`~vassi.optimization.ParamsCategoryOutput`.
    """

    window_size: _IntRange
    qrf_quantile: _FloatRange
    threshold: _FloatRange


@dataclass
class _SamplingDefaults:
    """Bounds for :class:`~vassi.optimization.ParamsCategorySampling` and ``max_count``.

    A search does not vary ``max_count``, the largest number of samples per
    category. :func:`~vassi.optimization.category_sampling_counts` applies it
    when it converts the fractions to counts. The default ``None`` does not set
    a limit. Set it to an integer if the numbers of samples per category are
    very different. A fraction of a large category would otherwise make up most
    of the training set.
    """

    fraction: _FloatRange
    max_count: int | None = None


@dataclass
class _WeightingDefaults:
    """Bounds for :class:`~vassi.optimization.ParamsWeighting`."""

    balance_exponent: _FloatRange


@dataclass
class _ParamDefaults:
    """Bounds for the parameter sets of this module."""

    aggregator: _AggregatorDefaults
    postprocess: _PostprocessDefaults
    sampling: _SamplingDefaults
    weighting: _WeightingDefaults


PARAM_DEFAULTS: _ParamDefaults = _ParamDefaults(
    aggregator=_AggregatorDefaults(
        preset_choices=list(AGGREGATOR_PRESETS.keys()),
        window_size=_IntRange(min=11, max=61, step=2),
        num_slices_per_window=_IntRange(min=1, max=7, step=2),
    ),
    postprocess=_PostprocessDefaults(
        window_size=_IntRange(min=3, max=91, step=2),
        qrf_quantile=_FloatRange(min=0.0, max=1.0),
        threshold=_FloatRange(min=0.0, max=1.0),
    ),
    sampling=_SamplingDefaults(
        fraction=_FloatRange(min=0.1, max=1.0),
    ),
    weighting=_WeightingDefaults(
        balance_exponent=_FloatRange(min=0.0, max=1.0),
    ),
)
"""Bounds between which a search chooses the values in the built-in parameter sets.

To widen or narrow the search, assign other values before it starts::

    from vassi.optimization import PARAM_DEFAULTS

    PARAM_DEFAULTS.aggregator.window_size.max = 121

A window is centered on a timestamp and has an odd size. The bounds of a
``window_size`` need an odd ``min`` and an even ``step``. Otherwise the first trial
that draws from them raises an error.

:func:`~vassi.optimization.run_optuna_hyperparameter_search` passes the bounds
of the calling process to its worker processes, wherever they were assigned.
Under MPI, each process (rank) runs the whole script and uses the bounds that
were assigned in it. A type checker finds values of the wrong type.
"""


def set_param_defaults(bounds: Mapping[str, object]) -> None:
    """Replace the bounds in :data:`PARAM_DEFAULTS` by those of another process.

    ``bounds`` is ``vars(PARAM_DEFAULTS)`` of that process. The object itself is
    not replaced, because other modules have a reference to it.
    """
    vars(PARAM_DEFAULTS).update(bounds)


def _suggest_window(
    space: ParameterSpace, name: str, bounds: _IntRange, *, given: str
) -> None:
    """Suggest the size of a centered window, which has to be odd.

    Raises:
        ValueError: If the space draws from ``bounds`` and they contain an even
            size. The message names the bound, after ``given``.
    """
    if draws_from_ranges(space):
        if bounds.min % 2 == 0:
            msg = (
                f"{given}.min is {bounds.min}, but a window is centered on a timestamp "
                "and its size has to be odd. Set the bound to an odd number."
            )
            raise ValueError(msg)
        if bounds.step % 2 == 1 and bounds.min + bounds.step <= bounds.max:
            msg = (
                f"{given}.step is {bounds.step}, which also gives even sizes, but a "
                "window is centered on a timestamp and its size has to be odd. Set the "
                "step to an even number."
            )
            raise ValueError(msg)
    _ = space.suggest_int(name, bounds.min, bounds.max, step=bounds.step)


class ParamsFeatureAggregator(Params):
    """Parameters for aggregating features over a sliding window.

    :func:`~vassi.optimization.with_aggregator` reads them if the parameters of
    the pipeline ask for sliding-window features. The kernel that it returns
    computes, for example, the mean of each feature over a
    :term:`window <Window>` of timestamps around every timestamp.

    A search chooses the values of these parameters between the bounds in
    ``PARAM_DEFAULTS.aggregator``. By default, the window size is an odd number
    from 11 to 61, and the number of slices is 1, 3, 5 or 7.

    Attributes:
        aggregator_preset: Name of the list of aggregations, a key of
            :data:`~vassi.optimization.AGGREGATOR_PRESETS`.
        window_size: Number of timestamps in the window. Must be odd, because
            the window is centered on a timestamp. An even value is accepted
            here, and :func:`~vassi.optimization.with_aggregator` raises an
            error for it.
        num_slices_per_window: Number of parts into which the window is divided
            evenly. If ``window_size`` is not a multiple of this number,
            neighboring parts can share the timestamp at their border. The
            aggregations are computed for each part, and the number of features
            is multiplied by this value.

    Example:
        >>> from vassi.optimization import ParamsFeatureAggregator
        >>> params = ParamsFeatureAggregator.init_from(
        ...     {
        ...         "aggregator_preset": "min_mean_max",
        ...         "window_size": 21,
        ...         "num_slices_per_window": 3,
        ...     }
        ... )
        >>> params.window_size
        21
    """

    aggregator_preset: AggregatorPreset
    window_size: int
    num_slices_per_window: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Choose the preset, the window size and the number of slices."""
        agg = PARAM_DEFAULTS.aggregator
        _ = space.suggest_categorical("aggregator_preset", agg.preset_choices)
        _suggest_window(
            space,
            "window_size",
            agg.window_size,
            given="PARAM_DEFAULTS.aggregator.window_size",
        )
        _ = space.suggest_int(
            "num_slices_per_window",
            agg.num_slices_per_window.min,
            agg.num_slices_per_window.max,
            step=agg.num_slices_per_window.step,
        )


class ParamsQuantileRangeFilter(Params):
    """Parameters for clipping the probabilities of one category to a range.

    The two bounds of the range are rolling quantiles. Each is a quantile of the
    probabilities in a window around the timestamp, and the two windows can have
    different sizes. :func:`~vassi.optimization.make_category_smoother` clips
    each probability to this range before any smoothing.

    A search chooses the values of these parameters between the bounds in
    ``PARAM_DEFAULTS.postprocess``. By default, both window sizes are odd
    numbers from 3 to 91, and both quantile levels are in ``[0.0, 1.0]``. The
    lower level is chosen first, and the range for the upper level starts at
    it.

    The levels are checked whenever an instance is created, also with stored
    values or values of your own. Two equal levels are accepted. The two bounds
    are then the same quantile, computed over each of the two windows.

    Attributes:
        window_size_lower: Number of timestamps in the window for the lower
            bound. Must be odd. An even value is accepted here and raises an
            error when the probabilities are clipped.
        window_size_upper: Number of timestamps in the window for the upper
            bound. Must be odd. An even value is accepted here and raises an
            error when the probabilities are clipped.
        lower: Quantile level of the lower bound, in ``[0.0, 1.0]`` and at most
            ``upper``.
        upper: Quantile level of the upper bound, in ``[0.0, 1.0]`` and at least
            ``lower``.

    Raises:
        ValueError: If ``lower`` or ``upper`` is not in ``[0.0, 1.0]``, which
            includes ``nan`` and infinite values.
        ValueError: If ``lower`` is above ``upper``.

    Example:
        >>> from vassi.optimization import ParamsQuantileRangeFilter
        >>> params = ParamsQuantileRangeFilter.init_from(
        ...     {
        ...         "window_size_lower": 11,
        ...         "window_size_upper": 31,
        ...         "lower": 0.1,
        ...         "upper": 0.9,
        ...     }
        ... )
        >>> params.upper
        0.9

    Warning:
        If the two window sizes differ, the bounds can cross at some timestamps,
        even if the levels are far apart. The bound for ``upper`` is then the
        smaller one, and the probability is clipped to the range from it to the
        bound for ``lower``. Where the two bounds are equal, the probability is
        replaced by their value. With equal window sizes, the bounds do not
        cross at any level. A search chooses the two sizes independently, and
        they are equal only by chance. To make them equal, create the parameter
        set yourself or override :meth:`~vassi.optimization.Params.define`.
    """

    window_size_lower: int
    window_size_upper: int
    lower: float
    upper: float

    def __post_init__(self) -> None:
        # The range is checked before the order. If both are wrong, the message
        # then names the level that is out of range.
        for name, level in (("lower", self.lower), ("upper", self.upper)):
            if not 0.0 <= level <= 1.0:
                msg = (
                    f"{name} must be a quantile level in [0.0, 1.0], got"
                    f" {name}={level!r}"
                )
                raise ValueError(msg)
        if self.lower > self.upper:
            msg = (
                f"lower must be at most upper, got lower={self.lower!r} and"
                f" upper={self.upper!r}"
            )
            raise ValueError(msg)

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Choose the window sizes and the quantile levels of both bounds."""
        post = PARAM_DEFAULTS.postprocess
        for name in ("window_size_lower", "window_size_upper"):
            _suggest_window(
                space,
                name,
                post.window_size,
                given="PARAM_DEFAULTS.postprocess.window_size",
            )
        lower = space.suggest_float(
            "lower", post.qrf_quantile.min, post.qrf_quantile.max
        )
        _ = space.suggest_float("upper", float(lower), post.qrf_quantile.max)


class ParamsSmoothing(Params):
    """Parameters for smoothing the probabilities of one category.

    :func:`~vassi.optimization.make_category_smoother` replaces each probability
    by the mean or the median over a window around the timestamp. If the
    probabilities are also clipped, the smoothing comes after the clipping. A
    search chooses the window size between the bounds in
    ``PARAM_DEFAULTS.postprocess``, by default an odd number from 3 to 91.

    Attributes:
        sliding_metric: The aggregation over each window, either ``"mean"`` or
            ``"median"``.
        window_size: Number of timestamps in the centered window. Must be odd.
            An even value is accepted here and raises an error when the
            probabilities are smoothed.

    Example:
        >>> from vassi.optimization import ParamsSmoothing
        >>> params = ParamsSmoothing.init_from(
        ...     {"sliding_metric": "median", "window_size": 15}
        ... )
        >>> params.sliding_metric
        'median'
    """

    sliding_metric: Literal["mean", "median"]
    window_size: int

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Choose the aggregation and the window size."""
        post = PARAM_DEFAULTS.postprocess
        _ = space.suggest_categorical("sliding_metric", ["mean", "median"])
        _suggest_window(
            space,
            "window_size",
            post.window_size,
            given="PARAM_DEFAULTS.postprocess.window_size",
        )


class ParamsCategoryOutput(Params):
    """Parameters for the postprocessing of the probabilities of one category.

    The postprocessing has three optional stages. The probabilities are clipped
    to a range between two rolling quantiles, then smoothed, and then compared
    with a threshold. Each stage has a switch.
    :func:`~vassi.optimization.default_category_postprocessing` reads one such
    parameter set per category.

    A search sets the switches in the order of the stages. It chooses the
    parameters of a stage only if its switch is on, and leaves the field
    ``None`` otherwise. Each switch opens a branch of the search space, which
    contains the stages after it too. The size of the smoothing window after a
    clip, for example, is a separate parameter from the one without a clip, and
    the search does not mix their values.

    If a switch is on, the parameters of its stage must be set. If a switch is
    off, parameters of its stage are kept but not used. You can thus turn off a
    stage for one run and keep its settings. ``threshold`` must be finite even
    if thresholding is off.

    Attributes:
        use_quantile_range_filter: Whether to clip the probabilities. Requires
            ``params_quantile_range_filter``.
        use_smoothing: Whether to smooth the probabilities. Requires
            ``params_smoothing``.
        use_thresholding: Whether to apply ``threshold`` to this category.
            Requires ``threshold``.
        params_quantile_range_filter: Parameters of the clip. Defaults to
            ``None``. The switch then has to be off.
        params_smoothing: Parameters of the smoothing. Defaults to ``None``. The
            switch then has to be off.
        threshold: Smallest probability at which this category can be predicted.
            Defaults to ``None``. The switch then has to be off. At each
            timestamp, the categories below their threshold are excluded, and
            the most probable of the others is predicted. If all categories are
            excluded, the background is predicted. Must be finite. A value
            outside ``[0.0, 1.0]`` is accepted. Above 1, the category is
            excluded at every timestamp. At or below 0, it is not excluded at
            any timestamp.

    Raises:
        ValueError: If a switch is ``True`` and the field with the parameters of
            its stage is ``None``.
        ValueError: If ``threshold`` is ``nan`` or infinite, even if
            thresholding is off.

    Example:
        >>> import optuna
        >>> from vassi.optimization import ParamsCategoryOutput
        >>> study = optuna.create_study()
        >>> study.optimize(
        ...     lambda trial: float(
        ...         ParamsCategoryOutput.init_from(trial).use_thresholding
        ...     ),
        ...     n_trials=3,
        ... )
        >>> params = ParamsCategoryOutput.init_from(study.best_trial)
        >>> params.threshold is None or 0.0 <= params.threshold <= 1.0
        True
    """

    use_quantile_range_filter: bool
    use_smoothing: bool
    use_thresholding: bool
    params_quantile_range_filter: ParamsQuantileRangeFilter | None = None
    params_smoothing: ParamsSmoothing | None = None
    threshold: float | None = None

    def __post_init__(self) -> None:
        stages: tuple[tuple[str, bool, str, object], ...] = (
            (
                "use_quantile_range_filter",
                self.use_quantile_range_filter,
                "params_quantile_range_filter",
                self.params_quantile_range_filter,
            ),
            (
                "use_smoothing",
                self.use_smoothing,
                "params_smoothing",
                self.params_smoothing,
            ),
            (
                "use_thresholding",
                self.use_thresholding,
                "threshold",
                self.threshold,
            ),
        )
        for switch, is_on, field, value in stages:
            if is_on and value is None:
                msg = (
                    f"{switch} is True and {field} is None. Set {field}, or set"
                    f" {switch} to False."
                )
                raise ValueError(msg)
        if self.threshold is not None and not math.isfinite(self.threshold):
            msg = f"threshold must be finite, got threshold={self.threshold!r}"
            raise ValueError(msg)

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Set the three switches and choose the parameters of each stage that is on."""
        use_qrf = space.suggest_bool("use_quantile_range_filter")
        with use_qrf.choice() as subspace:
            if use_qrf:
                space.assign(
                    "params_quantile_range_filter",
                    ParamsQuantileRangeFilter.init_from(subspace),
                )
            use_smooth = subspace.suggest_bool("use_smoothing")
            space.assign("use_smoothing", use_smooth.value)
            with use_smooth.choice() as smooth_sub:
                if use_smooth:
                    space.assign(
                        "params_smoothing",
                        ParamsSmoothing.init_from(smooth_sub),
                    )
                use_thresh = smooth_sub.suggest_bool("use_thresholding")
                space.assign("use_thresholding", use_thresh.value)
                with use_thresh as thresh_sub:
                    threshold = PARAM_DEFAULTS.postprocess.threshold
                    space.assign(
                        "threshold",
                        thresh_sub.suggest_float(
                            "threshold", threshold.min, threshold.max
                        ).value,
                    )


class ParamsCategorySampling(Params):
    """Parameter for the fraction of samples to draw from one category.

    A search chooses one fraction per category between the bounds in
    ``PARAM_DEFAULTS.sampling.fraction``, by default 0.1 and 1.0.
    :func:`~vassi.optimization.category_sampling_fractions` does this for
    several categories and returns a mapping. Pass the mapping to
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories`, which reads
    a float as a fraction of the available :term:`samples <Sample>` of a
    category. A sample is one timestamp of an individual or a dyad. The same
    range of fractions can be used for rare and for frequent categories, even if
    their numbers of samples differ by orders of magnitude. To also limit the
    number of samples per category, convert the mapping with
    :func:`~vassi.optimization.category_sampling_counts`.

    Attributes:
        subsample_fraction: Fraction of the available samples of the category to
            draw.

    Example:
        >>> from vassi.optimization import ParamsCategorySampling
        >>> params = ParamsCategorySampling.init_from({"subsample_fraction": 0.25})
        >>> params.subsample_fraction
        0.25
    """

    subsample_fraction: float

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Choose the fraction."""
        fraction = PARAM_DEFAULTS.sampling.fraction
        _ = space.suggest_float("subsample_fraction", fraction.min, fraction.max)

    @classmethod
    def init_from_bounded(
        cls,
        space: ParameterSpace,
        *,
        upper: float | None = None,
    ) -> Self:
        """Choose the fraction from a range with a lower maximum.

        ``upper`` replaces the maximum in ``PARAM_DEFAULTS.sampling.fraction``
        for this call. The minimum stays the same, unless ``upper`` is below it.

        Use ``upper`` if you limit the number of samples per category. With a
        limit of ``max_count`` samples, all fractions above
        ``max_count / available`` give the same number of samples.
        :func:`~vassi.optimization.category_sampling_fractions` calls this
        method for each category and passes the maximum in its ``max_fraction``,
        if there is one.

        Args:
            space: The space that provides the fraction, usually a sub-space for
                the category.
            upper: Maximum of the fraction. Defaults to ``None``, which keeps
                the default maximum of 1.0. A value above the default maximum
                has the same effect, for example ``max_count / available`` for a
                category with fewer samples than ``max_count``. If ``upper`` is
                below the default minimum of 0.1, the fraction is always
                ``upper``.

        Returns:
            An instance with the chosen fraction.

        Raises:
            ValueError: If ``upper`` is zero, negative or ``nan``.
            KeyError: If ``space`` provides stored values and does not have the
                fraction. This happens if the search space was changed after the
                run.

        Example:
            >>> from vassi.optimization import ParameterSpace, ParamsCategorySampling
            >>> space = ParameterSpace(source={"subsample_fraction": 0.4})
            >>> ParamsCategorySampling.init_from_bounded(
            ...     space, upper=0.5
            ... ).subsample_fraction
            0.4
        """
        fraction = PARAM_DEFAULTS.sampling.fraction
        # A comparison with nan is always False, and upper <= 0.0 would accept nan.
        if upper is not None and not upper > 0.0:
            msg = (
                "upper, the maximum of the sampled fraction, must be above 0, got"
                f" upper={upper!r}"
            )
            raise ValueError(msg)
        upper_clamped = min(fraction.max, upper) if upper is not None else fraction.max
        lower_clamped = min(fraction.min, upper_clamped)
        configurator: Configurator[Self] = space.configure(cls)
        with configurator as sp:
            _ = sp.suggest_float("subsample_fraction", lower_clamped, upper_clamped)
        return configurator.instance


class ParamsWeighting(Params):
    """Parameter for how strongly the categories are balanced by weights.

    Pass an instance as ``balance_sample_weights`` to
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`. This
    method calls it once per :term:`fold <Fold>` (one division of the data into
    a training and a test side) and fits the model of the fold with the returned
    weights.

    The weight of a :term:`sample <Sample>`, one timestamp of an individual or a
    dyad, is the balanced weight of its category from
    :func:`~vassi.containers.scoring.compute_balanced_weights`, raised to the
    power of ``balance_exponent``. With an exponent of 1.0, every category has
    the same total weight, as with ``balance_sample_weights=True``. With 0.0,
    every sample has the same weight, and the total weight of a category is
    proportional to the number of its samples in the draw. For exponents between
    0.0 and 1.0, the total weights are between these two cases.

    To let a search vary the exponent, write
    ``space.assign("balance_sample_weights", ParamsWeighting.init_from(space))``
    in :meth:`~vassi.optimization.Params.define`.

    Attributes:
        balance_exponent: Exponent for the balanced weight of each sample. A
            search chooses it between the bounds in
            ``PARAM_DEFAULTS.weighting.balance_exponent``, by default 0.0 and
            1.0. If you create an instance yourself, you can use a value above
            1.0. The categories with the fewest samples in the draw then have
            the largest total weights.

    Raises:
        ValueError: If ``balance_exponent`` is negative. The samples of the most
            frequent category would then get the largest weights.
        ValueError: If ``balance_exponent`` is ``nan`` or infinite.

    Example:
        >>> from vassi.optimization import ParamsWeighting
        >>> params = ParamsWeighting.init_from({"balance_exponent": 0.5})
        >>> params.balance_exponent
        0.5
    """

    balance_exponent: float

    def __post_init__(self) -> None:
        # Finite values are checked first. A comparison with nan is always
        # False, and the check of the sign would accept nan.
        if not math.isfinite(self.balance_exponent):
            msg = (
                "balance_exponent must be finite, got"
                f" balance_exponent={self.balance_exponent!r}"
            )
            raise ValueError(msg)
        if self.balance_exponent < 0.0:
            msg = (
                "balance_exponent must be zero or greater, got"
                f" balance_exponent={self.balance_exponent!r}"
            )
            raise ValueError(msg)

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Choose the exponent."""
        exponent = PARAM_DEFAULTS.weighting.balance_exponent
        _ = space.suggest_float("balance_exponent", exponent.min, exponent.max)

    def __call__(
        self,
        labels: npt.NDArray[np.uint8],
        /,
        *,
        category_config: CategoryConfig,
    ) -> npt.NDArray[np.float64]:
        """Compute one weight for each label that was drawn for a fold.

        Args:
            labels: Category codes of the training samples that were drawn for
                the fold, as :class:`np.uint8 <numpy.uint8>`.
            category_config: The configuration that the sampling function
                returned with the labels. The balanced weight of a sample is the
                number of all samples, divided by the number of categories in
                the configuration and by the number of samples in the category
                of this sample. A category without samples still counts as one
                of the categories and makes all balanced weights smaller.

        Returns:
            A :class:`np.float64 <numpy.float64>` array with one weight per
            label, in the order of ``labels``.

        Example:
            >>> import numpy as np
            >>> from vassi.containers import CategoryConfig
            >>> from vassi.optimization import ParamsWeighting
            >>> config = CategoryConfig(["background", "approach"], "background")
            >>> labels = np.array([0, 0, 0, 1], dtype=np.uint8)
            >>> weighting = ParamsWeighting(balance_exponent=1.0)
            >>> weighting(labels, category_config=config)
            array([0.66666667, 0.66666667, 0.66666667, 2.        ])
        """
        balanced = compute_balanced_weights(
            labels, n_categories=len(category_config.categories)
        )
        return balanced**self.balance_exponent


class ParamsPipeline(Params, ABC):
    """Abstract base class for the parameters of a whole pipeline.

    Write a subclass, add the fields that your classifier needs, and implement
    :meth:`~vassi.optimization.Params.define` to choose their values. Every
    subclass has the fields below. ``params_feature_aggregator``,
    ``params_classifier`` and ``params_category_output`` contain other parameter
    sets. Set them in :meth:`~vassi.optimization.Params.define` with
    :meth:`~vassi.optimization.ParameterSpace.assign`, which accepts a nested
    parameter set or a mapping by category. The documentation of
    :class:`~vassi.optimization.KFoldExperiment` lists the parts of a trial that
    read these fields.

    Attributes:
        balance_sample_weights: Weights of the training samples of each fold.
            With ``True``, they are computed from the labels that the sampling
            function drew for the fold, and every category has the same total
            weight. With ``False``, the model is fitted without weights. With a
            :class:`~vassi.optimization.ParamsWeighting`, a search can vary how
            strongly the categories are balanced. In
            :meth:`~vassi.optimization.Params.define`, call
            :meth:`~vassi.optimization.ParameterSpace.suggest_bool` to let the
            search choose between ``True`` and ``False``. To set a fixed value
            or a :class:`~vassi.optimization.ParamsWeighting`, call
            :meth:`~vassi.optimization.ParameterSpace.assign`.
        use_sliding_window_features: Whether to aggregate the features over a
            sliding window. This happens only if ``params_feature_aggregator``
            is set too.
        params_feature_aggregator: Parameters of the aggregation over a sliding
            window, or ``None`` to use the features of the kernel as they are.
        params_classifier: Parameters of the classifier.
            :meth:`~vassi.optimization.Params.to_dict` converts them to the
            keyword arguments of its constructor. With ``None``, the classifier
            has its default parameters.
        params_category_output: Parameters of the postprocessing for each
            category name. With ``None``, the probabilities are discretized
            without any other postprocessing.

    Example:
        >>> from vassi.optimization import ParameterSpace, ParamsPipeline
        >>> class GradientBoostingParams(ParamsPipeline):
        ...     n_estimators: int
        ...     @classmethod
        ...     def define(cls, space: ParameterSpace) -> None:
        ...         _ = space.suggest_bool("balance_sample_weights")
        ...         _ = space.suggest_bool("use_sliding_window_features")
        ...         _ = space.suggest_int("n_estimators", 10, 200, step=10)
        >>> params = GradientBoostingParams.init_from(
        ...     {
        ...         "balance_sample_weights": True,
        ...         "use_sliding_window_features": False,
        ...         "n_estimators": 50,
        ...     }
        ... )
        >>> params.n_estimators
        50
    """

    balance_sample_weights: bool | ParamsWeighting
    use_sliding_window_features: bool
    params_feature_aggregator: ParamsFeatureAggregator | None = None
    params_classifier: Params | None = None
    params_category_output: dict[str, ParamsCategoryOutput] | None = None
