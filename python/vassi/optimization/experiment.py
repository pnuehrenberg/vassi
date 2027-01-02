"""Cross-validation of one trial, and the functions that you write for it.

A trial is one set of parameters that a search tries.
:class:`~vassi.optimization.KFoldExperiment` runs a single trial. It builds
the feature extractor and the sampling function from the parameters, runs the
cross-validation, postprocesses the predictions and evaluates them. The result is
a :class:`~vassi.optimization.RunResult`.

You write the two functions that build the extractor and the sampling
function. Their interfaces are :class:`~vassi.optimization.ExtractorFactory`
and :class:`~vassi.optimization.SamplingFnFactory`. If your sampling function
does not use the parameters, :func:`~vassi.optimization.as_factory` makes the
second one for you. :func:`~vassi.optimization.with_aggregator` adds a sliding
window to a kernel if the parameters ask for one.

Start with :class:`~vassi.optimization.KFoldExperiment`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from itertools import pairwise
from typing import NamedTuple, Protocol, cast, final

import numpy as np
import numpy.typing as npt

from vassi.containers import CategoryConfig, protocols
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.multi_target import (
    MultiTargetDataset,
    PredictedMultiTargetDataset,
)
from vassi.containers.protocols import (
    Classifier,
    MultiTargetClassifier,
    MultiTargetSamplingFn,
)
from vassi.containers.sampling import BaseExtractor
from vassi.containers.scoping import grouping_scope
from vassi.optimization._descriptions import Json
from vassi.optimization._messages import noted
from vassi.optimization._records import GroupingScope
from vassi.optimization.distributed import to_int_seed
from vassi.optimization.helpers import (
    PostprocessingFn,
    accepts_on_stage,
    checked_postprocessing_options,
    without_postprocessing,
)
from vassi.optimization.metrics import (
    RESULT_STAGE,
    MetricsCollector,
    MetricsSpec,
    MetricsTree,
    Stage,
    metrics_to_user_attr,
    require_fold_seed,
    required_categories,
)
from vassi.optimization.pipeline import (
    AGGREGATOR_PRESETS,
    ParamsPipeline,
)
from vassi.optimization.scoring import ScoringFn, beats
from vassi.postural_features.kernel import Kernel
from vassi.postural_features.window import WindowAggregator, WindowedKernel


class ExtractorFactory(Protocol):
    """Function that builds the feature extractor of a trial from its parameters.

    It has to return an :term:`extractor <Extractor>` for every set of parameters,
    for example a :class:`~vassi.containers.sampling.KernelExtractor`. ``None`` is
    not allowed. Equal parameters have to give equivalent extractors. The function
    is called once per trial, in the process that runs the trial. Do not use objects
    in it that were created earlier in the session, because another process does not
    have them.

    If :attr:`~vassi.optimization.ParamsPipeline.use_sliding_window_features`
    is ``False`` or
    :attr:`~vassi.optimization.ParamsPipeline.params_feature_aggregator`
    is ``None``, the extractor has to use its kernels without a window.
    :func:`~vassi.optimization.with_aggregator` applies this rule.
    """

    def __call__(self, params: ParamsPipeline) -> BaseExtractor:
        """Build the feature extractor of one trial.

        Args:
            params: The pipeline parameters of the trial.

        Returns:
            The extractor for all folds of the trial.
        """
        ...


def with_aggregator(
    base_kernel: Kernel,
    params: ParamsPipeline,
    *,
    aggregations: list[str | tuple[str, float]] | None = None,
) -> Kernel | WindowedKernel:
    """Aggregate the features of a kernel over a sliding window, if requested.

    The window is centered on a timestamp and contains
    :attr:`~vassi.optimization.ParamsFeatureAggregator.window_size`
    timestamps. It is divided evenly into
    :attr:`~vassi.optimization.ParamsFeatureAggregator.num_slices_per_window`
    slices, and neighboring slices can share the timestamp at their border. Each
    aggregation, for example the mean, is computed once per slice. A kernel with
    2 features gives 18 features with 3 aggregations and 3 slices.

    Args:
        base_kernel: Compiled temporal kernel with the features to aggregate.
        params: The pipeline parameters of the trial.
            :attr:`~vassi.optimization.ParamsPipeline.use_sliding_window_features`
            switches the window on.
            :attr:`~vassi.optimization.ParamsPipeline.params_feature_aggregator`
            contains the window size, the number of slices and the name of a
            preset, which is a list of aggregations.
        aggregations: Aggregations to use in place of the preset. Each entry
            is ``"min"``, ``"max"``, ``"mean"``, ``"median"`` or
            ``("quantile", q)``. Pass a list for a combination that is not a
            preset. Defaults to ``None``, which takes the preset from
            :data:`~vassi.optimization.AGGREGATOR_PRESETS`.

    Returns:
        A new :class:`~vassi.postural_features.window.WindowedKernel`, which
        applies a :class:`~vassi.postural_features.window.WindowAggregator` to
        the features of ``base_kernel``. The result is ``base_kernel`` itself if
        :attr:`~vassi.optimization.ParamsPipeline.use_sliding_window_features`
        is ``False`` or
        :attr:`~vassi.optimization.ParamsPipeline.params_feature_aggregator`
        is ``None``.

    Raises:
        KeyError: If ``aggregations`` is ``None`` and the name of the preset
            is not in :data:`~vassi.optimization.AGGREGATOR_PRESETS`.
        ValueError: If the window size is even or negative, or the number of
            slices is less than 1.
        ValueError: If ``aggregations`` is empty, or has an unknown entry or
            a quantile outside ``[0, 1]``.

    Example:
        >>> from vassi.doc_fixtures.optimization import params_pipeline_one_trial
        >>> from vassi.optimization import with_aggregator
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> kernel = Point("actor", 1).flatten().compile()
        >>> kernel.num_features
        2
        >>> with_aggregator(kernel, params_pipeline_one_trial()).num_features
        6

    Note:
        ``base_kernel`` has to be a temporal
        :class:`~vassi.postural_features.kernel.Kernel`. A
        :term:`static kernel <Static kernel>`, which computes features from
        input without a time axis, does not have timestamps to aggregate
        over. Use it in the extractor without this function.
    """
    if (
        not params.use_sliding_window_features
        or params.params_feature_aggregator is None
    ):
        return base_kernel
    agg_params = params.params_feature_aggregator
    n = agg_params.num_slices_per_window
    slices: list[tuple[float, float]] = [
        (start / n, stop / n) for start, stop in pairwise(range(n + 1))
    ]
    if aggregations is None:
        preset = agg_params.aggregator_preset
        if preset not in AGGREGATOR_PRESETS:
            presets = ", ".join(repr(name) for name in AGGREGATOR_PRESETS)
            msg = (
                f"no preset {preset!r}; the presets are {presets}. For other"
                " aggregations, pass aggregations to with_aggregator."
            )
            raise KeyError(msg)
        aggregations = AGGREGATOR_PRESETS[preset]
    aggregator = WindowAggregator(agg_params.window_size, aggregations, slices=slices)
    return WindowedKernel(base_kernel, aggregator)


type SamplingFn = protocols.SamplingFn[AnnotatedDataset, BaseExtractor, CategoryConfig]
"""Function that draws the training samples of a fold from its train side.

It is a :class:`vassi.containers.protocols.SamplingFn` for an annotated
dataset, an extractor and a category configuration. It has to accept every
:class:`~vassi.containers.sampling.BaseExtractor`.
"""


_AnySamplingFn = (
    SamplingFn
    | MultiTargetSamplingFn[MultiTargetDataset, BaseExtractor, CategoryConfig]
)

Predicted = AnnotatedPredictedDataset | PredictedMultiTargetDataset

DatasetFactory = Callable[[], AnnotatedDataset | MultiTargetDataset]


def as_dataset_factory(
    dataset: AnnotatedDataset | MultiTargetDataset | DatasetFactory, *, n_jobs: int
) -> DatasetFactory:
    """Return a function that returns the dataset in every process of a call.

    Raises:
        TypeError: If worker processes need a function and ``dataset`` is not one.
        TypeError: If ``dataset`` is neither an annotated dataset nor a function.
    """
    if isinstance(dataset, AnnotatedDataset | MultiTargetDataset):
        if n_jobs > 1:
            msg = (
                "dataset is an annotated dataset, which cannot be sent to a worker "
                "process. With n_jobs above 1, each worker loads the data itself. "
                "Define a function for it at the top level of the script, and pass the "
                "function in place of the dataset:\n\n"
                "    def load_dataset():\n"
                "        return Dataset.from_file(...).with_annotations(...)\n"
            )
            raise TypeError(msg)
        return lambda: dataset
    if not callable(dataset):
        msg = (  # pyright: ignore[reportUnreachable]
            "dataset has to be an annotated dataset or a function that returns one, "
            f"got {type(dataset).__name__}"
        )
        raise TypeError(msg)
    return dataset


class SamplingFnFactory(Protocol):
    """Function that builds the sampling function of a trial from its parameters.

    :class:`~vassi.optimization.KFoldExperiment` calls it once per trial with
    ``params``. The number of samples per category, ``min_per_stratum`` and other
    settings of the sampling can therefore be part of the search. The sampling
    function gets the ``random_state`` of each fold directly from
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`. This
    factory does not have to pass a seed. For a sampling function that does not
    use the parameters, see :func:`~vassi.optimization.as_factory`. For a dataset
    with several :term:`targets <Target>`, return a
    :class:`~vassi.containers.protocols.MultiTargetSamplingFn`.
    """

    def __call__(
        self, params: ParamsPipeline
    ) -> (
        SamplingFn
        | MultiTargetSamplingFn[MultiTargetDataset, BaseExtractor, CategoryConfig]
    ):
        """Build the sampling function of one trial.

        Args:
            params: The pipeline parameters of the trial.

        Returns:
            The sampling function, which draws the training samples of every
            fold of the trial.
        """
        ...


@final
@dataclass(frozen=True, slots=True)
class RunResult:
    """The score of a trial and, if requested, its metrics.

    Attributes:
        score: The value that the search maximizes.
        metrics: The scores that the ``metrics_collector`` returned, by stage
            and then by level. Empty without a collector. The search does not
            use them to choose parameters.
        postprocessing_option: The entry of ``postprocessing_options`` that the
            score and the metrics belong to, or ``None`` without options.
    """

    score: float
    metrics: MetricsTree[Stage] = field(default_factory=dict)
    postprocessing_option: Mapping[str, object] | None = None


class _Postprocessed(NamedTuple):
    """The result of one postprocessing option."""

    option: Mapping[str, object] | None
    score: float
    stages: Mapping[Stage, Predicted]


def _made_up_predictions(
    dataset: AnnotatedDataset | MultiTargetDataset, drawn: object
) -> Predicted | None:
    """Give a dataset random probabilities for the categories of a draw.

    The numbers are the same in every call. The result is ``None`` if ``drawn``
    does not have a :class:`CategoryConfig` for each target of ``dataset``, in the
    same order.
    """
    generator = np.random.default_rng(0)

    def probabilities(config: CategoryConfig) -> npt.NDArray[np.float64]:
        values = generator.random((dataset.num_samples, len(config.categories)))
        return values / values.sum(axis=1, keepdims=True)

    match dataset, drawn:
        case AnnotatedDataset(), (_, _, CategoryConfig() as config):
            return dataset.with_predictions(
                probabilities(config), category_config=config
            )
        case MultiTargetDataset(), (_, _, Mapping() as drawn_configs):
            configs = {
                name: config
                for name, config in drawn_configs.items()
                if isinstance(name, str) and isinstance(config, CategoryConfig)
            }
            if list(configs) != list(dataset.category_configs):
                return None
            return dataset.with_predictions(
                {name: probabilities(config) for name, config in configs.items()},
                category_config=configs,
            )
        case _:
            return None


def _named_in_errors(
    argument: str,
    function: Callable[..., object],
    option: Mapping[str, object] | None,
    *,
    test_run: bool,
) -> AbstractContextManager[None]:
    """Add a function and its option to an error that it raises in a test run."""
    if not test_run:
        return nullcontext()
    name = getattr(function, "__name__", type(function).__name__)
    with_option = "" if option is None else f" with the option {option!r}"
    note = (
        f"raised by {argument} {name!r}{with_option} in a test run with made-up "
        "probabilities, before the first model was fitted"
    )
    return noted(note)


@final
class KFoldExperiment:
    """One trial of a search, run as a k-fold cross-validation.

    ``extractor_factory`` and ``sampling_function_factory`` are each called once
    per trial with ``params``. The size of the sliding window, the number of
    samples per category and similar settings can therefore be part of the search.
    If one of the two functions takes further arguments, set them with
    :class:`functools.partial`. For a sampling function that does not use the
    parameters, :func:`~vassi.optimization.as_factory` makes the factory.

    The sampling function does not receive ``params``.
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` calls it for
    each fold and passes the ``random_state`` of the fold. The postprocessing
    function is called by :meth:`~vassi.optimization.KFoldExperiment.run` and
    receives ``params``.

    :meth:`~vassi.optimization.KFoldExperiment.run` uses two fields of ``params``
    itself. :attr:`~vassi.optimization.ParamsPipeline.params_classifier` contains
    the keyword arguments of the classifier.
    :attr:`~vassi.optimization.ParamsPipeline.balance_sample_weights` is passed to
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` unchanged.
    You have to set this field, and the default of ``k_fold_predict``, ``True``,
    is not used. The other fields are for the functions that receive ``params``.
    :func:`~vassi.optimization.with_aggregator` reads
    :attr:`~vassi.optimization.ParamsPipeline.use_sliding_window_features` and
    :attr:`~vassi.optimization.ParamsPipeline.params_feature_aggregator`, and
    :func:`~vassi.optimization.default_category_postprocessing` reads
    :attr:`~vassi.optimization.ParamsPipeline.params_category_output`.

    The dataset can have several :term:`targets <Target>`. The trial then needs a
    :class:`~vassi.containers.protocols.MultiTargetClassifier` and a
    :class:`~vassi.containers.protocols.MultiTargetSamplingFn`. The functions for
    the postprocessing, the score and the metrics receive a
    :class:`~vassi.containers.multi_target.PredictedMultiTargetDataset` in place
    of an :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`. A type
    checker does not report a function that takes the other one of the two.

    :meth:`~vassi.optimization.KFoldExperiment.run` calls the functions for the
    postprocessing, the score and the metrics one more time, in a test run before
    the first model is trained. They then receive random probabilities for all
    timestamps of the dataset, once for each entry of ``postprocessing_options``. If
    one of them raises an error, a note of the exception names the function and the
    option. A score has to be a number, which can be ``nan``, and metrics have to be
    a :class:`~vassi.optimization.MetricsTree`. Other results are errors too.

    The test run does not change the result of the trial, unless one of these
    functions uses the global random numbers of numpy or keeps a state between its
    calls. If a function stores or writes its results, some of them come from the
    random probabilities.

    To record metrics, pass a ``metrics_collector``. It receives every stage that
    the postprocessing function reports, and the result contains its scores next to
    the value for the search. If the function does not accept ``on_stage``, the
    collector receives its result as the stage ``thresholded``. The default is
    ``None``. The postprocessing function is then called without ``on_stage``, and
    only the value for the search is computed.

    A collector that evaluates each fold, such as
    :class:`~vassi.optimization.MetricsSpec` with ``per_fold`` set, computes the
    folds again from the arguments of the run. This is not possible without a seed.
    With ``random_state=None``, the constructor therefore raises an error for such a
    :class:`~vassi.optimization.MetricsSpec`. It cannot check a collector that you
    wrote yourself. If that one needs a seed, its error comes in the test run.

    Example:
        >>> from sklearn.dummy import DummyClassifier
        >>> from vassi.containers.protocols import ensure_valid_classifier
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> from vassi.doc_fixtures.optimization import (
        ...     extractor_factory_keypoints,
        ...     params_pipeline_one_trial,
        ...     sampling_function_by_categories,
        ... )
        >>> from vassi.optimization import (
        ...     KFoldExperiment,
        ...     as_factory,
        ...     macro_f1_timestamp,
        ... )
        >>> experiment = KFoldExperiment(
        ...     params=params_pipeline_one_trial(),
        ...     dataset=annotated_dataset_two_cages(),
        ...     extractor_factory=extractor_factory_keypoints(),
        ...     classifier_cls=ensure_valid_classifier(DummyClassifier),
        ...     k=2,
        ...     sampling_function_factory=as_factory(sampling_function_by_categories()),
        ...     scoring_function=macro_f1_timestamp,
        ...     random_state=0,
        ... )
        >>> experiment.params.use_sliding_window_features
        True
    """

    def __init__(
        self,
        *,
        params: ParamsPipeline,
        dataset: AnnotatedDataset | MultiTargetDataset,
        extractor_factory: ExtractorFactory,
        classifier_cls: type[Classifier] | type[MultiTargetClassifier],
        k: int,
        sampling_function_factory: SamplingFnFactory,
        scoring_function: Callable[[AnnotatedPredictedDataset], float]
        | Callable[[PredictedMultiTargetDataset], float],
        postprocessing_function: PostprocessingFn
        | Callable[
            ..., AnnotatedPredictedDataset | PredictedMultiTargetDataset
        ] = without_postprocessing,
        postprocessing_options: Sequence[Mapping[str, object]] | None = None,
        metrics_collector: MetricsCollector
        | Callable[[Mapping[Stage, PredictedMultiTargetDataset]], MetricsTree[Stage]]
        | None = None,
        categories: list[str] | Mapping[str, Iterable[str]] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: np.random.Generator | int | None = None,
    ):
        """Set up one trial.

        Args:
            params: The pipeline parameters of the trial. Both factories and
                the postprocessing function receive them.
            dataset: The annotated dataset for the cross-validation, with one
                target or with several.
            extractor_factory: Function that builds the feature extractor of
                the trial.
            classifier_cls: Class of the classifier. One instance is created
                per trial from ``params.params_classifier``, and
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`
                fits a fresh copy of it in each fold.
            k: Number of folds. At least 2 and at most the number of actors in
                the dataset, or of blocks with ``group_by``.
            sampling_function_factory: Function that builds the sampling
                function of the trial.
            scoring_function: Function that computes a value from the
                postprocessed predictions. The search maximizes this value.
            postprocessing_function: Function that converts the probabilities
                from the cross-validation into the predictions that are evaluated.
                :class:`~vassi.optimization.PostprocessingFn` describes how it
                can report its stages to a ``metrics_collector``. Defaults to
                :func:`~vassi.optimization.without_postprocessing`, which only
                discretizes the probabilities.
            postprocessing_options: Keyword arguments for the
                ``postprocessing_function``, one mapping for each option to
                compare, for example ``[{"threshold": 0.3}, {"threshold": 0.5}]``.
                The function is called once per option, with these arguments in
                addition to ``params``, and each result is evaluated. The run keeps
                the option with the highest score, or the first of several with
                the same score. ``nan`` is lower than any number. The metrics are
                computed only for this option. Defaults to ``None``, which calls
                the function once without further arguments.
            metrics_collector: Function that computes the metrics from the
                reported stages, such as a
                :class:`~vassi.optimization.MetricsSpec`. Defaults to ``None``,
                which leaves :attr:`~vassi.optimization.RunResult.metrics`
                empty.
            categories: The :term:`categories <Category>` that every fold must
                have. For several :term:`targets <Target>`, a mapping from a
                target to its categories, and a target that is left out is not
                checked. Pass it if some categories occur for too few actors.
                Defaults to ``None``, which requires every category.
            group_by: Blocks of actors that the folds keep together, as one of
                the :mod:`~vassi.containers.scoping.grouping_scope` classes for
                actors, recipients, dyads or groups. Pass it if one animal is
                tracked in several groups. With a
                :class:`~vassi.containers.sampling.NeighborExtractor`, only a
                :class:`~vassi.containers.scoping.grouping_scope.Group` keeps an
                actor and its neighbors in one fold. The scope has to assign
                every actor of the dataset to a block and to give at least ``k``
                blocks, because blocks are not divided. Otherwise
                :meth:`~vassi.optimization.KFoldExperiment.run` raises an
                error. With ``k`` blocks, each block is a fold. The folds are
                then the same for every ``random_state``, but their numbers can
                differ. Defaults to ``None``, which assigns each actor
                separately.
            random_state: Seed for the folds, the draw of the training samples and
                the classifiers. A
                :class:`np.random.Generator <numpy.random.Generator>` is converted
                to one integer seed here. The numbers that it draws later stay the
                same. Defaults to ``None``, which gives other folds and samples in
                each run. The trial can then not be reproduced.

        Raises:
            ValueError: If ``random_state`` is ``None`` and
                ``metrics_collector`` is a
                :class:`~vassi.optimization.MetricsSpec` with ``per_fold`` set.
            ValueError: If ``random_state`` is an int outside
                ``[0, 2**32)``.
            ValueError: If ``postprocessing_options`` is empty, or contains
                ``params`` or ``on_stage``, or if ``postprocessing_function`` is
                :func:`~vassi.optimization.without_postprocessing`, which does
                not use options.
            TypeError: If ``postprocessing_options`` is not a sequence of
                mappings, or the names in ``categories`` are a single string.
        """
        # A MetricsSpec with per_fold needs a seed to compute the folds
        # again. Other collectors do not state whether they need one.
        if isinstance(metrics_collector, MetricsSpec) and metrics_collector.per_fold:
            require_fold_seed(random_state)
        self._params: ParamsPipeline = params
        self._dataset: AnnotatedDataset | MultiTargetDataset = dataset
        self._extractor_factory: ExtractorFactory = extractor_factory
        self._classifier_cls: type[Classifier] | type[MultiTargetClassifier] = (
            classifier_cls
        )
        self._k: int = k
        self._sampling_function_factory: SamplingFnFactory = sampling_function_factory
        # The dataset has one target or several. The declared types do not say
        # which of the two a function takes.
        self._scoring_function: Callable[..., float] = scoring_function
        self._postprocessing_function: Callable[..., Predicted] = (
            postprocessing_function
        )
        self._postprocessing_options: list[dict[str, object]] | None = (
            checked_postprocessing_options(
                postprocessing_options, postprocessing_function
            )
        )
        self._metrics_collector: Callable[..., MetricsTree[Stage]] | None = (
            metrics_collector
        )
        self._categories: list[str] | dict[str, list[str]] | None = required_categories(
            categories
        )
        self._group_by = group_by
        # to_int_seed derives an integer from a Generator without changing the
        # numbers that it draws later. For an int outside [0, 2**32), it raises
        # an error. None is kept, and every run is different.
        if random_state is not None:
            random_state = to_int_seed(random_state)
        # A Generator has been converted above.
        self._random_state: int | None = random_state

    @property
    def params(self) -> ParamsPipeline:
        """The pipeline parameters of the trial."""
        return self._params

    def run(self) -> RunResult:
        """Run the cross-validation and evaluate its predictions.

        :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` runs
        the cross-validation. Its page describes the errors for the folds and the
        drawn samples in more detail.

        Returns:
            The value for the search, the metrics and the postprocessing option
            that they belong to. Without a collector, the metrics are empty.

        Raises:
            ValueError: If ``k`` is less than 2 or larger than the number of
                actors.
            ValueError: If ``group_by`` does not assign every actor to a block,
                or gives fewer than ``k`` blocks.
            ValueError: If the actors, or the blocks of ``group_by``, cannot be
                divided so that every required category is in every fold and in
                the data outside it. ``categories`` lists the required ones. By
                default, all categories of the dataset's configuration are
                required.
            ValueError: If the samples drawn for a fold lack a category of the
                configuration that the sampling function returned, or have a
                category code that is not in it.
            ValueError: If a function passed as ``balance_sample_weights``
                returns another number of weights than there are samples in the
                draw.

        Example:
            >>> from vassi.doc_fixtures.optimization import k_fold_experiment_two_cages
            >>> # Use more folds and samples for real data.
            >>> result = k_fold_experiment_two_cages().run()
            >>> round(result.score, 4)
            0.5608
            >>> result.metrics
            {}
        """
        return self._run(test_functions=True)

    def _run(self, *, test_functions: bool) -> RunResult:
        """Run the trial, with or without a test run of the functions.

        A search needs the test run only once in each of its processes.
        """
        return self._evaluate(
            self._predict(self._test_functions if test_functions else None),
            self._postprocessing_options or [None],
            test_run=False,
        )

    def _predict(self, test: Callable[[Predicted], object] | None) -> Predicted:
        """Return the probabilities of the cross-validation.

        Before the first model is fitted, ``test`` is called with made-up ones.
        """
        extractor = self._extractor_factory(self._params)
        sampling_function = self._sampling_function_factory(self._params)
        cls_kwargs: dict[str, object] = (
            self._params.params_classifier.to_dict()
            if self._params.params_classifier is not None
            else {}
        )
        classifier = self._classifier_cls(**cls_kwargs)
        # The method takes the same arguments for one target and for several.
        cross_predict = cast("Callable[..., Predicted]", self._dataset.k_fold_predict)
        return cross_predict(
            self._k,
            classifier,
            extractor,
            sampling_function
            if test is None
            else self._with_test_run(sampling_function, test),
            categories=self._categories,
            group_by=self._group_by,
            balance_sample_weights=self._params.balance_sample_weights,
            random_state=self._random_state,
        )

    def _test_functions(self, made_up: Predicted) -> None:
        """Postprocess and evaluate predictions with every option."""
        for option in self._postprocessing_options or [None]:
            _ = self._evaluate(made_up, [option], test_run=True)

    def _with_test_run(
        self,
        sampling_function: Callable[..., object],
        test: Callable[[Predicted], object],
    ) -> Callable[..., object]:
        """Return a sampling function that is followed by a test run once.

        The categories of the predictions are those of the first draw. The
        functions for the predictions can therefore run only after it.
        """
        tested = False

        def draw(
            dataset: object, extractor: object, /, *, random_state: int | None
        ) -> object:
            nonlocal tested
            drawn = sampling_function(dataset, extractor, random_state=random_state)
            if not tested:
                tested = True
                predicted = _made_up_predictions(self._dataset, drawn)
                # Without them, k_fold_predict refuses the draw, or the draw has
                # (dtype, background) pairs in place of the configurations.
                if predicted is not None:
                    _ = test(predicted)
            return drawn

        return draw

    def _evaluate(
        self,
        predicted: Predicted,
        options: Sequence[Mapping[str, object] | None],
        *,
        test_run: bool,
    ) -> RunResult:
        """Return the score of the best option, and the metrics of its stages."""
        best = self._postprocess(predicted, options[0], test_run=test_run)
        for option in options[1:]:
            other = self._postprocess(predicted, option, test_run=test_run)
            if beats(other.score, best.score):
                best = other
        collect = self._metrics_collector
        if collect is None:
            return RunResult(score=best.score, postprocessing_option=best.option)
        with _named_in_errors(
            "metrics_collector", collect, best.option, test_run=test_run
        ):
            metrics = collect(
                best.stages,
                k=self._k,
                random_state=self._random_state,
                categories=self._categories,
                group_by=self._group_by,
            )
            if test_run:
                # A search stores the metrics of a trial in this form.
                _ = metrics_to_user_attr(metrics or {})
        return RunResult(
            score=best.score, metrics=metrics, postprocessing_option=best.option
        )

    def _postprocess(
        self,
        predicted: Predicted,
        option: Mapping[str, object] | None,
        *,
        test_run: bool,
    ) -> _Postprocessed:
        """Postprocess and evaluate predictions with one option."""
        stages: dict[Stage, Predicted] = {}

        def capture(stage: Stage, staged: Predicted, /) -> None:
            stages[stage] = staged

        postprocess = self._postprocessing_function
        score_function = self._scoring_function
        collected = self._metrics_collector is not None
        reported = collected and accepts_on_stage(postprocess)
        reporting = {"on_stage": capture} if reported else {}
        with _named_in_errors(
            "postprocessing_function", postprocess, option, test_run=test_run
        ):
            result = postprocess(
                predicted, params=self._params, **reporting, **(option or {})
            )
        if collected and not reported:
            capture(RESULT_STAGE, result)
        with _named_in_errors(
            "scoring_function", score_function, option, test_run=test_run
        ):
            score = score_function(result)
            if test_run:
                # Optuna records a trial as failed if its value is not a number.
                _ = float(score)
        return _Postprocessed(option=option, score=score, stages=stages)


@dataclass(frozen=True, kw_only=True)
class ExperimentSpec:
    """The arguments that several cross-validations have in common.

    They differ in the parameters and the seed. The class is defined at the top
    level of the module, because a worker process can unpickle only such a class.
    """

    extractor_factory: ExtractorFactory
    classifier_cls: type[Classifier] | type[MultiTargetClassifier]
    sampling_function_factory: SamplingFnFactory
    postprocessing_function: PostprocessingFn | Callable[..., Predicted]
    postprocessing_options: list[dict[str, Json]] | None
    scoring_function: ScoringFn | Callable[[PredictedMultiTargetDataset], float]
    metrics_collector: (
        MetricsCollector
        | Callable[[Mapping[Stage, PredictedMultiTargetDataset]], MetricsTree[Stage]]
        | None
    )
    k: int
    categories: list[str] | dict[str, list[str]] | None
    group_by: GroupingScope | None

    def experiment(
        self,
        params: ParamsPipeline,
        dataset: AnnotatedDataset | MultiTargetDataset,
        random_state: int,
    ) -> KFoldExperiment:
        """Return the cross-validation of one set of parameters with one seed."""
        return KFoldExperiment(
            params=params,
            dataset=dataset,
            extractor_factory=self.extractor_factory,
            classifier_cls=self.classifier_cls,
            k=self.k,
            sampling_function_factory=self.sampling_function_factory,
            postprocessing_function=self.postprocessing_function,
            postprocessing_options=self.postprocessing_options,
            scoring_function=self.scoring_function,
            metrics_collector=self.metrics_collector,
            categories=self.categories,
            group_by=self.group_by,
            random_state=random_state,
        )


@final
@dataclass(frozen=True)
class _ConstantSamplingFnFactory:
    """Factory that returns the same sampling function for every trial.

    It is a class at the top level of the module, because worker processes
    import it by its name. A function that is defined inside another function
    cannot be pickled.
    """

    sampling_function: _AnySamplingFn

    def __call__(self, params: ParamsPipeline) -> _AnySamplingFn:
        del params
        return self.sampling_function


def as_factory(
    sampling_function: SamplingFn
    | MultiTargetSamplingFn[MultiTargetDataset, BaseExtractor, CategoryConfig],
) -> SamplingFnFactory:
    """Make a factory from a sampling function that does not use the parameters.

    A search calls a factory with the parameters of each trial to get the
    sampling function. The number of samples per category and similar settings
    can then be part of the search. If your sampling function does not use the
    parameters, you do not have to write a factory. The one that is returned here
    ignores ``params`` and gives the same sampling function for every trial. The
    sampling function still receives the ``random_state`` of each fold from
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`. If it
    draws with this seed, the draws can be reproduced.

    Pass the result as the ``sampling_function_factory`` argument of
    :func:`~vassi.optimization.run_optuna_hyperparameter_search` or of
    :class:`~vassi.optimization.KFoldExperiment`.

    Args:
        sampling_function: Function that draws the training samples of a fold from
            its train side, for one :term:`target <Target>` or for several. It is
            called once per fold, with the ``random_state`` of the fold.

    Returns:
        A factory that returns ``sampling_function`` for every trial.

    Example:
        >>> import dataclasses
        >>> from vassi.doc_fixtures.optimization import (
        ...     params_pipeline_one_trial,
        ...     sampling_function_by_categories,
        ... )
        >>> from vassi.optimization import as_factory
        >>> sampling_function = sampling_function_by_categories()
        >>> factory = as_factory(sampling_function)
        >>> params = params_pipeline_one_trial()
        >>> other = dataclasses.replace(params, use_sliding_window_features=False)
        >>> factory(params) is factory(other) is sampling_function
        True
    """
    return _ConstantSamplingFnFactory(sampling_function)
