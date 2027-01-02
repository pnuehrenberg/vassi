"""Example parts of a trial for the reference of :mod:`vassi.optimization`.

A trial is one set of parameters that a search tries. The functions build the
parts that a trial needs:

- :func:`~vassi.doc_fixtures.optimization.params_pipeline_one_trial` builds the
  parameters, a :class:`~vassi.optimization.ParamsPipeline`.
- :func:`~vassi.doc_fixtures.optimization.extractor_factory_keypoints` builds
  the :class:`~vassi.optimization.ExtractorFactory`, the function that creates
  the feature extractor of a trial.
- :func:`~vassi.doc_fixtures.optimization.sampling_function_by_categories`
  builds the :term:`sampling function <Sampling function>`, which draws the
  training :term:`samples <Sample>` of a fold, single timestamps of dyads.
- :func:`~vassi.doc_fixtures.optimization.k_fold_experiment_two_cages` combines
  them with a dataset into a :class:`~vassi.optimization.KFoldExperiment`, which
  runs the trial.

The dataset is
:func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`, with two
cages and two animals in each.

Every function has an example with the code that builds the same object. Copy
this code to start from the same objects in a script of your own. Each call
returns a new object with the same content. The functions do not read files.

Note:
    This module needs ``scikit-learn``, which is part of the extra
    ``classifiers`` of vassi. Install it with
    ``pip install "vassi[classifiers]"``. The classifier of the trials is
    ``sklearn.dummy.DummyClassifier``.
"""

from __future__ import annotations

from typing import override

import numpy as np
import numpy.typing as npt
from sklearn.dummy import DummyClassifier

from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.protocols import ensure_valid_classifier
from vassi.containers.sampling import BaseExtractor, KernelExtractor, Sampler
from vassi.doc_fixtures.containers import annotated_dataset_two_cages
from vassi.optimization import (
    ExtractorFactory,
    KFoldExperiment,
    ParameterSpace,
    Params,
    ParamsCategoryOutput,
    ParamsFeatureAggregator,
    ParamsPipeline,
    ParamsSmoothing,
    SamplingFn,
    as_factory,
    macro_f1_timestamp,
    with_aggregator,
)
from vassi.postural_features.expressions.temporal import Point

__all__ = [
    "extractor_factory_keypoints",
    "k_fold_experiment_two_cages",
    "params_pipeline_one_trial",
    "sampling_function_by_categories",
]


class _ClassifierParams(Params):
    """Parameters of the classifier, with the prediction strategy as the only one."""

    strategy: str

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Choose the prediction strategy."""
        _ = space.suggest_categorical("strategy", ["prior", "stratified"])


class _TrialParams(ParamsPipeline):
    """Pipeline parameters with the two switches that every pipeline has."""

    @override
    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        """Set the two switches, and choose the parameters of the classifier."""
        _ = space.suggest_bool("balance_sample_weights")
        _ = space.suggest_bool("use_sliding_window_features")
        space.assign("params_classifier", _ClassifierParams.init_from(space))


def params_pipeline_one_trial() -> ParamsPipeline:
    """Build the parameters of one trial.

    The parameters have these values:

    - The training samples are weighted, and every category has the same total
      weight.
    - The features are aggregated over a sliding window of three timestamps, by
      minimum, mean and maximum.
    - The classifier is created with ``strategy="stratified"``.
    - The probabilities of ``"approach"`` are smoothed with a moving average
      over three timestamps. The category is then predicted only if its
      probability is at least 0.6. The probabilities are not clipped to a range
      between two quantiles.

    :class:`~vassi.optimization.ParamsPipeline` is an abstract class. Write a
    subclass with the parameters of your classifier, as the example does.

    Returns:
        A new :class:`~vassi.optimization.ParamsPipeline` in which
        :attr:`~vassi.optimization.ParamsPipeline.params_classifier` has one
        field, and
        :attr:`~vassi.optimization.ParamsPipeline.params_category_output` has an
        entry for the only foreground category, ``"approach"``.

    Example:
        >>> from vassi.optimization import (
        ...     ParameterSpace,
        ...     Params,
        ...     ParamsCategoryOutput,
        ...     ParamsFeatureAggregator,
        ...     ParamsPipeline,
        ...     ParamsSmoothing,
        ... )
        >>> class ClassifierParams(Params):
        ...     strategy: str
        ...     @classmethod
        ...     def define(cls, space: ParameterSpace) -> None:
        ...         _ = space.suggest_categorical("strategy", ["prior", "stratified"])
        >>> class TrialParams(ParamsPipeline):
        ...     @classmethod
        ...     def define(cls, space: ParameterSpace) -> None:
        ...         _ = space.suggest_bool("balance_sample_weights")
        ...         _ = space.suggest_bool("use_sliding_window_features")
        ...         space.assign("params_classifier", ClassifierParams.init_from(space))
        >>> params = TrialParams(
        ...     balance_sample_weights=True,
        ...     use_sliding_window_features=True,
        ...     params_feature_aggregator=ParamsFeatureAggregator(
        ...         aggregator_preset="min_mean_max",
        ...         window_size=3,
        ...         num_slices_per_window=1,
        ...     ),
        ...     params_classifier=ClassifierParams(strategy="stratified"),
        ...     params_category_output={
        ...         "approach": ParamsCategoryOutput(
        ...             use_quantile_range_filter=False,
        ...             use_smoothing=True,
        ...             use_thresholding=True,
        ...             params_smoothing=ParamsSmoothing(
        ...                 sliding_metric="mean", window_size=3
        ...             ),
        ...             threshold=0.6,
        ...         )
        ...     },
        ... )
        >>> params.use_sliding_window_features
        True

    Note:
        The field ``strategy`` is an argument of
        ``sklearn.dummy.DummyClassifier``, the classifier in the examples. For
        your own pipeline, declare fields with the names of the arguments of
        your classifier.
    """
    return _TrialParams(
        balance_sample_weights=True,
        use_sliding_window_features=True,
        params_feature_aggregator=ParamsFeatureAggregator(
            aggregator_preset="min_mean_max",
            window_size=3,
            num_slices_per_window=1,
        ),
        params_classifier=_ClassifierParams(strategy="stratified"),
        params_category_output={
            "approach": ParamsCategoryOutput(
                use_quantile_range_filter=False,
                use_smoothing=True,
                use_thresholding=True,
                params_smoothing=ParamsSmoothing(sliding_metric="mean", window_size=3),
                threshold=0.6,
            )
        },
    )


def extractor_factory_keypoints() -> ExtractorFactory:
    """Build a function that creates the feature extractor of a trial.

    The extractor computes the x and y coordinates of the keypoint of the actor
    from the trajectory column ``keypoints``. The function compiles a
    :term:`kernel <Kernel>`, the compiled feature computation, for every trial.
    It then calls :func:`~vassi.optimization.with_aggregator`, which adds a
    sliding window if the parameters of the trial ask for one.

    With the parameters of
    :func:`~vassi.doc_fixtures.optimization.params_pipeline_one_trial`, the
    extractor has six features. These are the minimum, mean and maximum of each
    of the two coordinates over the window.

    Returns:
        A new :class:`~vassi.optimization.ExtractorFactory`. It takes the
        parameters of a trial and returns a
        :class:`~vassi.containers.sampling.KernelExtractor`.

    Example:
        >>> from vassi.containers.sampling import KernelExtractor
        >>> from vassi.optimization import ParamsPipeline, with_aggregator
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> def extractor_factory(params: ParamsPipeline) -> KernelExtractor:
        ...     kernel = Point("actor", 1).flatten().compile()
        ...     return KernelExtractor(
        ...         with_aggregator(kernel, params),
        ...         actor_sources={"keypoints": "actor"},
        ...     )
    """

    def extractor_factory(params: ParamsPipeline) -> KernelExtractor:
        kernel = Point("actor", 1).flatten().compile()
        return KernelExtractor(
            with_aggregator(kernel, params),
            actor_sources={"keypoints": "actor"},
        )

    return extractor_factory


def sampling_function_by_categories() -> SamplingFn:
    """Build a sampling function that draws four samples of each category.

    The sampling function draws four samples of ``"approach"`` and four of
    ``"background"`` from the training part of a fold. It calls
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories` and returns
    the tuple ``(features, labels, category_config)`` from it. The arguments are
    those that :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`
    passes. The seed of the fold is passed on to the draw, and the same seed
    gives the same samples.

    Returns:
        A new :term:`sampling function <Sampling function>`, a function that
        draws the training samples of a fold.

    Example:
        >>> import numpy as np
        >>> import numpy.typing as npt
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.containers.dataset import AnnotatedDataset
        >>> from vassi.containers.sampling import BaseExtractor, Sampler
        >>> def sampling_function(
        ...     dataset: AnnotatedDataset,
        ...     extractor: BaseExtractor,
        ...     /,
        ...     *,
        ...     random_state: int | None = None,
        ... ) -> tuple[
        ...     npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig
        ... ]:
        ...     (features, labels, config), _ = Sampler(dataset).sample_by_categories(
        ...         {"approach": 4, "background": 4},
        ...         extractor,
        ...         background="background",
        ...         random_state=random_state,
        ...     )
        ...     return features, labels, config
    """

    def sampling_function(
        dataset: AnnotatedDataset,
        extractor: BaseExtractor,
        /,
        *,
        random_state: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
        (features, labels, config), _ = Sampler(dataset).sample_by_categories(
            {"approach": 4, "background": 4},
            extractor,
            background="background",
            random_state=random_state,
        )
        return features, labels, config

    return sampling_function


def k_fold_experiment_two_cages() -> KFoldExperiment:
    """Build a cross-validation with two folds on the dataset of two cages.

    The dataset is
    :func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`. It has
    four actors, two animals in each of two cages, and each fold tests two of
    them. The parameters, the extractor and the sampling function come from the
    other functions of this module. The classifier is
    ``sklearn.dummy.DummyClassifier`` with the strategy from the parameters,
    which predicts at random and does not use the features. The probabilities
    are only discretized, and the smoothing and the threshold in the parameters
    are not used. The score is :data:`~vassi.optimization.macro_f1_timestamp`.

    With ``random_state=0``, the folds, the drawn samples and the score are the
    same in every run.

    Returns:
        A new :class:`~vassi.optimization.KFoldExperiment`. It does not have a
        metrics collector, and the :attr:`~vassi.optimization.RunResult.metrics`
        of its result are empty.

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
    """
    return KFoldExperiment(
        params=params_pipeline_one_trial(),
        dataset=annotated_dataset_two_cages(),
        extractor_factory=extractor_factory_keypoints(),
        classifier_cls=ensure_valid_classifier(DummyClassifier),
        k=2,
        sampling_function_factory=as_factory(sampling_function_by_categories()),
        scoring_function=macro_f1_timestamp,
        random_state=0,
    )
