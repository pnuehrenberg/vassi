"""Interfaces of the classifiers and functions that you pass to the containers.

An interface describes the methods of an object, or the arguments and the return
value of a function. The module contains:

- :class:`~vassi.containers.protocols.Classifier` describes a classifier for one set
  of categories. Many classifiers of ``scikit-learn`` have these methods, for
  example ``RandomForestClassifier``.
- :class:`~vassi.containers.protocols.SamplingFn` describes a function that
  draws the training :term:`samples <Sample>` of a classifier, single timestamps
  of individuals or dyads.
- :class:`~vassi.containers.protocols.WeightingFn` describes a function that
  computes one weight for each of these samples.
  :func:`~vassi.containers.protocols.per_category_weighting` creates such a
  function from a mapping with one weight per category.
- :class:`~vassi.containers.protocols.MultiTargetClassifier` and
  :class:`~vassi.containers.protocols.MultiTargetSamplingFn` describe the classifier
  and the sampling function for a
  :class:`~vassi.containers.multi_target.MultiTargetDataset`, which has several sets
  of categories.
- :func:`~vassi.containers.protocols.ensure_valid_classifier` checks a classifier
  before the training.
- :data:`~vassi.containers.protocols.OverlapPriority` is the type of the ``priority``
  argument of
  :meth:`~vassi.containers.dataset.PredictedDataset.clean_predictions` and
  :meth:`~vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions`,
  either the name of a built-in rule or a function that scores the predictions.

Start with :class:`~vassi.containers.protocols.SamplingFn`, because
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` and
:meth:`~vassi.containers.dataset.AnnotatedDataset.fit` need such a function.

:mod:`vassi.optimization` contains :class:`vassi.optimization.Classifier` too, and
:class:`vassi.optimization.SamplingFn`, the interface with the types of the
dataset, the extractor and the category configuration filled in.
:class:`~vassi.optimization.SharedTreesClassifier` and
:class:`~vassi.optimization.OneClassifierPerTarget` have the methods of
:class:`~vassi.containers.protocols.MultiTargetClassifier`.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import TYPE_CHECKING, Literal, Protocol, Self, cast, overload

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from ..tabular_intervals import QuantizedIntervalTable
    from . import CategoryConfig
else:
    from ..core import CategoryConfig, QuantizedIntervalTable

__all__ = [
    "Classifier",
    "MultiTargetClassifier",
    "MultiTargetSamplingFn",
    "OverlapPriority",
    "SamplingFn",
    "WeightingFn",
    "ensure_valid_classifier",
    "per_category_weighting",
]


class Classifier(Protocol):
    """Classifier for one set of categories.

    Many classifiers of ``scikit-learn`` have the four methods of this
    interface, for example ``RandomForestClassifier``. ``xgboost.XGBClassifier``
    has them too.

    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` fits one
    copy of the classifier per :term:`fold <Fold>`, one train/test split of the
    cross-validation.
    :meth:`AnnotatedDataset.fit <vassi.containers.dataset.AnnotatedDataset.fit>`
    fits one copy to the whole dataset. Both make the copy with
    ``sklearn.base.clone`` and set its ``random_state``. Every copy gets another
    seed. The seeds are derived from the ``random_state`` of the call, and the
    same integer gives the same seeds in every run. A seed that you set on the
    classifier yourself is replaced.

    A classifier of your own has to meet these conditions:

    - The parameters that ``get_params`` returns include ``random_state``.
      ``sklearn.pipeline.Pipeline`` does not have this parameter. Wrap a
      pipeline in a small classifier that takes ``random_state`` and passes it
      to the random step of the pipeline.
    - The constructor accepts all parameters that ``get_params(deep=False)``
      returns, under the same names, and stores them unchanged.
      ``sklearn.base.clone`` creates the copy from them.
    - ``fit`` sets the attribute ``classes_``. A classifier without the
      attribute counts as not fitted. The interface does not list it, because a
      classifier does not have it before ``fit``.

    ``k_fold_predict`` and ``AnnotatedDataset.fit`` check the first two
    conditions before they draw samples, and raise :exc:`TypeError` if one of
    them is not met. :func:`~vassi.containers.protocols.ensure_valid_classifier`
    makes the same checks. Some classifiers return ``random_state`` from
    ``get_params`` only after it was set. Both methods accept them, and
    ``ensure_valid_classifier`` raises an error until you set a seed.

    ``fit`` of the classifier is called once per copy with the
    :term:`samples <Sample>` that the sampling function drew, single timestamps
    with their features and labels. ``predict_proba`` is called once per
    element, an individual or a dyad, with one row per timestamp. If a
    classifier permutes, normalizes or calibrates its input samples, it
    therefore does this for each element separately.

    A method ``predict`` is not needed. The labels are computed from the
    probabilities with
    :meth:`~vassi.containers.dataset.PredictedDataset.discretize`.

    ``isinstance`` does not work with this class and raises :exc:`TypeError`. A
    strict type checker can reject a classifier that has all four methods.
    ``sklearn.tree.DecisionTreeClassifier`` and ``xgboost.XGBClassifier`` are
    examples, because the type annotations of their methods allow more types of
    results than those of this class. Pass such a classifier through
    :func:`~vassi.containers.protocols.ensure_valid_classifier`, which returns
    it with the type of this class.

    Example:
        >>> import numpy as np
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> from vassi.optimization import Classifier
        >>> model: Classifier = RandomForestClassifier(n_estimators=10)
        >>> features = np.zeros((8, 3))
        >>> labels = np.array([0, 1] * 4)
        >>> _ = model.fit(features, labels)
        >>> model.predict_proba(features).shape
        (8, 2)
    """

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int64],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Fit this classifier to the features of labeled samples and return it.

        ``k_fold_predict`` predicts with the object that this method returns,
        and ``AnnotatedDataset.fit`` returns this object. Both raise
        :exc:`ValueError` if the method returns ``None``.

        Args:
            X: Features as a :class:`np.float64 <numpy.float64>` array of shape
                ``(n_samples, n_features)``.
            y: Category codes as an :class:`np.int64 <numpy.int64>` array of
                length ``n_samples``. A
                :class:`~vassi.containers.protocols.SamplingFn` returns
                :class:`np.uint8 <numpy.uint8>` codes, which are converted
                before the call.
            sample_weight: One weight per sample, as a
                :class:`np.float64 <numpy.float64>` array of length
                ``n_samples``. With ``balance_sample_weights=False``, ``fit`` is
                called without this argument. A classifier whose ``fit`` does
                not accept it can only be used with this setting.
        """
        ...

    def predict_proba(
        self,
        X: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Return the probabilities of all categories for every sample.

        Args:
            X: Features as a :class:`np.float64 <numpy.float64>` array of shape
                ``(n_samples, n_features)``.

        Returns:
            An array of shape ``(n_samples, n_categories)``, with the columns in
            the order of the category codes. A
            :class:`np.float32 <numpy.float32>` array is accepted too and is
            converted to :class:`np.float64 <numpy.float64>`. An array of
            another element type or of another shape raises an error. If the
            columns are in another order, the predictions are wrong without an
            error.
        """
        ...

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the parameters of this classifier by name.

        ``deep`` needs a default value. The method is called without arguments
        and with ``deep=False``.

        Args:
            deep: When ``True``, include the parameters of nested classifiers.

        Returns:
            A mapping from name to value that includes ``random_state``.
            ``set_params`` accepts these names and values. The constructor has
            to accept the mapping for ``deep=False``.
        """
        ...

    def set_params(self, **kwargs: object) -> Self:
        """Change parameters of this classifier and return it.

        The method is called on a copy of the classifier, with the new
        ``random_state`` as the only argument. The return value is ignored, and
        the method therefore has to change the classifier itself. If the method
        ignores ``random_state`` without an error, every copy is trained with
        the ``random_state`` that the classifier was created with.

        Args:
            **kwargs: Parameter names and values, as in ``get_params``.
        """
        ...


class SamplingFn[DatasetT, ExtractorT, ConfigT](Protocol):
    """Function that draws training samples.

    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` calls it
    once per :term:`fold <Fold>`, one train/test split of the cross-validation,
    as ``sampling_fn(dataset, extractor, random_state=<seed of the fold>)``.
    ``dataset`` is the training part of the fold.
    :meth:`~vassi.containers.dataset.AnnotatedDataset.fit` calls it once with the
    whole dataset. The seed is an :class:`int` in ``[0, 2**32)``. Pass it to the
    draw to get the same samples again in another run.

    The dataset and the extractor are passed by position, and you can choose the
    names of these two arguments. ``random_state`` is passed by name and needs
    this name. You can give it a default value.

    The function returns a tuple of features, labels and configuration, which
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories` returns as
    the first of its two results. The features are a
    :class:`np.float64 <numpy.float64>` array with one row per drawn
    :term:`sample <Sample>`, a timestamp of an individual or a dyad. The labels
    are :class:`np.uint8 <numpy.uint8>` codes, one per sample. The
    configuration is the :class:`~vassi.containers.CategoryConfig` of these
    codes. The samples have to contain every category of the configuration, or
    both methods raise :exc:`ValueError`. Their examples contain such a
    function.

    The type parameters stand for the dataset, the extractor and the
    configuration, for example
    ``SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]``.
    """

    def __call__(
        self,
        dataset: DatasetT,
        extractor: ExtractorT,
        /,
        *,
        random_state: int | None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.uint8],
        ConfigT,
    ]: ...


class WeightingFn[ConfigT](Protocol):
    """Function that computes one weight for each training sample.

    Pass it as ``balance_sample_weights`` to
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` or
    :meth:`~vassi.containers.dataset.AnnotatedDataset.fit`. The first method
    calls it once per :term:`fold <Fold>`, one train/test split of the
    cross-validation, and the second method calls it once. The call is
    ``weighting_fn(labels, category_config=<configuration>)``. ``labels``
    contains the :class:`np.uint8 <numpy.uint8>` category codes of the
    :term:`samples <Sample>` that the sampling function drew, single timestamps
    of individuals or dyads, and ``category_config`` is the configuration of
    these codes. The methods with the same names of
    :class:`~vassi.containers.multi_target.MultiTargetDataset` call the function
    for each target separately, with the samples that have a label for this
    target.

    The labels are passed by position, and you can choose the name of this
    argument. ``category_config`` is passed by name and needs this name.

    The function returns a :class:`np.float64 <numpy.float64>` array with one
    weight per label, in the order of the labels. ``fit`` receives this array as
    ``sample_weight``.

    Use ``category_config`` to find the weight of a label by the name of its
    category. A code is the position of the category in
    ``category_config.categories``, and the length of this list is the number of
    categories. :func:`~vassi.containers.protocols.per_category_weighting`
    creates a function of this kind from one weight per category.

    The type parameter stands for the configuration, for example
    ``WeightingFn[CategoryConfig]``. It is the type that the
    :class:`~vassi.containers.protocols.SamplingFn` returns with the samples.
    """

    def __call__(
        self,
        labels: npt.NDArray[np.uint8],
        /,
        *,
        category_config: ConfigT,
    ) -> npt.NDArray[np.float64]: ...


class MultiTargetClassifier(Protocol):
    """Classifier that is trained on several targets at once.

    A :term:`target <Target>` is a set of exclusive categories with one
    background. The classifier has the methods of
    :class:`~vassi.containers.protocols.Classifier`, with one column of labels and one
    matrix of probabilities per target. ``fit`` has to set the attribute
    ``classes_``. In ``scikit-learn``, this is a list with the codes of each
    target. A classifier without the attribute counts as not fitted.

    :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict` fits one
    copy per fold, and :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit`
    fits one to the whole dataset. Both make the copy with
    ``sklearn.base.clone`` and set its ``random_state``. The parameters that
    ``get_params`` returns therefore have to include ``random_state``.

    Set the class attribute ``supports_unlabeled = True`` if ``fit`` accepts
    labels with NaN and one weight per label. Without this attribute, both
    methods need a label for every target in every drawn sample and the argument
    ``balance_sample_weights=False``. They raise :exc:`ValueError` otherwise.
    This applies to ``sklearn.ensemble.RandomForestClassifier``, which a strict
    type checker accepts only after a ``typing.cast`` to this class.

    ``isinstance`` does not work with this class and raises :exc:`TypeError`.
    """

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.float32],
        *,
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> Self:
        """Fit this classifier to the features of labeled samples and return it.

        Args:
            X: Features of shape ``(n_samples, n_features)``.
            y: Category codes of shape ``(n_samples, n_targets)``, with NaN where
                a target is :term:`unlabeled <Unlabeled>`, without a category.
                :meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`
                can also return :class:`np.uint8 <numpy.uint8>` codes. If you call
                ``fit`` with them and use a type checker, pass
                ``y.astype(np.float32)``.
            sample_weight: One weight per label, in the shape of ``y``, with 0
                where a target is unlabeled. With ``balance_sample_weights=False``,
                ``fit`` is called without this argument.
        """
        ...

    def predict_proba(
        self, X: npt.NDArray[np.float64]
    ) -> list[npt.NDArray[np.float64]]:
        """Return the probabilities of all categories of every target.

        Args:
            X: Features of shape ``(n_samples, n_features)``.

        Returns:
            One array of shape ``(n_samples, n_categories)`` per target, in the
            order of the columns of ``y``. The columns of an array are in the
            order of the category codes. If arrays of equal shape or the columns
            of an array are in another order, the predictions are wrong without
            an error.
        """
        ...

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return the parameters of this classifier by name.

        Args:
            deep: When ``True``, include the parameters of nested classifiers.

        Returns:
            A mapping from name to value that includes ``random_state``. The
            constructor has to accept the mapping for ``deep=False``.
        """
        ...

    def set_params(self, **kwargs: object) -> Self:
        """Change parameters of this classifier and return it.

        Args:
            **kwargs: Parameter names and values, as in ``get_params``.
        """
        ...


class MultiTargetSamplingFn[DatasetT, ExtractorT, ConfigT](Protocol):
    """Function that draws training samples for several targets.

    :meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict` calls it
    once per :term:`fold <Fold>`, one train/test split of the cross-validation,
    as ``sampling_fn(dataset, extractor, random_state=<seed of the fold>)``.
    ``dataset`` is the training part of the fold.
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.fit` calls it once with
    the whole dataset. The seed is an :class:`int` in ``[0, 2**32)``. Pass it to
    the draw to get the same samples again in another run.

    The function returns a tuple of features, labels and configurations, as
    :meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`
    does. The labels have one column per :term:`target <Target>`, a set of
    exclusive categories. They are :class:`np.uint8 <numpy.uint8>` codes, or
    :class:`np.float32 <numpy.float32>` with NaN where a target is
    :term:`unlabeled <Unlabeled>`, without a category. The configurations are a
    mapping from the name of each target to the
    :class:`~vassi.containers.CategoryConfig` of its codes. It has the targets in the
    order of the dataset.

    The type parameters stand for the dataset, the extractor and the
    configuration, for example
    ``MultiTargetSamplingFn[MultiTargetDataset, BaseExtractor, CategoryConfig]``.
    """

    def __call__(
        self,
        dataset: DatasetT,
        extractor: ExtractorT,
        /,
        *,
        random_state: int | None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.uint8 | np.float32],
        Mapping[str, ConfigT],
    ]: ...


type OverlapPriority = (
    Literal["mean_probability", "max_probability", "duration"]
    | Callable[
        [
            QuantizedIntervalTable,
            np.ndarray[tuple[int, int], np.dtype[np.float64]],
            np.ndarray[tuple[int], np.dtype[np.int64]],
            np.ndarray[tuple[int], np.dtype[np.uint8]],
            np.ndarray[tuple[int], np.dtype[np.int64]],
            Literal["bout", "interval"],
        ],
        np.ndarray[tuple[int], np.dtype[np.float64]],
    ]
)
"""Rule that ranks overlapping predictions, given as a name or a scoring function."""


def per_category_weighting(
    weights: Mapping[str, float],
) -> WeightingFn[CategoryConfig]:
    """Create a weighting function that gives every category a fixed weight.

    Each training sample gets the weight of its category. Use this function if
    you want to choose the ratio between the weights of the categories yourself.
    ``balance_sample_weights=True`` gives all categories the same total weight
    instead.

    The names in ``weights`` have to be those of the categories in the
    configuration that the sampling function returns. Every category needs a
    weight, and other names raise an error.

    Args:
        weights: Mapping from the name of each category to its weight, a finite
            number of at least 0.

    Returns:
        A function for the ``balance_sample_weights`` argument of
        :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` and
        :meth:`~vassi.containers.dataset.AnnotatedDataset.fit`.

    Raises:
        ValueError: If a weight is negative, infinite or not a number.
        ValueError: If ``weights`` has a name that is not a category in the
            configuration of the training samples. The returned function raises
            this error, because the configuration is not known before.
        ValueError: If a category in the configuration of the training samples
            does not have a weight. The returned function raises this error too.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.containers.protocols import per_category_weighting
        >>> weighting = per_category_weighting({"background": 1.0, "approach": 4.0})
        >>> config = CategoryConfig(["background", "approach"], "background")
        >>> weighting(np.array([0, 1, 1], dtype=np.uint8), category_config=config)
        array([1., 4., 4.])
    """
    for name, weight in weights.items():
        if not (math.isfinite(weight) and weight >= 0.0):
            allowed = "A weight is a finite number of at least 0."
            raise ValueError(f"weights[{name!r}] is {weight!r}. {allowed}")
    declared_weights = dict(weights)

    def weighting(
        labels: npt.NDArray[np.uint8],
        /,
        *,
        category_config: CategoryConfig,
    ) -> npt.NDArray[np.float64]:
        categories = category_config.categories
        undeclared = sorted(set(declared_weights) - set(categories))
        if undeclared:
            unknown = ", ".join(repr(name) for name in undeclared)
            declared = ", ".join(repr(name) for name in categories)
            known = f"The category configuration declares {declared}."
            raise ValueError(f"A weight was given for {unknown}. {known}")
        unweighted = [name for name in categories if name not in declared_weights]
        if unweighted:
            missing = ", ".join(repr(name) for name in unweighted)
            remedy = "Every declared category needs a weight."
            raise ValueError(f"No weight was given for {missing}. {remedy}")
        per_code = np.array(
            [declared_weights[name] for name in categories], dtype=np.float64
        )
        return per_code[labels]

    return weighting


_REQUIRED_CLASSIFIER_METHODS: tuple[str, ...] = (
    "fit",
    "predict_proba",
    "get_params",
    "set_params",
)

_RESEED_PARAMETER = "random_state"

_NAMED_PARAMETER_KINDS = frozenset(
    {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
)

_WRAP_ADVICE = (
    "The random_state of a classifier is set before every training. Wrap a "
    "classifier without this parameter, such as sklearn.pipeline.Pipeline, in one "
    "that takes random_state and passes it to the step that draws random numbers"
)

_COPY_ADVICE = (
    "Every trained model is a copy of the classifier. The constructor has to accept "
    "all values from get_params(deep=False) and to store them unchanged"
)

_COPY_HOOK = "__sklearn_clone__"

_COPY_HOOK_HOME = "sklearn.base"


def _declares_random_state(model_cls: type) -> bool:
    """Return whether the constructor of a class takes ``random_state``.

    ``get_params`` needs an instance. For a class, the signature of the
    constructor is read in its place. A constructor with ``**kwargs`` can pass
    ``random_state`` on to the constructor of a base class, which is then read
    as well. The search ends at the first constructor without ``**kwargs``. A
    subclass whose constructor does not take ``random_state`` is therefore
    rejected even if its base class does. ``get_params`` of such a subclass does
    not return the parameter either.

    By the convention of ``scikit-learn``, a constructor names all its
    parameters. A class that lists its parameters elsewhere is rejected here
    even if its instances accept a seed. Such a classifier has to be passed as
    an instance, whose ``get_params`` can be called.
    """
    for klass in model_cls.__mro__:
        initializer = klass.__dict__.get("__init__")
        if initializer is None:
            continue
        try:
            parameters = inspect.signature(initializer).parameters
        except (TypeError, ValueError):
            continue
        parameter = parameters.get(_RESEED_PARAMETER)
        if parameter is not None and parameter.kind in _NAMED_PARAMETER_KINDS:
            return True
        if not any(
            other.kind is inspect.Parameter.VAR_KEYWORD for other in parameters.values()
        ):
            return False
    return False


def _builds_its_own_copy(model_cls: type) -> bool:
    """Return whether a class defines how its instances are copied.

    ``sklearn.base.clone`` calls the method ``__sklearn_clone__`` of a
    classifier if there is one. Classifiers in the style of ``scikit-learn``
    inherit it from a base class in ``sklearn.base``, and this version creates
    the copy from the parameters. A version from any other class can copy in
    another way, and the check of the parameters does not apply to it.
    """
    for klass in model_cls.__mro__:
        if _COPY_HOOK in klass.__dict__:
            return klass.__module__ != _COPY_HOOK_HOME
    return False


def _nested_estimators(value: object) -> Iterator[object]:
    """Yield every estimator in the value of a parameter.

    ``sklearn.base.clone`` copies the values of the parameters before it creates
    the copy of the classifier. It also copies the elements of dicts, lists,
    tuples and sets, and an estimator in a list of named steps is found like one
    that is the value itself. A class is skipped, because ``clone`` uses it as
    it is.
    """
    if isinstance(value, dict):
        for item in cast("dict[object, object]", value).values():
            yield from _nested_estimators(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in cast("Collection[object]", value):
            yield from _nested_estimators(item)
    elif not isinstance(value, type) and hasattr(value, "get_params"):
        yield value


def _rebuild_failure(model: object) -> str | None:
    """Return why a classifier cannot be rebuilt from its parameters, or ``None``.

    The function follows the steps of ``sklearn.base.clone``. It first rebuilds
    every estimator among the parameters in the same way. It then calls the type
    of the classifier with the parameters that ``get_params(deep=False)``
    returns. ``get_params`` of the new object has to return the same objects
    again. It does not if the constructor leaves a parameter out or stores a
    changed version of it.

    The returned text is the reason in an error message. It contains the name of
    the class, and the name of the parameter or the error of the constructor.
    """
    if _builds_its_own_copy(type(model)):
        return None
    class_name = type(model).__name__
    parameters = cast(Classifier, model).get_params(deep=False)
    for name, value in parameters.items():
        for nested in _nested_estimators(value):
            failure = _rebuild_failure(nested)
            if failure is not None:
                return f"in its parameter {name!r}, {failure}"
    try:
        rebuilt = cast("Callable[..., object]", type(model))(**parameters)
    except Exception as error:
        return f"{class_name} cannot be created from the values of get_params: {error}"
    reported = cast(Classifier, rebuilt).get_params(deep=False)
    for name, value in parameters.items():
        if name not in reported:
            return f"a copy of {class_name} does not have {name!r}"
        if reported[name] is not value:
            return f"a copy of {class_name} has another object as {name!r}"
    return None


def _unusable(model: object, reason: str) -> TypeError:
    """Return the error for a classifier that cannot be copied and trained."""
    name = model.__name__ if isinstance(model, type) else type(model).__name__
    msg = (
        f"{name!r} cannot be used as a classifier, because {reason}. See "
        "vassi.containers.protocols.Classifier for all conditions."
    )
    return TypeError(msg)


# A class is an object too, and Pyright therefore reports that the two overloads
# overlap and return different types. This is intended. The function returns a
# class for a class and an instance for an instance.
@overload
def ensure_valid_classifier(model: type) -> type[Classifier]: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def ensure_valid_classifier(model: object) -> Classifier: ...
def ensure_valid_classifier(model: object) -> Classifier | type[Classifier]:
    """Check that copies of a classifier can be trained.

    The function returns the classifier unchanged, or raises an error that names
    the missing method or the problem with a parameter. It accepts an instance
    or a class. Both need the methods of
    :class:`~vassi.containers.protocols.Classifier` and the parameter
    ``random_state``, which is set before every training.

    For an instance, ``get_params()`` has to return ``random_state``. The
    instance is also created again from the parameters that
    ``get_params(deep=False)`` returns, as before every training.

    For a class, the constructor has to take ``random_state``. If it has
    ``**kwargs``, the constructor of the base class is checked as well. The
    function does not create an instance of the class. If the parameters of an
    instance cannot rebuild it, the error comes later, at the start of the
    training.

    A type checker accepts the result as a
    :class:`~vassi.containers.protocols.Classifier`. Without this function, a
    strict type checker rejects some classifiers, for example
    ``sklearn.tree.DecisionTreeClassifier`` and ``xgboost.XGBClassifier``. The
    type annotations of their methods allow more types of results than those of
    the interface. ``predict_proba`` of ``DecisionTreeClassifier`` can also
    return a list of arrays for several targets.

    Args:
        model: An instance of a classifier. If the instance is created later,
            pass the class, for example for the argument ``classifier_cls`` of
            :func:`~vassi.optimization.run_optuna_hyperparameter_search`.

    Returns:
        ``model`` itself. Its type for a type checker is
        :class:`~vassi.containers.protocols.Classifier` for an instance and
        ``type[Classifier]`` for a class.

    Raises:
        TypeError: If ``model`` does not have one of the methods ``fit``,
            ``predict_proba``, ``get_params`` and ``set_params``.
        TypeError: If ``model`` is a class and its constructor does not take
            ``random_state``.
        TypeError: If ``model`` is an instance and its ``get_params`` does not
            return ``random_state``.
        TypeError: If ``model`` is an instance that cannot be rebuilt from the
            parameters that its ``get_params`` returns.

    Example:
        >>> from sklearn.tree import DecisionTreeClassifier
        >>> from vassi.containers.protocols import ensure_valid_classifier
        >>> model = ensure_valid_classifier(DecisionTreeClassifier(max_depth=3))
        >>> model.get_params()["max_depth"]
        3
    """
    missing = [m for m in _REQUIRED_CLASSIFIER_METHODS if not hasattr(model, m)]
    if missing:
        noun = "method" if len(missing) == 1 else "methods"
        raise _unusable(model, f"it does not have the {noun} {', '.join(missing)}")
    if isinstance(model, type):
        if not _declares_random_state(model):
            reason = "random_state is not a named parameter of its constructor"
            raise _unusable(model, f"{reason}. {_WRAP_ADVICE}")
        return cast("type[Classifier]", model)
    classifier = cast(Classifier, model)
    if _RESEED_PARAMETER not in classifier.get_params():
        reason = (
            "its get_params does not return random_state. If its constructor takes "
            f"random_state, pass a value. {_WRAP_ADVICE}"
        )
        raise _unusable(model, reason)
    failure = _rebuild_failure(model)
    if failure is not None:
        raise _unusable(model, f"{failure}. {_COPY_ADVICE}")
    return classifier
