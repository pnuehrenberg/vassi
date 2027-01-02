"""Tracked individuals with their trajectories, annotations and predictions.

An :term:`individual <Individual>` is a single tracked subject. There are four
classes, one for each combination of annotations and predictions.
:class:`~vassi.containers.individual.Individual` has only the
:term:`trajectory <Trajectory>`, the time series of the animal.
:class:`~vassi.containers.individual.AnnotatedIndividual` also has annotations, the
ground-truth category of each :term:`timestamp <Timestamp>`.
:class:`~vassi.containers.individual.PredictedIndividual` has predictions, the
probability of each category at each timestamp.
:class:`~vassi.containers.individual.AnnotatedPredictedIndividual` has both, and
computes F1 scores and confusion matrices that compare the predictions with the
annotations.

The objects do not change after they are created.
:meth:`~vassi.containers.individual.Individual.with_annotations`,
:meth:`~vassi.containers.individual.Individual.with_predictions` and
:meth:`~vassi.containers.individual.Individual.predict` return a new object of the
class that has the added data.

Start with :class:`~vassi.containers.individual.Individual`, which shows how to create
an individual. :meth:`~vassi.containers.individual.Individual.with_annotations` adds
annotations from a table of intervals, and
:meth:`~vassi.containers.individual.Individual.with_predictions` adds the output of a
model. Most code does not create individuals one by one.
:meth:`Dataset.from_file <vassi.containers.dataset.Dataset.from_file>` loads all
animals of a file into a :term:`dataset <Dataset>`, a collection of groups. It
has the same methods, which then apply to all animals.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Literal, overload, override

import numpy as np

from ...columnar_store.dtype import CategoricalDType
from ...tabular_intervals import IntervalTable, QuantizedIntervalTable
from ...trajectory.trajectory import QuantizedTrajectoryView
from .. import CategoryConfig
from ..protocols import Classifier
from ..sampling import BaseExtractor

class Individual:
    """One tracked subject with its :term:`trajectory <Trajectory>`.

    The trajectory is the time series of the animal at consecutive whole-number
    :term:`timestamps <Timestamp>`, as returned by
    :meth:`TrajectoryView.quantize <vassi.trajectory.trajectory.TrajectoryView.quantize>`.
    Create an individual with ``Individual(trajectory)``. Annotations and
    predictions have one row for each timestamp of its
    :attr:`~vassi.containers.individual.Individual.trajectory`.

    :meth:`~vassi.containers.individual.Individual.with_annotations`,
    :meth:`~vassi.containers.individual.Individual.with_predictions` and
    :meth:`~vassi.containers.individual.Individual.predict` do not change the
    individual. They return a new object, an
    :class:`~vassi.containers.individual.AnnotatedIndividual`, a
    :class:`~vassi.containers.individual.PredictedIndividual` or an
    :class:`~vassi.containers.individual.AnnotatedPredictedIndividual`.

    ``print(individual)`` shows the name of the class and the number of
    timestamps, for example ``Individual(num_samples=8)``. Individuals are
    compared by identity. Two individuals that were created from the same
    trajectory are not equal.

    Example:
        >>> from vassi.containers.individual import Individual
        >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
        >>> individual = Individual(single_subject_trajectory(8).quantize())
        >>> individual
        Individual(num_samples=8)
        >>> individual.num_samples == len(individual.trajectory)
        True

    Note:
        Most code starts with a :term:`Dataset`, a collection of groups of
        animals.
        :meth:`Dataset.from_file <vassi.containers.dataset.Dataset.from_file>` with
        ``element_type="individual"`` creates the individuals of a whole file.
    """

    def __init__(self, trajectory: QuantizedTrajectoryView) -> None: ...
    @property
    def trajectory(self) -> QuantizedTrajectoryView:
        """Trajectory of this individual."""
        ...

    @property
    def num_samples(self) -> int:
        """Number of timestamps in the trajectory."""
        ...

    @overload
    def with_annotations(
        self: PredictedIndividual | AnnotatedPredictedIndividual,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedPredictedIndividual: ...
    @overload
    def with_annotations(
        self,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedIndividual:
        """Add annotations from a table of intervals.

        Each interval labels the timestamps from its start to its stop, both
        included. The part of an interval outside the timestamps of this
        individual is ignored. If this individual already has annotations, the
        new ones replace them.

        Args:
            observations: Interval table with the annotations. Besides the
                boundaries, it has a single column, the categorical column
                ``category``. The boundaries are timestamps of the trajectory,
                which are whole numbers.
                ``quantized, _ = table.quantize(timestep)`` converts times that
                are whole multiples of the timestep. Round other times yourself
                with ``np.round(seconds / timestep).astype(np.int64)``. Both
                need timestamp ``0`` to be at time 0. If it is not, subtract the
                time of timestamp ``0`` from the times first. For a trajectory
                whose timestamps were mapped to whole numbers, for example by
                :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`,
                this time is
                ``individual.trajectory.timestamp_transform.offset``, in the
                unit of the stored timestamps. Pass a
                :class:`~vassi.tabular_intervals.QuantizedIntervalTable`, or an
                :class:`~vassi.tabular_intervals.IntervalTable` whose float boundaries
                are all whole numbers.
            category_config: Categories of the column ``category``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``.
            gaps: Label of the timestamps outside all intervals. With the
                default ``"background"``, they get the background category. With
                ``"unlabeled"``, they do not have a category, and scores and
                draws by category leave them out. Use it if their behavior is
                not known, for example because only a part of the time was
                annotated. The time in which no behavior occurred then needs
                intervals of the background category.

        Returns:
            A new :class:`~vassi.containers.individual.AnnotatedIndividual`. If this
            individual has predictions, an
            :class:`~vassi.containers.individual.AnnotatedPredictedIndividual` that
            keeps them.

        Raises:
            ValueError: If ``observations`` does not have the column
                ``category``, or has another column besides it.
                :meth:`~vassi.tabular_intervals.IntervalTable.select_metadata_columns`
                returns a table with only the columns that you name.
            ValueError: If a boundary of an
                :class:`~vassi.tabular_intervals.IntervalTable` is not a whole number.
            ValueError: If two intervals overlap within the timestamps of this
                individual, even if they have the same category. An interval
                that starts at the stop of another one overlaps it, because both
                ends are included.
            ValueError: If the column ``category`` is not categorical, or does
                not have the categories of ``category_config`` in the same
                order.
            ValueError: If the background name of a pair is not one of its
                categories.
            ValueError: If ``gaps`` is neither ``"background"`` nor
                ``"unlabeled"``.
            ValueError: If ``gaps`` is ``"unlabeled"`` and ``category_config``
                has more than 255 categories.

        Example:
            >>> from vassi.containers import extract_observations
            >>> from vassi.doc_fixtures.containers import (
            ...     category_config_approach,
            ...     individual_one_actor,
            ... )
            >>> individual = individual_one_actor()
            >>> observations = extract_observations(individual, column="annotation")
            >>> config = category_config_approach()
            >>> annotated = individual.with_annotations(
            ...     observations, category_config=config
            ... )
            >>> annotated.num_samples_by_category()
            {'approach': 4, 'background': 4}
            >>> sparse = individual.with_annotations(
            ...     observations.slice(0, 1), category_config=config, gaps="unlabeled"
            ... )
            >>> sparse.num_samples_by_category()
            {'background': 2}

        Warning:
            Whole numbers in another unit, such as seconds, are read as
            timestamps and label the wrong ones without an error. If all
            intervals lie outside the timestamps of this individual, the method
            does not raise an error either. Every timestamp is then background,
            or unlabeled with ``gaps="unlabeled"``.

            If the table contains the annotations of several individuals, select
            the rows of this individual with
            :meth:`~vassi.tabular_intervals.IntervalTable.select_mask` before you
            remove the columns that name the individual. Otherwise, the
            intervals of the other individuals label this one, without an error
            unless two intervals overlap.

            With ``exclude``, :func:`~vassi.containers.extract_observations` leaves
            out the intervals of the given categories. With the default of
            ``gaps``, their timestamps become background. Pass
            ``gaps="unlabeled"`` to leave them without a label.
        """
        ...

    @overload
    def with_predictions(
        self: AnnotatedIndividual,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]],
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> AnnotatedPredictedIndividual: ...
    @overload
    def with_predictions(
        self,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]],
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> PredictedIndividual:
        """Add predicted probabilities, one row per timestamp.

        The result has probabilities and no predicted labels until you call
        :meth:`~vassi.containers.individual.PredictedIndividual.discretize` on it.
        Annotations are kept. If this individual already has predictions, the
        new ones replace them.

        Args:
            y_proba: Probabilities as an array of shape
                ``(num_samples, n_categories)`` with element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`. The rows are in the order
                of the timestamps, and the columns in the order of the
                categories in ``category_config``. Rows that do not sum to 1 are
                accepted and stay as they are.
            category_config: Categories of the columns of ``y_proba``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. They can differ from
                the categories of the annotations.

        Returns:
            A new :class:`~vassi.containers.individual.PredictedIndividual`. If this
            individual has annotations, an
            :class:`~vassi.containers.individual.AnnotatedPredictedIndividual` that
            keeps them.

        Raises:
            TypeError: If ``y_proba`` is not a numpy array of element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`.
            ValueError: If the shape of ``y_proba`` is not
                ``(num_samples, n_categories)``.
            ValueError: If ``y_proba`` contains ``NaN``, a negative value or an
                infinite value. The message names its row and category.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     category_config_approach,
            ...     individual_one_actor,
            ...     predicted_individual_one_actor,
            ... )
            >>> individual = individual_one_actor()
            >>> proba = predicted_individual_one_actor().y_proba
            >>> config = category_config_approach()
            >>> predicted = individual.with_predictions(proba, category_config=config)
            >>> predicted
            PredictedIndividual(num_samples=8)
        """
        ...

    @overload
    def predict(
        self: AnnotatedIndividual,
        model: Classifier,
        extractor: BaseExtractor,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> AnnotatedPredictedIndividual: ...
    @overload
    def predict(
        self,
        model: Classifier,
        extractor: BaseExtractor,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> PredictedIndividual:
        """Predict the probability of each category at each timestamp.

        ``extractor`` computes the features of this individual, and
        ``predict_proba`` of ``model`` computes the probabilities from them. The
        probabilities are stored in the same way as by
        :meth:`~vassi.containers.individual.Individual.with_predictions`.
        ``predict_proba`` is called once, with one row per timestamp. It is not
        called for an individual without timestamps. The result does not contain
        the model or the extractor.

        Args:
            model: Fitted classifier with the methods of
                :class:`~vassi.containers.protocols.Classifier` and the attribute
                ``classes_``.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. Its kernel can
                read ``recipient_sources`` only inside a
                :class:`~vassi.containers.sampling.NeighborExtractor`, because an
                individual does not have a recipient. For an individual that was
                created without a group, its additional and static sources are
                arrays or :class:`~vassi.containers.scoping.source_scope.Global`.
            category_config: Categories of the columns that ``predict_proba``
                returns, as a :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. Pass the configuration
                that came with the training labels. If it has the same number of
                categories in another order, the probabilities are assigned to
                the wrong categories without an error.

        Returns:
            A new :class:`~vassi.containers.individual.PredictedIndividual`. If this
            individual has annotations, an
            :class:`~vassi.containers.individual.AnnotatedPredictedIndividual` that
            keeps them.

        Raises:
            TypeError: If ``model`` is a class instead of an instance, or lacks
                one of the methods ``fit``, ``predict_proba`` and
                ``get_params``.
            ValueError: If ``model`` lacks the attribute ``classes_``, which a
                classifier gets when it is fitted.
            ValueError: If ``predict_proba`` does not return one row per
                timestamp and one column per category in ``category_config``.
            ValueError: If ``predict_proba`` returns ``NaN``.
            ValueError: If the kernel of ``extractor`` reads a source from
                ``recipient_sources``, or an array per recipient or dyad,
                outside a :class:`~vassi.containers.sampling.NeighborExtractor`.
            ValueError: If this individual was created without a group and
                ``extractor`` needs one. A
                :class:`~vassi.containers.sampling.NeighborExtractor` does, and so
                does an additional or static source in another scope than
                :class:`~vassi.containers.scoping.source_scope.Global`.
            ValueError: If an additional or static source of ``extractor`` is a
                :class:`source_scope.Group <vassi.containers.scoping.source_scope.Group>`.
                It needs a :class:`~vassi.containers.dataset.Dataset`.
            TypeError: If a key of an additional or static source contains a
                group id, for example ``(group_id, actor_id)``.
            KeyError: If ``extractor`` reads a column that the trajectory does
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit.

        Example:
            >>> import numpy as np
            >>> from sklearn.dummy import DummyClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     category_config_approach,
            ...     individual_one_actor,
            ...     keypoint_kernel_extractor,
            ... )
            >>> individual = individual_one_actor()
            >>> extractor = keypoint_kernel_extractor()
            >>> config = category_config_approach()
            >>> model = DummyClassifier(strategy="uniform").fit(
            ...     np.zeros((2, 2)), [0, 1]
            ... )
            >>> predicted = individual.predict(model, extractor, category_config=config)
            >>> predicted.y_proba.shape
            (8, 2)
        """
        ...

    def describe(self) -> list[dict[str, int | None]]:
        """List the intervals of equal labels.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category. The list treats a stretch without a label like
        an interval.

        Returns:
            A list with one dict per interval, in the order of the timestamps.
            ``"global_start"`` is the position of its first timestamp, counted
            from 0. ``"len"`` is its number of timestamps. ``"category_code"`` is
            the position of its category in the configuration of the annotations,
            or ``None`` for timestamps without a label. All timestamps of an
            individual without annotations have ``None``.

        Example:
            >>> from vassi.doc_fixtures.containers import individual_one_actor
            >>> individual = individual_one_actor()
            >>> individual.describe()
            [{'global_start': 0, 'len': 8, 'category_code': None}]
        """
        ...

    @override
    def __repr__(self) -> str: ...

class AnnotatedIndividual(Individual):
    """An :term:`individual <Individual>`, one tracked subject, with annotations.

    :meth:`~vassi.containers.individual.Individual.with_annotations` returns this
    class. The annotations are the ground truth that predictions are compared
    with. :attr:`~vassi.containers.individual.AnnotatedIndividual.y` has the category
    of each :term:`timestamp <Timestamp>` as a number, and
    :attr:`~vassi.containers.individual.AnnotatedIndividual.annotations` has the
    annotations as a table of intervals. The names of the categories are in
    :attr:`~vassi.containers.individual.AnnotatedIndividual.category_config`.

    :meth:`~vassi.containers.individual.Individual.with_predictions` and
    :meth:`~vassi.containers.individual.Individual.predict` keep the annotations and
    return an :class:`~vassi.containers.individual.AnnotatedPredictedIndividual`.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import individual_one_actor
        >>> individual = individual_one_actor()
        >>> annotations = extract_observations(individual, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = individual.with_annotations(
        ...     annotations, category_config=config
        ... )
        >>> annotated
        AnnotatedIndividual(num_samples=8)
        >>> annotated.num_samples_by_category()
        {'approach': 4, 'background': 4}
    """

    @property
    def y(self) -> np.ndarray[tuple[int], np.dtype[np.uint8 | np.float32]]:
        """Category code of each timestamp as a 1-D array.

        A code is the position of a category in the categories of
        :attr:`~vassi.containers.individual.AnnotatedIndividual.category_config`.

        The element type is :class:`np.uint8 <numpy.uint8>`. If this individual
        was annotated with ``gaps="unlabeled"``, it is
        :class:`np.float32 <numpy.float32>`, and unlabeled timestamps are
        ``NaN``. ``y[labeled].astype(np.uint8)``, with
        :attr:`~vassi.containers.individual.AnnotatedIndividual.labeled` as
        ``labeled``, gives the codes of the labeled timestamps.

        Warning:
            Select the labeled timestamps before you compare or convert the
            codes. For ``NaN``, ``y != code`` is ``True`` with every ``code``,
            and a conversion to :class:`np.uint8 <numpy.uint8>` can give the
            code of a category.
        """
        ...

    @property
    def labeled(self) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        """Boolean mask of the timestamps that have a label.

        All entries are ``True`` unless this individual was annotated with
        ``gaps="unlabeled"``.
        """
        ...

    @property
    def category_config(self) -> CategoryConfig:
        """Categories and background of the annotations."""
        ...

    @property
    def annotations(self) -> QuantizedIntervalTable:
        """Annotations as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category. Adjacent intervals of one category that you
        passed to :meth:`~vassi.containers.individual.Individual.with_annotations` are
        therefore joined into one row. The
        :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the column
        ``category``. Background intervals have rows too. Together, the rows
        cover all timestamps except the unlabeled ones.

        Warning:
            :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.aggregate` treats
            unlabeled timestamps as a gap. It puts the intervals before and
            after them into one :term:`bout <Bout>` if at most ``max_gap``
            timestamps lie between them.
        """
        ...

    def num_samples_by_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the annotated timestamps of each category.

        Unlabeled timestamps are not counted.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.num_samples_by_predicted_category`
        counts the predicted labels of an
        :class:`~vassi.containers.individual.AnnotatedPredictedIndividual`.

        Args:
            categories: Names of the categories to count. A category without
                annotated timestamps gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the annotations.

        Returns:
            A dict from the name of a category to its number of timestamps. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.AnnotatedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_individual_one_actor
            >>> annotated = annotated_individual_one_actor()
            >>> annotated.num_samples_by_category(categories=["approach"])
            {'approach': 4}
        """
        ...

    def num_intervals_by_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the annotated intervals of each category.

        The count of a category is its number of rows in
        :attr:`~vassi.containers.individual.AnnotatedIndividual.annotations`. An
        :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category. Adjacent intervals of one category count as one.
        Background intervals are counted, and unlabeled timestamps do not belong
        to an interval.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.num_intervals_by_predicted_category`
        counts the predicted intervals of an
        :class:`~vassi.containers.individual.AnnotatedPredictedIndividual`.

        Args:
            categories: Names of the categories to count. A category without
                annotated intervals gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the annotations.

        Returns:
            A dict from the name of a category to its number of intervals. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.AnnotatedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_individual_one_actor
            >>> annotated = annotated_individual_one_actor()
            >>> annotated.num_intervals_by_category()
            {'approach': 2, 'background': 2}
        """
        ...

class PredictedIndividual(Individual):
    """An :term:`individual <Individual>`, one tracked subject, with predictions.

    :meth:`~vassi.containers.individual.Individual.with_predictions` and
    :meth:`~vassi.containers.individual.Individual.predict` return this class.
    :attr:`~vassi.containers.individual.PredictedIndividual.y_proba` has the
    probability of each category at each :term:`timestamp <Timestamp>`.
    :meth:`~vassi.containers.individual.PredictedIndividual.discretize` assigns one
    category to each timestamp. Its result has the predicted labels as numbers
    in :attr:`~vassi.containers.individual.PredictedIndividual.y_pred` and as a table
    of intervals in
    :attr:`~vassi.containers.individual.PredictedIndividual.predictions`.

    Before :meth:`~vassi.containers.individual.PredictedIndividual.discretize` is
    called, :attr:`~vassi.containers.individual.PredictedIndividual.y_pred` is
    ``None``, and reading
    :attr:`~vassi.containers.individual.PredictedIndividual.predictions` raises
    :exc:`ValueError`. Methods that replace the probabilities, such as
    :meth:`~vassi.containers.individual.PredictedIndividual.smooth` and
    :meth:`~vassi.containers.individual.PredictedIndividual.smooth_with`, remove the
    predicted labels. Call
    :meth:`~vassi.containers.individual.PredictedIndividual.discretize` on their
    result.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import individual_one_actor
        >>> individual = individual_one_actor()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((individual.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = individual.with_predictions(y_proba, category_config=config)
        >>> predicted
        PredictedIndividual(num_samples=8)
        >>> predicted.y_pred is None
        True
        >>> predicted.discretize().y_pred.tolist()
        [0, 0, 1, 1, 1, 0, 0, 0]
    """

    @property
    def y_pred(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]] | None:
        """Predicted category code of each timestamp, or ``None``.

        :meth:`~vassi.containers.individual.PredictedIndividual.discretize` assigns
        the codes. Before it is called, the value is ``None``. The 1-D array of
        element type :class:`np.uint8 <numpy.uint8>` has one entry per row of
        :attr:`~vassi.containers.individual.PredictedIndividual.y_proba`. A code is
        the position of a category in the categories of
        :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.
        """
        ...

    @property
    def y_proba(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Predicted probability of each category at each timestamp.

        The shape is ``(num_samples, n_categories)``. The rows are in the order
        of the timestamps, and the columns in the order of the categories in
        :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.
        """
        ...

    @property
    def prediction_category_config(self) -> CategoryConfig:
        """Categories and background of the predictions.

        The columns of
        :attr:`~vassi.containers.individual.PredictedIndividual.y_proba`, the scores
        and the confusion matrices are in the order of these categories. The
        configuration can differ from the one of the annotations,
        :attr:`~vassi.containers.individual.AnnotatedIndividual.category_config`. A
        configuration that a :class:`~vassi.containers.sampling.Sampler` returned
        contains only the categories named in the ``category_sizes`` of the draw.
        """
        ...

    @property
    def predictions(self) -> QuantizedIntervalTable:
        """Predicted labels as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.individual.PredictedIndividual.y_pred`. Background
        intervals have rows too. Together, the rows cover every timestamp once.

        The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the columns
        ``category``, ``mean_probability`` and ``max_probability``. The last two
        are the mean and the maximum of the probability of this category within
        the interval.

        Before :meth:`~vassi.containers.individual.PredictedIndividual.discretize` is
        called, reading this attribute raises :exc:`ValueError`.
        """
        ...

    def num_samples_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted timestamps of each category.

        Every timestamp has one predicted category in
        :attr:`~vassi.containers.individual.PredictedIndividual.y_pred`. Without
        ``categories``, the counts add up to
        :attr:`~vassi.containers.individual.Individual.num_samples`.

        Args:
            categories: Names of the categories to count. A category without
                predicted timestamps gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the predictions.

        Returns:
            A dict from the name of a category to its number of timestamps. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.PredictedIndividual.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.individual.PredictedIndividual.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_individual_one_actor
            >>> predicted = predicted_individual_one_actor().discretize()
            >>> predicted.num_samples_by_predicted_category()
            {'approach': 3, 'background': 5}
        """
        ...

    def num_intervals_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted intervals of each category.

        The count of a category is its number of rows in
        :attr:`~vassi.containers.individual.PredictedIndividual.predictions`. An
        :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.individual.PredictedIndividual.y_pred`.
        Background intervals are counted.

        Args:
            categories: Names of the categories to count. A category without
                predicted intervals gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the predictions.

        Returns:
            A dict from the name of a category to its number of intervals. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.PredictedIndividual.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.individual.PredictedIndividual.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_individual_one_actor
            >>> predicted = predicted_individual_one_actor().discretize()
            >>> predicted.num_intervals_by_predicted_category()
            {'approach': 1, 'background': 2}
        """
        ...

    def smooth(
        self,
        window_size: int,
        mode: Literal["min", "max", "mean", "median"]
        | tuple[Literal["quantile"], float],
    ) -> PredictedIndividual:
        """Smooth the probabilities with a sliding window.

        Each category is smoothed separately. At the start and the end, the
        window contains only the timestamps that exist. With ``"mean"``, rows
        that sum to 1 still sum to 1 afterwards. With the other modes, their sum
        can change.

        Args:
            window_size: Length of the window in timestamps, a positive odd
                number. The window is centered on the current timestamp. With
                ``1``, the probabilities stay the same.
            mode: Value that is computed from each window. Either ``"min"``,
                ``"max"``, ``"mean"`` or ``"median"``, or a tuple
                ``("quantile", q)`` with ``q`` in ``[0, 1]``.

        Returns:
            A new :class:`~vassi.containers.individual.PredictedIndividual` with the
            smoothed probabilities. It does not have predicted labels until you
            call :meth:`~vassi.containers.individual.PredictedIndividual.discretize`
            on it.

        Raises:
            ValueError: If ``window_size`` is negative, zero or even.
            ValueError: If ``mode`` is another string, or if ``q`` is outside
                ``[0, 1]``.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_individual_one_actor
            >>> predicted = predicted_individual_one_actor()
            >>> smoothed = predicted.smooth(3, "mean")
            >>> smoothed.y_pred is None
            True
        """
        ...

    def smooth_with(
        self,
        smoothing_function: Callable[
            [np.ndarray[tuple[int], np.dtype[np.float64]]],
            np.ndarray[tuple[int], np.dtype[np.float32 | np.float64]],
        ]
        | Mapping[
            str,
            Callable[
                [np.ndarray[tuple[int], np.dtype[np.float64]]],
                np.ndarray[tuple[int], np.dtype[np.float32 | np.float64]],
            ],
        ],
    ) -> PredictedIndividual:
        """Smooth the probabilities of each category with a given function.

        The function is called once per category. It receives the probabilities
        of this category at all timestamps and returns the values that replace
        them. It is not called for an individual without timestamps. An
        exception that is raised in the function is passed on unchanged.

        Args:
            smoothing_function: One function for all categories, or a mapping
                from the name of a category to its function. Categories that are
                not in the mapping keep their probabilities. A function receives
                a read-only 1-D :class:`np.float64 <numpy.float64>` array with
                one value per timestamp. It returns a 1-D array of the same
                length with element type :class:`np.float64 <numpy.float64>` or
                :class:`np.float32 <numpy.float32>`.

        Returns:
            A new :class:`~vassi.containers.individual.PredictedIndividual` with the
            smoothed probabilities. It does not have predicted labels until you
            call :meth:`~vassi.containers.individual.PredictedIndividual.discretize`
            on it.

        Raises:
            ValueError: If a function returns an array of another length, or one
                that contains ``NaN``.
            TypeError: If a function returns something other than a 1-D array of
                element type :class:`np.float64 <numpy.float64>` or
                :class:`np.float32 <numpy.float32>`.
            KeyError: If a name in the mapping is not in
                :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_individual_one_actor
            >>> predicted = predicted_individual_one_actor()
            >>> smoothed = predicted.smooth_with(lambda column: column)
            >>> smoothed.y_pred is None
            True
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, float] | None = None
    ) -> PredictedIndividual:
        """Assign a category to each timestamp from the probabilities.

        Each timestamp gets the category with the highest probability in
        :attr:`~vassi.containers.individual.PredictedIndividual.y_proba`. If several
        categories have the same probability, the one that comes first in
        :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`
        is assigned.

        With ``thresholds``, a category is left out at the timestamps where its
        probability is below its threshold. A timestamp gets the most probable
        of the categories that remain. If none remains with a probability above
        0, it gets the background, even if the background is below its
        threshold. If you raise the threshold of one category, the timestamps
        that it loses go to the other categories. Choose the thresholds of all
        categories together.

        A threshold on a foreground category can only remove predictions of this
        category. To predict a foreground category more often than without
        thresholds, set a threshold on the background. With two categories whose
        probabilities sum to 1, a background threshold of ``1 - t``, for ``t``
        below 0.5, predicts the foreground category wherever its probability is
        above ``t``.

        Args:
            thresholds: Smallest probability at which a category can be
                assigned, by the name of the category. Categories that are not
                in the mapping do not have a threshold. Defaults to ``None``,
                which assigns the most probable category. The values must be
                finite, and can lie outside ``[0, 1]``. With a threshold above
                1, the category is left out at every timestamp, and with one of
                0 or below at none.

        Returns:
            A new :class:`~vassi.containers.individual.PredictedIndividual` with the
            same probabilities and with predicted labels in
            :attr:`~vassi.containers.individual.PredictedIndividual.y_pred`.

        Raises:
            ValueError: If a name in ``thresholds`` is not in
                :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.
            ValueError: If a threshold is ``NaN`` or infinite.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_individual_one_actor
            >>> predicted = predicted_individual_one_actor()
            >>> predicted.discretize().y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0]
        """
        ...

    def clean_predictions(
        self,
        *,
        max_gap: int | Mapping[str, int] | None = None,
        min_duration: int | Mapping[str, int] | None = None,
    ) -> PredictedIndividual:
        """Fill short gaps and remove short intervals in the predicted labels.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.individual.PredictedIndividual.y_pred`. The method
        changes the category of some intervals. The probabilities stay the same.
        The two steps always run in this order:

        1. Fill: a background interval between two intervals of the same
           foreground category gets this category if it is at most ``max_gap``
           timestamps long. Background at the start and at the end stays.
        2. Remove: a foreground interval that is shorter than ``min_duration``
           timestamps becomes background. Two intervals that were joined by a
           filled gap count as one.

        Args:
            max_gap: Length of the longest gap to fill, in timestamps. A number
                applies to every foreground category. A mapping from the name of
                a category to a number applies to the categories that it
                contains. With ``0``, gaps are not filled. Defaults to ``None``,
                which skips the step.
            min_duration: Length of the shortest interval to keep, in
                timestamps, as a number or as a mapping like ``max_gap``. With
                ``0`` or ``1``, all intervals are kept. Defaults to ``None``,
                which skips the step.

        Returns:
            A new :class:`~vassi.containers.individual.PredictedIndividual` with the
            changed labels.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.PredictedIndividual.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.individual.PredictedIndividual.discretize`
                first.
            ValueError: If ``max_gap`` or ``min_duration`` is negative.
            ValueError: If a mapping contains the background category, or a name
                that is not in
                :attr:`~vassi.containers.individual.PredictedIndividual.prediction_category_config`.

        Example:
            >>> import numpy as np
            >>> from vassi.containers import CategoryConfig
            >>> from vassi.doc_fixtures.containers import individual_one_actor
            >>> config = CategoryConfig(["background", "approach"], background="background")
            >>> y_proba = np.eye(2)[[1, 1, 0, 1, 0, 0, 0, 1]]
            >>> predicted = individual_one_actor().with_predictions(
            ...     y_proba, category_config=config
            ... )
            >>> cleaned = predicted.discretize().clean_predictions(
            ...     max_gap=1, min_duration=2
            ... )
            >>> cleaned.y_pred.tolist()
            [1, 1, 1, 1, 0, 0, 0, 0]
        """
        ...

class AnnotatedPredictedIndividual(AnnotatedIndividual):
    """An :term:`individual <Individual>`, one tracked subject, with annotations
    and predictions.

    :meth:`~vassi.containers.individual.Individual.with_predictions` and
    :meth:`~vassi.containers.individual.Individual.predict` return this class for an
    :class:`~vassi.containers.individual.AnnotatedIndividual`, and
    :meth:`~vassi.containers.individual.Individual.with_annotations` returns it for a
    :class:`~vassi.containers.individual.PredictedIndividual`. It is a subclass of
    :class:`~vassi.containers.individual.AnnotatedIndividual`. It also has the
    attributes and methods of
    :class:`~vassi.containers.individual.PredictedIndividual`, but it is not an
    instance of that class.

    Three methods compute F1 scores that compare the predicted labels with the
    annotations.
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_timestamps`
    counts timestamps,
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_annotations`
    counts annotated intervals, and
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_predictions`
    counts predicted intervals.
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_timestamps`,
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_annotations`
    and
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_predictions`
    return the confusion matrices. Before
    :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize` is
    called, all of these methods raise :exc:`ValueError`, and so does reading
    :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.predictions`.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_individual_one_actor
        >>> annotated = annotated_individual_one_actor()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(y_proba, category_config=config)
        >>> result = annotated_predicted.discretize()
        >>> result
        AnnotatedPredictedIndividual(num_samples=8)
        >>> result.f1_score_timestamps().round(4).tolist()
        [0.6667, 0.5714]
    """

    @property
    def y_pred(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]] | None:
        """Predicted category code of each timestamp, or ``None``.

        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
        assigns the codes. Before it is called, the value is ``None``. The 1-D
        array of element type :class:`np.uint8 <numpy.uint8>` has one entry per
        row of
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_proba`. A
        code is the position of a category in the categories of
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
        """
        ...

    @property
    def y_proba(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Predicted probability of each category at each timestamp.

        The shape is ``(num_samples, n_categories)``. The rows are in the order
        of the timestamps, and the columns in the order of the categories in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
        """
        ...

    @property
    def prediction_category_config(self) -> CategoryConfig:
        """Categories and background of the predictions.

        The columns of
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_proba`, the
        scores and the confusion matrices are in the order of these categories.
        The configuration can differ from the one of the annotations,
        :attr:`~vassi.containers.individual.AnnotatedIndividual.category_config`. A
        configuration that a :class:`~vassi.containers.sampling.Sampler` returned
        contains only the categories named in the ``category_sizes`` of the draw.
        """
        ...

    @property
    def predictions(self) -> QuantizedIntervalTable:
        """Predicted labels as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`.
        Background intervals have rows too. Together, the rows cover every
        timestamp once.

        The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the columns
        ``category``, ``mean_probability`` and ``max_probability``. The last two
        are the mean and the maximum of the probability of this category within
        the interval.

        Before
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
        is called, reading this attribute raises :exc:`ValueError`.
        """
        ...

    def num_samples_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted timestamps of each category.

        Works like
        :meth:`PredictedIndividual.num_samples_by_predicted_category <vassi.containers.individual.PredictedIndividual.num_samples_by_predicted_category>`.
        :meth:`~vassi.containers.individual.AnnotatedIndividual.num_samples_by_category`
        counts the annotated labels.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.num_samples_by_predicted_category()
            {'approach': 3, 'background': 5}
            >>> result.num_samples_by_category()
            {'approach': 4, 'background': 4}
        """
        ...

    def num_intervals_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted intervals of each category.

        Works like
        :meth:`PredictedIndividual.num_intervals_by_predicted_category <vassi.containers.individual.PredictedIndividual.num_intervals_by_predicted_category>`.
        :meth:`~vassi.containers.individual.AnnotatedIndividual.num_intervals_by_category`
        counts the annotated intervals.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.num_intervals_by_predicted_category()
            {'approach': 1, 'background': 2}
            >>> result.num_intervals_by_category()
            {'approach': 2, 'background': 2}
        """
        ...

    def smooth(
        self,
        window_size: int,
        mode: Literal["min", "max", "mean", "median"]
        | tuple[Literal["quantile"], float],
    ) -> AnnotatedPredictedIndividual:
        """Smooth the probabilities with a sliding window.

        Works like
        :meth:`PredictedIndividual.smooth <vassi.containers.individual.PredictedIndividual.smooth>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> annotated = annotated_predicted_individual_one_actor()
            >>> annotated.smooth(3, "mean").y_pred is None
            True
        """
        ...

    def smooth_with(
        self,
        smoothing_function: Callable[
            [np.ndarray[tuple[int], np.dtype[np.float64]]],
            np.ndarray[tuple[int], np.dtype[np.float32 | np.float64]],
        ]
        | Mapping[
            str,
            Callable[
                [np.ndarray[tuple[int], np.dtype[np.float64]]],
                np.ndarray[tuple[int], np.dtype[np.float32 | np.float64]],
            ],
        ],
    ) -> AnnotatedPredictedIndividual:
        """Smooth the probabilities of each category with a given function.

        Works like
        :meth:`PredictedIndividual.smooth_with <vassi.containers.individual.PredictedIndividual.smooth_with>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> annotated = annotated_predicted_individual_one_actor()
            >>> annotated.smooth_with(lambda column: column).y_pred is None
            True
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, float] | None = None
    ) -> AnnotatedPredictedIndividual:
        """Assign a category to each timestamp from the probabilities.

        Works like
        :meth:`PredictedIndividual.discretize <vassi.containers.individual.PredictedIndividual.discretize>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> annotated = annotated_predicted_individual_one_actor()
            >>> annotated.discretize().y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0]
        """
        ...

    def clean_predictions(
        self,
        *,
        max_gap: int | Mapping[str, int] | None = None,
        min_duration: int | Mapping[str, int] | None = None,
    ) -> AnnotatedPredictedIndividual:
        """Fill short gaps and remove short intervals in the predicted labels.

        Works like
        :meth:`PredictedIndividual.clean_predictions <vassi.containers.individual.PredictedIndividual.clean_predictions>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0]
            >>> result.clean_predictions(min_duration=4).y_pred.tolist()
            [0, 0, 0, 0, 0, 0, 0, 0]
        """
        ...

    def f1_score_timestamps(
        self,
        *,
        categories: Iterable[str] | None = None,
        ignore: Iterable[str] | None = None,
        zero_division: float = 0.0,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Compute the F1 score of each category from the timestamps.

        At each timestamp, the annotated label in
        :attr:`~vassi.containers.individual.AnnotatedIndividual.y` is compared with
        the predicted label in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`. A
        long interval has more weight than a short one, because it contains more
        timestamps.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_annotations`
        and
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_predictions`
        count every interval once.

        An annotated category that is not in the configuration of the
        predictions counts as the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.
                Timestamps annotated with one of them are not counted. The
                result still has a score for every category of the predictions.
                To average some of them only, select these with ``categories``.
                Defaults to ``None``, which counts all labeled timestamps.
            zero_division: Score of a category without annotated and without
                predicted timestamps. Defaults to ``0.0``, the lowest F1 score.
                The argument has the same meaning as in
                ``sklearn.metrics.f1_score(average=None, zero_division=...)``.

        Returns:
            A 1-D :class:`np.float64 <numpy.float64>` array with one score per
            name in ``categories``, by default one per category of the
            predictions.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.f1_score_timestamps(categories=["approach"]).round(4).tolist()
            [0.5714]
        """
        ...

    def f1_score_annotations(
        self,
        *,
        categories: Iterable[str] | None = None,
        ignore: Iterable[str] | None = None,
        zero_division: float = 0.0,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Compute the F1 score of each category from the annotated intervals.

        Each annotated interval, including those of the background, is assigned
        one predicted category. This is the category that was predicted at the
        largest number of its timestamps. In case of a tie, the category that
        comes first in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`
        is assigned. The scores are computed from the confusion matrix of the
        annotated and the assigned categories, which
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_annotations`
        returns.

        If the correct category was predicted at 20 timestamps of an interval
        and another one at 80, the other category is assigned. The score of the
        annotated category is then the same as if the interval had been missed
        completely. The score does not depend on whether a category was
        predicted in one piece or in several pieces within an interval. Wrong
        predictions that are too short to change an assignment do not lower it.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_predictions`
        counts them.

        An annotated category that is not in the configuration of the
        predictions counts as the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.
                Intervals annotated with one of them are not counted. The result
                still has a score for every category of the predictions. To
                average some of them only, select these with ``categories``.
                Defaults to ``None``, which counts all annotated intervals.
            zero_division: Score of a category that neither belongs to an
                annotated interval nor is assigned to one. Defaults to ``0.0``,
                the lowest F1 score. The argument has the same meaning as in
                ``sklearn.metrics.f1_score(average=None, zero_division=...)``.

        Returns:
            A 1-D :class:`np.float64 <numpy.float64>` array with one score per
            name in ``categories``, by default one per category of the
            predictions.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.f1_score_annotations(categories=["approach"]).round(4).tolist()
            [0.6667]
        """
        ...

    def f1_score_predictions(
        self,
        *,
        categories: Iterable[str] | None = None,
        ignore: Iterable[str] | None = None,
        zero_division: float = 0.0,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Compute the F1 score of each category from the predicted intervals.

        This is the counterpart of
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_annotations`
        for the predicted intervals. Each of them, including those of the
        background, is assigned the category that was annotated at the largest
        number of its timestamps. In case of a tie, the category that comes
        first in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`,
        the configuration of the annotations, is assigned. A predicted interval
        that contains only unlabeled timestamps is not counted. The scores are
        computed from the confusion matrix of the predicted and the assigned
        categories, which
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_predictions`
        returns.

        Short wrong predictions lower this score, even if they are too short to
        change
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_annotations`.

        An annotated category that is not in the configuration of the
        predictions counts as the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.
                Each predicted interval is then assigned a category from the
                remaining annotated timestamps. An interval without such
                timestamps is not counted. The result still has a score for
                every category of the predictions. To average some of them only,
                select these with ``categories``. Defaults to ``None``, which
                uses all annotated categories.
            zero_division: Score of a category that neither belongs to a
                predicted interval nor is assigned to one. Defaults to ``0.0``,
                the lowest F1 score. The argument has the same meaning as in
                ``sklearn.metrics.f1_score(average=None, zero_division=...)``.

        Returns:
            A 1-D :class:`np.float64 <numpy.float64>` array with one score per
            name in ``categories``, by default one per category of the
            predictions.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.f1_score_predictions(categories=["approach"]).round(4).tolist()
            [0.6667]
        """
        ...

    def confusion_timestamps(
        self,
        *,
        ignore: Iterable[str] | None = None,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.uint64]]:
        """Compute the confusion matrix of the timestamps.

        Entry ``[i, j]`` is the number of timestamps that are annotated as
        category ``i`` and predicted as category ``j``. The diagonal counts the
        timestamps at which the prediction agrees with the annotation. The rest
        of row ``i`` counts the timestamps of category ``i`` that the prediction
        missed. The rest of column ``j`` counts the timestamps at which category
        ``j`` was predicted wrongly.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_timestamps`
        computes the scores from these numbers.

        A row also shows which categories were predicted in place of the
        annotated one. The F1 score of a category uses only the total number of
        these timestamps.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the row of its background.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.
                Timestamps annotated with one of them are not counted. The shape
                of the matrix stays the same. Defaults to ``None``, which counts
                all labeled timestamps.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.confusion_timestamps().tolist()
            [[3, 1], [2, 2]]
        """
        ...

    def confusion_annotations(
        self,
        *,
        ignore: Iterable[str] | None = None,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.uint64]]:
        """Compute the confusion matrix of the annotated intervals.

        Entry ``[i, j]`` is the number of intervals that are annotated as
        category ``i`` and assigned the predicted category ``j``.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_annotations`
        describes how the category is assigned, and computes the scores from
        this matrix.

        A row shows how the intervals of one category were predicted. Numbers in
        the column of another behavior are intervals in which the two behaviors
        were confused. Numbers in the background column are intervals that the
        prediction missed. The F1 score of the annotated category is the same in
        both cases.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the row of its background.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.
                Intervals annotated with one of them are not counted. The shape
                of the matrix stays the same. Defaults to ``None``, which counts
                all annotated intervals.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.confusion_annotations().tolist()
            [[2, 0], [1, 1]]
        """
        ...

    def confusion_predictions(
        self,
        *,
        ignore: Iterable[str] | None = None,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.uint64]]:
        """Compute the confusion matrix of the predicted intervals.

        Entry ``[i, j]`` is the number of intervals that are predicted as
        category ``i`` and assigned the annotated category ``j``. The rows are
        the predictions and the columns the annotations, the other way around
        than in
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_annotations`.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_predictions`
        describes how the category is assigned, and computes the scores from
        this matrix.

        A row shows what was annotated during the intervals predicted as one
        category. Numbers in the column of another behavior are intervals in
        which the wrong behavior was predicted. Numbers in the background column
        are predictions at times without annotated behavior.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the column of its background.
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.predictions_with_true_category`
        shows the name of this category.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.
                Each predicted interval is then assigned a category from the
                remaining annotated timestamps. An interval without such
                timestamps is not counted. The shape of the matrix stays the
                same. Defaults to ``None``, which uses all annotated categories.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> result.confusion_predictions().tolist()
            [[1, 1], [0, 1]]
        """
        ...

    def annotations_with_predicted_category(self) -> QuantizedIntervalTable:
        """Return the annotated intervals with the predicted category of each.

        The table has the rows and columns of
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.annotations`
        in the same order, and the additional column ``predicted_category``.
        This is the category that
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_annotations`
        assigns to the interval. Its codes refer to
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.prediction_category_config`,
        and ``table.dtype_for("predicted_category").decode_array(codes)`` gives
        the names.

        The assignment is computed on the first call. Later calls on this
        individual use the stored result.

        Returns:
            A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
            per annotated interval.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> table = result.annotations_with_predicted_category()
            >>> labels = table.dtype_for("predicted_category").categories
            >>> [labels[code] for code in table.column("predicted_category")]
            ['background', 'approach', 'background', 'background']
        """
        ...

    def predictions_with_true_category(self) -> QuantizedIntervalTable:
        """Return the predicted intervals with the annotated category of each.

        The table has the rows and columns of
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.predictions`
        in the same order, and the additional column ``true_category``. This is
        the category that
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.f1_score_predictions`
        assigns to the interval. An interval that contains only unlabeled
        timestamps does not have a row.

        All annotated categories are used for the assignment. A score or a
        confusion matrix that is computed with ``ignore`` can assign another
        category to the same interval.

        The codes of the column refer to
        :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.category_config`,
        the configuration of the annotations. A category that is not in the
        configuration of the predictions appears here with its name, and
        :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.confusion_predictions`
        counts it as background.

        The assignment is computed on the first call. Later calls on this
        individual use the stored result.

        Returns:
            A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
            per predicted interval that contains a labeled timestamp.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.individual.AnnotatedPredictedIndividual.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.individual.AnnotatedPredictedIndividual.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_individual_one_actor,
            ... )
            >>> result = annotated_predicted_individual_one_actor().discretize()
            >>> table = result.predictions_with_true_category()
            >>> labels = table.dtype_for("true_category").categories
            >>> [labels[code] for code in table.column("true_category")]
            ['background', 'approach', 'approach']
        """
        ...
