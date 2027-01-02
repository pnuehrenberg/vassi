"""Individuals, dyads, groups and datasets with behavior annotations and predictions.

The classes of this package are containers for behavior
:term:`scoring <Scoring>`, in which a classifier assigns a behavior to each
timestamp of a tracked animal. A container combines the
:term:`trajectories <Trajectory>` of the animals, the time series of their
positions, with annotated behaviors and with the predictions of a classifier.
There are four kinds of containers:

- An :term:`Individual` is one tracked animal with its trajectory.
- A :term:`Dyad` is an ordered pair of two individuals of one group, the
  :term:`actor <Actor>` and the :term:`recipient <Recipient>`. The labels
  describe the behavior of the actor toward the recipient. ``(a, b)`` and
  ``(b, a)`` are two dyads. A dyad has only the timestamps that its two
  individuals share.
- A :term:`Group` is a set of individuals that were observed together, for
  example in one cage. Its elements are either individuals or dyads. The
  argument ``element_type`` selects one of them when you create the group.
- A :term:`Dataset` is a collection of groups, all with the same type of
  elements.

Annotations are a table of :term:`intervals <Interval>`, each an uninterrupted
stretch of timestamps in one category. In the table of a group or a dataset,
further columns name the actor, the recipient and the group of each interval.
The method ``with_annotations`` attaches the table. Timestamps outside every
interval are background. If you do not know the behavior there, pass
``gaps="unlabeled"``, and they are :term:`unlabeled <Unlabeled>`, without a
category.

Predictions are a matrix of probabilities with one row per timestamp and one
column per category. The method ``predict`` computes them with a fitted
classifier, and ``with_predictions`` attaches a matrix that you already have.
``discretize`` then assigns a category to each timestamp, by default the most
probable one.

These methods return a new container and do not change the original one. There
are four classes for each kind of container, for example
:class:`~vassi.containers.dataset.Dataset` without annotations and predictions,
:class:`~vassi.containers.dataset.AnnotatedDataset`,
:class:`~vassi.containers.dataset.PredictedDataset`, and
:class:`~vassi.containers.dataset.AnnotatedPredictedDataset` with both. The last class
computes F1 scores, which measure the agreement between the predicted and the
annotated categories.

The package contains:

- :class:`~vassi.containers.CategoryConfig` lists the categories of the annotations or
  predictions and names one of them as the background.
- :func:`~vassi.containers.extract_observations` converts a trajectory column with one
  label per timestamp to a table of intervals, as ``with_annotations`` takes it.
- :mod:`~vassi.containers.individual`, :mod:`~vassi.containers.dyad`,
  :mod:`~vassi.containers.group` and :mod:`~vassi.containers.dataset` contain the classes of
  the four kinds of containers. Create a group or a dataset with ``from_file``
  from an Arrow IPC file, a binary file format for tables, with ``from_view``
  from a :class:`~vassi.trajectory.view.TimestampedView`, or with
  ``from_trajectories`` from a mapping of trajectories. A loop over a dataset
  gives pairs of a group id and a group, and a loop over a group gives pairs of
  an id and an element. The method ``get`` returns a single group or element by
  its id.
- :mod:`~vassi.containers.multi_target` contains datasets with labels for several
  :term:`targets <Target>`, each a set of categories that exclude each other,
  with one background. Use them for behaviors that can occur at the same time.
- :mod:`~vassi.containers.sampling` contains the
  :class:`~vassi.containers.sampling.Sampler`, which draws training
  :term:`samples <Sample>`, single timestamps of individuals or dyads, and the
  extractors, which compute the features of these samples. The
  :class:`~vassi.containers.sampling.KernelExtractor` computes those of an
  individual or a dyad, the
  :class:`~vassi.containers.sampling.NeighborExtractor` those toward the nearest
  neighbors, and the :class:`~vassi.containers.sampling.CombinedExtractor` joins
  the columns of several extractors.
- :mod:`~vassi.containers.scoping` contains :term:`scopes <Scope>`, objects that you
  pass to a method to choose the data that it applies to, for example the
  individuals of a selection or the actors that a split keeps together.
- :mod:`~vassi.containers.scoring` contains :func:`~vassi.containers.scoring.f1_score` and
  :func:`~vassi.containers.scoring.compute_balanced_weights` for arrays of category
  codes. The containers compute their scores and balanced sample weights in the
  same way.
- :mod:`~vassi.containers.protocols` describes the methods that a classifier
  needs, and the functions that draw and weight its training samples.

Start with :class:`~vassi.containers.CategoryConfig` to describe the categories of
your annotations. :class:`~vassi.containers.dataset.Dataset` shows how to load the
trajectories from a file, and
:meth:`~vassi.containers.dataset.Dataset.with_annotations` how to add the annotations.
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` then runs a
:term:`k-fold experiment <K-fold experiment>`, a cross-validation of a
classifier that splits the data into training and test parts. Pass a
``random_state`` to get the same folds again in another run.
To predict new data, train one model on the whole dataset with
:meth:`~vassi.containers.dataset.AnnotatedDataset.fit`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import override

from .. import columnar_store as columnar_store
from .. import postural_features as postural_features
from .. import tabular_intervals as tabular_intervals
from .. import trajectory as trajectory
from ..columnar_store.dtype import CategoricalDType
from . import dataset as dataset
from . import dyad as dyad
from . import group as group
from . import individual as individual
from . import multi_target as multi_target
from . import sampling as sampling
from . import scoping as scoping
from . import scoring as scoring

def extract_observations(
    container: individual.Individual | dyad.Dyad | group.Group | dataset.Dataset,
    *,
    column: str,
    exclude: Iterable[str] = (),
) -> tabular_intervals.QuantizedIntervalTable:
    """Convert a categorical trajectory column to a table of intervals.

    Reads the column from the trajectories of ``container`` and returns a
    :term:`quantized interval table <Quantized interval table>`, an interval
    table with integer boundaries. The table has one row per
    :term:`interval <Interval>`, an uninterrupted stretch of timestamps with the
    same label in one element. ``start`` and ``stop`` are positions on the
    integer timestamp grid of the trajectories, and the interval includes both.

    For a dyad, the column of the actor's trajectory is read, over the
    timestamps that both individuals share. The column of the recipient is read
    for the dyad in which it is the actor.

    The labels are in the column ``category``. Further columns name the element
    of each interval. These are ``actor`` for a
    :class:`~vassi.containers.group.Group`, ``group`` and ``actor`` for a
    :class:`~vassi.containers.dataset.Dataset`, and also ``recipient`` if the elements
    are dyads. The table of a single :class:`~vassi.containers.individual.Individual`
    or :class:`~vassi.containers.dyad.Dyad` does not have them. The
    ``with_annotations`` method of the same container takes a table with these
    columns, and
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.partition_by_sorted` splits
    its rows by element.

    Use this function if the trajectories have a column with one annotated or
    predicted label per timestamp, and you need the labels as intervals, for
    example for :meth:`~vassi.containers.dataset.Dataset.with_annotations`.

    Args:
        container: An individual, a dyad, a group or a dataset. It can have
            annotations and predictions.
        column: Name of a categorical column in the trajectories of
            ``container``.
        exclude: Names of categories to leave out. Their intervals are not in
            the table, and the element type of the ``category`` column does not
            list them. To annotate with this table, pass a ``category_config``
            with only the remaining categories, in the same order. One of them
            has to be the background. The excluded time then becomes background,
            or unlabeled with ``gaps="unlabeled"``.

    Returns:
        A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with the integer
        boundaries ``start`` and ``stop``, a ``category`` column of label codes,
        and the columns that name the element.

    Raises:
        KeyError: If none of the trajectories has ``column``.
        ValueError: If ``column`` is not a categorical column.
        ValueError: If the trajectories of ``container`` differ in their columns
            or in the categories of a column, for example if only some of them
            have ``column``.
        ValueError: If ``exclude`` has a name that is not a category of
            ``column``, or if it names every category.
        TypeError: If ``container`` is not one of the four kinds of containers.

    Example:
        >>> from vassi.containers import extract_observations
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> observations = extract_observations(dataset, column="annotation")
        >>> observations.columns
        ['start', 'stop', 'actor', 'category', 'group', 'recipient']
        >>> remaining = extract_observations(
        ...     dataset, column="annotation", exclude=["approach"]
        ... )
        >>> remaining.dtype_for("category").categories
        ['background']
    """
    ...

class CategoryConfig:
    """Ordered list of behavior categories, one of which is the background.

    The :term:`background <Background>` is the category of timestamps at which
    none of the others occurs. The integer code of a category is its position in
    the list. The columns of a probability matrix, scores per category and
    confusion matrices follow the same order.

    The ``with_annotations`` method of every container takes a configuration,
    for example
    :meth:`Dataset.with_annotations <vassi.containers.dataset.Dataset.with_annotations>`.
    It gives the background to the timestamps outside every interval, unless you
    pass ``gaps="unlabeled"``.

    Create a configuration with ``CategoryConfig(categories, background)`` from
    a list of at most 256 different names. The background has to be one of them.
    Other input raises :exc:`ValueError`.
    :meth:`~vassi.containers.CategoryConfig.from_dtype` takes the categories from an
    existing :class:`~vassi.columnar_store.dtype.CategoricalDType` instead. You can
    use one configuration for several containers.

    Two configurations are equal if they have the same categories in the same
    order and the same background. They are not hashable and cannot be the keys
    of a dictionary. ``print(config)`` shows
    ``CategoryConfig(categories=[...], background=...)``.

    Example:
        >>> from vassi.containers import CategoryConfig
        >>> config = CategoryConfig(
        ...     ["background", "approach"], background="background"
        ... )
        >>> config.categories
        ['background', 'approach']
        >>> config.background
        'background'
        >>> config.foreground
        ['approach']
    """

    def __init__(self, categories: list[str], background: str) -> None: ...
    @staticmethod
    def from_dtype(dtype: CategoricalDType, background: str) -> CategoryConfig:
        """Create a configuration from the categories of a dtype and a background.

        The configuration has the categories of the dtype in the same order, and
        each category keeps its integer code. Use this method if you already
        have the dtype of a categorical column and only have to name the
        background.

        Args:
            dtype: A :class:`~vassi.columnar_store.dtype.CategoricalDType` with the
                categories.
            background: Name of the background category, which has to be one of
                the categories of ``dtype``.

        Returns:
            A new :class:`~vassi.containers.CategoryConfig` with the categories of
            ``dtype`` and the given background.

        Raises:
            ValueError: If ``background`` is not one of the categories of
                ``dtype``.

        Example:
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> from vassi.containers import CategoryConfig
            >>> dtype = CategoricalDType(["background", "approach"])
            >>> config = CategoryConfig.from_dtype(dtype, background="background")
            >>> config.foreground
            ['approach']
        """
        ...

    @property
    def categories(self) -> list[str]:
        """Names of all categories, including the background, in the order of the codes.

        This is the order in which the categories were passed. A configuration
        with only some of the categories, such as the one from
        :meth:`~vassi.containers.sampling.Sampler.sample_by_categories`, keeps their
        relative order.
        """
        ...

    @property
    def background(self) -> str:
        """Name of the background category."""
        ...

    @property
    def foreground(self) -> list[str]:
        """Names of all categories except the background, in the order of the codes."""
        ...

    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...
