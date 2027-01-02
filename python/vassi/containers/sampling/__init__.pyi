"""Draw training samples from a group or a dataset and compute their features.

A :term:`sample <Sample>` is one :term:`timestamp <Timestamp>`, a position on
the time axis, of one individual or of one :term:`dyad <Dyad>`, an ordered pair
of two individuals. It includes the features at this timestamp and, if it is
annotated, its label. The module contains these classes:

- :class:`~vassi.containers.sampling.Sampler` draws samples from a
  :term:`group <Group>`, a set of individuals observed together, or from a
  :term:`dataset <Dataset>`, a collection of groups. The
  :term:`stratified <Stratified>` draws reserve samples for each interval of a
  behavior and split the rest in proportion to the samples left in each
  interval. You can set a size for each behavior, and restrict a draw of dyads
  by the neighbor rank of the recipient, for example to the nearest neighbor of
  the actor.
- :class:`~vassi.containers.sampling.KernelExtractor` computes the features of the
  drawn samples. It combines a :term:`kernel <Kernel>`, the compiled computation
  of the features, with the columns and arrays that the kernel reads.
- :class:`~vassi.containers.sampling.NeighborExtractor` computes the features of an
  individual toward its nearest neighbors.
- :class:`~vassi.containers.sampling.CombinedExtractor` puts the columns of several
  extractors side by side, for example the position at a timestamp and
  statistics of a distance over a window.
- :class:`~vassi.containers.sampling.BaseExtractor` is the base class of the
  extractors. Use it as the type of an extractor in your functions.
- :class:`~vassi.containers.sampling.DistanceMatrix` contains the distances between
  the individuals of a group at each timestamp. The sampler uses them to rank
  the neighbors of an animal.

Start with :class:`~vassi.containers.sampling.Sampler`.
:meth:`~vassi.containers.sampling.Sampler.sample_by_categories` draws samples by
behavior and returns their features and labels for the training of a classifier.
:meth:`~vassi.containers.sampling.Sampler.sample` draws from all intervals and
returns the features without labels.
:meth:`~vassi.containers.sampling.Sampler.subsample_indices` returns only the
indices of the samples. Behaviors that can occur at the same time belong to
different :term:`targets <Target>`, each a set of exclusive categories. To draw
samples for several targets, use
:meth:`~vassi.containers.multi_target.MultiTargetDataset.sample_by_categories`
of the dataset.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, override

import numpy as np

from ... import postural_features as postural_features
from ...postural_features.expressions.temporal import Point
from .. import CategoryConfig
from ..dataset import (
    AnnotatedDataset,
    AnnotatedPredictedDataset,
    Dataset,
    PredictedDataset,
)
from ..group import AnnotatedGroup, AnnotatedPredictedGroup, Group, PredictedGroup
from ..scoping import interaction_scope, source_scope

_Array3 = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
_Array2 = np.ndarray[tuple[int, int], np.dtype[np.float64]]
_Array1 = np.ndarray[tuple[int], np.dtype[np.float64]]
_TemporalArray = _Array3 | _Array2
_StaticArray = _Array2 | _Array1

class DistanceMatrix:
    """Distances between the individuals of a group.

    :attr:`~vassi.containers.sampling.DistanceMatrix.matrix` is an array of shape
    ``(T, N, N)`` for ``T`` :term:`timestamps <Timestamp>`, the integer time
    indices of the group, and ``N`` :term:`individuals <Individual>`, the
    tracked animals in it. Entry ``(t, i, j)`` is the smallest Euclidean
    distance from a keypoint of individual ``i`` to a keypoint of individual
    ``j`` at timestamp ``start + t``. The array covers the timestamps from
    :attr:`~vassi.containers.sampling.DistanceMatrix.start` to
    :attr:`~vassi.containers.sampling.DistanceMatrix.stop`, both included.
    :attr:`~vassi.containers.sampling.DistanceMatrix.individuals` maps the id of each
    individual to its index in the matrix.

    :meth:`~vassi.containers.group.Group.distance_matrix` can take different keypoints
    for the two sides, such as the head of ``i`` and the whole body of ``j``.
    Entry ``(t, j, i)`` is then the distance from the head of ``j`` to the body
    of ``i``. If both sides have the same keypoints, the matrix is symmetric.
    This applies to every matrix that a sampler computes.

    All entries on the diagonal are not-a-number. The entry of two individuals
    is not-a-number at timestamps where one of them lacks keypoints on its side.
    After a selection of dyads, only the timestamps shared within the remaining
    dyads count. :func:`np.isnan <numpy.isnan>` is ``True`` for both kinds of
    entries. You can tell them apart by their position.

    An individual lacks keypoints before its first row, after its last row, and
    where all keypoints of its side are not-a-number. Gaps between its rows are
    filled on loading, as :meth:`~vassi.containers.dataset.Dataset.from_view`
    describes. A filled row contains the keypoints that both neighboring rows
    have.

    :meth:`~vassi.containers.group.Group.distance_matrix` returns one matrix, and
    :meth:`~vassi.containers.dataset.Dataset.distance_matrix` returns one per group.
    The methods of a sampler that select dyads by neighbor rank return them as
    well. These are :meth:`~vassi.containers.sampling.Sampler.where` with
    ``neighbor_rank`` and
    :meth:`~vassi.containers.sampling.Sampler.subsample_foreground_with_other`. You
    cannot create a :class:`~vassi.containers.sampling.DistanceMatrix` directly.
    ``print(matrix)`` shows ``DistanceMatrix(T=8, N=2, start=1, stop=8)``.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.group import Group
        >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> from vassi.trajectory.view import TimestampedView
        >>> # Seven keypoints on a line: x from 0 to 6, and from 10 to 16.
        >>> x = np.arange(7.0) + np.repeat([0.0, 10.0], 8)[:, None]
        >>> keypoints = np.stack([x, np.zeros_like(x)], axis=-1)
        >>> view = multi_subject_timestamped_view(n_subjects=2)
        >>> store = view.to_store().with_column("keypoints", keypoints)
        >>> schema = view.schema.with_identity_key("subject_id")
        >>> group = Group.from_view(
        ...     TimestampedView(store.as_view(), schema), element_type="individual"
        ... )
        >>> body = Point("keypoints", 7)
        >>> first_to_body = group.distance_matrix(body.select([0]), body)
        >>> first_to_body.individuals
        {0: 0, 1: 1}
        >>> first_to_body.matrix[0].tolist()
        [[nan, 10.0], [4.0, nan]]
    """

    @property
    def matrix(
        self,
    ) -> np.ndarray[tuple[int, int, int], np.dtype[np.float64]]:
        """Distances in an array of shape ``(T, N, N)``.

        Entry ``(t, i, j)`` is the distance from individual ``i`` to individual
        ``j``. Row ``i`` contains the distances from actor ``i``.

        Each access copies the distances into a new array. Changes to this array
        do not change the ``DistanceMatrix``. Store the array in a variable if
        you read from it repeatedly.
        """
        ...

    @property
    def start(self) -> int:
        """First timestamp that the matrix covers."""
        ...

    @property
    def stop(self) -> int:
        """Last timestamp that the matrix covers."""
        ...

    @property
    def individuals(self) -> dict[int | str, int]:
        """Mapping from the id of each individual to its index in the matrix.

        Contains the individuals that share a timestamp with another one. After
        a selection of dyads, only the timestamps shared within the remaining
        dyads count. Categorical ids are returned as their string labels, and
        integer ids as :class:`int`.
        """
        ...

    def nearest(
        self, k: int
    ) -> tuple[
        np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int, int, int], np.dtype[np.int32]],
    ]:
        """Return the ``k`` nearest neighbors of each actor and their distances.

        Both arrays have shape ``(T, N, k)``. The first index is the
        :term:`timestamp <Timestamp>`, an integer time index counted from
        :attr:`~vassi.containers.sampling.DistanceMatrix.start`, the second one the
        actor, and the third one the position in the list of neighbors. Position
        0 contains the nearest neighbor and position 1 the next. The distances
        are those in the row of the actor, from its keypoints to those of the
        neighbor. The actor itself is left out, and so are neighbors with a
        not-a-number distance at that timestamp.

        If ``k`` is larger than the number of neighbors with a distance at a
        timestamp, the remaining positions have a not-a-number distance and the
        index ``-1``.

        Neighbors at equal distance are ordered by their index in the matrix,
        and each has a separate position.
        :meth:`~vassi.containers.sampling.DistanceMatrix.rank` gives them the same
        rank.

        Args:
            k: Number of neighbors per actor. ``0`` returns arrays with an empty
                last axis.

        Returns:
            A pair ``(distances, neighbors)``. ``distances`` contains the
            :class:`np.float64 <numpy.float64>` distances in ascending order.
            ``neighbors`` contains the :class:`np.int32 <numpy.int32>` indices
            of these neighbors in
            :attr:`~vassi.containers.sampling.DistanceMatrix.matrix`.

        Raises:
            ValueError: If ``k`` is negative.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     distance_matrix_two_individuals,
            ... )
            >>> distances, neighbors = distance_matrix_two_individuals().nearest(2)
            >>> distances.shape
            (8, 2, 2)
            >>> neighbors[0, 0].tolist()
            [1, -1]
        """
        ...

    def rank(self) -> np.ndarray[tuple[int, int, int], np.dtype[np.int32]]:
        """Return the neighbor rank of every pair at every timestamp.

        The array has the shape ``(T, N, N)`` of
        :attr:`~vassi.containers.sampling.DistanceMatrix.matrix`. Entry ``(t, i, j)``
        is the number of neighbors of actor ``i`` that are closer to it than
        ``j`` at :term:`timestamp <Timestamp>` ``start + t``, an integer time
        index. The nearest neighbor has rank 0. The distances are those in the
        row of the actor.

        Neighbors at equal distance have the same rank. If two neighbors have
        rank 0, the next one has rank 2, and rank 1 is not used.

        An entry is ``-1`` where the distance is not-a-number. This applies to
        the diagonal and to pairs without a distance at that timestamp. Such a
        pair does not change the ranks of the others.

        :meth:`~vassi.containers.sampling.DistanceMatrix.nearest` lists the same
        neighbors in the same order, in two arrays of shape ``(T, N, k)``.
        There, neighbors at equal distance have different positions. A position
        is equal to the rank only where all distances of the actor differ.

        :meth:`~vassi.containers.sampling.Sampler.where` compares its
        ``neighbor_rank`` argument with these ranks.

        Returns:
            An :class:`np.int32 <numpy.int32>` array of shape ``(T, N, N)`` with
            the rank of ``j`` among the neighbors of ``i`` in entry
            ``(t, i, j)``.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     distance_matrix_two_individuals,
            ... )
            >>> ranks = distance_matrix_two_individuals().rank()
            >>> ranks.shape
            (8, 2, 2)
            >>> ranks[0].tolist()
            [[-1, 0], [0, -1]]
        """
        ...

    @override
    def __repr__(self) -> str: ...

class BaseExtractor:
    """Base class of the extractors, which compute the feature matrices.

    An :term:`extractor <Extractor>` computes the :term:`features <Feature>` of
    the elements of a container. An element is an
    :term:`individual <Individual>` or a :term:`dyad <Dyad>`, an ordered pair of
    two individuals. There are three extractors:

    - :class:`~vassi.containers.sampling.KernelExtractor` computes the features of a
      kernel.
    - :class:`~vassi.containers.sampling.NeighborExtractor` computes the features of
      an individual toward its nearest neighbors.
    - :class:`~vassi.containers.sampling.CombinedExtractor` puts the columns of
      several extractors side by side.

    Methods with the argument ``extractor`` accept every extractor. Use this
    class as the type of an extractor in your functions, and with
    ``isinstance``. It does not have a constructor.

    Example:
        >>> from vassi.containers.sampling import BaseExtractor
        >>> from vassi.doc_fixtures.containers import keypoint_kernel_extractor
        >>> def describe(extractor: BaseExtractor) -> str:
        ...     return f"{extractor.num_features} columns, first {extractor.names()[0]}"
        >>> describe(keypoint_kernel_extractor())
        '2 columns, first actor.0.x'
    """

    @property
    def num_features(self) -> int:
        """Number of columns in the feature matrix."""
        ...

    def names(
        self, *, depth: int | None = 0, max_args: int = 4, max_reduce_args: int = 4
    ) -> list[str]:
        """Return the names of the columns of the feature matrix.

        The names of a :class:`~vassi.containers.sampling.KernelExtractor` are those
        of its kernel.
        :meth:`Kernel.names <vassi.postural_features.kernel.Kernel.names>` and
        :meth:`WindowedKernel.names <vassi.postural_features.window.WindowedKernel.names>`
        describe them.

        The other two classes write a prefix and a colon in front of the names of
        the extractors that they contain. The prefix of a
        :class:`~vassi.containers.sampling.NeighborExtractor` is the position of the
        neighbor. ``neighbor 0: distance(...)`` belongs to the nearest neighbor
        and ``neighbor 1: distance(...)`` to the second nearest. The prefix of a
        :class:`~vassi.containers.sampling.CombinedExtractor` is the name in its
        mapping, as in ``own: speed(...)``. ``name.split(": ")[-1]`` is the name
        in the kernel, unless you gave it a name with ``": "``.

        Args:
            depth: How far the names are expanded. ``0``, the default, shows the
                outermost name, such as ``distance(...)``. A positive integer
                replaces that many levels of names with the operations behind
                them, and ``None`` replaces all of them.
            max_args: Largest number of arguments in a name. If there are more,
                a count replaces the last ones. Defaults to ``4``.
            max_reduce_args: The same limit for the name of a reduction such as
                ``sum()``. Defaults to ``4``.

        Returns:
            A list of length ``num_features`` with one name per column, in the
            order of the columns.

        Raises:
            ValueError: If ``depth``, ``max_args`` or ``max_reduce_args`` is
                negative.

        Example:
            >>> from vassi.containers.sampling import CombinedExtractor
            >>> from vassi.doc_fixtures.containers import keypoint_kernel_extractor
            >>> extractor = keypoint_kernel_extractor()
            >>> extractor.names()
            ['actor.0.x', 'actor.0.y']
            >>> CombinedExtractor({"position": extractor}).names()
            ['position: actor.0.x', 'position: actor.0.y']
        """
        ...

class KernelExtractor(BaseExtractor):
    """A :term:`kernel <Kernel>` with the columns and arrays that it reads.

    A kernel is the compiled computation of a set of features, either a
    :class:`~vassi.postural_features.kernel.Kernel` or a
    :class:`~vassi.postural_features.window.WindowedKernel`. Its expressions read
    sources by name, for example ``"actor"`` and ``"recipient"``. The
    :term:`extractor <Extractor>` connects each of these names to a trajectory
    column or an array. Pass it to :meth:`~vassi.containers.sampling.Sampler.sample`
    or :meth:`~vassi.containers.sampling.Sampler.sample_by_categories` to get a
    feature matrix with one row per drawn sample and one column per feature.

    ``actor_sources`` and ``recipient_sources`` map the names of
    :term:`trajectory <Trajectory>` columns, the time series of an individual,
    to the source names of the kernel. For a :term:`dyad <Dyad>`, an ordered
    pair of two individuals, the first mapping reads from the trajectory of the
    actor and the second one from that of the recipient. Both usually name the
    same column of :term:`keypoints <Keypoint>`, the tracked body points.

    A column of points has the shape ``(T, N, 2)``, with the two coordinates of
    ``N`` points at ``T`` timestamps. A column of single values has the shape
    ``(T, N)``. ``N`` is part of the declared shape of the column. It has to be
    the number of points in the expression that reads the source, also if the
    expression selects only some of these points. Declare a column with one
    value per timestamp with the shape ``(1,)`` and fill it with an array of
    shape ``(T, 1)``. If the column is declared with the shape ``None``,
    :meth:`~vassi.containers.sampling.Sampler.sample` raises a :exc:`ValueError`.

    Use ``additional_sources`` and ``static_sources`` to pass
    :class:`np.float64 <numpy.float64>` arrays that are not part of the
    trajectory. The key of an entry is the name that the expression reads, for
    example ``"light"`` for ``Scalar("light", 1)``. An ``additional_sources``
    array has a row for each :term:`timestamp <Timestamp>`, an integer time
    index, of the element that reads it. A dyad has the timestamps that both of
    its trajectories cover. A ``static_sources`` array does not have a time
    axis. :class:`~vassi.containers.scoping.source_scope.Global` lists the shapes. An
    array without a wrapper is read by every element. The other classes of
    :mod:`~vassi.containers.scoping.source_scope` give each actor, recipient, dyad or
    group a separate array.

    Create an extractor with
    ``KernelExtractor(kernel, actor_sources, *, recipient_sources=None,
    additional_sources=None, static_sources=None, order="auto")``. Each source
    that the kernel reads has to be in exactly one of the four source arguments.
    You can also supply a source that the kernel does not read. Its column then
    still has to exist, and an array in ``additional_sources`` still needs a row
    for each timestamp of the element. The arrays are copied.

    ``order`` sets the memory layout of the feature matrix. The default
    ``"auto"`` gives C order for a :class:`~vassi.postural_features.kernel.Kernel` and
    Fortran order for a :class:`~vassi.postural_features.window.WindowedKernel`. A
    windowed kernel also takes ``"C"``. With ``"F"``, a plain kernel raises
    :exc:`ValueError` when the extractor is used.
    :class:`~vassi.containers.sampling.CombinedExtractor` describes the layout of a
    matrix with the columns of several extractors.

    Creating the extractor raises :exc:`ValueError` if a source that the kernel
    reads is not supplied or is supplied twice, or if an array has the wrong
    shape for the kernel. It raises :exc:`TypeError` for an array of another
    element type than :class:`np.float64 <numpy.float64>` and for a ``kernel``
    of another class. A kernel of vectors (dimensionality above 1) raises
    :exc:`ValueError` as well, because a feature matrix has one column per
    feature. Call ``.flatten()`` on the expression before you compile it. The
    kernel then computes the same values, with a name for each component.

    ``print(extractor)`` shows ``KernelExtractor(num_features=2)``.
    :meth:`~vassi.containers.sampling.BaseExtractor.names` returns the names of the
    columns, which are those of the kernel.

    Example:
        >>> import numpy as np
        >>> from vassi.containers.sampling import KernelExtractor, Sampler
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> from vassi.postural_features import concatenate
        >>> from vassi.postural_features.expressions.temporal import Point, Scalar
        >>> kernel = concatenate(
        ...     [Point("actor", 1).flatten(), Scalar("light", 1)]
        ... ).compile()
        >>> extractor = KernelExtractor(
        ...     kernel,
        ...     actor_sources={"keypoints": "actor"},
        ...     additional_sources={"light": np.arange(8.0).reshape(8, 1)},
        ... )
        >>> extractor.names()
        ['actor.0.x', 'actor.0.y', 'light.0']
        >>> features, _ = Sampler(dataset_two_cages()).sample(1.0, extractor)
        >>> features[:3].tolist()
        [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [2.0, 0.0, 2.0]]

    Note:
        An extractor without ``recipient_sources`` works for individuals and for
        dyads, unless one of its arrays is in a
        :class:`~vassi.containers.scoping.source_scope.Recipient` or a
        :class:`~vassi.containers.scoping.source_scope.Dyad`. These two need dyads or
        a :class:`~vassi.containers.sampling.NeighborExtractor` around the extractor.
        For a dyad, an extractor without ``recipient_sources`` reads only the
        :term:`trajectory <Trajectory>` of the actor. The features from the
        trajectory are then the same for all dyads of one actor, at the
        timestamps that the dyads share. Features with a window or a shift can
        differ near the first and last timestamp of a dyad.

    Warning:
        Row 0 of an ``additional_sources`` array is read at the first timestamp
        of each element. Elements with the same number of timestamps can start
        at different ones, such as two dyads of one actor or two individuals of
        one group. If both read the same array, one of them gets shifted rows
        without an error. Pass a separate array for each element, for dyads with
        :class:`~vassi.containers.scoping.source_scope.Dyad`, or store the values in a
        column of the trajectory, which is cut to the timestamps of each
        element.

    Warning:
        Some checks need the container. They run when the extractor is used, for
        example in :meth:`~vassi.containers.sampling.Sampler.sample` or
        :meth:`~vassi.containers.dataset.Dataset.predict`. A column that does not
        exist raises :exc:`KeyError`, and a column of another element type
        raises :exc:`TypeError`. A :exc:`ValueError` is raised for a column of
        another shape than the kernel reads, for an ``additional_sources`` array
        with more or fewer rows than the element has timestamps, and for a class
        of :mod:`~vassi.containers.scoping.source_scope` without an array for an
        element. It is also raised for a container of individuals if the kernel
        reads a source from ``recipient_sources``, unless the extractor is
        inside a :class:`~vassi.containers.sampling.NeighborExtractor`.
    """

    def __init__(
        self,
        kernel: postural_features.kernel.Kernel
        | postural_features.window.WindowedKernel,
        actor_sources: Mapping[str, str],
        *,
        recipient_sources: Mapping[str, str] | None = None,
        additional_sources: Mapping[
            str,
            _TemporalArray
            | source_scope.Global[_TemporalArray]
            | source_scope.Actor[_TemporalArray]
            | source_scope.Recipient[_TemporalArray]
            | source_scope.Dyad[_TemporalArray]
            | source_scope.Group[_TemporalArray],
        ]
        | None = None,
        static_sources: Mapping[
            str,
            _StaticArray
            | source_scope.Global[_StaticArray]
            | source_scope.Actor[_StaticArray]
            | source_scope.Recipient[_StaticArray]
            | source_scope.Dyad[_StaticArray]
            | source_scope.Group[_StaticArray],
        ]
        | None = None,
        order: Literal["C", "F", "auto"] = "auto",
    ) -> None: ...
    @property
    def kernel(
        self,
    ) -> postural_features.kernel.Kernel | postural_features.window.WindowedKernel:
        """Kernel that computes the features.

        Each access returns a new object, and
        ``extractor.kernel is extractor.kernel`` is ``False``. All these objects
        have the feature names, the number of features and the computed values
        of the kernel that was passed.
        """
        ...

    @override
    def __repr__(self) -> str: ...

class NeighborExtractor(BaseExtractor):
    """Features of an individual toward its nearest neighbors.

    A :term:`sample <Sample>` contains the features of one
    :term:`individual <Individual>` toward each of its ``k`` nearest neighbors
    at one :term:`timestamp <Timestamp>`, a time index of the group. Use the
    extractor if a behavior depends on the animals around an individual. The
    neighbors are chosen again at every timestamp.

    The features come from an extractor for :term:`dyads <Dyad>`, ordered pairs
    of an actor and a recipient. The individual is the actor, and the neighbor
    is the recipient. The columns of a neighbor have the values of this dyad at
    the same timestamp, as in a dataset with ``element_type="dyad"``. Features
    with a :term:`window <Window>` read the trajectories of the same neighbor in
    the whole window, also where another individual is closer. The window
    contains only timestamps that both individuals have.

    The columns of the nearest neighbor come first, then those of the second
    nearest, and so on, in the order of
    :meth:`DistanceMatrix.nearest <vassi.containers.sampling.DistanceMatrix.nearest>`.
    If fewer than ``k`` neighbors have a distance at a timestamp, the columns of
    the missing ones are not-a-number. ``RandomForestClassifier`` of
    ``scikit-learn`` and ``xgboost.XGBClassifier`` accept such values. Some
    other classifiers, such as ``LogisticRegression``, raise an error.

    In a dataset of dyads, the neighbors are those of the actor. The recipient
    of the dyad is left out, and the nearest neighbor is the closest individual
    that is neither of the two. In a group of two individuals, all columns are
    not-a-number.

    Every individual with which the group was created can be a neighbor. An
    individual that
    :meth:`~vassi.containers.dataset.Dataset.with_selection`,
    :meth:`~vassi.containers.dataset.Dataset.split` or
    :meth:`~vassi.containers.dataset.Dataset.k_fold` leaves out stays a neighbor of
    the others. To exclude an individual with incorrect keypoints altogether,
    leave out its rows before you create the dataset. A single
    :class:`~vassi.containers.individual.Individual` or :class:`~vassi.containers.dyad.Dyad`
    has neighbors if you take it from a group. One that you create from
    trajectories raises :exc:`ValueError`.

    The extractor does not contain any trajectories. The same one computes the
    features of the training data and of a new dataset. Landmarks and other
    arrays belong to the extractor for dyads. A new dataset with other landmarks
    needs a new extractor. To add features of the individual alone, such as its
    speed, use a :class:`~vassi.containers.sampling.CombinedExtractor`.

    The matrix has the memory order of the extractor for dyads.

    ``print(extractor)`` shows ``NeighborExtractor(num_features=2, k=2)``.

    Example:
        >>> from vassi.containers.sampling import KernelExtractor, NeighborExtractor
        >>> from vassi.doc_fixtures.containers import dataset_three_individuals
        >>> from vassi.postural_features.common import distance
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> gap = distance(Point("actor", 1), Point("recipient", 1), cross=False)
        >>> toward = KernelExtractor(
        ...     gap.compile(),
        ...     actor_sources={"keypoints": "actor"},
        ...     recipient_sources={"keypoints": "recipient"},
        ... )
        >>> extractor = NeighborExtractor(toward, keypoint_key="keypoints", k=2)
        >>> extractor.names()[1]
        'neighbor 1: distance(<actor.0, recipient.0>)'
        >>> features, _ = dataset_three_individuals().sampler().sample(1.0, extractor)
        >>> # The rats are at x = 0, 1 and 2. These samples are the first of each.
        >>> features[[0, 8, 16]].tolist()
        [[1.0, 2.0], [1.0, 1.0], [1.0, 2.0]]

    Warning:
        Individuals of the test side of a split can be neighbors in samples of
        the train side. If features and labels are the same in both directions, this
        :term:`leakage <Leakage>` of labels between the two sides makes the test
        score too high. To keep all neighbors on one side, pass a
        :class:`~vassi.containers.scoping.grouping_scope.Group` as ``group_by``. It
        maps groups that share animals to the same block, and every other group
        to a block of its own.
    """

    def __init__(
        self,
        extractor: BaseExtractor,
        *,
        keypoint_key: str | Point,
        keypoint_key_other: str | Point | None = None,
        k: int,
    ) -> None:
        """Choose the features and the distances by which the neighbors are ranked.

        The keypoints are given as in
        :meth:`Dataset.distance_matrix <vassi.containers.dataset.Dataset.distance_matrix>`.
        A distance is the smallest one from a keypoint of the individual to a
        keypoint of the neighbor. The extractor reads the columns when a method
        uses it. An unsuitable column then raises the errors of
        :meth:`~vassi.containers.dataset.Dataset.distance_matrix`.

        Args:
            extractor: Extractor for dyads that computes the features toward one
                neighbor, usually a
                :class:`~vassi.containers.sampling.KernelExtractor` with
                ``recipient_sources``. Arrays in a
                :mod:`~vassi.containers.scoping.source_scope` are chosen by the ids of
                the individual and the neighbor. Every individual whose features
                are computed needs an array for each other one with which it
                shares a timestamp. In ``additional_sources``, the array of such
                a pair has one row per shared timestamp.
            keypoint_key: Keypoints of the individual from which the distances
                are measured, as the name of a trajectory column or as a
                :class:`~vassi.postural_features.expressions.temporal.Point` that
                selects some of its points.
            keypoint_key_other: Keypoints of the neighbors, given in the same
                way. Defaults to ``None``, which takes ``keypoint_key``.
            k: Number of neighbors, at least 1. It can be larger than the number
                of neighbors in a group.

        Raises:
            ValueError: If ``k`` is less than 1.
            ValueError: If ``extractor`` does not read any data of the
                recipient. The columns of all neighbors would be equal.
        """
        ...

    @override
    def __repr__(self) -> str: ...

class CombinedExtractor(BaseExtractor):
    """Several extractors with their columns side by side in one matrix.

    Use it to train a classifier on features that a single
    :term:`kernel <Kernel>` cannot compute. For example, a
    :class:`~vassi.postural_features.window.WindowedKernel` computes its statistics
    over a :term:`window <Window>` for all of its features. A second extractor
    adds features without these statistics.

    You do not need it to combine expressions of one kernel. Use
    :func:`~vassi.postural_features.concatenate` for them. One
    :class:`~vassi.postural_features.window.WindowAggregator` can also return the
    values of the features next to their statistics (``passthrough``), and
    statistics over the whole window and over parts of it (``slices``).

    ``CombinedExtractor(extractors)`` takes a mapping from names to extractors
    and copies it. An empty mapping raises :exc:`ValueError`. The columns are in
    the order of the mapping. :meth:`~vassi.containers.sampling.BaseExtractor.names`
    returns the names of the columns, which begin with the name in the mapping.
    The mapping can contain extractors of every class, also a
    :class:`~vassi.containers.sampling.CombinedExtractor`. The matrix has Fortran
    order if one of the extractors has it, and C order otherwise.

    The extractors read the same samples. Each of them has to fit the container.
    An error about one of them begins with its name in the mapping, as in
    ``extractor 'window': ...``.

    ``print(extractor)`` shows the number of columns of each extractor, for
    example
    ``CombinedExtractor(num_features=3, extractors={'position': 2, 'window': 1})``.

    Example:
        >>> from vassi.containers.sampling import CombinedExtractor, KernelExtractor
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> from vassi.postural_features.common import distance
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> from vassi.postural_features.window import WindowAggregator, WindowedKernel
        >>> actor, recipient = Point("actor", 1), Point("recipient", 1)
        >>> position = KernelExtractor(actor.flatten().compile(), {"keypoints": "actor"})
        >>> between = distance(actor, recipient, cross=False).compile()
        >>> largest = WindowedKernel(between, WindowAggregator(3, ["max"]))
        >>> distance_in_window = KernelExtractor(
        ...     largest, {"keypoints": "actor"}, recipient_sources={"keypoints": "recipient"}
        ... )
        >>> extractor = CombinedExtractor(
        ...     {"position": position, "window": distance_in_window}
        ... )
        >>> extractor.names()[1:]
        ['position: actor.0.y', 'window: max[window=3](distance(<actor.0, recipient.0>))']
        >>> features, _ = dataset_two_cages().sampler().sample(1.0, extractor)
        >>> features[0].round(2).tolist()
        [0.0, 0.0, 1.41]
    """

    def __init__(self, extractors: Mapping[str, BaseExtractor]) -> None: ...
    @override
    def __repr__(self) -> str: ...

class Sampler:
    """Random draws of samples from a group or a dataset, stratified by interval.

    A :term:`sample <Sample>` is one :term:`timestamp <Timestamp>`, an integer
    time index, of one :term:`individual <Individual>` or :term:`dyad <Dyad>`,
    an ordered pair of two individuals. The container is a
    :class:`~vassi.containers.group.Group`, a set of individuals observed
    together, or a :class:`~vassi.containers.dataset.Dataset`, a collection of
    groups. It can have annotations and predictions. The index of a sample is
    its position in the arrays of the container that have one entry per
    timestamp. For example, ``container.y[indices]`` gives the labels of drawn
    samples and ``container.y_proba[indices]`` their probabilities.

    A draw returns each sample at most once. It does not change this sampler but
    returns a new one, which also excludes the drawn samples. Its
    :attr:`~vassi.containers.sampling.Sampler.excluded` array contains them, and
    its :attr:`~vassi.containers.sampling.Sampler.pinned` array is empty. Use
    the new sampler for the next draw to get other samples. A second draw from
    this sampler can contain the same samples. If you repeat a call on it
    without a ``random_state``, the result is the same every time.

    Draws are :term:`stratified <Stratified>` by :term:`interval <Interval>`, an
    uninterrupted stretch of timestamps in one category. A draw first reserves
    ``min_per_stratum`` samples for each interval. It then splits the rest of its
    size in proportion to the eligible samples that are left in each interval.
    A sample is eligible if it is neither excluded nor pinned. The draw treats an
    unlabeled stretch like an interval. In a container without annotations, each
    individual or dyad counts as one interval.

    :meth:`~vassi.containers.sampling.Sampler.sample` and
    :meth:`~vassi.containers.sampling.Sampler.subsample_indices` draw from all
    intervals and do not balance the categories. A category with more eligible
    timestamps gets more samples, and the reservation raises the share of a
    category that consists of many short intervals.
    :meth:`~vassi.containers.sampling.Sampler.sample_by_categories` and
    :meth:`~vassi.containers.sampling.Sampler.subsample_indices_by_categories`
    take a size for each category and split it over the intervals of this
    category in the same way. Use them to train a classifier if some behaviors
    are much rarer than others.

    The methods whose name starts with ``sample`` compute the features of the
    drawn samples with an :term:`extractor <Extractor>`, for example a
    :class:`~vassi.containers.sampling.KernelExtractor`. Those that start with
    ``subsample`` return the indices of the samples.
    :meth:`~vassi.containers.sampling.Sampler.sample_from` and
    :meth:`~vassi.containers.sampling.Sampler.subsample_indices_from` draw from
    samples that you pass. For annotated dyads,
    :meth:`~vassi.containers.sampling.Sampler.where` returns the samples with a
    given behavior or neighbor rank without a draw, and
    :meth:`~vassi.containers.sampling.Sampler.subsample_foreground_with_other`
    draws samples in which the actor is active toward another recipient.

    Create a sampler with ``Sampler(container, *, random_state=None)`` or with
    ``container.sampler(random_state=None)``. ``random_state`` is the seed of
    the random generator of the sampler. It is an :class:`int` or a
    :class:`numpy.random.Generator`, from which one number is drawn as the seed.
    With the default ``None``, the operating system supplies the seed, and a
    second run of the same code draws other samples.

    Each draw has a ``random_state`` too. With ``None``, it uses the generator
    of the sampler, and the new sampler continues where this draw stopped. A
    seed or a :class:`numpy.random.Generator` applies to this draw only, and the
    new sampler has the same generator state as this one.

    ``print(sampler)`` shows
    ``Sampler(AnnotatedDataset[Dyad], samples=32, excluded=0)``, with the class
    of the container, its number of samples and the number of excluded ones.

    Example:
        >>> from vassi.containers.sampling import Sampler
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> annotated = annotated_dataset_two_cages()
        >>> sampler = Sampler(annotated, random_state=0)
        >>> indices, sampler_after = sampler.subsample_indices(8, random_state=0)
        >>> indices.shape
        (8,)

    Note:
        A sampling function for
        :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` or
        :meth:`~vassi.containers.dataset.AnnotatedDataset.fit` receives a
        ``random_state``. Pass it to the draw. Otherwise the draw uses the
        generator of the sampler.
    """

    def __init__(
        self,
        container: AnnotatedGroup
        | AnnotatedDataset
        | PredictedGroup
        | PredictedDataset
        | AnnotatedPredictedGroup
        | AnnotatedPredictedDataset
        | Group
        | Dataset,
        *,
        random_state: int | np.random.Generator | None = None,
    ) -> None: ...
    @property
    def excluded(self) -> np.ndarray[tuple[int], np.dtype[np.uint64]]:
        """Indices of the samples that later draws leave out, in ascending order."""
        ...

    @property
    def pinned(self) -> np.ndarray[tuple[int], np.dtype[np.uint64]]:
        """Indices of samples that the next draw has to return, in ascending order."""
        ...

    def reset(self) -> Sampler:
        """Return a sampler without excluded and pinned samples.

        The new sampler has the same container and the same generator state. Its
        next draw can return any sample again.

        Returns:
            A new :class:`~vassi.containers.sampling.Sampler` with empty
            :attr:`~vassi.containers.sampling.Sampler.excluded` and
            :attr:`~vassi.containers.sampling.Sampler.pinned` arrays.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> _, after_draw = sampler.subsample_indices(8, random_state=0)
            >>> len(after_draw.excluded)
            8
            >>> fresh = after_draw.reset()
            >>> len(fresh.excluded)
            0
        """
        ...

    def with_pinned(
        self,
        indices: np.ndarray[tuple[int], np.dtype[np.int64]]
        | np.ndarray[tuple[int], np.dtype[np.uint64]],
    ) -> Sampler:
        """Return a sampler whose next draw includes the given samples.

        The samples are added to the pinned ones. After ``[0, 1]`` and then
        ``[1, 2]``, the samples ``[0, 1, 2]`` are pinned. The excluded samples
        stay the same.

        The next draw returns every pinned sample and fills the rest of its size
        with a stratified draw from the other samples that the call allows. The
        result is in ascending order, including the pinned samples. The samples
        are pinned for one draw, and the sampler that it returns does not pin
        any.

        Note:
            Every pinned sample is returned, also if there are more of them than
            the size of the draw. The result then has more samples than that
            size.

        Args:
            indices: 1-D array of sample indices, signed or unsigned 64-bit
                integers. They have to be samples of the container that are not
                in :attr:`~vassi.containers.sampling.Sampler.excluded`.

        Returns:
            A new :class:`~vassi.containers.sampling.Sampler` with the given
            samples added to :attr:`~vassi.containers.sampling.Sampler.pinned`.

        Raises:
            IndexError: If an index is past the last sample of the container.
            ValueError: If an index is excluded or negative.

        Example:
            >>> import numpy as np
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> sampler = sampler.with_pinned(np.array([0, 1], dtype=np.uint64))
            >>> sampler = sampler.with_pinned(np.array([1, 2], dtype=np.uint64))
            >>> sampler.pinned.tolist()
            [0, 1, 2]
        """
        ...

    def with_excluded(
        self,
        indices: np.ndarray[tuple[int], np.dtype[np.int64]]
        | np.ndarray[tuple[int], np.dtype[np.uint64]],
    ) -> Sampler:
        """Return a sampler that leaves out the given samples in all later draws.

        The samples are added to the excluded ones, and each later draw adds its
        samples too. The pinned samples stay the same.
        :meth:`~vassi.containers.sampling.Sampler.reset` removes all exclusions.

        Args:
            indices: 1-D array of sample indices, signed or unsigned 64-bit
                integers. They have to be samples of the container that are not
                in :attr:`~vassi.containers.sampling.Sampler.pinned`. A sample
                cannot be both pinned and excluded.

        Returns:
            A new :class:`~vassi.containers.sampling.Sampler` with the given
            samples added to :attr:`~vassi.containers.sampling.Sampler.excluded`.

        Raises:
            IndexError: If an index is past the last sample of the container.
            ValueError: If an index is pinned or negative.

        Example:
            >>> import numpy as np
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> sampler = sampler.with_excluded(np.array([0, 1], dtype=np.uint64))
            >>> sampler.excluded.tolist()
            [0, 1]
        """
        ...

    def subsample_indices(
        self,
        size: int | float,
        *,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[np.ndarray[tuple[int], np.dtype[np.uint64]], Sampler]:
        """Draw samples from all intervals and return their indices.

        Every pinned sample is returned. For the rest of ``size``, the draw
        first reserves ``min_per_stratum`` samples for each interval. The
        remainder is split in proportion to the eligible samples that are left
        in each interval. A sample is eligible if it is neither excluded nor
        pinned.

        The draw does not balance the categories. A category with more eligible
        timestamps gets more samples, and the reservation raises the share of a
        category that consists of many short intervals. To set a size for each
        category, use
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices_by_categories`.

        Unlabeled timestamps are drawn like any other. To draw only labeled
        ones, pass ``np.flatnonzero(container.labeled)`` as the ``pool`` of
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices_from`.

        Args:
            size: Number of samples, either as a count (:class:`int`) or as a
                fraction (:class:`float` in ``(0, 1]``) of the samples that are
                not excluded. Pinned samples count toward the size. A fraction
                is rounded to the nearest number of samples, and a half is
                rounded up. If the count is larger than the number of samples
                that are not excluded, all of them are returned without an
                error.
            min_per_stratum: Number of samples to reserve for each interval. An
                interval with fewer eligible samples reserves all of them. If
                the size is too small for all reservations, it is split in
                proportion to them, and some intervals may not get a sample.
                Defaults to ``1``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A pair ``(indices, new_sampler)``. ``indices`` is a 1-D array of the
            drawn samples in ascending order. ``new_sampler`` is a
            :class:`~vassi.containers.sampling.Sampler` that also excludes these
            samples.

        Raises:
            ValueError: If all samples of the container are excluded, or if it
                does not have any.
            ValueError: If ``size`` is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> annotated = annotated_dataset_two_cages()
            >>> sampler = Sampler(annotated, random_state=0)
            >>> indices, sampler_after = sampler.subsample_indices(8, random_state=0)
            >>> indices.shape
            (8,)
            >>> annotated.y[indices].shape
            (8,)

        Note:
            :meth:`Dataset.split <vassi.containers.dataset.Dataset.split>` treats a
            large count differently. It raises an error for a count that is not
            smaller than the number of actors.
        """
        ...

    def subsample_indices_from(
        self,
        pool: np.ndarray[tuple[int], np.dtype[np.int64]]
        | np.ndarray[tuple[int], np.dtype[np.uint64]],
        size: int | float,
        *,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[np.ndarray[tuple[int], np.dtype[np.uint64]], Sampler]:
        """Draw from the given samples and return the indices of the drawn ones.

        Every pinned sample is returned. For the rest of ``size``, the draw
        first reserves ``min_per_stratum`` samples for each interval. The
        remainder is split in proportion to the eligible samples that are left
        in each interval. A sample in ``pool`` is eligible if it is neither
        excluded nor pinned. Indices in ``pool`` that are past the last sample
        or already excluded are ignored without an error.

        Args:
            pool: 1-D array of the sample indices to draw from, signed or
                unsigned 64-bit integers. List each sample once. With repeated
                samples, the draw can return fewer samples than ``size``.
            size: Number of samples, either as a count (:class:`int`) or as a
                fraction (:class:`float` in ``(0, 1]``) of the eligible samples
                of ``pool`` and the pinned ones together. Pinned samples count
                toward the size. A fraction is rounded to the nearest number of
                samples, and a half is rounded up. If the count is larger than
                the number of these samples, all of them are returned without an
                error.
            min_per_stratum: Number of samples to reserve for each interval. An
                interval with fewer eligible samples reserves all of them. If
                the size is too small for all reservations, it is split in
                proportion to them, and some intervals may not get a sample.
                Defaults to ``1``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A pair ``(indices, new_sampler)``. ``indices`` is a 1-D array of the
            drawn samples in ascending order. It includes the samples that are
            pinned with :meth:`~vassi.containers.sampling.Sampler.with_pinned`,
            also those outside ``pool``. ``new_sampler`` is a
            :class:`~vassi.containers.sampling.Sampler` that also excludes all
            these samples.

        Raises:
            ValueError: If ``pool`` is empty, or if every sample in it is
                excluded or past the last sample, unless the sampler has pinned
                samples.
            ValueError: If ``pool`` contains a negative index.
            ValueError: If ``size`` is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples.

        Example:
            >>> import numpy as np
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> pool = np.arange(0, 32, dtype=np.uint64)
            >>> indices, _ = sampler.subsample_indices_from(pool, 8, random_state=0)
            >>> indices.shape
            (8,)
        """
        ...

    def subsample_indices_by_categories(
        self,
        category_sizes: Mapping[str | tuple[str, ...], int | float],
        *,
        background: str | None = None,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[np.ndarray[tuple[int], np.dtype[np.uint64]], CategoryConfig, Sampler]:
        """Draw a number of samples for each category and return their indices.

        Every key of ``category_sizes`` draws from the intervals of its
        categories, stratified as in
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices`. If fewer
        samples are left for a key than its size, all of them are returned
        without an error. A key without samples to draw is skipped, also without
        an error. The result is empty if this applies to every key and the
        sampler does not have pinned samples. Unlabeled timestamps are not
        drawn.

        A tuple of names sets one size for several categories together.
        ``{("a", "b"): 1000}`` draws 1000 samples in total from the timestamps
        of both categories, and ``{"a": 500, "b": 500}`` draws 500 from each.
        The categories of a tuple stay separate in the returned configuration. A
        sample that two keys draw is returned once.

        Every pinned sample is returned, also if it is unlabeled or if
        ``category_sizes`` does not name its category.

        The container has to be annotated. The returned
        :class:`~vassi.containers.CategoryConfig` contains only the categories
        named in ``category_sizes``, also those without a drawn sample. They
        have the same relative order as in the configuration of the container.

        Args:
            category_sizes: Mapping from the name of a category, or a tuple of
                names, to its size. A size is a count (:class:`int`) or a
                fraction (:class:`float` in ``(0, 1]``) of the samples of the
                key that are not excluded. A fraction is rounded to the nearest
                number of samples, and a half is rounded up. Pinned samples
                count toward the size of their category. If the category is in
                two keys, they count toward the first one. For this, single
                names come before tuples, and each of the two kinds has the
                order of ``sorted``.
            background: Name of the category that is the background in the
                returned :class:`~vassi.containers.CategoryConfig`. It has to be one
                of those named in ``category_sizes``. Defaults to ``None``,
                which keeps the background of the container.
            min_per_stratum: Number of samples that each key of
                ``category_sizes`` reserves for each interval of its categories.
                An interval with fewer eligible samples reserves all of them. If
                the size of a key is too small for all its reservations, it is
                split in proportion to them, and some intervals may not get a
                sample. Defaults to ``1``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A triple ``(indices, subset_config, new_sampler)``. ``indices`` is a
            1-D array of the drawn samples in ascending order. ``subset_config``
            is the :class:`~vassi.containers.CategoryConfig` of the named
            categories. Its codes follow the order of these categories and can
            differ from the codes in ``y`` of the container. ``new_sampler`` is
            a :class:`~vassi.containers.sampling.Sampler` that also excludes the
            drawn samples.

        Raises:
            ValueError: If the container is not annotated, or if it does not
                have a category with a given name.
            ValueError: If the background is not one of the categories named in
                ``category_sizes``. This also applies to the background of the
                container if you do not pass ``background``. Give the background
                a size in ``category_sizes``.
            ValueError: If a size is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples. The size of a key without
                samples to draw is not checked.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> sizes = {"approach": 4, "background": 4}
            >>> indices, subset_config, _ = sampler.subsample_indices_by_categories(
            ...     sizes, background="background", random_state=0
            ... )
            >>> indices.shape
            (8,)
        """
        ...

    def sample(
        self,
        size: int | float,
        extractor: BaseExtractor,
        *,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[np.ndarray[tuple[int, int], np.dtype[np.float64]], Sampler]:
        """Draw samples from all intervals and compute their features.

        The method draws the same samples as
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices` with the
        same arguments, and computes their features with ``extractor``.

        Unlabeled timestamps are drawn like any other. To draw only labeled
        ones, pass ``np.flatnonzero(container.labeled)`` as the ``pool`` of
        :meth:`~vassi.containers.sampling.Sampler.sample_from`.

        Args:
            size: Number of samples, either as a count (:class:`int`) or as a
                fraction (:class:`float` in ``(0, 1]``) of the samples that are
                not excluded. Pinned samples count toward the size. A fraction
                is rounded to the nearest number of samples, and a half is
                rounded up. If the count is larger than the number of samples
                that are not excluded, all of them are returned without an
                error.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. Its sources have
                to fit the container of the sampler.
            min_per_stratum: Number of samples to reserve for each interval. An
                interval with fewer eligible samples reserves all of them. If
                the size is too small for all reservations, it is split in
                proportion to them, and some intervals may not get a sample.
                Defaults to ``1``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A pair ``(X, new_sampler)``. ``X`` is a
            :class:`np.float64 <numpy.float64>` array of shape
            ``(n_samples, num_features)``. The samples are in ascending order of
            their index, as in the result of
            :meth:`~vassi.containers.sampling.Sampler.subsample_indices` for the
            same call. ``new_sampler`` is a
            :class:`~vassi.containers.sampling.Sampler` that also excludes the
            drawn samples.

        Raises:
            ValueError: If all samples of the container are excluded, or if it
                does not have any.
            ValueError: If ``size`` is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples.
            ValueError: If a source of the extractor does not fit the container.
            KeyError: If a column of the extractor does not exist in the
                trajectories.
            TypeError: If a column of the extractor does not have the element
                type :class:`np.float64 <numpy.float64>`.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> extractor = keypoint_kernel_extractor()
            >>> X, _ = sampler.sample(8, extractor, random_state=0)
            >>> X.shape == (8, extractor.num_features)
            True
        """
        ...

    def sample_from(
        self,
        pool: np.ndarray[tuple[int], np.dtype[np.int64]]
        | np.ndarray[tuple[int], np.dtype[np.uint64]],
        size: int | float,
        extractor: BaseExtractor,
        *,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[np.ndarray[tuple[int, int], np.dtype[np.float64]], Sampler]:
        """Draw from the given samples and compute the features of the drawn ones.

        The method draws the same samples as
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices_from` with
        the same arguments, and computes their features with ``extractor``.
        Indices in ``pool`` that are past the last sample or already excluded
        are ignored without an error. To draw from the samples with a given
        behavior or neighbor rank, pass the indices that
        :meth:`~vassi.containers.sampling.Sampler.where` returns. With
        ``size=1.0`` and without excluded or pinned samples, the result has the
        features of every sample in ``pool``.

        Args:
            pool: 1-D array of the sample indices to draw from, signed or
                unsigned 64-bit integers. List each sample once. With repeated
                samples, the draw can return fewer samples than ``size``.
            size: Number of samples, either as a count (:class:`int`) or as a
                fraction (:class:`float` in ``(0, 1]``) of the eligible samples
                of ``pool`` and the pinned ones together. Pinned samples count
                toward the size. A fraction is rounded to the nearest number of
                samples, and a half is rounded up. If the count is larger than
                the number of these samples, all of them are returned without an
                error.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. Its sources have
                to fit the container of the sampler.
            min_per_stratum: Number of samples to reserve for each interval. An
                interval with fewer eligible samples reserves all of them. If
                the size is too small for all reservations, it is split in
                proportion to them, and some intervals may not get a sample.
                Defaults to ``1``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A pair ``(X, new_sampler)``. ``X`` is a
            :class:`np.float64 <numpy.float64>` array of shape
            ``(n_samples, num_features)``. The samples are in ascending order of
            their index, as in the result of
            :meth:`~vassi.containers.sampling.Sampler.subsample_indices_from`
            for the same call. They include the samples that are pinned with
            :meth:`~vassi.containers.sampling.Sampler.with_pinned`, also those
            outside ``pool``. ``new_sampler`` is a
            :class:`~vassi.containers.sampling.Sampler` that also excludes all
            these samples.

        Raises:
            ValueError: If ``pool`` is empty, or if every sample in it is
                excluded or past the last sample, unless the sampler has pinned
                samples.
            ValueError: If ``pool`` contains a negative index.
            ValueError: If ``size`` is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples.
            ValueError: If a source of the extractor does not fit the container.
            KeyError: If a column of the extractor does not exist in the
                trajectories.
            TypeError: If a column of the extractor does not have the element
                type :class:`np.float64 <numpy.float64>`.

        Example:
            >>> import numpy as np
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> extractor = keypoint_kernel_extractor()
            >>> pool = np.arange(0, 32, dtype=np.uint64)
            >>> X, _ = sampler.sample_from(pool, 8, extractor, random_state=0)
            >>> X.shape == (8, extractor.num_features)
            True
        """
        ...

    def sample_by_categories(
        self,
        category_sizes: Mapping[str | tuple[str, ...], int | float],
        extractor: BaseExtractor,
        *,
        background: str | None = None,
        min_per_stratum: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[
        tuple[
            np.ndarray[tuple[int, int], np.dtype[np.float64]],
            np.ndarray[tuple[int], np.dtype[np.uint8]],
            CategoryConfig,
        ],
        Sampler,
    ]:
        """Draw a number of samples per category and return their features and labels.

        The method draws the same samples as
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices_by_categories`
        with the same arguments, and computes their features with ``extractor``.
        If fewer samples are left for a key of ``category_sizes`` than its size,
        all of them are returned without an error. A key without samples to draw
        is skipped, also without an error. The result is empty if this applies
        to every key and the sampler does not have pinned samples. Unlabeled
        timestamps are not drawn.

        A tuple of names sets one size for several categories together.
        ``{("a", "b"): 1000}`` draws 1000 samples in total from the timestamps
        of both categories, and ``{"a": 500, "b": 500}`` draws 500 from each.
        The categories of a tuple stay separate in ``y`` and ``subset_config``.
        A sample that two keys draw is returned once.

        Args:
            category_sizes: Mapping from the name of a category, or a tuple of
                names, to its size. A size is a count (:class:`int`) or a
                fraction (:class:`float` in ``(0, 1]``) of the samples of the
                key that are not excluded. A fraction is rounded to the nearest
                number of samples, and a half is rounded up. Pinned samples
                count toward the size of their category. If the category is in
                two keys, they count toward the first one. For this, single
                names come before tuples, and each of the two kinds has the
                order of ``sorted``.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. Its sources have
                to fit the container of the sampler.
            background: Name of the category that is the background in the
                returned :class:`~vassi.containers.CategoryConfig`. It has to be one
                of those named in ``category_sizes``. Defaults to ``None``,
                which keeps the background of the container.
            min_per_stratum: Number of samples that each key of
                ``category_sizes`` reserves for each interval of its categories.
                An interval with fewer eligible samples reserves all of them. If
                the size of a key is too small for all its reservations, it is
                split in proportion to them, and some intervals may not get a
                sample. Defaults to ``1``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A pair ``((X, y, subset_config), new_sampler)``. ``X`` is a
            :class:`np.float64 <numpy.float64>` array of shape
            ``(n_samples, num_features)``, and ``y`` is a 1-D
            :class:`np.uint8 <numpy.uint8>` array with the category code of each
            sample. ``subset_config`` is the
            :class:`~vassi.containers.CategoryConfig` of these codes. It
            contains only the categories named in ``category_sizes``, also those
            without a drawn sample, in the same relative order as in the
            configuration of the container. The codes follow this order and can
            differ from those in ``y`` of the container. The samples in ``X``
            and ``y`` are in ascending order of their index, as in the result of
            :meth:`~vassi.containers.sampling.Sampler.subsample_indices_by_categories`
            for the same call. ``new_sampler`` is a
            :class:`~vassi.containers.sampling.Sampler` that also excludes the
            drawn samples.

        Raises:
            ValueError: If the container is not annotated, if it does not have a
                category with a given name, or if a source of the extractor does
                not fit the container.
            ValueError: If a pinned sample is unlabeled, or if
                ``category_sizes`` does not name its category. Every returned
                sample has a label.
            ValueError: If the background is not one of the categories named in
                ``category_sizes``. This also applies to the background of the
                container if you do not pass ``background``. Give the background
                a size in ``category_sizes``.
            ValueError: If a size is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples. The size of a key without
                samples to draw is not checked.
            KeyError: If a column of the extractor does not exist in the
                trajectories.
            TypeError: If a column of the extractor does not have the element
                type :class:`np.float64 <numpy.float64>`.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> extractor = keypoint_kernel_extractor()
            >>> sizes = {"approach": 4, "background": 4}
            >>> (X, y, cfg), _ = sampler.sample_by_categories(
            ...     sizes, extractor, background="background", random_state=0
            ... )
            >>> X.shape == (8, extractor.num_features)
            True
        """
        ...

    def where(
        self,
        *,
        category: interaction_scope.ThisDyad | interaction_scope.AnyDyad | None = None,
        neighbor_rank: Sequence[int] | None = None,
        not_directed_at_recipient: bool = False,
        keypoint_key: str,
        dm: DistanceMatrix | dict[int | str, DistanceMatrix] | None = None,
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.uint64]],
        DistanceMatrix | dict[int | str, DistanceMatrix] | None,
    ]:
        """Return the samples of dyads that have a given behavior or neighbor rank.

        The container has to consist of annotated dyads. A sample is returned if
        it passes every filter that you set and is not excluded. Without a
        filter, all samples that are not excluded are returned.

        This method does not draw. The same call returns the same samples again,
        and the generator, the excluded samples and the pinned samples of the
        sampler do not change. To draw from the result, pass the indices to
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices_from`, or to
        :meth:`~vassi.containers.sampling.Sampler.sample_from` for the features
        of the samples.

        Args:
            category: The categories to keep, in a
                :class:`~vassi.containers.scoping.interaction_scope.ThisDyad` or an
                :class:`~vassi.containers.scoping.interaction_scope.AnyDyad`.
                :class:`~vassi.containers.scoping.interaction_scope.ThisDyad` keeps
                timestamps at which this dyad is annotated with one of them.
                :class:`~vassi.containers.scoping.interaction_scope.AnyDyad` keeps
                timestamps at which any dyad with the same actor is annotated
                with one of them. Defaults to ``None``, which does not filter by
                category.
            neighbor_rank: List of the ranks to keep. The rank of a timestamp is
                that of the recipient among the neighbors of the actor, as
                :meth:`~vassi.containers.sampling.DistanceMatrix.rank` counts it. Rank
                0 is the nearest neighbor, and rank ``-1`` keeps timestamps
                without a measured distance. The distances are stored for later
                calls with the same ``keypoint_key``, until a call with another
                one replaces them. Defaults to ``None``, which does not filter
                by rank.
            not_directed_at_recipient: When ``True``, keeps only timestamps that
                are labeled as background in this dyad. Timestamps with another
                category and unlabeled ones are left out. To keep only those at
                which the actor is active toward another recipient, add
                ``category=AnyDyad(...)`` with the categories other than the
                background.
                :meth:`~vassi.containers.sampling.Sampler.subsample_foreground_with_other`
                draws such timestamps by neighbor rank. Defaults to ``False``.
            keypoint_key: Name of the keypoint column for the distances. It is
                only read if ``neighbor_rank`` is set.
            dm: Distances to use in this call instead of those of
                ``keypoint_key``. Pass a
                :class:`~vassi.containers.sampling.DistanceMatrix` for a group and a
                mapping ``{group_id: DistanceMatrix}`` for a dataset. A group
                that is missing in the mapping gets its distances from
                ``keypoint_key``. Entries for groups that the dataset does not
                contain are ignored. The ids of the individuals in ``dm`` must
                have the element type of those in the container, with the same
                names in the same order. Those of a dataset fit its selections
                and its groups. A matrix of another group that has the same
                ids and covers the timestamps cannot be detected. Later
                calls do not use ``dm``. In a matrix with different keypoints
                for the two sides, the neighbors are ranked by the distance from
                the actor to them. Defaults to ``None``.

        Returns:
            A pair ``(indices, dm)``. ``indices`` is a 1-D array of all matching
            samples that are not excluded, in ascending order. ``dm`` contains
            the distances if ``neighbor_rank`` is set, and is ``None``
            otherwise. It is a
            :class:`~vassi.containers.sampling.DistanceMatrix` for a group and a
            mapping from group id to matrix for a dataset. For a group whose
            dyads do not have any shared timestamps, ``dm`` is ``None``, and the
            mapping of a dataset leaves such a group out. This method does not
            return a sampler. Use this one for the draw that follows.

        Raises:
            ValueError: If the container does not consist of annotated dyads, or
                if it does not have a category with a given name.
            TypeError: If ``category`` is another type than those listed above.
            TypeError: If ``dm`` is not a matrix for a group or a mapping for a
                dataset, or has a group id of another type.
            ValueError: If ``neighbor_rank`` contains a rank below ``-1``.
            ValueError: If ``neighbor_rank`` is set and the column
                ``keypoint_key`` does not have float values of shape ``(N, 2)``.
            ValueError: If ``dm`` has a group id that the element type of the
                dataset's group ids does not list.
            ValueError: If the ids of the individuals in ``dm`` have another
                element type or another list of names than those in the
                container.
            KeyError: If the trajectories do not have a column
                ``keypoint_key``, or if ``dm`` lacks an individual of the
                container.
            IndexError: If ``dm`` does not cover the timestamps of a dyad.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.containers.scoping.interaction_scope import AnyDyad
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> sampler = Sampler(annotated_dataset_two_cages(), random_state=0)
            >>> indices, dm = sampler.where(
            ...     category=AnyDyad("approach"),
            ...     neighbor_rank=[0],
            ...     keypoint_key="keypoints",
            ... )
            >>> sub, _ = sampler.subsample_indices_from(indices, 4, random_state=0)
            >>> sub.shape
            (4,)
        """
        ...

    def subsample_foreground_with_other(
        self,
        size_per_rank: Mapping[int | tuple[int, ...], int | float],
        *,
        keypoint_key: str,
        min_per_stratum: int = 1,
        dm: DistanceMatrix | dict[int | str, DistanceMatrix] | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.uint64]],
        DistanceMatrix | dict[int | str, DistanceMatrix],
        Sampler,
    ]:
        """Draw timestamps at which the actor is active toward another recipient.

        At these timestamps, the dyad is labeled as background, and another dyad
        with the same actor has a category other than the background. Use them
        as negative examples for a classifier of dyads. ``size_per_rank`` sets
        how many of them to draw for each neighbor rank of the recipient, for
        example more for the nearest neighbor of the actor.

        For each key of ``size_per_rank``, the method draws from the samples
        that :meth:`~vassi.containers.sampling.Sampler.where` returns for the
        ranks of the key, with ``not_directed_at_recipient=True`` and an
        :class:`~vassi.containers.scoping.interaction_scope.AnyDyad` of all
        categories except the background. The draw is stratified as in
        :meth:`~vassi.containers.sampling.Sampler.subsample_indices_from`.
        Unlabeled timestamps are left out.

        To get the features of the drawn samples together with samples of other
        categories, pin them with
        :meth:`~vassi.containers.sampling.Sampler.with_pinned` on the sampler
        from which you drew them, and call
        :meth:`~vassi.containers.sampling.Sampler.sample_by_categories`. There
        they count toward the size of the background. The returned sampler
        excludes the drawn samples and cannot pin them.

        Every pinned sample is returned. It counts toward the size of the first
        key, in ascending order, whose timestamps include it. A pinned sample
        that does not belong to any key is returned in addition to the sizes.

        Args:
            size_per_rank: Mapping from a rank (:class:`int`) or a tuple of
                ranks to a size. A size is a count (:class:`int`) or a fraction
                (:class:`float` in ``(0, 1]``) of the samples of the key that
                are not excluded. Pinned samples of the key count toward its
                size. A fraction is rounded to the nearest number of samples,
                and a half is rounded up. If the count is larger than the number
                of these samples, all of them are returned without an error. A
                sample that two keys draw is returned once. An empty mapping
                does not draw any samples and keeps the
                :attr:`~vassi.containers.sampling.Sampler.pinned` samples for a
                later draw.
            keypoint_key: Name of the keypoint column for the distances.
            min_per_stratum: Number of samples that each key of
                ``size_per_rank`` reserves for each interval with timestamps at
                its ranks. An interval with fewer eligible samples reserves all
                of them. If the size of a key is too small for all its
                reservations, it is split in proportion to them, and some
                intervals may not get a sample. Defaults to ``1``.
            dm: Distances to use in this call instead of those of
                ``keypoint_key``. Pass a
                :class:`~vassi.containers.sampling.DistanceMatrix` for a group and a
                mapping ``{group_id: DistanceMatrix}`` for a dataset. A group
                that is missing in the mapping gets its distances from
                ``keypoint_key``. Entries for groups that the dataset does not
                contain are ignored. The ids of the individuals in ``dm`` must
                have the element type of those in the container, with the same
                names in the same order. Those of a dataset fit its selections
                and its groups. A matrix of another group that has the same
                ids and covers the timestamps cannot be detected. Later
                calls do not use ``dm``. Defaults to ``None``.
            random_state: An :class:`int` seed or a
                :class:`numpy.random.Generator` for this draw only. Defaults to
                ``None``, which uses the generator of the sampler.

        Returns:
            A triple ``(indices, dm, new_sampler)``. ``indices`` is a 1-D array
            of the drawn samples in ascending order. ``dm`` contains the
            distances, as a :class:`~vassi.containers.sampling.DistanceMatrix`
            for a group and as a mapping from group id to matrix for a dataset.
            The mapping leaves out a group whose dyads do not have any shared
            timestamps. ``new_sampler`` is a
            :class:`~vassi.containers.sampling.Sampler` that also excludes the
            returned samples and does not pin any.

        Raises:
            ValueError: If the container does not consist of annotated dyads, or
                if the column ``keypoint_key`` does not have float values of
                shape ``(N, 2)``.
            ValueError: If a key contains a rank below ``-1``.
            ValueError: If a key does not have an eligible sample, unless the
                sampler has pinned samples.
            ValueError: If the container is a group whose dyads do not have any
                shared timestamps.
            ValueError: If a size is negative, 0, a fraction above 1, or a
                fraction that is rounded to 0 samples.
            ValueError: If ``dm`` has a group id that the element type of the
                dataset's group ids does not list.
            ValueError: If the ids of the individuals in ``dm`` have another
                element type or another list of names than those in the
                container.
            KeyError: If the trajectories do not have a column
                ``keypoint_key``, or if ``dm`` lacks an individual of the
                container.
            IndexError: If ``dm`` does not cover the timestamps of a dyad.

        Example:
            >>> from vassi.containers.sampling import Sampler
            >>> from vassi.doc_fixtures.containers import annotated_dataset_three_actors
            >>> from vassi.doc_fixtures.containers import keypoint_kernel_extractor
            >>> sampler = Sampler(annotated_dataset_three_actors(), random_state=0)
            >>> negatives, _, _ = sampler.subsample_foreground_with_other(
            ...     {0: 2}, keypoint_key="keypoints"
            ... )
            >>> (X, y, _), _ = sampler.with_pinned(negatives).sample_by_categories(
            ...     {"approach": 3, "background": 4}, keypoint_kernel_extractor()
            ... )
            >>> negatives.size, y.tolist()
            (2, [1, 0, 0, 1, 0, 1, 0])

        Note:
            A tuple of ranks sets one size for several ranks together.
            ``{(0, 1): 1000}`` draws 1000 samples in total from the timestamps
            at which the recipient has rank 0 or 1, and ``{0: 500, 1: 500}``
            draws 500 from each rank.
        """
        ...

    @override
    def __repr__(self) -> str: ...
