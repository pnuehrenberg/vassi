"""Groups of animals with their trajectories, annotations and predictions.

A :term:`group <Group>` is a set of individuals that were observed together, for
example in one cage or arena. Its elements are either the
:term:`individuals <Individual>`, the tracked animals, or the
:term:`dyads <Dyad>`, the ordered pairs of an :term:`actor <Actor>` and a
:term:`recipient <Recipient>`. There are four classes, one for each combination
of annotations and predictions. :class:`~vassi.containers.group.Group` has only the
:term:`trajectories <Trajectory>`, the time series of the animals.
:class:`~vassi.containers.group.AnnotatedGroup` also has annotations, the ground-truth
category of each :term:`timestamp <Timestamp>`.
:class:`~vassi.containers.group.PredictedGroup` has predictions, the probability of
each category at each timestamp.
:class:`~vassi.containers.group.AnnotatedPredictedGroup` has both, and computes F1
scores and confusion matrices that compare the predictions with the annotations.

The objects do not change after they are created.
:meth:`~vassi.containers.group.Group.with_annotations`,
:meth:`~vassi.containers.group.Group.with_predictions` and
:meth:`~vassi.containers.group.Group.predict` return a new object of the class that
has the added data. :meth:`~vassi.containers.group.Group.with_selection` returns a new
group with some of the elements.

Start with :class:`~vassi.containers.group.Group`, which shows how to create a group
and describes the timestamps of a dyad.
:meth:`~vassi.containers.group.Group.with_annotations` adds annotations from a table
of intervals, and :meth:`~vassi.containers.group.Group.with_predictions` adds the
output of a model. If your data contain several groups, load them with
:meth:`Dataset.from_file <vassi.containers.dataset.Dataset.from_file>` into a
:term:`dataset <Dataset>`, a collection of groups. It has the same methods,
which then apply to all groups.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import EllipsisType
from typing import Literal, Self, overload, override

import numpy as np

from ...columnar_store.dtype import CategoricalDType, IntDType
from ...postural_features.expressions.temporal import Point
from ...tabular_intervals import IntervalTable, QuantizedIntervalTable
from ...trajectory.trajectory import QuantizedTrajectoryView
from ...trajectory.view import TimestampedView
from .. import CategoryConfig
from ..dyad import AnnotatedDyad, AnnotatedPredictedDyad, Dyad, PredictedDyad
from ..individual import (
    AnnotatedIndividual,
    AnnotatedPredictedIndividual,
    Individual,
    PredictedIndividual,
)
from ..protocols import Classifier, OverlapPriority
from ..sampling import BaseExtractor, DistanceMatrix, Sampler
from ..scoping import selection_scope

class GroupIterator[ElementT: Individual | Dyad]:
    """Iterator over the pairs ``(key, element)`` of a group.

    A loop over a :class:`~vassi.containers.group.Group` uses this iterator. The
    elements are in the order that :class:`~vassi.containers.group.Group` describes.
    They have the annotations and predictions of the group. For example, a
    :class:`~vassi.containers.group.PredictedGroup` yields a
    :class:`~vassi.containers.individual.PredictedIndividual` or a
    :class:`~vassi.containers.dyad.PredictedDyad` for each key. An iterator can be
    used once. Call ``iter(group)`` again to start from the beginning.

    Example:
        >>> from vassi.doc_fixtures.containers import group_two_dyads
        >>> group = group_two_dyads()
        >>> for key, element in group:
        ...     print(key, type(element).__name__)
        ...     break
        ('resident', 'intruder') Dyad
    """

    def __iter__(self) -> Self: ...
    def __next__(self) -> tuple[int | str | tuple[int | str, int | str], ElementT]: ...

class Group:
    """A set of :term:`individuals <Individual>` that were observed together,
    for example in one cage or arena.

    The elements of a :term:`group <Group>` are its individuals or its
    :term:`dyads <Dyad>`, ordered pairs of an actor and a recipient. You choose
    them with ``element_type`` when you create the group. With ``"individual"``,
    every animal is one element, and its key is the id of the animal. With
    ``"dyad"``, every ordered pair of two animals is one element, and its key is
    the pair ``(actor, recipient)``. ``n`` animals form ``n * (n - 1)`` dyads,
    because ``(a, b)`` and ``(b, a)`` are two dyads.

    A dyad has only the :term:`timestamps <Timestamp>` that the trajectories of
    both animals contain. A pair without a common timestamp is still an element
    of the group. It has ``0`` timestamps.

    Choose the elements that fit your annotations and features. A table with the
    annotations of dyads has the column ``recipient``, which a group of
    individuals does not accept. An :term:`extractor <Extractor>`, the object
    that computes the features, can read the trajectory of the recipient only in
    a group of dyads. In a group of individuals, a
    :class:`~vassi.containers.sampling.NeighborExtractor` computes features toward
    other animals.

    Create a group with :meth:`~vassi.containers.group.Group.from_file`,
    :meth:`~vassi.containers.group.Group.from_view` or
    :meth:`~vassi.containers.group.Group.from_trajectories`. The class does not have a
    constructor. :meth:`~vassi.containers.group.Group.with_annotations`,
    :meth:`~vassi.containers.group.Group.with_predictions` and
    :meth:`~vassi.containers.group.Group.predict` do not change the group. They return
    a new object, an :class:`~vassi.containers.group.AnnotatedGroup`, a
    :class:`~vassi.containers.group.PredictedGroup` or an
    :class:`~vassi.containers.group.AnnotatedPredictedGroup`.
    :meth:`~vassi.containers.group.Group.with_selection` returns a new object of the
    same class with some of the elements.

    Iterating over a group yields pairs ``(key, element)``, and ``len(group)``
    is the number of elements. The elements are in the order of the actor and
    then of the recipient. Integer ids are in ascending order, and string ids in
    the order in which their :class:`~vassi.columnar_store.dtype.CategoricalDType`
    lists them. The rows of all arrays and tables follow this order.

    ``print(group)`` shows the name of the class, the type of the elements,
    their number and the number of timestamps, for example
    ``Group[Dyad](len=2, num_samples=16)``. Groups are compared by identity. Two
    groups that were created from the same trajectories are not equal.

    Example:
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.containers.group import Group
        >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
        >>> trajectories = {
        ...     "resident": single_subject_trajectory(8).quantize(),
        ...     "intruder": single_subject_trajectory(8).quantize(),
        ... }
        >>> group = Group.from_trajectories(
        ...     trajectories,
        ...     actor_dtype=CategoricalDType(["resident", "intruder"]),
        ...     element_type="dyad",
        ... )
        >>> group
        Group[Dyad](len=2, num_samples=16)
        >>> sorted(group.actors)
        ['intruder', 'resident']

    Note:
        If your data contain several groups, use a :term:`Dataset`, a collection
        of groups. :meth:`Dataset.from_file <vassi.containers.dataset.Dataset.from_file>`
        loads files with several groups, and
        :meth:`~vassi.containers.group.Group.from_file` only files with a single
        group.
    """

    @staticmethod
    def from_trajectories(
        trajectories: dict[int | str, QuantizedTrajectoryView],
        *,
        actor_dtype: type[int] | type[IntDType] | IntDType | CategoricalDType,
        element_type: Literal["individual", "dyad"],
    ) -> Group:
        """Create a group from the trajectories of its individuals.

        The :term:`trajectories <Trajectory>` are the time series of the animals
        at consecutive whole-number timestamps, as returned by
        :meth:`TrajectoryView.quantize <vassi.trajectory.trajectory.TrajectoryView.quantize>`.
        All of them must have the same :term:`timestep <Timestep>`, the spacing
        between consecutive timestamps, and the same time must have the same
        whole-number timestamp in all of them. If the stored timestamps are row
        numbers, they do not show whether the rows of the animals were recorded
        at the same times. Rows of different times are then paired without an
        error.

        Args:
            trajectories: Dict from the id of an individual to its
                :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`. It
                needs at least one individual, and at least two for ``"dyad"``.
            actor_dtype: Type of the ids. Pass :class:`int` or an
                :class:`~vassi.columnar_store.dtype.IntDType` for integer ids, or a
                :class:`~vassi.columnar_store.dtype.CategoricalDType` that lists the
                string ids.
            element_type: ``"individual"`` for one element per individual, or
                ``"dyad"`` for one per ordered pair of two individuals.

        Returns:
            A new :class:`~vassi.containers.group.Group` with these trajectories.

        Raises:
            ValueError: If ``element_type`` is neither ``"individual"`` nor
                ``"dyad"``.
            ValueError: If ``trajectories`` is empty, or if it has a single
                individual and ``element_type`` is ``"dyad"``.
            ValueError: If a string id is not in the categories of
                ``actor_dtype``.
            TypeError: If an id is a string and ``actor_dtype`` is an integer
                type, or if it is an integer and ``actor_dtype`` is categorical.
            ValueError: If the stored timestamps show that the same time has
                different whole-number timestamps in two trajectories.

        Example:
            >>> from vassi.containers.group import Group
            >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
            >>> trajectory = single_subject_trajectory(8).quantize()
            >>> Group.from_trajectories(
            ...     {7: trajectory, 9: trajectory}, actor_dtype=int, element_type="individual"
            ... )
            Group[Individual](len=2, num_samples=16)
        """
        ...

    @staticmethod
    def from_view(
        view: TimestampedView,
        *,
        element_type: Literal["individual", "dyad"],
    ) -> Group:
        """Create a group from a timestamped view with a single group.

        The column that the :class:`~vassi.trajectory.Schema` of the view declares as
        ``identity_key`` contains the ids of the individuals. The rows of each
        individual become a :term:`trajectory <Trajectory>`, a time series with
        whole-number timestamps. Such a timestamp is the time divided by the
        :term:`timestep <Timestep>`, the spacing between consecutive timestamps.
        Timestamps that are missing between the first and the last row of an
        individual are filled, and a dyad contains them like all others.
        :meth:`Dataset.from_view <vassi.containers.dataset.Dataset.from_view>`
        describes the conversion and the filling.

        If the schema does not declare a timestep, one is inferred for the whole
        group in the way that is described there. Declare it with
        :meth:`Schema.with_timestep <vassi.trajectory.Schema.with_timestep>` if you
        know it.

        If the schema does not have a ``group_key``, all individuals of the view
        form one group, also if they were not observed together.

        Args:
            view: The :class:`~vassi.trajectory.view.TimestampedView` before any call
                of :meth:`~vassi.trajectory.view.TimestampedView.sort`. The rows of an
                individual must be adjacent, and can have any order among
                themselves. Sorting by time mixes the rows of the individuals,
                and a :class:`~vassi.trajectory.view.SortedTimestampedView` is not
                accepted.
            element_type: ``"individual"`` for one element per individual, or
                ``"dyad"`` for one per ordered pair of two individuals.

        Returns:
            A new :class:`~vassi.containers.group.Group` with the individuals of the
            view.

        Raises:
            TypeError: If ``view`` is a
                :class:`~vassi.trajectory.view.SortedTimestampedView`.
            ValueError: If ``element_type`` is neither ``"individual"`` nor
                ``"dyad"``.
            ValueError: If the schema of the view does not have an
                ``identity_key``, or if the rows of an individual are not
                adjacent.
            ValueError: If the schema has a ``group_key`` and the view contains
                more than one group.
                :meth:`Dataset.from_view <vassi.containers.dataset.Dataset.from_view>`
                accepts such views.
            ValueError: If ``element_type`` is ``"dyad"`` and the view has a
                single individual.
            ValueError: If the timestamps of two individuals do not differ by a
                whole number of timesteps.
            ValueError: If the declared timestep does not divide the time
                between the first and the last timestamp of an individual.
            ValueError: If a row would not be used at the declared timestep, for
                example because the timestep is twice the spacing of the rows,
                or because a single row is just before another one. The message
                names the individual and the timestamp of the first such row.
                Declare the spacing of the rows with
                :meth:`~vassi.trajectory.Schema.with_timestep`, or load without the
                rows that are not a whole number of timesteps after the first
                row of the individual.
            ValueError: If the schema does not declare a timestep and none can
                be inferred, for example because every individual has a single
                row, or because none of the timesteps of the individuals fits
                the timestamps of all others.
            ValueError: If filling the gaps of an individual at an inferred
                timestep adds more than 1 GiB.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.store import DataStore
            >>> from vassi.containers.group import Group
            >>> from vassi.trajectory import Schema
            >>> from vassi.trajectory.view import TimestampedView
            >>> schema = Schema().column("time", float, None).with_timestamp_key("time")
            >>> schema = schema.column("mouse", int, None).with_identity_key("mouse")
            >>> schema = schema.with_timestep(0.04)
            >>> store = DataStore(schema).with_column("time", np.tile([0.0, 0.04, 0.08], 2))
            >>> store = store.with_column("mouse", np.repeat([7, 9], 3))
            >>> Group.from_view(TimestampedView(store.as_view(), schema), element_type="dyad")
            Group[Dyad](len=2, num_samples=6)
        """
        ...

    @staticmethod
    def from_file(
        path: Path | str,
        *,
        element_type: Literal["individual", "dyad"],
        mmap_threshold: int | None = 0,
    ) -> Group:
        """Create a group from an Arrow IPC file with a single group.

        The method takes the trajectory :class:`~vassi.trajectory.Schema` from the
        metadata of the file and creates the group in the same way as
        :meth:`~vassi.containers.group.Group.from_view`. Load a file with several
        groups with
        :meth:`Dataset.from_file <vassi.containers.dataset.Dataset.from_file>`.

        If the stored schema does not declare a :term:`timestep <Timestep>`, the
        spacing between consecutive timestamps, one is inferred for the whole
        group. :meth:`Dataset.from_view <vassi.containers.dataset.Dataset.from_view>`
        describes how, and which data need a declared one.

        Args:
            path: Path of the file. Write it with
                :meth:`DataStore.to_file <vassi.columnar_store.store.DataStore.to_file>`
                from a store with a trajectory :class:`~vassi.trajectory.Schema`. It
                has one row per timestamp and individual, and the rows of an
                individual must be adjacent. A file that other software wrote
                lacks the metadata of the columns.
            element_type: ``"individual"`` for one element per individual, or
                ``"dyad"`` for one per ordered pair of two individuals.
            mmap_threshold: Size in bytes. Columns with more bytes are
                memory-mapped. Their data stays in the file and is read when it
                is used. This needs less memory, but the access can be slower.
                The other columns are copied into memory. The file must stay
                available as long as the group is in use. Defaults to ``0``,
                which maps every column. ``None`` copies every column.

        Returns:
            A new :class:`~vassi.containers.group.Group` with the individuals of the
            file.

        Raises:
            ValueError: If ``element_type`` is neither ``"individual"`` nor
                ``"dyad"``.
            ValueError: If ``mmap_threshold`` is negative.
            ValueError: If the metadata of a column is missing or invalid, or if
                the stored schema does not have a timestamp key.
            ValueError: If the file does not contain exactly one record batch, a
                block of rows, or if a column contains a null (a missing value).
            ValueError: If the data does not meet one of the conditions of
                :meth:`~vassi.containers.group.Group.from_view`.
            IOError: If the file cannot be opened or is not an Arrow IPC file.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> from vassi.containers.group import Group
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> from vassi.trajectory.view import TimestampedView
            >>> view = multi_subject_timestamped_view()
            >>> schema = view.schema.with_identity_key("subject_id")
            >>> store = TimestampedView(view.as_collection(), schema).to_store()
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = Path(directory) / "tracks.arrow"
            ...     store.to_file(path)
            ...     Group.from_file(path, element_type="individual")
            Group[Individual](len=3, num_samples=24)
        """
        ...

    def __len__(self) -> int: ...
    @property
    def num_samples(self) -> int:
        """Number of timestamps, summed over all elements.

        A timestamp is counted in every element that has it. In a group of
        dyads, a timestamp that two individuals share is counted for ``(a, b)``
        and for ``(b, a)``. A dyad without a common timestamp counts as ``0``.
        """
        ...

    @property
    def actors(self) -> set[int | str]:
        """Ids of the individuals that are the actor of an element.

        In a group of individuals, these are all individuals. In a group of
        dyads, an individual can also be in the group as a recipient only, for
        example after :meth:`~vassi.containers.group.Group.with_selection`.
        :attr:`~vassi.containers.group.Group.individuals` contains it too.
        """
        ...

    @property
    def individuals(self) -> set[int | str]:
        """Ids of all individuals, actors and recipients.

        In a group of individuals, this is the same set as
        :attr:`~vassi.containers.group.Group.actors`. In a group of dyads, it also
        contains the individuals that are only recipients.
        """
        ...

    def get(self, key: int | str | tuple[int | str, int | str]) -> Individual | Dyad:
        """Return the element with the given key.

        The element keeps in memory the trajectories of all individuals with
        which the group was created. A
        :class:`~vassi.containers.sampling.NeighborExtractor` reads them.

        Args:
            key: Id of the individual, or the tuple ``(actor, recipient)`` in a
                group of dyads.

        Returns:
            An :class:`~vassi.containers.individual.Individual` or a
            :class:`~vassi.containers.dyad.Dyad` with the annotations and predictions
            that the group has for it. Its class is the one that belongs to the
            group, for example :class:`~vassi.containers.dyad.AnnotatedDyad` for an
            :class:`~vassi.containers.group.AnnotatedGroup`.

        Raises:
            KeyError: If ``key`` is not in this group.
            TypeError: If ``key`` is not a tuple in a group of dyads, or is a
                tuple in a group of individuals.
            TypeError: If an id is a string in a group with integer ids, or an
                integer in a group with string ids.
            ValueError: If the key of a dyad does not have exactly two entries.

        Example:
            >>> from vassi.doc_fixtures.containers import group_two_dyads
            >>> group = group_two_dyads()
            >>> dyad = group.get(("resident", "intruder"))
            >>> dyad.num_samples
            8
        """
        ...

    def __iter__(self) -> GroupIterator[Individual | Dyad]: ...
    def describe(self) -> list[dict[str, int | None]]:
        """List the intervals of equal labels.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category. The list treats a stretch without a label like
        an interval. Intervals end at the border of an element.

        Returns:
            A list with one dict per interval, in the order of the elements and
            then of the timestamps. ``"global_start"`` is the position of its
            first timestamp, counted from 0 over all elements. ``"len"`` is its
            number of timestamps. ``"category_code"`` is the position of its
            category in the configuration of the annotations, or ``None`` for
            timestamps without a label. All timestamps of a group without
            annotations have ``None``.

        Example:
            >>> from vassi.doc_fixtures.containers import group_two_dyads
            >>> group = group_two_dyads()
            >>> group.describe()[0]
            {'global_start': 0, 'len': 8, 'category_code': None}
        """
        ...

    def distance_matrix(
        self,
        keypoint_key: str | Point,
        keypoint_key_other: str | Point | None = None,
    ) -> DistanceMatrix:
        """Compute the smallest distances between the individuals of this group.

        Entry ``(t, i, j)`` of the matrix is the smallest distance from the
        :term:`keypoints <Keypoint>` of individual ``i`` to those of individual
        ``j``. Keypoints are tracked body points such as a nose or a tail base.
        ``keypoint_key`` gives the keypoints of ``i``, and
        ``keypoint_key_other`` gives those of ``j``.

        With ``keypoint_key`` alone, both sides have the same keypoints and the
        matrix is symmetric. Different keypoints for the two sides give a
        directed matrix. Entry ``(t, i, j)`` can be the distance from the head
        of ``i`` to the body of ``j``. Entry ``(t, j, i)`` is then the distance
        from the head of ``j`` to the body of ``i``.

        The matrix covers the individuals that share a timestamp with another
        one, and leaves out all others. Its time window goes from the first to
        the last timestamp that two individuals share. A group of individuals
        and the group of all their dyads give the same matrix. After a selection
        of dyads, only the timestamps shared within the remaining dyads count.
        After a selection of individuals, the matrix contains only the remaining
        ones. A :class:`~vassi.containers.sampling.NeighborExtractor` still uses the
        others as neighbors.

        :meth:`Sampler.where <vassi.containers.sampling.Sampler.where>` computes the
        matrix of ``keypoint_key`` alone when it filters on ``neighbor_rank``.
        To use a directed matrix there, pass it as ``dm``.

        Args:
            keypoint_key: Keypoints of individual ``i``. The name of a
                trajectory column stands for all its keypoints. To use some of
                them, call
                :meth:`~vassi.postural_features.expressions.temporal.Point.select` on
                a :class:`~vassi.postural_features.expressions.temporal.Point` with
                that name. A selection by keypoint name needs a
                :class:`~vassi.postural_features.Layout`. The column is float-valued
                with a declared trailing shape of ``(K, 2)``, one ``(x, y)``
                pair per keypoint.
            keypoint_key_other: Keypoints of individual ``j``, given in the same
                way. They can come from another column with another number of
                keypoints. Defaults to ``None``, which takes ``keypoint_key``.

        Returns:
            A :class:`~vassi.containers.sampling.DistanceMatrix` over the covered
            individuals. The example in the documentation of that class has
            different keypoints for the two sides.

        Raises:
            KeyError: If a column does not exist in the trajectories.
            ValueError: If the element type or the declared shape of a column is
                not that of a keypoint column.
            ValueError: If two covered individuals have different numbers of
                keypoints in a column.
            ValueError: If the cardinality of a
                :class:`~vassi.postural_features.expressions.temporal.Point` is not
                the number of keypoints in its column, or if its selection is
                empty.
            ValueError: If a
                :class:`~vassi.postural_features.expressions.temporal.Point` is the
                result of an operation other than a selection, for example of
                ``define()``, ``cache()`` or ``absolute()``.
            ValueError: If no two individuals of this group share a timestamp.

        Example:
            >>> from vassi.doc_fixtures.containers import group_two_dyads
            >>> group = group_two_dyads()
            >>> matrix = group.distance_matrix("keypoints")
            >>> matrix.matrix.shape
            (8, 2, 2)
            >>> matrix.individuals
            {'resident': 0, 'intruder': 1}
        """
        ...

    def element_ranges(
        self,
    ) -> list[tuple[int | str | tuple[int | str, int | str], int, int]]:
        """List the range of rows of each element.

        The arrays with one row per timestamp, such as
        :attr:`AnnotatedGroup.y <vassi.containers.group.AnnotatedGroup.y>` and
        :attr:`PredictedGroup.y_proba <vassi.containers.group.PredictedGroup.y_proba>`,
        contain the rows of all elements one after the other. ``y[start:stop]``
        are the rows of one element. For a dyad without a common timestamp,
        ``start`` and ``stop`` are equal.

        Returns:
            A list with one tuple ``(key, start, stop)`` per element, in the
            order in which the group iterates. The key is the id of an
            individual, or the pair ``(actor, recipient)`` of a dyad. Together,
            the ranges contain every row once.

        Example:
            >>> from vassi.doc_fixtures.containers import group_two_dyads
            >>> for key, start, stop in group_two_dyads().element_ranges():
            ...     print(key, start, stop)
            ('resident', 'intruder') 0 8
            ('intruder', 'resident') 8 16
        """
        ...

    def sampler(
        self, *, random_state: int | np.random.Generator | None = None
    ) -> Sampler:
        """Create a sampler that draws samples from this group.

        ``group.sampler(random_state=0)`` is the same as
        ``Sampler(group, random_state=0)``. The methods of a
        :class:`~vassi.containers.sampling.Sampler` do not change it but return
        a new one. The sampler that a draw returns leaves out the drawn
        :term:`samples <Sample>`, single timestamps of individuals or dyads. Use
        it for the next draw to get other samples. Samples that you pin with
        :meth:`Sampler.with_pinned <vassi.containers.sampling.Sampler.with_pinned>`
        are part of the next draw.

        Args:
            random_state: Seed of the random generator, an :class:`int` or a
                :class:`numpy.random.Generator`, from which one number is drawn
                as the seed. Defaults to ``None``. The operating system then
                supplies the seed, and a second run of the same code draws other
                samples.

        Returns:
            A new :class:`~vassi.containers.sampling.Sampler` without excluded and
            pinned samples.

        Example:
            >>> from vassi.doc_fixtures.containers import group_two_dyads
            >>> group = group_two_dyads()
            >>> group.sampler(random_state=0)
            Sampler(Group[Dyad], samples=16, excluded=0)
        """
        ...

    @overload
    def with_annotations(
        self: PredictedGroup | AnnotatedPredictedGroup,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedPredictedGroup: ...
    @overload
    def with_annotations(
        self,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedGroup:
        """Add annotations from a table of intervals.

        Each interval labels the timestamps from its start to its stop, both
        included, in the element that its columns ``actor`` and, for dyads,
        ``recipient`` name. An interval of the dyad ``(a, b)`` does not label
        ``(b, a)``. The part of an interval outside the timestamps of its
        element is ignored. Intervals of elements that are not in this group,
        for example after :meth:`~vassi.containers.group.Group.with_selection`, are
        ignored too. If this group already has annotations, the new ones replace
        them.

        Args:
            observations: Interval table with the annotations. Besides the
                boundaries, it has the categorical column ``category`` and the
                identity columns ``actor`` and, for dyads, ``recipient``, which
                name the element of each interval. For integer ids, these are
                integer columns. For string ids, they are categorical columns
                with the same categories in the same order as the ids. The
                boundaries are timestamps of the trajectories, which are whole
                numbers. In a group from
                :meth:`~vassi.containers.group.Group.from_view` or
                :meth:`~vassi.containers.group.Group.from_file`, such a timestamp is
                the time divided by the timestep.
                ``quantized, _ = table.quantize(timestep)`` converts times that
                are whole multiples of the timestep. Round other times yourself
                with ``np.round(seconds / timestep).astype(np.int64)``. Both
                need timestamp ``0`` to be at time 0. If it is not, subtract the
                time of timestamp ``0`` from the times first. In a loaded group,
                this time is ``transform.offset`` and the timestep is
                ``1 / transform.scale``, where ``transform`` is
                ``element.trajectory.timestamp_transform`` of any element. Both
                are in the unit of the stored timestamps. The offset is not 0 if
                a remainder was subtracted from the timestamps, and an inferred
                timestep can be smaller than the spacing of the stored rows.
                :meth:`Dataset.from_view <vassi.containers.dataset.Dataset.from_view>`
                describes both. Pass a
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
            A new :class:`~vassi.containers.group.AnnotatedGroup`. If this group has
            predictions, an :class:`~vassi.containers.group.AnnotatedPredictedGroup`
            that keeps them.

        Raises:
            ValueError: If ``observations`` does not have the column
                ``category`` or an identity column, or has another column
                besides them.
                :meth:`~vassi.tabular_intervals.IntervalTable.select_metadata_columns`
                returns a table with only the columns that you name.
            ValueError: If a boundary of an
                :class:`~vassi.tabular_intervals.IntervalTable` is not a whole number.
            ValueError: If two intervals of one element overlap within its
                timestamps, even if they have the same category. An interval
                that starts at the stop of another one overlaps it, because both
                ends are included.
            ValueError: If the column ``category`` is not categorical, or does
                not have the categories of ``category_config`` in the same
                order.
            ValueError: If an identity column does not have the type of the ids.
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
            ...     group_two_dyads,
            ... )
            >>> group = group_two_dyads()
            >>> observations = extract_observations(group, column="annotation")
            >>> annotated = group.with_annotations(
            ...     observations, category_config=category_config_approach()
            ... )
            >>> annotated
            AnnotatedGroup[Dyad](len=2, num_samples=16)

        Warning:
            Whole numbers in another unit, such as seconds, are read as
            timestamps and label the wrong ones without an error. If all
            intervals lie outside the timestamps of their elements, or belong to
            elements that are not in this group, the method does not raise an
            error either. Every timestamp is then background, or unlabeled with
            ``gaps="unlabeled"``.

            If the table contains the annotations of several groups, select the
            rows of this group with
            :meth:`~vassi.tabular_intervals.IntervalTable.select_mask` before you
            remove the column that names the group. Otherwise, the intervals of
            the other groups label the elements with the same ids, without an
            error unless two intervals overlap.

            With ``exclude``, :func:`~vassi.containers.extract_observations` leaves
            out the intervals of the given categories. With the default of
            ``gaps``, their timestamps become background. Pass
            ``gaps="unlabeled"`` to leave them without a label.
        """
        ...

    @overload
    def with_predictions(
        self: AnnotatedGroup,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]],
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> AnnotatedPredictedGroup: ...
    @overload
    def with_predictions(
        self,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]],
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> PredictedGroup:
        """Add predicted probabilities, one row per timestamp.

        The result has probabilities and no predicted labels until you call
        :meth:`~vassi.containers.group.PredictedGroup.discretize` on it. Annotations
        are kept. If this group already has predictions, the new ones replace
        them.

        Args:
            y_proba: Probabilities as an array of shape
                ``(num_samples, n_categories)`` with element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`. The rows are in the order
                of the elements, and within an element in the order of the
                timestamps. :meth:`~vassi.containers.group.Group.element_ranges`
                returns the rows of each element. The columns are in the order
                of the categories in ``category_config``. Rows that do not sum
                to 1 are accepted and stay as they are.
            category_config: Categories of the columns of ``y_proba``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. They can differ from
                the categories of the annotations.

        Returns:
            A new :class:`~vassi.containers.group.PredictedGroup`. If this group has
            annotations, an :class:`~vassi.containers.group.AnnotatedPredictedGroup`
            that keeps them.

        Raises:
            TypeError: If ``y_proba`` is not a numpy array of element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`.
            ValueError: If the shape of ``y_proba`` is not
                ``(num_samples, n_categories)``.
            ValueError: If ``y_proba`` contains ``NaN``, a negative value or an
                infinite value. The message names its row and category.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads()
            >>> predicted.y_proba.shape
            (16, 2)
        """
        ...

    @overload
    def predict(
        self: AnnotatedGroup,
        model: Classifier,
        extractor: BaseExtractor,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> AnnotatedPredictedGroup: ...
    @overload
    def predict(
        self,
        model: Classifier,
        extractor: BaseExtractor,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> PredictedGroup:
        """Predict the probability of each category at each timestamp.

        ``extractor`` computes the features of each element, and
        ``predict_proba`` of ``model`` computes the probabilities from them. The
        probabilities are stored in the same way as by
        :meth:`~vassi.containers.group.Group.with_predictions`. ``predict_proba`` is
        called once per element, with one row per timestamp. It is not called
        for an element without timestamps. The result does not contain the model
        or the extractor.

        Args:
            model: Fitted classifier with the methods of
                :class:`~vassi.containers.protocols.Classifier` and the attribute
                ``classes_``.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. In a group of
                dyads, such an extractor reads the columns of ``actor_sources``
                from the trajectory of the actor, and those of
                ``recipient_sources`` from the trajectory of the recipient.
                Without ``recipient_sources``, the features describe the actor
                only. A group of individuals accepts
                ``recipient_sources`` only inside a
                :class:`~vassi.containers.sampling.NeighborExtractor`, because an
                individual does not have a recipient.
            category_config: Categories of the columns that ``predict_proba``
                returns, as a :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. Pass the configuration
                that came with the training labels. If it has the same number of
                categories in another order, the probabilities are assigned to
                the wrong categories without an error.

        Returns:
            A new :class:`~vassi.containers.group.PredictedGroup`. If this group has
            annotations, an :class:`~vassi.containers.group.AnnotatedPredictedGroup`
            that keeps them.

        Raises:
            TypeError: If ``model`` is a class instead of an instance, or lacks
                one of the methods ``fit``, ``predict_proba`` and
                ``get_params``.
            ValueError: If ``model`` lacks the attribute ``classes_``, which a
                classifier gets when it is fitted.
            ValueError: If ``predict_proba`` does not return one row per
                timestamp of the element and one column per category in
                ``category_config``.
            ValueError: If ``predict_proba`` returns ``NaN``.
            ValueError: If the kernel of ``extractor`` reads a source from
                ``recipient_sources`` outside a
                :class:`~vassi.containers.sampling.NeighborExtractor` and the elements
                are individuals.
            ValueError: If an additional or static source of ``extractor`` is a
                :class:`source_scope.Group <vassi.containers.scoping.source_scope.Group>`.
                It needs a :class:`~vassi.containers.dataset.Dataset`.
            TypeError: If a key of an additional or static source contains a
                group id, for example ``(group_id, actor_id)``.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit.

        Example:
            >>> import numpy as np
            >>> from sklearn.dummy import DummyClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     category_config_approach,
            ...     group_two_dyads,
            ...     keypoint_kernel_extractor,
            ... )
            >>> group = group_two_dyads()
            >>> extractor = keypoint_kernel_extractor()
            >>> config = category_config_approach()
            >>> model = DummyClassifier(strategy="uniform").fit(
            ...     np.zeros((2, 2)), [0, 1]
            ... )
            >>> predicted = group.predict(model, extractor, category_config=config)
            >>> predicted.y_proba.shape
            (16, 2)
        """
        ...

    def with_selection(
        self,
        actors: Iterable[int | str | selection_scope.Actor],
        *,
        discard: bool = False,
    ) -> Self:
        """Keep or remove the elements of the given actors.

        In a group of :term:`dyads <Dyad>`, ordered pairs of an actor and a
        recipient, only the actor counts. Keeping an individual keeps the dyads
        in which it is the actor, and removing it removes these dyads. A removed
        individual stays the recipient in the dyads of the other actors. For
        example, removing ``0`` from a group with the individuals ``0``, ``1``
        and ``2`` keeps ``(1, 0)`` and ``(2, 0)``.

        A removed individual also stays a neighbor for a
        :class:`~vassi.containers.sampling.NeighborExtractor`. An element therefore
        has the same features before and after a selection.
        The returned group keeps the trajectories of all individuals in memory.

        The selection takes place within one group and does not accept a
        selector that names a group.
        :meth:`Dataset.with_selection <vassi.containers.dataset.Dataset.with_selection>`
        accepts such selectors.

        Args:
            actors: Ids of the actors, as an iterable of integers, strings or
                :class:`~vassi.containers.scoping.selection_scope.Actor` objects. The
                ids have the type of the ids of this group.
            discard: With the default ``False``, the elements of the given
                actors are kept and the others are removed. With ``True``, it is
                the other way around.

        Returns:
            A new object of the same class with the remaining elements, in the
            order of this group. They keep their annotations and predictions.

        Raises:
            TypeError: If a selector names a group. Such selectors are a tuple
                ``(group_id, actor_id)``, a
                :class:`~vassi.containers.scoping.selection_scope.SpecificActor` and a
                :class:`~vassi.containers.scoping.selection_scope.Group`.
            TypeError: If an id in ``actors`` is a string in a group with
                integer ids, or an integer in a group with string ids. Also if
                an entry is of another type, for example a
                :class:`~vassi.containers.scoping.interaction_scope.ThisDyad`.
            KeyError: If a string in ``actors`` is not in the categories of the
                ids. An integer, or a string of these categories, that is not
                the actor of an element is skipped.
            TypeError: If ``actors`` is a single string or another value that is
                not an iterable. Pass a list for one id.
            ValueError: If ``actors`` is empty, or if no element remains.

        Example:
            >>> from vassi.doc_fixtures.containers import group_two_dyads
            >>> group = group_two_dyads()
            >>> kept = group.with_selection(["resident"])
            >>> [key for key, _ in kept]
            [('resident', 'intruder')]
        """
        ...

    @override
    def __repr__(self) -> str: ...

class AnnotatedGroup(Group):
    """A :term:`group <Group>`, a set of individuals observed together, with
    annotations.

    :meth:`~vassi.containers.group.Group.with_annotations` returns this class. The
    annotations are the ground truth that predictions are compared with.
    :attr:`~vassi.containers.group.AnnotatedGroup.y` has the category of each
    :term:`timestamp <Timestamp>` as a number, and
    :attr:`~vassi.containers.group.AnnotatedGroup.annotations` has the annotations as
    a table of intervals. Both contain all elements, in the order that
    :class:`~vassi.containers.group.Group` describes. The names of the categories are
    in :attr:`~vassi.containers.group.AnnotatedGroup.category_config`.

    :meth:`~vassi.containers.group.Group.with_predictions` and
    :meth:`~vassi.containers.group.Group.predict` keep the annotations and return an
    :class:`~vassi.containers.group.AnnotatedPredictedGroup`.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import group_two_dyads
        >>> group = group_two_dyads()
        >>> annotations = extract_observations(group, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = group.with_annotations(annotations, category_config=config)
        >>> annotated
        AnnotatedGroup[Dyad](len=2, num_samples=16)
        >>> sorted(annotated.num_samples_by_category())
        ['approach', 'background']
    """

    @override
    def get(
        self, key: int | str | tuple[int | str, int | str]
    ) -> AnnotatedIndividual | AnnotatedDyad: ...
    @override
    def __iter__(self) -> GroupIterator[AnnotatedIndividual | AnnotatedDyad]: ...
    @property
    def y(self) -> np.ndarray[tuple[int], np.dtype[np.uint8 | np.float32]]:
        """Category code of each timestamp as a 1-D array.

        A code is the position of a category in the categories of
        :attr:`~vassi.containers.group.AnnotatedGroup.category_config`. The array
        contains all elements one after the other.
        :meth:`~vassi.containers.group.Group.element_ranges` returns the rows of each
        element.

        The element type is :class:`np.uint8 <numpy.uint8>`. If this group was
        annotated with ``gaps="unlabeled"``, it is
        :class:`np.float32 <numpy.float32>`, and unlabeled timestamps are
        ``NaN``. ``y[labeled].astype(np.uint8)``, with
        :attr:`~vassi.containers.group.AnnotatedGroup.labeled` as ``labeled``, gives
        the codes of the labeled timestamps.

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

        All entries are ``True`` unless this group was annotated with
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
        passed to :meth:`~vassi.containers.group.Group.with_annotations` are therefore
        joined into one row. Intervals end at the border of an element. The
        :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the column
        ``category`` and the identity columns ``actor`` and, for dyads,
        ``recipient``. Background intervals have rows too. Together, the rows
        cover all timestamps of every element except the unlabeled ones.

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

        The timestamps of all elements are counted together. Unlabeled
        timestamps are not counted.
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.num_samples_by_predicted_category`
        counts the predicted labels of an
        :class:`~vassi.containers.group.AnnotatedPredictedGroup`.

        Args:
            categories: Names of the categories to count. A category without
                annotated timestamps gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the annotations.

        Returns:
            A dict from the name of a category to its number of timestamps. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.AnnotatedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_group_two_dyads
            >>> annotated = annotated_group_two_dyads()
            >>> annotated.num_samples_by_category()
            {'approach': 8, 'background': 8}
        """
        ...

    def num_intervals_by_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the annotated intervals of each category.

        The count of a category is its number of rows in
        :attr:`~vassi.containers.group.AnnotatedGroup.annotations`. An
        :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category. Adjacent intervals of one category count as one.
        Intervals end at the border of an element. Background intervals are
        counted, and unlabeled timestamps do not belong to an interval.
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.num_intervals_by_predicted_category`
        counts the predicted intervals of an
        :class:`~vassi.containers.group.AnnotatedPredictedGroup`.

        Args:
            categories: Names of the categories to count. A category without
                annotated intervals gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the annotations.

        Returns:
            A dict from the name of a category to its number of intervals. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.AnnotatedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_group_two_dyads
            >>> annotated = annotated_group_two_dyads()
            >>> annotated.num_intervals_by_category()
            {'approach': 4, 'background': 4}
        """
        ...

class PredictedGroup(Group):
    """A :term:`group <Group>`, a set of individuals observed together, with
    predictions.

    :meth:`~vassi.containers.group.Group.with_predictions` and
    :meth:`~vassi.containers.group.Group.predict` return this class.
    :attr:`~vassi.containers.group.PredictedGroup.y_proba` has the probability of each
    category at each :term:`timestamp <Timestamp>`.
    :meth:`~vassi.containers.group.PredictedGroup.discretize` assigns one category to
    each timestamp. Its result has the predicted labels as numbers in
    :attr:`~vassi.containers.group.PredictedGroup.y_pred` and as a table of intervals
    in :attr:`~vassi.containers.group.PredictedGroup.predictions`. All of them contain
    the elements in the order that :class:`~vassi.containers.group.Group` describes.

    Before :meth:`~vassi.containers.group.PredictedGroup.discretize` is called,
    :attr:`~vassi.containers.group.PredictedGroup.y_pred` is ``None``. Reading
    :attr:`~vassi.containers.group.PredictedGroup.predictions` and calling
    :meth:`~vassi.containers.group.PredictedGroup.resolve_overlapping_predictions`
    then raise :exc:`ValueError`. Methods that replace the probabilities, such
    as :meth:`~vassi.containers.group.PredictedGroup.smooth` and
    :meth:`~vassi.containers.group.PredictedGroup.smooth_with`, remove the predicted
    labels. Call :meth:`~vassi.containers.group.PredictedGroup.discretize` on their
    result.

    The predictions of two dyads with the same actor can overlap in time.
    :meth:`~vassi.containers.group.PredictedGroup.resolve_overlapping_predictions`
    keeps one of them at each timestamp and sets the others to background.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import group_two_dyads
        >>> group = group_two_dyads()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((group.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = group.with_predictions(y_proba, category_config=config)
        >>> predicted
        PredictedGroup[Dyad](len=2, num_samples=16)
        >>> smoothed = predicted.smooth(window_size=3, mode="mean").discretize()
        >>> smoothed.y_pred.shape
        (16,)
    """

    @override
    def get(
        self, key: int | str | tuple[int | str, int | str]
    ) -> PredictedIndividual | PredictedDyad: ...
    @override
    def __iter__(self) -> GroupIterator[PredictedIndividual | PredictedDyad]: ...
    @property
    def y_pred(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]] | None:
        """Predicted category code of each timestamp, or ``None``.

        :meth:`~vassi.containers.group.PredictedGroup.discretize` assigns the codes.
        Before it is called, the value is ``None``. The 1-D array of element
        type :class:`np.uint8 <numpy.uint8>` has one entry per row of
        :attr:`~vassi.containers.group.PredictedGroup.y_proba`. A code is the position
        of a category in the categories of
        :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.
        """
        ...

    @property
    def y_proba(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Predicted probability of each category at each timestamp.

        The shape is ``(num_samples, n_categories)``. The rows are in the order
        of the elements, and within an element in the order of the timestamps.
        :meth:`~vassi.containers.group.Group.element_ranges` returns the rows of each
        element. The columns are in the order of the categories in
        :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.
        """
        ...

    @property
    def prediction_category_config(self) -> CategoryConfig:
        """Categories and background of the predictions.

        The columns of :attr:`~vassi.containers.group.PredictedGroup.y_proba`, the
        scores and the confusion matrices are in the order of these categories.
        The configuration can differ from the one of the annotations,
        :attr:`~vassi.containers.group.AnnotatedGroup.category_config`. A
        configuration that a :class:`~vassi.containers.sampling.Sampler` returned
        contains only the categories named in the ``category_sizes`` of the draw.
        """
        ...

    @property
    def predictions(self) -> QuantizedIntervalTable:
        """Predicted labels as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.group.PredictedGroup.y_pred`. Intervals end at the
        border of an element. Background intervals have rows too. Together, the
        rows cover every timestamp of every element once.

        The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the column
        ``category``, the identity columns ``actor`` and, for dyads,
        ``recipient``, and the columns ``mean_probability`` and
        ``max_probability``. The last two are the mean and the maximum of the
        probability of this category within the interval.

        Before :meth:`~vassi.containers.group.PredictedGroup.discretize` is called,
        reading this attribute raises :exc:`ValueError`.
        """
        ...

    def num_samples_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted timestamps of each category.

        The timestamps of all elements are counted together. Every timestamp has
        one predicted category in
        :attr:`~vassi.containers.group.PredictedGroup.y_pred`. Without ``categories``,
        the counts add up to :attr:`~vassi.containers.group.Group.num_samples`.

        Args:
            categories: Names of the categories to count. A category without
                predicted timestamps gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the predictions.

        Returns:
            A dict from the name of a category to its number of timestamps. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If :attr:`~vassi.containers.group.PredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.PredictedGroup.discretize` first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads().discretize()
            >>> predicted.num_samples_by_predicted_category()
            {'approach': 5, 'background': 11}
        """
        ...

    def num_intervals_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted intervals of each category.

        The count of a category is its number of rows in
        :attr:`~vassi.containers.group.PredictedGroup.predictions`. An
        :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.group.PredictedGroup.y_pred`. Intervals end at
        the border of an element. Background intervals are counted.

        Args:
            categories: Names of the categories to count. A category without
                predicted intervals gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the predictions.

        Returns:
            A dict from the name of a category to its number of intervals. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If :attr:`~vassi.containers.group.PredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.PredictedGroup.discretize` first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads().discretize()
            >>> predicted.num_intervals_by_predicted_category()
            {'approach': 2, 'background': 4}
        """
        ...

    def smooth(
        self,
        window_size: int,
        mode: Literal["min", "max", "mean", "median"]
        | tuple[Literal["quantile"], float],
    ) -> PredictedGroup:
        """Smooth the probabilities with a sliding window.

        Each element and each category is smoothed separately. At the start and
        the end of an element, the window contains only the timestamps that
        exist. With ``"mean"``, rows that sum to 1 still sum to 1 afterwards.
        With the other modes, their sum can change.

        Args:
            window_size: Length of the window in timestamps, a positive odd
                number. The window is centered on the current timestamp. With
                ``1``, the probabilities stay the same.
            mode: Value that is computed from each window. Either ``"min"``,
                ``"max"``, ``"mean"`` or ``"median"``, or a tuple
                ``("quantile", q)`` with ``q`` in ``[0, 1]``.

        Returns:
            A new :class:`~vassi.containers.group.PredictedGroup` with the smoothed
            probabilities. It does not have predicted labels until you call
            :meth:`~vassi.containers.group.PredictedGroup.discretize` on it.

        Raises:
            ValueError: If ``window_size`` is negative, zero or even.
            ValueError: If ``mode`` is another string, or if ``q`` is outside
                ``[0, 1]``.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads()
            >>> predicted.smooth(window_size=3, mode="mean")
            PredictedGroup[Dyad](len=2, num_samples=16)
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
    ) -> PredictedGroup:
        """Smooth the probabilities of each category with a given function.

        The function is called once per element and category. It receives the
        probabilities of this category at all timestamps of the element and
        returns the values that replace them. It is not called for an element
        without timestamps. An exception that is raised in the function is
        passed on unchanged.

        Args:
            smoothing_function: One function for all categories, or a mapping
                from the name of a category to its function. Categories that are
                not in the mapping keep their probabilities. A function receives
                a read-only 1-D :class:`np.float64 <numpy.float64>` array with
                one value per timestamp. It returns a 1-D array of the same
                length with element type :class:`np.float64 <numpy.float64>` or
                :class:`np.float32 <numpy.float32>`.

        Returns:
            A new :class:`~vassi.containers.group.PredictedGroup` with the smoothed
            probabilities. It does not have predicted labels until you call
            :meth:`~vassi.containers.group.PredictedGroup.discretize` on it.

        Raises:
            ValueError: If a function returns an array of another length, or one
                that contains ``NaN``.
            TypeError: If a function returns something other than a 1-D array of
                element type :class:`np.float64 <numpy.float64>` or
                :class:`np.float32 <numpy.float32>`.
            KeyError: If a name in the mapping is not in
                :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads()
            >>> smoothed = predicted.smooth_with(lambda column: column)
            >>> smoothed.y_proba.shape
            (16, 2)
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, float] | None = None
    ) -> PredictedGroup:
        """Assign a category to each timestamp from the probabilities.

        Each timestamp gets the category with the highest probability in
        :attr:`~vassi.containers.group.PredictedGroup.y_proba`. If several categories
        have the same probability, the one that comes first in
        :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config` is
        assigned.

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
            A new :class:`~vassi.containers.group.PredictedGroup` with the same
            probabilities and with predicted labels in
            :attr:`~vassi.containers.group.PredictedGroup.y_pred`.

        Raises:
            ValueError: If a name in ``thresholds`` is not in
                :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.
            ValueError: If a threshold is ``NaN`` or infinite.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads()
            >>> discretized = predicted.discretize()
            >>> discretized.y_pred.shape
            (16,)
        """
        ...

    def clean_predictions(
        self,
        *,
        max_gap: int | Mapping[str, int] | None = None,
        min_duration: int | Mapping[str, int] | None = None,
        priority: OverlapPriority | EllipsisType | None = Ellipsis,
    ) -> PredictedGroup:
        """Fill short gaps and remove short intervals in the predicted labels.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        of one element with the same category in
        :attr:`~vassi.containers.group.PredictedGroup.y_pred`. The method changes the
        category of some intervals. The probabilities stay the same. The three
        steps always run in this order:

        1. Fill: a background interval between two intervals of the same
           foreground category gets this category if it is at most ``max_gap``
           timestamps long. Background at the start and at the end of an element
           stays.
        2. Resolve: with a ``priority``, the overlapping predictions of each
           actor are resolved, as by
           :meth:`~vassi.containers.group.PredictedGroup.resolve_overlapping_predictions`
           with its default settings.
        3. Remove: a foreground interval that is shorter than ``min_duration``
           timestamps becomes background. Two intervals that were joined by a
           filled gap count as one. An interval that lost timestamps in the
           second step counts with those that are left. If it was cut into two,
           each part counts separately.

        A short interval with a high priority can take timestamps from a longer
        one in the second step and become background in the third. To remove
        short intervals first, call the method with ``priority=None``, and then
        again with only the ``priority``.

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
            priority: Rule for the overlapping predictions of one actor, as in
                :meth:`~vassi.containers.group.PredictedGroup.resolve_overlapping_predictions`.
                ``None`` keeps overlaps. In a group of dyads, it must be given
                together with ``max_gap``, because a filled gap can make the
                predictions of one actor toward two recipients overlap. Leave it
                out for a group of individuals. The default ``Ellipsis`` means
                that it was not given.

        Returns:
            A new :class:`~vassi.containers.group.PredictedGroup` with the changed
            labels.

        Raises:
            ValueError: If :attr:`~vassi.containers.group.PredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.PredictedGroup.discretize` first.
            ValueError: If ``max_gap`` or ``min_duration`` is negative.
            ValueError: If a mapping contains the background category, or a name
                that is not in
                :attr:`~vassi.containers.group.PredictedGroup.prediction_category_config`.
            ValueError: If ``max_gap`` is given without ``priority`` in a group
                of dyads.
            ValueError: If ``priority`` is an unknown name.
            TypeError: If ``priority`` is a rule and the elements are
                individuals.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> predicted = predicted_group_two_dyads().discretize()
            >>> predicted.y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
            >>> cleaned = predicted.clean_predictions(
            ...     max_gap=2, min_duration=3, priority="duration"
            ... )
            >>> cleaned.y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        """
        ...

    def resolve_overlapping_predictions(
        self,
        priority: OverlapPriority,
        *,
        max_bout_gap: int | None = None,
        drop_partial: bool = False,
    ) -> PredictedGroup:
        """Keep one prediction per actor where those of its dyads overlap.

        The elements must be dyads. Where the predicted foreground
        :term:`intervals <Interval>` of two dyads with the same actor overlap,
        the interval with the higher priority keeps the common timestamps, and
        the other one becomes background there. Dyads that share only the
        recipient are not compared. With the individuals ``a0``, ``a1`` and
        ``a2``, the predictions of ``(a0, a1)`` and ``(a0, a2)`` are compared,
        and those of ``(a1, a0)`` and ``(a2, a0)`` can still overlap. The
        probabilities stay the same.

        If two priorities are equal, the dyad that comes later in the order of
        the elements keeps the timestamps. Equal values are common with
        ``"duration"``.

        With ``max_bout_gap``, the method has two steps. It first groups the
        foreground intervals of each dyad into :term:`bouts <Bout>`, sequences
        of intervals with at most ``max_bout_gap`` background timestamps between
        them. The bouts of one actor are compared by ``priority``, and each
        interval is cut to the timestamps that its bout keeps. In the second
        step, the remaining intervals are compared by ``priority``.

        The bout with the higher priority keeps the gaps between its intervals
        too. Predictions of the same actor toward another recipient become
        background in these gaps, and the gaps themselves stay background.
        :meth:`~vassi.containers.group.PredictedGroup.clean_predictions` fills gaps.

        A function for ``priority`` is called with six positional arguments:

        - ``table``, a :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with
          one row per interval or bout and the columns ``mean_probability`` and
          ``max_probability``
        - ``y_proba``, the probabilities of this group, of shape
          ``(num_samples, n_categories)``
        - ``sample_index``, the :class:`np.int64 <numpy.int64>` indices of the
          samples that the intervals cover, in the order of the rows of
          ``table``. ``y_proba[sample_index]`` gives their probabilities
        - ``sample_category``, the predicted category code of each of these
          samples, as :class:`np.uint8 <numpy.uint8>`
        - ``row_offsets``, a strictly increasing :class:`np.int64 <numpy.int64>`
          array of length ``len(table) + 1``, where
          ``sample_index[row_offsets[i]:row_offsets[i + 1]]`` belongs to row
          ``i`` of ``table``
        - ``level``, either ``"bout"`` or ``"interval"``

        It returns a 1-D :class:`np.float64 <numpy.float64>` array with one
        priority per row of ``table``. An exception that is raised in the
        function is passed on unchanged. With ``max_bout_gap``, the function is
        called once with the bouts and once with the intervals. It is not called
        if all predictions are background. The table of the bouts does not have
        the column ``category``, because a bout can contain several categories.
        A function that reads this column has to check ``level`` first. A
        function that needs only the table can be written as
        ``def rule(table, *_)``.

        Args:
            priority: Name of a rule or a function that gives each interval its
                priority. Higher values win. ``"mean_probability"`` and
                ``"max_probability"`` are the mean and the maximum of the
                probability of the predicted category, and ``"duration"`` is the
                number of timestamps. For a bout, the gaps count for the
                duration, but not for the mean and the maximum.
            max_bout_gap: Largest number of background timestamps between two
                foreground intervals of one dyad that belong to the same bout.
                The categories of the intervals can differ. With ``0``, a bout
                contains only intervals without a gap between them. Defaults to
                ``None``, which compares the intervals without bouts.
            drop_partial: With ``True``, an interval that loses some of its
                timestamps is removed completely, in both steps. With the
                default ``False``, it is cut. An interval that loses timestamps
                in its middle then becomes two.

        Returns:
            A new :class:`~vassi.containers.group.PredictedGroup` in which the
            foreground intervals of an actor do not overlap.

        Raises:
            TypeError: If the elements are individuals.
            ValueError: If :attr:`~vassi.containers.group.PredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.PredictedGroup.discretize` first.
            ValueError: If ``priority`` is an unknown name.
            TypeError: If the function does not return a 1-D array of numbers.
            ValueError: If the function returns another number of values than
                ``table`` has rows. The message contains both numbers.
            ValueError: If the function returns ``NaN``.
            ValueError: If ``max_bout_gap`` is negative.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.containers import predicted_group_two_dyads
            >>> def longest_wins(table, *_):
            ...     return (table.stop - table.start + 1).astype(np.float64)
            >>> predicted = predicted_group_two_dyads().discretize()
            >>> predicted.resolve_overlapping_predictions(
            ...     longest_wins, max_bout_gap=1
            ... )
            PredictedGroup[Dyad](len=2, num_samples=16)
        """
        ...

class AnnotatedPredictedGroup(AnnotatedGroup):
    """A :term:`group <Group>`, a set of individuals observed together, with
    annotations and predictions.

    :meth:`~vassi.containers.group.Group.with_predictions` and
    :meth:`~vassi.containers.group.Group.predict` return this class for an
    :class:`~vassi.containers.group.AnnotatedGroup`, and
    :meth:`~vassi.containers.group.Group.with_annotations` returns it for a
    :class:`~vassi.containers.group.PredictedGroup`. It is a subclass of
    :class:`~vassi.containers.group.AnnotatedGroup`. It also has the attributes and
    methods of :class:`~vassi.containers.group.PredictedGroup`, but it is not an
    instance of that class.

    Three methods compute F1 scores that compare the predicted labels with the
    annotations.
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_timestamps` counts
    timestamps,
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_annotations`
    counts annotated intervals, and
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_predictions`
    counts predicted intervals.
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_timestamps`,
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_annotations` and
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_predictions`
    return the confusion matrices. Before
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize` is called, all
    of these methods raise :exc:`ValueError`, and so does reading
    :attr:`~vassi.containers.group.AnnotatedPredictedGroup.predictions`.

    The predictions of two dyads with the same actor can overlap in time.
    :meth:`~vassi.containers.group.AnnotatedPredictedGroup.resolve_overlapping_predictions`
    keeps one of them at each timestamp and sets the others to background.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_group_two_dyads
        >>> annotated = annotated_group_two_dyads()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(
        ...     y_proba, category_config=config
        ... )
        >>> result = annotated_predicted.discretize()
        >>> result
        AnnotatedPredictedGroup[Dyad](len=2, num_samples=16)
        >>> result.f1_score_timestamps().shape
        (2,)
    """

    @override
    def get(
        self, key: int | str | tuple[int | str, int | str]
    ) -> AnnotatedPredictedIndividual | AnnotatedPredictedDyad: ...
    @override
    def __iter__(
        self,
    ) -> GroupIterator[AnnotatedPredictedIndividual | AnnotatedPredictedDyad]: ...
    @property
    def y_pred(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]] | None:
        """Predicted category code of each timestamp, or ``None``.

        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize` assigns the
        codes. Before it is called, the value is ``None``. The 1-D array of
        element type :class:`np.uint8 <numpy.uint8>` has one entry per row of
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_proba`. A code is the
        position of a category in the categories of
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
        """
        ...

    @property
    def y_proba(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Predicted probability of each category at each timestamp.

        The shape is ``(num_samples, n_categories)``. The rows are in the order
        of the elements, and within an element in the order of the timestamps.
        :meth:`~vassi.containers.group.Group.element_ranges` returns the rows of each
        element. The columns are in the order of the categories in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
        """
        ...

    @property
    def prediction_category_config(self) -> CategoryConfig:
        """Categories and background of the predictions.

        The columns of
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_proba`, the scores
        and the confusion matrices are in the order of these categories. The
        configuration can differ from the one of the annotations,
        :attr:`~vassi.containers.group.AnnotatedGroup.category_config`. A
        configuration that a :class:`~vassi.containers.sampling.Sampler` returned
        contains only the categories named in the ``category_sizes`` of the draw.
        """
        ...

    @property
    def predictions(self) -> QuantizedIntervalTable:
        """Predicted labels as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred`. Intervals end
        at the border of an element. Background intervals have rows too.
        Together, the rows cover every timestamp of every element once.

        The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the column
        ``category``, the identity columns ``actor`` and, for dyads,
        ``recipient``, and the columns ``mean_probability`` and
        ``max_probability``. The last two are the mean and the maximum of the
        probability of this category within the interval.

        Before :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize` is
        called, reading this attribute raises :exc:`ValueError`.
        """
        ...

    def num_samples_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted timestamps of each category.

        Works like
        :meth:`PredictedGroup.num_samples_by_predicted_category <vassi.containers.group.PredictedGroup.num_samples_by_predicted_category>`.
        :meth:`~vassi.containers.group.AnnotatedGroup.num_samples_by_category` counts
        the annotated labels.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.num_samples_by_predicted_category()
            {'approach': 5, 'background': 11}
            >>> result.num_samples_by_category()
            {'approach': 8, 'background': 8}
        """
        ...

    def num_intervals_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted intervals of each category.

        Works like
        :meth:`PredictedGroup.num_intervals_by_predicted_category <vassi.containers.group.PredictedGroup.num_intervals_by_predicted_category>`.
        :meth:`~vassi.containers.group.AnnotatedGroup.num_intervals_by_category`
        counts the annotated intervals.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.num_intervals_by_predicted_category()
            {'approach': 2, 'background': 4}
            >>> result.num_intervals_by_category()
            {'approach': 4, 'background': 4}
        """
        ...

    def smooth(
        self,
        window_size: int,
        mode: Literal["min", "max", "mean", "median"]
        | tuple[Literal["quantile"], float],
    ) -> AnnotatedPredictedGroup:
        """Smooth the probabilities with a sliding window.

        Works like
        :meth:`PredictedGroup.smooth <vassi.containers.group.PredictedGroup.smooth>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> annotated_predicted = annotated_predicted_group_two_dyads()
            >>> annotated_predicted.smooth(window_size=3, mode="mean")
            AnnotatedPredictedGroup[Dyad](len=2, num_samples=16)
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
    ) -> AnnotatedPredictedGroup:
        """Smooth the probabilities of each category with a given function.

        Works like
        :meth:`PredictedGroup.smooth_with <vassi.containers.group.PredictedGroup.smooth_with>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> annotated_predicted = annotated_predicted_group_two_dyads()
            >>> smoothed = annotated_predicted.smooth_with(lambda column: column)
            >>> smoothed.y_proba.shape
            (16, 2)
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, float] | None = None
    ) -> AnnotatedPredictedGroup:
        """Assign a category to each timestamp from the probabilities.

        Works like
        :meth:`PredictedGroup.discretize <vassi.containers.group.PredictedGroup.discretize>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> annotated_predicted = annotated_predicted_group_two_dyads()
            >>> discretized = annotated_predicted.discretize()
            >>> discretized.y_pred.shape
            (16,)
        """
        ...

    def clean_predictions(
        self,
        *,
        max_gap: int | Mapping[str, int] | None = None,
        min_duration: int | Mapping[str, int] | None = None,
        priority: OverlapPriority | EllipsisType | None = Ellipsis,
    ) -> AnnotatedPredictedGroup:
        """Fill short gaps and remove short intervals in the predicted labels.

        Works like
        :meth:`PredictedGroup.clean_predictions <vassi.containers.group.PredictedGroup.clean_predictions>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
            >>> cleaned = result.clean_predictions(
            ...     max_gap=2, min_duration=3, priority="duration"
            ... )
            >>> cleaned.y_pred.tolist()
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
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
        :attr:`~vassi.containers.group.AnnotatedGroup.y` is compared with the
        predicted label in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred`. A long
        interval has more weight than a short one, because it contains more
        timestamps.
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_annotations`
        and
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_predictions`
        count every interval once.

        The timestamps of all elements are counted together. An annotated
        category that is not in the configuration of the predictions counts as
        the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.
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
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.f1_score_timestamps().shape
            (2,)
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
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`
        is assigned. The scores are computed from the confusion matrix of the
        annotated and the assigned categories, which
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_annotations`
        returns.

        If the correct category was predicted at 20 timestamps of an interval
        and another one at 80, the other category is assigned. The score of the
        annotated category is then the same as if the interval had been missed
        completely. The score does not depend on whether a category was
        predicted in one piece or in several pieces within an interval. Wrong
        predictions that are too short to change an assignment do not lower it.
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_predictions`
        counts them.

        The intervals of all elements are counted together. An annotated
        category that is not in the configuration of the predictions counts as
        the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.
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
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.f1_score_annotations().shape
            (2,)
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
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_annotations`
        for the predicted intervals. Each of them, including those of the
        background, is assigned the category that was annotated at the largest
        number of its timestamps. In case of a tie, the category that comes
        first in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`, the
        configuration of the annotations, is assigned. A predicted interval that
        contains only unlabeled timestamps is not counted. The scores are
        computed from the confusion matrix of the predicted and the assigned
        categories, which
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_predictions`
        returns.

        Short wrong predictions lower this score, even if they are too short to
        change
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_annotations`.

        The intervals of all elements are counted together. An annotated
        category that is not in the configuration of the predictions counts as
        the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.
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
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.f1_score_predictions().shape
            (2,)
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
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_timestamps`
        computes the scores from these numbers.

        A row also shows which categories were predicted in place of the
        annotated one. The F1 score of a category uses only the total number of
        these timestamps.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the row of its background.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.
                Timestamps annotated with one of them are not counted. The shape
                of the matrix stays the same. Defaults to ``None``, which counts
                all labeled timestamps.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.confusion_timestamps().tolist()
            [[6, 2], [5, 3]]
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
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_annotations`
        describes how the category is assigned, and computes the scores from
        this matrix.

        A row shows how the intervals of one category were predicted. Numbers in
        the column of another behavior are intervals in which the two behaviors
        were confused. Numbers in the background column are intervals that the
        prediction missed. The F1 score of the annotated category is the same in
        both cases.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the row of its background.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.
                Intervals annotated with one of them are not counted. The shape
                of the matrix stays the same. Defaults to ``None``, which counts
                all annotated intervals.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.confusion_annotations().tolist()
            [[4, 0], [3, 1]]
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
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_annotations`.
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_predictions`
        describes how the category is assigned, and computes the scores from
        this matrix.

        A row shows what was annotated during the intervals predicted as one
        category. Numbers in the column of another behavior are intervals in
        which the wrong behavior was predicted. Numbers in the background column
        are predictions at times without annotated behavior.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the column of its background.
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.predictions_with_true_category`
        shows the name of this category.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.
                Each predicted interval is then assigned a category from the
                remaining annotated timestamps. An interval without such
                timestamps is not counted. The shape of the matrix stays the
                same. Defaults to ``None``, which uses all annotated categories.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.confusion_predictions().tolist()
            [[2, 2], [1, 1]]
        """
        ...

    def annotations_with_predicted_category(self) -> QuantizedIntervalTable:
        """Return the annotated intervals with the predicted category of each.

        The table has the rows and columns of
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.annotations` in the
        same order, and the additional column ``predicted_category``. This is
        the category that
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_annotations`
        assigns to the interval. Its codes refer to
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.prediction_category_config`,
        and ``table.dtype_for("predicted_category").decode_array(codes)`` gives
        the names.

        The assignment is computed on the first call. Later calls on this group
        use the stored result.

        Returns:
            A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
            per annotated interval.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> table = result.annotations_with_predicted_category()
            >>> labels = table.dtype_for("predicted_category").categories
            >>> [labels[code] for code in table.column("predicted_category")][:3]
            ['background', 'approach', 'background']
        """
        ...

    def predictions_with_true_category(self) -> QuantizedIntervalTable:
        """Return the predicted intervals with the annotated category of each.

        The table has the rows and columns of
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.predictions` in the
        same order, and the additional column ``true_category``. This is the
        category that
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.f1_score_predictions`
        assigns to the interval. An interval that contains only unlabeled
        timestamps does not have a row.

        All annotated categories are used for the assignment. A score or a
        confusion matrix that is computed with ``ignore`` can assign another
        category to the same interval.

        The codes of the column refer to
        :attr:`~vassi.containers.group.AnnotatedPredictedGroup.category_config`, the
        configuration of the annotations. A category that is not in the
        configuration of the predictions appears here with its name, and
        :meth:`~vassi.containers.group.AnnotatedPredictedGroup.confusion_predictions`
        counts it as background.

        The assignment is computed on the first call. Later calls on this group
        use the stored result.

        Returns:
            A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
            per predicted interval that contains a labeled timestamp.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.group.AnnotatedPredictedGroup.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.group.AnnotatedPredictedGroup.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> table = result.predictions_with_true_category()
            >>> labels = table.dtype_for("true_category").categories
            >>> [labels[code] for code in table.column("true_category")][:3]
            ['background', 'approach', 'approach']
        """
        ...

    def resolve_overlapping_predictions(
        self,
        priority: OverlapPriority,
        *,
        max_bout_gap: int | None = None,
        drop_partial: bool = False,
    ) -> AnnotatedPredictedGroup:
        """Keep one prediction per actor where those of its dyads overlap.

        Works like
        :meth:`PredictedGroup.resolve_overlapping_predictions <vassi.containers.group.PredictedGroup.resolve_overlapping_predictions>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_group_two_dyads,
            ... )
            >>> result = annotated_predicted_group_two_dyads().discretize()
            >>> result.resolve_overlapping_predictions("duration")
            AnnotatedPredictedGroup[Dyad](len=2, num_samples=16)
        """
        ...
