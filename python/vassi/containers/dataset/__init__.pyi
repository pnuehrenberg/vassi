"""Groups of animals with their annotations and predictions.

A :term:`dataset <Dataset>` is a collection of groups. A :term:`group <Group>`
is a set of individuals that were observed together, for example in one cage or
arena. There are four classes, one for each combination of annotations and
predictions. :class:`~vassi.containers.dataset.Dataset` has only the
:term:`trajectories <Trajectory>`, the time series of the animals.
:class:`~vassi.containers.dataset.AnnotatedDataset` also has annotations, the
ground-truth category of each :term:`timestamp <Timestamp>`.
:class:`~vassi.containers.dataset.PredictedDataset` has predictions, the probability
of each category at each timestamp.
:class:`~vassi.containers.dataset.AnnotatedPredictedDataset` has both, and computes F1
scores and confusion matrices that compare the predictions with the annotations.

The objects do not change after they are created.
:meth:`~vassi.containers.dataset.Dataset.with_annotations`,
:meth:`~vassi.containers.dataset.Dataset.with_predictions` and
:meth:`~vassi.containers.dataset.Dataset.predict` return a new object of the class
that has the added data. :meth:`~vassi.containers.dataset.Dataset.with_selection`,
:meth:`~vassi.containers.dataset.Dataset.split` and
:meth:`~vassi.containers.dataset.Dataset.k_fold` return new datasets that contain a
part of the actors.

Start with :class:`~vassi.containers.dataset.Dataset`, which shows how to create a
dataset. :meth:`~vassi.containers.dataset.Dataset.from_file` loads the groups of a
file. :meth:`~vassi.containers.dataset.Dataset.with_annotations` adds annotations from
a table of intervals, and :meth:`~vassi.containers.dataset.Dataset.with_predictions`
adds the output of a model. To train and test a classifier, divide an annotated
dataset with :meth:`~vassi.containers.dataset.AnnotatedDataset.split`.
:meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` trains and predicts
in a cross-validation. To predict new data, train one model on the whole dataset
with :meth:`~vassi.containers.dataset.AnnotatedDataset.fit`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import EllipsisType
from typing import Literal, Self, TypeVar, overload, override

import numpy as np

from ...columnar_store.dtype import CategoricalDType, IntDType
from ...postural_features.expressions.temporal import Point
from ...tabular_intervals import IntervalTable, QuantizedIntervalTable
from ...trajectory.trajectory import QuantizedTrajectoryView
from ...trajectory.view import TimestampedView
from .. import CategoryConfig
from ..group import AnnotatedGroup, AnnotatedPredictedGroup, Group, PredictedGroup
from ..multi_target import MultiTargetDataset
from ..protocols import Classifier, OverlapPriority, SamplingFn, WeightingFn
from ..sampling import BaseExtractor, DistanceMatrix, Sampler
from ..scoping import grouping_scope, selection_scope

_ClassifierT = TypeVar("_ClassifierT", bound=Classifier)
_ExtractorT = TypeVar("_ExtractorT", bound=BaseExtractor)

class DatasetIterator[GroupT: Group]:
    """Iterator over the pairs ``(group_id, group)`` of a dataset.

    A loop over a :class:`~vassi.containers.dataset.Dataset` uses this iterator. The
    groups are in the order that :class:`~vassi.containers.dataset.Dataset` describes,
    and a group id is an :class:`int` or a :class:`str`. The groups have the
    annotations and predictions of the dataset. For example, a
    :class:`~vassi.containers.dataset.PredictedDataset` yields a
    :class:`~vassi.containers.group.PredictedGroup` for each id. An iterator can be
    used once. Call ``iter(dataset)`` again to start from the beginning.

    Example:
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> iterator = iter(dataset)
        >>> group_id, group = next(iterator)
        >>> group_id
        'cage_1'
        >>> group.num_samples
        16
    """

    def __iter__(self) -> Self: ...
    def __next__(self) -> tuple[int | str, GroupT]: ...

class Dataset:
    """A collection of one or more :term:`groups <Group>`, sets of individuals
    that were observed together.

    The elements of a dataset are the individuals of its groups or their
    :term:`dyads <Dyad>`, ordered pairs of an actor and a recipient. You choose
    them with ``element_type`` when you create the dataset. With
    ``"individual"``, every animal of a group is one element. With ``"dyad"``,
    every ordered pair of two animals of a group is one element. ``n`` animals
    form ``n * (n - 1)`` dyads, because ``(a, b)`` and ``(b, a)`` are two dyads.

    A dyad has only the :term:`timestamps <Timestamp>` that the trajectories of
    both animals contain. A pair without a common timestamp is still an element
    of the dataset. It has ``0`` timestamps.

    Choose the elements that fit your annotations and features. A table with the
    annotations of dyads has the column ``recipient``, which a dataset of
    individuals does not accept. An :term:`extractor <Extractor>`, the object
    that computes the features, can read the trajectory of the recipient only in
    a dataset of dyads. In a dataset of individuals, a
    :class:`~vassi.containers.sampling.NeighborExtractor` computes features toward
    other animals.

    There are three ways to create a dataset.
    :meth:`~vassi.containers.dataset.Dataset.from_file` loads an Arrow IPC file with
    one row per timestamp and individual. Most code uses this method.
    :meth:`~vassi.containers.dataset.Dataset.from_view` takes such rows from a
    :class:`~vassi.trajectory.view.TimestampedView`, and
    :meth:`~vassi.containers.dataset.Dataset.from_trajectories` takes the trajectory
    of each individual. The class does not have a constructor.
    :meth:`~vassi.containers.dataset.Dataset.with_annotations`,
    :meth:`~vassi.containers.dataset.Dataset.with_predictions` and
    :meth:`~vassi.containers.dataset.Dataset.predict` do not change the dataset. They
    return a new object, an :class:`~vassi.containers.dataset.AnnotatedDataset`, a
    :class:`~vassi.containers.dataset.PredictedDataset` or an
    :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`.
    :meth:`~vassi.containers.dataset.Dataset.with_selection`,
    :meth:`~vassi.containers.dataset.Dataset.split` and
    :meth:`~vassi.containers.dataset.Dataset.k_fold` return new objects of the same
    class with some of the elements.

    Iterating over a dataset yields pairs ``(group_id, group)``, and
    ``len(dataset)`` is the number of groups. The groups are in the order of
    their ids, and the elements of a group in the order of the actor and then of
    the recipient. Integer ids are in ascending order, and string ids in the
    order in which their :class:`~vassi.columnar_store.dtype.CategoricalDType` lists
    them. The rows of all arrays and tables follow this order.

    ``print(dataset)`` shows the name of the class, the type of the elements,
    the number of groups and the number of timestamps, for example
    ``Dataset[Dyad](len=2, num_samples=32)``. Datasets are compared by identity.
    Two datasets that were created from the same trajectories are not equal.

    Example:
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.containers.dataset import Dataset
        >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
        >>> def group_trajectories():
        ...     return {
        ...         "resident": single_subject_trajectory(8).quantize(),
        ...         "intruder": single_subject_trajectory(8).quantize(),
        ...     }
        >>> dataset = Dataset.from_trajectories(
        ...     {"cage_1": group_trajectories(), "cage_2": group_trajectories()},
        ...     group_dtype=CategoricalDType(["cage_1", "cage_2"]),
        ...     actor_dtype=CategoricalDType(["resident", "intruder"]),
        ...     element_type="dyad",
        ... )
        >>> len(dataset), dataset.num_samples
        (2, 32)
        >>> group_id, group = next(iter(dataset))
        >>> group_id
        'cage_1'
    """

    @staticmethod
    def from_trajectories(
        trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]],
        *,
        group_dtype: type[int] | type[IntDType] | IntDType | CategoricalDType,
        actor_dtype: type[int] | type[IntDType] | IntDType | CategoricalDType,
        element_type: Literal["individual", "dyad"],
    ) -> Dataset:
        """Create a dataset from the trajectories of all individuals.

        The :term:`trajectories <Trajectory>` are the time series of the animals
        at consecutive whole-number timestamps, as returned by
        :meth:`TrajectoryView.quantize <vassi.trajectory.trajectory.TrajectoryView.quantize>`.
        All trajectories of a group must have the same
        :term:`timestep <Timestep>`, the spacing between consecutive timestamps,
        and the same time must have the same whole-number timestamp in all of
        them. If the stored timestamps are row numbers, they do not show whether
        the rows of the animals were recorded at the same times. Rows of
        different times are then paired without an error.

        Args:
            trajectories: Nested dict ``{group_id: {actor_id: trajectory}}``
                with at least one group. Each trajectory is a
                :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`. A group
                needs at least one individual, and at least two for ``"dyad"``.
            group_dtype: Type of the group ids. Pass :class:`int` or an
                :class:`~vassi.columnar_store.dtype.IntDType` for integer ids, or a
                :class:`~vassi.columnar_store.dtype.CategoricalDType` that lists the
                string ids.
            actor_dtype: Type of the ids of the individuals, given like
                ``group_dtype``.
            element_type: ``"individual"`` for one element per individual, or
                ``"dyad"`` for one per ordered pair of two individuals of a
                group.

        Returns:
            A new :class:`~vassi.containers.dataset.Dataset` with these trajectories.

        Raises:
            ValueError: If ``element_type`` is neither ``"individual"`` nor
                ``"dyad"``.
            ValueError: If ``trajectories`` is empty, or if a group has too few
                individuals for ``element_type``. The message names the group.
            ValueError: If a string id is not in the categories of its type.
            TypeError: If an id is a string and its type is an integer type, or
                an integer and its type is categorical.
            ValueError: If the stored timestamps show that the same time has
                different whole-number timestamps in two trajectories of a
                group.

        Example:
            >>> from vassi.containers.dataset import Dataset
            >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
            >>> trajectory = single_subject_trajectory(8).quantize()
            >>> Dataset.from_trajectories(
            ...     {1: {7: trajectory, 9: trajectory}},
            ...     group_dtype=int,
            ...     actor_dtype=int,
            ...     element_type="dyad",
            ... )
            Dataset[Dyad](len=1, num_samples=16)
        """
        ...

    @staticmethod
    def from_view(
        view: TimestampedView,
        *,
        element_type: Literal["individual", "dyad"],
    ) -> Dataset:
        """Create a dataset from a timestamped view.

        The columns that the :class:`~vassi.trajectory.Schema` of the view declares as
        ``group_key`` and ``identity_key`` contain the ids of the groups and of
        the individuals. The rows of each individual in a group become a
        :term:`trajectory <Trajectory>`, a time series with whole-number
        timestamps.

        Such a timestamp is the time divided by the :term:`timestep <Timestep>`,
        the spacing between consecutive timestamps. If the earliest time of a
        group is not a multiple of the timestep, the remainder is first
        subtracted from all times of the group. With a timestep of 0.5, the
        times 1.3 and 1.8 become the timestamps 2 and 3. If the view has a
        timestamp transform, for example from
        :meth:`~vassi.trajectory.view.TimestampedView.map_timestamps`, the transformed
        timestamps are used. The transform also scales a declared timestep.

        Timestamps that are missing between the first and the last row of an
        individual are filled in. The values of float columns are interpolated
        linearly. Integer columns with one value per row are interpolated and
        rounded. Categorical columns, and integer columns with several values
        per row, take the values of the nearest row, or of the later one if two
        rows are equally near. A row between two whole-number timestamps is
        replaced by rows at these two timestamps, and their values are filled in
        the same way. Timestamps before the first and after the last row of an
        individual are not filled in. If several rows of an individual have the
        same timestamp, the last one is used.

        If the schema does not declare a timestep, one timestep is inferred for
        the whole dataset. It is the
        :attr:`TrajectoryView.timestep <vassi.trajectory.trajectory.TrajectoryView.timestep>`
        that is inferred for one of the individuals and fits the timestamps of
        all others. If you know the timestep, declare it with
        :meth:`~vassi.trajectory.Schema.with_timestep`, because the inferred one can
        differ from it.

        If all timestamps are whole numbers, the inferred timestep is 1. For
        rows at 0, 40 and 80 milliseconds, 39 rows are then filled in between
        each pair. With other timestamps, the inferred timestep is twice the
        original one if all individuals have only every second row. Loading
        fails if the timestep of none of the individuals fits all others, for
        example if one of them has every second row and another one every third.
        It can also fail for Unix time in seconds, for example if a long gap
        follows the first few rows of an individual.

        Args:
            view: The :class:`~vassi.trajectory.view.TimestampedView` before any call
                of :meth:`~vassi.trajectory.view.TimestampedView.sort`. The rows of an
                individual in a group must be adjacent, and can have any order
                among themselves. Sorting by time mixes the rows of the
                individuals, and a
                :class:`~vassi.trajectory.view.SortedTimestampedView` is not accepted.
            element_type: ``"individual"`` for one element per individual, or
                ``"dyad"`` for one per ordered pair of two individuals of a
                group.

        Returns:
            A new :class:`~vassi.containers.dataset.Dataset` with the groups of the
            view.

        Raises:
            TypeError: If ``view`` is a
                :class:`~vassi.trajectory.view.SortedTimestampedView`.
            ValueError: If ``element_type`` is neither ``"individual"`` nor
                ``"dyad"``.
            ValueError: If the schema of the view does not have a ``group_key``
                or an ``identity_key``.
            ValueError: If the rows of an individual in a group are not
                adjacent.
            ValueError: If ``element_type`` is ``"dyad"`` and a group has only
                one individual. The message names the group.
            ValueError: If the timestamps of two individuals in one group do not
                differ by a whole number of timesteps.
            ValueError: If the declared timestep does not divide the time
                between the first and the last timestamp of an individual.
            ValueError: If a row would not be used at the declared timestep, for
                example because the timestep is twice the spacing of the rows,
                or because a single row is just before another one. The message
                names the group, the individual and the timestamp of the first
                such row. Declare the spacing of the rows with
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
            >>> from vassi.containers.dataset import Dataset
            >>> from vassi.trajectory import Schema
            >>> from vassi.trajectory.view import TimestampedView
            >>> schema = Schema().column("time", float, None).with_timestamp_key("time")
            >>> schema = schema.column("cage", int, None).with_group_key("cage").with_timestep(0.04)
            >>> schema = schema.column("mouse", int, None).with_identity_key("mouse")
            >>> store = DataStore(schema).with_column("time", np.tile([0.0, 0.04, 0.08], 2))
            >>> store = store.with_column("cage", np.ones(6, int))
            >>> store = store.with_column("mouse", np.repeat([7, 9], 3))
            >>> Dataset.from_view(TimestampedView(store.as_view(), schema), element_type="dyad")
            Dataset[Dyad](len=1, num_samples=6)
        """
        ...

    @staticmethod
    def from_file(
        path: Path | str,
        *,
        element_type: Literal["individual", "dyad"],
        mmap_threshold: int | None = 0,
    ) -> Dataset:
        """Create a dataset from an Arrow IPC file.

        The method takes the trajectory :class:`~vassi.trajectory.Schema` from the
        metadata of the file and creates the dataset in the same way as
        :meth:`~vassi.containers.dataset.Dataset.from_view`.

        If the stored schema does not declare a :term:`timestep <Timestep>`, the
        spacing between consecutive timestamps, one is inferred for the whole
        dataset. :meth:`~vassi.containers.dataset.Dataset.from_view` describes how,
        and which data need a declared one.

        Args:
            path: Path of the file. Write it with
                :meth:`DataStore.to_file <vassi.columnar_store.store.DataStore.to_file>`
                from a store with a trajectory :class:`~vassi.trajectory.Schema`. It
                has one row per timestamp and individual, and the rows of an
                individual in a group must be adjacent. A file that other
                software wrote lacks the metadata of the columns.
            element_type: ``"individual"`` for one element per individual, or
                ``"dyad"`` for one per ordered pair of two individuals of a
                group.
            mmap_threshold: Size in bytes. Columns with more bytes are
                memory-mapped. Their data stays in the file and is read when it
                is used. This needs less memory, but the access can be slower.
                The other columns are copied into memory. The file must stay
                available as long as the dataset is in use. Defaults to ``0``,
                which maps every column. ``None`` copies every column.

        Returns:
            A new :class:`~vassi.containers.dataset.Dataset` with the groups of the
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
                :meth:`~vassi.containers.dataset.Dataset.from_view`.
            IOError: If the file cannot be opened or is not an Arrow IPC file.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> from vassi.containers.dataset import Dataset
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> from vassi.trajectory.view import TimestampedView
            >>> view = multi_subject_timestamped_view()
            >>> schema = view.schema.with_group_key("sequence").with_identity_key("subject_id")
            >>> store = TimestampedView(view.as_collection(), schema).to_store()
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = Path(directory) / "tracks.arrow"
            ...     store.to_file(path)
            ...     Dataset.from_file(path, element_type="dyad")
            Dataset[Dyad](len=1, num_samples=48)
        """
        ...

    def __len__(self) -> int: ...
    @property
    def num_samples(self) -> int:
        """Number of timestamps, summed over all elements.

        A timestamp is counted in every element that has it. In a dataset of
        dyads, a timestamp that two individuals share is counted for ``(a, b)``
        and for ``(b, a)``. A dyad without a common timestamp counts as ``0``.
        """
        ...

    @property
    def actors(self) -> set[tuple[int | str, int | str]]:
        """Ids of the individuals that are the actor of an element, as pairs
        ``(group_id, actor_id)``.

        An animal that was tracked in two groups has a pair for each group. In a
        dataset of individuals, these are all individuals. In a dataset of
        dyads, an individual can also be in the dataset as a recipient only, for
        example after :meth:`~vassi.containers.dataset.Dataset.with_selection`.
        :attr:`~vassi.containers.dataset.Dataset.individuals` contains it too.
        """
        ...

    @property
    def individuals(self) -> set[tuple[int | str, int | str]]:
        """Ids of all individuals, actors and recipients, as pairs
        ``(group_id, individual_id)``.

        In a dataset of individuals, this is the same set as
        :attr:`~vassi.containers.dataset.Dataset.actors`. In a dataset of dyads, it
        also contains the individuals that are only recipients.
        """
        ...

    def get(self, key: int | str) -> Group:
        """Return the group with the given id.

        Args:
            key: Id of the group, an :class:`int` or a :class:`str` like the
                group ids of the dataset.

        Returns:
            The :class:`~vassi.containers.group.Group` with the annotations and
            predictions that the dataset has for it. Its class is the one that
            belongs to the dataset, for example
            :class:`~vassi.containers.group.AnnotatedGroup` for an
            :class:`~vassi.containers.dataset.AnnotatedDataset`.

        Raises:
            KeyError: If the dataset does not have a group with this id.
            TypeError: If the id is a string in a dataset with integer ids, or
                an integer in a dataset with string ids.

        Example:
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> group = dataset.get("cage_1")
            >>> group.num_samples
            16
        """
        ...

    def __iter__(self) -> DatasetIterator[Group]: ...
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
            timestamps without a label. All timestamps of a dataset without
            annotations have ``None``.

        Example:
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> intervals = dataset.describe()
            >>> intervals[0]
            {'global_start': 0, 'len': 8, 'category_code': None}
        """
        ...

    def distance_matrix(
        self,
        keypoint_key: str | Point,
        keypoint_key_other: str | Point | None = None,
    ) -> dict[int | str, DistanceMatrix]:
        """Compute the smallest distances between the individuals of each group.

        The method calls
        :meth:`Group.distance_matrix <vassi.containers.group.Group.distance_matrix>`
        for every group. Entry ``(t, i, j)`` of a matrix is the smallest
        distance from the :term:`keypoints <Keypoint>` of individual ``i`` to
        those of individual ``j``. Keypoints are tracked body points such as a
        nose or a tail base. ``keypoint_key`` gives the keypoints of ``i``, and
        ``keypoint_key_other`` gives those of ``j``. With ``keypoint_key``
        alone, both sides have the same keypoints and each matrix is symmetric.

        Each matrix covers the individuals of its group that share a timestamp
        with another one, and leaves out all others. Its time window goes from
        the first to the last timestamp that two individuals share. A dataset of
        individuals and the dataset of all their dyads give the same matrices.
        After a selection of individuals, the matrices contain only the
        remaining ones. A :class:`~vassi.containers.sampling.NeighborExtractor` still
        uses the others as neighbors.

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
            A dict from the id of a group to its
            :class:`~vassi.containers.sampling.DistanceMatrix`. The example in the
            documentation of that class has different keypoints for the two
            sides. A group in which no two individuals share a timestamp is left
            out, and its columns are not checked.

        Raises:
            KeyError: If a column does not exist in a group where two
                individuals share a timestamp.
            ValueError: If the element type or the declared shape of a column is
                not that of a keypoint column.
            ValueError: If two covered individuals of one group have different
                numbers of keypoints in a column.
            ValueError: If the cardinality of a
                :class:`~vassi.postural_features.expressions.temporal.Point` is not
                the number of keypoints in its column, or if its selection is
                empty.
            ValueError: If a
                :class:`~vassi.postural_features.expressions.temporal.Point` is the
                result of an operation other than a selection, for example of
                ``define()``, ``cache()`` or ``absolute()``.

        Example:
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> matrices = dataset.distance_matrix("keypoints")
            >>> sorted(matrices)
            ['cage_1', 'cage_2']
            >>> matrices["cage_1"].matrix.shape
            (8, 2, 2)
        """
        ...

    def element_ranges(
        self,
    ) -> list[
        tuple[tuple[int | str, int | str | tuple[int | str, int | str]], int, int]
    ]:
        """List the range of rows of each element.

        The arrays with one row per timestamp, such as
        :attr:`AnnotatedDataset.y <vassi.containers.dataset.AnnotatedDataset.y>` and
        :attr:`PredictedDataset.y_proba <vassi.containers.dataset.PredictedDataset.y_proba>`,
        contain the rows of all elements one after the other. ``y[start:stop]``
        are the rows of one element. For a dyad without a common timestamp,
        ``start`` and ``stop`` are equal.

        Returns:
            A list with one tuple ``((group_id, key), start, stop)`` per
            element, in the order of the groups and within a group in the order
            of its elements. The key is the id of an individual, or the pair
            ``(actor, recipient)`` of a dyad. Together, the ranges contain every
            row once.

        Example:
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> ranges = dataset_two_cages().element_ranges()
            >>> len(ranges)
            4
            >>> ranges[0]
            (('cage_1', ('resident', 'intruder')), 0, 8)
            >>> ranges[-1]
            (('cage_2', ('intruder', 'resident')), 24, 32)
        """
        ...

    def sampler(
        self, *, random_state: int | np.random.Generator | None = None
    ) -> Sampler:
        """Create a sampler that draws samples from this dataset.

        ``dataset.sampler(random_state=0)`` is the same as
        ``Sampler(dataset, random_state=0)``. The methods of a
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
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> sampler = dataset.sampler(random_state=0)
            >>> repr(sampler)
            'Sampler(Dataset[Dyad], samples=32, excluded=0)'
        """
        ...

    @overload
    def with_annotations(
        self,
        observations: Mapping[str, IntervalTable | QuantizedIntervalTable],
        *,
        category_config: Mapping[str, CategoryConfig | tuple[CategoricalDType, str]],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> MultiTargetDataset: ...
    @overload
    def with_annotations(
        self,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedDataset:
        """Add annotations from a table of intervals.

        Each interval labels the timestamps from its start to its stop, both
        included, in the element that its columns ``group``, ``actor`` and, for
        dyads, ``recipient`` name. An interval of the dyad ``(a, b)`` does not
        label ``(b, a)``. The part of an interval outside the timestamps of its
        element is ignored. Intervals of elements that are not in this dataset,
        for example after :meth:`~vassi.containers.dataset.Dataset.with_selection`,
        are ignored too. If this dataset already has annotations, the new ones
        replace them.

        To annotate several :term:`targets <Target>`, sets of exclusive
        categories with one background each, pass two mappings. One maps the
        name of each target to its table, and the other to its configuration.
        The result is a :class:`~vassi.containers.multi_target.MultiTargetDataset`,
        also if there is only one target. Its targets are in the order of
        ``category_config``, and ``gaps`` applies to all of them. Different
        targets can have categories of the same name. With
        ``gaps="unlabeled"``, a target without a table is unlabeled at every
        timestamp. For data without any annotations, pass ``{}`` as
        ``observations``.

        Args:
            observations: Interval table with the annotations, or a mapping from
                the name of each target to its table. Besides the boundaries, a
                table has the categorical column ``category`` and the identity
                columns ``group``, ``actor`` and, for dyads, ``recipient``,
                which name the element of each interval. For integer ids, these
                are integer columns. For string ids, they are categorical
                columns with the same categories in the same order as the ids.
                The boundaries are timestamps of the trajectories, which are
                whole numbers. In a dataset from
                :meth:`~vassi.containers.dataset.Dataset.from_view` or
                :meth:`~vassi.containers.dataset.Dataset.from_file`, such a timestamp
                is the time divided by the timestep.
                ``quantized, _ = table.quantize(timestep)`` converts times that
                are whole multiples of the timestep. Round other times yourself
                with ``np.round(seconds / timestep).astype(np.int64)``. Both
                need timestamp ``0`` to be at time 0. If it is not, subtract the
                time of timestamp ``0`` from the times first. In a loaded
                dataset, this time is ``transform.offset`` and the timestep is
                ``1 / transform.scale``, where ``transform`` is
                ``element.trajectory.timestamp_transform`` of any element of the
                group. Both are in the unit of the stored timestamps. The offset
                is not 0 if a remainder was subtracted from the timestamps of
                the group. It can therefore differ between groups. An inferred
                timestep can be smaller than the spacing of the stored rows.
                :meth:`~vassi.containers.dataset.Dataset.from_view` describes both.
                Pass a :class:`~vassi.tabular_intervals.QuantizedIntervalTable`, or an
                :class:`~vassi.tabular_intervals.IntervalTable` whose float boundaries
                are all whole numbers.
            category_config: Categories of the column ``category``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``, or a mapping from the
                name of each target to one of these.
            gaps: Label of the timestamps outside all intervals. With the
                default ``"background"``, they get the background category. With
                ``"unlabeled"``, they do not have a category, and scores and
                draws by category leave them out. Use it if their behavior is
                not known, for example because only a part of the time was
                annotated. The time in which no behavior occurred then needs
                intervals of the background category.

        Returns:
            A new :class:`~vassi.containers.dataset.AnnotatedDataset`. If this dataset
            has predictions, an
            :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` that keeps
            them. For mappings, a
            :class:`~vassi.containers.multi_target.MultiTargetDataset`.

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
            ValueError: If ``category_config`` is an empty mapping, if
                ``observations`` has a name that ``category_config`` lacks, or
                if this dataset has predictions. An error in the table or the
                configuration of a target names the target.
            ValueError: If ``gaps`` is ``"background"`` and ``observations``
                leaves out a target.
            TypeError: If only one of ``observations`` and ``category_config``
                is a mapping.

        Example:
            >>> from vassi.containers import CategoryConfig, extract_observations
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> observations = extract_observations(dataset, column="annotation")
            >>> categories = ["background", "approach"]
            >>> config = CategoryConfig(categories, background="background")
            >>> annotated = dataset.with_annotations(
            ...     observations, category_config=config
            ... )
            >>> annotated.num_samples_by_category()
            {'approach': 16, 'background': 16}
            >>> sparse = dataset.with_annotations(
            ...     observations.slice(0, 2), category_config=config, gaps="unlabeled"
            ... )
            >>> int(sparse.labeled.sum())
            4

        Warning:
            Whole numbers in another unit, such as seconds, are read as
            timestamps and label the wrong ones without an error. If all
            intervals lie outside the timestamps of their elements, or belong to
            elements that are not in this dataset, the method does not raise an
            error either. Every timestamp is then background, or unlabeled with
            ``gaps="unlabeled"``.

            With ``exclude``, :func:`~vassi.containers.extract_observations` leaves
            out the intervals of the given categories. With the default of
            ``gaps``, their timestamps become background. Pass
            ``gaps="unlabeled"`` to leave them without a label.

            If some groups were scored only for some of the targets, pass
            ``gaps="unlabeled"`` and add intervals of the background for the
            time that was scored. A group without intervals in the table of a
            target is then unlabeled for this target. With the default, it is
            background, and predictions of a behavior in this group count as
            errors.
        """
        ...

    @overload
    def with_predictions(
        self: AnnotatedDataset,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]],
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> AnnotatedPredictedDataset: ...
    @overload
    def with_predictions(
        self,
        y_proba: np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]],
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> PredictedDataset:
        """Add predicted probabilities, one row per timestamp.

        The result has probabilities and no predicted labels until you call
        :meth:`~vassi.containers.dataset.PredictedDataset.discretize` on it.
        Annotations are kept. If this dataset already has predictions, the new
        ones replace them.

        Args:
            y_proba: Probabilities as an array of shape
                ``(num_samples, n_categories)`` with element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`. The rows are in the order
                of the elements, and within an element in the order of the
                timestamps. :meth:`~vassi.containers.dataset.Dataset.element_ranges`
                returns the rows of each element. The columns are in the order
                of the categories in ``category_config``. Rows that do not sum
                to 1 are accepted and stay as they are.
            category_config: Categories of the columns of ``y_proba``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. They can differ from
                the categories of the annotations.

        Returns:
            A new :class:`~vassi.containers.dataset.PredictedDataset`. If this dataset
            has annotations, an
            :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` that keeps
            them.

        Raises:
            TypeError: If ``y_proba`` is not a numpy array of element type
                :class:`np.float32 <numpy.float32>` or
                :class:`np.float64 <numpy.float64>`.
            ValueError: If the shape of ``y_proba`` is not
                ``(num_samples, n_categories)``.
            ValueError: If ``y_proba`` contains ``NaN``, a negative value or an
                infinite value. The message names its row and category.

        Example:
            >>> import numpy as np
            >>> from vassi.containers import CategoryConfig
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> categories = ["background", "approach"]
            >>> config = CategoryConfig(categories, background="background")
            >>> generator = np.random.default_rng(0)
            >>> proba = generator.random((dataset.num_samples, 2))
            >>> proba = proba / proba.sum(axis=1, keepdims=True)
            >>> predicted = dataset.with_predictions(proba, category_config=config)
            >>> predicted.y_proba.shape
            (32, 2)
        """
        ...

    @overload
    def predict(
        self: AnnotatedDataset,
        model: Classifier,
        extractor: BaseExtractor,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> AnnotatedPredictedDataset: ...
    @overload
    def predict(
        self,
        model: Classifier,
        extractor: BaseExtractor,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
    ) -> PredictedDataset:
        """Predict the probability of each category at each timestamp.

        ``extractor`` computes the features of each element, and
        ``predict_proba`` of ``model`` computes the probabilities from them. The
        probabilities are stored in the same way as by
        :meth:`~vassi.containers.dataset.Dataset.with_predictions`. ``predict_proba``
        is called once per element, with one row per timestamp. It is not called
        for an element without timestamps. The result does not contain the model
        or the extractor.

        A classifier for several :term:`targets <Target>`, sets of exclusive
        categories with one background each, needs a dataset that is annotated
        for them. For data without annotations, call
        ``dataset.with_annotations({}, category_config=configs, gaps="unlabeled")``
        first, where ``configs`` maps the name of each target to its
        configuration.
        :meth:`MultiTargetDataset.predict <vassi.containers.multi_target.MultiTargetDataset.predict>`
        of the result takes the same mapping.

        Args:
            model: Fitted classifier with the methods of
                :class:`~vassi.containers.protocols.Classifier` and the attribute
                ``classes_``.
                :meth:`AnnotatedDataset.fit <vassi.containers.dataset.AnnotatedDataset.fit>`
                returns one, together with its ``category_config``.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. In a dataset of
                dyads, such an extractor reads the columns of ``actor_sources``
                from the trajectory of the actor, and those of
                ``recipient_sources`` from the trajectory of the recipient.
                Without ``recipient_sources``, the features describe the actor
                only. A dataset of individuals accepts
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
            A new :class:`~vassi.containers.dataset.PredictedDataset`. If this dataset
            has annotations, an
            :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` that keeps
            them.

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
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit.

        Example:
            >>> import numpy as np
            >>> from sklearn.dummy import DummyClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     category_config_approach,
            ...     dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> dataset = dataset_two_cages()
            >>> extractor = keypoint_kernel_extractor()
            >>> config = category_config_approach()
            >>> model = DummyClassifier(strategy="uniform").fit(
            ...     np.zeros((2, 2)), [0, 1]
            ... )
            >>> predicted = dataset.predict(model, extractor, category_config=config)
            >>> predicted.y_proba.shape
            (32, 2)
        """
        ...

    def with_selection(
        self,
        actors: Iterable[
            int
            | str
            | tuple[int | str, int | str]
            | selection_scope.Actor
            | selection_scope.SpecificActor
            | selection_scope.Group
        ],
        *,
        discard: bool = False,
        include_recipients: bool = False,
    ) -> Self:
        """Keep or remove the elements of the given actors.

        An entry of ``actors`` names an actor by its id, by a tuple
        ``(group_id, actor_id)``, or with a scope from
        :mod:`~vassi.containers.scoping.selection_scope`. An id without a group
        matches in every :term:`group <Group>`, a set of individuals observed
        together. Name the group as well if two groups use the same id for
        different animals. The entries can be of different kinds, and an actor
        is selected if at least one of them matches. Groups without remaining
        elements are removed.

        In a dataset of :term:`dyads <Dyad>`, ordered pairs of an actor and a
        recipient, only the actor counts by default. Keeping an individual keeps
        the dyads in which it is the actor, and removing it removes these dyads.
        A removed individual stays the recipient in the dyads of the other
        actors. For example, removing ``0`` from a group with the individuals
        ``0``, ``1`` and ``2`` keeps the dyads of ``1`` and ``2``, including
        ``(1, 0)`` and ``(2, 0)``. With ``include_recipients=True``, the
        recipient counts as well, and only ``(1, 2)`` and ``(2, 1)`` remain.

        A removed individual also stays a neighbor for a
        :class:`~vassi.containers.sampling.NeighborExtractor`. An element therefore
        has the same features before and after a selection.
        The returned dataset keeps the trajectories of all individuals of its
        remaining groups in memory.

        Args:
            actors: The actors to select. Each entry is one of these:

                - an actor id, an :class:`int` or a :class:`str`, for this actor
                  in every group
                - a tuple ``(group_id, actor_id)``, for this actor in one group
                - a :class:`~vassi.containers.scoping.selection_scope.Actor`, for
                  example ``Actor("resident")``, with the same effect as the id
                - a :class:`~vassi.containers.scoping.selection_scope.SpecificActor`,
                  with the same effect as the tuple
                - a :class:`~vassi.containers.scoping.selection_scope.Group`, for
                  several actors, listed by group

            discard: With the default ``False``, the elements of the given
                actors are kept and the others are removed. With ``True``, it is
                the other way around.
            include_recipients: With the default ``False``, only the actor of a
                dyad counts. With ``True``, the dyads whose actor and recipient
                are both in ``actors`` are kept. Together with ``discard=True``,
                the dyads whose actor or recipient is in ``actors`` are removed.
                An entry can then also name an individual that is only a
                recipient. :meth:`~vassi.containers.dataset.Dataset.split` describes
                when a train part needs this.

        Returns:
            A new object of the same class with the remaining elements, in the
            order of this dataset. They keep their annotations and predictions.

        Raises:
            KeyError: If an entry names a group that is not in the dataset, or
                an actor that is not in this group. For an id without a group,
                only a string that is not in the categories of the ids raises
                it. Any other id without a matching actor is skipped.
            TypeError: If an id is a string in a dataset with integer ids, or an
                integer in a dataset with string ids. Also if an entry is of
                another type, for example a
                :class:`~vassi.containers.scoping.interaction_scope.ThisDyad`.
            TypeError: If ``actors`` is a single string or another value that is
                not an iterable. Pass a list for one id.
            ValueError: If ``actors`` is empty, or if no element remains.
            ValueError: If ``include_recipients`` is ``True`` in a dataset of
                individuals.

        Example:
            >>> from vassi.containers.scoping import selection_scope
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> residents = dataset.with_selection([selection_scope.Actor("resident")])
            >>> sorted(residents.actors)
            [('cage_1', 'resident'), ('cage_2', 'resident')]
        """
        ...

    def split(
        self,
        size: int | float,
        *,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[Self, Self]:
        """Split the actors into a train and a test dataset.

        An actor is one individual in one :term:`group <Group>`, a set of
        individuals observed together. Each actor is assigned to one side, with
        all timestamps of the elements in which it is the actor. A group can
        have actors on both sides. It is then in both datasets, each time with
        the elements of the actors on this side.

        An animal that was tracked in two groups is two actors. They can end up
        on different sides without an error. Pass a
        :class:`~vassi.containers.scoping.grouping_scope.Actor` that maps each actor
        id to a different block as ``group_by``. All elements with this animal
        as the actor are then on one side. If the animal has another id in each
        group, map these ids to the same block.

        In a dataset of :term:`dyads <Dyad>`, ordered pairs of an actor and a
        recipient, the actor decides on which side a dyad is. An individual of
        the test side can therefore still be the recipient in dyads of the train
        side. If features and labels are the same in both directions, the
        training samples of ``(1, 0)`` are nearly copies of the test samples of
        ``(0, 1)``. This
        :term:`leakage <Leakage>` of labels between the two sides makes the test
        score too high. A
        :class:`~vassi.containers.scoping.grouping_scope.Actor` scope does not prevent
        this. Pass a :class:`~vassi.containers.scoping.grouping_scope.Group` that maps
        each group to a different block as ``group_by`` to keep whole groups on
        one side. If groups share animals, give them the same block, which
        covers both cases. If this is not possible, remove the train dyads
        toward test individuals with
        ``train.with_selection(train.actors, include_recipients=True)``.

        A :class:`~vassi.containers.sampling.NeighborExtractor` computes features
        toward the nearest individuals of the group, for individuals and for
        dyads. An individual of the test side can be a neighbor in training samples.
        Only ``group_by`` with a
        :class:`~vassi.containers.scoping.grouping_scope.Group` keeps all neighbors on
        one side.

        Without ``group_by``, every group gives a share of its actors to the
        train side that is in proportion to its number of actors, rounded up or
        down. The shares with the largest fractional part are rounded up. If only
        some of several groups with the same number of actors are rounded up,
        ``random_state`` chooses them. It also chooses the actors within each
        group.

        Args:
            size: Size of the train side, which is returned first. An
                :class:`int` is a number of actors. A :class:`float` in
                ``(0, 1)`` is a fraction of the actors, rounded to the nearest
                whole number, and up in case of a tie. The remaining actors form
                the test side.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                The blocks are taken in random order, and each one is added to
                the train side if this side then has at most ``size`` actors.
                The train side can end up smaller than ``size``. Defaults to
                ``None``, which assigns each actor separately.
            random_state: Seed or :class:`numpy.random.Generator`. The same
                integer gives the same split of a dataset again. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A pair ``(train, test)`` of datasets of the same class as this one.

        Raises:
            ValueError: If ``size`` does not split the actors into two non-empty
                sides. This is the case for a :class:`float` outside ``(0, 1)``,
                and for a number, given or rounded from a fraction, that is
                negative, ``0`` or at least the number of actors.
            ValueError: If ``group_by`` leaves out an actor, recipient, dyad or
                group of the dataset, or has an entry for an id that is not in
                the dataset. Also if it assigns the elements of one actor to
                different blocks, or needs recipients in a dataset of
                individuals.
            ValueError: If ``group_by`` has fewer than two blocks, or if every
                block has more actors than ``size``.

        Example:
            >>> from vassi.containers.scoping import grouping_scope
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> animals = {animal: animal for _, animal in dataset.actors}
            >>> train, test = dataset.split(
            ...     0.5, group_by=grouping_scope.Actor(animals), random_state=0
            ... )
            >>> # Each animal is still a recipient on the other side.
            >>> sorted(train.actors)
            [('cage_1', 'resident'), ('cage_2', 'resident')]
            >>> sorted(test.actors)
            [('cage_1', 'intruder'), ('cage_2', 'intruder')]
        """
        ...

    def k_fold(
        self,
        k: int,
        *,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> Sequence[tuple[Self, Self]]:
        """Split the actors into ``k`` folds.

        A :term:`fold <Fold>` is one train-test partition of the actors. Each
        actor is in the test part of one fold and in the train part of all
        others, with all timestamps of the elements in which it is the actor.
        Without ``group_by``, the actors of each group are spread over the
        folds, and the numbers of test actors in two folds differ by at most
        one.

        An animal that was tracked in two groups, is the recipient of a dyad or
        is a neighbor for a :class:`~vassi.containers.sampling.NeighborExtractor` can
        be on both sides of a fold. :meth:`~vassi.containers.dataset.Dataset.split`
        describes a ``group_by`` for each case, and a selection without
        recipients of the other side.

        Args:
            k: Number of folds. Must be at least 2.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                Defaults to ``None``, which assigns each actor separately.
            random_state: Seed or :class:`numpy.random.Generator`. The same
                integer gives the same folds of a dataset again. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A list of ``k`` pairs ``(train, test)`` of datasets of the same
            class as this one.

        Raises:
            ValueError: If ``k`` is below 2 or larger than the number of actors.
            ValueError: If ``group_by`` leaves out an actor, recipient, dyad or
                group of the dataset, or has an entry for an id that is not in
                the dataset. Also if it assigns the elements of one actor to
                different blocks, or needs recipients in a dataset of
                individuals.
            ValueError: If ``group_by`` has fewer blocks than ``k``.

        Example:
            >>> from vassi.doc_fixtures.containers import dataset_two_cages
            >>> dataset = dataset_two_cages()
            >>> folds = dataset.k_fold(2, random_state=0)
            >>> len(folds)
            2
        """
        ...

    @override
    def __repr__(self) -> str: ...

class AnnotatedDataset(Dataset):
    """A dataset, a collection of :term:`groups <Group>` of individuals observed
    together, with annotations.

    :meth:`~vassi.containers.dataset.Dataset.with_annotations` returns this class. The
    annotations are the ground truth that predictions are compared with.
    :attr:`~vassi.containers.dataset.AnnotatedDataset.y` has the category of each
    :term:`timestamp <Timestamp>` as a number, and
    :attr:`~vassi.containers.dataset.AnnotatedDataset.annotations` has the annotations
    as a table of intervals. Both contain all elements, in the order that
    :class:`~vassi.containers.dataset.Dataset` describes. The names of the categories
    are in :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`.

    :meth:`~vassi.containers.dataset.Dataset.with_predictions` and
    :meth:`~vassi.containers.dataset.Dataset.predict` keep the annotations and return
    an :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`.

    :meth:`~vassi.containers.dataset.AnnotatedDataset.split` and
    :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold` make sure that every
    required category is on both sides of a split and in the test part of every
    fold. :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` trains and
    predicts in a cross-validation. To predict new data, train one model on the
    whole dataset with :meth:`~vassi.containers.dataset.AnnotatedDataset.fit`.

    Example:
        >>> from vassi.containers import CategoryConfig, extract_observations
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> annotations = extract_observations(dataset, column="annotation")
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> annotated = dataset.with_annotations(
        ...     annotations, category_config=config
        ... )
        >>> annotated.num_samples_by_category()
        {'approach': 16, 'background': 16}
        >>> annotated.y.shape
        (32,)
    """

    @override
    def get(self, key: int | str) -> AnnotatedGroup: ...
    @override
    def __iter__(self) -> DatasetIterator[AnnotatedGroup]: ...
    @property
    def y(self) -> np.ndarray[tuple[int], np.dtype[np.uint8 | np.float32]]:
        """Category code of each timestamp as a 1-D array.

        A code is the position of a category in the categories of
        :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`. The array
        contains all elements one after the other.
        :meth:`~vassi.containers.dataset.Dataset.element_ranges` returns the rows of
        each element.

        The element type is :class:`np.uint8 <numpy.uint8>`. If this dataset was
        annotated with ``gaps="unlabeled"``, it is
        :class:`np.float32 <numpy.float32>`, and unlabeled timestamps are
        ``NaN``. ``y[labeled].astype(np.uint8)``, with
        :attr:`~vassi.containers.dataset.AnnotatedDataset.labeled` as ``labeled``,
        gives the codes of the labeled timestamps.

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

        All entries are ``True`` unless this dataset was annotated with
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
        passed to :meth:`~vassi.containers.dataset.Dataset.with_annotations` are
        therefore joined into one row. Intervals end at the border of an
        element. The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the
        column ``category`` and the identity columns ``group``, ``actor`` and,
        for dyads, ``recipient``. Background intervals have rows too. Together,
        the rows cover all timestamps of every element except the unlabeled
        ones.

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
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.num_samples_by_predicted_category`
        counts the predicted labels of an
        :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`.

        Args:
            categories: Names of the categories to count. A category without
                annotated timestamps gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the annotations.

        Returns:
            A dict from the name of a category to its number of timestamps. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> annotated = annotated_dataset_two_cages()
            >>> annotated.num_samples_by_category()
            {'approach': 16, 'background': 16}
        """
        ...

    def num_intervals_by_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the annotated intervals of each category.

        The count of a category is its number of rows in
        :attr:`~vassi.containers.dataset.AnnotatedDataset.annotations`. An
        :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category. Adjacent intervals of one category count as one.
        Intervals end at the border of an element. Background intervals are
        counted, and unlabeled timestamps do not belong to an interval.
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.num_intervals_by_predicted_category`
        counts the predicted intervals of an
        :class:`~vassi.containers.dataset.AnnotatedPredictedDataset`.

        Args:
            categories: Names of the categories to count. A category without
                annotated intervals gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the annotations.

        Returns:
            A dict from the name of a category to its number of intervals. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> annotated = annotated_dataset_two_cages()
            >>> annotated.num_intervals_by_category()
            {'approach': 8, 'background': 8}
        """
        ...

    @override
    def split(
        self,
        size: int | float,
        *,
        categories: list[str] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[Self, Self]:
        """Split the actors into train and test, with every category on both
        sides.

        Works like :meth:`Dataset.split <vassi.containers.dataset.Dataset.split>`. In
        addition, each side has at least one timestamp of every required
        category. A category counts for an actor if it occurs in any element in
        which this individual is the actor. Because of the categories, a group
        can give more or fewer actors to the train side than its share, and the
        number can differ between two values of ``random_state``. If you select
        the two sides yourself with
        :meth:`~vassi.containers.dataset.Dataset.with_selection`, the categories are
        not checked.

        An animal that was tracked in two groups, is the recipient of a dyad or
        is a neighbor for a :class:`~vassi.containers.sampling.NeighborExtractor` can
        be on both sides. :meth:`~vassi.containers.dataset.Dataset.split`
        describes a ``group_by`` for each case, and a selection without
        recipients of the other side.

        Args:
            size: Size of the train side, which is returned first. An
                :class:`int` is a number of actors. A :class:`float` in
                ``(0, 1)`` is a fraction of the actors, rounded to the nearest
                whole number, and up in case of a tie. The remaining actors form
                the test side. Because of the required categories, the train
                side can end up with more or fewer actors than ``size``.
            categories: Names of the categories that both sides must have.
                Defaults to ``None``, which requires every category of
                :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`,
                including the background and categories that do not occur in the
                annotations.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                The blocks are taken in random order, and each one is added to
                the train side if this side then has at most ``size`` actors.
                The train side can end up smaller than ``size``. Defaults to
                ``None``, which assigns each actor separately.
            random_state: Seed or :class:`numpy.random.Generator`. The same
                integer gives the same split of a dataset again. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A pair ``(train, test)`` of annotated datasets.

        Raises:
            ValueError: If ``size`` does not split the actors into two non-empty
                sides, as in :meth:`~vassi.containers.dataset.Dataset.split`.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`.
            ValueError: If no split of the actors, or of the blocks of
                ``group_by``, has every required category on both sides. The
                message names a category that fewer than two of them have, or
                one that cannot be on both sides together with the others.
            ValueError: If the search for an assignment stops before it finds
                one. Another ``random_state`` can succeed.
            ValueError: If ``group_by`` leaves out an actor, recipient, dyad or
                group of the dataset, or has an entry for an id that is not in
                the dataset. Also if it assigns the elements of one actor to
                different blocks, or needs recipients in a dataset of
                individuals.
            ValueError: If ``group_by`` has fewer than two blocks, or if every
                block has more actors than ``size``.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> annotated = annotated_dataset_two_cages()
            >>> train, test = annotated.split(0.5, random_state=0)
            >>> len(train), len(test)
            (1, 1)
        """
        ...

    @override
    def k_fold(
        self,
        k: int,
        *,
        categories: list[str] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> Sequence[tuple[Self, Self]]:
        """Split the actors into ``k`` folds, with every category in each test
        part.

        Works like :meth:`Dataset.k_fold <vassi.containers.dataset.Dataset.k_fold>`.
        In addition, the test part of every :term:`fold <Fold>`, one train-test
        partition of the actors, has at least one timestamp of every required
        category. A category counts for an actor if it occurs in any element in
        which this individual is the actor. Because of the categories, the
        numbers of test actors in two folds can differ by more than one, and the
        actors of a group can be spread unevenly over the folds. If you select
        the folds yourself with
        :meth:`~vassi.containers.dataset.Dataset.with_selection`, the categories are
        not checked.

        With ``categories``, the train part of every fold also has each other
        category that at least two actors or blocks of ``group_by`` show. In
        rare cases, mostly with a small ``k`` and many categories that few actors
        show, such folds are not found, and the train part of a fold lacks one of
        these categories. Another ``random_state`` can succeed.

        An animal that was tracked in two groups, is the recipient of a dyad or
        is a neighbor for a :class:`~vassi.containers.sampling.NeighborExtractor` can
        be on both sides of a fold. :meth:`~vassi.containers.dataset.Dataset.split`
        describes a ``group_by`` for each case, and a selection without
        recipients of the other side.

        Args:
            k: Number of folds. Must be at least 2.
            categories: Names of the categories that the test part of every fold
                must have. Defaults to ``None``, which requires every category
                of :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`,
                including the background and categories that do not occur in the
                annotations.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                Defaults to ``None``, which assigns each actor separately.
            random_state: Seed or :class:`numpy.random.Generator`. The same
                integer gives the same folds of a dataset again. Defaults to
                ``None``, which takes a random seed from the system.

        Returns:
            A list of ``k`` pairs ``(train, test)`` of annotated datasets.

        Raises:
            ValueError: If ``k`` is below 2 or larger than the number of actors.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`.
            ValueError: If no assignment of the actors, or of the blocks of
                ``group_by``, has every required category in every fold. The
                message names a category that fewer than ``k`` of them have, or
                one that cannot be in every fold together with the others.
            ValueError: If the search for an assignment stops before it finds
                one. Another ``random_state`` can succeed.
            ValueError: If ``group_by`` leaves out an actor, recipient, dyad or
                group of the dataset, or has an entry for an id that is not in
                the dataset. Also if it assigns the elements of one actor to
                different blocks, or needs recipients in a dataset of
                individuals.
            ValueError: If ``group_by`` has fewer blocks than ``k``.

        Example:
            >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
            >>> annotated = annotated_dataset_two_cages()
            >>> folds = annotated.k_fold(2, random_state=0)
            >>> len(folds)
            2
        """
        ...

    def k_fold_predict(
        self,
        k: int,
        model: Classifier,
        extractor: _ExtractorT,
        sampling_fn: SamplingFn[AnnotatedDataset, _ExtractorT, CategoryConfig],
        *,
        categories: list[str] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        balance_sample_weights: bool | WeightingFn[CategoryConfig] = True,
        random_state: int | np.random.Generator | None = None,
    ) -> AnnotatedPredictedDataset:
        """Predict each actor with a model that was trained on other actors.

        This is a ``k``-fold cross-validation in one call. The actors are
        divided into ``k`` folds. For each :term:`fold <Fold>`, one train-test
        partition of the actors, ``sampling_fn`` draws
        :term:`samples <Sample>`, single timestamps of individuals or dyads,
        from the other folds. A copy of ``model`` is fitted to these samples and
        predicts the actors of the fold. Every element therefore gets its
        probabilities from a model that was trained without the elements of its
        actor. All probabilities in the result are such held-out predictions.
        ``predict_proba`` is called once per element, with one row per
        timestamp. It is not called for an element without timestamps.

        The result does not contain the models of the folds. When you have
        chosen all settings, train the final model on all actors of this dataset
        with :meth:`~vassi.containers.dataset.AnnotatedDataset.fit`.

        By default, every fold needs every category of
        :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`. If too few
        actors or blocks show a category, list the others in ``categories``. If
        at least two of them show it, the train part of every fold still has it,
        with the rare exception that
        :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold` describes.

        If only one actor or block shows a category, the train part of its fold
        lacks it. This fold is drawn before the first classifier is fitted, and
        the draw raises an error if ``sampling_fn`` returns a configuration with
        the category. To predict the other categories, leave this one out of the
        sizes for
        :meth:`Sampler.sample_by_categories <vassi.containers.sampling.Sampler.sample_by_categories>`
        in every fold. The scores then count its timestamps as background,
        unless you name it in their argument ``ignore``.

        This method uses the folds that
        :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold` returns for the same
        ``k``, ``categories``, ``group_by`` and integer ``random_state``. To
        evaluate each fold, pass its ``test.actors`` to
        :meth:`~vassi.containers.dataset.Dataset.with_selection` of the returned
        dataset, as in the example.

        An actor is a pair ``(group_id, actor_id)``. An animal that was tracked
        in two groups is two actors. They can end up on both sides of a fold
        without an error. Pass a
        :class:`~vassi.containers.scoping.grouping_scope.Actor` that maps each actor
        id to a different block as ``group_by``. All elements with this animal
        as the actor are then in one fold. If the animal has another id in each
        group, map these ids to the same block.

        In a dataset of :term:`dyads <Dyad>`, ordered pairs of an actor and a
        recipient, the actor decides in which fold a dyad is. A held-out
        individual can therefore still be the recipient in training samples. If
        features and labels are the same in both directions, for example the
        distance and a mutual contact, the training samples of ``(1, 0)``
        are nearly copies of the held-out samples of ``(0, 1)``. This
        :term:`leakage <Leakage>` of labels between the two sides makes the
        scores too high. A
        :class:`~vassi.containers.scoping.grouping_scope.Actor` scope does not prevent
        this. Pass a :class:`~vassi.containers.scoping.grouping_scope.Group` that maps
        each group to a different block as ``group_by`` to keep whole groups in
        one fold. If groups share animals, give them the same block, which
        covers both cases. If this is not possible, draw from
        ``train.with_selection(train.actors, include_recipients=True)`` in
        ``sampling_fn``. This is needed for mutual behaviors. Directed ones,
        such as chasing, do not need it. The selection also removes the dyads
        toward individuals that are not actors in this dataset, and can remove
        all samples of a rare category from a train part. The draw of this fold
        then fails if it needs the category, possibly after classifiers of other
        folds were fitted.

        With a :class:`~vassi.containers.sampling.NeighborExtractor`, a held-out
        individual can be a neighbor in training samples, for individuals and for
        dyads. Only ``group_by`` with a
        :class:`~vassi.containers.scoping.grouping_scope.Group` keeps all neighbors in
        one fold.

        Args:
            k: Number of folds. Must be at least 2.
            model: Unfitted :class:`~vassi.containers.protocols.Classifier` with
                ``random_state`` among its parameters. The model itself is not
                changed. For each fold, a copy with another seed is fitted.
                Unless ``balance_sample_weights`` is ``False``, ``fit`` must
                accept ``sample_weight``.
            extractor: The :term:`extractor <Extractor>` for the elements of
                this dataset, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`.
            sampling_fn: :term:`Sampling function <Sampling function>`, a
                callable that draws training samples from the train part of a
                fold. It is called once per fold as
                ``sampling_fn(train, extractor, random_state=seed)`` and returns
                a tuple ``(features, labels, category_config)``. ``features`` is
                a 2-D array of element type :class:`np.float64 <numpy.float64>`.
                ``labels`` is a 1-D array of element type
                :class:`np.uint8 <numpy.uint8>` with the category code of each
                sample. A code is the position of a category in the returned
                :class:`~vassi.containers.CategoryConfig`. Every draw needs at
                least one sample of every category in this configuration, and
                must not contain unlabeled samples. The predictions have only
                the categories of this configuration. If the function draws with
                ``seed``, an :class:`int`, the same integer ``random_state``
                gives the same result again.
            categories: Names of the categories that the test part of every fold
                must have. Defaults to ``None``, which requires every category
                of :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`,
                including the background and categories that do not occur in the
                annotations.
            group_by: A scope from :mod:`~vassi.containers.scoping.grouping_scope`
                that assigns every actor of the dataset to a block. A block
                always stays together. The order of the mapping does not matter.
                Defaults to ``None``, which assigns each actor separately.
            balance_sample_weights: ``True``, the default, gives every category
                the same total weight in the samples that were drawn for a fold.
                ``False`` fits without weights. A callable is called once per
                fold as
                ``balance_sample_weights(labels, category_config=config)``, with
                the labels and the configuration of the draw. It returns a 1-D
                array of element type :class:`np.float64 <numpy.float64>` with
                one weight per label.
            random_state: Seed or :class:`numpy.random.Generator` for the folds,
                the draws and the classifiers. Another seed changes all three.
                In each fold, the draw and the classifier get separate seeds
                that are derived from ``random_state``. Defaults to ``None``,
                which takes a random seed from the system.

        Returns:
            A new :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` with
            the held-out probabilities of every element. It does not have
            predicted labels until you call
            :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize` on
            it. The configuration of the predictions is the one that
            ``sampling_fn`` returned.

        Raises:
            ValueError: If ``k``, ``categories`` or ``group_by`` does not pass
                one of the checks that
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold` lists.
            TypeError: If ``model`` is a class, lacks a method or the parameter
                ``random_state``, or cannot be rebuilt from its parameters.
            TypeError: If ``sampling_fn`` does not return the tuple that is
                described above, or if an array in it has another number of
                dimensions or another element type. An error in a draw or a fit
                gives the number of the fold, counted from 1, in its message or
                in a note.
            ValueError: If the drawn features and the drawn labels differ in length.
            ValueError: If the drawn labels lack a category of the drawn
                configuration, or contain a code that is not in it.
            ValueError: If the configuration that ``sampling_fn`` returns
                differs between folds.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit an
                element. All of them are raised before the first draw.
            ValueError: If ``fit`` does not return a classifier with
                ``classes_``.
            ValueError: If the number of weights that a callable returns is not
                the number of labels that it received.
            ValueError: If ``predict_proba`` does not return one row per
                timestamp of the element and one column per category of the
                drawn configuration, or if it returns ``NaN``.

        Example:
            :meth:`~vassi.containers.sampling.Sampler.sample_by_categories` returns the tuple
            that ``sampling_fn`` has to return.

            >>> from sklearn.dummy import DummyClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> def sampling_fn(train, extractor, *, random_state):
            ...     sizes = {"approach": 4, "background": 4}
            ...     drawn, _ = train.sampler(random_state=random_state).sample_by_categories(
            ...         sizes, extractor, background="background"
            ...     )
            ...     return drawn
            >>> annotated = annotated_dataset_two_cages()
            >>> result = annotated.k_fold_predict(
            ...     2,
            ...     DummyClassifier(strategy="uniform"),
            ...     keypoint_kernel_extractor(),
            ...     sampling_fn,
            ...     random_state=0,
            ... ).discretize()
            >>> for _, test in annotated.k_fold(2, random_state=0):
            ...     fold = result.with_selection(test.actors)
            ...     print(fold.num_samples, fold.f1_score_timestamps().shape)
            16 (2,)
            16 (2,)

        Note:
            This method needs ``scikit-learn``, which is part of the extra
            ``classifiers`` of vassi. Install it with
            ``pip install "vassi[classifiers]"``. The method copies ``model`` with
            ``scikit-learn``, even if it comes from another package.
        """
        ...

    def fit(
        self,
        model: _ClassifierT,
        extractor: _ExtractorT,
        sampling_fn: SamplingFn[AnnotatedDataset, _ExtractorT, CategoryConfig],
        *,
        balance_sample_weights: bool | WeightingFn[CategoryConfig] = True,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[_ClassifierT, CategoryConfig]:
        """Train a model on the whole dataset, in the same way as in a fold.

        ``sampling_fn`` draws :term:`samples <Sample>`, single timestamps of
        individuals or dyads, from all elements, and a copy of ``model`` is
        fitted to them. The samples are checked and weighted as in
        :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`.

        Use this method after the cross-validation, with the model, the
        extractor, the sampling function and the weights that you have chosen
        there. Train on the whole train side to predict the test side of a
        :meth:`~vassi.containers.dataset.AnnotatedDataset.split`. To predict new data,
        train on all annotated data. Pass the model and the configuration to
        :meth:`~vassi.containers.dataset.Dataset.predict`.

        Args:
            model: Unfitted :class:`~vassi.containers.protocols.Classifier` with
                ``random_state`` among its parameters. The model itself is not
                changed. A copy with another seed is fitted. Unless
                ``balance_sample_weights`` is ``False``, its method ``fit`` must
                accept ``sample_weight``.
            extractor: The :term:`extractor <Extractor>` that computes the
                features, for example a
                :class:`~vassi.containers.sampling.KernelExtractor`. Pass the same one
                to :meth:`~vassi.containers.dataset.Dataset.predict`.
            sampling_fn: :term:`Sampling function <Sampling function>`, a
                callable that draws training samples, as in
                :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict`.
                It is called once as
                ``sampling_fn(dataset, extractor, random_state=seed)``, with
                this dataset. The drawn samples have to contain every category
                of the configuration that it returns.
            balance_sample_weights: ``True``, the default, gives every category
                the same total weight in the drawn samples. ``False`` fits
                without weights. A callable is called once as
                ``balance_sample_weights(labels, category_config=config)`` and
                returns one weight per label.
            random_state: Seed or :class:`numpy.random.Generator`. The draw and
                the classifier get separate seeds that are derived from it. The
                same integer gives the same model again if ``sampling_fn`` draws
                with its seed. Defaults to ``None``, which takes a random seed
                from the system.

        Returns:
            A tuple ``(model, category_config)`` with the fitted copy and the
            configuration that ``sampling_fn`` returned. The copy has the class
            of the argument ``model``.

        Raises:
            TypeError: If ``model`` is a class, lacks a method or the parameter
                ``random_state``, or cannot be rebuilt from its parameters.
            TypeError: If ``sampling_fn`` does not return a tuple of features,
                labels and configuration, or if an array in it has another
                number of dimensions or another element type.
            ValueError: If the drawn features and the drawn labels differ in length.
            ValueError: If the drawn labels lack a category of the drawn
                configuration, or contain a code that is not in it.
            KeyError: If ``extractor`` reads a column that the trajectories do
                not have. :class:`~vassi.containers.sampling.KernelExtractor`
                describes the other errors of an extractor that does not fit an
                element. All of them are raised before the draw.
            ValueError: If ``fit`` of the classifier does not return a
                classifier with ``classes_``.
            ValueError: If the number of weights that a callable returns is not
                the number of labels that it received.

        Example:
            >>> from sklearn.ensemble import RandomForestClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> def sampling_fn(dataset, extractor, *, random_state):
            ...     sizes = {"approach": 4, "background": 4}
            ...     sampler = dataset.sampler(random_state=random_state)
            ...     drawn, _ = sampler.sample_by_categories(
            ...         sizes, extractor, background="background"
            ...     )
            ...     return drawn
            >>> train, test = annotated_dataset_two_cages().split(0.5, random_state=0)
            >>> extractor = keypoint_kernel_extractor()
            >>> model, config = train.fit(
            ...     RandomForestClassifier(n_estimators=10),
            ...     extractor,
            ...     sampling_fn,
            ...     random_state=0,
            ... )
            >>> predicted = test.predict(model, extractor, category_config=config)
            >>> predicted.y_proba.shape
            (16, 2)

        Note:
            This method needs ``scikit-learn``, which is part of the extra
            ``classifiers`` of vassi. Install it with
            ``pip install "vassi[classifiers]"``. The method copies ``model`` with
            ``scikit-learn``, even if it comes from another package.
        """
        ...

class PredictedDataset(Dataset):
    """A dataset, a collection of :term:`groups <Group>` of individuals observed
    together, with predictions.

    :meth:`~vassi.containers.dataset.Dataset.with_predictions` and
    :meth:`~vassi.containers.dataset.Dataset.predict` return this class.
    :attr:`~vassi.containers.dataset.PredictedDataset.y_proba` has the probability of
    each category at each :term:`timestamp <Timestamp>`.
    :meth:`~vassi.containers.dataset.PredictedDataset.discretize` assigns one category
    to each timestamp. Its result has the predicted labels as numbers in
    :attr:`~vassi.containers.dataset.PredictedDataset.y_pred` and as a table of
    intervals in :attr:`~vassi.containers.dataset.PredictedDataset.predictions`. All
    of them contain the elements in the order that
    :class:`~vassi.containers.dataset.Dataset` describes.

    Before :meth:`~vassi.containers.dataset.PredictedDataset.discretize` is called,
    :attr:`~vassi.containers.dataset.PredictedDataset.y_pred` is ``None``. Reading
    :attr:`~vassi.containers.dataset.PredictedDataset.predictions` and calling
    :meth:`~vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions`
    then raise :exc:`ValueError`. Methods that replace the probabilities, such
    as :meth:`~vassi.containers.dataset.PredictedDataset.smooth` and
    :meth:`~vassi.containers.dataset.PredictedDataset.smooth_with`, remove the
    predicted labels. Call
    :meth:`~vassi.containers.dataset.PredictedDataset.discretize` on their result.

    The predictions of two dyads with the same actor can overlap in time.
    :meth:`~vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions`
    keeps one of them at each timestamp and sets the others to background.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import dataset_two_cages
        >>> dataset = dataset_two_cages()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((dataset.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> predicted = dataset.with_predictions(y_proba, category_config=config)
        >>> predicted.y_proba.shape
        (32, 2)
        >>> predicted.y_pred is None
        True
        >>> discretized = predicted.smooth(3, "mean").discretize()
        >>> discretized.y_pred.shape
        (32,)
    """

    @override
    def get(self, key: int | str) -> PredictedGroup: ...
    @override
    def __iter__(self) -> DatasetIterator[PredictedGroup]: ...
    # Annotations for several targets need a dataset without predictions.
    @override
    def with_annotations(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedPredictedDataset:
        """Add annotations to a dataset with predictions.

        The probabilities and the predicted labels stay the same.

        Args:
            observations: Interval table with the annotations. It has the
                columns and boundaries that
                :meth:`~vassi.containers.dataset.Dataset.with_annotations` describes
                for one table.
            category_config: Categories of the column ``category``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. They can differ from
                the categories of the predictions.
            gaps: Label of the timestamps outside all intervals. With the
                default ``"background"``, they get the background category. With
                ``"unlabeled"``, they do not have a category, and scores and
                draws by category leave them out. Use it if their behavior is
                not known, for example because only a part of the time was
                annotated. The time in which no behavior occurred then needs
                intervals of the background category.

        Returns:
            A new :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` with
            the predictions of this dataset.

        Raises:
            ValueError: If ``observations``, ``category_config`` or ``gaps``
                does not pass one of the checks that
                :meth:`~vassi.containers.dataset.Dataset.with_annotations` lists.
            ValueError: If ``observations`` and ``category_config`` are mappings
                for several :term:`targets <Target>`, sets of exclusive
                categories with one background each. Annotate a dataset without
                predictions for them, and add the predictions afterwards.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     predicted_dataset_two_cages,
            ... )
            >>> source = annotated_dataset_two_cages()
            >>> scored = predicted_dataset_two_cages().with_annotations(
            ...     source.annotations, category_config=source.category_config
            ... )
            >>> scored.num_samples_by_category()
            {'approach': 16, 'background': 16}
        """
        ...

    @property
    def y_pred(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]] | None:
        """Predicted category code of each timestamp, or ``None``.

        :meth:`~vassi.containers.dataset.PredictedDataset.discretize` assigns the
        codes. Before it is called, the value is ``None``. The 1-D array of
        element type :class:`np.uint8 <numpy.uint8>` has one entry per row of
        :attr:`~vassi.containers.dataset.PredictedDataset.y_proba`. A code is the
        position of a category in the categories of
        :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.
        """
        ...

    @property
    def y_proba(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Predicted probability of each category at each timestamp.

        The shape is ``(num_samples, n_categories)``. The rows are in the order
        of the elements, and within an element in the order of the timestamps.
        :meth:`~vassi.containers.dataset.Dataset.element_ranges` returns the rows of
        each element. The columns are in the order of the categories in
        :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.
        """
        ...

    @property
    def prediction_category_config(self) -> CategoryConfig:
        """Categories and background of the predictions.

        The columns of :attr:`~vassi.containers.dataset.PredictedDataset.y_proba`, the
        scores and the confusion matrices are in the order of these categories.
        The configuration can differ from the one of the annotations,
        :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`. A
        configuration that a :class:`~vassi.containers.sampling.Sampler` returned
        contains only the categories named in the ``category_sizes`` of the draw.
        """
        ...

    @property
    def predictions(self) -> QuantizedIntervalTable:
        """Predicted labels as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`. Intervals end at
        the border of an element. Background intervals have rows too. Together,
        the rows cover every timestamp of every element once.

        The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the column
        ``category``, the identity columns ``group``, ``actor`` and, for dyads,
        ``recipient``, and the columns ``mean_probability`` and
        ``max_probability``. The last two are the mean and the maximum of the
        probability of this category within the interval.

        Before :meth:`~vassi.containers.dataset.PredictedDataset.discretize` is
        called, reading this attribute raises :exc:`ValueError`.
        """
        ...

    def num_samples_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted timestamps of each category.

        The timestamps of all elements are counted together. Every timestamp has
        one predicted category in
        :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`. Without
        ``categories``, the counts add up to
        :attr:`~vassi.containers.dataset.Dataset.num_samples`.

        Args:
            categories: Names of the categories to count. A category without
                predicted timestamps gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the predictions.

        Returns:
            A dict from the name of a category to its number of timestamps. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.dataset.PredictedDataset.discretize` first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> predicted = predicted_dataset_two_cages().discretize()
            >>> predicted.num_samples_by_predicted_category()
            {'approach': 12, 'background': 20}
        """
        ...

    def num_intervals_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted intervals of each category.

        The count of a category is its number of rows in
        :attr:`~vassi.containers.dataset.PredictedDataset.predictions`. An
        :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`. Intervals end
        at the border of an element. Background intervals are counted.

        Args:
            categories: Names of the categories to count. A category without
                predicted intervals gets ``0``. Defaults to ``None``, which
                returns the categories that occur in the predictions.

        Returns:
            A dict from the name of a category to its number of intervals. The
            names are in the order of :func:`sorted`.

        Raises:
            ValueError: If :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.dataset.PredictedDataset.discretize` first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> predicted = predicted_dataset_two_cages().discretize()
            >>> predicted.num_intervals_by_predicted_category()
            {'approach': 8, 'background': 8}
        """
        ...

    def smooth(
        self,
        window_size: int,
        mode: Literal["min", "max", "mean", "median"]
        | tuple[Literal["quantile"], float],
    ) -> PredictedDataset:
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
            A new :class:`~vassi.containers.dataset.PredictedDataset` with the
            smoothed probabilities. It does not have predicted labels until you
            call :meth:`~vassi.containers.dataset.PredictedDataset.discretize` on it.

        Raises:
            ValueError: If ``window_size`` is negative, zero or even.
            ValueError: If ``mode`` is another string, or if ``q`` is outside
                ``[0, 1]``.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> predicted = predicted_dataset_two_cages()
            >>> smoothed = predicted.smooth(3, "mean")
            >>> smoothed.y_proba.shape
            (32, 2)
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
    ) -> PredictedDataset:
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
            A new :class:`~vassi.containers.dataset.PredictedDataset` with the
            smoothed probabilities. It does not have predicted labels until you
            call :meth:`~vassi.containers.dataset.PredictedDataset.discretize` on it.

        Raises:
            ValueError: If a function returns an array of another length, or one
                that contains ``NaN``.
            TypeError: If a function returns something other than a 1-D array of
                element type :class:`np.float64 <numpy.float64>` or
                :class:`np.float32 <numpy.float32>`.
            KeyError: If a name in the mapping is not in
                :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> predicted = predicted_dataset_two_cages()
            >>> smoothed = predicted.smooth_with(lambda column: column * 0.5)
            >>> smoothed.y_proba.shape
            (32, 2)
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, float] | None = None
    ) -> PredictedDataset:
        """Assign a category to each timestamp from the probabilities.

        Each timestamp gets the category with the highest probability in
        :attr:`~vassi.containers.dataset.PredictedDataset.y_proba`. If several
        categories have the same probability, the one that comes first in
        :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`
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
            A new :class:`~vassi.containers.dataset.PredictedDataset` with the same
            probabilities and with predicted labels in
            :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`.

        Raises:
            ValueError: If a name in ``thresholds`` is not in
                :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.
            ValueError: If a threshold is ``NaN`` or infinite.

        Example:
            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> predicted = predicted_dataset_two_cages()
            >>> discretized = predicted.discretize()
            >>> discretized.y_pred.shape
            (32,)
        """
        ...

    def clean_predictions(
        self,
        *,
        max_gap: int | Mapping[str, int] | None = None,
        min_duration: int | Mapping[str, int] | None = None,
        priority: OverlapPriority | EllipsisType | None = Ellipsis,
    ) -> PredictedDataset:
        """Fill short gaps and remove short intervals in the predicted labels.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        of one element with the same category in
        :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`. The method changes
        the category of some intervals. The probabilities stay the same. The
        three steps always run in this order:

        1. Fill: a background interval between two intervals of the same
           foreground category gets this category if it is at most ``max_gap``
           timestamps long. Background at the start and at the end of an element
           stays.
        2. Resolve: with a ``priority``, the overlapping predictions of each
           actor are resolved, as by
           :meth:`~vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions`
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
                :meth:`~vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions`.
                ``None`` keeps overlaps. In a dataset of dyads, it must be given
                together with ``max_gap``, because a filled gap can make the
                predictions of one actor toward two recipients overlap. Leave it
                out for a dataset of individuals. The default ``Ellipsis`` means
                that it was not given.

        Returns:
            A new :class:`~vassi.containers.dataset.PredictedDataset` with the changed
            labels.

        Raises:
            ValueError: If :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.dataset.PredictedDataset.discretize` first.
            ValueError: If ``max_gap`` or ``min_duration`` is negative.
            ValueError: If a mapping contains the background category, or a name
                that is not in
                :attr:`~vassi.containers.dataset.PredictedDataset.prediction_category_config`.
            ValueError: If ``max_gap`` is given without ``priority`` in a
                dataset of dyads.
            ValueError: If ``priority`` is an unknown name.
            TypeError: If ``priority`` is a rule and the elements are
                individuals.

        Example:
            The last eight timestamps belong to one dyad. The gap of two
            timestamps is filled, the gap of three stays, and the single
            timestamp of approach before it is removed.

            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> predicted = predicted_dataset_two_cages().discretize()
            >>> predicted.y_pred[-8:].tolist()
            [1, 0, 0, 0, 1, 0, 0, 1]
            >>> cleaned = predicted.clean_predictions(
            ...     max_gap=2, min_duration=2, priority="duration"
            ... )
            >>> cleaned.y_pred[-8:].tolist()
            [0, 0, 0, 0, 1, 1, 1, 1]
        """
        ...

    def resolve_overlapping_predictions(
        self,
        priority: OverlapPriority,
        *,
        max_bout_gap: int | None = None,
        drop_partial: bool = False,
    ) -> PredictedDataset:
        """Keep one prediction per actor where those of its dyads overlap.

        The elements must be dyads. Where the predicted foreground
        :term:`intervals <Interval>` of two dyads with the same actor overlap,
        the interval with the higher priority keeps the common timestamps, and
        the other one becomes background there. Only dyads of the same group are
        compared. Dyads that share only the recipient are not. With the
        individuals ``a0``, ``a1`` and ``a2``, the predictions of ``(a0, a1)``
        and ``(a0, a2)`` are compared, and those of ``(a1, a0)`` and
        ``(a2, a0)`` can still overlap. The probabilities stay the same.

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
        :meth:`~vassi.containers.dataset.PredictedDataset.clean_predictions` fills
        gaps.

        A function for ``priority`` is called with six positional arguments:

        - ``table``, a :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with
          one row per interval or bout and the columns ``mean_probability`` and
          ``max_probability``
        - ``y_proba``, the probabilities of this dataset, of shape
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
            A new :class:`~vassi.containers.dataset.PredictedDataset` in which the
            foreground intervals of an actor do not overlap.

        Raises:
            TypeError: If the elements are individuals.
            ValueError: If :attr:`~vassi.containers.dataset.PredictedDataset.y_pred`
                is ``None``. Call
                :meth:`~vassi.containers.dataset.PredictedDataset.discretize` first.
            ValueError: If ``priority`` is an unknown name.
            TypeError: If the function does not return a 1-D array of numbers.
            ValueError: If the function returns another number of values than
                ``table`` has rows. The message contains both numbers.
            ValueError: If the function returns ``NaN``.
            ValueError: If ``max_bout_gap`` is negative.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.containers import predicted_dataset_two_cages
            >>> def longest_wins(table, *_):
            ...     return (table.stop - table.start + 1).astype(np.float64)
            >>> predicted = predicted_dataset_two_cages().discretize()
            >>> resolved = predicted.resolve_overlapping_predictions(
            ...     longest_wins, max_bout_gap=1
            ... )
            >>> resolved.num_samples
            32
        """
        ...

class AnnotatedPredictedDataset(AnnotatedDataset):
    """A dataset, a collection of :term:`groups <Group>` of individuals observed
    together, with annotations and predictions.

    :meth:`~vassi.containers.dataset.Dataset.with_predictions` and
    :meth:`~vassi.containers.dataset.Dataset.predict` return this class for an
    :class:`~vassi.containers.dataset.AnnotatedDataset`, and
    :meth:`~vassi.containers.dataset.Dataset.with_annotations` returns it for a
    :class:`~vassi.containers.dataset.PredictedDataset`. It is a subclass of
    :class:`~vassi.containers.dataset.AnnotatedDataset`. It also has the attributes
    and methods of :class:`~vassi.containers.dataset.PredictedDataset`, but it is not
    an instance of that class.

    Three methods compute F1 scores that compare the predicted labels with the
    annotations.
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_timestamps`
    counts timestamps,
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations`
    counts annotated intervals, and
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions`
    counts predicted intervals.
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_timestamps`,
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_annotations`
    and
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_predictions`
    return the confusion matrices. Before
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize` is called,
    all of these methods raise :exc:`ValueError`, and so does reading
    :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.predictions`.

    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.k_fold_predict`
    replaces the predictions with those of a cross-validation.

    The predictions of two dyads with the same actor can overlap in time.
    :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.resolve_overlapping_predictions`
    keeps one of them at each timestamp and sets the others to background.

    Example:
        >>> import numpy as np
        >>> from vassi.containers import CategoryConfig
        >>> from vassi.doc_fixtures.containers import annotated_dataset_two_cages
        >>> annotated = annotated_dataset_two_cages()
        >>> config = CategoryConfig(["background", "approach"], background="background")
        >>> generator = np.random.default_rng(0)
        >>> y_proba = generator.random((annotated.num_samples, 2))
        >>> y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        >>> annotated_predicted = annotated.with_predictions(
        ...     y_proba, category_config=config
        ... )
        >>> result = annotated_predicted.discretize()
        >>> result.f1_score_timestamps().shape
        (2,)
        >>> [round(score, 4) for score in result.f1_score_timestamps().tolist()]
        [0.6111, 0.5]
    """

    @override
    def get(self, key: int | str) -> AnnotatedPredictedGroup: ...
    @override
    def __iter__(self) -> DatasetIterator[AnnotatedPredictedGroup]: ...
    # Annotations for several targets need a dataset without predictions.
    @override
    def with_annotations(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        observations: IntervalTable | QuantizedIntervalTable,
        *,
        category_config: CategoryConfig | tuple[CategoricalDType, str],
        gaps: Literal["background", "unlabeled"] = "background",
    ) -> AnnotatedPredictedDataset:
        """Replace the annotations of a dataset with predictions.

        Works like
        :meth:`PredictedDataset.with_annotations <vassi.containers.dataset.PredictedDataset.with_annotations>`.
        The new annotations replace those that this dataset has.

        Args:
            observations: Interval table with the annotations. It has the
                columns and boundaries that
                :meth:`~vassi.containers.dataset.Dataset.with_annotations` describes
                for one table.
            category_config: Categories of the column ``category``, as a
                :class:`~vassi.containers.CategoryConfig` or as a pair
                ``(CategoricalDType, background_name)``. They can differ from
                the categories of the predictions.
            gaps: Label of the timestamps outside all intervals. With the
                default ``"background"``, they get the background category. With
                ``"unlabeled"``, they do not have a category, and scores and
                draws by category leave them out. Use it if their behavior is
                not known, for example because only a part of the time was
                annotated. The time in which no behavior occurred then needs
                intervals of the background category.

        Returns:
            A new :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` with
            the new annotations and the predictions of this dataset.

        Raises:
            ValueError: If ``observations``, ``category_config`` or ``gaps``
                does not pass one of the checks that
                :meth:`~vassi.containers.dataset.Dataset.with_annotations` lists.
            ValueError: If ``observations`` and ``category_config`` are mappings
                for several :term:`targets <Target>`, sets of exclusive
                categories with one background each. Annotate a dataset without
                predictions for them, and add the predictions afterwards.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_dataset_two_cages,
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> source = annotated_dataset_two_cages()
            >>> scored = annotated_predicted_dataset_two_cages().with_annotations(
            ...     source.annotations, category_config=source.category_config
            ... )
            >>> scored.num_samples_by_category()
            {'approach': 16, 'background': 16}
        """
        ...

    @property
    def y_pred(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]] | None:
        """Predicted category code of each timestamp, or ``None``.

        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize` assigns
        the codes. Before it is called, the value is ``None``. The 1-D array of
        element type :class:`np.uint8 <numpy.uint8>` has one entry per row of
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_proba`. A code is
        the position of a category in the categories of
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
        """
        ...

    @property
    def y_proba(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Predicted probability of each category at each timestamp.

        The shape is ``(num_samples, n_categories)``. The rows are in the order
        of the elements, and within an element in the order of the timestamps.
        :meth:`~vassi.containers.dataset.Dataset.element_ranges` returns the rows of
        each element. The columns are in the order of the categories in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
        """
        ...

    @property
    def prediction_category_config(self) -> CategoryConfig:
        """Categories and background of the predictions.

        The columns of
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_proba`, the
        scores and the confusion matrices are in the order of these categories.
        The configuration can differ from the one of the annotations,
        :attr:`~vassi.containers.dataset.AnnotatedDataset.category_config`. A
        configuration that a :class:`~vassi.containers.sampling.Sampler` returned
        contains only the categories named in the ``category_sizes`` of the draw.
        """
        ...

    @property
    def predictions(self) -> QuantizedIntervalTable:
        """Predicted labels as a table with one row per interval.

        An :term:`interval <Interval>` is an uninterrupted stretch of timestamps
        with the same category in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred`. Intervals
        end at the border of an element. Background intervals have rows too.
        Together, the rows cover every timestamp of every element once.

        The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` has the column
        ``category``, the identity columns ``group``, ``actor`` and, for dyads,
        ``recipient``, and the columns ``mean_probability`` and
        ``max_probability``. The last two are the mean and the maximum of the
        probability of this category within the interval.

        Before :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
        is called, reading this attribute raises :exc:`ValueError`.
        """
        ...

    def num_samples_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted timestamps of each category.

        Works like
        :meth:`PredictedDataset.num_samples_by_predicted_category <vassi.containers.dataset.PredictedDataset.num_samples_by_predicted_category>`.
        :meth:`~vassi.containers.dataset.AnnotatedDataset.num_samples_by_category`
        counts the annotated labels.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> result.num_samples_by_predicted_category()
            {'approach': 12, 'background': 20}
            >>> result.num_samples_by_category()
            {'approach': 16, 'background': 16}
        """
        ...

    def num_intervals_by_predicted_category(
        self, *, categories: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Count the predicted intervals of each category.

        Works like
        :meth:`PredictedDataset.num_intervals_by_predicted_category <vassi.containers.dataset.PredictedDataset.num_intervals_by_predicted_category>`.
        :meth:`~vassi.containers.dataset.AnnotatedDataset.num_intervals_by_category`
        counts the annotated intervals.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> result.num_intervals_by_predicted_category()
            {'approach': 8, 'background': 8}
            >>> result.num_intervals_by_category()
            {'approach': 8, 'background': 8}
        """
        ...

    def smooth(
        self,
        window_size: int,
        mode: Literal["min", "max", "mean", "median"]
        | tuple[Literal["quantile"], float],
    ) -> AnnotatedPredictedDataset:
        """Smooth the probabilities with a sliding window.

        Works like
        :meth:`PredictedDataset.smooth <vassi.containers.dataset.PredictedDataset.smooth>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> annotated_predicted = annotated_predicted_dataset_two_cages()
            >>> smoothed = annotated_predicted.smooth(3, "mean")
            >>> smoothed.y_proba.shape
            (32, 2)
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
    ) -> AnnotatedPredictedDataset:
        """Smooth the probabilities of each category with a given function.

        Works like
        :meth:`PredictedDataset.smooth_with <vassi.containers.dataset.PredictedDataset.smooth_with>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> annotated_predicted = annotated_predicted_dataset_two_cages()
            >>> smoothed = annotated_predicted.smooth_with(lambda column: column * 0.5)
            >>> smoothed.y_proba.shape
            (32, 2)
        """
        ...

    def discretize(
        self, thresholds: Mapping[str, float] | None = None
    ) -> AnnotatedPredictedDataset:
        """Assign a category to each timestamp from the probabilities.

        Works like
        :meth:`PredictedDataset.discretize <vassi.containers.dataset.PredictedDataset.discretize>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> annotated_predicted = annotated_predicted_dataset_two_cages()
            >>> discretized = annotated_predicted.discretize()
            >>> discretized.y_pred.shape
            (32,)
        """
        ...

    def clean_predictions(
        self,
        *,
        max_gap: int | Mapping[str, int] | None = None,
        min_duration: int | Mapping[str, int] | None = None,
        priority: OverlapPriority | EllipsisType | None = Ellipsis,
    ) -> AnnotatedPredictedDataset:
        """Fill short gaps and remove short intervals in the predicted labels.

        Works like
        :meth:`PredictedDataset.clean_predictions <vassi.containers.dataset.PredictedDataset.clean_predictions>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> result.y_pred[-8:].tolist()
            [1, 0, 0, 0, 1, 0, 0, 1]
            >>> cleaned = result.clean_predictions(
            ...     max_gap=2, min_duration=2, priority="duration"
            ... )
            >>> cleaned.y_pred[-8:].tolist()
            [0, 0, 0, 0, 1, 1, 1, 1]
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
        :attr:`~vassi.containers.dataset.AnnotatedDataset.y` is compared with the
        predicted label in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred`. A long
        interval has more weight than a short one, because it contains more
        timestamps.
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations`
        and
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions`
        count every interval once.

        The timestamps of all elements are counted together. An annotated
        category that is not in the configuration of the predictions counts as
        the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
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
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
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
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`
        is assigned. The scores are computed from the confusion matrix of the
        annotated and the assigned categories, which
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_annotations`
        returns.

        If the correct category was predicted at 20 timestamps of an interval
        and another one at 80, the other category is assigned. The score of the
        annotated category is then the same as if the interval had been missed
        completely. The score does not depend on whether a category was
        predicted in one piece or in several pieces within an interval. Wrong
        predictions that are too short to change an assignment do not lower it.
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions`
        counts them.

        The intervals of all elements are counted together. An annotated
        category that is not in the configuration of the predictions counts as
        the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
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
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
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
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations`
        for the predicted intervals. Each of them, including those of the
        background, is assigned the category that was annotated at the largest
        number of its timestamps. In case of a tie, the category that comes
        first in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`,
        the configuration of the annotations, is assigned. A predicted interval
        that contains only unlabeled timestamps is not counted. The scores are
        computed from the confusion matrix of the predicted and the assigned
        categories, which
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_predictions`
        returns.

        Short wrong predictions lower this score, even if they are too short to
        change
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations`.

        The intervals of all elements are counted together. An annotated
        category that is not in the configuration of the predictions counts as
        the background of the predictions.

        Args:
            categories: Names of the categories to evaluate. The scores are in the
                order of the names, which is arbitrary for a set. Defaults to
                ``None``, which returns one score for each category of
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`,
                including the background, in the order of this configuration.
                The configuration of the annotations can have another order.
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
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
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.
            ValueError: If a name in ``categories`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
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
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_timestamps`
        computes the scores from these numbers.

        A row also shows which categories were predicted in place of the
        annotated one. The F1 score of a category uses only the total number of
        these timestamps.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the row of its background.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
                Timestamps annotated with one of them are not counted. The shape
                of the matrix stays the same. Defaults to ``None``, which counts
                all labeled timestamps.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> result.confusion_timestamps().tolist()
            [[11, 5], [9, 7]]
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
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations`
        describes how the category is assigned, and computes the scores from
        this matrix.

        A row shows how the intervals of one category were predicted. Numbers in
        the column of another behavior are intervals in which the two behaviors
        were confused. Numbers in the background column are intervals that the
        prediction missed. The F1 score of the annotated category is the same in
        both cases.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the row of its background.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
                Intervals annotated with one of them are not counted. The shape
                of the matrix stays the same. Defaults to ``None``, which counts
                all annotated intervals.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> result.confusion_annotations().tolist()
            [[8, 0], [6, 2]]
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
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_annotations`.
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions`
        describes how the category is assigned, and computes the scores from
        this matrix.

        A row shows what was annotated during the intervals predicted as one
        category. Numbers in the column of another behavior are intervals in
        which the wrong behavior was predicted. Numbers in the background column
        are predictions at times without annotated behavior.

        Rows and columns are in the order of the categories in
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`.
        An annotated category that is not in this configuration is counted in
        the column of its background.
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.predictions_with_true_category`
        shows the name of this category.

        Args:
            ignore: Names of annotated categories to leave out, from
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.
                Each predicted interval is then assigned a category from the
                remaining annotated timestamps. An interval without such
                timestamps is not counted. The shape of the matrix stays the
                same. Defaults to ``None``, which uses all annotated categories.

        Returns:
            A square :class:`np.uint64 <numpy.uint64>` array of shape
            ``(n_categories, n_categories)``.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.
            ValueError: If a name in ``ignore`` is not in
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> result.confusion_predictions().tolist()
            [[5, 3], [4, 4]]
        """
        ...

    def annotations_with_predicted_category(self) -> QuantizedIntervalTable:
        """Return the annotated intervals with the predicted category of each.

        The table has the rows and columns of
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.annotations` in the
        same order, and the additional column ``predicted_category``. This is
        the category that
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations`
        assigns to the interval. Its codes refer to
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.prediction_category_config`,
        and ``table.dtype_for("predicted_category").decode_array(codes)`` gives
        the names.

        The assignment is computed on the first call. Later calls on this
        dataset use the stored result.

        Returns:
            A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
            per annotated interval.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> table = result.annotations_with_predicted_category()
            >>> labels = table.dtype_for("predicted_category").categories
            >>> [labels[code] for code in table.column("predicted_category")][:3]
            ['background', 'approach', 'background']
        """
        ...

    def predictions_with_true_category(self) -> QuantizedIntervalTable:
        """Return the predicted intervals with the annotated category of each.

        The table has the rows and columns of
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.predictions` in the
        same order, and the additional column ``true_category``. This is the
        category that
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions`
        assigns to the interval. An interval that contains only unlabeled
        timestamps does not have a row.

        All annotated categories are used for the assignment. A score or a
        confusion matrix that is computed with ``ignore`` can assign another
        category to the same interval.

        The codes of the column refer to
        :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.category_config`,
        the configuration of the annotations. A category that is not in the
        configuration of the predictions appears here with its name, and
        :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.confusion_predictions`
        counts it as background.

        The assignment is computed on the first call. Later calls on this
        dataset use the stored result.

        Returns:
            A :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
            per predicted interval that contains a labeled timestamp.

        Raises:
            ValueError: If
                :attr:`~vassi.containers.dataset.AnnotatedPredictedDataset.y_pred` is
                ``None``. Call
                :meth:`~vassi.containers.dataset.AnnotatedPredictedDataset.discretize`
                first.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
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
    ) -> AnnotatedPredictedDataset:
        """Keep one prediction per actor where those of its dyads overlap.

        Works like
        :meth:`PredictedDataset.resolve_overlapping_predictions <vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions>`.
        The annotations are kept.

        Example:
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ... )
            >>> result = annotated_predicted_dataset_two_cages().discretize()
            >>> resolved = result.resolve_overlapping_predictions("mean_probability")
            >>> resolved.num_samples
            32
        """
        ...

    @override
    def k_fold_predict(
        self,
        k: int,
        model: Classifier,
        extractor: _ExtractorT,
        sampling_fn: SamplingFn[AnnotatedDataset, _ExtractorT, CategoryConfig],
        *,
        categories: list[str] | None = None,
        group_by: grouping_scope.Actor
        | grouping_scope.Recipient
        | grouping_scope.Dyad
        | grouping_scope.Group
        | None = None,
        balance_sample_weights: bool | WeightingFn[CategoryConfig] = True,
        random_state: int | np.random.Generator | None = None,
    ) -> AnnotatedPredictedDataset:
        """Predict each actor with a model that was trained on other actors.

        Works like
        :meth:`AnnotatedDataset.k_fold_predict <vassi.containers.dataset.AnnotatedDataset.k_fold_predict>`.
        The new predictions replace those that this dataset has.

        Example:
            >>> from sklearn.dummy import DummyClassifier
            >>> from vassi.doc_fixtures.containers import (
            ...     annotated_predicted_dataset_two_cages,
            ...     keypoint_kernel_extractor,
            ... )
            >>> def sampling_fn(train, extractor, *, random_state):
            ...     sizes = {"approach": 4, "background": 4}
            ...     drawn, _ = train.sampler(random_state=random_state).sample_by_categories(
            ...         sizes, extractor, background="background"
            ...     )
            ...     return drawn
            >>> result = annotated_predicted_dataset_two_cages().k_fold_predict(
            ...     2,
            ...     DummyClassifier(strategy="uniform"),
            ...     keypoint_kernel_extractor(),
            ...     sampling_fn,
            ...     random_state=0,
            ... )
            >>> result.y_proba.shape
            (32, 2)
        """
        ...
