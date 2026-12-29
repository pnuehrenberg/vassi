"""Views of a store with a timestamp column: :class:`TimestampedView`, the sorted
:class:`SortedTimestampedView`, and :class:`Instance` for a single row.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Self, override

import numpy as np
from numpy.typing import NDArray

from ...columnar_store.store import DataStore
from ...columnar_store.view import CollectionView, Row
from .. import Schema, TimestampTransform

if TYPE_CHECKING:
    from ..trajectory import TrajectoryView

class Instance(Row):
    """One row of a timestamped view.

    An :class:`~vassi.trajectory.view.Instance` is a :class:`~vassi.columnar_store.view.Row`
    of a view with a timestamp column. All methods of
    :class:`~vassi.columnar_store.view.Row` (:meth:`~vassi.columnar_store.view.Row.get`,
    :meth:`~vassi.columnar_store.view.Row.keys`,
    :meth:`~vassi.columnar_store.view.Row.to_dict`) and its property
    :attr:`~vassi.columnar_store.view.Row.schema` are available unchanged.

    :meth:`TimestampedView.instance <vassi.trajectory.view.TimestampedView.instance>`
    returns an instance, and iterating over any timestamped view yields one per
    row. Instances have a copy of the values and can be used after the view and
    the store are deleted. The timestamp column has the stored value, without the
    timestamp transform of the view. ``print(instance)`` shows
    ``Row(keys=[...])``.

    Example:
        >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
        >>> per_subject = single_subject_timestamped_view()
        >>> instance = per_subject.instance(0)
        >>> instance.get("timestamp")
        0.0
        >>> instance.get("subject_id")
        0
    """

    ...

class TimestampedView:
    """View of a table with a timestamp column.

    A :class:`~vassi.trajectory.view.TimestampedView` combines a
    :class:`~vassi.columnar_store.view.CollectionView` with a trajectory
    :term:`Schema`, the description of its columns. The
    :attr:`~vassi.trajectory.view.TimestampedView.timestamp_key` of the schema names
    the timestamp column. A view can have an active timestamp transform, a
    :class:`~vassi.trajectory.TimestampTransform` that shifts and rescales the
    timestamps when they are read.
    :meth:`~vassi.trajectory.view.TimestampedView.timestamps` returns the timestamps
    after this transform, and
    :meth:`~vassi.trajectory.view.TimestampedView.raw_timestamps` returns the stored
    ones. Rows and columns are selected as in a
    :class:`~vassi.columnar_store.view.CollectionView`, with
    :meth:`~vassi.trajectory.view.TimestampedView.slice`,
    :meth:`~vassi.trajectory.view.TimestampedView.select_indices`,
    :meth:`~vassi.trajectory.view.TimestampedView.select_mask`,
    :meth:`~vassi.trajectory.view.TimestampedView.select_ranges`,
    :meth:`~vassi.trajectory.view.TimestampedView.select_columns`,
    :meth:`~vassi.trajectory.view.TimestampedView.partition_by` and
    :meth:`~vassi.trajectory.view.TimestampedView.partition_by_sorted`.
    :meth:`~vassi.trajectory.view.TimestampedView.concatenate` and
    :meth:`~vassi.trajectory.view.TimestampedView.to_store` create a new store from
    the rows.

    The rows can be in any order. The subclass
    :class:`~vassi.trajectory.view.SortedTimestampedView` has the methods that need
    sorted timestamps, and :meth:`~vassi.trajectory.view.TimestampedView.sort` returns
    it. The usual steps to a trajectory are to load a :term:`DataStore`, the
    table with all rows, and to wrap it as a
    :class:`~vassi.trajectory.view.TimestampedView`. Partition this view by
    individual, for example by ``["sequence", "subject_id"]``. Then sort each
    part and call
    :meth:`SortedTimestampedView.as_trajectory <vassi.trajectory.view.SortedTimestampedView.as_trajectory>`
    on it.

    A :class:`~vassi.trajectory.view.TimestampedView` is not a subclass of
    :class:`~vassi.columnar_store.view.CollectionView`.
    :meth:`~vassi.trajectory.view.TimestampedView.as_collection` returns the
    :class:`~vassi.columnar_store.view.CollectionView` for operations that are only
    available there.

    ``len(view)`` returns the number of rows. Iterating yields an
    :class:`~vassi.trajectory.view.Instance` for each row in view order.
    ``print(view)`` shows ``TimestampedView(len=..., keys=[...])``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema()
        ...     .column("subject_id", int, None)
        ...     .column("sequence", int, None)
        ...     .column("timestamp", float, None)
        ...     .with_timestamp_key("timestamp")
        ... )
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("subject_id", np.repeat(np.arange(2, dtype=np.int64), 3))
        ...     .with_column("sequence", np.zeros(6, dtype=np.int64))
        ...     .with_column("timestamp", np.tile(np.arange(3, dtype=np.float64), 2))
        ... )
        >>> view = TimestampedView(store.as_view(), schema)
        >>> view.timestamp_key
        'timestamp'
        >>> sorted_view = view.partition_by_sorted(["sequence", "subject_id"])[0][1].sort()
        >>> sorted_view.timestamps()[:3].tolist()
        [0.0, 1.0, 2.0]
    """
    def __init__(self, view: CollectionView, schema: Schema) -> None:
        """Wrap a view with a schema that names its timestamp column.

        Args:
            view: View of the rows.
            schema: Trajectory :class:`~vassi.trajectory.Schema` with the same columns as ``view``
                and a :attr:`~vassi.trajectory.Schema.timestamp_key`.

        Raises:
            ValueError: If the :attr:`~vassi.trajectory.Schema.timestamp_key` of
                ``schema`` is not set, or if the columns of ``schema`` differ
                from those of ``view``.
            KeyError: If the timestamp column of ``view`` was not filled with
                data.
        """
        ...
    @property
    def schema(self) -> Schema:
        """Trajectory :term:`Schema` of the view, with its columns, key columns and
        timestep.
        """
        ...
    @property
    def timestamp_key(self) -> str:
        """Name of the timestamp column."""
        ...
    @property
    def timestamp_transform(self) -> TimestampTransform | None:
        """Active timestamp transform of the view, or ``None``."""
        ...
    def keys(self) -> list[str]:
        """Return the column names of the view.

        Returns:
            Column names in alphabetical order.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view.keys()
            ['keypoints', 'sequence', 'subject_id', 'timestamp']
            >>> view.select_columns(["keypoints"]).keys()
            ['keypoints', 'timestamp']
        """
        ...
    def __len__(self) -> int: ...
    def column(
        self,
        key: str,
    ) -> NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]:
        """Return one column's values as a read-only numpy array.

        If the view is a single contiguous range of the rows of its store, the
        array shares memory with the store. Otherwise the rows are copied to a
        new array. The array is read-only (``writeable=False``) in both cases,
        and writing to it raises an error.

        For the timestamp column, the values are the stored ones, without the
        active timestamp transform.
        :meth:`~vassi.trajectory.view.TimestampedView.timestamps` returns them after
        the transform.

        Args:
            key: Column name.

        Returns:
            A read-only numpy array of shape ``(len(view), *trailing_shape)``
            with the dtype of the column.

        Raises:
            KeyError: If ``key`` is not present in this view.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view.column("subject_id")[:5].tolist()
            [0, 0, 0, 0, 0]
        """
        ...
    def timestamps(self) -> NDArray[np.float64]:
        """Return the timestamps after the active timestamp transform.

        Without a transform, the result is that of
        :meth:`~vassi.trajectory.view.TimestampedView.raw_timestamps`. With a
        transform, the values are computed into a new array.

        Returns:
            A read-only 1-D :class:`np.float64 <numpy.float64>` array of length ``len(view)``.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> from vassi.trajectory import TimestampTransform
            >>> view = multi_subject_timestamped_view()
            >>> np.array_equal(view.timestamps(), view.raw_timestamps())
            True
            >>> shifted = view.map_timestamps(TimestampTransform(0.0, 2.0))
            >>> shifted.timestamps()[:3].tolist()
            [0.0, 2.0, 4.0]
        """
        ...
    def raw_timestamps(self) -> NDArray[np.float64]:
        """Return the stored timestamps, without the active timestamp transform.

        If the view is a single contiguous range of the rows of its store, the
        array shares memory with the store. Otherwise the rows are copied to a
        new array.

        Returns:
            A read-only 1-D :class:`np.float64 <numpy.float64>` array of length ``len(view)``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> from vassi.trajectory import TimestampTransform
            >>> view = multi_subject_timestamped_view()
            >>> shifted = view.map_timestamps(TimestampTransform(0.0, 2.0))
            >>> shifted.timestamps()[:3].tolist()
            [0.0, 2.0, 4.0]
            >>> shifted.raw_timestamps()[:3].tolist()
            [0.0, 1.0, 2.0]
        """
        ...
    def as_collection(self) -> CollectionView:
        """Return the :class:`~vassi.columnar_store.view.CollectionView` that this view
        wraps.

        Use it for operations that a :class:`~vassi.trajectory.view.TimestampedView`
        does not have. The result has the same rows, but not the active
        timestamp transform.

        Returns:
            The :class:`~vassi.columnar_store.view.CollectionView` with the raw
            timestamps.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> collection = per_subject.as_collection()
            >>> collection.row(0).get("timestamp")
            0.0
            >>> len(collection)
            8
        """
        ...
    def is_sorted(self) -> bool:
        """Check whether the raw timestamps are in ascending order.

        A timestamp transform with a positive scale does not change this order.

        Returns:
            ``True`` if every timestamp is equal to or greater than the one
            before it, ``False`` otherwise. A NaN next to another timestamp is
            not in order.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view.is_sorted()
            False
            >>> _, per_subject = view.partition_by_sorted(["sequence", "subject_id"])[0]
            >>> per_subject.is_sorted()
            True
        """
        ...
    def sort(self) -> SortedTimestampedView:
        """Return the rows in timestamp order as a :class:`~vassi.trajectory.view.SortedTimestampedView`.

        If the raw timestamps are already in ascending order, the result uses
        the same data without a copy. Otherwise the rows are copied in timestamp
        order to a new :term:`DataStore`, a table of columns. Rows with equal
        timestamps keep their order. Rows whose timestamp is NaN come last. The
        active timestamp transform is kept.

        Returns:
            A :class:`~vassi.trajectory.view.SortedTimestampedView` of the same rows
            in timestamp order. For a trajectory, call
            :meth:`~vassi.trajectory.view.SortedTimestampedView.as_trajectory` on the
            result to get a :class:`~vassi.trajectory.trajectory.TrajectoryView`
            again.

        Raises:
            ValueError: If the :attr:`~vassi.trajectory.TimestampTransform.scale` of the
                active timestamp transform is not positive and finite.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> per_subject
            TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> per_subject.sort()
            SortedTimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    def slice(self, start: int, stop: int) -> Self:
        """Select the rows ``[start, stop)`` by position.

        The positions are those in the
        :term:`logical row space <Logical row space>` of this view, which
        numbers its rows from 0. No column data is copied.

        Args:
            start: Position of the first row.
            stop: Position after the last row.

        Returns:
            A new :class:`~vassi.trajectory.view.TimestampedView` with
            ``stop - start`` rows. For a
            :class:`~vassi.trajectory.view.SortedTimestampedView` or a trajectory, the
            result has the same type as this view.

        Raises:
            ValueError: If ``start`` or ``stop`` is outside ``[0, len(view)]``,
                or if ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view
            TimestampedView(len=24, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> view.slice(0, 8)
            TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    def select_indices(self, indices: NDArray[np.int64]) -> TimestampedView:
        """Select rows by a list of positions.

        The positions are those in the
        :term:`logical row space <Logical row space>` of this view, which
        numbers its rows from 0. The rows follow the order of ``indices``, and
        an index that occurs twice gives the row twice. The timestamps may then
        be out of order. The result is a
        :class:`~vassi.trajectory.view.TimestampedView`, even for a sorted view or a
        trajectory.

        Args:
            indices: One-dimensional numpy array of row indices, each in
                ``[0, len(view))``. An :class:`np.uint64 <numpy.uint64>` (or
                :class:`np.uintp <numpy.uintp>`) array is the fastest. The
                values of an :class:`np.int64 <numpy.int64>` array have to be
                checked for negative ones first.

        Returns:
            A new :class:`~vassi.trajectory.view.TimestampedView` with one row per entry in ``indices``.

        Raises:
            ValueError: If an index is negative or out of bounds.
            TypeError: If ``indices`` is not a one-dimensional numpy array of
                element type :class:`np.int64 <numpy.int64>`,
                :class:`np.uint64 <numpy.uint64>`, or
                :class:`np.uintp <numpy.uintp>`.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view
            TimestampedView(len=24, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> view.select_indices(np.array([10, 5, 10, 0]))
            TimestampedView(len=4, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    def select_mask(self, mask: NDArray[np.bool_]) -> TimestampedView:
        """Select the rows where ``mask`` is ``True``.

        The rows keep their order. If the selected rows are next to each other in
        the store, their columns can still be read without a copy. The result is
        a :class:`~vassi.trajectory.view.TimestampedView`, even for a sorted view or a
        trajectory.

        Args:
            mask: Boolean numpy array of length ``len(view)``.

        Returns:
            A new :class:`~vassi.trajectory.view.TimestampedView` of the rows where
            ``mask`` is ``True``.

        Raises:
            ValueError: If the length of ``mask`` is not ``len(view)``.
            TypeError: If ``mask`` is not a 1-D numpy array of booleans, for
                example a list.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> mask = np.zeros(len(view), dtype=np.bool_)
            >>> mask[:10] = True
            >>> len(view.select_mask(mask))
            10
        """
        ...
    def select_ranges(self, ranges: list[tuple[int, int]]) -> TimestampedView:
        """Select several ranges of rows by position.

        Each range is a :term:`half-open interval <Half-open interval>`
        ``[start, stop)``, with ``start`` included and ``stop`` excluded. The
        positions are those in the :term:`logical row space <Logical row space>`
        of this view, which numbers its rows from 0. The rows follow the order of
        the ranges. If ranges overlap, the rows that they share appear once per
        range. The result is a :class:`~vassi.trajectory.view.TimestampedView`, even
        for a sorted view or a trajectory.

        Args:
            ranges: List of ``(start, stop)`` tuples with
                ``0 <= start <= stop <= len(view)``.

        Returns:
            A new :class:`~vassi.trajectory.view.TimestampedView` with the rows of every range.

        Raises:
            ValueError: If any range exceeds ``len(view)``, starts below 0, or
                has ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> len(view.select_ranges([(0, 5), (10, 15)]))
            10
        """
        ...
    def select_columns(self, keys: list[str]) -> Self:
        """Keep only the named columns and the timestamp column.

        The timestamp column is kept even if ``keys`` does not name it.

        Args:
            keys: Names of the columns to keep. Each must be declared in the
                :attr:`~vassi.trajectory.view.TimestampedView.schema` of this view.

        Returns:
            A new view of the same type, with the same rows and only these
            columns.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view
            TimestampedView(len=24, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> view.select_columns(["keypoints"])
            TimestampedView(len=24, keys=["keypoints", "timestamp"])
        """
        ...
    def partition_by(
        self, keys: list[str]
    ) -> list[tuple[list[int | str], TimestampedView]]:
        """Partition the view by the values of ``keys``.

        Rows with the same values in ``keys`` form one group and do not have to
        be next to each other. The rows keep their order within a group. Each
        group is a :class:`~vassi.trajectory.view.TimestampedView`, even for a sorted
        view. Call :meth:`~vassi.trajectory.view.TimestampedView.sort` on a group to
        continue with sorted rows.

        If the rows are already grouped by ``keys``, use
        :meth:`~vassi.trajectory.view.TimestampedView.partition_by_sorted`. It needs a
        single pass, and the parts of a sorted view stay sorted.

        Args:
            keys: Names of the columns to group by. Each must be discrete
                (:class:`~vassi.columnar_store.dtype.IntDType` or
                :class:`~vassi.columnar_store.dtype.CategoricalDType`) and scalar.

        Returns:
            A list of ``(group_key, sub_view)`` pairs, sorted by the values of
            the first name in ``keys``, then by those of the second, and so on.
            Categorical columns are sorted in the order of their categories.
            ``group_key`` is a list with one entry per name in ``keys``: Python
            :class:`int` for :class:`~vassi.columnar_store.dtype.IntDType` columns and
            the label (:class:`str`) for
            :class:`~vassi.columnar_store.dtype.CategoricalDType` columns. An empty
            view gives an empty list.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.
            DTypeError: If a column in ``keys`` is not discrete or has a
                trailing shape.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view
            TimestampedView(len=24, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> groups = view.partition_by(["subject_id"])
            >>> groups[0][1]
            TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> groups[1][1]
            TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    def partition_by_sorted(
        self, keys: list[str]
    ) -> Sequence[tuple[Sequence[int | str], Self]]:
        """Partition a view whose rows are already grouped by ``keys``.

        Rows with the same values in ``keys`` must be next to each other. The
        view is split in a single pass, at each row where a value changes. The
        parts have the type of this view, and those of a
        :class:`~vassi.trajectory.view.SortedTimestampedView` are sorted too.

        Args:
            keys: Names of the columns to group by. Each must be discrete
                (:class:`~vassi.columnar_store.dtype.IntDType` or
                :class:`~vassi.columnar_store.dtype.CategoricalDType`) and scalar.

        Returns:
            A list of ``(group_key, sub_view)`` pairs in the order the groups
            appear in this view. ``group_key`` is a list with one entry per name
            in ``keys``: Python :class:`int` for
            :class:`~vassi.columnar_store.dtype.IntDType` columns and the label
            (:class:`str`) for :class:`~vassi.columnar_store.dtype.CategoricalDType`
            columns. An empty view gives an empty list.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.
            DTypeError: If a column in ``keys`` is not discrete or has a
                trailing shape.
            ValueError: If the rows of a group are not next to each other. Use
                :meth:`~vassi.trajectory.view.TimestampedView.partition_by` for such
                rows.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> view
            TimestampedView(len=24, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> groups = view.partition_by_sorted(["sequence", "subject_id"])
            >>> groups[0][1]
            TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> groups[1][1]
            TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    @staticmethod
    def concatenate(views: list[TimestampedView]) -> DataStore:
        """Join the rows of several views in a new :term:`DataStore`, a table of
        columns.

        All views must have the same columns, with the same names, dtypes and
        trailing shapes. The rows follow the order of the views. Their
        timestamps are the raw ones, without the active transforms.

        The key columns and timesteps of the views and the
        :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` of their stores
        may differ. The result has the metadata that
        :meth:`~vassi.trajectory.view.TimestampedView.to_store` writes for the first
        view, but it declares a timestep only if all views declare the same one.
        For views with different timesteps, declare the one of the joined rows
        with :meth:`~vassi.trajectory.Schema.with_timestep`. For operations with
        timestamps, wrap the result in a new
        :class:`~vassi.trajectory.view.TimestampedView`.

        Args:
            views: List of views to concatenate. Must be non-empty, and
                every view must have the columns of the first one.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the rows of all
            views.

        Raises:
            ValueError: If ``views`` is empty.
            ValueError: If the columns of two views differ.
            KeyError: If the views have different stores and a declared column
                was not filled with data in one of them.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> groups = view.partition_by_sorted(["sequence", "subject_id"])
            >>> joined = type(view).concatenate(
            ...     [groups[0][1].sort(), groups[1][1].sort()]
            ... )
            >>> len(joined) == len(groups[0][1]) + len(groups[1][1])
            True
        """
        ...
    def instance(self, index: int) -> Instance:
        """Return the row at ``index`` as an :class:`~vassi.trajectory.view.Instance`.

        The index is the position in the
        :term:`logical row space <Logical row space>` of this view, which
        numbers its rows from 0. The instance has a copy of the values and can be
        used after the view is deleted. Its timestamp column has the stored
        value, without the active timestamp transform.

        Args:
            index: Row index in ``[0, len(view))``.

        Returns:
            An :class:`~vassi.trajectory.view.Instance` with the value of every column
            in that row.

        Raises:
            ValueError: If ``index`` is negative or greater than or equal to
                ``len(view)``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> per_subject.instance(0).get("timestamp")
            0.0
        """
        ...
    def __iter__(self) -> Iterator[Instance]: ...
    def map_timestamps(self, transform: TimestampTransform) -> Self:
        """Apply a timestamp transform.

        The transform is applied after any transform that the view already has.
        It is computed when the timestamps are read, and column data is not
        copied. :meth:`~vassi.trajectory.view.TimestampedView.timestamps` then returns
        the transformed timestamps, and
        :meth:`~vassi.trajectory.view.TimestampedView.raw_timestamps` still returns
        the stored ones.

        An unsorted view accepts any
        :attr:`~vassi.trajectory.TimestampTransform.scale`.
        :meth:`~vassi.trajectory.view.TimestampedView.sort` requires that the combined
        scale is positive and finite.

        Args:
            transform: The :class:`~vassi.trajectory.TimestampTransform` to apply.

        Returns:
            A new view of the same type, with the same rows and the combined
            transform.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> from vassi.trajectory import TimestampTransform
            >>> view = multi_subject_timestamped_view()
            >>> shifted = view.map_timestamps(TimestampTransform(0.0, 2.0))
            >>> shifted.timestamps()[:3].tolist()
            [0.0, 2.0, 4.0]
        """
        ...
    def to_store(self) -> DataStore:
        """Return the rows of the view as a new :term:`DataStore`, a table of
        columns.

        If the view is a single contiguous range of the rows of its store, the
        result shares memory with that store. Otherwise the rows are copied. The
        timestamps are the raw ones, without the active transform.

        The :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` of the result
        declares the key columns and the timestep of the
        :attr:`~vassi.trajectory.view.TimestampedView.schema` of this view, and
        :meth:`Schema.from_store <vassi.trajectory.Schema.from_store>` reads them
        back. Other entries of the original store are kept.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with only the rows of
            this view.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> len(per_subject.sort().to_store())
            8
        """
        ...
    @override
    def __repr__(self) -> str: ...

class SortedTimestampedView(TimestampedView):
    """Timestamped view with its rows in ascending order of the timestamps.

    :meth:`TimestampedView.sort <vassi.trajectory.view.TimestampedView.sort>` returns
    this view. It adds three methods to
    :class:`~vassi.trajectory.view.TimestampedView` that need sorted rows.
    :meth:`~vassi.trajectory.view.SortedTimestampedView.time_range` finds the
    positions of the rows in a time window, and
    :meth:`~vassi.trajectory.view.SortedTimestampedView.slice_window` selects these
    rows. :meth:`~vassi.trajectory.view.SortedTimestampedView.as_trajectory` returns a
    :class:`~vassi.trajectory.trajectory.TrajectoryView`, which can interpolate,
    sample and quantize.

    :meth:`~vassi.trajectory.view.SortedTimestampedView.slice`,
    :meth:`~vassi.trajectory.view.SortedTimestampedView.select_columns`,
    :meth:`~vassi.trajectory.view.SortedTimestampedView.partition_by_sorted`,
    :meth:`~vassi.trajectory.view.SortedTimestampedView.slice_window` and
    :meth:`~vassi.trajectory.view.SortedTimestampedView.map_timestamps` keep the order
    of the rows and return sorted views.
    :meth:`~vassi.trajectory.view.SortedTimestampedView.select_indices`,
    :meth:`~vassi.trajectory.view.TimestampedView.select_mask`,
    :meth:`~vassi.trajectory.view.TimestampedView.select_ranges` and
    :meth:`~vassi.trajectory.view.TimestampedView.partition_by` return a
    :class:`~vassi.trajectory.view.TimestampedView`. Methods that are the same as in
    :class:`~vassi.trajectory.view.TimestampedView` are documented there.

    ``print(view)`` shows ``SortedTimestampedView(len=..., keys=[...])``.

    Example:
        >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
        >>> per_subject = single_subject_timestamped_view()
        >>> sorted_view = per_subject.sort()
        >>> type(sorted_view).__name__
        'SortedTimestampedView'
        >>> sorted_view.time_range(0.0, 7.0)
        (0, 8)
        >>> len(sorted_view.slice_window(0.0, 7.0))
        8
    """
    def time_range(self, start: float, stop: float) -> tuple[int, int]:
        """Find the positions of the rows in a time window, with both ends
        included.

        The timestamps ``timestamps()[start_idx:stop_idx]`` are those in
        ``[start, stop]``. The returned positions are a
        :term:`half-open interval <Half-open interval>`, with ``start_idx``
        included and ``stop_idx`` excluded. They are equal if the window does
        not contain a timestamp. The search uses the order of the rows and does
        not read all of them.

        The comparison is exact, and computed timestamps can deviate in the last
        digit. A row at 0.30000000000000004 is outside of a window that ends at
        0.3. To include it, choose an end between two rows, such as 0.35.

        Args:
            start: Lower bound of the window (inclusive), after the active
                timestamp transform.
            stop: Upper bound of the window (inclusive), after the active
                timestamp transform.

        Returns:
            A pair ``(start_idx, stop_idx)`` where ``start_idx`` is the first
            row at or after ``start`` and ``stop_idx`` is the first row after
            ``stop``.

        Raises:
            ValueError: If ``start`` is below the first timestamp, ``stop``
                is above the last timestamp, or the view is empty.
            ValueError: If ``start > stop``, or if either is NaN.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> per_subject.sort().time_range(0.0, 7.0)
            (0, 8)
        """
        ...
    def slice_window(self, start: float, stop: float) -> Self:
        """Select the rows in a time window, with both ends included.

        The rows are those that
        :meth:`~vassi.trajectory.view.SortedTimestampedView.time_range` finds. The
        result is empty if the window does not contain a timestamp.

        Args:
            start: Lower bound of the window (inclusive), after the active
                timestamp transform.
            stop: Upper bound of the window (inclusive), after the active
                timestamp transform.

        Returns:
            A :class:`~vassi.trajectory.view.SortedTimestampedView` of the rows whose
            timestamps are in ``[start, stop]``.

        Raises:
            ValueError: If ``start`` is below the first timestamp, ``stop``
                is above the last timestamp, or the view is empty.
            ValueError: If ``start > stop``, or if either is NaN.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> sorted_view = per_subject.sort()
            >>> sorted_view
            SortedTimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> sorted_view.slice_window(0.0, 4.0)
            SortedTimestampedView(len=5, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    def as_trajectory(
        self,
        timestep: int | float | None = None,
    ) -> TrajectoryView:
        """Return the rows as a :class:`~vassi.trajectory.trajectory.TrajectoryView`.

        The timestamps of the trajectory can have gaps. Call
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate` on it to get a
        :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` with evenly
        spaced timestamps, or
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.quantize` to get a
        :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` with consecutive
        whole-number timestamps. The rows should belong to one
        :term:`individual <Individual>`, a single tracked animal. Resampling
        raises :exc:`ValueError` if the identity column contains several.

        Args:
            timestep: Spacing of the timestamps that
                :meth:`~vassi.trajectory.view.TimestampedView.timestamps` returns, in
                their unit, for example 0.04 for seconds at 25 rows per second.
                The schema of the result declares it or, if the view has a
                timestamp transform, the corresponding spacing of the stored
                timestamps.
                ``None`` takes the timestep that the schema declares, or else
                the one inferred by the rules of
                :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep`.

        Returns:
            A :class:`~vassi.trajectory.trajectory.TrajectoryView` of the same data.

        Raises:
            ValueError: If ``timestep``, or its value on the raw timestamps, is not
                positive and finite.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> sorted_view = per_subject.sort()
            >>> sorted_view
            SortedTimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> sorted_view.as_trajectory()
            TrajectoryView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])

        Warning:
            Without an identity key in the schema, the rows of several
            individuals are read as one trajectory without an error.
        """
        ...
    @override
    def slice(self, start: int, stop: int) -> Self:
        """Select the rows ``[start, stop)`` by position.

        Overrides
        :meth:`TimestampedView.slice <vassi.trajectory.view.TimestampedView.slice>` to
        return a sorted view. The positions are those in the
        :term:`logical row space <Logical row space>` of this view, which
        numbers its rows from 0. No column data is copied.

        Args:
            start: Position of the first row.
            stop: Position after the last row.

        Returns:
            A :class:`~vassi.trajectory.view.SortedTimestampedView` with
            ``stop - start`` rows.

        Raises:
            ValueError: If ``start`` or ``stop`` is outside ``[0, len(view)]``,
                or if ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> sorted_view = per_subject.sort()
            >>> sorted_view
            SortedTimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> sorted_view.slice(0, 5)
            SortedTimestampedView(len=5, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    @override
    def select_indices(self, indices: NDArray[np.int64]) -> TimestampedView:
        """Select rows by a list of positions.

        The rows follow the order of ``indices``, and an index that occurs twice
        gives the row twice. The timestamps may then be out of order, and the
        result is a :class:`~vassi.trajectory.view.TimestampedView`. Call
        :meth:`~vassi.trajectory.view.TimestampedView.sort` on it to get a
        :class:`~vassi.trajectory.view.SortedTimestampedView` again.

        Args:
            indices: One-dimensional numpy array of row indices, each in
                ``[0, len(view))``. An :class:`np.uint64 <numpy.uint64>` (or
                :class:`np.uintp <numpy.uintp>`) array is the fastest. The
                values of an :class:`np.int64 <numpy.int64>` array have to be
                checked for negative ones first.

        Returns:
            A new :class:`~vassi.trajectory.view.TimestampedView` with one row per entry in ``indices``.

        Raises:
            ValueError: If an index is negative or out of bounds.
            TypeError: If ``indices`` is not a one-dimensional numpy array of
                element type :class:`np.int64 <numpy.int64>`,
                :class:`np.uint64 <numpy.uint64>`, or
                :class:`np.uintp <numpy.uintp>`.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> sorted_view = per_subject.sort()
            >>> sorted_view
            SortedTimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> sorted_view.select_indices(np.array([5, 1, 7]))
            TimestampedView(len=3, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        """
        ...
    @override
    def select_columns(self, keys: list[str]) -> Self:
        """Keep only the named columns and the timestamp column.

        Overrides
        :meth:`TimestampedView.select_columns <vassi.trajectory.view.TimestampedView.select_columns>`
        to return a sorted view. The timestamp column is kept even if ``keys``
        does not name it.

        Args:
            keys: Names of the columns to keep. Each must be declared in the
                :attr:`~vassi.trajectory.view.TimestampedView.schema` of this view.

        Returns:
            A :class:`~vassi.trajectory.view.SortedTimestampedView` with the same rows
            and only these columns.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> sorted_view = per_subject.sort()
            >>> sorted_view
            SortedTimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
            >>> sorted_view.select_columns(["keypoints"])
            SortedTimestampedView(len=8, keys=["keypoints", "timestamp"])
        """
        ...
    @override
    def partition_by_sorted(
        self, keys: list[str]
    ) -> Sequence[tuple[Sequence[int | str], Self]]:
        """Partition a view whose rows are already grouped by ``keys``.

        Overrides
        :meth:`TimestampedView.partition_by_sorted <vassi.trajectory.view.TimestampedView.partition_by_sorted>`
        to return sorted views. Rows with the same values in ``keys`` must be
        next to each other. The view is split in a single pass, at each row
        where a value changes.

        Args:
            keys: Names of the columns to group by. Each must be discrete
                (:class:`~vassi.columnar_store.dtype.IntDType` or
                :class:`~vassi.columnar_store.dtype.CategoricalDType`) and scalar.

        Returns:
            A list of ``(group_key, sub_view)`` pairs in the order the groups
            appear in this view. ``group_key`` is a list with one entry per name
            in ``keys``: Python :class:`int` for
            :class:`~vassi.columnar_store.dtype.IntDType` columns and the label
            (:class:`str`) for :class:`~vassi.columnar_store.dtype.CategoricalDType`
            columns. ``sub_view`` is a
            :class:`~vassi.trajectory.view.SortedTimestampedView`. An empty view gives
            an empty list.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.
            DTypeError: If a column in ``keys`` is not discrete or has a
                trailing shape.
            ValueError: If the rows of a group are not next to each other. Use
                :meth:`~vassi.trajectory.view.TimestampedView.partition_by` for such
                rows.

        Example:
            >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
            >>> view = multi_subject_timestamped_view()
            >>> _, per_subject = view.partition_by_sorted(["sequence", "subject_id"])[0]
            >>> per_subject.sort().partition_by_sorted(["subject_id"])[0][0]
            [0]
        """
        ...
    @override
    def map_timestamps(self, transform: TimestampTransform) -> Self:
        """Apply a timestamp transform.

        Overrides
        :meth:`TimestampedView.map_timestamps <vassi.trajectory.view.TimestampedView.map_timestamps>`
        to return a sorted view. The transform is applied after any transform
        that the view already has. It is computed when the timestamps are read,
        and column data is not copied.

        Args:
            transform: The :class:`~vassi.trajectory.TimestampTransform` to apply. The
                :attr:`~vassi.trajectory.TimestampTransform.scale` must be positive
                and finite after it is combined with an existing transform.

        Returns:
            A :class:`~vassi.trajectory.view.SortedTimestampedView` with the same rows
            and the combined transform.

        Raises:
            ValueError: If the combined scale is not positive and finite.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> from vassi.trajectory import TimestampTransform
            >>> per_subject = single_subject_timestamped_view()
            >>> sorted_view = per_subject.sort()
            >>> shifted = sorted_view.map_timestamps(TimestampTransform(0.0, 0.5))
            >>> shifted.timestamps()[:3].tolist()
            [0.0, 0.5, 1.0]
        """
        ...
    @override
    def __repr__(self) -> str: ...
