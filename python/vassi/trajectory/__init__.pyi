"""Time-series views over a :term:`DataStore` with interpolation and indexing by :term:`Timestamp`.

This package adds a time axis and a division into individuals to the tables of
:doc:`/api/columnar_store/index`. The schema of a
:class:`~vassi.columnar_store.store.DataStore` can then name a timestamp column, an
identity column and a group column, and can declare a :term:`Timestep`, the
spacing between consecutive timestamps. All four are optional. A timestep can
only be declared together with a timestamp column, and a
:class:`~vassi.trajectory.trajectory.TrajectoryView` needs a timestamp column too. The
group and the identity column serve to partition the rows into one
:term:`trajectory <Trajectory>` per individual, its time series.

The package contains:

- :class:`~vassi.trajectory.Schema` is the :term:`schema <Schema>` of a trajectory,
  the description of its columns. It extends :class:`vassi.columnar_store.Schema` with
  :attr:`~vassi.trajectory.Schema.timestamp_key`,
  :attr:`~vassi.trajectory.Schema.identity_key`, :attr:`~vassi.trajectory.Schema.group_key`
  and :attr:`~vassi.trajectory.Schema.timestep`. Build one with
  ``Schema().column(...).with_timestamp_key(...)``, or read it from a file with
  :meth:`Schema.from_file <vassi.trajectory.Schema.from_file>` or from a store with
  :meth:`Schema.from_store <vassi.trajectory.Schema.from_store>`. The two classes have
  the same name, but :class:`vassi.columnar_store.Schema` describes only the columns.
- :class:`~vassi.trajectory.TimestampTransform` is a linear change of timestamps,
  ``new_t = (old_t - offset) * scale``. It can turn raw timestamps into whole
  numbers that start at 0, for example, without a copy of the column data.
  :meth:`~vassi.trajectory.TimestampTransform.grid` builds the transform for this
  case, :meth:`~vassi.trajectory.TimestampTransform.identity` builds one that leaves
  timestamps unchanged, and :meth:`~vassi.trajectory.TimestampTransform.then` chains
  two transforms.
- The modules :mod:`~vassi.trajectory.view` and :mod:`~vassi.trajectory.trajectory` contain
  the views, which build on each other. A
  :class:`~vassi.trajectory.view.TimestampedView` is a
  :class:`~vassi.columnar_store.view.CollectionView` with a timestamp column. Its
  method :meth:`~vassi.trajectory.view.TimestampedView.sort` returns a
  :class:`~vassi.trajectory.view.SortedTimestampedView`. A
  :class:`~vassi.trajectory.trajectory.TrajectoryView` contains the sorted rows of one
  individual and adds interpolation and sampling.
  :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` and
  :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` are its variants for
  timestamps without gaps, the second one with a lookup by timestamp.

To start with data in numpy arrays, declare a :class:`~vassi.trajectory.Schema`.
:meth:`Schema.with_timestep <vassi.trajectory.Schema.with_timestep>` declares the
timestep in the unit of the timestamps, for example 0.04 for seconds at 25 rows
per second. Add the columns to a :class:`~vassi.columnar_store.store.DataStore` with
:meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>`, and
wrap its rows in a :class:`~vassi.trajectory.view.TimestampedView` (see :doc:`view`).
For a store from a file, ``Schema.from_store(store)`` returns the schema.

Then partition the view into one part per individual with
``partition_by_sorted([group_key, identity_key])``. If the rows of several
individuals alternate, as in a file that is sorted by time, use
:meth:`~vassi.trajectory.view.TimestampedView.partition_by` instead. Sort each part and
call :meth:`~vassi.trajectory.view.SortedTimestampedView.as_trajectory` on it.
:meth:`TrajectoryView.interpolate <vassi.trajectory.trajectory.TrajectoryView.interpolate>`
fills the gaps of the resulting trajectory. :doc:`trajectory` describes this and
the other methods of trajectories.
"""

from __future__ import annotations

from pathlib import Path
from typing import override

from .. import columnar_store
from ..columnar_store.dtype import DType, FloatDType, IntDType
from ..columnar_store.store import DataStore
from . import trajectory as trajectory
from . import view as view

class TimestampTransform:
    """Linear transform of timestamps, ``new_t = (old_t - offset) * scale``.

    A transform shifts timestamps by an offset and multiplies them by a scale.
    Most often it turns raw timestamps into whole numbers that start at 0, and
    :meth:`~vassi.trajectory.TimestampTransform.grid` builds the transform for this. A
    view applies its transform when timestamps are read, after any transform
    that it already has. The stored column is not copied.

    A sorted view requires a transform whose :attr:`~vassi.trajectory.TimestampTransform.scale`
    is positive and finite. An unsorted :class:`~vassi.trajectory.view.TimestampedView`
    accepts any scale.

    Build a transform with ``TimestampTransform(offset, scale)``, with
    :meth:`~vassi.trajectory.TimestampTransform.identity` or
    :meth:`~vassi.trajectory.TimestampTransform.grid`, or from two others with
    :meth:`~vassi.trajectory.TimestampTransform.then`. It cannot be changed afterwards
    and can be applied to any number of views. Two instances compare equal if
    both their :attr:`~vassi.trajectory.TimestampTransform.offset` and their
    :attr:`~vassi.trajectory.TimestampTransform.scale` are equal. ``print(transform)``
    shows ``TimestampTransform(offset=..., scale=...)``.

    Example:
        >>> from vassi.trajectory import TimestampTransform
        >>> grid = TimestampTransform.grid(start=10.0, timestep=2.0)
        >>> grid.apply(14.0)
        2.0
        >>> grid.apply_inverse(2.0)
        14.0
        >>> identity = TimestampTransform.identity()
        >>> identity.apply(7.0)
        7.0
    """
    def __init__(self, offset: float, scale: float) -> None:
        """Create the transform ``new_t = (old_t - offset) * scale``.

        Args:
            offset: Value subtracted from each timestamp before scaling.
            scale: Multiplier applied after the subtraction. A sorted view
                requires a positive, finite scale. A transform with a scale of 0
                cannot be inverted. Its method
                :meth:`~vassi.trajectory.TimestampTransform.apply_inverse` returns NaN
                or infinity, and :meth:`~vassi.trajectory.TimestampTransform.then`
                returns a transform with an offset of NaN or infinity.
        """
        ...
    @staticmethod
    def identity() -> TimestampTransform:
        """Build the identity transform, which leaves timestamps unchanged.

        It has ``offset = 0`` and ``scale = 1``. Use it where a method requires
        a transform but the timestamps should stay as they are, or as the first
        transform of a chain of :meth:`~vassi.trajectory.TimestampTransform.then`
        calls.

        Returns:
            A :class:`~vassi.trajectory.TimestampTransform` whose
            :meth:`~vassi.trajectory.TimestampTransform.apply` and
            :meth:`~vassi.trajectory.TimestampTransform.apply_inverse` return their
            input.

        Example:
            >>> from vassi.trajectory import TimestampTransform
            >>> identity = TimestampTransform.identity()
            >>> identity.apply(7.0)
            7.0
        """
        ...
    @staticmethod
    def grid(start: float, timestep: float) -> TimestampTransform:
        """Build the transform that maps evenly spaced timestamps to 0, 1, 2 and so
        on.

        The transform computes ``(t - start) / timestep`` and maps the
        timestamps ``[start, start + timestep, start + 2 * timestep, ...]`` to
        ``[0, 1, 2, ...]``. Its most common use is on the raw timestamps of a
        :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`, which can be
        quantized afterwards.

        Args:
            start: First timestamp, which is mapped to 0.
            timestep: Spacing between consecutive timestamps. Must be finite and
                not zero.

        Returns:
            A :class:`~vassi.trajectory.TimestampTransform` whose
            :attr:`~vassi.trajectory.TimestampTransform.offset` is ``start``. Its
            :attr:`~vassi.trajectory.TimestampTransform.scale` is ``1 / timestep``.

        Raises:
            ValueError: If ``timestep`` is zero or not finite.

        Example:
            >>> from vassi.trajectory import TimestampTransform
            >>> grid = TimestampTransform.grid(start=10.0, timestep=2.0)
            >>> grid.apply(10.0), grid.apply(12.0), grid.apply(14.0)
            (0.0, 1.0, 2.0)
        """
        ...
    @property
    def offset(self) -> float:
        """Value subtracted from each timestamp before scaling."""
        ...
    @property
    def scale(self) -> float:
        """Multiplier applied to each timestamp after the offset is subtracted."""
        ...
    def apply(self, t: float) -> float:
        """Apply the forward transform to a single timestamp.

        Computes ``(t - offset) * scale``.

        Args:
            t: Timestamp before the transform.

        Returns:
            The timestamp after the transform.

        Example:
            >>> from vassi.trajectory import TimestampTransform
            >>> grid = TimestampTransform.grid(start=10.0, timestep=2.0)
            >>> grid.apply(14.0)
            2.0
        """
        ...
    def apply_inverse(self, t: float) -> float:
        """Apply the inverse transform to a single timestamp.

        Computes ``t / scale + offset``, the inverse of :meth:`~vassi.trajectory.TimestampTransform.apply` up to float
        rounding.

        Args:
            t: Timestamp after the transform.

        Returns:
            The timestamp before the transform.

        Example:
            >>> from vassi.trajectory import TimestampTransform
            >>> grid = TimestampTransform.grid(start=10.0, timestep=2.0)
            >>> grid.apply_inverse(2.0)
            14.0
        """
        ...
    def then(self, other: TimestampTransform) -> TimestampTransform:
        """Chain two transforms, this one first.

        ``self.then(other).apply(t)`` equals ``other.apply(self.apply(t))`` up
        to float rounding. Use it, for example, to rescale timestamps after a
        shift.

        Args:
            other: Transform applied after this transform.

        Returns:
            A :class:`~vassi.trajectory.TimestampTransform` that applies both.

        Example:
            >>> from vassi.trajectory import TimestampTransform
            >>> double = TimestampTransform(0.0, 2.0)
            >>> combined = double.then(TimestampTransform(0.0, 3.0))
            >>> combined.apply(1.0)
            6.0
        """
        ...
    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...

class Schema(columnar_store.Schema):
    """Schema of a trajectory, with its columns, key columns and timestep.

    A :class:`~vassi.trajectory.Schema` extends :class:`vassi.columnar_store.Schema` with
    four fields. :attr:`~vassi.trajectory.Schema.timestamp_key` names the
    :class:`~vassi.columnar_store.dtype.FloatDType` column with the timestamps.
    :attr:`~vassi.trajectory.Schema.identity_key` and
    :attr:`~vassi.trajectory.Schema.group_key` name the discrete columns with the ids
    of the individuals and of the groups. :attr:`~vassi.trajectory.Schema.timestep` is
    the spacing of the stored timestamps. All four are optional, but a timestep
    can only be set after the timestamp key, and a
    :class:`~vassi.trajectory.trajectory.TrajectoryView` needs the timestamp key.

    :meth:`~vassi.trajectory.Schema.with_timestamp_key`,
    :meth:`~vassi.trajectory.Schema.with_identity_key`,
    :meth:`~vassi.trajectory.Schema.with_group_key` and
    :meth:`~vassi.trajectory.Schema.with_timestep` set these fields. A schema cannot
    be changed, and each of these methods returns a new one.
    :meth:`~vassi.trajectory.Schema.from_store` and
    :meth:`~vassi.trajectory.Schema.from_file` read all fields back from a
    :class:`~vassi.columnar_store.store.DataStore` or a file.
    :meth:`~vassi.trajectory.Schema.from_store_schema` takes only the columns from a
    :class:`vassi.columnar_store.Schema` and leaves the four fields ``None``.
    :meth:`~vassi.trajectory.Schema.validate_timestamps` checks a store for duplicate
    timestamps.

    Three methods of :class:`vassi.columnar_store.Schema` are overridden.
    :meth:`~vassi.trajectory.Schema.column` keeps the four fields,
    :meth:`~vassi.trajectory.Schema.select_keys` drops those whose column it removes,
    and :meth:`~vassi.trajectory.Schema.from_file` reads them from the
    :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` of the file. The
    methods :meth:`vassi.columnar_store.Schema.keys`,
    :meth:`vassi.columnar_store.Schema.dtype_for`,
    :meth:`vassi.columnar_store.Schema.shape_for`,
    :meth:`vassi.columnar_store.Schema.is_superset_of` and
    :meth:`vassi.columnar_store.Schema.buffer` are inherited unchanged.

    This class and :class:`vassi.columnar_store.Schema` have the same name but are
    different types. The description of an argument names the one that a method
    expects. Two instances compare equal if their columns and all four
    fields match. In a comparison with a :class:`vassi.columnar_store.Schema` only the
    columns count. ``print(schema)`` shows
    ``Schema(keys=[...], timestamp_key=..., identity_key=..., group_key=..., timestep=...)``,
    with ``None`` for every field that is not set.

    Example:
        >>> from vassi.columnar_store.dtype import FloatDType, IntDType
        >>> from vassi.trajectory import Schema
        >>> schema = (
        ...     Schema()
        ...     .column("timestamp", FloatDType(), None)
        ...     .column("subject_id", IntDType(), None)
        ...     .column("keypoints", FloatDType(), (7, 2))
        ...     .with_timestamp_key("timestamp")
        ...     .with_identity_key("subject_id")
        ... )
        >>> schema.timestamp_key
        'timestamp'
        >>> schema.identity_key
        'subject_id'
    """
    def __init__(self) -> None: ...
    @override
    def column(
        self,
        name: str,
        dtype: DType | type[float] | type[int] | type[FloatDType] | type[IntDType],
        shape: tuple[int, ...] | None,
    ) -> Schema:
        """Add a column to the schema and keep its key columns and timestep.

        Overrides :meth:`vassi.columnar_store.Schema.column`. The result is a
        trajectory :class:`~vassi.trajectory.Schema` with the same
        :attr:`~vassi.trajectory.Schema.timestamp_key`,
        :attr:`~vassi.trajectory.Schema.identity_key`,
        :attr:`~vassi.trajectory.Schema.group_key` and
        :attr:`~vassi.trajectory.Schema.timestep`.

        Args:
            name: Column name. Must be unique within this schema.
            dtype: Column element type. Accepts :class:`~vassi.columnar_store.dtype.DType` instances, the
                Python :class:`float` / :class:`int` builtins, or :class:`~vassi.columnar_store.dtype.DType` subclasses
                such as :class:`~vassi.columnar_store.dtype.IntDType` and :class:`~vassi.columnar_store.dtype.FloatDType`.
            shape: Trailing dimensions per row. ``None`` or ``()`` declares a
                scalar column, and ``(7, 2)`` declares a 7x2 array per row.

        Returns:
            A new trajectory :class:`~vassi.trajectory.Schema` with the column appended.

        Raises:
            ValueError: If a column with this name already exists.
            ValueError: If ``shape`` contains a negative number.
            TypeError: If ``dtype`` is not an element type, for example
                :class:`str`. A column of labels needs a
                :class:`~vassi.columnar_store.dtype.CategoricalDType`.

        Example:
            >>> from vassi.columnar_store.dtype import FloatDType, IntDType
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("timestamp", FloatDType(), None)
            ...     .column("mouse_id", IntDType(), None)
            ...     .column("keypoints", FloatDType(), (7, 2))
            ... )
            >>> schema.keys()
            ['keypoints', 'mouse_id', 'timestamp']
        """
        ...
    @override
    def select_keys(self, keys: list[str]) -> Schema:
        """Restrict the schema to a subset of columns.

        :attr:`~vassi.trajectory.Schema.timestamp_key`,
        :attr:`~vassi.trajectory.Schema.identity_key` and
        :attr:`~vassi.trajectory.Schema.group_key` are kept if their column is in
        ``keys`` and dropped otherwise. :attr:`~vassi.trajectory.Schema.timestep` is
        dropped together with :attr:`~vassi.trajectory.Schema.timestamp_key`.

        Args:
            keys: Column names to keep.

        Returns:
            A new trajectory :class:`~vassi.trajectory.Schema` with only the listed
            columns.

        Raises:
            KeyError: If any name in ``keys`` is not a column on this schema.

        Example:
            >>> from vassi.columnar_store.dtype import FloatDType, IntDType
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("timestamp", FloatDType(), None)
            ...     .column("mouse_id", IntDType(), None)
            ...     .with_timestamp_key("timestamp")
            ...     .with_timestep(1)
            ... )
            >>> trimmed = schema.select_keys(["mouse_id"])
            >>> trimmed.timestamp_key, trimmed.timestep
            (None, None)
        """
        ...
    @classmethod
    def from_store_schema(cls, store_schema: columnar_store.Schema) -> Schema:
        """Build a trajectory :class:`~vassi.trajectory.Schema` from a
        :class:`vassi.columnar_store.Schema`.

        The result has the columns of ``store_schema``. Its key columns and its
        timestep are not set. Add them with
        :meth:`~vassi.trajectory.Schema.with_timestamp_key`,
        :meth:`~vassi.trajectory.Schema.with_identity_key`,
        :meth:`~vassi.trajectory.Schema.with_group_key` and
        :meth:`~vassi.trajectory.Schema.with_timestep`.

        Use this method if the columns were declared with
        :class:`vassi.columnar_store.Schema`, for example by code that does not work
        with trajectories.

        Args:
            store_schema: The :class:`vassi.columnar_store.Schema` with the columns.

        Returns:
            A trajectory :class:`~vassi.trajectory.Schema` with the same columns,
            without key columns and timestep.

        Example:
            >>> from vassi.columnar_store import Schema as StoreSchema
            >>> from vassi.columnar_store.dtype import FloatDType
            >>> from vassi.trajectory import Schema
            >>> schema = Schema.from_store_schema(
            ...     StoreSchema().column("t", FloatDType(), None)
            ... ).with_timestamp_key("t")
            >>> schema.timestamp_key
            't'
        """
        ...
    @classmethod
    def from_store(cls, store: DataStore) -> Schema:
        """Read the trajectory :class:`~vassi.trajectory.Schema` of a
        :class:`~vassi.columnar_store.store.DataStore`.

        The columns come from the schema of the store.
        :attr:`~vassi.trajectory.Schema.timestamp_key`,
        :attr:`~vassi.trajectory.Schema.identity_key`,
        :attr:`~vassi.trajectory.Schema.group_key` and
        :attr:`~vassi.trajectory.Schema.timestep` come from its
        :attr:`~vassi.columnar_store.store.DataStore.extra_metadata`, whose other
        entries are ignored. Use this method after
        :meth:`DataStore.from_file <vassi.columnar_store.store.DataStore.from_file>`
        to get the full schema of the file.

        Args:
            store: A :class:`~vassi.columnar_store.store.DataStore` that was built with
                ``DataStore(trajectory_schema)``, or that
                :meth:`~vassi.trajectory.view.TimestampedView.to_store` returned. Any field
                without an entry in the metadata is ``None``.

        Returns:
            The trajectory :class:`~vassi.trajectory.Schema` of ``store``.

        Raises:
            KeyError: If the stored metadata names a column that the store does
                not have.
            ValueError: If the named timestamp column is not a scalar
                :class:`~vassi.columnar_store.dtype.FloatDType` column.
            ValueError: If the stored timestep is not a positive, finite number,
                or is stored without a timestamp column.
            DTypeError: If the named identity or group column is not discrete.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.dtype import IntDType
            >>> from vassi.columnar_store.store import DataStore
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("mouse_id", IntDType(), None)
            ...     .with_identity_key("mouse_id")
            ... )
            >>> store = DataStore(schema).with_column(
            ...     "mouse_id", np.zeros(5, dtype=np.int64)
            ... )
            >>> Schema.from_store(store).identity_key
            'mouse_id'
        """
        ...
    @override
    @staticmethod
    def from_file(path: Path | str) -> Schema:
        """Read a trajectory :class:`~vassi.trajectory.Schema` directly from an Arrow IPC file.

        The column data is not read. If only the schema is needed, use this
        method in place of
        :meth:`DataStore.from_file <vassi.columnar_store.store.DataStore.from_file>`
        followed by :meth:`Schema.from_store <vassi.trajectory.Schema.from_store>`.
        :attr:`~vassi.trajectory.Schema.timestamp_key`,
        :attr:`~vassi.trajectory.Schema.identity_key`,
        :attr:`~vassi.trajectory.Schema.group_key` and
        :attr:`~vassi.trajectory.Schema.timestep` come from the metadata of the file.
        Additional entries of the metadata are copied to the store by
        ``DataStore(schema)`` with the returned schema. Schemas that the builder
        methods derive from it do not keep them.

        Args:
            path: Path to an Arrow IPC file written by
                :meth:`DataStore.to_file <vassi.columnar_store.store.DataStore.to_file>`.

        Returns:
            The trajectory :class:`~vassi.trajectory.Schema` of the file.

        Raises:
            IOError: If the file cannot be read or is not a valid Arrow IPC
                file.
            KeyError: If the stored metadata names a column that the file does
                not have.
            ValueError: If the named timestamp column is not a scalar
                :class:`~vassi.columnar_store.dtype.FloatDType` column.
            ValueError: If the stored timestep is not a positive, finite number,
                or is stored without a timestamp column.
            DTypeError: If the named identity or group column is not discrete.
            ValueError: If the metadata of a column is missing or invalid,
                or declares another element type or shape than the file stores.
            ValueError: If the file contains a column of a type that a store
                does not write, for example strings.
            ValueError: If the file was written in another byte order.
            ValueError: If the file contains more than one record batch. Write
                all rows as one batch.
            ValueError: If a column of the file contains a null, including a
                null in an array of a shaped column.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> from vassi.columnar_store.dtype import FloatDType
            >>> from vassi.columnar_store.store import DataStore
            >>> from vassi.trajectory import Schema
            >>> schema = Schema().column("t", FloatDType(), None).with_timestamp_key("t")
            >>> store = DataStore(schema).with_column("t", np.arange(5, dtype=np.float64))
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "store.arrow"
            ...     store.to_file(path)
            ...     loaded = Schema.from_file(path)
            >>> loaded == schema
            True
        """
        ...
    def with_timestamp_key(self, key: str) -> Schema:
        """Set the timestamp column.

        The column must already exist in this schema, have the element type
        :class:`~vassi.columnar_store.dtype.FloatDType`, and be scalar (no trailing
        shape). Returns a new schema and leaves this one unchanged.

        :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>`
        accepts only :class:`np.float64 <numpy.float64>` values for this column.
        Convert whole numbers, such as row numbers or milliseconds, with
        ``timestamps.astype(float)``.

        Args:
            key: Name of the column to use as timestamps.

        Returns:
            A new trajectory :class:`~vassi.trajectory.Schema` with the timestamp key set.

        Raises:
            KeyError: If ``key`` is not a column on this schema.
            ValueError: If the column is not :class:`~vassi.columnar_store.dtype.FloatDType` or is not scalar.

        Example:
            >>> from vassi.columnar_store.dtype import FloatDType
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("timestamp", FloatDType(), None)
            ...     .with_timestamp_key("timestamp")
            ... )
            >>> schema.timestamp_key
            'timestamp'
        """
        ...
    def with_identity_key(self, key: str) -> Schema:
        """Set the identity column, which contains the ids of the individuals.

        The column must already exist in this schema and be discrete, either
        :class:`~vassi.columnar_store.dtype.IntDType` or a categorical column.
        Partitioning and resampling need it to be scalar (no trailing shape).

        Names such as ``"anna"`` go into a categorical column. It stores the codes that
        :meth:`CategoricalDType.encode_array <vassi.columnar_store.dtype.CategoricalDType.encode_array>` returns for them.

        Args:
            key: Name of the identity column.

        Returns:
            A new trajectory :class:`~vassi.trajectory.Schema` with the identity key set.

        Raises:
            KeyError: If ``key`` is not a column on this schema.
            DTypeError: If the column is not discrete (:class:`~vassi.columnar_store.dtype.IntDType` or
                categorical).

        Example:
            >>> from vassi.columnar_store.dtype import IntDType
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("mouse_id", IntDType(), None)
            ...     .with_identity_key("mouse_id")
            ... )
            >>> schema.identity_key
            'mouse_id'
        """
        ...
    def with_group_key(self, key: str) -> Schema:
        """Set the group column, which contains the ids of the groups.

        A group is a set of individuals observed together, for example in one
        cage or arena. The column must already exist in this schema and be
        discrete, either :class:`~vassi.columnar_store.dtype.IntDType` or a
        categorical column. Partitioning needs it to be scalar (no trailing
        shape).

        Names such as ``"cage_1"`` go into a categorical column. It stores the codes that
        :meth:`CategoricalDType.encode_array <vassi.columnar_store.dtype.CategoricalDType.encode_array>` returns for them.

        Args:
            key: Name of the group column.

        Returns:
            A new trajectory :class:`~vassi.trajectory.Schema` with the group key set.

        Raises:
            KeyError: If ``key`` is not a column on this schema.
            DTypeError: If the column is not discrete (:class:`~vassi.columnar_store.dtype.IntDType` or
                categorical).

        Example:
            >>> from vassi.columnar_store.dtype import IntDType
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("sequence", IntDType(), None)
            ...     .with_group_key("sequence")
            ... )
            >>> schema.group_key
            'sequence'
        """
        ...
    def with_timestep(self, ts: int | float) -> Schema:
        """Set the spacing of the stored timestamps.

        The timestep is the spacing of the values in the timestamp column and
        has their unit. For 25 rows per second, it is 0.04 for seconds, 40 for
        milliseconds and 1 for row numbers.

        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`,
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolated_length` and
        other methods of :class:`~vassi.trajectory.trajectory.TrajectoryView` use it
        if no other timestep is passed. The first two raise :exc:`ValueError` if
        the declared timestep leaves out a row, as 2 does for consecutive row
        numbers. To keep only every second row, declare 1 and pass 2 to
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`.

        On a view with a timestamp transform,
        :attr:`TrajectoryView.timestep <vassi.trajectory.trajectory.TrajectoryView.timestep>`
        is this value multiplied by the
        :attr:`~vassi.trajectory.TimestampTransform.scale` of the transform.
        :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`
        rescales a complete trajectory to a timestep of 1.
        :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.try_quantize`
        accepts the result if every row lies within 1e-4 of a timestep of its
        expected position.

        Set the timestamp column first.

        Args:
            ts: Positive, finite timestep, either :class:`int` or :class:`float`.
                A whole number is stored as an :class:`int`, ``1.0`` as ``1``.

        Returns:
            A new trajectory :class:`~vassi.trajectory.Schema` with the timestep set.

        Raises:
            ValueError: If ``ts`` is not positive and finite.
            ValueError: If :attr:`~vassi.trajectory.Schema.timestamp_key` has not been set on this schema.

        Example:
            >>> from vassi.columnar_store.dtype import FloatDType
            >>> from vassi.trajectory import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("timestamp", FloatDType(), None)
            ...     .with_timestamp_key("timestamp")
            ...     .with_timestep(1)
            ... )
            >>> schema.timestep
            1
        """
        ...
    def validate_timestamps(self, store: DataStore) -> None:
        """Check the timestamp column of a store for duplicate values.

        Use this method on the rows of a single individual. In a store with
        several individuals, the same timestamps usually occur once for each of
        them. Partition such a store with
        :meth:`~vassi.trajectory.view.TimestampedView.partition_by_sorted` and pass
        the ``to_store()`` of each sub-view.

        If :attr:`~vassi.trajectory.Schema.timestamp_key` is not set, the method
        returns without a check.

        Args:
            store: :class:`~vassi.columnar_store.store.DataStore` whose timestamp
                column is checked.

        Raises:
            KeyError: If the timestamp column of ``store`` was not filled with
                data.
            ValueError: If two rows of ``store`` have the same timestamp.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_timestamped_view
            >>> per_subject = single_subject_timestamped_view()
            >>> schema = per_subject.schema
            >>> schema.validate_timestamps(per_subject.to_store())
        """
        ...
    @property
    def timestamp_key(self) -> str | None:
        """Name of the timestamp column, or ``None`` if not set."""
        ...
    @property
    def identity_key(self) -> str | None:
        """Name of the identity column, or ``None`` if not set."""
        ...
    @property
    def group_key(self) -> str | None:
        """Name of the group column, or ``None`` if not set."""
        ...
    @property
    def timestep(self) -> int | float | None:
        """Spacing of the stored timestamps, or ``None`` if not set."""
        ...
    @property
    def extra_metadata(self) -> dict[str, str]:
        """Key columns and timestep as entries for the metadata of a
        :class:`~vassi.columnar_store.store.DataStore`.

        ``DataStore(schema)`` writes these entries into the
        :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` of the store.
        :meth:`Schema.from_store <vassi.trajectory.Schema.from_store>` and
        :meth:`Schema.from_file <vassi.trajectory.Schema.from_file>` read them back.
        The dictionary has an entry for each of
        :attr:`~vassi.trajectory.Schema.timestamp_key`,
        :attr:`~vassi.trajectory.Schema.identity_key` and
        :attr:`~vassi.trajectory.Schema.group_key` that is set. An integer timestep
        has the key ``timestep_int`` and a float timestep the key
        ``timestep_float``. Additional entries that
        :meth:`Schema.from_file <vassi.trajectory.Schema.from_file>` read are written
        to the store as well but are not listed here.
        """
        ...
    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...
