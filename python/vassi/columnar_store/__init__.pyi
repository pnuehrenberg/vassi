"""Immutable columnar storage for tabular and :term:`trajectory <Trajectory>` data.

The trajectories, interval tables and datasets of vassi store their data with
this package. A :term:`DataStore` is a container with one array per column. It is
immutable. Methods such as :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>` return a new store and do
not change the existing one. Columns are read as numpy arrays that share the
memory of the store. Each store has a :term:`Schema`, which declares its columns by
name, element type and trailing shape, the shape of the value in one row.

The package consists of these parts:

- :class:`~vassi.columnar_store.Schema` declares the columns of a store. Its subclass :class:`vassi.trajectory.Schema` adds
  the timestamp, identity, group and timestep metadata of a trajectory (see
  :doc:`/api/trajectory/index`).
- :doc:`store` contains :class:`~vassi.columnar_store.store.DataStore`, the container, and :class:`~vassi.columnar_store.store.ColumnBuffer`, which builds a
  column step by step. The value in one row can be an array of fixed shape, for
  example ``(K, 2)`` for the positions of ``K`` keypoints.
- :doc:`dtype` contains :class:`~vassi.columnar_store.dtype.DType` and its subclasses :class:`~vassi.columnar_store.dtype.FloatDType`, :class:`~vassi.columnar_store.dtype.IntDType` and
  :class:`~vassi.columnar_store.dtype.CategoricalDType`, the element types of a column.
- :doc:`view` contains :class:`~vassi.columnar_store.view.CollectionView`, which selects rows and splits a store by the
  values of its columns.

Start with :class:`~vassi.columnar_store.Schema` to declare columns. :class:`~vassi.columnar_store.store.DataStore` shows how to fill them with
data, and :meth:`DataStore.from_file <vassi.columnar_store.store.DataStore.from_file>` how to read a store from an Arrow IPC file, a
binary file format for tables. If the data of a column is produced step by
step, create a :class:`~vassi.columnar_store.store.ColumnBuffer` for it with :meth:`Schema.buffer <vassi.columnar_store.Schema.buffer>` or :meth:`DataStore.buffer <vassi.columnar_store.store.DataStore.buffer>`. For
trajectory data, declare the columns with :class:`vassi.trajectory.Schema`.
"""

from pathlib import Path
from typing import override

from . import dtype as dtype
from . import store as store
from . import view as view
from .dtype import DType, FloatDType, IntDType
from .dtype import DTypeLike as DTypeLike
from .store import ColumnBuffer

class DTypeError(ValueError):
    """Raised when a column's dtype or shape is unsuitable for an operation.

    This is a subclass of :exc:`ValueError`. ``except ValueError`` catches it together
    with other errors, and ``except DTypeError`` catches it alone.
    """

class Schema:
    """Column schema of a :term:`DataStore`, the immutable container for tabular data.

    A schema declares the columns of a store. Each column has a name, an
    element type and a trailing shape, the shape of the value in one row.
    :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>` accepts only data that agrees with this declaration
    and has as many rows as the other columns.

    Build a schema with :meth:`~vassi.columnar_store.Schema.column`, which returns a new schema with one more
    column. ``Schema()`` is empty. :meth:`~vassi.columnar_store.Schema.keys`, :meth:`~vassi.columnar_store.Schema.dtype_for` and :meth:`~vassi.columnar_store.Schema.shape_for` return the
    names, element types and shapes of the columns. :meth:`~vassi.columnar_store.Schema.is_superset_of` compares two
    schemas, and :meth:`~vassi.columnar_store.Schema.select_keys` keeps only some of the columns.

    :meth:`~vassi.columnar_store.Schema.buffer` creates a :class:`~vassi.columnar_store.store.ColumnBuffer` for one column with a given number of rows.
    Use it if the data of the column is produced step by step. :meth:`DataStore.buffer <vassi.columnar_store.store.DataStore.buffer>`
    takes the number of rows from an existing store.

    For :term:`trajectory <Trajectory>` data, the positions of individuals over time, use
    :class:`vassi.trajectory.Schema`. This subclass adds the names of the timestamp, identity
    and group columns and the timestep. It can also read them back from a file.

    Two schemas are equal if they declare the same columns with the same
    element types and trailing shapes. The :attr:`DataStore.extra_metadata <vassi.columnar_store.store.DataStore.extra_metadata>` of a store
    is not compared. A comparison with an object of another type gives
    ``False``. :meth:`DataStore.concatenate <vassi.columnar_store.store.DataStore.concatenate>` and :meth:`CollectionView.concatenate <vassi.columnar_store.view.CollectionView.concatenate>` need equal
    schemas.

    ``print(schema)`` shows ``Schema(keys=[...])`` with the names of the columns.

    Example:
        >>> from vassi.columnar_store import Schema
        >>> schema = (
        ...     Schema()
        ...     .column("time", float, None)
        ...     .column("actor", int, None)
        ...     .column("keypoints", float, (17, 2))
        ... )
        >>> schema.keys()
        ['actor', 'keypoints', 'time']
        >>> schema.dtype_for("keypoints")
        DType.Float64
    """

    def __init__(self) -> None: ...
    @staticmethod
    def from_file(path: Path | str) -> Schema:
        """Read a :class:`~vassi.columnar_store.Schema` from an Arrow IPC file.

        Use this method instead of :meth:`DataStore.from_file <vassi.columnar_store.store.DataStore.from_file>` and :attr:`DataStore.schema <vassi.columnar_store.store.DataStore.schema>` if
        you need only the schema. The data of the columns is not read. The
        schema keeps the extra metadata of the file. A store that is created
        with it gets this metadata, and :meth:`DataStore.to_file <vassi.columnar_store.store.DataStore.to_file>` writes it again.

        To restore the metadata of a trajectory (timestamp, identity, group and
        timestep), use :meth:`vassi.trajectory.Schema.from_file`. See :doc:`/api/trajectory/index`.

        Args:
            path: Path of the file.

        Returns:
            A new :class:`~vassi.columnar_store.Schema` with the columns that the file declares.

        Raises:
            IOError: If the file cannot be read or is not a valid Arrow IPC
                file.
            ValueError: If the metadata of a column is missing or invalid, or
                declares another element type or shape than the file stores.
            ValueError: If the file contains a column of a type that a store
                does not write, for example strings.
            ValueError: If the file was written in another byte order.
            ValueError: If the file contains more than one record batch, a
                block of rows. Write all rows as one batch.
            ValueError: If a column of the file contains a null (a missing
                value). This includes a null inside the array of one row, in a
                column with a trailing shape.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("time", float, None)
            >>> store = DataStore(schema).with_column(
            ...     "time", np.linspace(0.0, 1.0, 5)
            ... )
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "store.arrow"
            ...     store.to_file(path)
            ...     loaded = Schema.from_file(path)
            >>> loaded == schema
            True
        """
        ...
    def column(
        self,
        name: str,
        dtype: DType | type[float] | type[int] | type[FloatDType] | type[IntDType],
        shape: tuple[int, ...] | None,
    ) -> Schema:
        """Add a column with the given name, element type, and trailing shape.

        The original schema does not change.

        Args:
            name: Column name. Must be unique within this schema.
            dtype: Element type of the column: :class:`float`, :class:`int`, :class:`~vassi.columnar_store.dtype.FloatDType`, :class:`~vassi.columnar_store.dtype.IntDType`
                or an instance of :class:`~vassi.columnar_store.dtype.CategoricalDType`. The builtins stand for
                :class:`~vassi.columnar_store.dtype.FloatDType` and :class:`~vassi.columnar_store.dtype.IntDType`. The base class :class:`~vassi.columnar_store.dtype.DType` is not accepted.
            shape: Trailing shape, the shape of the value in one row. ``None``
                or ``()`` stands for a scalar column with one number per row,
                and ``(d1, d2, ...)`` for an array of this shape. For example,
                ``(17, 2)`` fits 17 keypoints with two coordinates each.

        Returns:
            A new :class:`~vassi.columnar_store.Schema` with the column added.

        Raises:
            ValueError: If a column with this name already exists in the
                schema.
            ValueError: If ``shape`` contains a negative number.
            TypeError: If ``dtype`` is not an element type, for example
                :class:`str`. A column of labels needs a
                :class:`~vassi.columnar_store.dtype.CategoricalDType`.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> schema = Schema().column("timestamp", int, None).column("pose", float, (17, 2))
            >>> schema.keys()
            ['pose', 'timestamp']
            >>> schema.shape_for("pose")
            (17, 2)
        """
        ...
    def keys(self) -> list[str]:
        """Return the sorted names of all declared columns.

        Returns:
            Column names in the order of :func:`sorted`, uppercase letters before
            lowercase ones.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> schema = Schema().column("time", float, None).column("actor", int, None)
            >>> schema.keys()
            ['actor', 'time']
        """
        ...
    def dtype_for(self, key: str) -> DType:
        """Look up the element type of a column.

        Args:
            key: Column name. Must be declared in this schema.

        Returns:
            The :class:`~vassi.columnar_store.dtype.DType` of the column.

        Raises:
            KeyError: If ``key`` is not declared in this schema.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> schema = Schema().column("time", float, None)
            >>> schema.dtype_for("time")
            DType.Float64
        """
        ...
    def shape_for(self, key: str) -> tuple[int, ...]:
        """Look up the trailing shape of a column.

        Args:
            key: Column name. Must be declared in this schema.

        Returns:
            The shape of the value in one row. It is ``()`` for a scalar column
            and ``(d1, d2, ...)`` for a column of arrays.

        Raises:
            KeyError: If ``key`` is not declared in this schema.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> schema = Schema().column("time", float, None).column("pose", float, (17, 2))
            >>> schema.shape_for("time")
            ()
            >>> schema.shape_for("pose")
            (17, 2)
        """
        ...
    def select_keys(self, keys: list[str]) -> Schema:
        """Return a copy of the schema with only the given columns.

        Metadata that was read from a file is kept completely. An entry of it
        can then name a column that the new schema does not declare.

        Args:
            keys: Names of the columns to keep. All of them must be declared in
                this schema.

        Returns:
            A new :class:`~vassi.columnar_store.Schema` with only these columns.

        Raises:
            KeyError: If one of the ``keys`` is not declared in this schema.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> schema = (
            ...     Schema()
            ...     .column("time", float, None)
            ...     .column("actor", int, None)
            ...     .column("pose", float, (17, 2))
            ... )
            >>> trimmed = schema.select_keys(["time", "pose"])
            >>> trimmed.keys()
            ['pose', 'time']
        """
        ...
    def is_superset_of(self, other: Schema) -> bool:
        """Test whether this schema declares every column of ``other``.

        The element type and the trailing shape of these columns must be the
        same in both schemas. This schema can have more columns than ``other``.

        Args:
            other: Schema to compare with.

        Returns:
            ``True`` if this schema is a superset of ``other``, ``False``
            otherwise.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> wide = Schema().column("x", float, None).column("y", float, None)
            >>> narrow = Schema().column("x", float, None)
            >>> wide.is_superset_of(narrow)
            True
            >>> narrow.is_superset_of(wide)
            False
        """
        ...
    def buffer(
        self,
        column: str,
        length: int,
        *,
        mmap_threshold: int | None = None,
        scratch_dir: Path | str | None = None,
    ) -> ColumnBuffer:
        """Create a pre-allocated column buffer for a declared column.

        Use this method to fill a column step by step before a :class:`~vassi.columnar_store.store.DataStore`
        exists. The buffer has the element type and the trailing shape of the
        column. Once it is full, call :meth:`ColumnBuffer.into_column <vassi.columnar_store.store.ColumnBuffer.into_column>` and pass the
        result to :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>`. :meth:`DataStore.buffer <vassi.columnar_store.store.DataStore.buffer>` takes the number of
        rows from an existing store.

        ``mmap_threshold`` and ``scratch_dir`` apply to this buffer and to the
        column that is made from it. They are not stored in the schema, and they
        do not apply to a :class:`~vassi.columnar_store.store.DataStore` that the column is added to. For a
        setting that applies to all new buffers of a store, use
        :meth:`DataStore.with_mmap_policy <vassi.columnar_store.store.DataStore.with_mmap_policy>` and then :meth:`DataStore.buffer <vassi.columnar_store.store.DataStore.buffer>`.

        Args:
            column: Column name. Must be declared in this schema.
            length: Number of rows of the buffer.
            mmap_threshold: Size in bytes. A larger buffer is kept in a
                memory-mapped temp file. Defaults to ``None``, which keeps
                every buffer in memory.
            scratch_dir: Directory for the temp file. Defaults to the system
                temp directory, which the environment variable ``TMPDIR`` sets.

        Returns:
            A pre-allocated :class:`~vassi.columnar_store.store.ColumnBuffer` of shape
            ``(length, *trailing_shape)``.

        Raises:
            KeyError: If ``column`` is not declared in this schema.
            ValueError: If ``length`` or ``mmap_threshold`` is negative.
            ValueError: If the buffer needs more memory than the machine can
                provide.
            IOError: If the temp file cannot be created, or its directory has
                too little space for the whole buffer.

        Example:
            >>> from vassi.columnar_store import Schema
            >>> schema = Schema().column("pose", float, (17, 2))
            >>> buffer = schema.buffer("pose", 100)
            >>> buffer.shape
            (100, 17, 2)
        """
        ...
    @override
    def __repr__(self) -> str: ...
    @override
    def __eq__(self, other: object) -> bool: ...
