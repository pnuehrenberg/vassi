"""Store tabular data in a :class:`DataStore` and build a :class:`Column` for it with a :class:`ColumnBuffer`."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .. import Schema
from ..dtype import DType, FloatDType, IntDType
from ..view import CollectionView

class Column:
    """Finished, immutable column from a :class:`~vassi.columnar_store.store.ColumnBuffer`.

    :meth:`ColumnBuffer.into_column <vassi.columnar_store.store.ColumnBuffer.into_column>` returns it. Pass it to :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>` or
    :meth:`DataStore.with_replaced_column <vassi.columnar_store.store.DataStore.with_replaced_column>`, which check its element type and
    trailing shape against the schema of the store, and its number of rows
    against the other columns. You cannot read or change the values of a column
    directly. Add it to a store and read them with :meth:`DataStore.column <vassi.columnar_store.store.DataStore.column>`.

    If the data is already in a numpy array, pass the array to
    :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>`. A :class:`~vassi.columnar_store.store.ColumnBuffer` is useful for data that is produced
    step by step.
    """

    ...

class ColumnBuffer:
    """Pre-allocated buffer to fill a column step by step.

    Use a buffer if the data is produced row by row or in chunks and the number
    of rows is known in advance. Create it with ``ColumnBuffer(dtype, shape)``,
    :meth:`Schema.buffer <vassi.columnar_store.Schema.buffer>` or :meth:`DataStore.buffer <vassi.columnar_store.store.DataStore.buffer>`. The last one follows the policy of its
    store for large buffers, which :meth:`DataStore.with_mmap_policy <vassi.columnar_store.store.DataStore.with_mmap_policy>` sets.

    Fill the buffer with any combination of :meth:`~vassi.columnar_store.store.ColumnBuffer.append` (one row), :meth:`~vassi.columnar_store.store.ColumnBuffer.extend` (several
    rows) and :meth:`~vassi.columnar_store.store.ColumnBuffer.fill_repeating` (a repeated pattern). You can also assign values
    to the writable numpy array that :meth:`~vassi.columnar_store.store.ColumnBuffer.to_numpy` returns. When the buffer is full,
    call :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column` to get an immutable :class:`~vassi.columnar_store.store.Column` for :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>`.

    The element type can be :class:`float` (:class:`np.float64 <numpy.float64>`), :class:`int` (:class:`np.int64 <numpy.int64>`) or a categorical
    dtype from :mod:`vassi.columnar_store.dtype`.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import ColumnBuffer
        >>> buffer = ColumnBuffer(int, (10,))
        >>> buffer.append(0)
        >>> buffer.extend(np.array([1, 2, 3, 4]))
        >>> buffer.fill_repeating(np.array([-1, -2, -3, -4, -5]))
        >>> buffer.remaining
        0
        >>> column = buffer.into_column()
    """

    def __init__(
        self,
        dtype: DType | type[float] | type[int] | type[FloatDType] | type[IntDType],
        shape: tuple[int, ...],
        *,
        mmap_threshold: int | None = None,
        scratch_dir: Path | str | None = None,
    ) -> None:
        """Allocate a buffer for a column of the given element type and full shape.

        Args:
            dtype: Element type of the column: :class:`float`, :class:`int`, :class:`~vassi.columnar_store.dtype.FloatDType`, :class:`~vassi.columnar_store.dtype.IntDType`
                or an instance of :class:`~vassi.columnar_store.dtype.CategoricalDType`.
            shape: Full shape of the column, starting with the number of rows:
                ``(1000,)`` for 1000 rows of one value each, ``(1000, 17, 2)``
                for 1000 rows of (17, 2) arrays.
            mmap_threshold: Size in bytes. A larger buffer is kept in a
                memory-mapped temp file. Defaults to ``None``, which keeps
                every buffer in memory.
            scratch_dir: Directory for the temp file. Defaults to the system
                temp directory, which the environment variable ``TMPDIR`` sets.

        Raises:
            ValueError: If ``shape`` is empty or contains a negative number, or
                if ``mmap_threshold`` is negative.
            ValueError: If the buffer needs more memory than the machine can
                provide.
            IOError: If the temp file cannot be created, or its directory has
                too little space for the whole buffer.
        """
        ...
    def append(
        self,
        value: NDArray[np.float64] | NDArray[np.int64] | float | int,
    ) -> None:
        """Append a single row to the buffer.

        Args:
            value: The value of the row. Pass a :class:`float` or :class:`int` to a scalar
                buffer, and a numpy array of the trailing shape to a buffer for
                arrays. A categorical buffer takes integer codes.
                ``dtype.encode(label)`` converts a label to its code.

        Raises:
            ValueError: If the buffer is already full or was consumed by
                :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column`.
            ValueError: If an integer code does not belong to a category.
            TypeError: If the shape of a numpy array is not the trailing shape
                of the buffer.

        Example:
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> from vassi.columnar_store.store import ColumnBuffer
            >>> dtype = CategoricalDType(["a", "b"])
            >>> buf = ColumnBuffer(dtype, (3,))
            >>> buf.append(dtype.encode("a"))
            >>> buf.append(dtype.encode("b"))
            >>> buf.append(dtype.encode("a"))
            >>> buf.remaining
            0
        """
        ...
    def extend(
        self,
        chunk: NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8],
    ) -> None:
        """Append several rows from a numpy array.

        A categorical buffer takes :class:`np.uint8 <numpy.uint8>` codes.
        ``dtype.encode_array(labels)`` converts an array of labels to codes.

        Args:
            chunk: Numpy array of the rows to append. Axis 0 counts the rows,
                and the other axes must have the trailing shape of the buffer.
                The element type must be that of the buffer.

        Raises:
            ValueError: If ``chunk`` has more rows than are left in the buffer,
                or if the buffer was consumed by :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column`.
            ValueError: If an integer code does not belong to a category.
            TypeError: If the element type of ``chunk`` is not that of the
                buffer, or if its axes after the first do not have the trailing
                shape of the buffer.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> from vassi.columnar_store.store import ColumnBuffer
            >>> dtype = CategoricalDType(["a", "b"])
            >>> buf = ColumnBuffer(dtype, (4,))
            >>> buf.extend(dtype.encode_array(np.array(["a", "b", "a", "b"])))
            >>> buf.remaining
            0
        """
        ...
    def fill_repeating(
        self,
        pattern: NDArray[np.float64]
        | NDArray[np.int64]
        | NDArray[np.uint8]
        | float
        | int,
        count: int | None = None,
    ) -> None:
        """Fill the buffer by repeating a pattern.

        The pattern consists of single elements, also for a buffer with a
        trailing shape. Such a buffer is filled row by row, and a row can start
        in the middle of the pattern.

        A categorical buffer takes integer codes. ``dtype.encode(label)`` and
        ``dtype.encode_array(labels)`` convert labels to codes.

        Args:
            pattern: One element, or a 1-D numpy array of elements. For a
                categorical buffer, pass one code or an array of :class:`np.uint8 <numpy.uint8>`
                codes. One element counts as a pattern of length 1.
            count: Number of repetitions. The method then writes
                ``len(pattern) * count`` elements. Defaults to ``None``, which
                fills the rest of the buffer. The length of the pattern must
                then divide the number of remaining elements.

        Raises:
            ValueError: If ``count`` is ``None`` and the length of the pattern
                does not divide the number of remaining elements.
            ValueError: If ``count`` repetitions do not fit into the rest of
                the buffer.
            ValueError: If ``count`` is negative, or an integer code does not
                belong to a category.
            ValueError: If the buffer was consumed by :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column`.
            TypeError: If ``pattern`` is a label, a list, or an array whose
                element type is not that of the buffer.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.store import ColumnBuffer
            >>> buffer = ColumnBuffer(int, (6,))
            >>> buffer.fill_repeating(np.array([1, 2]), count=3)
            >>> buffer.remaining
            0
            >>> buffer.to_numpy().tolist()
            [1, 2, 1, 2, 1, 2]
        """
        ...
    def to_numpy(
        self,
    ) -> NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]:
        """Return the memory of the buffer as a writable numpy array.

        Values that you assign to the array are written to the buffer. This
        makes it possible to fill the buffer with numpy operations on whole
        arrays in place of repeated calls of :meth:`~vassi.columnar_store.store.ColumnBuffer.append` or :meth:`~vassi.columnar_store.store.ColumnBuffer.extend`.

        The array of a categorical buffer contains :class:`np.uint8 <numpy.uint8>` codes.
        ``dtype.encode_array(labels)`` converts labels to codes that you can
        assign.

        Returns:
            A numpy array with the full shape and the element type of the
            buffer.

        Raises:
            ValueError: If the buffer was consumed by :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column`.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.store import ColumnBuffer
            >>> buffer = ColumnBuffer(float, (5,))
            >>> view = buffer.to_numpy()
            >>> view[:] = np.linspace(0.0, 1.0, 5)
            >>> buffer.to_numpy().tolist()
            [0.0, 0.25, 0.5, 0.75, 1.0]

        Note:
            If the array or a view of it still exists when :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column` is
            called, the column gets a copy of the data. Delete the array first
            to avoid the copy.

        Warning:
            After a call of :meth:`~vassi.columnar_store.store.ColumnBuffer.to_numpy`, :meth:`~vassi.columnar_store.store.ColumnBuffer.into_column` does not check whether the
            buffer is full. Elements that were not written are 0. Values that
            you assign to the array do not count as written for :attr:`~vassi.columnar_store.store.ColumnBuffer.remaining`, and
            a later :meth:`~vassi.columnar_store.store.ColumnBuffer.append`, :meth:`~vassi.columnar_store.store.ColumnBuffer.extend` or :meth:`~vassi.columnar_store.store.ColumnBuffer.fill_repeating` overwrites them.
        """
        ...
    def into_column(self) -> Column:
        """Consume the buffer and return an immutable :class:`~vassi.columnar_store.store.Column`.

        Pass the column to :meth:`DataStore.with_column <vassi.columnar_store.store.DataStore.with_column>` or
        :meth:`DataStore.with_replaced_column <vassi.columnar_store.store.DataStore.with_replaced_column>`. The call consumes the buffer, also when
        it raises :exc:`ValueError`, and the buffer cannot be used again. Arrays from
        :meth:`~vassi.columnar_store.store.ColumnBuffer.to_numpy` stay valid, but values that you assign to them do not change
        the column.

        Returns:
            A :class:`~vassi.columnar_store.store.Column` with the data and the shape of the buffer.

        Raises:
            ValueError: If the buffer was already consumed.
            ValueError: If the buffer is not full and :meth:`~vassi.columnar_store.store.ColumnBuffer.to_numpy` was not called.
            ValueError: If an integer code that was written through :meth:`~vassi.columnar_store.store.ColumnBuffer.to_numpy`
                does not belong to a category.
            IOError: If the buffer is memory-mapped, an array from :meth:`~vassi.columnar_store.store.ColumnBuffer.to_numpy`
                still exists, and the disk has too little space for a copy. In
                this case the buffer keeps its data and is not consumed.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import ColumnBuffer, DataStore
            >>> buffer = ColumnBuffer(int, (5,))
            >>> buffer.extend(np.arange(5))
            >>> store = DataStore(Schema().column("timestamp", int, None))
            >>> store = store.with_column("timestamp", buffer.into_column())
            >>> store.column("timestamp")
            array([0, 1, 2, 3, 4])

        Warning:
            The written data is lost if this method raises :exc:`ValueError`. If the
            buffer may be incomplete, check :attr:`~vassi.columnar_store.store.ColumnBuffer.remaining` first. All methods of a
            consumed buffer raise :exc:`ValueError`.
        """
        ...
    @property
    def dtype(self) -> DType:
        """Element type of the buffer."""
        ...
    @property
    def shape(self) -> tuple[int, ...]:
        """Full shape of the buffer, starting with the number of rows."""
        ...
    @property
    def trailing_shape(self) -> tuple[int, ...]:
        """Shape of the value in one row, ``()`` for a scalar buffer."""
        ...
    @property
    def remaining(self) -> int:
        """Number of elements (rows times values per row) not yet written with :meth:`~vassi.columnar_store.store.ColumnBuffer.append`, :meth:`~vassi.columnar_store.store.ColumnBuffer.extend` or :meth:`~vassi.columnar_store.store.ColumnBuffer.fill_repeating`."""
        ...

class DataStore:
    """Immutable container for tabular data, with one array per column.

    All tables and trajectories of vassi are stored in a :term:`DataStore`. Its :term:`Schema`
    declares the name, the element type and the trailing shape (the shape of
    the value in one row) of each column. All columns have the same number of
    rows, ``len(store)``.

    A store does not change after its creation. :meth:`~vassi.columnar_store.store.DataStore.with_column`,
    :meth:`~vassi.columnar_store.store.DataStore.with_replaced_column`, :meth:`~vassi.columnar_store.store.DataStore.with_schema`, :meth:`~vassi.columnar_store.store.DataStore.with_mmap_policy` and :meth:`~vassi.columnar_store.store.DataStore.with_extra_metadata`
    return a new store with one change. It shares the memory of the unchanged
    columns with the original. :meth:`~vassi.columnar_store.store.DataStore.slice` and :meth:`~vassi.columnar_store.store.DataStore.select_columns` share memory in the
    same way and return some of the rows or columns. :meth:`~vassi.columnar_store.store.DataStore.reorder`, :meth:`~vassi.columnar_store.store.DataStore.gather` and
    :meth:`~vassi.columnar_store.store.DataStore.concatenate` copy the rows into a new store. A store can be used by several
    threads.

    :meth:`~vassi.columnar_store.store.DataStore.to_file` writes a store to an Arrow IPC file, a binary file format for
    tables, and :meth:`~vassi.columnar_store.store.DataStore.from_file` reads it. By default the columns are then
    memory-mapped. Their data stays in the file and is read when it is used.
    :meth:`~vassi.columnar_store.store.DataStore.pin_to_memory` copies all columns into memory. The store then works without
    the file.

    Some schemas have extra metadata, for example those of the class
    :class:`vassi.trajectory.Schema`. A store that is created from such a schema gets the
    metadata, and :meth:`~vassi.columnar_store.store.DataStore.to_file` writes it to the file.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store import Schema
        >>> from vassi.columnar_store.store import DataStore
        >>> schema = Schema().column("timestamp", int, None).column("speed", float, None)
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("timestamp", np.arange(100, dtype=np.int64))
        ...     .with_column("speed", np.linspace(0.0, 1.0, 100))
        ... )
        >>> store.keys()
        ['speed', 'timestamp']
        >>> len(store)
        100
    """

    def __init__(self, schema: Schema) -> None:
        """Create an empty store with the given schema.

        Args:
            schema: Schema that declares the columns of the store.
        """
        ...

    # Builder pattern
    def with_column(
        self,
        key: str,
        data: NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8] | Column,
    ) -> DataStore:
        """Add a column to the store under ``key``.

        The first column sets the number of rows of the store, and all later
        columns must have as many. If the store already has a column under
        ``key``, the new one replaces it.

        A numpy array is not copied. The store uses its memory, and the array
        is read-only after the call. Only an array from :meth:`ColumnBuffer.to_numpy <vassi.columnar_store.store.ColumnBuffer.to_numpy>`
        is copied and stays writable. If the array is a view of another array,
        for example ``data[:, 0]``, the other array stays writable, and a change
        to it also changes the store. Pass a copy in this case.

        Args:
            key: Column name. Must be declared in the :class:`~vassi.columnar_store.Schema` of the store.
            data: Numpy array with the element type and the trailing shape of
                the column, or a :class:`~vassi.columnar_store.store.Column` from :meth:`ColumnBuffer.into_column <vassi.columnar_store.store.ColumnBuffer.into_column>`.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with ``data`` added under ``key``.

        Raises:
            KeyError: If ``key`` is not declared in the :class:`~vassi.columnar_store.Schema` of the store.
            TypeError: If the element type or the trailing shape does not match
                the schema.
            ValueError: If the number of rows is not that of the existing
                columns.
            ValueError: If an integer code does not belong to a category.
            ValueError: If the array has negative strides, for example the
                reversed array ``a[::-1]``. Pass a copy.
            ValueError: If the elements of the array are not aligned in memory,
                as in a field of a record array. Pass a copy.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None).column("speed", float, None)
            >>> store = (
            ...     DataStore(schema)
            ...     .with_column("timestamp", np.arange(100, dtype=np.int64))
            ...     .with_column("speed", np.linspace(0.0, 1.0, 100))
            ... )
            >>> store.keys()
            ['speed', 'timestamp']

        Warning:
            The store shares the memory of a numpy array. If the array is a
            slice or view of another array, or has views itself, a write
            through one of those changes the store. Pass a copy in that case.
        """
        ...
    def with_replaced_column(
        self,
        key: str,
        data: NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8] | Column,
    ) -> DataStore:
        """Replace an existing column with new data.

        The store must already have a column under ``key``. To add a new one,
        use :meth:`~vassi.columnar_store.store.DataStore.with_column`. The new data must have the same element type, trailing
        shape and number of rows as the old one. A numpy array is used
        without a copy, as in :meth:`~vassi.columnar_store.store.DataStore.with_column`.

        Args:
            key: Name of an existing column of the store.
            data: New data as a numpy array or a :class:`~vassi.columnar_store.store.Column`.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the column under ``key`` replaced.

        Raises:
            KeyError: If the store does not have a column under ``key``.
            TypeError: If the element type or the trailing shape does not match
                the existing column.
            ValueError: If the number of rows is not that of the existing
                column.
            ValueError: If an integer code does not belong to a category.
            ValueError: If the array has negative strides, for example the
                reversed array ``a[::-1]``. Pass a copy.
            ValueError: If the elements of the array are not aligned in memory,
                as in a field of a record array. Pass a copy.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> store = DataStore(Schema().column("x", float, None)).with_column(
            ...     "x", np.zeros(5)
            ... )
            >>> updated = store.with_replaced_column("x", np.linspace(0.0, 1.0, 5))
            >>> float(updated.column("x")[-1])
            1.0
        """
        ...
    def with_schema(self, schema: Schema) -> DataStore:
        """Return a copy of the store with a schema that declares more columns.

        Use this method to add a column later that the current schema does not
        declare. The existing columns stay the same. The new schema must be a
        superset of the current one, with the same element type and trailing
        shape for each of its columns.

        Args:
            schema: New :class:`~vassi.columnar_store.Schema`, a superset of the current one.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the same data and the new schema.

        Raises:
            ValueError: If ``schema`` lacks a column of the current schema, or
                declares another element type or trailing shape for it.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> base_config = Schema().column("x", float, None)
            >>> store = DataStore(base_config).with_column(
            ...     "x", np.zeros(8)
            ... )
            >>> wider = base_config.column("y", float, None)
            >>> widened = store.with_schema(wider).with_column(
            ...     "y", np.full(8, 7.0)
            ... )
            >>> widened.keys()
            ['x', 'y']
        """
        ...
    def with_mmap_policy(
        self,
        threshold: int | None,
        *,
        scratch_dir: Path | str | None = None,
    ) -> DataStore:
        """Set the size above which new columns are kept in temp files.

        This setting is the memory-mapping policy of the store. It applies to
        buffers from :meth:`DataStore.buffer <vassi.columnar_store.store.DataStore.buffer>` and to the columns of stores that are
        derived from this one, for example with :meth:`~vassi.columnar_store.store.DataStore.reorder`. If the data of such a
        column has more bytes than ``threshold``, it is kept in a memory-mapped
        temp file, otherwise in memory. Existing columns stay where they are.

        A temp file takes its full space when the buffer is allocated. A method
        that derives a store raises :exc:`IOError` if the directory has too little
        space.

        Args:
            threshold: Size in bytes above which a buffer is memory-mapped.
                ``None`` keeps all new buffers in memory.
            scratch_dir: Directory for the temp files. Defaults to the system
                temp directory, which the environment variable ``TMPDIR`` sets.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the new policy.

        Raises:
            ValueError: If ``threshold`` is negative.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("x", float, None)
            >>> store = DataStore(schema).with_column(
            ...     "x", np.arange(5, dtype=np.float64)
            ... )
            >>> # Any buffer whose byte size exceeds the threshold will be
            >>> # memory-mapped. A threshold of 0 maps every new buffer.
            >>> mapped = store.with_mmap_policy(0)
        """
        ...
    def with_extra_metadata(
        self,
        metadata: dict[str, str],
    ) -> DataStore:
        """Replace the extra metadata of the store, a dictionary of strings.

        The new dictionary replaces all existing metadata. Pass an empty
        dictionary to remove it. :meth:`~vassi.columnar_store.store.DataStore.to_file` writes the metadata to the file, and
        :meth:`~vassi.columnar_store.store.DataStore.from_file` reads it back. The property :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` returns it.

        Args:
            metadata: Dictionary with strings as keys and values.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with this metadata.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("x", float, None)
            >>> store = DataStore(schema).with_column(
            ...     "x", np.arange(5, dtype=np.float64)
            ... )
            >>> tagged = store.with_extra_metadata({"session": "A1"})
            >>> tagged.extra_metadata
            {'session': 'A1'}
        """
        ...

    # Buffer factory
    def buffer(
        self,
        dtype: DType | type[float] | type[int] | type[FloatDType] | type[IntDType],
        shape: tuple[int, ...] | None = None,
    ) -> ColumnBuffer:
        """Create a column buffer with as many rows as this store.

        Use this method to fill a new column for the store, for example one
        that you compute from its existing columns. The buffer has the
        memory-mapping policy of the store (see :meth:`~vassi.columnar_store.store.DataStore.with_mmap_policy`).
        :meth:`Schema.buffer <vassi.columnar_store.Schema.buffer>` creates a buffer for a column of a schema with any number
        of rows, before a store exists.

        Args:
            dtype: Element type of the column: :class:`float`, :class:`int`, :class:`~vassi.columnar_store.dtype.FloatDType`, :class:`~vassi.columnar_store.dtype.IntDType`
                or an instance of :class:`~vassi.columnar_store.dtype.CategoricalDType`.
            shape: Trailing shape, the shape of the value in one row. Pass
                ``None`` or an empty tuple for a scalar column, and ``(17, 2)``
                for a column of (17, 2) keypoint arrays.

        Returns:
            A pre-allocated :class:`~vassi.columnar_store.store.ColumnBuffer` of shape ``(len(store), *shape)``.

        Raises:
            ValueError: If ``shape`` contains a negative number.
            ValueError: If the buffer needs more memory than the machine can
                provide.
            IOError: If the temp file cannot be created, or its directory has
                too little space for the whole buffer.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None).column("pose", float, (17, 2))
            >>> store = DataStore(schema).with_column(
            ...     "timestamp", np.arange(100)
            ... )
            >>> pose_buffer = store.buffer(float, (17, 2))
            >>> pose_buffer.shape
            (100, 17, 2)
        """
        ...

    # Accessors
    @property
    def schema(self) -> Schema:
        """Schema of the store, including its extra metadata."""
        ...
    @property
    def extra_metadata(self) -> dict[str, str]:
        """Extra metadata of the store, a dictionary of strings."""
        ...
    def keys(self) -> list[str]:
        """Return the sorted names of all columns with data.

        Returns:
            Column names in the order of :func:`sorted`, uppercase letters before
            lowercase ones.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None).column("speed", float, None)
            >>> store = (
            ...     DataStore(schema)
            ...     .with_column("timestamp", np.arange(100, dtype=np.int64))
            ...     .with_column("speed", np.linspace(0.0, 1.0, 100))
            ... )
            >>> store.keys()
            ['speed', 'timestamp']
        """
        ...
    def __len__(self) -> int: ...
    def column(
        self,
        key: str,
    ) -> NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]:
        """Return a column as a read-only numpy array.

        The array shares the memory of the store.

        Args:
            key: Column name.

        Returns:
            A numpy array of shape ``(len(store), *trailing_shape)`` with the
            element type of the column.

        Raises:
            KeyError: If the store does not have a column with data under
                ``key``.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> store = DataStore(Schema().column("timestamp", int, None)).with_column(
            ...     "timestamp", np.arange(5)
            ... )
            >>> store.column("timestamp")
            array([0, 1, 2, 3, 4])
            >>> store.column("timestamp").flags.writeable
            False
        """
        ...

    # Persistence
    def to_file(self, path: Path | str) -> None:
        """Write the store to an Arrow IPC file.

        The file contains every column with data, its declaration in the
        schema, and the extra metadata of the store. Declared columns without
        data are left out. Read the file with :meth:`DataStore.from_file <vassi.columnar_store.store.DataStore.from_file>`.

        An existing file is replaced once the new one is complete. If writing
        fails, the existing file does not change. ``path`` can be the file that
        this store was read from.

        The new file has the group, the permissions and the access control list
        (rights of additional users and groups) of the replaced one. If you are
        not allowed to set the group, the group and all others keep only the
        rights that both had. If such a file also has an access control list,
        or if a list cannot be copied, only the owner keeps rights. Lists on
        macOS and of an NFSv4 file system are not copied, and other users can
        gain rights there. The owner of the new file is the user who saves it.
        Hard links to the replaced file keep the old content, and its other
        extended attributes are lost.

        A process that is killed while it writes leaves the unfinished file
        ``.<name>.<random characters>.tmp`` in the same directory. Delete it by
        hand.

        Args:
            path: Path of the file. Its directory must exist and be writable,
                with space for the new file in addition to the existing one.

        Raises:
            IOError: If the file cannot be written.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("x", float, None)
            >>> store = DataStore(schema).with_column(
            ...     "x", np.arange(5, dtype=np.float64)
            ... )
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "store.arrow"
            ...     store.to_file(path)
            ...     loaded = DataStore.from_file(path)
            >>> loaded.keys() == store.keys()
            True

        Note:
            On Windows, a file that is in use cannot be replaced on an exFAT drive
            or in a network folder. A store that was read from the file uses it
            too. Save under another name, or read the file with
            ``mmap_threshold=None``, which loads it completely into memory. The new
            file has the rights of its folder in place of those of the replaced file.
        """
        ...
    @staticmethod
    def from_file(
        path: Path | str,
        *,
        mmap_threshold: int | None = 0,
    ) -> DataStore:
        """Read a data store from an Arrow IPC file.

        By default every column is memory-mapped. Its data stays in the file
        and is read when it is used. This is fast and avoids a copy, but the
        file must stay available as long as the store is in use. To use the
        store without the file, call :meth:`~vassi.columnar_store.store.DataStore.pin_to_memory` after reading, or pass
        ``mmap_threshold=None``.

        Args:
            path: Path of the file.
            mmap_threshold: Size in bytes. Columns with more bytes are
                memory-mapped, and the others are copied into memory. Defaults
                to ``0``, which maps every column. ``None`` copies every column.
                The threshold is also the memory-mapping policy of the store.
                With the default, columns that are derived later are kept in
                temp files. Change the policy with :meth:`~vassi.columnar_store.store.DataStore.with_mmap_policy`.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the columns, the schema and the extra metadata
            of the file.

        Raises:
            IOError: If the file cannot be read or is not a valid Arrow IPC
                file.
            ValueError: If ``mmap_threshold`` is negative.
            ValueError: If the metadata of a column is missing or invalid, or
                declares another element type or shape than the file stores.
            ValueError: If the file contains a column of a type that a store
                does not write, for example strings.
            ValueError: If the file was written in another byte order.
            ValueError: If the file does not contain exactly one record batch,
                a block of rows. Write all rows as one batch.
            ValueError: If a column of the file contains a null (a missing
                value). This includes a null inside the array of one row, in a
                column with a trailing shape.
            ValueError: If a column that is copied needs more memory than the
                machine can provide.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("x", float, None)
            >>> store = DataStore(schema).with_column(
            ...     "x", np.arange(5, dtype=np.float64)
            ... )
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "store.arrow"
            ...     store.to_file(path)
            ...     loaded = DataStore.from_file(path, mmap_threshold=None)
            >>> len(loaded)
            5
        """
        ...

    # Derivation
    def reorder(self, indices: NDArray[np.int64]) -> DataStore:
        """Reorder the rows by an array of row indices.

        The new store has one row per index, in the order of ``indices``.
        Indices can repeat, and rows without an index are left out. :meth:`~vassi.columnar_store.store.DataStore.gather` does
        the same and is the better name for such a selection.

        Args:
            indices: 1-D numpy array of row indices, each in
                ``[0, len(store))``. The element type can be :class:`np.int64 <numpy.int64>`,
                :class:`np.uint64 <numpy.uint64>` or :class:`np.uintp <numpy.uintp>`. An :class:`np.int64 <numpy.int64>` array takes longer, because
                it is checked for negative values.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the rows in the order of ``indices``.

        Raises:
            ValueError: If an index is negative, or greater than or equal to
                ``len(store)``.
            TypeError: If ``indices`` is a numpy array of another element type.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None)
            >>> store = DataStore(schema).with_column(
            ...     "timestamp", np.arange(5)
            ... )
            >>> reversed_store = store.reorder(np.arange(4, -1, -1))
            >>> reversed_store.column("timestamp")
            array([4, 3, 2, 1, 0])
        """
        ...
    def gather(self, indices: NDArray[np.int64]) -> DataStore:
        """Select rows by an array of row indices, with duplicates allowed.

        This method does the same as :meth:`~vassi.columnar_store.store.DataStore.reorder`. Use :meth:`~vassi.columnar_store.store.DataStore.gather` if ``indices`` can
        contain duplicates, as in a bootstrap sample, and :meth:`~vassi.columnar_store.store.DataStore.reorder` if it is a
        permutation of all rows. The name then shows the purpose of the call.

        Args:
            indices: 1-D numpy array of row indices, each in
                ``[0, len(store))``. The element type can be :class:`np.int64 <numpy.int64>`,
                :class:`np.uint64 <numpy.uint64>` or :class:`np.uintp <numpy.uintp>`. An :class:`np.int64 <numpy.int64>` array takes longer, because
                it is checked for negative values.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with one row per entry in ``indices``.

        Raises:
            ValueError: If an index is negative, or greater than or equal to
                ``len(store)``.
            TypeError: If ``indices`` is a numpy array of another element type.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None)
            >>> store = DataStore(schema).with_column(
            ...     "timestamp", np.arange(5)
            ... )
            >>> repeated = store.gather(np.array([0, 0, 1, 2]))
            >>> repeated.column("timestamp")
            array([0, 0, 1, 2])
        """
        ...
    def slice(self, start: int, stop: int) -> DataStore:
        """Return the rows from ``start`` to ``stop``.

        A :term:`slice` selects rows by their position. The range is a
        :term:`half-open interval <Half-open interval>` ``[start, stop)``, which includes ``start`` and
        excludes ``stop``, and has ``stop - start`` rows. The data is not
        copied, and the new store shares the memory of this one.

        Args:
            start: First row, inclusive. Must satisfy ``0 <= start <= stop``.
            stop: Last row, exclusive. Must satisfy ``stop <= len(store)``.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the rows ``[start, stop)``.

        Raises:
            ValueError: If ``start < 0``, ``stop > len(store)``, or
                ``start > stop``.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None)
            >>> store = DataStore(schema).with_column(
            ...     "timestamp", np.arange(10)
            ... )
            >>> middle = store.slice(3, 7)
            >>> middle.column("timestamp")
            array([3, 4, 5, 6])
        """
        ...
    def select_columns(self, keys: list[str]) -> DataStore:
        """Return a copy of the store with only the given columns.

        The rows stay the same, and the data is not copied. A column that is
        declared but does not have data yet can be selected too.

        :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` is kept completely. An entry of it can then name a
        column that the new store does not have, for example the timestamp
        column of a trajectory.

        Args:
            keys: Names of the columns to keep. All of them must be declared in
                the :class:`~vassi.columnar_store.Schema` of the store.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with only these columns.

        Raises:
            KeyError: If one of the ``keys`` is not declared in the :class:`~vassi.columnar_store.Schema` of
                the store.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None).column("x", float, None)
            >>> store = (
            ...     DataStore(schema)
            ...     .with_column("timestamp", np.arange(5, dtype=np.int64))
            ...     .with_column("x", np.zeros(5, dtype=np.float64))
            ... )
            >>> store.select_columns(["timestamp"]).keys()
            ['timestamp']
        """
        ...
    @staticmethod
    def concatenate(stores: list[DataStore]) -> DataStore:
        """Concatenate the rows of several stores.

        The schemas of all stores must be equal, with the same column names,
        element types and trailing shapes. Their :attr:`~vassi.columnar_store.store.DataStore.extra_metadata` can differ. The
        new store contains a copy of all rows in the order of ``stores``, and
        the extra metadata of the first store.

        Args:
            stores: List of stores to concatenate, with at least one entry.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with ``sum(len(s) for s in stores)`` rows.

        Raises:
            ValueError: If ``stores`` is empty.
            ValueError: If the schemas are not equal.
            KeyError: If one of the stores lacks the data of a declared column.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None)
            >>> store = DataStore(schema).with_column(
            ...     "timestamp", np.arange(5)
            ... )
            >>> doubled = DataStore.concatenate([store, store])
            >>> len(doubled)
            10
        """
        ...

    # Memory management
    def pin_to_memory(self) -> DataStore:
        """Copy all memory-mapped columns into memory.

        The new store does not depend on the file that it was read from.
        Columns that are already in memory are not copied. The memory-mapping
        policy of the new store is cleared, and columns that are derived from
        it later stay in memory.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with all columns in memory.

        Raises:
            ValueError: If a column needs more memory than the machine can
                provide.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("x", float, None)
            >>> store = DataStore(schema).with_column(
            ...     "x", np.arange(5, dtype=np.float64)
            ... )
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "store.arrow"
            ...     store.to_file(path)
            ...     mapped = DataStore.from_file(path)
            ...     pinned = mapped.pin_to_memory()
            >>> float(pinned.column("x")[-1])
            4.0
        """
        ...

    # View
    def as_view(self) -> CollectionView:
        """Return a :class:`~vassi.columnar_store.view.CollectionView` of all rows of the store.

        Use the view to select rows and to split the store by the values of its
        columns.

        Returns:
            A :class:`~vassi.columnar_store.view.CollectionView` with every row of this store.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None)
            >>> store = DataStore(schema).with_column(
            ...     "timestamp", np.arange(10)
            ... )
            >>> view = store.as_view()
            >>> view.slice(2, 5).column("timestamp")
            array([2, 3, 4])
        """
        ...
