"""Store timed :term:`intervals <Interval>`, such as behavior annotations, in immutable tables.

Each row of a table is an interval ``[start, stop]`` that includes both
endpoints. Further columns can contain metadata, for example the animal and the
behavior. The boundaries ``start`` and ``stop`` have one of two types. Float
boundaries are for continuous time, for example in seconds or milliseconds.
Integer boundaries are for a fixed time grid, for example
:term:`timestamp <Timestamp>` indices, the positions on the time axis of a
series. :meth:`~vassi.tabular_intervals.IntervalTable.quantize` and
:meth:`~vassi.tabular_intervals.QuantizedIntervalTable.dequantize` convert between
the two types. Both types of tables can be sorted, merged, clipped and split
into groups.

The classes of this package are:

- :class:`~vassi.tabular_intervals.IntervalTableBase` is the base class of both
  tables. They share its attributes and methods that return the data
  (:attr:`~vassi.tabular_intervals.IntervalTableBase.start`,
  :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`,
  :attr:`~vassi.tabular_intervals.IntervalTableBase.columns`,
  :meth:`~vassi.tabular_intervals.IntervalTableBase.column`,
  :meth:`~vassi.tabular_intervals.IntervalTableBase.dtype_for`,
  :meth:`~vassi.tabular_intervals.IntervalTableBase.as_view`), its checks
  (:meth:`~vassi.tabular_intervals.IntervalTableBase.check`,
  :meth:`~vassi.tabular_intervals.IntervalTableBase.check_sorted`) and its methods
  that write files (:meth:`~vassi.tabular_intervals.IntervalTableBase.to_file`,
  :meth:`~vassi.tabular_intervals.IntervalTableBase.to_csv`). It cannot be
  instantiated.
- :class:`~vassi.tabular_intervals.IntervalTable` has
  :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
  :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` columns of type
  :class:`np.float64 <numpy.float64>`. Use it for continuous time, such as
  behavior intervals measured in seconds.
- :term:`QuantizedIntervalTable <Quantized interval table>`, a table whose
  intervals are aligned to a fixed time grid, has
  :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
  :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` columns of type
  :class:`np.int64 <numpy.int64>`. Use it for annotations per timestamp and for
  the operations that need integer boundaries.
  :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.densify` fills gaps,
  :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.resolve` removes overlaps by
  priority, and :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.aggregate`
  joins intervals into :term:`bouts <Bout>`, sequences of intervals separated
  by gaps up to a chosen length.

Start with :class:`~vassi.tabular_intervals.IntervalTable`. The tables are immutable.
Their methods return a new table and leave the original unchanged.
:meth:`~vassi.tabular_intervals.IntervalTable.with_column` adds metadata. Then read
:meth:`IntervalTable.quantize <vassi.tabular_intervals.IntervalTable.quantize>` and
:meth:`QuantizedIntervalTable.densify <vassi.tabular_intervals.QuantizedIntervalTable.densify>`,
which show how the two types of tables work together in a typical annotation
workflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Generic, Literal, TypeVar, override

import numpy as np
from numpy.typing import NDArray

from ..columnar_store import Schema
from ..columnar_store.dtype import DType
from ..columnar_store.store import Column
from ..columnar_store.view import CollectionView

_Bound = TypeVar("_Bound", int, float, default=float)

class IntervalTableBase(Generic[_Bound]):
    """Base class of the :term:`interval tables <Interval table>`, which have one
    interval per row.

    :class:`~vassi.tabular_intervals.IntervalTable` (float boundaries) and
    :class:`~vassi.tabular_intervals.QuantizedIntervalTable` (integer boundaries)
    share its attributes, its checks and its methods for reading columns and
    writing files. This class cannot be instantiated. Create one of the two
    subclasses instead. All interval tables are immutable. Methods such as
    :meth:`~vassi.tabular_intervals.IntervalTable.with_column`,
    :meth:`~vassi.tabular_intervals.IntervalTable.sort` and
    :meth:`~vassi.tabular_intervals.IntervalTable.merge` return a new table.

    Both subclasses inherit the methods documented here without changes. They
    differ in the element type of the boundaries
    (:class:`np.float64 <numpy.float64>` or :class:`np.int64 <numpy.int64>`),
    in the types of the constructor arguments, and in the methods that only one
    of them has. These are :meth:`~vassi.tabular_intervals.IntervalTable.quantize` on
    :class:`~vassi.tabular_intervals.IntervalTable`, and
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.densify`,
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.resolve`,
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.aggregate` and
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.dequantize` on
    :class:`~vassi.tabular_intervals.QuantizedIntervalTable`. Both have a ``merge``
    method. With integer boundaries, it also joins adjacent intervals.

    Tables are compared by identity. ``a == b`` is ``True`` only when ``a`` and
    ``b`` are the same object, and two tables with identical contents do not
    compare equal. ``len(table)`` returns the number of intervals (rows).
    ``print(table)`` shows ``IntervalTable: N rows x M columns`` (or
    ``QuantizedIntervalTable: N rows x M columns``), followed by a box with the
    column names, their element types and a preview of the data.
    """

    @property
    def start(self) -> NDArray[np.int64] | NDArray[np.float64]:
        """Start boundaries as a numpy array.

        The element type is :class:`np.float64 <numpy.float64>` on
        :class:`~vassi.tabular_intervals.IntervalTable` and
        :class:`np.int64 <numpy.int64>` on
        :class:`~vassi.tabular_intervals.QuantizedIntervalTable`. The array is
        read-only (``writeable=False``). Call ``.copy()`` for a writable copy.
        """
        ...
    @property
    def stop(self) -> NDArray[np.int64] | NDArray[np.float64]:
        """Stop boundaries as a numpy array.

        The element type is :class:`np.float64 <numpy.float64>` on
        :class:`~vassi.tabular_intervals.IntervalTable` and
        :class:`np.int64 <numpy.int64>` on
        :class:`~vassi.tabular_intervals.QuantizedIntervalTable`. The array is
        read-only (``writeable=False``). Call ``.copy()`` for a writable copy.
        """
        ...
    def __len__(self) -> int: ...
    def is_empty(self) -> bool:
        """Return ``True`` if the table does not contain any intervals."""
        ...
    @property
    def columns(self) -> list[str]:
        """List of column names, with
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
        :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` first.

        The metadata columns, for example from
        :meth:`~vassi.tabular_intervals.IntervalTable.with_column`, follow in
        alphabetical order.
        """
        ...
    def dtype_for(self, key: str) -> DType:
        """Return the element type of a column.

        Args:
            key: Name of a column in
                :attr:`~vassi.tabular_intervals.IntervalTableBase.columns`.

        Returns:
            The :class:`~vassi.columnar_store.dtype.DType` of the column. It is a
            :class:`~vassi.columnar_store.dtype.FloatDType` for
            :class:`np.float64 <numpy.float64>` columns, an
            :class:`~vassi.columnar_store.dtype.IntDType` for
            :class:`np.int64 <numpy.int64>` columns and a
            :class:`~vassi.columnar_store.dtype.CategoricalDType` for categorical
            columns. :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
            :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` are float columns
            in an :class:`~vassi.tabular_intervals.IntervalTable` and integer columns
            in a :class:`~vassi.tabular_intervals.QuantizedIntervalTable`.

        Raises:
            KeyError: If ``key`` is not a column of this table.
        """
        ...
    def column(
        self, key: str
    ) -> NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]:
        """Return a metadata or boundary column as a numpy array.

        The array is always read-only (``writeable=False``). Call ``.copy()``
        for a writable copy. For
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
        :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`, the result is the
        same as the property of that name.

        Args:
            key: Name of a column in
                :attr:`~vassi.tabular_intervals.IntervalTableBase.columns`.

        Returns:
            An array whose element type matches ``dtype_for(key)``. A
            categorical column is returned as its
            :class:`np.uint8 <numpy.uint8>` codes.
            ``dtype_for(key).decode_array(codes)`` gives the labels.

        Raises:
            KeyError: If ``key`` is not a column of this table.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table().with_column("label", np.array([0, 1, 0]))
            >>> fetched = table.column("label")
            >>> fetched.dtype
            dtype('int64')
            >>> bool(np.array_equal(table.column("start"), table.start))
            True
        """
        ...
    def as_view(self) -> CollectionView:
        """Return the table as a :class:`~vassi.columnar_store.view.CollectionView`.

        Use the view for operations of :mod:`~vassi.columnar_store` that the interval
        table does not have, such as
        :meth:`~vassi.columnar_store.view.CollectionView.row` (one row by index),
        :meth:`~vassi.columnar_store.view.CollectionView.to_store` (a
        :class:`~vassi.columnar_store.store.DataStore` with the rows of the table)
        and access to the schema. The view and the table use the same data in
        memory. Both are immutable.

        Returns:
            A :class:`~vassi.columnar_store.view.CollectionView` of all columns of
            the table.

        Note:
            ``view.keys()`` lists all column names in alphabetical order, while
            :attr:`~vassi.tabular_intervals.IntervalTableBase.columns` lists
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
            :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` first.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table().with_column("label", np.array([0, 1, 0]))
            >>> view = table.as_view()
            >>> view.keys()
            ['label', 'start', 'stop']
            >>> row = view.row(0)
            >>> float(row.get("start"))
            0.5
        """
        ...
    def check(self, group_by: list[str] | None = None) -> None:
        """Check that intervals do not overlap.

        Sorts a copy of the table by ``group_by`` and
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and raises an error
        if two intervals of a group overlap. Intervals include both endpoints,
        and two intervals that share a boundary, such as ``[0.0, 1.0]`` and
        ``[1.0, 2.0]``, overlap. If the table is already sorted, use
        :meth:`~vassi.tabular_intervals.IntervalTableBase.check_sorted` to skip the
        sorting.

        Without ``group_by``, all rows form one group. Intervals of different
        animals at the same time then count as overlapping. Pass the columns
        that identify the animal, for example ``group_by=["group", "actor"]``.

        Args:
            group_by: Names of the columns that identify a group. Each group is
                checked separately, and intervals of different groups may
                overlap. Defaults to ``None``, which treats all rows as one
                group.

        Raises:
            ValueError: If two intervals overlap within the same group. The
                message counts rows within the sorted group, starting at 0.
            KeyError: If a column in ``group_by`` is not a column of this
                table.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> table = float_interval_table()
            >>> table.check()
            >>> overlapping = IntervalTable(np.array([0.5, 0.75]), np.array([1.0, 1.5]))
            >>> grouped = overlapping.with_column("label", np.array([0, 1]))
            >>> grouped.check(group_by=["label"])
        """
        ...
    def check_sorted(self, group_by: list[str] | None = None) -> None:
        """Check that the intervals of a sorted table do not overlap.

        This method is faster than
        :meth:`~vassi.tabular_intervals.IntervalTableBase.check` because it does not
        sort the table. If the table is not sorted yet, call
        :meth:`~vassi.tabular_intervals.IntervalTable.sort` with the same
        ``group_by`` first. Overlap and groups are defined as for
        :meth:`~vassi.tabular_intervals.IntervalTableBase.check`.

        Args:
            group_by: Names of the columns that identify a group. Each group is
                checked separately. Defaults to ``None``, which treats all rows
                as one group.

        Raises:
            ValueError: If two intervals overlap within the same group. The
                message counts rows within the group, starting at 0.
            ValueError: If a group is not sorted by
                :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. The message
                counts rows in the same way.
            ValueError: If the rows of a group are not next to each other.
            KeyError: If a column in ``group_by`` is not a column of this
                table.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> table = float_interval_table()
            >>> table.check_sorted()
            >>> unsorted = IntervalTable(np.array([5.0, 0.5, 2.0]), np.array([6.5, 1.0, 3.0]))
            >>> unsorted.sort().check_sorted()
        """
        ...
    def to_file(self, path: Path | str) -> None:
        """Write the table to an Arrow IPC file.

        Read the file back with
        :meth:`IntervalTable.from_file <vassi.tabular_intervals.IntervalTable.from_file>`
        or
        :meth:`QuantizedIntervalTable.from_file <vassi.tabular_intervals.QuantizedIntervalTable.from_file>`.
        The columns, their element types and the order of the rows are
        preserved.

        An existing file is replaced once the new one is complete. If writing
        fails, the existing file does not change. ``path`` can be the file that
        this table was read from.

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
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "intervals.arrow"
            ...     float_interval_table().to_file(path)
            ...     loaded = IntervalTable.from_file(path, mmap_threshold=None)
            >>> len(loaded)
            3

        Note:
            On Windows, a file that is in use cannot be replaced on an exFAT drive
            or in a network folder. A table that was read from the file uses it
            too. Save under another name, or read the file with
            ``mmap_threshold=None``, which loads it completely into memory. The new
            file has the rights of its folder in place of those of the replaced file.
        """
        ...
    def to_csv(self, path: Path | str) -> None:
        """Write the table to a CSV file with a header row.

        CSV files are meant for exchange with other tools. They do not store
        the element types of the columns, and
        :meth:`~vassi.tabular_intervals.IntervalTable.from_csv` needs a
        :class:`~vassi.columnar_store.Schema` to read the file back.

        Columns are written in alphabetical order. Categorical columns are
        written as their labels.

        An existing file is replaced in the same way as in
        :meth:`~vassi.tabular_intervals.IntervalTableBase.to_file`.

        Args:
            path: Path of the file. Its directory must exist and be writable,
                with space for the new file in addition to the existing one.

        Raises:
            IOError: If the file cannot be written.
            DTypeError: If a column has trailing dimensions. CSV has one cell
                per row and column. The message names the column, and an
                existing file at ``path`` keeps its content.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "intervals.csv"
            ...     float_interval_table().to_csv(path)
            ...     path.read_text().splitlines()
            ['start,stop', '0.5,1', '2,3', '5,6.5']
        """
        ...
    @override
    def __repr__(self) -> str: ...
    def _repr_html_(self) -> str: ...

class IntervalTable(IntervalTableBase[float]):
    """Immutable table of intervals with :class:`np.float64 <numpy.float64>`
    boundaries.

    Each row is an :term:`interval <Interval>` ``[start, stop]``, a stretch of
    continuous time that includes both endpoints and is typically measured in
    seconds. The table can have metadata columns of any supported element type.
    Add them with :meth:`~vassi.tabular_intervals.IntervalTable.with_column`.
    Sorting, selecting and clipping keep the metadata with its row.
    :meth:`~vassi.tabular_intervals.IntervalTable.merge` keeps the metadata of the
    earliest of the joined intervals. To go through the rows, iterate over the
    :class:`~vassi.columnar_store.view.CollectionView` returned by
    :meth:`~vassi.tabular_intervals.IntervalTableBase.as_view`.
    :meth:`~vassi.tabular_intervals.IntervalTable.concatenate` joins tables that have
    the same columns.

    Build a table from numpy arrays with the constructor, from a
    :class:`~vassi.columnar_store.view.CollectionView` with
    :meth:`~vassi.tabular_intervals.IntervalTable.from_view`, from an Arrow IPC file
    with :meth:`~vassi.tabular_intervals.IntervalTable.from_file`, or from a CSV file
    with :meth:`~vassi.tabular_intervals.IntervalTable.from_csv`.
    :meth:`~vassi.tabular_intervals.IntervalTable.quantize` converts the boundaries
    to integers, for example to :term:`timestamp <Timestamp>` indices, the
    positions on the time axis of a series.
    :meth:`QuantizedIntervalTable.dequantize <vassi.tabular_intervals.QuantizedIntervalTable.dequantize>`
    converts them back.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import ColumnBuffer
        >>> from vassi.tabular_intervals import IntervalTable
        >>> table = IntervalTable(np.array([0.5, 2.0, 5.0]), np.array([1.0, 3.0, 6.5]))
        >>> buf = ColumnBuffer(CategoricalDType(["g1", "g2"]), (len(table),))
        >>> buf.extend(buf.dtype.encode_array(np.array(["g1", "g2", "g1"])))
        >>> table = table.with_column("id", np.array([10, 20, 30]))
        >>> table.with_column("group", buf.into_column())
        IntervalTable: 3 rows x 4 columns
        ┌───────┬───────┬────────┬─────┐
        │ start │  stop │ group  │  id │
        │ ---   │ ---   │ ---    │ --- │
        │ float │ float │ cat[2] │ int │
        ╞═══════╪═══════╪════════╪═════╡
        │   0.5 │   1.0 │ g1     │  10 │
        │   2.0 │   3.0 │ g2     │  20 │
        │   5.0 │   6.5 │ g1     │  30 │
        └───────┴───────┴────────┴─────┘
    """
    def __init__(self, start: NDArray[np.float64], stop: NDArray[np.float64]) -> None:
        """Build an interval table from start and stop arrays.

        Each row ``i`` is the interval ``[start[i], stop[i]]``. The constructor
        checks that ``start <= stop`` in every row. To check that the intervals
        do not overlap, call :meth:`~vassi.tabular_intervals.IntervalTableBase.check`
        on the new table.

        Args:
            start: A :class:`np.float64 <numpy.float64>` array of interval
                start times.
            stop: A :class:`np.float64 <numpy.float64>` array of interval stop
                times. Must have the same length as ``start``.

        Raises:
            TypeError: If ``start`` or ``stop`` is not a 1-D numpy array of
                element type :class:`np.float64 <numpy.float64>`. Cast an
                integer array with ``astype(np.float64)``, or pass it to
                :class:`~vassi.tabular_intervals.QuantizedIntervalTable` instead.
            ValueError: If ``start`` and ``stop`` have different lengths,
                either array contains ``NaN``, or any ``start[i] > stop[i]``.

        Example:
            >>> import numpy as np
            >>> from vassi.tabular_intervals import IntervalTable
            >>> IntervalTable(np.array([0.5, 2.0, 5.0]), np.array([1.0, 3.0, 6.5]))
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    @staticmethod
    def from_view(view: CollectionView) -> IntervalTable:
        """Build an interval table from a
        :class:`~vassi.columnar_store.view.CollectionView`.

        The view needs ``start`` and ``stop`` columns with one value per row.
        Their element type must be :class:`np.float64 <numpy.float64>` for
        :class:`~vassi.tabular_intervals.IntervalTable` and
        :class:`np.int64 <numpy.int64>` for
        :class:`~vassi.tabular_intervals.QuantizedIntervalTable`. All other columns
        become metadata columns of the table.

        A metadata column may have several values per row (trailing
        dimensions). ``quantize``, ``dequantize``, ``resolve``, ``densify`` and
        ``to_csv`` raise an error for such a column. Drop it with
        :meth:`~vassi.tabular_intervals.IntervalTable.select_metadata_columns` before
        calling them.

        Args:
            view: :class:`~vassi.columnar_store.view.CollectionView` with ``start``
                and ``stop`` columns.

        Returns:
            A new interval table that uses the same data in memory as ``view``.

        Raises:
            KeyError: If ``start`` or ``stop`` is missing from the view.
            TypeError: If ``start`` or ``stop`` has an element type other than
                the boundary type of the table.
            DTypeError: If ``start`` or ``stop`` has trailing dimensions.
            ValueError: If any ``start[i] > stop[i]``, or (on
                :class:`~vassi.tabular_intervals.IntervalTable`) either column
                contains ``NaN``.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> IntervalTable.from_view(float_interval_table().as_view())
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    @staticmethod
    def from_file(path: Path | str, *, mmap_threshold: int | None = 0) -> IntervalTable:
        """Read an interval table from an Arrow IPC file.

        Reads files written by
        :meth:`~vassi.tabular_intervals.IntervalTableBase.to_file`. The columns,
        their element types and the order of the rows are the same as in the
        saved table. By default, every column is memory-mapped. Its data stays
        in the file and is read when it is used. The file must stay available
        as long as the table is in use. Pass ``mmap_threshold=None`` to copy
        the columns into memory.

        Args:
            path: Path of the file.
            mmap_threshold: Size in bytes. Columns with more bytes are
                memory-mapped, and the others are copied into memory. Defaults
                to ``0``, which maps every column. ``None`` copies every
                column.

        Returns:
            A new interval table with the rows of the file.

        Raises:
            IOError: If the file cannot be read or is not a valid Arrow IPC
                file.
            ValueError: If ``mmap_threshold`` is negative.
            ValueError: If the metadata of a column is missing or invalid, or
                declares another element type or shape than the file stores.
            ValueError: If the file was written in another byte order.
            ValueError: If the file does not contain exactly one record batch,
                a block of rows. Write all rows as one batch.
            ValueError: If a column of the file contains a null (a missing
                value). This includes a null inside the array of one row, in a
                column with trailing dimensions.
            KeyError: If ``start`` or ``stop`` is missing from the file.
            TypeError: If ``start`` or ``stop`` has an element type other than
                the boundary type of the table.
            DTypeError: If ``start`` or ``stop`` has trailing dimensions.
            ValueError: If any ``start[i] > stop[i]``, or (on
                :class:`~vassi.tabular_intervals.IntervalTable`) either column
                contains ``NaN``.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "intervals.arrow"
            ...     float_interval_table().to_file(path)
            ...     loaded = IntervalTable.from_file(path, mmap_threshold=None)
            >>> loaded
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    @staticmethod
    def from_csv(path: Path | str, schema: Schema) -> IntervalTable:
        """Read an interval table from a CSV file.

        CSV files do not store element types. Pass a
        :class:`~vassi.columnar_store.Schema` that gives the element type of each
        column. The header row must have the same column names as
        ``schema.keys``, in any order, with the same spelling and spaces.
        Missing values are not supported. An empty field in a numeric column
        raises :exc:`ValueError`.

        Note:
            A warning from the standard ``warnings`` module suggests another
            element type if the values of a column fit it better. For example,
            if all values of ``start`` and ``stop`` are whole numbers, it
            suggests a :class:`~vassi.tabular_intervals.QuantizedIntervalTable`.

        Args:
            path: Path of the file.
            schema: Schema with the element types of all columns, including
                ``start`` and ``stop``.

        Returns:
            A new interval table with the rows of the file.

        Raises:
            IOError: If the file cannot be read.
            ValueError: If the header does not match ``schema`` or repeats a
                name, a row has too few or too many fields, or a value cannot
                be converted to the element type of its column. A label that is
                not a category of its column is such a value.
            KeyError: If ``start`` or ``stop`` is missing from ``schema``.
            TypeError: If ``schema`` gives ``start`` or ``stop`` an element
                type other than the boundary type of the table, or gives a
                column trailing dimensions.
            ValueError: If any ``start[i] > stop[i]``, or (on
                :class:`~vassi.tabular_intervals.IntervalTable`) either column
                contains ``NaN``.

        Example:
            >>> import tempfile
            >>> from pathlib import Path
            >>> from vassi.columnar_store import Schema
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> schema = Schema().column("start", float, None).column("stop", float, None)
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     path = Path(tmp) / "intervals.csv"
            ...     float_interval_table().to_csv(path)
            ...     loaded = IntervalTable.from_csv(path, schema)
            >>> loaded
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    def with_column(
        self, name: str, data: NDArray[np.float64] | NDArray[np.int64] | Column
    ) -> IntervalTable:
        """Return a new table with an additional metadata column.

        This table stays unchanged. If its rows are consecutive rows in memory,
        the new table uses the same data for the columns that both have.
        Otherwise, for example if :meth:`~vassi.tabular_intervals.IntervalTable.sort`
        has changed their order, the new table has a copy.

        Args:
            name: Name of the new column. Must not already exist in
                :attr:`~vassi.tabular_intervals.IntervalTableBase.columns`.
            data: Values of the column. The length must be ``len(table)``. A
                :class:`np.float64 <numpy.float64>` or
                :class:`np.int64 <numpy.int64>` array is copied and sets the
                element type of the column. A categorical column must be a
                pre-built :class:`~vassi.columnar_store.store.Column`, because an
                array of :class:`np.uint8 <numpy.uint8>` codes does not contain
                the labels.

        Returns:
            A new interval table of the same type with the column added.

        Raises:
            ValueError: If ``name`` is already a column of this table,
                including ``start`` and ``stop``.
            ValueError: If ``len(data) != len(table)``.
            DTypeError: If ``data`` has more than one dimension.
            TypeError: If ``data`` is neither a
                :class:`~vassi.columnar_store.store.Column` nor a numpy array of
                element type :class:`np.float64 <numpy.float64>` or
                :class:`np.int64 <numpy.int64>`. This includes a
                :class:`np.uint8 <numpy.uint8>` array of categorical codes.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store.dtype import CategoricalDType
            >>> from vassi.columnar_store.store import ColumnBuffer
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> dtype = CategoricalDType(["a", "b", "c", "d"])
            >>> buf = ColumnBuffer(dtype, (len(table),))
            >>> buf.extend(dtype.encode_array(np.array(["a", "b", "a"])))
            >>> annotated = table.with_column("label", buf.into_column())
            >>> annotated
            IntervalTable: 3 rows x 3 columns
            ┌───────┬───────┬────────┐
            │ start │  stop │ label  │
            │ ---   │ ---   │ ---    │
            │ float │ float │ cat[4] │
            ╞═══════╪═══════╪════════╡
            │   0.5 │   1.0 │ a      │
            │   2.0 │   3.0 │ b      │
            │   5.0 │   6.5 │ a      │
            └───────┴───────┴────────┘
        """
        ...
    def sort(self, group_by: list[str] | None = None) -> IntervalTable:
        """Return a new table sorted by
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`, in ascending order.

        Rows with equal :attr:`~vassi.tabular_intervals.IntervalTableBase.start` keep
        their relative order. Before you call
        :meth:`~vassi.tabular_intervals.IntervalTableBase.check_sorted` or
        :meth:`~vassi.tabular_intervals.IntervalTable.partition_by_sorted`, sort the
        table with the same ``group_by`` columns.

        Args:
            group_by: Names of the columns to sort by before
                :attr:`~vassi.tabular_intervals.IntervalTableBase.start`, in the
                order given. The rows of each group are then next to each
                other. Categorical columns follow the order of their
                categories. Defaults to ``None``, which sorts by
                :attr:`~vassi.tabular_intervals.IntervalTableBase.start` alone.

        Returns:
            A new table with the same rows and columns in the new order.

        Raises:
            KeyError: If a column in ``group_by`` is not a column of this
                table.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.

        Example:
            >>> import numpy as np
            >>> from vassi.tabular_intervals import IntervalTable
            >>> unsorted = IntervalTable(np.array([5.0, 0.5]), np.array([6.5, 1.0]))
            >>> unsorted
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   5.0 │   6.5 │
            │   0.5 │   1.0 │
            └───────┴───────┘
            >>> sorted_table = unsorted.sort()
            >>> sorted_table
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    def with_sorted_start(self) -> IntervalTable:
        """Return a new table sorted by
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`, without grouping.

        The result is the same as that of
        :meth:`~vassi.tabular_intervals.IntervalTable.sort` without ``group_by``.
        Rows with equal :attr:`~vassi.tabular_intervals.IntervalTableBase.start` keep
        their relative order.

        Returns:
            A new table with the same rows and columns, sorted by
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import unsorted_interval_table
            >>> table = unsorted_interval_table()
            >>> table.start
            array([0. , 5. , 0.5])
            >>> table.with_sorted_start().start
            array([0. , 0.5, 5. ])
        """
        ...
    def merge(
        self,
        group_by: list[str] | None = None,
        condition: list[str] | None = None,
    ) -> IntervalTable:
        """Join overlapping and touching intervals into one row.

        Intervals touch if they share a boundary. The intervals are compared in
        the order of :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. An
        interval is joined to the previous ones if it starts at or before their
        furthest :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`. The joined
        row spans ``[min(start), max(stop)]``. The table does not need to be
        sorted.

        The metadata of a joined row comes from its interval with the earliest
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. If several of them
        have this :attr:`~vassi.tabular_intervals.IntervalTableBase.start`, the first
        one in the table is used.

        Args:
            group_by: Names of the columns that identify a group. Each group is
                merged separately. Defaults to ``None``, which treats all rows
                as one group.
            condition: Names of metadata columns. Only intervals with equal
                values in these columns are joined. Defaults to ``None``, which
                compares only the boundaries.

        Returns:
            A new table whose intervals do not overlap within each group and
            each combination of ``condition`` values. Rows are ordered by the
            ``group_by`` columns, then by the ``condition`` columns, then by
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.

        Raises:
            KeyError: If a column in ``group_by`` or ``condition`` is not a
                column of this table.
            DTypeError: If a column in ``group_by`` or ``condition`` is neither
                integer (:class:`~vassi.columnar_store.dtype.IntDType`) nor
                categorical (:class:`~vassi.columnar_store.dtype.CategoricalDType`),
                or has trailing dimensions.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import unsorted_interval_table
            >>> overlapping = unsorted_interval_table()
            >>> overlapping
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.0 │   1.0 │
            │   5.0 │   6.5 │
            │   0.5 │   2.0 │
            └───────┴───────┘
            >>> merged = overlapping.merge()
            >>> merged
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.0 │   2.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘

        Warning:
            Without ``group_by``, all rows form one group. Overlapping
            intervals of different animals are then joined into one row. Pass
            the columns that identify the animal, for example
            ``group_by=["group", "actor"]``.
        """
        ...
    def clip(
        self,
        bounds: tuple[float, float] | IntervalTable,
        group_by: list[str] | None = None,
    ) -> IntervalTable:
        """Limit intervals to the given bounds.

        Parts of an interval that lie outside the bounds are cut off. Intervals
        completely outside are dropped, and those completely inside stay
        unchanged. The bounds include both endpoints. An interval that only
        touches a bound is kept, with equal
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
        :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`. For example,
        ``[0.5, 1.0]`` clipped to ``(1.0, 2.0)`` becomes ``[1.0, 1.0]``. The
        metadata of the remaining rows does not change.

        Args:
            bounds: Either a ``(start, stop)`` tuple for all rows, or another
                interval table of the same type with one row of bounds per
                group. Rows of a group without bounds are dropped. The bounds
                are floats for :class:`~vassi.tabular_intervals.IntervalTable` and
                integers for
                :class:`~vassi.tabular_intervals.QuantizedIntervalTable`.
            group_by: Names of the columns that identify a group. Required when
                ``bounds`` is a table, to find the bounds of each row. With a
                tuple, they only set the order of the result. Defaults to
                ``None``.

        Returns:
            A new table with the clipped intervals, ordered by the ``group_by``
            columns, then by
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.

        Raises:
            ValueError: If the tuple has ``start > stop`` or contains ``NaN``.
            ValueError: If ``bounds`` is a table and ``group_by`` is not given,
                two of its rows belong to the same group, or a group column
                does not have the same element type and categories as in this
                table.
            KeyError: If a column in ``group_by`` is not a column of this table
                or of ``bounds``.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
            >>> clipped = table.clip((0.75, 4.0))
            >>> clipped
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │  0.75 │   1.0 │
            │   2.0 │   3.0 │
            └───────┴───────┘
        """
        ...
    def select_mask(self, mask: NDArray[np.bool_]) -> IntervalTable:
        """Return a new table with the rows where ``mask`` is ``True``.

        Args:
            mask: Boolean array of length ``len(table)``.

        Returns:
            A new table with the selected rows, in their original order.

        Raises:
            ValueError: If ``len(mask) != len(table)``.
            TypeError: If ``mask`` is not a 1-D numpy array of booleans, for
                example a list.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
            >>> selected = table.select_mask(table.start >= 2.0)
            >>> selected
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    def select_indices(self, indices: NDArray[np.int64]) -> IntervalTable:
        """Return a new table with the rows at the given indices.

        Indices can have any order and can be repeated.

        Args:
            indices: One-dimensional array of row indices, each in
                ``[0, len(table))``. The element type is
                :class:`np.int64 <numpy.int64>`,
                :class:`np.uint64 <numpy.uint64>` or
                :class:`np.uintp <numpy.uintp>`. The unsigned types are faster,
                because :class:`np.int64 <numpy.int64>` indices are checked for
                negative values.

        Returns:
            A new table with the selected rows, in the order of ``indices``.

        Raises:
            ValueError: If any index is out of bounds or negative.
            TypeError: If ``indices`` is a numpy array of an element type other
                than :class:`np.int64 <numpy.int64>`,
                :class:`np.uint64 <numpy.uint64>`, or
                :class:`np.uintp <numpy.uintp>`.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
            >>> selected = table.select_indices(np.array([2, 0]))
            >>> selected
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   5.0 │   6.5 │
            │   0.5 │   1.0 │
            └───────┴───────┘
        """
        ...
    def select_metadata_columns(self, keys: list[str]) -> IntervalTable:
        """Return a new table with only the named metadata columns.

        The boundary columns :attr:`~vassi.tabular_intervals.IntervalTableBase.start`
        and :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` are always kept.
        Pass an empty list to drop all metadata columns.

        Args:
            keys: Names of the metadata columns to keep. Each must exist in
                :attr:`~vassi.tabular_intervals.IntervalTableBase.columns`.

        Returns:
            A new table with all rows and the selected columns.

        Raises:
            KeyError: If any name in ``keys`` is not a column of this table.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table = table.with_column("id", np.array([10, 20, 30]))
            >>> table = table.with_column("label", np.array([0, 1, 0]))
            >>> table.select_metadata_columns(["label"]).columns
            ['start', 'stop', 'label']
        """
        ...
    def slice(self, start: int, stop: int) -> IntervalTable:
        """Return a new table with a contiguous range of rows.

        The range is a :term:`half-open interval <Half-open interval>`, in
        which row ``start`` is included and row ``stop`` is excluded, as in
        ``range(start, stop)``. Rows are counted from 0. The result is the same
        as that of :meth:`~vassi.tabular_intervals.IntervalTable.select_ranges` with
        a single ``(start, stop)`` tuple. Use
        :meth:`~vassi.tabular_intervals.IntervalTable.select_ranges` to select two or
        more separate ranges.

        Args:
            start: First row index of the range. Must satisfy
                ``0 <= start <= stop``.
            stop: First row index after the range. Must satisfy
                ``stop <= len(table)``.

        Returns:
            A new table with the rows ``[start, stop)``, in their original
            order.

        Raises:
            ValueError: If a value is negative, ``start > stop`` or
                ``stop > len(table)``.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
            >>> sliced = table.slice(0, 2)
            >>> sliced
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            └───────┴───────┘
        """
        ...
    def select_ranges(self, ranges: list[tuple[int, int]]) -> IntervalTable:
        """Return a new table with the rows of several ranges.

        Each range is a :term:`half-open interval <Half-open interval>`
        ``[start, stop)`` of row indices, in which ``start`` is included and
        ``stop`` is excluded. Ranges may overlap. A row in two ranges appears
        twice.

        Args:
            ranges: List of ``(start, stop)`` integer tuples with
                ``0 <= start <= stop <= len(table)``.

        Returns:
            A new table with the rows of all ranges, in the order of
            ``ranges``.

        Raises:
            ValueError: If any range has a negative value, ``start > stop`` or
                ``stop > len(table)``.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
            >>> picked = table.select_ranges([(0, 1), (2, 3)])
            >>> picked
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
        """
        ...
    def partition_by(
        self, keys: list[str]
    ) -> list[tuple[tuple[int | str, ...], IntervalTable]]:
        """Split the table by group columns.

        Each unique combination of values in the ``keys`` columns gives one
        table. The tables are in ascending order of these values, compared
        column by column in the order of ``keys``. Categorical columns follow
        the order of their categories. For a table that is already sorted by
        these columns,
        :meth:`~vassi.tabular_intervals.IntervalTable.partition_by_sorted` is faster.

        Args:
            keys: Names of one or more integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) or categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`) columns. A
                float column cannot identify a group. An empty list gives one
                group with the whole table.

        Returns:
            A list of ``(group_key, sub_table)`` pairs. ``group_key`` is a
            tuple with the values of the ``keys`` columns, in the same order as
            ``keys``. ``sub_table`` is a new interval table with the rows of
            this group.

        Raises:
            KeyError: If any name in ``keys`` is not a column of this table.
            DTypeError: If a column in ``keys`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> labeled = float_interval_table().with_column("label", np.array([1, 0, 1]))
            >>> labeled
            IntervalTable: 3 rows x 3 columns
            ┌───────┬───────┬───────┐
            │ start │  stop │ label │
            │ ---   │ ---   │ ---   │
            │ float │ float │   int │
            ╞═══════╪═══════╪═══════╡
            │   0.5 │   1.0 │     1 │
            │   2.0 │   3.0 │     0 │
            │   5.0 │   6.5 │     1 │
            └───────┴───────┴───────┘
            >>> key, sub = labeled.partition_by(["label"])[0]
            >>> sub
            IntervalTable: 1 rows x 3 columns
            ┌───────┬───────┬───────┐
            │ start │  stop │ label │
            │ ---   │ ---   │ ---   │
            │ float │ float │   int │
            ╞═══════╪═══════╪═══════╡
            │   2.0 │   3.0 │     0 │
            └───────┴───────┴───────┘
        """
        ...
    def partition_by_sorted(
        self, keys: list[str]
    ) -> list[tuple[tuple[int | str, ...], IntervalTable]]:
        """Split a sorted table by group columns.

        This method is faster than
        :meth:`~vassi.tabular_intervals.IntervalTable.partition_by` because it goes
        through the table once and starts a new group each time the values in
        the ``keys`` columns change. The rows of each group must be next to
        each other, as after ``sort(group_by=keys)``.

        Args:
            keys: Names of one or more integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) or categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`) columns. A
                float column cannot identify a group. An empty list gives one
                group with the whole table.

        Returns:
            A list of ``(group_key, sub_table)`` pairs as from
            :meth:`~vassi.tabular_intervals.IntervalTable.partition_by`, in the order
            in which the groups appear in this table.

        Raises:
            KeyError: If any name in ``keys`` is not a column of this table.
            DTypeError: If a column in ``keys`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.
            ValueError: If rows with the same key are not next to each other.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> labeled = (
            ...     float_interval_table()
            ...     .select_indices(np.array([0, 2, 1]))
            ...     .with_column("label", np.array([0, 0, 1]))
            ... )
            >>> key, sub = labeled.partition_by_sorted(["label"])[0]
            >>> sub
            IntervalTable: 2 rows x 3 columns
            ┌───────┬───────┬───────┐
            │ start │  stop │ label │
            │ ---   │ ---   │ ---   │
            │ float │ float │   int │
            ╞═══════╪═══════╪═══════╡
            │   0.5 │   1.0 │     0 │
            │   5.0 │   6.5 │     0 │
            └───────┴───────┴───────┘
        """
        ...
    @staticmethod
    def concatenate(tables: list[IntervalTable]) -> IntervalTable:
        """Join multiple tables of the same type into one.

        All tables must have the same column names, element types and trailing
        dimensions. Categorical columns must also have the same categories in
        the same order.

        Args:
            tables: List of interval tables of the class that this method is
                called on. Must not be empty.

        Returns:
            A new interval table with the rows of all tables, in the order
            given.

        Raises:
            ValueError: If ``tables`` is empty.
            ValueError: If the tables differ in their column names, element
                types, trailing dimensions or categories.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> from vassi.tabular_intervals import IntervalTable
            >>> table = float_interval_table()
            >>> IntervalTable.concatenate([
            ...     table.with_column("value", np.repeat(1, len(table))),
            ...     table.with_column("value", np.repeat(2, len(table))),
            ... ])
            IntervalTable: 6 rows x 3 columns
            ┌───────┬───────┬───────┐
            │ start │  stop │ value │
            │ ---   │ ---   │ ---   │
            │ float │ float │   int │
            ╞═══════╪═══════╪═══════╡
            │   0.5 │   1.0 │     1 │
            │   2.0 │   3.0 │     1 │
            │   5.0 │   6.5 │     1 │
            │   0.5 │   1.0 │     2 │
            │   2.0 │   3.0 │     2 │
            │   5.0 │   6.5 │     2 │
            └───────┴───────┴───────┘
        """
        ...
    def quantize(
        self, factor: float | None = None
    ) -> tuple[QuantizedIntervalTable, float]:
        """Convert float boundaries to integer boundaries.

        Divides each boundary by ``factor``. Every quotient must be a whole
        number, which becomes the integer boundary. A deviation of up to
        ``1e-9`` plus the float rounding of the quotient is accepted. Larger
        deviations raise an error.
        :meth:`QuantizedIntervalTable.dequantize <vassi.tabular_intervals.QuantizedIntervalTable.dequantize>`
        is the inverse operation and multiplies by the same factor.

        When ``factor`` is ``None``, it is inferred from the data. If all
        boundaries are whole numbers or the table is empty, the factor is
        ``1.0``. Otherwise each boundary is read as a fraction with a
        denominator of at most 10 million, and the factor is one over the least
        common denominator, for example ``0.5`` for ``1.5`` and ``4.5``.

        The inferred factor can differ from the :term:`timestep <Timestep>` of
        a trajectory, the time between two adjacent timestamps. Rounded times
        have a common step too, for example ``0.01`` for ``1.53`` and ``2.87``.
        If the integer boundaries should be timestamps of a trajectory, pass
        its timestep as ``factor``.

        Args:
            factor: Step of the integer grid, in the unit of the boundaries,
                for example the timestep in seconds. A boundary smaller than
                ``1e-9`` steps becomes ``0``. Defaults to ``None``, which
                infers the factor.

        Returns:
            A pair ``(quantized, factor)``. ``quantized`` is a
            :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with the integer
            boundaries and the metadata columns of this table. ``factor`` is
            the factor that was used.

        Raises:
            ValueError: If ``factor`` is not positive and finite.
            ValueError: If any boundary is not a multiple of ``factor`` within
                the tolerance, or if ``factor`` is ``None`` and the boundaries
                do not have a common step.
            ValueError: If any boundary divided by ``factor`` does not fit in
                :class:`np.int64 <numpy.int64>`.
            ValueError: If any boundary is ``+inf`` or ``-inf``.
            DTypeError: If a metadata column has trailing dimensions.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import float_interval_table
            >>> table = float_interval_table()
            >>> table
            IntervalTable: 3 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.5 │   1.0 │
            │   2.0 │   3.0 │
            │   5.0 │   6.5 │
            └───────┴───────┘
            >>> quantized, factor = table.quantize()
            >>> quantized
            QuantizedIntervalTable: 3 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     1 │    2 │
            │     4 │    6 │
            │    10 │   13 │
            └───────┴──────┘
        """
        ...

class QuantizedIntervalTable(IntervalTableBase[int]):
    """Immutable table of intervals with :class:`np.int64 <numpy.int64>`
    boundaries.

    Each row is an :term:`interval <Interval>` ``[start, stop]`` on a fixed
    time grid and includes both endpoints. The boundaries are typically
    :term:`timestamp <Timestamp>` indices, the positions on the time axis of a
    series.

    Only this class has the operations that need integer boundaries.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.densify` fills the gaps
    between intervals with new rows.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.resolve` keeps one
    interval per timestamp, chosen by the values of a priority column.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.aggregate` joins intervals
    into :term:`bouts <Bout>`, sequences of intervals separated by short gaps.
    To convert back to continuous time, call
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.dequantize` with the
    factor that
    :meth:`IntervalTable.quantize <vassi.tabular_intervals.IntervalTable.quantize>`
    returned.

    The other methods (sorting, partitioning, selecting rows, attaching
    metadata columns, reading and writing files) work as on
    :class:`~vassi.tabular_intervals.IntervalTable` and are documented there and on
    :class:`~vassi.tabular_intervals.IntervalTableBase`.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.merge` differs and also
    joins adjacent intervals.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.clip` takes integer
    bounds.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import CategoricalDType
        >>> from vassi.columnar_store.store import ColumnBuffer
        >>> from vassi.tabular_intervals import QuantizedIntervalTable
        >>> table = QuantizedIntervalTable(
        ...     np.array([0, 10, 25, 40]), np.array([5, 20, 30, 50])
        ... )
        >>> buf = ColumnBuffer(CategoricalDType(["g1", "g2"]), (len(table),))
        >>> buf.extend(buf.dtype.encode_array(np.array(["g1", "g2", "g1", "g2"])))
        >>> table = table.with_column("id", np.array([10, 20, 30, 40]))
        >>> table.with_column("group", buf.into_column())
        QuantizedIntervalTable: 4 rows x 4 columns
        ┌───────┬──────┬────────┬─────┐
        │ start │ stop │ group  │  id │
        │ ---   │ ---  │ ---    │ --- │
        │   int │  int │ cat[2] │ int │
        ╞═══════╪══════╪════════╪═════╡
        │     0 │    5 │ g1     │  10 │
        │    10 │   20 │ g2     │  20 │
        │    25 │   30 │ g1     │  30 │
        │    40 │   50 │ g2     │  40 │
        └───────┴──────┴────────┴─────┘
    """
    def __init__(self, start: NDArray[np.int64], stop: NDArray[np.int64]) -> None:
        """Build a quantized interval table from start and stop arrays.

        Each row ``i`` is the interval ``[start[i], stop[i]]`` on the integer
        grid. The constructor checks that ``start <= stop`` in every row. To
        check that the intervals do not overlap, call
        :meth:`~vassi.tabular_intervals.IntervalTableBase.check` on the new table.

        Args:
            start: A :class:`np.int64 <numpy.int64>` array of interval start
                times.
            stop: A :class:`np.int64 <numpy.int64>` array of interval stop
                times. Must have the same length as ``start``.

        Raises:
            TypeError: If ``start`` or ``stop`` is not a 1-D numpy array of
                element type :class:`np.int64 <numpy.int64>`. Pass a float
                array to :class:`~vassi.tabular_intervals.IntervalTable` instead,
                then call :meth:`~vassi.tabular_intervals.IntervalTable.quantize`,
                which returns the quantized table and its factor.
            ValueError: If ``start`` and ``stop`` have different lengths, or
                any ``start[i] > stop[i]``.

        Example:
            >>> import numpy as np
            >>> from vassi.tabular_intervals import QuantizedIntervalTable
            >>> QuantizedIntervalTable(np.array([0, 10, 25, 40]), np.array([5, 20, 30, 50]))
            QuantizedIntervalTable: 4 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │    5 │
            │    10 │   20 │
            │    25 │   30 │
            │    40 │   50 │
            └───────┴──────┘
        """
        ...
    @staticmethod
    def from_view(view: CollectionView) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.from_view`, requiring :class:`np.int64 <numpy.int64>` ``start`` and ``stop`` columns."""
        ...
    @staticmethod
    def from_file(
        path: Path | str, *, mmap_threshold: int | None = 0
    ) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.from_file`, reading integer boundaries."""
        ...
    @staticmethod
    def from_csv(path: Path | str, schema: Schema) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.from_csv`, parsing integer boundaries."""
        ...
    def with_column(
        self, name: str, data: NDArray[np.float64] | NDArray[np.int64] | Column
    ) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.with_column`, on integer boundaries."""
        ...
    def sort(self, group_by: list[str] | None = None) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.sort`, on integer boundaries."""
        ...
    def with_sorted_start(self) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.with_sorted_start`, on integer boundaries."""
        ...
    def merge(
        self,
        group_by: list[str] | None = None,
        condition: list[str] | None = None,
    ) -> QuantizedIntervalTable:
        """Join overlapping and adjacent intervals into one row.

        Intervals overlap if they share a timestamp. ``[0, 5]`` and ``[5, 10]``
        both contain ``5``. They are adjacent if no timestamp lies between
        them, as for ``[0, 5]`` and ``[6, 10]``. The intervals are compared in
        the order of :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. An
        interval is joined to the previous ones if
        ``start - furthest_stop <= 1``, where ``furthest_stop`` is their
        furthest :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`. The joined
        row spans ``[min(start), max(stop)]``. The table does not need to be
        sorted.

        The metadata of a joined row comes from its interval with the earliest
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. If several of them
        have this :attr:`~vassi.tabular_intervals.IntervalTableBase.start`, the first
        one in the table is used.

        Args:
            group_by: Names of the columns that identify a group. Each group is
                merged separately. Defaults to ``None``, which treats all rows
                as one group.
            condition: Names of metadata columns. Only intervals with equal
                values in these columns are joined. Defaults to ``None``, which
                compares only the boundaries.

        Returns:
            A new table whose intervals do not overlap and are not adjacent
            within each group and each combination of ``condition`` values.
            Rows are ordered by the ``group_by`` columns, then by the
            ``condition`` columns, then by
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.

        Raises:
            KeyError: If a column in ``group_by`` or ``condition`` is not a
                column of this table.
            DTypeError: If a column in ``group_by`` or ``condition`` is neither
                integer (:class:`~vassi.columnar_store.dtype.IntDType`) nor
                categorical (:class:`~vassi.columnar_store.dtype.CategoricalDType`),
                or has trailing dimensions.

        Note:
            :meth:`IntervalTable.merge <vassi.tabular_intervals.IntervalTable.merge>`
            does not join adjacent intervals. With float boundaries, two
            intervals must overlap or share a boundary, and ``[0.0, 5.0]`` and
            ``[6.0, 10.0]`` stay separate.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import (
            ...     unsorted_quantized_interval_table,
            ... )
            >>> overlapping = unsorted_quantized_interval_table()
            >>> overlapping
            QuantizedIntervalTable: 3 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │    5 │
            │    11 │   20 │
            │     6 │   10 │
            └───────┴──────┘
            >>> merged = overlapping.merge()
            >>> merged
            QuantizedIntervalTable: 1 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │   20 │
            └───────┴──────┘

        Warning:
            Without ``group_by``, all rows form one group. Overlapping
            intervals of different animals are then joined into one row. Pass
            the columns that identify the animal, for example
            ``group_by=["group", "actor"]``.
        """
        ...
    def clip(
        self,
        bounds: tuple[int, int] | QuantizedIntervalTable,
        group_by: list[str] | None = None,
    ) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.clip`, with integer bounds.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import quantized_interval_table
            >>> quantized_interval_table().clip((3, 28))
            QuantizedIntervalTable: 3 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     3 │    5 │
            │    10 │   20 │
            │    25 │   28 │
            └───────┴──────┘
        """
        ...
    def select_mask(self, mask: NDArray[np.bool_]) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.select_mask`, on integer boundaries."""
        ...
    def select_indices(self, indices: NDArray[np.int64]) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.select_indices`, on integer boundaries."""
        ...
    def select_metadata_columns(self, keys: list[str]) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.select_metadata_columns`, keeping the integer boundary columns."""
        ...
    def slice(self, start: int, stop: int) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.slice`, on integer boundaries."""
        ...
    def select_ranges(self, ranges: list[tuple[int, int]]) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.select_ranges`, on integer boundaries."""
        ...
    def densify(
        self,
        group_by: list[str] | None = None,
        *,
        within: tuple[int, int] | QuantizedIntervalTable | None = None,
        defaults: dict[str, int | float | str] | None = None,
    ) -> QuantizedIntervalTable:
        """Fill the gaps between intervals with new rows.

        Within each group, every timestamp between the first
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and the last
        :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` is then in exactly
        one interval. The new rows span the gaps, and their metadata comes from
        ``defaults``. The table does not need to be sorted, but its intervals
        must not overlap within a group.

        With ``within``, intervals are first clipped to the bounds as by
        :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.clip`, and the result
        covers every timestamp from the first to the last bound. The groups in
        the result depend on the form of ``within``:

        - A tuple with ``group_by``: the groups with at least one interval
          partly or completely inside the bounds.
        - A tuple without ``group_by``: the whole table, as one group. If the
          table is empty or all intervals lie outside the bounds, the result is
          one new row that spans the bounds.
        - A table: the groups that have a row of bounds. A group without
          intervals inside its bounds, or one that does not occur in this
          table, gets one new row that spans the bounds. A group without bounds
          is dropped.

        Args:
            group_by: Names of the columns that identify a group. Each group is
                filled separately, and its new rows have the values of the
                group in these columns. Defaults to ``None``, which treats all
                rows as one group.
            within: Bounds to fill, with both endpoints included. Either a
                ``(start, stop)`` integer tuple for all groups, or another
                :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row
                of bounds per group, matched by ``group_by``. Defaults to
                ``None``, which fills each group from its first
                :attr:`~vassi.tabular_intervals.IntervalTableBase.start` to its last
                :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`.
            defaults: Metadata of the new rows, by column name. Required for
                every metadata column that is not in ``group_by``, even if the
                table does not have gaps. Use a ``float`` for a float column
                (``0.0``, because ``0`` raises an error) and the category label
                for a categorical column. Defaults to ``None``, the same as
                ``{}``.

        Returns:
            A new :class:`~vassi.tabular_intervals.QuantizedIntervalTable` without
            gaps inside each group, ordered by the ``group_by`` columns, then
            by :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.

        Raises:
            ValueError: If two intervals overlap within a group. Two intervals
                that share a timestamp overlap. With ``within``, the intervals
                are checked after they are clipped.
            ValueError: If a default is missing for a metadata column, or a
                default is not a category of its categorical column.
            ValueError: If ``within`` is a tuple with ``start > stop``.
            ValueError: If ``within`` is a table and ``group_by`` is not given,
                two of its rows belong to the same group, or a group column
                does not have the same element type and categories as in this
                table.
            TypeError: If the type of a default does not match the element type
                of its column.
            KeyError: If a column in ``group_by`` is not a column of this table
                or of ``within``.
            KeyError: If a key of ``defaults`` is not a column of this table.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.
            DTypeError: If any metadata column has trailing dimensions.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import quantized_interval_table
            >>> table = quantized_interval_table().slice(0, 2)
            >>> table
            QuantizedIntervalTable: 2 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │    5 │
            │    10 │   20 │
            └───────┴──────┘
            >>> dense = table.densify(defaults={})
            >>> dense
            QuantizedIntervalTable: 3 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │    5 │
            │     6 │    9 │
            │    10 │   20 │
            └───────┴──────┘
        """
        ...
    def resolve(
        self,
        priority_col: str,
        *,
        priority_order: Literal["higher", "lower"] = "higher",
        group_by: list[str] | None = None,
        drop_partial: bool = False,
    ) -> QuantizedIntervalTable:
        """Keep one interval per timestamp, chosen by priority.

        At every timestamp, the interval with the highest (or lowest) value of
        ``priority_col`` is kept. If the values are equal, the interval in the
        later row of the table is kept. An interval keeps the timestamps at
        which it has priority. If it loses timestamps in its middle, it is
        split into several rows. Use this method when two annotators or two
        classifiers disagree about the same timestamps.

        Adjacent intervals of the result are joined into one row if they have
        the same value in every metadata column, even if they come from
        different input rows. For example, ``[0, 5]`` and ``[6, 9]`` with equal
        metadata give ``[0, 9]``. To keep input rows apart, add a column with a
        different value per row. With ``drop_partial=True``, rows are not
        joined.

        The result is not in chronological order. Rows are ordered by group
        first, in ascending order, and within a group by their metadata values,
        column by column in alphabetical order of the column names. Negative
        values of a float column come first, in descending order. Rows with
        equal metadata are ordered by
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. With
        ``drop_partial=True``, they keep their order in this table. Call
        :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.sort` with the same
        ``group_by`` to order each group by
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.

        Args:
            priority_col: Name of a numeric column
                (:class:`np.int64 <numpy.int64>` or
                :class:`np.float64 <numpy.float64>`) with the priority of each
                interval. Must not contain ``NaN``.
            priority_order: Either ``"higher"`` (default), which gives priority
                to the largest value, or ``"lower"``, which gives it to the
                smallest.
            group_by: Names of the columns that identify a group. Each group is
                resolved separately. Defaults to ``None``, which treats all
                rows as one group.
            drop_partial: When ``True``, an interval that loses any timestamp
                to another interval is dropped completely. Defaults to
                ``False``, which keeps the rest of it.

        Returns:
            A new :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with the
            same columns, whose intervals do not overlap within each group.

        Raises:
            ValueError: If ``priority_col`` is not numeric, or if
                ``priority_order`` is neither ``"higher"`` nor ``"lower"``.
            ValueError: If ``priority_col`` contains ``NaN``. The message names
                the first row with ``NaN``.
            KeyError: If ``priority_col`` or a column in ``group_by`` is not a
                column of this table.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.
            DTypeError: If any metadata column has trailing dimensions.

        Example:
            >>> import numpy as np
            >>> from vassi.tabular_intervals import QuantizedIntervalTable
            >>> table = QuantizedIntervalTable(
            ...     np.array([0, 3, 8, 12]), np.array([9, 5, 12, 15])
            ... )
            >>> table = table.with_column("annotator", np.array([1, 2, 1, 2]))
            >>> table = table.with_column("priority", np.array([5, 9, 5, 5]))
            >>> table.resolve("priority")
            QuantizedIntervalTable: 4 rows x 4 columns
            ┌───────┬──────┬───────────┬──────────┐
            │ start │ stop │ annotator │ priority │
            │ ---   │ ---  │ ---       │ ---      │
            │   int │  int │       int │      int │
            ╞═══════╪══════╪═══════════╪══════════╡
            │     0 │    2 │         1 │        5 │
            │     6 │   11 │         1 │        5 │
            │    12 │   15 │         2 │        5 │
            │     3 │    5 │         2 │        9 │
            └───────┴──────┴───────────┴──────────┘

            The interval ``[3, 5]`` has the highest priority and splits
            ``[0, 9]`` into ``[0, 2]`` and ``[6, 9]``. The second part and
            ``[8, 12]`` have the same metadata and are joined into ``[6, 11]``.
            At timestamp 12 the priorities are equal, and the later row is
            kept.

        Warning:
            Without ``group_by``, all rows form one group. At a timestamp with
            intervals of several animals, only one of them is then kept. Pass
            the columns that identify the animal, for example
            ``group_by=["group", "actor"]``.
        """
        ...
    def aggregate(
        self,
        max_gap: int,
        group_by: list[str] | None = None,
        *,
        background: tuple[str, int | float | str] | None = None,
    ) -> tuple[QuantizedIntervalTable, QuantizedIntervalTable]:
        """Group intervals separated by short gaps into bouts.

        A :term:`bout <Bout>` is a sequence of intervals with only short gaps
        between them. The intervals are compared in the order of
        :attr:`~vassi.tabular_intervals.IntervalTableBase.start`. An interval joins
        the current bout if at most ``max_gap`` timestamps lie between the
        furthest :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` of the bout
        and the :attr:`~vassi.tabular_intervals.IntervalTableBase.start` of the
        interval (``start - furthest_stop - 1 <= max_gap``). Otherwise it
        starts a new bout.

        ``start - furthest_stop - 1`` is negative for an interval that starts
        at or before the furthest
        :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`. A negative
        ``max_gap`` therefore requires an overlap. Only the start of the
        interval is compared. An interval inside an earlier one joins the same
        bout if it starts early enough, and starts a new bout otherwise.

        Args:
            max_gap: Largest number of timestamps between a bout and an
                interval that joins it. With ``0``, an interval joins if no
                timestamp lies between them, and with ``1`` also if a single
                timestamp does. With ``-k``, an interval joins if
                ``start <= furthest_stop - k + 1``. For ``-1``, any overlap is
                enough. For ``-3``, the interval must start at or before
                ``furthest_stop - 2``.
            group_by: Names of the columns that identify a group. Each group is
                aggregated separately. Defaults to ``None``, which treats all
                rows as one group.
            background: Optional ``(column_name, value)`` pair. Intervals with
                this value, for example those of the background category of
                behavior annotations, are left out of the bouts. Their
                timestamps count as part of a gap. On a categorical column,
                ``value`` is the category label. Defaults to ``None``, which
                uses every interval.

        Returns:
            A pair ``(bouts, intervals_with_ids)``. ``bouts`` is a new
            :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with one row per
            bout, from its earliest
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start` to its furthest
            :attr:`~vassi.tabular_intervals.IntervalTableBase.stop`, with the
            ``group_by`` columns and ``bout_id``. Other metadata columns are
            left out. Rows are ordered by group, then by
            :attr:`~vassi.tabular_intervals.IntervalTableBase.start`.
            ``intervals_with_ids`` is this table, in its row order, with an
            additional ``bout_id`` column (:class:`np.int64 <numpy.int64>`)
            that gives the bout of each interval, or ``-1`` for an interval
            left out by ``background``. Both tables number the bouts from zero
            within each group. The same ``bout_id`` occurs in several groups,
            and only the group and the ``bout_id`` together identify a bout.

        Raises:
            KeyError: If a column in ``group_by`` or the ``background`` column
                is not a column of this table.
            DTypeError: If a column in ``group_by`` is neither integer
                (:class:`~vassi.columnar_store.dtype.IntDType`) nor categorical
                (:class:`~vassi.columnar_store.dtype.CategoricalDType`), or has
                trailing dimensions.
            ValueError: If the ``background`` value is not a category of its
                categorical column.
            TypeError: If the type of the ``background`` value does not match
                its column. A float column needs a ``float``.
            ValueError: If this table already has a ``bout_id`` column.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import quantized_interval_table
            >>> table = quantized_interval_table().slice(0, 3)
            >>> table
            QuantizedIntervalTable: 3 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │    5 │
            │    10 │   20 │
            │    25 │   30 │
            └───────┴──────┘
            >>> bouts, _ = table.aggregate(max_gap=5)
            >>> bouts
            QuantizedIntervalTable: 1 rows x 3 columns
            ┌───────┬──────┬─────────┐
            │ start │ stop │ bout_id │
            │ ---   │ ---  │ ---     │
            │   int │  int │     int │
            ╞═══════╪══════╪═════════╡
            │     0 │   30 │       0 │
            └───────┴──────┴─────────┘

        Warning:
            Without ``group_by``, all rows form one group. Intervals of
            different animals can then be in the same bout. Pass the columns
            that identify the animal, for example
            ``group_by=["group", "actor"]``.
        """
        ...
    def partition_by(
        self, keys: list[str]
    ) -> list[tuple[tuple[int | str, ...], QuantizedIntervalTable]]:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.partition_by`, splitting a table with integer boundaries."""
        ...
    def partition_by_sorted(
        self, keys: list[str]
    ) -> list[tuple[tuple[int | str, ...], QuantizedIntervalTable]]:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.partition_by_sorted`, splitting a sorted table with integer boundaries."""
        ...
    @staticmethod
    def concatenate(tables: list[QuantizedIntervalTable]) -> QuantizedIntervalTable:
        """The :class:`~vassi.tabular_intervals.QuantizedIntervalTable` counterpart of :meth:`~vassi.tabular_intervals.IntervalTable.concatenate`, joining tables with integer boundaries."""
        ...
    def dequantize(self, factor: float) -> IntervalTable:
        """Convert integer boundaries back to float boundaries.

        Multiplies each boundary by ``factor``. With the ``factor`` that
        :meth:`IntervalTable.quantize <vassi.tabular_intervals.IntervalTable.quantize>`
        returned, the result has the original times, up to float rounding.

        Args:
            factor: Positive number by which
                :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
                :attr:`~vassi.tabular_intervals.IntervalTableBase.stop` are
                multiplied. A factor that differs from the one used in the
                quantization gives other times without an error.

        Returns:
            A new :class:`~vassi.tabular_intervals.IntervalTable` with the float
            boundaries and the metadata columns of this table.

        Raises:
            ValueError: If ``factor`` is not positive and finite.
            DTypeError: If a metadata column has trailing dimensions.

        Example:
            >>> from vassi.doc_fixtures.tabular_intervals import quantized_interval_table
            >>> table = quantized_interval_table().slice(0, 2)
            >>> table
            QuantizedIntervalTable: 2 rows x 2 columns
            ┌───────┬──────┐
            │ start │ stop │
            │ ---   │ ---  │
            │   int │  int │
            ╞═══════╪══════╡
            │     0 │    5 │
            │    10 │   20 │
            └───────┴──────┘
            >>> floats = table.dequantize(0.5)
            >>> floats
            IntervalTable: 2 rows x 2 columns
            ┌───────┬───────┐
            │ start │  stop │
            │ ---   │ ---   │
            │ float │ float │
            ╞═══════╪═══════╡
            │   0.0 │   2.5 │
            │   5.0 │  10.0 │
            └───────┴───────┘
        """
        ...
