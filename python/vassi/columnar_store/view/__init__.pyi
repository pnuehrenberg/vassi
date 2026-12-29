"""Select rows of a store with a :class:`CollectionView` and read a single row as a :class:`Row`."""

from collections.abc import Iterator
from typing import override

import numpy as np
from numpy.typing import NDArray

from .. import Schema
from ..store import DataStore

class CollectionView:
    """Immutable view of selected rows of a :class:`~vassi.columnar_store.store.DataStore`.

    A view refers to a :term:`DataStore`, the immutable container for tabular data, and
    to a selection of its rows. It has the same columns as the store. The
    methods :meth:`~vassi.columnar_store.view.CollectionView.slice`, :meth:`~vassi.columnar_store.view.CollectionView.select_indices`, :meth:`~vassi.columnar_store.view.CollectionView.select_mask`, :meth:`~vassi.columnar_store.view.CollectionView.select_ranges`, :meth:`~vassi.columnar_store.view.CollectionView.select_composed`
    and :meth:`~vassi.columnar_store.view.CollectionView.select_columns` return a new view and do not copy the data of the
    columns. These methods can be applied one after the other. Views can be
    used by several threads.

    Read the values of a column with :meth:`~vassi.columnar_store.view.CollectionView.column` and a single row with :meth:`~vassi.columnar_store.view.CollectionView.row`.
    :meth:`~vassi.columnar_store.view.CollectionView.partition_by` and :meth:`~vassi.columnar_store.view.CollectionView.partition_by_sorted` split the view into one view per group
    of rows. :meth:`~vassi.columnar_store.view.CollectionView.to_store` creates a :class:`~vassi.columnar_store.store.DataStore` with the selected rows.

    ``len(view)`` returns the number of selected rows. A loop over the view
    gives a :class:`~vassi.columnar_store.view.Row` for each selected row, in the order of the view.

    ``print(view)`` shows ``CollectionView(len=..., keys=[...])`` with the number
    of rows and the names of the columns.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store import Schema
        >>> from vassi.columnar_store.store import DataStore
        >>> schema = Schema().column("timestamp", int, None).column("x", float, None)
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("timestamp", np.arange(10, dtype=np.int64))
        ...     .with_column("x", np.linspace(0.0, 9.0, 10))
        ... )
        >>> view = store.as_view()
        >>> middle = view.slice(2, 7)
        >>> middle.column("timestamp")
        array([2, 3, 4, 5, 6])
    """

    def __init__(self, store: DataStore) -> None:
        """Create a view of all rows of a store.

        This is the same as :meth:`DataStore.as_view <vassi.columnar_store.store.DataStore.as_view>`.

        Args:
            store: Store to view.
        """
        ...

    # Accessors
    @property
    def schema(self) -> Schema:
        """Schema of the :class:`~vassi.columnar_store.store.DataStore` that the view refers to, without its extra metadata."""
        ...
    def keys(self) -> list[str]:
        """Return the sorted names of all columns with data.

        They are the same as those of the store. :meth:`~vassi.columnar_store.view.CollectionView.select_columns` returns a view
        with fewer columns.

        Returns:
            Column names in the order of :func:`sorted`, uppercase letters before
            lowercase ones.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view()
            >>> view.keys()
            ['timestamp', 'x']
            >>> view.select_columns(["timestamp"]).keys()
            ['timestamp']
        """
        ...
    def __len__(self) -> int: ...

    # Column access
    def column(
        self,
        key: str,
    ) -> NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]:
        """Return the values of one column as a read-only numpy array.

        If the selected rows are consecutive rows of the store, the array
        shares the memory of the store. Otherwise the rows are copied into a
        new array. In both cases the array is read-only (``writeable=False``),
        and an assignment to it raises :exc:`ValueError`.

        Args:
            key: Column name.

        Returns:
            A numpy array of shape ``(len(view), *trailing_shape)`` with the
            element type of the column.

        Raises:
            KeyError: If the view does not have a column with data under
                ``key``.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view().slice(2, 7)
            >>> view.column("timestamp")
            array([2, 3, 4, 5, 6])
        """
        ...

    # Sub-views
    def slice(self, start: int, stop: int) -> CollectionView:
        """Return a view of the rows from ``start`` to ``stop``.

        A :term:`slice` selects rows by their position. The positions are those in the
        :term:`logical row space <Logical row space>` of this view, which numbers its rows from 0 to
        ``len(view) - 1``, whatever their place in the store. The range
        includes ``start`` and excludes ``stop``, and has ``stop - start``
        rows. The data is not copied. :meth:`~vassi.columnar_store.view.CollectionView.select_ranges` with one ``(start, stop)``
        tuple does the same.

        Args:
            start: First row, inclusive.
            stop: Last row, exclusive.

        Returns:
            A new :class:`~vassi.columnar_store.view.CollectionView` of the rows ``[start, stop)``.

        Raises:
            ValueError: If ``start`` or ``stop`` is out of bounds for this
                view, or if ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view()
            >>> view
            CollectionView(len=10, keys=["timestamp", "x"])
            >>> view.slice(2, 7)
            CollectionView(len=5, keys=["timestamp", "x"])
        """
        ...
    def select_indices(
        self,
        indices: NDArray[np.int64],
    ) -> CollectionView:
        """Return a view of the rows at the given indices, in the given order.

        The indices are positions in the :term:`logical row space <Logical row space>` of this view, which
        numbers its rows from 0 to ``len(view) - 1``. An index can occur
        several times, and its row is then repeated.

        Args:
            indices: 1-D numpy array of row indices, each in
                ``[0, len(view))``. The element type can be :class:`np.int64 <numpy.int64>`, :class:`np.uint64 <numpy.uint64>`
                or :class:`np.uintp <numpy.uintp>`. An :class:`np.int64 <numpy.int64>` array takes longer, because it is
                checked for negative values.

        Returns:
            A new :class:`~vassi.columnar_store.view.CollectionView` with one row per entry in ``indices``.

        Raises:
            ValueError: If an index is negative, or greater than or equal to
                ``len(view)``.
            TypeError: If ``indices`` is a numpy array of another element type.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view()
            >>> view
            CollectionView(len=10, keys=["timestamp", "x"])
            >>> view.select_indices(np.array([5, 1, 8]))
            CollectionView(len=3, keys=["timestamp", "x"])
        """
        ...
    def select_mask(self, mask: NDArray[np.bool_]) -> CollectionView:
        """Return a view of the rows where ``mask`` is ``True``.

        The rows keep their order. If the selected rows are consecutive rows of
        the store, :meth:`~vassi.columnar_store.view.CollectionView.column` and :meth:`~vassi.columnar_store.view.CollectionView.to_store` do not copy them.

        Args:
            mask: Boolean numpy array with one entry per row of this view.

        Returns:
            A new :class:`~vassi.columnar_store.view.CollectionView` of the rows where ``mask`` is ``True``.

        Raises:
            ValueError: If the length of ``mask`` is not ``len(view)``.
            TypeError: If ``mask`` is not a 1-D numpy array of booleans, for
                example a list.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view(n=6)
            >>> view
            CollectionView(len=6, keys=["timestamp", "x"])
            >>> view.select_mask(np.array([True, False, True, False, True, False]))
            CollectionView(len=3, keys=["timestamp", "x"])
        """
        ...
    def select_ranges(
        self,
        ranges: list[tuple[int, int]],
    ) -> CollectionView:
        """Return a view of several ranges of rows, one after the other.

        Each range is a :term:`half-open interval <Half-open interval>` ``[start, stop)``, which includes
        ``start`` and excludes ``stop``. Both are positions in the
        :term:`logical row space <Logical row space>` of this view, which numbers its rows from 0 to
        ``len(view) - 1``. The rows follow the order in which the ranges are
        given. If ranges overlap, the rows that they share occur once per
        range.

        If the ranges overlap or are not in ascending order, :meth:`~vassi.columnar_store.view.CollectionView.relative_selector`
        returns one tuple per row for the new view.

        Args:
            ranges: List of ``(start, stop)`` tuples with
                ``0 <= start <= stop <= len(view)``.

        Returns:
            A new :class:`~vassi.columnar_store.view.CollectionView` with the rows of every range.

        Raises:
            ValueError: If a range exceeds ``len(view)``, starts below 0, or
                has ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view()
            >>> view
            CollectionView(len=10, keys=["timestamp", "x"])
            >>> view.select_ranges([(0, 2), (8, 10)])
            CollectionView(len=4, keys=["timestamp", "x"])
        """
        ...
    def select_composed(
        self,
        inner_views: list[list[tuple[int, int]]],
    ) -> CollectionView:
        """Return one view of the rows of several inner views.

        Each inner view is given as a list of ``(start, stop)`` tuples, the
        form in which :meth:`~vassi.columnar_store.view.CollectionView.relative_selector` returns it. The tuples are positions in
        the :term:`logical row space <Logical row space>` of this view, which numbers its rows from 0 to
        ``len(view) - 1``. The rows follow the order in which the inner views
        are given. If tuples overlap, within one inner view or between several,
        the rows that they share occur once per tuple.

        Use this method to create a view again from the view that contains it
        and a saved result of :meth:`~vassi.columnar_store.view.CollectionView.relative_selector`.

        Args:
            inner_views: One list of ``(start, stop)`` tuples per inner view,
                with ``0 <= start <= stop <= len(view)``.

        Returns:
            A new :class:`~vassi.columnar_store.view.CollectionView` with the rows of all inner views.

        Raises:
            ValueError: If a range exceeds ``len(view)``, starts below 0, or
                has ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view(n=20)
            >>> composed = view.select_composed(
            ...     [[(0, 3)], [(10, 13)], [(17, 20)]]
            ... )
            >>> composed.column("timestamp")
            array([ 0,  1,  2, 10, 11, 12, 17, 18, 19])
        """
        ...
    def relative_selector(
        self,
        inner: CollectionView,
    ) -> list[tuple[int, int]]:
        """Return the positions of the rows of ``inner`` in this view.

        The positions are ``(start, stop)`` tuples in the :term:`logical row space <Logical row space>` of
        this view, which numbers its rows from 0 to ``len(view) - 1``.
        :meth:`~vassi.columnar_store.view.CollectionView.select_composed` on this view turns them back into a view of the same
        rows. If the rows of ``inner`` are consecutive in this view, the result
        is a single tuple. Otherwise each row is a separate tuple ``(i, i + 1)``
        if ``inner`` was selected with indices or a mask, or if the rows of this
        view are not consecutive in the store.

        Both views must belong to the same store. :meth:`~vassi.columnar_store.view.CollectionView.select_columns` returns a view
        with a new store. Call it on the containing view and derive ``inner``
        from the result, or call it after this method.

        Args:
            inner: View whose rows are all in this view.

        Returns:
            A list of ``(start, stop)`` tuples. For a result ``tuples``,
            ``view.select_composed([tuples])`` on this view returns a view of
            the rows of ``inner``.

        Raises:
            ValueError: If the two views do not belong to the same store, or if
                a row of ``inner`` is not in this view.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view(n=20)
            >>> parent = view.slice(2, 18)
            >>> parent.relative_selector(view.slice(5, 10))
            [(3, 8)]
        """
        ...
    def select_columns(self, keys: list[str]) -> CollectionView:
        """Return a view with only the given columns.

        The selected rows stay the same, and the data is not copied. The extra
        metadata of the store is kept completely, as in
        :meth:`DataStore.select_columns <vassi.columnar_store.store.DataStore.select_columns>`.

        Args:
            keys: Names of the columns to keep. All of them must be declared in
                the :class:`~vassi.columnar_store.Schema` of the view.

        Returns:
            A new :class:`~vassi.columnar_store.view.CollectionView` with the same rows and only these columns.

        Raises:
            KeyError: If one of the ``keys`` is not declared in the :class:`~vassi.columnar_store.Schema` of
                the view.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view()
            >>> view
            CollectionView(len=10, keys=["timestamp", "x"])
            >>> view.select_columns(["timestamp"])
            CollectionView(len=10, keys=["timestamp"])
        """
        ...

    # Row access
    def row(self, index: int) -> Row:
        """Return a :class:`~vassi.columnar_store.view.Row` with the values at ``index``.

        The index is a position in the :term:`logical row space <Logical row space>` of this view, which
        numbers its rows from 0 to ``len(view) - 1``. The row contains copies
        of the values and does not refer to the view.

        Args:
            index: Row index in ``[0, len(view))``.

        Returns:
            A :class:`~vassi.columnar_store.view.Row` with the value of every column at this index.

        Raises:
            ValueError: If ``index`` is negative or greater than or equal to
                ``len(view)``.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> row = timestamp_view().row(2)
            >>> row.get("timestamp")
            2
        """
        ...
    def __iter__(self) -> Iterator[Row]: ...

    # Materialization
    def to_store(self) -> DataStore:
        """Return a :class:`~vassi.columnar_store.store.DataStore` with only the rows of this view.

        If the selected rows are consecutive rows of the original store, the
        new store shares its memory. Otherwise the rows of every column are
        copied.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with the rows and the columns of this view.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> len(timestamp_view().slice(0, 3).to_store())
            3
        """
        ...
    @staticmethod
    def concatenate(views: list[CollectionView]) -> DataStore:
        """Concatenate the rows of several views into a new :class:`~vassi.columnar_store.store.DataStore`.

        The schemas of all views must be equal, with the same column names,
        element types and trailing shapes. The :attr:`DataStore.extra_metadata <vassi.columnar_store.store.DataStore.extra_metadata>` of
        their stores can differ. The new store contains a copy of all rows in
        the order of ``views``, and the extra metadata of the store of the
        first view.

        If all views belong to the same store, their rows are copied in one
        step. Otherwise each view is first converted with :meth:`~vassi.columnar_store.view.CollectionView.to_store`.

        Args:
            views: List of views to concatenate, with at least one entry.

        Returns:
            A new :class:`~vassi.columnar_store.store.DataStore` with ``sum(len(v) for v in views)`` rows.

        Raises:
            ValueError: If ``views`` is empty.
            ValueError: If the schemas are not equal.
            KeyError: If the views belong to different stores and one of these
                lacks the data of a declared column.

        Example:
            >>> from vassi.columnar_store.view import CollectionView
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> view = timestamp_view()
            >>> view
            CollectionView(len=10, keys=["timestamp", "x"])
            >>> head = view.slice(0, 3)
            >>> head
            CollectionView(len=3, keys=["timestamp", "x"])
            >>> tail = view.slice(7, 10)
            >>> tail
            CollectionView(len=3, keys=["timestamp", "x"])
            >>> len(CollectionView.concatenate([head, tail]))
            6
        """
        ...

    # Grouping
    def partition_by(
        self,
        keys: list[str],
    ) -> list[tuple[list[int | str], CollectionView]]:
        """Split the view into one view per group of rows with the same key values.

        Rows with the same values in all ``keys`` columns form a group and keep
        their order. The groups are sorted by these values, starting with the
        first column. Integers are in ascending order and labels in the order
        of the categories of their column. An empty view gives an empty list.

        The key columns must be scalar columns of integers or categories
        (:class:`~vassi.columnar_store.dtype.IntDType` or :class:`~vassi.columnar_store.dtype.CategoricalDType`). Columns of floats are not
        accepted.

        If the rows of each group are adjacent, :meth:`~vassi.columnar_store.view.CollectionView.partition_by_sorted` gives the
        same groups in less time. It returns them in the order in which they
        occur.

        Args:
            keys: Names of the key columns.

        Returns:
            A list of ``(group_key, sub_view)`` pairs. ``group_key`` is a list
            with one value per name in ``keys``, an :class:`int` for an :class:`~vassi.columnar_store.dtype.IntDType` column
            and the label as a :class:`str` for a :class:`~vassi.columnar_store.dtype.CategoricalDType` column.

        Raises:
            KeyError: If one of the ``keys`` is not in the schema of the view, or
                does not have data.
            DTypeError: If a key column contains floats or has a trailing
                shape.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None).column("group", int, None)
            >>> store = (
            ...     DataStore(schema)
            ...     .with_column("timestamp", np.arange(6, dtype=np.int64))
            ...     .with_column("group", np.array([1, 2, 1, 2, 1, 2]))
            ... )
            >>> view = store.as_view()
            >>> view
            CollectionView(len=6, keys=["group", "timestamp"])
            >>> key, first = view.partition_by(["group"])[0]
            >>> first
            CollectionView(len=3, keys=["group", "timestamp"])
        """
        ...
    def partition_by_sorted(
        self,
        keys: list[str],
    ) -> list[tuple[list[int | str], CollectionView]]:
        """Split a view with sorted rows into one view per group.

        The method goes through the rows once and starts a new group where the
        values in the ``keys`` columns change. The rows of each group must be
        adjacent. If the values of an earlier group occur again, the rows are
        not sorted, and the method raises :exc:`ValueError`. In this case, sort the
        view first, for example with ``select_indices(np.lexsort(...))``, or
        use :meth:`~vassi.columnar_store.view.CollectionView.partition_by`, which does not need sorted rows. An empty view gives
        an empty list.

        The key columns must be scalar columns of integers or categories
        (:class:`~vassi.columnar_store.dtype.IntDType` or :class:`~vassi.columnar_store.dtype.CategoricalDType`). Columns of floats are not
        accepted.

        If the rows of this view are consecutive rows of the store, those of
        the resulting views are too, and :meth:`~vassi.columnar_store.view.CollectionView.to_store` does not copy them.

        Args:
            keys: Names of the key columns.

        Returns:
            A list of ``(group_key, sub_view)`` pairs in the order of the
            groups in this view. ``group_key`` is a list with one value per
            name in ``keys``, an :class:`int` for an :class:`~vassi.columnar_store.dtype.IntDType` column and the label as a
            :class:`str` for a :class:`~vassi.columnar_store.dtype.CategoricalDType` column.

        Raises:
            KeyError: If one of the ``keys`` is not in the schema of the view, or
                does not have data.
            DTypeError: If a key column contains floats or has a trailing
                shape.
            ValueError: If the rows of a group are not adjacent.

        Example:
            >>> import numpy as np
            >>> from vassi.columnar_store import Schema
            >>> from vassi.columnar_store.store import DataStore
            >>> schema = Schema().column("timestamp", int, None).column("group", int, None)
            >>> store = (
            ...     DataStore(schema)
            ...     .with_column("timestamp", np.arange(10, dtype=np.int64))
            ...     .with_column("group", np.array([1, 1, 1, 2, 2, 3, 3, 3, 3, 4]))
            ... )
            >>> view = store.as_view()
            >>> view
            CollectionView(len=10, keys=["group", "timestamp"])
            >>> key, first = view.partition_by_sorted(["group"])[0]
            >>> first
            CollectionView(len=3, keys=["group", "timestamp"])
        """
        ...

class Row:
    """Values of all columns in one row of a view.

    A row is an immutable copy of one row of a :term:`DataStore`, the immutable
    container for tabular data. It can still be used after the view and the
    store are deleted. :meth:`CollectionView.row <vassi.columnar_store.view.CollectionView.row>` and a loop over a :class:`~vassi.columnar_store.view.CollectionView`
    return rows.

    The value of a scalar column is an :class:`int` for :class:`np.int64 <numpy.int64>`, a :class:`float` for :class:`np.float64 <numpy.float64>`
    and the label as a :class:`str` for a :class:`~vassi.columnar_store.dtype.CategoricalDType`. For a column with a trailing
    shape, it is a numpy array of that shape. If such a column has a
    :class:`~vassi.columnar_store.dtype.CategoricalDType`, the array contains the codes of the labels.

    ``print(row)`` shows ``Row(keys=[...])`` with the names of the columns.

    Example:
        >>> from vassi.doc_fixtures.columnar_store import timestamp_view
        >>> row = timestamp_view().row(2)
        >>> row.to_dict()
        {'timestamp': 2, 'x': 2.0}
    """

    @property
    def schema(self) -> Schema:
        """:class:`~vassi.columnar_store.Schema` with the names, element types and trailing shapes of the columns."""
        ...
    def get(
        self,
        key: str,
    ) -> (
        float | int | str | NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8]
    ):
        """Return the value of one column in this row.

        A scalar column gives an :class:`int`, a :class:`float` or, if it has a :class:`~vassi.columnar_store.dtype.CategoricalDType`,
        the label as a :class:`str`. A column with a trailing shape gives a numpy array
        of that shape.

        Args:
            key: Column name.

        Returns:
            The value of the column ``key``.

        Raises:
            KeyError: If the row does not have a value for ``key``.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> row = timestamp_view().row(2)
            >>> row.get("timestamp")
            2
            >>> row.get("x")
            2.0
        """
        ...
    def keys(self) -> list[str]:
        """Return the sorted names of all columns in this row.

        Returns:
            Column names in the order of :func:`sorted`, uppercase letters before
            lowercase ones.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> timestamp_view().row(2).keys()
            ['timestamp', 'x']
        """
        ...
    def to_dict(
        self,
    ) -> dict[
        str,
        float | int | str | NDArray[np.float64] | NDArray[np.int64] | NDArray[np.uint8],
    ]:
        """Return the values of all columns as a dictionary.

        Returns:
            A dictionary with the column names as keys. The values are the same
            as those from :meth:`~vassi.columnar_store.view.Row.get`, a number or a label for a scalar column and a
            numpy array for a column with a trailing shape.

        Example:
            >>> from vassi.doc_fixtures.columnar_store import timestamp_view
            >>> timestamp_view().row(2).to_dict()
            {'timestamp': 2, 'x': 2.0}
        """
        ...
    @override
    def __repr__(self) -> str: ...
