"""Small example interval tables for the reference of :mod:`vassi.tabular_intervals`.

An :class:`~vassi.tabular_intervals.IntervalTable` has float boundaries for
continuous time, and a :class:`~vassi.tabular_intervals.QuantizedIntervalTable`
has integer boundaries on a fixed time grid. The functions build tables of both
types:

- :func:`~vassi.doc_fixtures.tabular_intervals.float_interval_table` and
  :func:`~vassi.doc_fixtures.tabular_intervals.quantized_interval_table` contain
  sorted intervals without overlaps.
- :func:`~vassi.doc_fixtures.tabular_intervals.unsorted_interval_table` and
  :func:`~vassi.doc_fixtures.tabular_intervals.unsorted_quantized_interval_table`
  contain intervals that are not sorted. Merging a table sorts them and joins
  those that overlap or are adjacent.
- :func:`~vassi.doc_fixtures.tabular_intervals.overlapping_quantized_interval_table`
  contains two intervals that overlap, with a priority for each.

Every function has an example with the code that builds the same object. Copy
this code to start from the same data in a script of your own. Each call
returns a new object with the same content. The functions do not read files.
"""

from __future__ import annotations

import numpy as np

from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable


def float_interval_table() -> IntervalTable:
    """Build a table of three intervals with float boundaries.

    The intervals are ``[0.5, 1.0]``, ``[2.0, 3.0]`` and ``[5.0, 6.5]``. They
    are sorted by :attr:`~vassi.tabular_intervals.IntervalTableBase.start` and
    do not overlap. The checks
    :meth:`~vassi.tabular_intervals.IntervalTable.check` and
    :meth:`~vassi.tabular_intervals.IntervalTable.check_sorted` therefore pass.

    Returns:
        A new :class:`~vassi.tabular_intervals.IntervalTable`. It has only the
        two columns with the boundaries of the intervals, both of the type
        :class:`np.float64 <numpy.float64>`.

    Example:
        >>> import numpy as np
        >>> from vassi.tabular_intervals import IntervalTable
        >>> starts = np.array([0.5, 2.0, 5.0])
        >>> stops = np.array([1.0, 3.0, 6.5])
        >>> table = IntervalTable(starts, stops)
    """
    starts = np.array([0.5, 2.0, 5.0])
    stops = np.array([1.0, 3.0, 6.5])
    return IntervalTable(starts, stops)


def unsorted_interval_table() -> IntervalTable:
    """Build a table of three float intervals that are not sorted and overlap.

    The intervals are ``[0.0, 1.0]``, ``[5.0, 6.5]`` and ``[0.5, 2.0]``, in this
    order. The first and the last one overlap.
    :meth:`~vassi.tabular_intervals.IntervalTable.check` and
    :meth:`~vassi.tabular_intervals.IntervalTable.check_sorted` therefore raise
    an error, also after the table has been sorted.

    :meth:`~vassi.tabular_intervals.IntervalTable.merge` sorts the intervals and
    joins the two that overlap into ``[0.0, 2.0]``. Its result passes both
    checks.

    Returns:
        A new :class:`~vassi.tabular_intervals.IntervalTable`. It has only the
        two columns with the boundaries of the intervals, both of the type
        :class:`np.float64 <numpy.float64>`.

    Example:
        >>> import numpy as np
        >>> from vassi.tabular_intervals import IntervalTable
        >>> starts = np.array([0.0, 5.0, 0.5])
        >>> stops = np.array([1.0, 6.5, 2.0])
        >>> table = IntervalTable(starts, stops)
    """
    starts = np.array([0.0, 5.0, 0.5])
    stops = np.array([1.0, 6.5, 2.0])
    return IntervalTable(starts, stops)


def unsorted_quantized_interval_table() -> QuantizedIntervalTable:
    """Build a table of three integer intervals that are not sorted.

    The intervals are ``[0, 5]``, ``[11, 20]`` and ``[6, 10]``, in this order.
    They do not overlap, and
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.check` passes.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.check_sorted` raises
    an error. The table that
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.sort` returns passes
    both checks.

    On the time grid of whole numbers, 6 follows directly after 5, and 11 after
    10. The intervals are therefore adjacent, and
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.merge` sorts them and
    joins all three into ``[0, 20]``.

    Returns:
        A new :class:`~vassi.tabular_intervals.QuantizedIntervalTable`. It has
        only the two columns with the boundaries of the intervals, both of the
        type :class:`np.int64 <numpy.int64>`.

    Example:
        >>> import numpy as np
        >>> from vassi.tabular_intervals import QuantizedIntervalTable
        >>> starts = np.array([0, 11, 6])
        >>> stops = np.array([5, 20, 10])
        >>> table = QuantizedIntervalTable(starts, stops)
    """
    starts = np.array([0, 11, 6])
    stops = np.array([5, 20, 10])
    return QuantizedIntervalTable(starts, stops)


def overlapping_quantized_interval_table() -> QuantizedIntervalTable:
    """Build a table of two integer intervals that overlap, with priorities.

    The interval ``[0, 6]`` has the priority 5, and ``[3, 10]`` has the priority
    9. They overlap at the timestamps 3 to 6.

    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.resolve` removes the
    overlap. By default, the interval with the higher priority keeps the
    timestamps of the overlap. ``[3, 10]`` stays as it is, and the other one
    becomes ``[0, 2]``.

    Returns:
        A new :class:`~vassi.tabular_intervals.QuantizedIntervalTable` with the
        two columns of the boundaries and the column ``priority``, all of the
        type :class:`np.int64 <numpy.int64>`.

    Example:
        >>> import numpy as np
        >>> from vassi.tabular_intervals import QuantizedIntervalTable
        >>> starts = np.array([0, 3])
        >>> stops = np.array([6, 10])
        >>> priority = np.array([5, 9])
        >>> table = QuantizedIntervalTable(starts, stops)
        >>> table = table.with_column("priority", priority)
    """
    starts = np.array([0, 3])
    stops = np.array([6, 10])
    priority = np.array([5, 9])
    table = QuantizedIntervalTable(starts, stops)
    return table.with_column("priority", priority)


def quantized_interval_table() -> QuantizedIntervalTable:
    """Build a table of four intervals with integer boundaries.

    The intervals are ``[0, 5]``, ``[10, 20]``, ``[25, 30]`` and ``[40, 50]``.
    They are sorted by :attr:`~vassi.tabular_intervals.IntervalTableBase.start`
    and do not overlap. The checks
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.check` and
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.check_sorted`
    therefore pass.

    The gaps between the intervals are 4, 4 and 9 timestamps long.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.densify` fills them
    with new rows.
    :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.aggregate` joins
    intervals into bouts across gaps up to a chosen length. With ``max_gap=4``,
    the first three intervals form one bout.

    Returns:
        A new :class:`~vassi.tabular_intervals.QuantizedIntervalTable`. It has
        only the two columns with the boundaries of the intervals, both of the
        type :class:`np.int64 <numpy.int64>`.

    Example:
        >>> import numpy as np
        >>> from vassi.tabular_intervals import QuantizedIntervalTable
        >>> starts = np.array([0, 10, 25, 40])
        >>> stops = np.array([5, 20, 30, 50])
        >>> table = QuantizedIntervalTable(starts, stops)
    """
    starts = np.array([0, 10, 25, 40])
    stops = np.array([5, 20, 30, 50])
    return QuantizedIntervalTable(starts, stops)
