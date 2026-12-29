"""A small example table for the reference of :mod:`vassi.columnar_store`.

:func:`~vassi.doc_fixtures.columnar_store.timestamp_view` builds a
:class:`~vassi.columnar_store.view.CollectionView` with ten rows and two
columns. The examples use it to select rows and columns.

The function has an example with the code that builds the same object. Copy this
code to start from the same data in a script of your own. Each call returns a
new object with the same content. The function does not read files.
"""

from __future__ import annotations

import numpy as np

from vassi.columnar_store import Schema
from vassi.columnar_store.store import DataStore
from vassi.columnar_store.view import CollectionView


def timestamp_view(n: int = 10) -> CollectionView:
    """Build a view of a table with ten rows and two columns.

    The column ``timestamp`` contains the whole numbers 0 to 9 as
    :class:`np.int64 <numpy.int64>`. The column ``x`` contains the same numbers
    as :class:`np.float64 <numpy.float64>`. The view contains all rows of its
    :class:`~vassi.columnar_store.store.DataStore`.

    Args:
        n: Number of rows. Defaults to ``10``. Both columns count from 0 to
            ``n - 1``.

    Returns:
        A new :class:`~vassi.columnar_store.view.CollectionView` with ``n``
        rows.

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
    """
    schema = Schema().column("timestamp", int, None).column("x", float, None)
    store = (
        DataStore(schema)
        .with_column("timestamp", np.arange(n, dtype=np.int64))
        .with_column("x", np.linspace(0.0, float(n - 1), n))
    )
    return store.as_view()
