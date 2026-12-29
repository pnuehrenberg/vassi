"""Small example trajectories for the reference of :mod:`vassi.trajectory`.

Two functions build a :class:`~vassi.trajectory.view.TimestampedView`, a view of
rows with a timestamp column.
:func:`~vassi.doc_fixtures.trajectory.multi_subject_timestamped_view` contains
three animals and
:func:`~vassi.doc_fixtures.trajectory.single_subject_timestamped_view` one.

The others build a :class:`~vassi.trajectory.trajectory.TrajectoryView`, the
sorted rows of one animal, or one of its variants:

- :func:`~vassi.doc_fixtures.trajectory.single_subject_trajectory` has ten
  timestamps without a gap.
- :func:`~vassi.doc_fixtures.trajectory.gappy_trajectory` has a missing
  timestamp.
- :func:`~vassi.doc_fixtures.trajectory.complete_trajectory` starts at the
  timestamp 100.
- :func:`~vassi.doc_fixtures.trajectory.partitionable_trajectory` and
  :func:`~vassi.doc_fixtures.trajectory.hash_partitionable_trajectory` have a
  column with two phases, which follow each other in the first and alternate in
  the second.

Every function has an example with the code that builds the same object. Copy
this code to start from the same data in a script of your own. Each call
returns a new object with the same content. The functions do not read files.
"""

from __future__ import annotations

import numpy as np

from vassi.columnar_store.dtype import DType
from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema
from vassi.trajectory.trajectory import CompleteTrajectoryView, TrajectoryView
from vassi.trajectory.view import TimestampedView


def multi_subject_timestamped_view(
    n_subjects: int = 3, n_per_subject: int = 8
) -> TimestampedView:
    """Build a view of three animals with eight timestamps each.

    The view has 24 rows, first those of animal 0, then those of animal 1 and of
    animal 2. The timestamps start again at 0 for each animal, and the view as a
    whole is therefore not sorted by time. The rows of one animal follow each
    other, as :meth:`~vassi.trajectory.view.TimestampedView.partition_by_sorted`
    needs them. With the columns ``["sequence", "subject_id"]``, it returns one
    part per animal.

    The columns are:

    - ``subject_id`` (:class:`np.int64 <numpy.int64>`) is the number of the
      animal, counted from 0.
    - ``sequence`` (:class:`np.int64 <numpy.int64>`) is 0 in every row.
    - ``timestamp`` (:class:`np.float64 <numpy.float64>`) counts from 0 to 7 for
      every animal.
    - ``keypoints`` (:class:`np.float64 <numpy.float64>`) contains the x and y
      coordinates of seven :term:`keypoints <Keypoint>`, tracked points of the
      body, in the shape ``(7, 2)``. All of them are 0.

    The timestamp column of a trajectory has to be of the type
    :class:`np.float64 <numpy.float64>`, with one number per row.

    Args:
        n_subjects: Number of animals. Defaults to ``3``.
        n_per_subject: Number of rows, and thus of timestamps, per animal.
            Defaults to ``8``.

    Returns:
        A new :class:`~vassi.trajectory.view.TimestampedView` with
        ``n_subjects * n_per_subject`` rows.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> n_subjects, n_per_subject = 3, 8
        >>> n_rows = n_subjects * n_per_subject
        >>> schema = (
        ...     Schema()
        ...     .column("subject_id", int, None)
        ...     .column("sequence", int, None)
        ...     .column("timestamp", float, None)
        ...     .column("keypoints", float, (7, 2))
        ...     .with_timestamp_key("timestamp")
        ... )
        >>> subject_id = np.repeat(
        ...     np.arange(n_subjects, dtype=np.int64), n_per_subject
        ... )
        >>> sequence = np.zeros(n_rows, dtype=np.int64)
        >>> timestamp = np.tile(
        ...     np.arange(n_per_subject, dtype=np.float64), n_subjects
        ... )
        >>> keypoints = np.zeros((n_rows, 7, 2))
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("subject_id", subject_id)
        ...     .with_column("sequence", sequence)
        ...     .with_column("timestamp", timestamp)
        ...     .with_column("keypoints", keypoints)
        ... )
        >>> view = TimestampedView(store.as_view(), schema)
    """
    n_rows = n_subjects * n_per_subject
    schema = (
        Schema()
        .column("subject_id", int, None)
        .column("sequence", int, None)
        .column("timestamp", float, None)
        .column("keypoints", float, (7, 2))
        .with_timestamp_key("timestamp")
    )
    subject_id = np.repeat(np.arange(n_subjects, dtype=np.int64), n_per_subject)
    sequence = np.zeros(n_rows, dtype=np.int64)
    timestamp = np.tile(np.arange(n_per_subject, dtype=np.float64), n_subjects)
    keypoints = np.zeros((n_rows, 7, 2))
    store = (
        DataStore(schema)
        .with_column("subject_id", subject_id)
        .with_column("sequence", sequence)
        .with_column("timestamp", timestamp)
        .with_column("keypoints", keypoints)
    )
    return TimestampedView(store.as_view(), schema)


def single_subject_timestamped_view(n: int = 8) -> TimestampedView:
    """Build a view of one animal with eight timestamps.

    The rows are sorted by time, and
    :meth:`~vassi.trajectory.view.TimestampedView.is_sorted` returns ``True``.
    The columns are the same as in
    :func:`~vassi.doc_fixtures.trajectory.multi_subject_timestamped_view`:

    - ``subject_id`` (:class:`np.int64 <numpy.int64>`) is the number of the
      animal, which is 0 in every row.
    - ``sequence`` (:class:`np.int64 <numpy.int64>`) is 0 in every row.
    - ``timestamp`` (:class:`np.float64 <numpy.float64>`) counts from 0 to 7.
    - ``keypoints`` (:class:`np.float64 <numpy.float64>`) contains the x and y
      coordinates of seven :term:`keypoints <Keypoint>`, tracked points of the
      body, in the shape ``(7, 2)``. All of them are 0.

    The timestamp column of a trajectory has to be of the type
    :class:`np.float64 <numpy.float64>`, with one number per row.

    Args:
        n: Number of rows. Defaults to ``8``. The timestamps count from 0 to
            ``n - 1``.

    Returns:
        A new :class:`~vassi.trajectory.view.TimestampedView` with ``n`` rows.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> n = 8
        >>> schema = (
        ...     Schema()
        ...     .column("subject_id", int, None)
        ...     .column("sequence", int, None)
        ...     .column("timestamp", float, None)
        ...     .column("keypoints", float, (7, 2))
        ...     .with_timestamp_key("timestamp")
        ... )
        >>> subject_id = np.zeros(n, dtype=np.int64)
        >>> sequence = np.zeros(n, dtype=np.int64)
        >>> timestamp = np.arange(n, dtype=np.float64)
        >>> keypoints = np.zeros((n, 7, 2))
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("subject_id", subject_id)
        ...     .with_column("sequence", sequence)
        ...     .with_column("timestamp", timestamp)
        ...     .with_column("keypoints", keypoints)
        ... )
        >>> view = TimestampedView(store.as_view(), schema)
    """
    schema = (
        Schema()
        .column("subject_id", int, None)
        .column("sequence", int, None)
        .column("timestamp", float, None)
        .column("keypoints", float, (7, 2))
        .with_timestamp_key("timestamp")
    )
    subject_id = np.zeros(n, dtype=np.int64)
    sequence = np.zeros(n, dtype=np.int64)
    timestamp = np.arange(n, dtype=np.float64)
    keypoints = np.zeros((n, 7, 2))
    store = (
        DataStore(schema)
        .with_column("subject_id", subject_id)
        .with_column("sequence", sequence)
        .with_column("timestamp", timestamp)
        .with_column("keypoints", keypoints)
    )
    return TimestampedView(store.as_view(), schema)


def single_subject_trajectory(n: int = 10) -> TrajectoryView:
    """Build a trajectory of ten timestamps without a gap.

    The column ``t`` contains the timestamps 0 to 9. The column ``x`` contains
    ten times the timestamp, from 0 to 90. Both are of the type
    :class:`np.float64 <numpy.float64>`. The trajectory is complete, and
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.is_complete` returns
    ``True``.

    Args:
        n: Number of rows. Defaults to ``10``. The timestamps count from 0 to
            ``n - 1``.

    Returns:
        A new :class:`~vassi.trajectory.trajectory.TrajectoryView` with ``n``
        rows, sorted by ``t``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema()
        ...     .column("t", float, None)
        ...     .column("x", float, None)
        ...     .with_timestamp_key("t")
        ... )
        >>> t = np.arange(10, dtype=np.float64)
        >>> x = 10.0 * t
        >>> store = DataStore(schema).with_column("t", t).with_column("x", x)
        >>> trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
    )
    t = np.arange(n, dtype=np.float64)
    x = 10.0 * t
    store = DataStore(schema).with_column("t", t).with_column("x", x)
    return TimestampedView(store.as_view(), schema).sort().as_trajectory()


def gappy_trajectory() -> TrajectoryView:
    """Build a trajectory in which one timestamp is missing.

    The column ``t`` contains the timestamps 1, 2, 4 and 5, and the column ``x``
    contains 10, 20, 40 and 50. Both are of the type
    :class:`np.float64 <numpy.float64>`. The timestep, computed from the
    timestamps, is 1. The timestamp 3 is therefore missing, and
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.is_complete` returns
    ``False``.

    :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate` and
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.quantize` add a row for
    the timestamp 3 with the interpolated ``x`` of 30.
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.sample` returns the same
    value if you ask for this timestamp.
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.slice_at` does not
    interpolate. For the window from 2 to 4, it returns only the rows at 2 and
    at 4.

    Returns:
        A new :class:`~vassi.trajectory.trajectory.TrajectoryView` with four
        rows, sorted by ``t``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema()
        ...     .column("t", float, None)
        ...     .column("x", float, None)
        ...     .with_timestamp_key("t")
        ... )
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("t", np.array([1.0, 2.0, 4.0, 5.0]))
        ...     .with_column("x", np.array([10.0, 20.0, 40.0, 50.0]))
        ... )
        >>> trajectory = (
        ...     TimestampedView(store.as_view(), schema).sort().as_trajectory()
        ... )
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([1.0, 2.0, 4.0, 5.0]))
        .with_column("x", np.array([10.0, 20.0, 40.0, 50.0]))
    )
    return TimestampedView(store.as_view(), schema).sort().as_trajectory()


def complete_trajectory(start: int = 100, n: int = 4) -> CompleteTrajectoryView:
    """Build a complete trajectory that starts at the timestamp 100.

    The column ``t`` contains the timestamps 100 to 103, and the column ``x``
    contains 1, 2, 3 and 4. Both are of the type
    :class:`np.float64 <numpy.float64>`.

    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.grid_transform`
    returns the transform that maps the timestamps to 0, 1, 2 and 3. Its offset
    is 100, the first timestamp, and its scale is 1.
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.try_quantize`
    succeeds, because the timestamps are already whole numbers with a timestep
    of 1.

    Args:
        start: First timestamp, which is also the offset. Defaults to ``100``.
        n: Number of rows. Defaults to ``4``. The last timestamp is
            ``start + n - 1``, and ``x`` counts from 1 to ``n``.

    Returns:
        A new :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` with
        ``n`` rows.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema()
        ...     .column("t", float, None)
        ...     .column("x", float, None)
        ...     .with_timestamp_key("t")
        ... )
        >>> t = np.arange(100, 104, dtype=np.float64)
        >>> x = np.arange(1.0, 5.0)
        >>> store = DataStore(schema).with_column("t", t).with_column("x", x)
        >>> trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
        >>> completed = trajectory.interpolate()
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
    )
    t = np.arange(start, start + n, dtype=np.float64)
    x = np.arange(1.0, float(n) + 1.0, dtype=np.float64)
    store = DataStore(schema).with_column("t", t).with_column("x", x)
    trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
    return trajectory.interpolate()


def partitionable_trajectory() -> TrajectoryView:
    """Build a trajectory with two phases that follow each other.

    The column ``t`` contains the timestamps 0 to 3, as
    :class:`np.float64 <numpy.float64>`. The categorical column ``phase`` is
    ``"baseline"`` at the timestamps 0 and 1 and ``"stimulus"`` at 2 and 3. It
    stores these labels as the codes 0 and 1.

    The rows of a phase are next to each other.
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by_sorted` can
    therefore divide the trajectory by ``["phase"]`` into two parts without
    sorting it first. It returns each part with the label of its phase.

    Returns:
        A new :class:`~vassi.trajectory.trajectory.TrajectoryView` with four
        rows, sorted by ``t``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.dtype import DType
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema()
        ...     .column("t", float, None)
        ...     .column("phase", DType.categorical(["baseline", "stimulus"]), None)
        ...     .with_timestamp_key("t")
        ... )
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("t", np.array([0.0, 1.0, 2.0, 3.0]))
        ...     .with_column("phase", np.array([0, 0, 1, 1], dtype=np.uint8))
        ... )
        >>> trajectory = (
        ...     TimestampedView(store.as_view(), schema).sort().as_trajectory()
        ... )
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("phase", DType.categorical(["baseline", "stimulus"]), None)
        .with_timestamp_key("t")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 1.0, 2.0, 3.0]))
        .with_column("phase", np.array([0, 0, 1, 1], dtype=np.uint8))
    )
    return TimestampedView(store.as_view(), schema).sort().as_trajectory()


def hash_partitionable_trajectory() -> TrajectoryView:
    """Build a trajectory with two phases that alternate.

    The column ``t`` contains the timestamps 0 to 3, as
    :class:`np.float64 <numpy.float64>`. The integer column ``phase`` contains
    0, 1, 0 and 1.

    :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by` divides the
    trajectory by ``["phase"]`` into two parts, with the timestamps 0 and 2 for
    phase 0 and the timestamps 1 and 3 for phase 1.
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by_sorted`
    raises an error, because the rows of a phase are not next to each other.

    Returns:
        A new :class:`~vassi.trajectory.trajectory.TrajectoryView` with four
        rows, sorted by ``t``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema()
        ...     .column("t", float, None)
        ...     .column("phase", int, None)
        ...     .with_timestamp_key("t")
        ... )
        >>> store = (
        ...     DataStore(schema)
        ...     .with_column("t", np.array([0.0, 1.0, 2.0, 3.0]))
        ...     .with_column("phase", np.array([0, 1, 0, 1]))
        ... )
        >>> trajectory = (
        ...     TimestampedView(store.as_view(), schema).sort().as_trajectory()
        ... )
    """
    schema = (
        Schema()
        .column("t", float, None)
        .column("phase", int, None)
        .with_timestamp_key("t")
    )
    store = (
        DataStore(schema)
        .with_column("t", np.array([0.0, 1.0, 2.0, 3.0]))
        .with_column("phase", np.array([0, 1, 0, 1]))
    )
    return TimestampedView(store.as_view(), schema).sort().as_trajectory()
