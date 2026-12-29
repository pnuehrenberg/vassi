"""Time series of one individual: :class:`TrajectoryView` and its variants for
complete and for quantized timestamps.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Generic, Self, TypeVar, override

import numpy as np
from numpy.typing import NDArray

from .. import TimestampTransform
from ..view import Instance, SortedTimestampedView, TimestampedView

_Timestamp = TypeVar("_Timestamp", int, float, default=float)

class TrajectoryView(SortedTimestampedView, Generic[_Timestamp]):
    """Time series of one :term:`individual <Individual>`, sorted by timestamp.

    A :class:`~vassi.trajectory.trajectory.TrajectoryView` is a
    :class:`~vassi.trajectory.view.SortedTimestampedView` with the rows of one
    :term:`trajectory <Trajectory>`, the time series of a single individual. It
    adds methods that check the timestamps for gaps, interpolate, sample and
    quantize. The :term:`timestamps <Timestamp>`, one time value per row, are
    always in ascending order.

    :meth:`SortedTimestampedView.as_trajectory <vassi.trajectory.view.SortedTimestampedView.as_trajectory>`
    creates a trajectory. The usual steps are to load a :term:`DataStore`, the
    table with all rows, and to wrap it as a
    :class:`~vassi.trajectory.view.TimestampedView`. Partition this view by
    individual, for example by ``["sequence", "mouse_id"]``. Then sort each part
    and call :meth:`~vassi.trajectory.view.SortedTimestampedView.as_trajectory` on it.
    An optional :term:`timestep <Timestep>`, the spacing between consecutive
    timestamps, may be passed there. It replaces the one of the schema. Without
    a declared timestep, reading
    :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep` raises
    :exc:`ValueError` if the view has fewer than two rows or its timestamps do
    not have a common timestep.

    The timestamps can have gaps.
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate` fills them and
    returns a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` with evenly
    spaced timestamps. :meth:`~vassi.trajectory.trajectory.TrajectoryView.quantize`
    returns a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` with
    whole-number timestamps at a timestep of 1. Its method
    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.at` looks up a row by
    timestamp.

    The raw timestamps of a trajectory are the stored ones.
    :meth:`~vassi.trajectory.trajectory.TrajectoryView.map_timestamps` applies a
    :class:`~vassi.trajectory.TimestampTransform` to them, for example to turn seconds
    into row numbers. The effective timestamps are those after this transform,
    and :meth:`~vassi.trajectory.view.TimestampedView.timestamps` returns them. Without
    a transform, both are the same.

    Iterating yields one :class:`~vassi.trajectory.view.Instance` per row in ascending
    order of the timestamps, and ``len()`` returns the number of rows.
    ``print(trajectory)`` shows ``TrajectoryView(len=10, keys=[...])``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema().column("t", float, None).column("x", float, None).with_timestamp_key("t")
        ... )
        >>> t = np.arange(10, dtype=np.float64)
        >>> x = 10.0 * t
        >>> store = DataStore(schema).with_column("t", t).with_column("x", x)
        >>> trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
        >>> trajectory.is_complete()
        True
        >>> len(trajectory)
        10
    """
    def is_complete(self) -> bool:
        """Check whether the timestamps are evenly spaced and without gaps.

        The expected spacing is the :term:`timestep <Timestep>` that
        :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep` returns. The
        timestamps ``[0, 2, 4]`` are complete at a declared timestep of 2 and
        incomplete at their inferred timestep of 1.

        Returns:
            ``True`` if every row lies within 1e-4 of a timestep of its expected
            position, counted from the first row, and ``False`` otherwise. A
            view with fewer than two rows is complete. Rows that share a
            timestamp are incomplete, as are rows without a common timestep.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> trajectory.timestamps().tolist()
            [1.0, 2.0, 4.0, 5.0]
            >>> trajectory.is_complete()
            False
            >>> trajectory.interpolate().is_complete()
            True
        """
        ...
    def is_quantized(self) -> bool:
        """Check whether the timestamps are consecutive whole numbers.

        This applies to the effective timestamps, which are the timestamps after
        the active timestamp transform. They must be consecutive whole numbers,
        and :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep` must be ``1``.
        A timestamp within 1e-4 of a whole number counts as that number.

        Returns:
            ``True`` if the data is already quantized, ``False`` otherwise. The
            timestep of fewer than two rows cannot be inferred. The result for
            them is ``False`` unless the schema declares the timestep or the view
            is a part of a longer complete trajectory.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
            >>> from vassi.trajectory import TimestampTransform
            >>> trajectory = single_subject_trajectory()
            >>> trajectory.is_quantized()
            True
            >>> halved = trajectory.map_timestamps(TimestampTransform(0.0, 0.5))
            >>> halved.is_quantized()
            False
        """
        ...
    @property
    def timestep(self) -> int | float:
        """Spacing of the effective timestamps, declared by the schema or inferred.

        The effective timestamps are the timestamps after the active timestamp
        transform. A declared timestep is the spacing of the raw timestamps, and
        it is multiplied by the :attr:`~vassi.trajectory.TimestampTransform.scale` of
        the transform. A declared 0.04 is an effective timestep of ``1`` at a
        scale of 25.

        Without a declared timestep, it is inferred from the effective
        timestamps by the first of these rules that applies:

        1. Whole-number timestamps have a timestep of 1. For ``[0, 2, 4]`` it is
           ``1``.
        2. The timestep is the smallest non-zero spacing if every timestamp lies
           a whole number of these spacings after the first one. Gaps are
           allowed. For ``[0, 0.5, 1.5]`` it is ``0.5``.
        3. The timestep is the greatest common divisor of the spacings. For
           ``[0, 1, 2.5]`` it is ``0.5``.

        Declare the timestep if every second row may be missing. For the rows
        ``[0, 0.08, 0.16]`` the inferred timestep is ``0.08``, even if the
        original spacing is 0.04. Declare it also for whole-number timestamps
        that are more than 1 apart, such as milliseconds. For ``[0, 40, 80]`` the
        inferred timestep is ``1``, and filling them gives 81 rows.

        A complete trajectory keeps the timestep at which it was completed. A
        later timestamp transform rescales this timestep, and it is not inferred
        again.

        Timestamps may deviate from their expected position by 1e-4 of a step,
        and by more if they are far from zero, where floats are coarser. Seconds
        rounded to 6 decimals stay within this limit up to 100 timestamps per
        second, and seconds rounded to 5 decimals up to 10. For rounded
        timestamps, the timestep is the simplest fraction that fits all of them.
        The timestamps ``[0, 0.033333, 0.066667, 0.1]`` have a timestep of
        ``1 / 30``.

        Seconds rounded to milliseconds work if the spacing is a whole number of
        milliseconds, such as 0.04. This is not the case for 30 rows per second.
        The rows ``[0, 0.033, 0.067, 0.1, 0.133]`` have an inferred timestep of
        ``0.001``, and filling them gives 134 rows. With a declared timestep of
        ``1 / 30``, their duration is not a whole number of timesteps and
        filling raises :exc:`ValueError`. For such data, use the unrounded
        seconds, or whole row numbers as timestamps with a declared timestep of
        1.

        A timestep cannot be inferred if a non-zero spacing is below 1e-7, or if
        float rounding hides the number of steps between rows. This can happen
        for Unix time in seconds if a long gap follows the first few rows, or if
        all rows are more than one step apart. Reading the property then raises
        :exc:`ValueError`, as it does for fewer than two rows.
        """
        ...
    def interpolated_length(self, timestep: int | float | None = None) -> int:
        """Compute the number of rows after an interpolation to a timestep.

        The number is computed from the raw timestamps without a copy of the
        data. To resample the rows, call
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`.

        Args:
            timestep: Spacing of the rows after the interpolation, in the unit
                of the stored timestamps. An active timestamp transform does not
                change this unit. After a transform from seconds to row numbers,
                ``0.04`` still stands for 0.04 seconds. ``None`` takes the
                timestep that the schema declares, or else the one inferred by
                the rules of
                :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep`.

        Returns:
            The number of rows of the interpolated trajectory. A view with fewer
            than two rows keeps its number of rows.

        Raises:
            ValueError: If ``timestep`` is not positive and finite.
            ValueError: If the duration of the trajectory is not a whole
                multiple of the passed, declared, or inferred timestep.
            ValueError: If no ``timestep`` is passed and the declared one leaves
                out a row, as described for
                :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`.
            ValueError: If the passed or declared timestep is an imprecise value
                of the spacing of the rows, such as 0.033333 for 1 / 30, and
                gives another number of timesteps than the rows have.
            ValueError: If one of several timestamps is NaN or infinite.
            ValueError: If a timestep is neither passed nor declared and cannot
                be inferred by the rules of
                :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> trajectory.interpolated_length()
            5
        """
        ...
    @override
    def instance(self, index: int) -> Instance:
        """Return the row at ``index`` as an :class:`~vassi.trajectory.view.Instance`.

        The index is the position of the row in this view, counted from 0. To
        select a row by its timestamp, use
        :meth:`QuantizedTrajectoryView.at <vassi.trajectory.trajectory.QuantizedTrajectoryView.at>`.
        The timestamp column of the instance has the stored value, without the
        active timestamp transform.

        Args:
            index: Row index in ``[0, len(view))``.

        Returns:
            The row as an :class:`~vassi.trajectory.view.Instance`. Its ``get(...)``
            method returns the value of a column.

        Raises:
            ValueError: If ``index`` is negative or greater than or equal to
                ``len(view)``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
            >>> trajectory = single_subject_trajectory()
            >>> first = trajectory.instance(0)
            >>> first.get("t")
            0.0
        """
        ...
    @override
    def __iter__(self) -> Iterator[Instance]: ...
    def interpolate(
        self,
        timestep: int | float | None = None,
    ) -> CompleteTrajectoryView:
        """Fill gaps and resample to evenly spaced timestamps.

        The result has one row per timestep. Its first and last raw timestamp
        are those of the input, and the active timestamp transform is kept.

        To keep fewer rows, pass a ``timestep`` coarser than the data. A declared
        timestep has to use every row. It leaves out a row if no timestamp of the
        result takes its value or an interpolation from it, as for the timestamps
        ``[0, 1, 2, 3, 4]`` with a declared timestep of 2. Gaps and rows slightly
        off the resampled timestamps are allowed. A declared timestep below twice
        the spacing of the rows can use every row and still yield fewer rows, for
        example 1 / 30 for 45 rows per second.

        Float columns are interpolated linearly, element by element. Integer
        columns without a trailing shape are interpolated and rounded to the
        nearest integer. Other integer columns and categorical columns take the
        value of the nearest row, and of the later row at equal distance. The
        identity column keeps its value.

        A row with a recorded timestamp keeps its recorded values. Of several rows
        with the same timestamp, the last one counts. A filled value is NaN if the
        recorded value before or after the gap is NaN.

        The :attr:`~vassi.trajectory.view.TimestampedView.schema` of the result declares a
        passed ``timestep``.

        Args:
            timestep: Spacing of the rows after the interpolation, in the unit
                of the stored timestamps. An active timestamp transform does not
                change this unit. After a transform from seconds to row numbers,
                ``0.04`` still stands for 0.04 seconds. ``None`` takes the
                timestep that the schema declares, or else the one inferred by
                the rules of
                :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep`.

        Returns:
            A :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` that covers the same time interval
            at the requested timestep.

        Raises:
            ValueError: If ``timestep`` is not positive and finite.
            ValueError: If the duration of the trajectory is not a whole
                multiple of the passed, declared, or inferred timestep.
            ValueError: If no ``timestep`` is passed and the declared one leaves
                out a row.
            ValueError: If the passed or declared timestep is an imprecise value
                of the spacing of the rows, such as 0.033333 for 1 / 30, and
                gives another number of timesteps than the rows have.
            ValueError: If one of several timestamps is NaN or infinite.
            ValueError: If a timestep is neither passed nor declared and cannot
                be inferred by the rules of
                :attr:`~vassi.trajectory.trajectory.TrajectoryView.timestep`.
            ValueError: If the timestep is inferred and filling the gaps adds
                more than 1 GiB to the data.
            ValueError: If the rows have to be resampled and the identity column
                contains more than one individual.
            ValueError: If the view is empty and the passed ``timestep`` is not
                the declared one.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> trajectory
            TrajectoryView(len=4, keys=["t", "x"])
            >>> completed = trajectory.interpolate()
            >>> completed
            CompleteTrajectoryView(len=5, keys=["t", "x"])
        """
        ...
    def quantize(self) -> QuantizedTrajectoryView:
        """Convert to a view with consecutive whole-number timestamps.

        If :meth:`~vassi.trajectory.trajectory.TrajectoryView.is_quantized` is
        ``True``, the result uses the same data without a copy. Otherwise the
        rows are resampled as in
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`, to a timestep
        of 1 after the active timestamp transform. This also happens if another
        timestep is declared. The transform and the first timestamp are kept. If
        the schema declares a timestep, the schema of the result declares the
        spacing of its raw timestamps.

        Returns:
            A :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` over the
            same time interval, with whole-number timestamps at a timestep of 1.

        Raises:
            ValueError: If the first or the last timestamp is not a whole
                number after the active transform. Map the timestamps to whole
                numbers first, for example with
                :meth:`TimestampTransform.grid <vassi.trajectory.TimestampTransform.grid>`.
            ValueError: If a timestamp is NaN or infinite.
            ValueError: If the declared timestep is 1 after the active transform
                and leaves out a row, as described for
                :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`.
            ValueError: If the rows have to be resampled and the identity column
                contains more than one individual.
            ValueError: If the trajectory is empty and a timestep of 1 is not
                declared.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> trajectory
            TrajectoryView(len=4, keys=["t", "x"])
            >>> quantized = trajectory.quantize()
            >>> quantized
            QuantizedTrajectoryView(len=5, keys=["t", "x"])

        Warning:
            Map timestamps in seconds to row numbers first. Otherwise the result
            has one row per second. The 26 rows of one second at 25 rows per
            second become 2 rows without an error.
            :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`
            maps them after
            :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`.
        """
        ...
    def sample(self, timestamps: NDArray[np.float64]) -> TrajectoryView:
        """Resample at arbitrary timestamps.

        Each column is resampled by its type, as in
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate`. Between two
        rows the result is NaN if either value is NaN. A target at a recorded
        timestamp returns the recorded values, those of the last row if several
        share it. The result can have gaps. It is always a
        :class:`~vassi.trajectory.trajectory.TrajectoryView`, even for a complete or
        quantized trajectory.

        Args:
            timestamps: 1-D :class:`np.float64 <numpy.float64>` array of target
                timestamps after the active timestamp transform, in any order. A
                target up to 1e-4 of a timestep beyond either end is read as the
                first or last timestamp.

        Returns:
            A :class:`~vassi.trajectory.trajectory.TrajectoryView` with one row per
            target, in ascending order of the timestamps. The active timestamp
            transform is kept.

        Raises:
            TypeError: If ``timestamps`` is not a 1-D numpy array of element type
                :class:`np.float64 <numpy.float64>`.
            ValueError: If a target is NaN or lies more than 1e-4 of a timestep
                before the first or after the last timestamp.
            ValueError: If the identity column contains more than one
                individual.
            ValueError: If the view is empty.

        Example:
            >>> import numpy as np
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> sampled = trajectory.sample(np.array([1.5, 3.5]))
            >>> sampled.instance(0).get("x")  # halfway between 10.0 and 20.0
            15.0
            >>> sampled.instance(1).get("x")  # interpolated across the t=3 gap
            35.0
        """
        ...
    def slice_at(self, start: _Timestamp, stop: _Timestamp) -> Self:
        """Select the rows in a time window, with both ends included.

        ``start`` and ``stop`` are timestamps after the active timestamp
        transform, and may lie between two rows. The rows are not interpolated.
        The result contains the rows whose timestamps are already in the window,
        and is empty if there are none.

        The comparison is exact, and computed timestamps can deviate in the last
        digit. A row at 0.30000000000000004 is outside of a window that ends at
        0.3. To include it, choose an end between two rows, such as 0.35.

        Note:
            :meth:`~vassi.trajectory.trajectory.TrajectoryView.slice_at` selects rows
            by timestamp in the :term:`closed interval <Closed interval>`
            ``[start, stop]``, which includes both ends.
            :meth:`~vassi.trajectory.trajectory.TrajectoryView.slice` selects rows by
            position in the :term:`half-open interval <Half-open interval>`
            ``[start, stop)``, which excludes ``stop``.

        Args:
            start: Lower bound of the window (inclusive).
            stop: Upper bound of the window (inclusive).

        Returns:
            A :class:`~vassi.trajectory.trajectory.TrajectoryView` of the rows whose
            timestamps are in ``[start, stop]``.

        Raises:
            ValueError: If ``start`` is below the first timestamp, ``stop``
                is above the last timestamp, or the view is empty.
            ValueError: If ``start > stop``, or if either is NaN.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> trajectory
            TrajectoryView(len=4, keys=["t", "x"])
            >>> sub = trajectory.slice_at(2.0, 4.0)
            >>> sub.instance(0).get("t"), sub.instance(1).get("t")
            (2.0, 4.0)
        """
        ...
    @override
    def slice(self, start: int, stop: int) -> Self:
        """Select the rows ``[start, stop)`` by position.

        This is the :term:`slice` selector, which counts the rows of a view from
        0. The positions are a :term:`half-open interval <Half-open interval>`,
        with ``start`` included and ``stop`` excluded, as in Python's built-in
        :class:`slice`. A negative position raises an error and does not count
        from the end. A ``stop`` past the last row raises an error too.
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.slice_at` selects rows by
        timestamp, and :meth:`~vassi.trajectory.view.TimestampedView.select_ranges`
        selects several ranges of rows at once.

        Args:
            start: Position of the first row.
            stop: Position after the last row.

        Returns:
            A :class:`~vassi.trajectory.trajectory.TrajectoryView` with
            ``stop - start`` rows.

        Raises:
            ValueError: If ``start`` or ``stop`` is outside ``[0, len(view)]``,
                or if ``start > stop``.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
            >>> trajectory = single_subject_trajectory()
            >>> trajectory
            TrajectoryView(len=10, keys=["t", "x"])
            >>> trajectory.slice(2, 6)
            TrajectoryView(len=4, keys=["t", "x"])
        """
        ...
    @override
    def slice_window(self, start: float, stop: float) -> Self:
        """Inherited from :meth:`SortedTimestampedView.slice_window <vassi.trajectory.view.SortedTimestampedView.slice_window>`, returning a :class:`~vassi.trajectory.trajectory.TrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> trajectory = gappy_trajectory()
            >>> trajectory
            TrajectoryView(len=4, keys=["t", "x"])
            >>> trajectory.slice_window(2.0, 4.0)
            TrajectoryView(len=2, keys=["t", "x"])
        """
        ...
    @override
    def select_columns(self, keys: list[str]) -> Self:
        """Keep only the named columns and the timestamp column.

        The timestamp column is kept even if ``keys`` does not name it.

        Args:
            keys: Names of the columns to keep. Each must be declared in the
                :attr:`~vassi.trajectory.view.TimestampedView.schema` of this view.

        Returns:
            A :class:`~vassi.trajectory.trajectory.TrajectoryView` with the same rows
            and only these columns. A complete or quantized trajectory stays
            complete or quantized.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.

        Example:
            >>> from vassi.doc_fixtures.trajectory import single_subject_trajectory
            >>> trajectory = single_subject_trajectory()
            >>> trajectory
            TrajectoryView(len=10, keys=["t", "x"])
            >>> trajectory.select_columns(["t"])
            TrajectoryView(len=10, keys=["t"])
        """
        ...
    @override
    def partition_by_sorted(
        self, keys: list[str]
    ) -> Sequence[tuple[Sequence[int | str], Self]]:
        """Partition a view whose rows are already grouped by ``keys``.

        Rows with the same values in ``keys`` must be next to each other. The
        view is split in a single pass, at each row where a value changes. A
        typical use is a categorical column with the successive phases of an
        experiment, for example a ``phase`` column with the labels
        ``"baseline"`` and then ``"stimulus"``.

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
            :class:`~vassi.trajectory.trajectory.TrajectoryView`. The parts of a
            complete or quantized trajectory are complete or quantized too. An
            empty view gives an empty list.

        Raises:
            KeyError: If a name in ``keys`` is not declared in the schema.
            DTypeError: If a column in ``keys`` is not discrete or has a
                trailing shape.
            ValueError: If the rows of a group are not next to each other. Use
                :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by` for
                such rows.

        Example:
            >>> from vassi.doc_fixtures.trajectory import partitionable_trajectory
            >>> trajectory = partitionable_trajectory()
            >>> trajectory
            TrajectoryView(len=4, keys=["phase", "t"])
            >>> group_key, sub = trajectory.partition_by_sorted(["phase"])[0]
            >>> group_key
            ['baseline']
            >>> sub
            TrajectoryView(len=2, keys=["phase", "t"])

        See Also:
            * :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by`, which
              accepts rows in any order. Each group it returns is a
              :class:`~vassi.trajectory.view.TimestampedView`.
        """
        ...
    @override
    def partition_by(
        self, keys: list[str]
    ) -> list[tuple[list[int | str], TimestampedView]]:
        """Partition the view by the values of ``keys``.

        Rows with the same values in ``keys`` form one group and do not have to
        be next to each other. The rows keep their order within a group, and its
        timestamps can have gaps. Each group is a
        :class:`~vassi.trajectory.view.TimestampedView`, even for a complete or
        quantized trajectory. To work with it as a trajectory again, call
        ``.sort().as_trajectory()``.

        If the rows are already grouped by ``keys``, use
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by_sorted`. It
        needs a single pass, and the parts of a complete or quantized trajectory
        stay complete or quantized.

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
            >>> from vassi.doc_fixtures.trajectory import hash_partitionable_trajectory
            >>> trajectory = hash_partitionable_trajectory()
            >>> trajectory
            TrajectoryView(len=4, keys=["phase", "t"])
            >>> groups = trajectory.partition_by(["phase"])
            >>> [group_key for group_key, _ in groups]
            [[0], [1]]
            >>> groups[0][1]
            TimestampedView(len=2, keys=["phase", "t"])

        See Also:
            * :meth:`~vassi.trajectory.trajectory.TrajectoryView.partition_by_sorted`,
              for rows that are already grouped by ``keys``. It keeps a complete
              or quantized trajectory complete or quantized.
        """
        ...
    @override
    def map_timestamps(self, transform: TimestampTransform) -> Self:
        """Apply a timestamp transform.

        Use this method to shift or rescale timestamps.
        ``TimestampTransform.grid(start, step)``, for example, turns raw
        timestamps into whole numbers that start at 0. The transform is applied
        after any transform that the view already has. It is computed when the
        timestamps are read, and column data is not copied.

        Args:
            transform: The :class:`~vassi.trajectory.TimestampTransform` to apply. The
                :attr:`~vassi.trajectory.TimestampTransform.scale` must be positive
                and finite after it is combined with an existing transform.

        Returns:
            A :class:`~vassi.trajectory.trajectory.TrajectoryView` with the same rows
            and the combined transform. A complete trajectory stays complete. A
            :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` accepts only
            a shift by a whole number.

        Raises:
            ValueError: If the combined scale is not positive and finite.

        Example:
            >>> from vassi.doc_fixtures.trajectory import gappy_trajectory
            >>> from vassi.trajectory import TimestampTransform
            >>> trajectory = gappy_trajectory()
            >>> rebased = trajectory.map_timestamps(TimestampTransform.grid(1.0, 1.0))
            >>> rebased.timestamps().tolist()
            [0.0, 1.0, 3.0, 4.0]
        """
        ...
    @override
    def __repr__(self) -> str: ...

class CompleteTrajectoryView(TrajectoryView[_Timestamp]):
    """Time series of one :term:`individual <Individual>` at evenly spaced
    timestamps, without gaps.

    :meth:`TrajectoryView.interpolate <vassi.trajectory.trajectory.TrajectoryView.interpolate>`
    returns this view of a :term:`trajectory <Trajectory>`, the time series of a
    single individual. The timestamps are spaced by one
    :term:`timestep <Timestep>`, the distance from one timestamp to the next,
    and every row lies within 1e-4 of a timestep of its expected position.
    Methods that select contiguous rows
    (:meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.slice`,
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.slice_at`,
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.slice_window`,
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.partition_by_sorted`)
    or columns
    (:meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.select_columns`)
    return a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` again.

    Three methods are only available for evenly spaced timestamps.
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.grid_transform` builds
    the transform that maps the timestamps to 0, 1, 2 and so on, and
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`
    applies it in one call.
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.try_quantize` then
    returns the rows as a
    :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`, without another
    interpolation.

    ``print(trajectory)`` shows ``CompleteTrajectoryView(len=4, keys=[...])``.

    Example:
        >>> import numpy as np
        >>> from vassi.columnar_store.store import DataStore
        >>> from vassi.trajectory import Schema
        >>> from vassi.trajectory.view import TimestampedView
        >>> schema = (
        ...     Schema().column("t", float, None).column("x", float, None).with_timestamp_key("t")
        ... )
        >>> t = np.arange(100, 104, dtype=np.float64)
        >>> x = np.arange(1.0, 5.0)
        >>> store = DataStore(schema).with_column("t", t).with_column("x", x)
        >>> trajectory = TimestampedView(store.as_view(), schema).sort().as_trajectory()
        >>> completed = trajectory.interpolate()
        >>> completed.is_complete()
        True
        >>> gridded = completed.map_timestamps_to_grid()
        >>> gridded.timestamps()[:4].tolist()
        [0.0, 1.0, 2.0, 3.0]
    """
    def grid_transform(self) -> TimestampTransform:
        """Build the transform that maps the timestamps to 0, 1, 2 and so on.

        The transform computes ``(t - start) / timestep``, where ``start`` is
        the first timestamp of this view after its active transform. Apply it
        with
        :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps`, or
        call
        :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`,
        which does both in one step. The stored timestamps stay the same.

        Returns:
            A :class:`~vassi.trajectory.TimestampTransform` whose
            :attr:`~vassi.trajectory.TimestampTransform.offset` is the first
            timestamp. Its :attr:`~vassi.trajectory.TimestampTransform.scale` is the
            inverse of the timestep.

        Raises:
            ValueError: If the trajectory is empty.
            ValueError: If the trajectory was completed from a single row and a
                timestep is not declared.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> completed = complete_trajectory()
            >>> transform = completed.grid_transform()
            >>> transform.offset, transform.scale
            (100.0, 1.0)
        """
        ...
    def map_timestamps_to_grid(self) -> CompleteTrajectoryView:
        """Map the timestamps to 0, 1, 2 and so on.

        Equivalent to ``map_timestamps(grid_transform())``. The raw timestamps
        stay the same, and the new ones are computed when they are read.

        Returns:
            A :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView` with the
            timestamps ``[0, 1, 2, ...]``.

        Raises:
            ValueError: If the trajectory is empty.
            ValueError: If the trajectory was completed from a single row and a
                timestep is not declared.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> completed = complete_trajectory()
            >>> gridded = completed.map_timestamps_to_grid()
            >>> gridded.timestamps()[:4].tolist()
            [0.0, 1.0, 2.0, 3.0]

        Warning:
            The first row of every trajectory is mapped to 0. Individuals of one
            group that start at different times are then no longer aligned. Apply
            the same
            :meth:`TimestampTransform.grid <vassi.trajectory.TimestampTransform.grid>`
            to all of them with
            :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps`
            instead.
        """
        ...
    def try_quantize(self) -> QuantizedTrajectoryView:
        """Return the view as a quantized one if its timestamps already allow it.

        The timestamps must be consecutive whole numbers at a timestep of ``1``,
        as they are after
        :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`.
        Unlike :meth:`~vassi.trajectory.trajectory.TrajectoryView.quantize`, this
        method does not interpolate and raises an error for other timestamps.

        Returns:
            A :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` of the
            same data.

        Raises:
            ValueError: If
                :meth:`~vassi.trajectory.trajectory.TrajectoryView.is_quantized` is
                ``False``. Call
                :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.map_timestamps_to_grid`
                first, or use
                :meth:`~vassi.trajectory.trajectory.TrajectoryView.quantize`, which
                interpolates.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> gridded = complete_trajectory().map_timestamps_to_grid()
            >>> gridded
            CompleteTrajectoryView(len=4, keys=["t", "x"])
            >>> gridded.try_quantize()
            QuantizedTrajectoryView(len=4, keys=["t", "x"])
        """
        ...
    @override
    def slice(self, start: int, stop: int) -> Self:
        """Inherited from :meth:`TrajectoryView.slice`, returning a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> completed = complete_trajectory()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["t", "x"])
            >>> completed.slice(1, 3)
            CompleteTrajectoryView(len=2, keys=["t", "x"])
        """
        ...
    @override
    def slice_at(self, start: _Timestamp, stop: _Timestamp) -> Self:
        """Inherited from :meth:`TrajectoryView.slice_at`, returning a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> completed = complete_trajectory()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["t", "x"])
            >>> completed.slice_at(101.0, 103.0)
            CompleteTrajectoryView(len=3, keys=["t", "x"])
        """
        ...
    @override
    def slice_window(self, start: float, stop: float) -> Self:
        """Inherited from :meth:`SortedTimestampedView.slice_window <vassi.trajectory.view.SortedTimestampedView.slice_window>`, returning a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> completed = complete_trajectory()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["t", "x"])
            >>> completed.slice_window(101.0, 103.0)
            CompleteTrajectoryView(len=3, keys=["t", "x"])
        """
        ...
    @override
    def select_columns(self, keys: list[str]) -> Self:
        """Inherited from :meth:`TrajectoryView.select_columns`, returning a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> completed = complete_trajectory()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["t", "x"])
            >>> completed.select_columns(["t"])
            CompleteTrajectoryView(len=4, keys=["t"])
        """
        ...
    @override
    def partition_by_sorted(
        self, keys: list[str]
    ) -> Sequence[tuple[Sequence[int | str], Self]]:
        """Inherited from :meth:`TrajectoryView.partition_by_sorted`, returning a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import partitionable_trajectory
            >>> completed = partitionable_trajectory().interpolate()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["phase", "t"])
            >>> group_key, sub = completed.partition_by_sorted(["phase"])[0]
            >>> group_key
            ['baseline']
            >>> sub
            CompleteTrajectoryView(len=2, keys=["phase", "t"])
        """
        ...
    @override
    def partition_by(
        self, keys: list[str]
    ) -> list[tuple[list[int | str], TimestampedView]]:
        """Inherited from :meth:`TrajectoryView.partition_by`, returning a :class:`~vassi.trajectory.view.TimestampedView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import hash_partitionable_trajectory
            >>> completed = hash_partitionable_trajectory().interpolate()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["phase", "t"])
            >>> groups = completed.partition_by(["phase"])
            >>> [group_key for group_key, _ in groups]
            [[0], [1]]
            >>> groups[0][1]
            TimestampedView(len=2, keys=["phase", "t"])
        """
        ...
    @override
    def map_timestamps(self, transform: TimestampTransform) -> Self:
        """Inherited from :meth:`TrajectoryView.map_timestamps`, returning a :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> from vassi.trajectory import TimestampTransform
            >>> completed = complete_trajectory()
            >>> completed
            CompleteTrajectoryView(len=4, keys=["t", "x"])
            >>> completed.map_timestamps(TimestampTransform.identity())
            CompleteTrajectoryView(len=4, keys=["t", "x"])
        """
        ...
    @override
    def __repr__(self) -> str: ...

class QuantizedTrajectoryView(CompleteTrajectoryView[int]):
    """Time series of one :term:`individual <Individual>` at consecutive
    whole-number timestamps.

    A :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` is a complete
    :term:`trajectory <Trajectory>`, the time series of a single individual
    without gaps. Its :term:`timestamps <Timestamp>`, the time values after the
    active timestamp transform, are consecutive whole numbers. Build one with
    :meth:`TrajectoryView.quantize <vassi.trajectory.trajectory.TrajectoryView.quantize>`,
    which interpolates if necessary, or with
    :meth:`~vassi.trajectory.trajectory.CompleteTrajectoryView.try_quantize` if the
    timestamps are already whole numbers.

    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.at` returns the row at
    a timestamp, and
    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.slice_at` takes
    integer timestamps as bounds.
    :attr:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.start_timestamp` and
    :attr:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.end_timestamp` are the
    first and the last timestamp.

    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.slice`,
    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.slice_at`,
    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.slice_window`,
    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.select_columns` and
    :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.partition_by_sorted`
    return a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView` again. So
    does :meth:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.map_timestamps`
    for a shift by a whole number.

    ``print(trajectory)`` shows ``QuantizedTrajectoryView(len=4, keys=[...])``.

    Example:
        >>> from vassi.doc_fixtures.trajectory import complete_trajectory
        >>> quantized = complete_trajectory().try_quantize()
        >>> quantized
        QuantizedTrajectoryView(len=4, keys=["t", "x"])
        >>> quantized.start_timestamp, quantized.end_timestamp
        (100, 103)
        >>> quantized.at(102).get("x")
        3.0
    """
    @property
    def start_timestamp(self) -> int:
        """Lowest timestamp value in the view, or 0 if the view is empty."""
        ...
    @property
    def end_timestamp(self) -> int:
        """Highest timestamp value in the view, or 0 if the view is empty."""
        ...
    def at(self, timestamp: int) -> Instance:
        """Return the row at a given timestamp.

        ``timestamp`` is a value on the time axis and not a row position. The
        row at timestamp ``t`` is at position ``t - start_timestamp``, and the
        two are the same only if
        :attr:`~vassi.trajectory.trajectory.QuantizedTrajectoryView.start_timestamp`
        is 0. The timestamp column of the returned row has the stored value,
        without the active timestamp transform.

        Args:
            timestamp: Integer timestamp. Must satisfy
                ``start_timestamp <= timestamp <= end_timestamp``.

        Returns:
            The row at ``timestamp`` as an :class:`~vassi.trajectory.view.Instance`.

        Raises:
            ValueError: If ``timestamp`` is outside the timestamp range, or the
                view is empty.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> quantized = complete_trajectory().try_quantize()
            >>> quantized.start_timestamp, quantized.end_timestamp
            (100, 103)
            >>> instance = quantized.at(102)
            >>> instance.get("x")
            3.0
        """
        ...
    @override
    def slice(self, start: int, stop: int) -> Self:
        """Inherited from :meth:`TrajectoryView.slice`, returning a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> quantized = complete_trajectory().try_quantize()
            >>> quantized
            QuantizedTrajectoryView(len=4, keys=["t", "x"])
            >>> quantized.slice(1, 3)
            QuantizedTrajectoryView(len=2, keys=["t", "x"])
        """
        ...
    @override
    def slice_at(self, start: int, stop: int) -> Self:
        """Inherited from :meth:`TrajectoryView.slice_at`, with integer bounds.

        The bounds are compared with the timestamps rounded to whole numbers. A
        row at 3.0000000000000004 is in a window that ends at 3.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> quantized = complete_trajectory().try_quantize()
            >>> quantized
            QuantizedTrajectoryView(len=4, keys=["t", "x"])
            >>> quantized.slice_at(101, 103)
            QuantizedTrajectoryView(len=3, keys=["t", "x"])
        """
        ...
    @override
    def slice_window(self, start: float, stop: float) -> Self:
        """Inherited from :meth:`SortedTimestampedView.slice_window <vassi.trajectory.view.SortedTimestampedView.slice_window>`, returning a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> quantized = complete_trajectory().try_quantize()
            >>> quantized
            QuantizedTrajectoryView(len=4, keys=["t", "x"])
            >>> quantized.slice_window(101.0, 103.0)
            QuantizedTrajectoryView(len=3, keys=["t", "x"])
        """
        ...
    @override
    def select_columns(self, keys: list[str]) -> Self:
        """Inherited from :meth:`TrajectoryView.select_columns`, returning a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> quantized = complete_trajectory().try_quantize()
            >>> quantized
            QuantizedTrajectoryView(len=4, keys=["t", "x"])
            >>> quantized.select_columns(["t"])
            QuantizedTrajectoryView(len=4, keys=["t"])
        """
        ...
    @override
    def partition_by_sorted(
        self, keys: list[str]
    ) -> Sequence[tuple[Sequence[int | str], Self]]:
        """Inherited from :meth:`TrajectoryView.partition_by_sorted`, returning a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import partitionable_trajectory
            >>> quantized = partitionable_trajectory().interpolate().try_quantize()
            >>> quantized
            QuantizedTrajectoryView(len=4, keys=["phase", "t"])
            >>> group_key, sub = quantized.partition_by_sorted(["phase"])[0]
            >>> group_key
            ['baseline']
            >>> sub
            QuantizedTrajectoryView(len=2, keys=["phase", "t"])
        """
        ...
    @override
    def partition_by(
        self, keys: list[str]
    ) -> list[tuple[list[int | str], TimestampedView]]:
        """Inherited from :meth:`TrajectoryView.partition_by`, returning a :class:`~vassi.trajectory.view.TimestampedView`.

        Example:
            >>> from vassi.doc_fixtures.trajectory import hash_partitionable_trajectory
            >>> quantized = hash_partitionable_trajectory().interpolate().try_quantize()
            >>> quantized
            QuantizedTrajectoryView(len=4, keys=["phase", "t"])
            >>> groups = quantized.partition_by(["phase"])
            >>> [group_key for group_key, _ in groups]
            [[0], [1]]
            >>> groups[0][1]
            TimestampedView(len=2, keys=["phase", "t"])
        """
        ...
    @override
    def map_timestamps(self, transform: TimestampTransform) -> Self:
        """Inherited from :meth:`TrajectoryView.map_timestamps`, returning a :class:`~vassi.trajectory.trajectory.QuantizedTrajectoryView`.

        The timestamps have to stay consecutive whole numbers, as in a shift by
        a whole number. For another transform, call
        :meth:`~vassi.trajectory.trajectory.TrajectoryView.interpolate` first, which
        returns the same rows as a
        :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`.

        Raises:
            ValueError: If the transformed timestamps are not consecutive whole
                numbers.

        Example:
            >>> from vassi.doc_fixtures.trajectory import complete_trajectory
            >>> from vassi.trajectory import TimestampTransform
            >>> quantized = complete_trajectory().try_quantize()
            >>> quantized.start_timestamp, quantized.end_timestamp
            (100, 103)
            >>> shifted = quantized.map_timestamps(TimestampTransform(100.0, 1.0))
            >>> shifted.start_timestamp, shifted.end_timestamp
            (0, 3)
        """
        ...
    @override
    def __repr__(self) -> str: ...
