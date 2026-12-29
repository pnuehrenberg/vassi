"""Statistics of features over a sliding window, for example their mean or maximum."""

from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray

from .. import InputData
from ..kernel import BaseKernel, Kernel

class WindowAggregator:
    """Compute statistics of features over a sliding window, for example their mean.

    The input is the output of a temporal :term:`kernel <Kernel>`, which computes
    features from the data of an animal. It is an array of shape
    ``(timestamps, features, dimensionality)``. Each :term:`feature <Feature>`,
    a named scalar or vector value, is summarized over the
    :term:`window <Window>`, an odd number of :term:`timestamps <Timestamp>`
    (time indices of the series) centered on the one that is computed.

    An aggregation is a statistic such as the mean, and a slice is a part of
    the window. Without slices, each aggregation is computed over the whole
    window. With slices, it is computed once for each of them. The number of
    output features is ``num_input_features * num_aggregations * num_slices``.
    With ``passthrough=True``, the output also contains the input values, and
    the number is ``num_input_features * (1 + num_aggregations * num_slices)``.

    The output columns are grouped by input feature. Each input feature has
    ``channels`` columns, which are ``num_aggregations * num_slices`` and one
    more with ``passthrough=True``. Feature ``f`` has the columns
    ``[f * channels, (f + 1) * channels)``. The input values come first, if
    they are included. The aggregations follow in their order, each with all of
    its slices. ``print(aggregator)`` shows
    ``WindowAggregator(window_size=7, aggregations=["mean", "median"], slices=[(0.0, 0.5), (0.5, 1.0)], passthrough=False)``.

    Example:
        >>> import numpy as np
        >>> from vassi.postural_features.window import WindowAggregator
        >>> aggregator = WindowAggregator(
        ...     window_size=7,
        ...     aggregations=["mean", "median"],
        ...     slices=[(0.0, 0.5), (0.5, 1.0)],
        ... )
        >>> data = np.random.default_rng(0).standard_normal((100, 3, 1))
        >>> aggregator.aggregate(data).shape
        (100, 12, 1)
        >>> raw_first = WindowAggregator(
        ...     window_size=7,
        ...     aggregations=["mean", "median"],
        ...     slices=[(0.0, 0.5), (0.5, 1.0)],
        ...     passthrough=True,
        ... )
        >>> windowed = raw_first.aggregate(data)
        >>> windowed.shape
        (100, 15, 1)
        >>> bool(np.array_equal(windowed[:, 0, 0], data[:, 0, 0]))
        True

    Note:
        At the start and the end of the series, a window is cut to the
        timestamps that exist. The first and the last ``window_size // 2``
        outputs summarize a shorter window. The fractions of a slice then refer
        to the length of this shorter window.
    """

    def __init__(
        self,
        window_size: int,
        aggregations: list[str | tuple[str, float]],
        slices: list[tuple[float, float]] | None = None,
        passthrough: bool = False,
    ) -> None:
        """Set the window size, the aggregations and the slices.

        Args:
            window_size: Number of timestamps in the centered window, an odd
                number.
            aggregations: One or more statistics. Each is one of the strings
                ``"min"``, ``"max"``, ``"mean"``, ``"median"``, or a tuple
                ``("quantile", q)`` with ``q`` in ``[0.0, 1.0]``. ``NaN``
                values are left out, and a window that contains only ``NaN``
                gives ``NaN``. A quantile or median between two values is
                interpolated linearly. The mean of a window that contains an
                infinity is that infinity, or ``NaN`` for infinities of both
                signs. The mean is computed from a running sum. A very large
                value therefore leaves a rounding error in the means of all
                later timestamps.
            slices: Parts of the window, as pairs ``(start, end)`` of fractions
                with ``0.0 <= start < end <= 1.0``. The start is rounded down
                to a whole timestamp, and the end is rounded up. A slice
                contains at least one timestamp, and two slices that meet
                inside the window can share one. ``None``, the default, stands
                for the whole window.
            passthrough: When ``True``, the output also contains the input
                value at the output timestamp, as the first column of each
                input feature. This includes the timestamps at the start and
                the end of the series. The number of output features increases
                to
                ``num_input_features * (1 + num_aggregations * num_slices)``.
                Defaults to ``False``.

        Raises:
            ValueError: If ``window_size`` is even or negative.
            ValueError: If ``aggregations`` is empty or contains an unknown
                name.
            ValueError: If a quantile ``q`` is outside ``[0.0, 1.0]``.
            ValueError: If ``slices`` is an empty list, or if a slice violates
                ``0.0 <= start < end <= 1.0``.
        """
        ...
    @overload
    def aggregate(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        order: Literal["C", "F"] = "F",
    ) -> NDArray[np.float64]: ...
    @overload
    def aggregate(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        out: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the statistics of a 3-D feature array.

        Args:
            data: Input array of shape
                ``(timestamps, features, dimensionality)``, usually the output
                of a kernel.
            at: Indices of the timestamps to compute, as a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`. The output has one row for
                each index, in the order of ``at``. The indices can be in any
                order and repeat, and must be non-negative and below the number
                of timestamps in the input. ``None``, the default, computes all
                timestamps.
            order: Memory layout of a new output array. ``"F"``, the default,
                is column-major and ``"C"`` is row-major. Leave it out if
                ``out`` is given, because that array has a layout already.
            out: Array of :class:`np.float64 <numpy.float64>` for the result,
                with the shape
                ``(out_timestamps, output_features, dimensionality)``. The
                result is written into it, and the same array is returned.

        Returns:
            A :class:`np.float64 <numpy.float64>` array of shape
            ``(out_timestamps, output_features, dimensionality)``.
            :meth:`~vassi.postural_features.window.WindowAggregator.num_output_features`
            gives the number ``output_features`` for the number of input
            features. ``out_timestamps`` is ``len(at)`` if ``at`` is given, and
            the number of timestamps in the input otherwise.

        Raises:
            ValueError: If ``order`` is neither ``"F"`` nor ``"C"``, or if it
                is ``"C"`` and ``out`` is given.
            ValueError: If ``out`` has the wrong shape, or if an index in
                ``at`` is negative or out of bounds.
            ValueError: If ``out`` is read-only or shares its memory with
                ``data``.
            ValueError: If the elements of ``out`` are not aligned in memory,
                as in a field of a record array.
            TypeError: If ``at`` is not a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`.
            TypeError: If ``data`` or ``out`` is not a 3-D array of
                :class:`np.float64 <numpy.float64>`.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features.window import WindowAggregator
            >>> aggregator = WindowAggregator(window_size=5, aggregations=["mean"])
            >>> data = np.random.default_rng(0).standard_normal((100, 3, 1))
            >>> aggregator.aggregate(data).shape
            (100, 3, 1)
        """
        ...
    @overload
    def aggregate_2d(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        order: Literal["C", "F"] = "F",
    ) -> NDArray[np.float64]: ...
    @overload
    def aggregate_2d(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        out: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the statistics of a 2-D feature array.

        Use this method for features with a single component. It treats
        ``data`` as an array of shape ``(timestamps, features, 1)`` and leaves
        out the last axis of the result.

        Args:
            data: Input array of shape ``(timestamps, features)``.
            at: Indices of the timestamps to compute, as a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`. The output has one row for
                each index, in the order of ``at``. The indices can be in any
                order and repeat, and must be non-negative and below the number
                of timestamps in the input. ``None``, the default, computes all
                timestamps.
            order: Memory layout of a new output array. ``"F"``, the default,
                is column-major and ``"C"`` is row-major. Leave it out if
                ``out`` is given, because that array has a layout already.
            out: Array of :class:`np.float64 <numpy.float64>` for the result,
                with the shape ``(out_timestamps, output_features)``. The
                result is written into it, and the same array is returned.

        Returns:
            A :class:`np.float64 <numpy.float64>` array of shape
            ``(out_timestamps, output_features)``.
            :meth:`~vassi.postural_features.window.WindowAggregator.num_output_features`
            gives the number ``output_features`` for the number of input
            features. ``out_timestamps`` is ``len(at)`` if ``at`` is given, and
            the number of timestamps in the input otherwise.

        Raises:
            ValueError: If ``order`` is neither ``"F"`` nor ``"C"``, or if it
                is ``"C"`` and ``out`` is given.
            ValueError: If ``out`` has the wrong shape, or if an index in
                ``at`` is negative or out of bounds.
            ValueError: If ``out`` is read-only or shares its memory with
                ``data``.
            ValueError: If the elements of ``out`` are not aligned in memory,
                as in a field of a record array.
            TypeError: If ``at`` is not a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`.
            TypeError: If ``data`` or ``out`` is not a 2-D array of
                :class:`np.float64 <numpy.float64>`.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features.window import WindowAggregator
            >>> aggregator = WindowAggregator(window_size=5, aggregations=["mean"])
            >>> data = np.random.default_rng(0).standard_normal((100, 3))
            >>> aggregator.aggregate_2d(data).shape
            (100, 3)
        """
        ...
    @overload
    def aggregate_1d(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        order: Literal["C", "F"] = "F",
    ) -> NDArray[np.float64]: ...
    @overload
    def aggregate_1d(
        self,
        data: NDArray[np.float64],
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        out: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the statistics of a single scalar feature.

        The method treats ``data`` as an array of shape ``(timestamps, 1, 1)``.
        The result has one column for each output feature.

        Args:
            data: Input array of shape ``(timestamps,)``.
            at: Indices of the timestamps to compute, as a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`. The output has one row for
                each index, in the order of ``at``. The indices can be in any
                order and repeat, and must be non-negative and below the number
                of timestamps in the input. ``None``, the default, computes all
                timestamps.
            order: Memory layout of a new output array. ``"F"``, the default,
                is column-major and ``"C"`` is row-major. Leave it out if
                ``out`` is given, because that array has a layout already.
            out: Array of :class:`np.float64 <numpy.float64>` for the result,
                with the shape ``(out_timestamps, output_features)``. The
                result is written into it, and the same array is returned.

        Returns:
            A :class:`np.float64 <numpy.float64>` array of shape
            ``(out_timestamps, output_features)``.
            :meth:`~vassi.postural_features.window.WindowAggregator.num_output_features`
            gives the number ``output_features`` for one input feature.
            ``out_timestamps`` is ``len(at)`` if ``at`` is given, and the
            number of timestamps in the input otherwise.

        Raises:
            ValueError: If ``order`` is neither ``"F"`` nor ``"C"``, or if it
                is ``"C"`` and ``out`` is given.
            ValueError: If ``out`` has the wrong shape, or if an index in
                ``at`` is negative or out of bounds.
            ValueError: If ``out`` is read-only or shares its memory with
                ``data``.
            ValueError: If the elements of ``out`` are not aligned in memory,
                as in a field of a record array.
            TypeError: If ``at`` is not a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`.
            TypeError: If ``data`` or ``out`` is not an array of
                :class:`np.float64 <numpy.float64>` with the right number of
                axes, 1 for ``data`` and 2 for ``out``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features.window import WindowAggregator
            >>> aggregator = WindowAggregator(window_size=5, aggregations=["mean", "median"])
            >>> signal = np.random.default_rng(0).standard_normal(100)
            >>> aggregator.aggregate_1d(signal).shape
            (100, 2)
        """
        ...
    def num_output_features(self, num_input_features: int) -> int:
        """Return the number of output features for a number of input features.

        Args:
            num_input_features: Number of features in the input array.

        Returns:
            The number of output features,
            ``num_input_features * num_aggregations * num_slices``, or
            ``num_input_features * (1 + num_aggregations * num_slices)`` with
            ``passthrough=True``.

        Raises:
            ValueError: If ``num_input_features`` is negative.

        Example:
            >>> from vassi.postural_features.window import WindowAggregator
            >>> aggregator = WindowAggregator(window_size=5, aggregations=["min", "max"])
            >>> aggregator.num_output_features(3)
            6
        """
        ...
    @property
    def window_size(self) -> int:
        """Number of timestamps in the centered window."""
        ...

def sliding_metric(
    data: NDArray[np.float64],
    *,
    window_size: int,
    aggregation: str | tuple[str, float],
    at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
) -> NDArray[np.float64]:
    """Compute one statistic of a 1-D time series over a sliding window.

    The statistic is computed over the :term:`window <Window>`, an odd number
    of :term:`timestamps <Timestamp>` (time indices of the series) centered on
    the one that is computed. ``NaN`` values are left out, and a window that
    contains only ``NaN`` gives ``NaN``. At the start and the end of the
    series, the window is cut to the timestamps that exist. Use
    :class:`~vassi.postural_features.window.WindowAggregator` for several
    aggregations, for slices of the window, or for an array with several
    :term:`features <Feature>` (named scalar or vector values).

    All parameters except ``data`` are keyword-only.
    ``functools.partial(sliding_metric, window_size=..., aggregation=...)``
    gives a function of ``data`` alone.

    Args:
        data: Time series of shape ``(timestamps,)``.
        window_size: Number of timestamps in the centered window, an odd
            number.
        aggregation: The statistic, one of the strings ``"min"``, ``"max"``,
            ``"mean"``, ``"median"``, or a tuple ``("quantile", q)`` with ``q``
            in ``[0.0, 1.0]``.
        at: Indices of the timestamps to compute, as a 1-D array of
            :class:`np.int64 <numpy.int64>` or
            :class:`np.uint64 <numpy.uint64>`. The output has one value for
            each index, in the order of ``at``. The indices can be in any order
            and repeat, and must be non-negative and below the number of
            timestamps in the input. ``None``, the default, computes all
            timestamps.

    Returns:
        A :class:`np.float64 <numpy.float64>` array of shape ``(timestamps,)``,
        or ``(len(at),)`` if ``at`` is given.

    Raises:
        ValueError: If ``aggregation`` is unknown.
        ValueError: If ``window_size`` is even or negative.
        ValueError: If a quantile ``q`` is outside ``[0.0, 1.0]``.
        ValueError: If an index in ``at`` is negative or out of bounds.
        TypeError: If ``at`` is not a 1-D array of
            :class:`np.int64 <numpy.int64>` or
            :class:`np.uint64 <numpy.uint64>`.
        TypeError: If ``data`` is not a 1-D array of
            :class:`np.float64 <numpy.float64>`.

    Example:
        >>> import numpy as np
        >>> from vassi.postural_features.window import sliding_metric
        >>> signal = np.random.default_rng(0).standard_normal(100)
        >>> smoothed = sliding_metric(signal, window_size=5, aggregation="mean")
        >>> smoothed.shape
        (100,)
        >>> q25 = sliding_metric(signal, window_size=11, aggregation=("quantile", 0.25))
        >>> q25.shape
        (100,)
    """
    ...

class WindowedKernel(BaseKernel):
    """Kernel that computes features and their statistics over a sliding window.

    It combines a temporal :term:`kernel <Kernel>`, which computes features from
    the data of an animal, with a
    :class:`~vassi.postural_features.window.WindowAggregator`.
    :meth:`~vassi.postural_features.window.WindowedKernel.compute` computes the
    :term:`features <Feature>`, named scalar or vector values, and then their
    statistics over the :term:`window <Window>`, an odd number of
    :term:`timestamps <Timestamp>` (time indices of the series) centered on the
    one that is computed. Otherwise you can use it like a
    :class:`~vassi.postural_features.kernel.Kernel`. Both have the base class
    :class:`~vassi.postural_features.kernel.BaseKernel`.

    :attr:`~vassi.postural_features.window.WindowedKernel.required_sources` and
    :attr:`~vassi.postural_features.window.WindowedKernel.required_static_sources`
    list the names of the sources, the input arrays that
    :meth:`~vassi.postural_features.window.WindowedKernel.compute` needs in its
    :class:`~vassi.postural_features.InputData`. ``print(windowed)`` shows
    ``WindowedKernel(num_features=1, dimensionality=1, window_size=9, required_sources=["pose"])``.

    Note:
        A kernel is safe to use across threads, and the same kernel can be
        reused on many inputs.

    Example:
        >>> import numpy as np
        >>> from vassi.postural_features import InputData, Layout
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> from vassi.postural_features.window import WindowAggregator, WindowedKernel
        >>> mouse = Layout().entry("nose").entry("neck").entry("tail_base")
        >>> pose = Point("pose", mouse)
        >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
        >>> kernel = displacement.magnitude().compile()
        >>> aggregator = WindowAggregator(window_size=9, aggregations=["min", "max", "mean"])
        >>> windowed = WindowedKernel(kernel, aggregator)
        >>> pose_array = np.random.default_rng(0).standard_normal((100, 3, 2))
        >>> windowed.compute(InputData().add("pose", pose_array)).shape
        (100, 3, 1)
    """

    def __init__(self, kernel: Kernel, aggregator: WindowAggregator) -> None:
        """Combine a compiled temporal kernel with a sliding-window aggregator.

        Args:
            kernel: Compiled temporal kernel that computes the
                :term:`features <Feature>`, named scalar or vector values. A
                :term:`static kernel <Static kernel>`, which has an output
                without a time axis, is not supported.
            aggregator: Aggregator for the output of the kernel. Several
                :class:`~vassi.postural_features.window.WindowedKernel` objects can
                use the same one.

        Raises:
            TypeError: If ``kernel`` is not a temporal
                :class:`~vassi.postural_features.kernel.Kernel`.
        """
        ...
    @property
    def aggregator(self) -> WindowAggregator:
        """The :class:`~vassi.postural_features.window.WindowAggregator` that
        computes the statistics.
        """
        ...
    @property
    def kernel(self) -> Kernel:
        """The temporal :class:`~vassi.postural_features.kernel.Kernel` that computes
        the features.
        """
        ...
    @overload
    def compute(
        self,
        inputs: InputData,
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        order: Literal["C", "F"] = "F",
    ) -> NDArray[np.float64]: ...
    @overload
    def compute(
        self,
        inputs: InputData,
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        out: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the features and their statistics over the sliding window.

        If ``at`` is given, the kernel computes only the timestamps inside the
        windows of these indices.

        Args:
            inputs: Container with the source arrays that the kernel needs. The
                names are listed in
                :attr:`~vassi.postural_features.window.WindowedKernel.required_sources`
                and
                :attr:`~vassi.postural_features.window.WindowedKernel.required_static_sources`.
            at: Indices of the timestamps to compute, as a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`. The output has one row for
                each index, in the order of ``at``. The indices can be in any
                order and repeat, and must be non-negative and below the number
                of timestamps in the input. ``None``, the default, computes all
                timestamps.
            order: Memory layout of a new output array. ``"F"``, the default,
                is column-major and ``"C"`` is row-major. Leave it out if
                ``out`` is given, because that array has a layout already.
            out: Array of :class:`np.float64 <numpy.float64>` for the result,
                with the shape
                ``(out_timestamps, num_features, dimensionality)``. The result
                is written into it, and the same array is returned.

        Returns:
            A :class:`np.float64 <numpy.float64>` array of shape
            ``(out_timestamps, num_features, dimensionality)``.
            ``out_timestamps`` is ``len(at)`` if ``at`` is given, and the
            number of timestamps in the input otherwise.

        Raises:
            ValueError: If a source is missing from ``inputs``, or if its
                number of points or of values per point does not match the
                expression that reads it.
            ValueError: If ``order`` is neither ``"F"`` nor ``"C"``, or if it
                is ``"C"`` and ``out`` is given.
            ValueError: If ``out`` has the wrong shape.
            ValueError: If ``out`` is read-only.
            ValueError: If the elements of ``out`` are not aligned in memory,
                as in a field of a record array.
            ValueError: If an index in ``at`` is negative or out of bounds.
            TypeError: If ``at`` is not a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`.
            TypeError: If ``out`` is not a 3-D array of
                :class:`np.float64 <numpy.float64>`.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData, Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> from vassi.postural_features.window import WindowAggregator, WindowedKernel
            >>> mouse = Layout().entry("nose").entry("neck").entry("tail_base")
            >>> pose = Point("pose", mouse)
            >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
            >>> kernel = displacement.magnitude().compile()
            >>> aggregator = WindowAggregator(window_size=9, aggregations=["mean"])
            >>> windowed = WindowedKernel(kernel, aggregator)
            >>> pose_array = np.random.default_rng(0).standard_normal((100, 3, 2))
            >>> windowed.compute(InputData().add("pose", pose_array)).shape
            (100, 1, 1)
        """
        ...
    def output_shape(self, t_len: int) -> tuple[int, int, int]:
        """Return the shape of the output for an input of ``t_len`` timestamps.

        Args:
            t_len: Number of input timestamps, or ``len(at)`` for a computation
                with ``at``.

        Returns:
            A triple ``(t_len, num_features, dimensionality)``.

        Raises:
            ValueError: If ``t_len`` is negative.

        Example:
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> from vassi.postural_features.window import WindowAggregator, WindowedKernel
            >>> aggregator = WindowAggregator(window_size=5, aggregations=["min", "max"])
            >>> WindowedKernel(Point("pose", 4).compile(), aggregator).output_shape(100)
            (100, 8, 2)
        """
        ...
    @property
    def required_sources(self) -> list[str]:
        """Names of the temporal sources that
        :meth:`~vassi.postural_features.window.WindowedKernel.compute` needs in its
        input, in sorted order.
        """
        ...
    @property
    def required_static_sources(self) -> list[str]:
        """Names of the static sources that
        :meth:`~vassi.postural_features.window.WindowedKernel.compute` needs in its
        input, in sorted order.
        """
        ...
    def names(
        self, *, depth: int | None = 0, max_args: int = 4, max_reduce_args: int = 4
    ) -> list[str]:
        """Return the names of the output features, one per feature.

        Each name consists of the aggregation, the window and the name of the
        feature in the kernel. Feature ``f`` with the aggregation ``a`` has the
        name ``"<a>[window=W](<f>)"``, or ``"<a>[window=W, start:end](<f>)"``
        for a slice from ``start`` to ``end``. The quantile ``0.25`` is written
        as ``q0.25``, and the quantile ``0.5`` as ``median``. Quantiles and the
        start and end of a slice are rounded to two decimals, as in
        ``0.00:0.33``. If this gives two quantiles of the aggregator the same
        number, all of its quantiles are written with more decimals, as many as
        are needed to tell them apart, for example ``q0.250`` and ``q0.251``.
        The same applies to its slices.

        If the aggregator was created with ``passthrough=True``, the output
        also contains the input values of each feature. They have the name of
        the feature in the kernel, and this name comes before the other names
        of the feature.

        Args:
            depth: How far the names of the features in the kernel are
                expanded. ``0``, the default, shows the outermost name, such as
                ``speed(...)`` or a name that you gave with
                :meth:`~vassi.postural_features.expressions.Expression.define`. A
                positive integer replaces that many levels of names with the
                operations behind them. ``None`` replaces all of them and shows
                the full structure.
            max_args: Largest number of arguments in such a name. If there are
                more, a count replaces the last ones, as in
                ``total(a.0, b.0, c.0, +3 more)``. The count is one of the
                ``max_args`` entries. Defaults to ``4``.
            max_reduce_args: The same limit for the name of a reduction such as
                ``sum()``. Defaults to ``4``.

        Returns:
            A list of length ``num_features`` with one name per output feature,
            in the order of the output.

        Raises:
            ValueError: If ``depth``, ``max_args`` or ``max_reduce_args`` is
                negative.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> from vassi.postural_features.window import WindowAggregator, WindowedKernel
            >>> mouse = Layout().entry("nose").entry("neck")
            >>> pose = Point("pose", mouse)
            >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
            >>> kernel = displacement.magnitude().compile()
            >>> aggregator = WindowAggregator(window_size=5, aggregations=["mean"])
            >>> windowed = WindowedKernel(kernel, aggregator)
            >>> windowed.names()
            ['mean[window=5](magnitude(displacement(pose.nose, pose.neck)))']

        See Also:
            * :meth:`~vassi.postural_features.kernel.Kernel.names` for the time in
              the name of a feature, such as ``pose.0.t(-1)``.
        """
        ...
