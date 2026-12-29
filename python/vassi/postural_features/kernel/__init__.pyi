"""Compiled kernels that compute features from input arrays."""

import numpy as np
from numpy.typing import NDArray

from .. import InputData

class BaseKernel:
    """Base class of all kernels, the compiled form of expressions.

    A :term:`kernel <Kernel>` computes :term:`features <Feature>`, named values
    such as distances or angles, from input arrays, which are called sources.
    :class:`~vassi.postural_features.kernel.Kernel` is for temporal input and
    :class:`~vassi.postural_features.kernel.StaticKernel` for static input, which does
    not have a time axis. ``.compile()`` on an expression and
    :func:`~vassi.postural_features.load_config` return one of these two.
    :class:`~vassi.postural_features.window.WindowedKernel` is also derived from this
    class.
    :attr:`~vassi.postural_features.kernel.BaseKernel.num_features` and
    :attr:`~vassi.postural_features.kernel.BaseKernel.dimensionality` describe the shape
    of the output of all of them.

    Note:
        A kernel is safe to use across threads.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> mouse = Layout().entry("nose").entry("neck")
        >>> pose = Point("pose", mouse)
        >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
        >>> kernel = displacement.magnitude().compile()
        >>> kernel.num_features, kernel.dimensionality
        (1, 1)
    """

    @property
    def num_features(self) -> int:
        """Number of output features."""
        ...
    @property
    def dimensionality(self) -> int:
        """Number of values per feature, ``1`` for scalars and ``2`` for points and
        vectors.
        """
        ...

class Kernel(BaseKernel):
    """Kernel that computes features from temporal sources.

    A :term:`kernel <Kernel>`, the compiled form of an expression, is returned by
    ``.compile()`` on a temporal expression.
    :meth:`~vassi.postural_features.kernel.Kernel.compute` computes the
    :term:`features <Feature>`, the named output values, from an
    :class:`~vassi.postural_features.InputData`. The input must contain the sources,
    the named arrays that are listed in
    :attr:`~vassi.postural_features.kernel.Kernel.required_sources` and
    :attr:`~vassi.postural_features.kernel.Kernel.required_static_sources`. A typical
    temporal source is a :term:`pose <Posture>` array, the
    ``(timestamps, keypoints, 2)`` coordinates of one individual.

    The output is an array with three axes. The first axis is the
    :term:`timestamp <Timestamp>`, one time index of the series, the second the
    feature and the third its values. The third axis has a length of ``1`` for
    scalar features and of ``2`` for the x/y of points or vectors.
    :meth:`~vassi.postural_features.kernel.Kernel.names` returns a readable name for
    each feature, and :meth:`~vassi.postural_features.kernel.Kernel.output_shape` the
    shape of the output for a given number of timestamps.

    ``print(kernel)`` shows
    ``Kernel(num_features=N, dimensionality=D, required_sources=[...], required_static_sources=[...])``.

    Note:
        A kernel is safe to use across threads, and the same kernel can be
        reused on many inputs.

    Example:
        >>> import numpy as np
        >>> from vassi.postural_features import InputData
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
        >>> kernel = displacement.magnitude().compile()
        >>> pose_array = np.random.default_rng(0).standard_normal((100, 6, 2))
        >>> kernel.compute(InputData().add("pose", pose_array)).shape
        (100, 1, 1)
    """

    def compute(
        self,
        inputs: InputData,
        *,
        at: NDArray[np.int64] | NDArray[np.uint64] | None = None,
        out: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute the features from the arrays in ``inputs``.

        The arrays are not copied. The timestamps are computed in parallel.

        Args:
            inputs: Container with the source arrays that the kernel needs.
                The names are listed in
                :attr:`~vassi.postural_features.kernel.Kernel.required_sources` and
                :attr:`~vassi.postural_features.kernel.Kernel.required_static_sources`.
            at: Indices of the timestamps to compute, as a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`. The output has one row for
                each index, in the order of ``at``. The indices can be in any
                order and repeat, and must be non-negative and below the number
                of timestamps in the input. ``None``, the default, computes all
                timestamps.
            out: Array of :class:`np.float64 <numpy.float64>` for the result,
                with the shape ``(out_timestamps, num_features, dimensionality)``.
                It must be C-contiguous, the memory layout that ``np.empty``
                creates by default. The result is written into it, and the same
                array is returned. ``None``, the default, creates a new array.

        Returns:
            A :class:`np.float64 <numpy.float64>` array of shape
            ``(out_timestamps, num_features, dimensionality)``.
            ``out_timestamps`` is ``len(at)`` if ``at`` is given, and the
            number of timestamps in the input otherwise.

        Raises:
            ValueError: If a source is missing from ``inputs``, or if its
                number of points or of values per point does not match the
                expression that reads it.
            ValueError: If an index in ``at`` is negative or out of bounds.
            ValueError: If ``out`` has the wrong shape or is not C-contiguous.
            ValueError: If ``out`` is read-only.
            ValueError: If the elements of ``out`` are not aligned in memory,
                as in a field of a record array.
            TypeError: If ``at`` is not a 1-D array of
                :class:`np.int64 <numpy.int64>` or
                :class:`np.uint64 <numpy.uint64>`.
            TypeError: If ``out`` is not a 3-D array of
                :class:`np.float64 <numpy.float64>`.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
            >>> pose = point_six_keypoints()
            >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
            >>> kernel = displacement.magnitude().compile()
            >>> pose_array = np.random.default_rng(0).standard_normal((100, 6, 2))
            >>> inputs = InputData().add("pose", pose_array)
            >>> dense = kernel.compute(inputs)
            >>> sparse = kernel.compute(inputs, at=np.array([0, 50, 99]))
            >>> dense.shape, sparse.shape
            ((100, 1, 1), (3, 1, 1))

        Warning:
            ``out`` must not share memory with an array in ``inputs``. Otherwise
            the kernel reads values that it has already overwritten, and the
            features are wrong without an error.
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
            >>> Point("pose", 4).compile().output_shape(100)
            (100, 4, 2)
        """
        ...
    @property
    def required_sources(self) -> list[str]:
        """Names of the temporal sources that
        :meth:`~vassi.postural_features.kernel.Kernel.compute` needs in its
        input, in sorted order.
        """
        ...
    @property
    def required_static_sources(self) -> list[str]:
        """Names of the static sources that
        :meth:`~vassi.postural_features.kernel.Kernel.compute` needs in its
        input, in sorted order.
        """
        ...
    def names(
        self, *, depth: int | None = 0, max_args: int = 4, max_reduce_args: int = 4
    ) -> list[str]:
        """Return the names of the output features, one per feature.

        Each name shows how its feature is computed from the sources. Functions
        such as :func:`~vassi.postural_features.common.distance` and the method
        :meth:`~vassi.postural_features.expressions.Expression.define` give names to
        parts of the computation. Such a name is shown in place of the operations
        behind it, and ``depth`` sets how many levels of names are expanded.
        Arithmetic is shown as in ``(a.0 + b.0) * 2``, with parentheses where the
        order of the operations needs them.

        A suffix shows the time in :term:`timestamps <Timestamp>`, the time
        indices of the series. ``pose.0.t(-1)`` is point 0 one timestamp
        earlier. ``pose.0.dt(2)`` is its change over two timestamps divided by
        2: later minus earlier for a positive number, earlier minus later for a
        negative one. Where a name shows the operations, a division by time is
        written as ``/ dt(...)``.

        Args:
            depth: How far the names are expanded. ``0``, the default, shows the
                outermost name, such as ``distance(...)`` or a name that you gave
                with :meth:`~vassi.postural_features.expressions.Expression.define`. A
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
            >>> mouse = Layout().entry("nose").entry("neck")
            >>> pose = Point("pose", mouse)
            >>> displacement = pose.select(["nose"]).to(pose.select(["neck"]), cross=False)
            >>> kernel = displacement.magnitude().compile()
            >>> kernel.names()
            ['magnitude(displacement(pose.nose, pose.neck))']
        """
        ...

class StaticKernel(BaseKernel):
    """Kernel that computes features from static sources.

    A :term:`static kernel <Static kernel>`, a kernel for input without a time
    axis, is returned by ``.compile()`` on a static expression.
    :meth:`~vassi.postural_features.kernel.StaticKernel.compute` computes the
    :term:`features <Feature>`, the named output values, from an
    :class:`~vassi.postural_features.InputData`. The input must contain the sources,
    the named arrays that are listed in
    :attr:`~vassi.postural_features.kernel.StaticKernel.required_static_sources`.

    The output is an array with two axes. The first axis is the feature and the
    second its values. The second axis has a length of ``1`` for scalar features
    and of ``2`` for the x/y of points or vectors.
    :meth:`~vassi.postural_features.kernel.StaticKernel.names` returns a readable name
    for each feature, and
    :attr:`~vassi.postural_features.kernel.StaticKernel.output_shape` is the shape of
    the output.

    ``print(kernel)`` shows
    ``StaticKernel(num_features=N, dimensionality=D, required_static_sources=[...])``.

    Note:
        A kernel is safe to use across threads, and the same kernel can be
        reused on many inputs.

    Example:
        >>> import numpy as np
        >>> from vassi.postural_features import InputData, Layout
        >>> from vassi.postural_features.expressions.static import StaticPoint
        >>> ref_layout = Layout().entry("a").entry("b").entry("c")
        >>> reference = StaticPoint("reference", ref_layout)
        >>> start, end = reference.select(["a", "b"]), reference.select(["b", "c"])
        >>> kernel = start.to(end, cross=False).magnitude().compile()
        >>> reference_array = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        >>> kernel.compute(InputData().add_static("reference", reference_array)).shape
        (2, 1)
    """

    def compute(self, inputs: InputData) -> NDArray[np.float64]:
        """Compute the features from the static arrays in ``inputs``.

        Args:
            inputs: Container with the source arrays that the kernel needs.
                The names are listed in
                :attr:`~vassi.postural_features.kernel.StaticKernel.required_static_sources`.

        Returns:
            A :class:`np.float64 <numpy.float64>` array of shape ``(num_features, dimensionality)``.

        Raises:
            ValueError: If a source is missing from ``inputs``, or if its
                number of points or of values per point does not match the
                expression that reads it.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData, Layout
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> ref_layout = Layout().entry("a").entry("b").entry("c")
            >>> reference = StaticPoint("reference", ref_layout)
            >>> start, end = reference.select(["a", "b"]), reference.select(["b", "c"])
            >>> kernel = start.to(end, cross=False).magnitude().compile()
            >>> reference_array = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
            >>> kernel.compute(InputData().add_static("reference", reference_array))
            array([[1.],
                   [1.]])
        """
        ...
    @property
    def output_shape(self) -> tuple[int, int]:
        """Shape of the output, ``(num_features, dimensionality)``."""
        ...
    @property
    def required_static_sources(self) -> list[str]:
        """Names of the static sources that
        :meth:`~vassi.postural_features.kernel.StaticKernel.compute` needs in its
        input, in sorted order.
        """
        ...
    def names(
        self, *, depth: int | None = 0, max_args: int = 4, max_reduce_args: int = 4
    ) -> list[str]:
        """Return the names of the output features, one per feature.

        Each name shows how its feature is computed from the sources. Functions
        such as :func:`~vassi.postural_features.common.distance` and the method
        :meth:`~vassi.postural_features.expressions.Expression.define` give names to
        parts of the computation. Such a name is shown in place of the operations
        behind it, and ``depth`` sets how many levels of names are expanded.
        Arithmetic is shown as in ``(a.0 + b.0) * 2``, with parentheses where the
        order of the operations needs them.

        Args:
            depth: How far the names are expanded. ``0``, the default, shows the
                outermost name, such as ``distance(...)`` or a name that you gave
                with :meth:`~vassi.postural_features.expressions.Expression.define`. A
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
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> ref_layout = Layout().entry("a").entry("b").entry("c")
            >>> reference = StaticPoint("reference", ref_layout)
            >>> start, end = reference.select(["a", "b"]), reference.select(["b", "c"])
            >>> kernel = start.to(end, cross=False).magnitude().compile()
            >>> kernel.names()
            ['magnitude(displacement(reference.a, reference.b))', 'magnitude(displacement(reference.b, reference.c))']
        """
        ...
