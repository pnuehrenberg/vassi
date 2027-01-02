"""Expressions that describe how postural features are computed, and their base classes.

:term:`Features <Feature>` are named values, such as distances or angles, that
are derived from tracked positions. An expression describes how features are
computed from the input arrays, which are called sources. It does not contain
data. The methods of an expression return new expressions, and in this way you
combine them into a description of all your features.
:meth:`~vassi.postural_features.expressions.Expression.compile` turns this
description into a :term:`kernel <Kernel>`, an object that computes the
features from the input arrays. A static expression compiles to a
:term:`static kernel <Static kernel>`, a kernel for input without a time axis.

The expressions that you use are in two modules.
:mod:`~vassi.postural_features.expressions.temporal` contains the classes
:class:`~vassi.postural_features.expressions.temporal.Point`,
:class:`~vassi.postural_features.expressions.temporal.Vector` and
:class:`~vassi.postural_features.expressions.temporal.Scalar` for values that change
over time, and their shifted counterparts
:class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`,
:class:`~vassi.postural_features.expressions.temporal.ShiftedVector` and
:class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`.
:mod:`~vassi.postural_features.expressions.static` contains
:class:`~vassi.postural_features.expressions.static.StaticPoint`,
:class:`~vassi.postural_features.expressions.static.StaticVector` and
:class:`~vassi.postural_features.expressions.static.StaticScalar` for values that do
not change over time, such as the position of a nest.

This package contains the base classes of these expressions.
:class:`~vassi.postural_features.expressions.Expression` is the base class of all of
them. Its attribute
:attr:`~vassi.postural_features.expressions.Expression.cardinality` is the number of
output features, and its method
:meth:`~vassi.postural_features.expressions.Expression.names` returns a name for each
of them. :class:`~vassi.postural_features.expressions.UnshiftedExpression` and
:class:`~vassi.postural_features.expressions.ShiftedExpression` are the base classes
of the temporal expressions. They differ in their
:term:`shift state <Shift state>`, which is shifted if an offset in time was
applied, and unshifted otherwise.
:class:`~vassi.postural_features.expressions.StaticExpression` is the base class of
the static expressions. The examples of these three classes show how to check
the kind of an expression with ``isinstance``.

Methods that pair the features of two expressions, for example
:meth:`Vector.angle <vassi.postural_features.expressions.temporal.Vector.angle>`,
:meth:`Vector.project <vassi.postural_features.expressions.temporal.Vector.project>`
and arithmetic such as
:meth:`Scalar.add <vassi.postural_features.expressions.temporal.Scalar.add>`, have an
argument ``cross``. It sets which features form a pair. With ``cross=False``,
the features are paired one to one. A single feature on one side is paired with
every feature of the other. If the numbers of features differ and neither is
``1``, the method raises :exc:`ValueError`. With ``cross=True``, every feature
of the first expression is paired with every feature of the second. The pairs
are in the order ``(a0, b0)``, ``(a0, b1)``, then ``(a1, b0)``, and their
number is the product of both numbers of features.

A shift in time, for example with
:meth:`Point.shift <vassi.postural_features.expressions.temporal.Point.shift>`, pairs
features and offsets in the same way. With ``cross=True``, the result has all
offsets of the first feature, then all offsets of the second, and so on. With
``cross=False``, a single point that is shifted by three offsets gives three
features.

To start, read :class:`~vassi.postural_features.expressions.temporal.Point`, which
shows how to declare tracked :term:`keypoints <Keypoint>`, body points such as
nose and tail base, with a :class:`~vassi.postural_features.Layout`.
:class:`~vassi.postural_features.expressions.static.StaticPoint` does the same for
positions that do not change over time. The example of
:class:`~vassi.postural_features.expressions.Expression` shows how to get the number
and the names of the features of an expression.
"""

from collections.abc import Sequence
from typing import Generic, Literal, Self, TypeVar, override

from ..kernel import Kernel, StaticKernel

_T = TypeVar("_T", bound="Expression")

class Expression:
    """Base class of all expressions.

    An expression describes how :term:`features <Feature>`, named values that
    are derived from tracked positions, are computed.
    :attr:`~vassi.postural_features.expressions.Expression.cardinality` is the number
    of its output features, and
    :meth:`~vassi.postural_features.expressions.Expression.names` returns a name for
    each of them.

    You create expressions with the classes in
    :mod:`~vassi.postural_features.expressions.temporal` and
    :mod:`~vassi.postural_features.expressions.static`, for example
    :class:`~vassi.postural_features.expressions.temporal.Point` or
    :class:`~vassi.postural_features.expressions.static.StaticPoint`. The methods of
    these classes, among them arithmetic and reductions, combine expressions
    into new ones. :meth:`~vassi.postural_features.expressions.Expression.compile`
    turns an expression into a :term:`kernel <Kernel>`, the compiled form of
    the expression.

    The class of an expression shows whether its values change over time and
    also its :term:`shift state <Shift state>`, which is shifted if an offset in
    time was applied, and unshifted otherwise. To check them with
    ``isinstance``, use the base classes
    :class:`~vassi.postural_features.expressions.UnshiftedExpression`,
    :class:`~vassi.postural_features.expressions.ShiftedExpression` and
    :class:`~vassi.postural_features.expressions.StaticExpression`.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> layout = layout_three_keypoints()
        >>> keypoints = Point("keypoints", layout)
        >>> keypoints.cardinality
        3
        >>> keypoints.names()
        ['keypoints.nose', 'keypoints.left_ear', 'keypoints.right_ear']
    """

    @property
    def cardinality(self) -> int:
        """Number of output features.

        The :term:`cardinality <Cardinality>`, the size of the feature axis, is
        the length of the list that
        :meth:`~vassi.postural_features.expressions.Expression.names` returns. The
        output of the compiled :term:`kernel <Kernel>`, the object that
        computes the features, has the same number of features. For an
        expression that is declared with a :class:`~vassi.postural_features.Layout`,
        it is the number of entries.

        Methods with one result per feature, for example
        :meth:`Vector.magnitude <vassi.postural_features.expressions.temporal.Vector.magnitude>`,
        keep the cardinality. Methods with two operands return one feature per
        pair, and a shift returns one per pair of feature and offset. With
        ``cross=False``, the number of pairs is the larger of the two numbers,
        and with ``cross=True`` it is their product. A reduction of all
        features, for example with
        :meth:`Scalar.sum <vassi.postural_features.expressions.temporal.Scalar.sum>`,
        returns one feature. ``flatten`` doubles the cardinality of a point or
        a vector, and ``concatenate`` adds the cardinalities of its parts.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> layout = layout_three_keypoints()
            >>> keypoints = Point("keypoints", layout)
            >>> keypoints.cardinality
            3
            >>> keypoints.shift([0, 1], cross=True).cardinality
            6
        """
        ...
    def names(
        self, *, depth: int | None = 0, max_args: int = 4, max_reduce_args: int = 4
    ) -> list[str]:
        """Return the names of the output features, one per feature.

        Each name shows how its feature is computed from the sources. Functions
        such as :func:`~vassi.postural_features.common.distance` and the method
        :meth:`~vassi.postural_features.expressions.Expression.define` give names to
        parts of the computation. Such a name is shown in place of the
        operations behind it, and ``depth`` sets how many levels of names are
        expanded. A feature that is read from a source has the name of the
        source, followed by an entry of its :class:`~vassi.postural_features.Layout`
        or by a number. Arithmetic is shown as in ``(a.0 + b.0) * 2``, with
        parentheses where the order of the operations needs them.

        A suffix shows the time in :term:`timestamps <Timestamp>`, the time
        indices of the series. ``pose.0.t(-1)`` is point 0 one timestamp
        earlier. ``pose.0.dt(2)`` is its change over two timestamps divided by
        2: later minus earlier for a positive number, earlier minus later for a
        negative one. Where a name shows the operations, a division by time is
        written as ``/ dt(...)``.

        :meth:`~vassi.postural_features.expressions.Expression.absolute`,
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`,
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        and ``cache`` do not change the names. Use
        :meth:`~vassi.postural_features.expressions.Expression.define` to give
        different names to such variants of one expression.

        Args:
            depth: How far the names are expanded. ``0``, the default, shows
                the outermost name, such as ``distance(...)`` or a name that
                you gave with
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
            A list of length
            :attr:`~vassi.postural_features.expressions.Expression.cardinality` with
            one name per output feature, in the order of the features in the
            output of the compiled kernel.

        Raises:
            ValueError: If ``depth``, ``max_args`` or ``max_reduce_args`` is
                negative.
            ValueError: If the expression is a chain of more than 2,500 operations,
                which :meth:`~vassi.postural_features.expressions.Expression.compile`
                refuses as well.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> layout = layout_three_keypoints()
            >>> keypoints = Point("keypoints", layout)
            >>> keypoints.names()
            ['keypoints.nose', 'keypoints.left_ear', 'keypoints.right_ear']
            >>> keypoints.shift([1], cross=True).names()
            ['keypoints.nose.t(+1)', 'keypoints.left_ear.t(+1)', 'keypoints.right_ear.t(+1)']
        """
        ...
    def define(self, name: str) -> Self:
        """Give this expression a name that is shown in the names of its features.

        By default, :meth:`~vassi.postural_features.expressions.Expression.names`
        shows this name in place of the operations of the expression, followed
        by its inputs in parentheses, for example ``body(keypoints.nose)``.
        With ``depth=None``, it still shows the full structure. Use this for an
        intermediate expression whose automatic name would be long. The values
        and the :term:`cardinality <Cardinality>`, the number of output
        features, do not change.

        Args:
            name: Name for this expression.

        Returns:
            A new expression of the same class with this name.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> layout = layout_three_keypoints()
            >>> keypoints = Point("keypoints", layout)
            >>> labeled = keypoints.define("body")
            >>> labeled.names()
            ['body(keypoints.nose)', 'body(keypoints.left_ear)', 'body(keypoints.right_ear)']
        """
        ...
    def absolute(self, indices: Sequence[int] | None = None, *, dim: int = 0) -> Self:
        """Take the absolute value of all or of selected features or components.

        Without ``indices``, this applies to every value. With ``indices``, it
        applies to the selected features (``dim=0``, the default) or to the
        selected components (``dim=1``) of a
        :class:`~vassi.postural_features.expressions.temporal.Point` or a
        :class:`~vassi.postural_features.expressions.temporal.Vector`, and the other
        values stay as they are. A
        :class:`~vassi.postural_features.expressions.temporal.Scalar` does not have x
        and y components, and ``dim=1`` raises :exc:`ValueError`. The
        :term:`cardinality <Cardinality>`, the number of output features, does
        not change.

        Args:
            indices: Positions of the features or components, counted from
                ``0``. ``None``, the default, selects every value.
            dim: The axis that ``indices`` refers to. ``0`` (the default) is
                the feature axis, and ``1`` the components, with position ``0``
                for x and ``1`` for y.

        Returns:
            A new expression of the same class with the absolute values.

        Raises:
            ValueError: If ``dim`` is neither ``0`` nor ``1``, or is ``1`` for
                a scalar expression.
            ValueError: If an entry of ``indices`` is out of bounds for
                ``dim``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> offsets = Point("offsets", 2)
            >>> kernel = offsets.absolute([1], dim=1).compile()
            >>> data = np.array([[[-1.0, -2.0], [-3.0, 4.0]]])
            >>> kernel.compute(InputData().add("offsets", data))[0].tolist()
            [[-1.0, 2.0], [-3.0, 4.0]]
        """
        ...
    def fill_non_finite(self, value: float) -> Self:
        """Replace NaN and infinite values with a finite number.

        ``NaN``, ``inf`` and ``-inf`` are all replaced. They occur where a
        :term:`keypoint <Keypoint>`, a body point of a subject, was not
        tracked, and where an operation does not have a finite result, such as
        the projection onto a vector of zero length. Where a shift reads
        outside the series, the values stay ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        The x and y components of a
        :class:`~vassi.postural_features.expressions.temporal.Point` or a
        :class:`~vassi.postural_features.expressions.temporal.Vector` are replaced
        separately. With ``value=0.0``, ``(NaN, 3.0)`` becomes ``(0.0, 3.0)``.
        The new position was not measured. Consider this when you choose
        ``value``.

        Args:
            value: The number that replaces them. It must be finite.

        Returns:
            A new expression of the same class with the replaced values.

        Raises:
            ValueError: If ``value`` is ``NaN``, ``inf`` or ``-inf``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> keypoints = Point("keypoints", 2)
            >>> kernel = keypoints.fill_non_finite(0.0).compile()
            >>> data = np.array([[[1.0, np.nan], [np.inf, 4.0]]])
            >>> kernel.compute(InputData().add("keypoints", data))[0].tolist()
            [[1.0, 0.0], [0.0, 4.0]]
        """
        ...
    def compile(self) -> Kernel | StaticKernel:
        """Compile this expression into a kernel.

        The compiler translates the expression into machine code. The result is
        a :term:`kernel <Kernel>`, an object that computes the features from
        the sources. Its method
        :meth:`~vassi.postural_features.kernel.Kernel.compute` takes the input
        arrays. If several features use the same part of the expression, this
        part is computed once where reading the stored value takes less time
        than computing it again.

        Returns:
            A :class:`~vassi.postural_features.kernel.Kernel` for a temporal or
            shifted expression, or a
            :class:`~vassi.postural_features.kernel.StaticKernel` for a static one.
            :class:`~vassi.postural_features.expressions.UnshiftedExpression` and
            :class:`~vassi.postural_features.expressions.ShiftedExpression` always
            return the first, and
            :class:`~vassi.postural_features.expressions.StaticExpression` the
            second.

        Raises:
            RuntimeError: If the expression contains a reference to a cache,
                but not the cache itself, or if the two differ in cardinality
                or in dimensionality, which is ``1`` for scalars and ``2`` for
                points and vectors.
            RuntimeError: If two expressions are cached under the same name. An
                expression that is written out twice counts as two.
            RuntimeError: If a cache refers to itself, directly or through
                other caches.
            RuntimeError: If one source is declared with two cardinalities, as
                a scalar in one place and as a point or vector in another, or as
                temporal in one place and as static in another.
            RuntimeError: If the expression contains an empty selection.
            RuntimeError: If
                :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.divide_dt`
                would divide by a time of zero, or if it follows a reduction of
                features with different times.
            ValueError: If the expression is a chain of more than 2,500 operations,
                for example from ``x = x.concatenate(y)`` in a loop. Collect the
                features in a list and pass it to
                :func:`~vassi.postural_features.concatenate`.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> from vassi.postural_features.kernel import Kernel
            >>> layout = layout_three_keypoints()
            >>> keypoints = Point("keypoints", layout)
            >>> isinstance(keypoints.compile(), Kernel)
            True
        """
        ...

class UnshiftedExpression(Expression):
    """Base class of temporal expressions without a shift in time.

    The values of a temporal expression change over time. Its
    :term:`shift state <Shift state>` is shifted if an offset in time was
    applied, and unshifted otherwise.
    :class:`~vassi.postural_features.expressions.temporal.Point`,
    :class:`~vassi.postural_features.expressions.temporal.Vector` and
    :class:`~vassi.postural_features.expressions.temporal.Scalar` are derived from
    this class. A temporal expression is unshifted when you declare it. Its
    ``shift`` method returns a
    :class:`~vassi.postural_features.expressions.ShiftedExpression`, and
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    turns that into an unshifted expression again.

    ``isinstance(expr, UnshiftedExpression)`` checks whether an expression is
    temporal and unshifted.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions import UnshiftedExpression
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> layout = layout_three_keypoints()
        >>> keypoints = Point("keypoints", layout)
        >>> isinstance(keypoints, UnshiftedExpression)
        True
    """

    def cache(self, name: str) -> Self:
        """Cache this expression for reuse within the same kernel.

        A computation often uses the same intermediate value several times. If
        you cache it, the :term:`kernel <Kernel>`, the compiled form of the
        expression, computes it once per timestamp and stores it under
        ``name``. A value that is used under several shifts is computed and
        stored once for each offset. Inside ``finalize_shift("edge")``, it is
        computed again for each use.

        :func:`~vassi.postural_features.expressions.temporal.cached_point`,
        :func:`~vassi.postural_features.expressions.temporal.cached_vector` and
        :func:`~vassi.postural_features.expressions.temporal.cached_scalar` create a
        reference to the cached value by its name.

        Args:
            name: Name of the cache. It must not be empty. Two expressions in
                one kernel cannot have the same name, and an expression that is
                written out twice counts as two.
                :meth:`~vassi.postural_features.expressions.Expression.compile`
                raises :exc:`RuntimeError` for them.

        Returns:
            A new expression of the same class with the same features, cached
            under ``name``.

        Raises:
            ValueError: If ``name`` is the empty string.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> layout = layout_three_keypoints()
            >>> keypoints = Point("keypoints", layout)
            >>> keypoints.cache("kp_cache").cardinality
            3
        """
        ...
    @override
    def compile(self) -> Kernel: ...

class ShiftedExpression(Expression, Generic[_T]):
    """Base class of temporal expressions with a shift in time.

    A :term:`shifted expression <Shifted expression>` reads its source at an
    offset from the timestamp being computed. The method ``shift`` returns it,
    for example ``shift([-1, 0, 1], cross=True)`` with every feature at three
    offsets. :class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`,
    :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` and
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` are derived
    from this class.

    Where a shift reads outside the series, the values are ``NaN``.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    fills them and returns the unshifted expression.

    ``isinstance(expr, ShiftedExpression)`` checks whether an expression is
    shifted.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions import ShiftedExpression
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> layout = layout_three_keypoints()
        >>> keypoints = Point("keypoints", layout)
        >>> shifted = keypoints.shift([0, 1], cross=True)
        >>> isinstance(shifted, ShiftedExpression)
        True
        >>> shifted.cardinality
        6
    """

    def finalize_shift(self, fill: Literal["edge"] | float) -> _T:
        """Fill the values that a shift reads outside the series.

        A :term:`feature <Feature>`, a named value at every timestamp, reads
        one or several timestamps. It is filled where one of them is outside the
        series. A feature with the offset ``-1`` reads the previous timestamp,
        which does not exist for the first one. A feature that combines the
        offsets ``-1`` and ``2`` is filled at the first and at the last two
        timestamps.

        Call this after
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.divide_dt`,
        which unshifted expressions do not have. Call it before you concatenate
        the expression with an unshifted or static one, and before you pass it
        to a method of an unshifted one. Both raise :exc:`TypeError` for a
        shifted expression. A shifted expression also compiles without this
        call. Its features are then ``NaN`` at the timestamps that this call
        fills.

        The order of this call and a reduction such as ``mean()`` changes the
        result. If you reduce first, the result of the reduction is filled as
        one feature. If you fill first, the reduction includes the filled
        values.

        Args:
            fill: ``"edge"`` copies the value of the nearest timestamp that is
                not filled itself. If the series is too short for such a
                timestamp, the values are ``NaN``. A number is written as it
                is, into x and y alike. This can be ``NaN``, which marks the
                filled timestamps.

        Returns:
            The unshifted expression with the same features, a
            :class:`~vassi.postural_features.expressions.temporal.Point`, a
            :class:`~vassi.postural_features.expressions.temporal.Vector` or a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`.

        Raises:
            ValueError: If ``fill`` is a string other than ``"edge"``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> earlier = Scalar("length", 1).shift([-1], cross=False)
            >>> inputs = InputData().add_scalar("length", np.array([[1.0], [2.0], [4.0]]))
            >>> earlier.finalize_shift("edge").compile().compute(inputs).ravel().tolist()
            [1.0, 1.0, 2.0]
            >>> earlier.finalize_shift(0.0).compile().compute(inputs).ravel().tolist()
            [0.0, 1.0, 2.0]
        """
        ...
    @override
    def compile(self) -> Kernel: ...

class StaticExpression(Expression):
    """Base class of static expressions.

    The values of a static expression do not change over time, for example the
    position of a landmark in the arena or a calibration point of an
    individual. In a computation with a temporal expression, they are the same
    at every :term:`timestamp <Timestamp>`, one time index of the series.
    :class:`~vassi.postural_features.expressions.static.StaticPoint`,
    :class:`~vassi.postural_features.expressions.static.StaticVector` and
    :class:`~vassi.postural_features.expressions.static.StaticScalar` are derived
    from this class.

    ``isinstance(expr, StaticExpression)`` checks whether an expression is
    static.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions import StaticExpression
        >>> from vassi.postural_features.expressions.static import StaticPoint
        >>> layout = layout_three_keypoints()
        >>> reference = StaticPoint("reference", layout)
        >>> isinstance(reference, StaticExpression)
        True
        >>> reference.cardinality
        3
    """

    def cache(self, name: str) -> Self:
        """Cache this expression for reuse within the same kernel.

        A computation often uses the same intermediate value several times. If
        you cache it, the :term:`kernel <Kernel>`, the compiled form of the
        expression, computes it once for all uses and stores it under ``name``.
        A kernel for temporal input repeats this at every timestamp. Inside
        ``finalize_shift("edge")``, the value is computed again for each use.

        :func:`~vassi.postural_features.expressions.static.cached_static_point`,
        :func:`~vassi.postural_features.expressions.static.cached_static_vector` and
        :func:`~vassi.postural_features.expressions.static.cached_static_scalar`
        create a reference to the cached value by its name.

        Args:
            name: Name of the cache. It must not be empty. Two expressions in
                one kernel cannot have the same name, and an expression that is
                written out twice counts as two.
                :meth:`~vassi.postural_features.expressions.Expression.compile`
                raises :exc:`RuntimeError` for them.

        Returns:
            A new expression of the same class with the same features, cached
            under ``name``.

        Raises:
            ValueError: If ``name`` is the empty string.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> reference = StaticPoint("reference", layout)
            >>> reference.cache("ref_cache").cardinality
            3
        """
        ...
    @override
    def compile(self) -> StaticKernel: ...
