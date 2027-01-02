"""Temporal expressions for features derived from coordinate time series.

An expression of this module describes :term:`features <Feature>`, named values
that are computed at every :term:`timestamp <Timestamp>`, one time index of the
series. :class:`~vassi.postural_features.expressions.temporal.Point` stands for
positions, :class:`~vassi.postural_features.expressions.temporal.Vector` for
displacements and :class:`~vassi.postural_features.expressions.temporal.Scalar` for
single numbers. Their shifted counterparts
:class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`,
:class:`~vassi.postural_features.expressions.temporal.ShiftedVector` and
:class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` read their
source, a named input array, at an offset from the timestamp being computed.
:func:`~vassi.postural_features.expressions.temporal.cached_point`,
:func:`~vassi.postural_features.expressions.temporal.cached_vector` and
:func:`~vassi.postural_features.expressions.temporal.cached_scalar` refer to a cached
expression by name.

To start, declare a :class:`~vassi.postural_features.expressions.temporal.Point`.
:meth:`~vassi.postural_features.expressions.temporal.Point.to` computes the
:class:`~vassi.postural_features.expressions.temporal.Vector` from one point to
another, and :meth:`~vassi.postural_features.expressions.temporal.Vector.magnitude`
or :meth:`~vassi.postural_features.expressions.temporal.Vector.angle` computes a
:class:`~vassi.postural_features.expressions.temporal.Scalar` from it. For a
velocity, compute the vector from a shifted point to the unshifted one, and
divide it by the time between the two with
:meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.divide_dt`. The
package page :mod:`~vassi.postural_features.expressions` describes how the features
of two expressions are paired.
"""

from collections.abc import Sequence
from typing import overload

from ... import Layout
from .. import ShiftedExpression, UnshiftedExpression
from ..static import StaticPoint, StaticScalar, StaticVector

class Point(UnshiftedExpression):
    """Temporal expression for 2-D positions.

    A point expression stands for the x and y coordinates of tracked
    :term:`keypoints <Keypoint>`, body points such as nose, ears and tail base.
    Each point is one output :term:`feature <Feature>`, a named value at every
    timestamp.

    Methods that take a second expression accept unshifted and static ones. A
    static expression has the same value at every timestamp. A
    :term:`shifted expression <Shifted expression>`, which reads its source at
    an offset from the timestamp being computed, raises :exc:`TypeError`. To
    combine this expression with a shifted one, call the method on the shifted
    one or shift this one by ``0`` first.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    turns a shifted expression into an unshifted one, which is accepted too.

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

    def __init__(self, name: str, cardinality: int | Layout) -> None:
        """Declare points that are read from a named source.

        The :term:`kernel <Kernel>`, the compiled form of the expression, reads
        the array that you added under ``name`` with
        :meth:`InputData.add <vassi.postural_features.InputData.add>`. Its shape is
        ``(timestamps, points, 2)``.

        With an integer ``cardinality``,
        :meth:`names() <vassi.postural_features.expressions.Expression.names>`
        returns ``"<name>.0"``, ``"<name>.1"`` and so on. With a
        :class:`~vassi.postural_features.Layout`, the names of its entries replace
        the numbers, and
        :meth:`~vassi.postural_features.expressions.temporal.Point.select` accepts
        these names.

        Args:
            name: Name of the source, for example ``"keypoints"``.
            cardinality: Number of points, or a
                :class:`~vassi.postural_features.Layout` that names them.

        Raises:
            ValueError: If ``cardinality`` is below ``1`` or a
                :class:`~vassi.postural_features.Layout` without entries.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> layout = layout_three_keypoints()
            >>> keypoints = Point("keypoints", layout)
            >>> keypoints.cardinality
            3
        """
        ...
    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> Point:
        """Select points by position, by name or with a slice.

        A :class:`slice` works as on a list. A negative start or stop counts
        from the end, a slice that goes beyond either end stops there, and a
        negative step reverses the order.

        Names work if the source was declared with a
        :class:`~vassi.postural_features.Layout` and each feature still stands for
        one of its entries. :class:`~vassi.postural_features.Layout` describes which
        steps keep the names.

        Args:
            indices: A list of positions in ``[0, cardinality)``, a list of
                entry names, or a slice. The result has the features in this
                order. If the selection is empty, compiling the kernel raises
                :exc:`RuntimeError`.

        Returns:
            A new :class:`~vassi.postural_features.expressions.temporal.Point` with
            the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> keypoints = Point("keypoints", body)
            >>> ears = keypoints.select(["A", "C"])
            >>> ears.names()
            ['keypoints.A', 'keypoints.C']
        """
        ...
    def shift(self, shifts: Sequence[int], *, cross: bool) -> ShiftedPoint:
        """Shift the points in time by one or more offsets.

        A feature with the offset ``-2`` has, at each timestamp, the value from
        two timestamps earlier. A positive offset reads later timestamps. Where
        a shift reads outside the series, for example at the first two
        timestamps with ``-2``, the values are ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        Args:
            shifts: Offsets in timestamps, as integers. ``0`` is the timestamp
                itself.
            cross: When ``True``, return every feature at every offset: all
                offsets of the first feature, then all offsets of the second,
                and so on. The cardinality is multiplied by ``len(shifts)``.
                When ``False``, pair features and offsets one to one. A single
                offset then applies to every feature, and a single feature is
                returned at every offset.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`
            with the shifted features.

        Raises:
            ValueError: If ``shifts`` is empty or contains a shift by more than
                ``16777216`` timestamps in either direction.
            ValueError: If ``cross=False`` and ``len(shifts)`` differs from the
                cardinality, unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("A").entry("B")
            >>> keypoints = Point("keypoints", body)
            >>> shifted = keypoints.shift([-1, 0, 1], cross=True)
            >>> shifted.cardinality
            6
        """
        ...
    def to(self, target: Point | StaticPoint, *, cross: bool) -> Vector:
        """Compute the displacement vectors from these points to target points.

        Each vector is the position of the target point minus the position of
        this point.

        Args:
            target: The target points, a
                :class:`~vassi.postural_features.expressions.temporal.Point` or a
                :class:`~vassi.postural_features.expressions.static.StaticPoint`. A
                static point has the same position at every timestamp.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``target``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            displacement per pair of points.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> origin = Point("origin", body)
            >>> target = Point("target", body)
            >>> origin.to(target, cross=False).cardinality
            2
        """
        ...
    def flatten(self) -> Scalar:
        """Return the x and y coordinates as separate scalar features.

        The order is ``[x0, y0, x1, y1, ..., x_{N-1}, y_{N-1}]``. The names of
        the features end in ``.x`` and ``.y``.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with two
            features per point.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("A").entry("B")
            >>> keypoints = Point("keypoints", body)
            >>> flat = keypoints.flatten()
            >>> flat.cardinality
            4
        """
        ...

class ShiftedPoint(ShiftedExpression[Point]):
    """Temporal points with a shift in time.

    :meth:`Point.shift <vassi.postural_features.expressions.temporal.Point.shift>`
    returns this :term:`shifted expression <Shifted expression>`, which reads
    its source at an offset from the timestamp being computed. Each output
    :term:`feature <Feature>`, a named value at every timestamp, is one point
    at one offset.

    Where a shift reads outside the series, the values are ``NaN``.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    fills them and returns the unshifted
    :class:`~vassi.postural_features.expressions.temporal.Point`.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> body = Layout().entry("A").entry("B")
        >>> keypoints = Point("keypoints", body)
        >>> shifted = keypoints.shift([-1, 0, 1], cross=True)
        >>> shifted.cardinality
        6
    """

    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> ShiftedPoint:
        """Select points by position, by name or with a slice.

        A :class:`slice` works as on a list. A negative start or stop counts
        from the end, a slice that goes beyond either end stops there, and a
        negative step reverses the order.

        Names work if the source was declared with a
        :class:`~vassi.postural_features.Layout` and each feature still stands for
        one of its entries. :class:`~vassi.postural_features.Layout` describes which
        steps keep the names. Each selected feature keeps its shift.

        Args:
            indices: A list of positions in ``[0, cardinality)``, a list of
                entry names, or a slice. The result has the features in this
                order. If the selection is empty, compiling the kernel raises
                :exc:`RuntimeError`.

        Returns:
            A new :class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`
            with the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> shifted = Point("keypoints", body).shift([-1], cross=False)
            >>> shifted.select([0, 2]).cardinality
            2
        """
        ...
    def to(
        self, target: Point | ShiftedPoint | StaticPoint, *, cross: bool
    ) -> ShiftedVector:
        """Compute the displacement vectors from these points to target points.

        Each vector is the position of the target point minus the position of
        this point.

        Args:
            target: The target points, a
                :class:`~vassi.postural_features.expressions.temporal.Point`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticPoint`. A
                static point has the same position at every timestamp.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``target``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one displacement per pair of points.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> origin = Point("origin", body).shift([-1], cross=False)
            >>> target = Point("target", body)
            >>> origin.to(target, cross=False).cardinality
            2
        """
        ...
    def shift(self, shifts: Sequence[int], *, cross: bool) -> ShiftedPoint:
        """Shift the points in time by one or more further offsets.

        Each new offset is added to the shift that a feature already has. A
        feature with the offset ``-2`` has, at each timestamp, the value from
        two timestamps earlier. A positive offset reads later timestamps. Where
        a shift reads outside the series, for example at the first two
        timestamps with ``-2``, the values are ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        Args:
            shifts: Offsets in timestamps, as integers. ``0`` is the timestamp
                itself.
            cross: When ``True``, return every feature at every offset: all
                offsets of the first feature, then all offsets of the second,
                and so on. The cardinality is multiplied by ``len(shifts)``.
                When ``False``, pair features and offsets one to one. A single
                offset then applies to every feature, and a single feature is
                returned at every offset.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedPoint`
            with the shifted features.

        Raises:
            ValueError: If ``shifts`` is empty or contains a shift by more than
                ``16777216`` timestamps in either direction.
            ValueError: If ``cross=False`` and ``len(shifts)`` differs from the
                cardinality, unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("A").entry("B")
            >>> shifted = Point("keypoints", body).shift([-1], cross=False)
            >>> shifted.shift([-1, 1], cross=True).cardinality
            4
        """
        ...
    def flatten(self) -> ShiftedScalar:
        """Return the x and y coordinates as separate scalar features.

        The order is ``[x0, y0, x1, y1, ..., x_{N-1}, y_{N-1}]``. The names of
        the features end in ``.x`` and ``.y``. The result keeps the shift.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with two features per point.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("A").entry("B")
            >>> shifted = Point("keypoints", body).shift([-1], cross=False)
            >>> shifted.flatten().cardinality
            4
        """
        ...

class Vector(UnshiftedExpression):
    """Temporal expression for 2-D displacement vectors.

    Each output :term:`feature <Feature>`, a named value at every timestamp, is
    a pair ``(dx, dy)``.
    :meth:`Point.to <vassi.postural_features.expressions.temporal.Point.to>` returns
    the vectors between points. If your data already contain displacements,
    such as a heading for each individual, declare a vector with the name of
    their source.

    Methods that take a second expression accept unshifted and static ones. A
    static expression has the same value at every timestamp. A
    :term:`shifted expression <Shifted expression>`, which reads its source at
    an offset from the timestamp being computed, raises :exc:`TypeError`. To
    combine this expression with a shifted one, call the method on the shifted
    one or shift this one by ``0`` first.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    turns a shifted expression into an unshifted one, which is accepted too.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> body = Layout().entry("head").entry("tail")
        >>> origin = Point("origin", body)
        >>> target = Point("target", body)
        >>> heading = origin.to(target, cross=False)
        >>> heading.cardinality
        2
        >>> heading.magnitude().cardinality
        2
    """

    def __init__(self, name: str, cardinality: int | Layout) -> None:
        """Declare vectors that are read from a named source.

        The :term:`kernel <Kernel>`, the compiled form of the expression, reads
        the array that you added under ``name`` with
        :meth:`InputData.add <vassi.postural_features.InputData.add>`. Its shape is
        ``(timestamps, features, 2)``, as for a
        :class:`~vassi.postural_features.expressions.temporal.Point`, but each pair
        is a displacement. You can call
        :meth:`~vassi.postural_features.expressions.temporal.Vector.magnitude` and
        the comparisons with another vector directly, without
        :meth:`Point.to <vassi.postural_features.expressions.temporal.Point.to>`.

        With an integer ``cardinality``,
        :meth:`names() <vassi.postural_features.expressions.Expression.names>`
        returns ``"<name>.0"``, ``"<name>.1"`` and so on. With a
        :class:`~vassi.postural_features.Layout`, the names of its entries replace
        the numbers, and
        :meth:`~vassi.postural_features.expressions.temporal.Vector.select` accepts
        these names.

        Args:
            name: Name of the source, for example ``"heading"``.
            cardinality: Number of vectors, or a
                :class:`~vassi.postural_features.Layout` that names them.

        Raises:
            ValueError: If ``cardinality`` is below ``1`` or a
                :class:`~vassi.postural_features.Layout` without entries.

        Example:
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading = Vector("heading", 2)
            >>> heading.cardinality
            2
            >>> heading.magnitude().names()
            ['magnitude(heading.0)', 'magnitude(heading.1)']
        """
        ...
    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> Vector:
        """Select vectors by position, by name or with a slice.

        A :class:`slice` works as on a list. A negative start or stop counts
        from the end, a slice that goes beyond either end stops there, and a
        negative step reverses the order.

        Names work if the source was declared with a
        :class:`~vassi.postural_features.Layout` and each feature still stands for
        one of its entries. :class:`~vassi.postural_features.Layout` describes which
        steps keep the names.

        Args:
            indices: A list of positions in ``[0, cardinality)``, a list of
                entry names, or a slice. The result has the features in this
                order. If the selection is empty, compiling the kernel raises
                :exc:`RuntimeError`.

        Returns:
            A new :class:`~vassi.postural_features.expressions.temporal.Vector` with
            the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> Vector("heading", body).select(["A", "C"]).names()
            ['heading.A', 'heading.C']
        """
        ...
    def magnitude(self) -> Scalar:
        """Compute the Euclidean length of each vector.

        The length is :math:`\\sqrt{dx^2 + dy^2}`.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            length per vector.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.magnitude().cardinality
            2
        """
        ...
    def angle(self, other: Vector | StaticVector, *, cross: bool) -> Scalar:
        """Compute the signed angle from this vector to another.

        The angle is in radians and lies in :math:`[-\\pi, \\pi]`. With the y
        axis pointing up, a positive angle is a counter-clockwise turn from
        this vector to ``other``. In image coordinates the y axis points down,
        and a positive angle appears as a clockwise turn.

        If either vector has zero length, the angle is ``0.0``.

        Args:
            other: The other vector, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            signed angle per pair, in radians.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading, reference = Vector("heading", 1), Vector("reference", 1)
            >>> inputs = InputData().add("heading", np.array([[[3.0, 4.0]]]))
            >>> inputs = inputs.add("reference", np.array([[[2.0, 0.0]]]))
            >>> kernel = heading.angle(reference, cross=False).compile()
            >>> kernel.compute(inputs).round(3)[0].tolist()
            [[-0.927]]
        """
        ...
    def alignment(self, other: Vector | StaticVector, *, cross: bool) -> Scalar:
        """Compute the cosine similarity of this vector and another.

        The cosine similarity is :math:`\\cos\\theta`, where :math:`\\theta` is
        the angle between the two vectors. It is ``1`` for vectors in the same
        direction, ``0`` for perpendicular vectors and ``-1`` for vectors in
        opposite directions. The result lies in :math:`[-1, 1]` up to rounding.

        If either vector has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            other: The other vector, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            cosine similarity per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading, reference = Vector("heading", 1), Vector("reference", 1)
            >>> inputs = InputData().add("heading", np.array([[[3.0, 4.0]]]))
            >>> inputs = inputs.add("reference", np.array([[[2.0, 0.0]]]))
            >>> kernel = heading.alignment(reference, cross=False).compile()
            >>> kernel.compute(inputs).round(3)[0].tolist()
            [[0.6]]
        """
        ...
    def project(self, onto: Vector | StaticVector, *, cross: bool) -> Vector:
        """Project this vector onto another vector.

        The projection is the part of this vector along ``onto``. It is
        ``onto`` multiplied by the coefficient that
        :meth:`~vassi.postural_features.expressions.temporal.Vector.project_scalar`
        returns. :meth:`~vassi.postural_features.expressions.temporal.Vector.reject`
        returns the rest of this vector, which is perpendicular to ``onto``.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            projection per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading, reference = Vector("heading", 1), Vector("reference", 1)
            >>> inputs = InputData().add("heading", np.array([[[3.0, 4.0]]]))
            >>> inputs = inputs.add("reference", np.array([[[2.0, 0.0]]]))
            >>> kernel = heading.project(reference, cross=False).compile()
            >>> kernel.compute(inputs)[0].tolist()
            [[3.0, 0.0]]
        """
        ...
    def project_scalar(self, onto: Vector | StaticVector, *, cross: bool) -> Scalar:
        """Compute the projection coefficient of this vector onto another.

        The projection of this vector is ``onto`` multiplied by this
        coefficient, :math:`(self \\cdot onto) / (onto \\cdot onto)`. It is
        ``1`` where the projection equals ``onto``, positive where the two
        vectors are less than 90 degrees apart and negative where they are more
        than 90 degrees apart. For the signed length of the projection, take
        the x component of
        :meth:`~vassi.postural_features.expressions.temporal.Vector.project_components`.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            projection coefficient per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading, reference = Vector("heading", 1), Vector("reference", 1)
            >>> inputs = InputData().add("heading", np.array([[[3.0, 4.0]]]))
            >>> inputs = inputs.add("reference", np.array([[[2.0, 0.0]]]))
            >>> kernel = heading.project_scalar(reference, cross=False).compile()
            >>> kernel.compute(inputs)[0].tolist()
            [[1.5]]
        """
        ...
    def project_components(self, onto: Vector | StaticVector, *, cross: bool) -> Vector:
        """Compute the signed lengths of this vector along and across another.

        The x component is the signed length of this vector along ``onto``. The
        y component is its signed length across ``onto``, positive where this
        vector lies counter-clockwise from ``onto`` with the y axis pointing
        up.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            pair of lengths, ``(parallel, perpendicular)``, per pair of
            vectors.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading, reference = Vector("heading", 1), Vector("reference", 1)
            >>> inputs = InputData().add("heading", np.array([[[3.0, 4.0]]]))
            >>> inputs = inputs.add("reference", np.array([[[2.0, 0.0]]]))
            >>> kernel = heading.project_components(reference, cross=False).compile()
            >>> kernel.compute(inputs)[0].tolist()
            [[3.0, 4.0]]
        """
        ...
    def reject(self, onto: Vector | StaticVector, *, cross: bool) -> Vector:
        """Compute the part of this vector that is perpendicular to another.

        This part, the rejection, is this vector minus its projection onto
        ``onto``.
        :meth:`~vassi.postural_features.expressions.temporal.Vector.project` returns
        the projection.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            perpendicular part per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> heading, reference = Vector("heading", 1), Vector("reference", 1)
            >>> inputs = InputData().add("heading", np.array([[[3.0, 4.0]]]))
            >>> inputs = inputs.add("reference", np.array([[[2.0, 0.0]]]))
            >>> kernel = heading.reject(reference, cross=False).compile()
            >>> kernel.compute(inputs)[0].tolist()
            [[0.0, 4.0]]
        """
        ...
    def shift(self, shifts: Sequence[int], *, cross: bool) -> ShiftedVector:
        """Shift the vectors in time by one or more offsets.

        A feature with the offset ``-2`` has, at each timestamp, the value from
        two timestamps earlier. A positive offset reads later timestamps. Where
        a shift reads outside the series, for example at the first two
        timestamps with ``-2``, the values are ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        Args:
            shifts: Offsets in timestamps, as integers. ``0`` is the timestamp
                itself.
            cross: When ``True``, return every feature at every offset: all
                offsets of the first feature, then all offsets of the second,
                and so on. The cardinality is multiplied by ``len(shifts)``.
                When ``False``, pair features and offsets one to one. A single
                offset then applies to every feature, and a single feature is
                returned at every offset.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with the shifted features.

        Raises:
            ValueError: If ``shifts`` is empty or contains a shift by more than
                ``16777216`` timestamps in either direction.
            ValueError: If ``cross=False`` and ``len(shifts)`` differs from the
                cardinality, unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.shift([0, 1], cross=True).cardinality
            4
        """
        ...
    def add(self, other: Vector | StaticVector, *, cross: bool) -> Vector:
        """Add another vector.

        The dx and dy components are added separately.

        Args:
            other: The vector to add, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            feature per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.add(heading, cross=False).cardinality
            2
        """
        ...
    def subtract(self, other: Vector | StaticVector, *, cross: bool) -> Vector:
        """Subtract another vector.

        The dx and dy components are subtracted separately.

        Args:
            other: The vector to subtract, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            feature per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.subtract(heading, cross=False).cardinality
            2
        """
        ...
    @overload
    def multiply(self, scalar: Scalar | StaticScalar, *, cross: bool) -> Vector: ...
    @overload
    def multiply(self, scalar: float) -> Vector:
        """Multiply each vector by a scalar.

        The dx and dy components are multiplied by the same value.

        Args:
            scalar: The factor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``scalar``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            feature per pair.

        Raises:
            TypeError: If ``scalar`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.multiply(2.0).cardinality
            2
        """
        ...
    @overload
    def divide(self, scalar: Scalar | StaticScalar, *, cross: bool) -> Vector: ...
    @overload
    def divide(self, scalar: float) -> Vector:
        """Divide each vector by a scalar.

        The dx and dy components are divided by the same value. A non-zero
        value divided by zero gives ``inf`` or ``-inf``, and zero divided by
        zero gives ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            scalar: The divisor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``scalar``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector` with one
            feature per pair.

        Raises:
            TypeError: If ``scalar`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.divide(2.0).cardinality
            2
        """
        ...
    def flatten(self) -> Scalar:
        """Return the dx and dy components as separate scalar features.

        The order is ``[dx0, dy0, dx1, dy1, ..., dx_{N-1}, dy_{N-1}]``. The
        names of the features end in ``.dx`` and ``.dy``.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with two
            features per vector.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> body = Layout().entry("head").entry("tail")
            >>> heading = Point("origin", body).to(Point("target", body), cross=False)
            >>> heading.flatten().cardinality
            4
        """
        ...

class ShiftedVector(ShiftedExpression[Vector]):
    """Temporal vectors with a shift in time.

    :meth:`Vector.shift <vassi.postural_features.expressions.temporal.Vector.shift>`
    and
    :meth:`ShiftedPoint.to <vassi.postural_features.expressions.temporal.ShiftedPoint.to>`
    return this :term:`shifted expression <Shifted expression>`, which reads
    its source at an offset from the timestamp being computed. Each output
    :term:`feature <Feature>`, a named value at every timestamp, is one vector
    ``(dx, dy)``.
    :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.divide_dt`
    turns the displacement between two timestamps into a velocity.

    Where a shift reads outside the series, the values are ``NaN``.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    fills them and returns the unshifted
    :class:`~vassi.postural_features.expressions.temporal.Vector`.

    Example:
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> nose = Point("nose", 1)
        >>> displacement = nose.shift([-2], cross=False).to(nose, cross=False)
        >>> velocity = displacement.divide_dt()
        >>> velocity.names()
        ['displacement(nose.0.t(-2), nose.0) / dt(2)']
    """

    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> ShiftedVector:
        """Select vectors by position, by name or with a slice.

        A :class:`slice` works as on a list. A negative start or stop counts
        from the end, a slice that goes beyond either end stops there, and a
        negative step reverses the order.

        Names work if the source was declared with a
        :class:`~vassi.postural_features.Layout` and each feature still stands for
        one of its entries. :class:`~vassi.postural_features.Layout` describes which
        steps keep the names. Each selected feature keeps its shift.

        Args:
            indices: A list of positions in ``[0, cardinality)``, a list of
                entry names, or a slice. The result has the features in this
                order. If the selection is empty, compiling the kernel raises
                :exc:`RuntimeError`.

        Returns:
            A new
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` with
            the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.select(["A", "C"]).names()
            ['heading.A.t(-1)', 'heading.C.t(-1)']
        """
        ...
    def magnitude(self) -> ShiftedScalar:
        """Compute the Euclidean length of each vector.

        The length is :math:`\\sqrt{dx^2 + dy^2}`. The result keeps the shift.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one length per vector.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("nose").entry("tail")
            >>> shifted = Vector("heading", body).shift([0, 1], cross=True)
            >>> shifted.magnitude().cardinality
            4
        """
        ...
    def angle(
        self, other: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedScalar:
        """Compute the signed angle from this vector to another.

        The angle is in radians and lies in :math:`[-\\pi, \\pi]`. With the y
        axis pointing up, a positive angle is a counter-clockwise turn from
        this vector to ``other``. In image coordinates the y axis points down,
        and a positive angle appears as a clockwise turn.

        If either vector has zero length, the angle is ``0.0``.

        Args:
            other: The other vector, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one signed angle per pair, in radians.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.angle(shifted, cross=False).cardinality
            2
        """
        ...
    def alignment(
        self, other: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedScalar:
        """Compute the cosine similarity of this vector and another.

        The cosine similarity is :math:`\\cos\\theta`, where :math:`\\theta` is
        the angle between the two vectors. It is ``1`` for vectors in the same
        direction, ``0`` for perpendicular vectors and ``-1`` for vectors in
        opposite directions. The result lies in :math:`[-1, 1]` up to rounding.

        If either vector has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            other: The other vector, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one cosine similarity per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.alignment(shifted, cross=False).cardinality
            2
        """
        ...
    def project(
        self, onto: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedVector:
        """Project this vector onto another vector.

        The projection is the part of this vector along ``onto``. It is
        ``onto`` multiplied by the coefficient that
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.project_scalar`
        returns.
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.reject`
        returns the rest of this vector, which is perpendicular to ``onto``.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one projection per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.project(shifted, cross=False).cardinality
            2
        """
        ...
    def project_scalar(
        self, onto: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedScalar:
        """Compute the projection coefficient of this vector onto another.

        The projection of this vector is ``onto`` multiplied by this
        coefficient, :math:`(self \\cdot onto) / (onto \\cdot onto)`. It is
        ``1`` where the projection equals ``onto``, positive where the two
        vectors are less than 90 degrees apart and negative where they are more
        than 90 degrees apart. For the signed length of the projection, take
        the x component of
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.project_components`.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one projection coefficient per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.project_scalar(shifted, cross=False).cardinality
            2
        """
        ...
    def project_components(
        self, onto: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedVector:
        """Compute the signed lengths of this vector along and across another.

        The x component is the signed length of this vector along ``onto``. The
        y component is its signed length across ``onto``, positive where this
        vector lies counter-clockwise from ``onto`` with the y axis pointing
        up.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one pair of lengths, ``(parallel, perpendicular)``, per pair
            of vectors.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.project_components(shifted, cross=False).cardinality
            2
        """
        ...
    def reject(
        self, onto: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedVector:
        """Compute the part of this vector that is perpendicular to another.

        This part, the rejection, is this vector minus its projection onto
        ``onto``.
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.project`
        returns the projection.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one perpendicular part per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.reject(shifted, cross=False).cardinality
            2
        """
        ...
    def add(
        self, other: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedVector:
        """Add another vector.

        The dx and dy components are added separately.

        Args:
            other: The vector to add, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one feature per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.add(shifted, cross=False).cardinality
            2
        """
        ...
    def subtract(
        self, other: Vector | ShiftedVector | StaticVector, *, cross: bool
    ) -> ShiftedVector:
        """Subtract another vector.

        The dx and dy components are subtracted separately.

        Args:
            other: The vector to subtract, a
                :class:`~vassi.postural_features.expressions.temporal.Vector`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
                or a
                :class:`~vassi.postural_features.expressions.static.StaticVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one feature per pair.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.subtract(shifted, cross=False).cardinality
            2
        """
        ...
    @overload
    def multiply(
        self, scalar: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedVector: ...
    @overload
    def multiply(self, scalar: float) -> ShiftedVector:
        """Multiply each vector by a scalar.

        The dx and dy components are multiplied by the same value.

        Args:
            scalar: The factor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``scalar``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one feature per pair.

        Raises:
            TypeError: If ``scalar`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.multiply(2.0).cardinality
            2
        """
        ...
    @overload
    def divide(
        self, scalar: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedVector: ...
    @overload
    def divide(self, scalar: float) -> ShiftedVector:
        """Divide each vector by a scalar.

        The dx and dy components are divided by the same value. A non-zero
        value divided by zero gives ``inf`` or ``-inf``, and zero divided by
        zero gives ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            scalar: The divisor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``scalar``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with one feature per pair.

        Raises:
            TypeError: If ``scalar`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.divide(2.0).cardinality
            2
        """
        ...
    def shift(self, shifts: Sequence[int], *, cross: bool) -> ShiftedVector:
        """Shift the vectors in time by one or more further offsets.

        Each new offset is added to the shift that a feature already has. A
        feature with the offset ``-2`` has, at each timestamp, the value from
        two timestamps earlier. A positive offset reads later timestamps. Where
        a shift reads outside the series, for example at the first two
        timestamps with ``-2``, the values are ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        Args:
            shifts: Offsets in timestamps, as integers. ``0`` is the timestamp
                itself.
            cross: When ``True``, return every feature at every offset: all
                offsets of the first feature, then all offsets of the second,
                and so on. The cardinality is multiplied by ``len(shifts)``.
                When ``False``, pair features and offsets one to one. A single
                offset then applies to every feature, and a single feature is
                returned at every offset.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with the shifted features.

        Raises:
            ValueError: If ``shifts`` is empty or contains a shift by more than
                ``16777216`` timestamps in either direction.
            ValueError: If ``cross=False`` and ``len(shifts)`` differs from the
                cardinality, unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.shift([-1, 1], cross=True).cardinality
            4
        """
        ...
    def divide_dt(self) -> ShiftedVector:
        """Divide each feature by the time between the values that it reads.

        The result is a rate per timestamp. The displacement of a point between
        two timestamps, for example, becomes its velocity. Multiply by the
        number of timestamps per second for a rate per second.

        For a velocity in the direction of the movement, compute the
        displacement from the earlier position to the later one, as in the
        example. Call ``divide_dt()`` before
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`,
        which returns an unshifted expression without this method.
        :func:`~vassi.postural_features.common.velocity` does all of these steps in
        one call, over a window that is centered on the timestamp.

        A feature reads each value at one timestamp. The time of a feature runs
        from the earliest to the latest value that it combines. With values at
        the offsets ``-2`` and ``1``, it is ``3`` timestamps. With a single
        value, it is the size of the shift. The offset of a value follows from
        these rules:

        - Several shifts in a row add up.
        - An operand without a shift has the offset ``0``.
        - After
          :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`,
          a feature that reads a single timestamp keeps its offset. A feature
          that combines several timestamps, such as a difference, has the
          offset ``0``.
        - Numbers and static operands do not count.

        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.sum`,
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.min`,
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.max` and
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.mean` are
        reductions, the last three also with ``other``. The result of a
        reduction has the time of the shifted features that were reduced. This
        time has to be the same for all of them. A later shift or operand is
        combined with each reduced feature separately, including the unshifted
        ones, and can make their times differ. If the times differ, call
        ``divide_dt()`` before the reduction.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`
            with the same cardinality.

        Raises:
            RuntimeError: When the kernel is compiled, if the time of a feature
                is zero, for example with a shift of ``0``, or if a reduction
                combines features with different times.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> nose = Point("nose", 1)
            >>> displacement = nose.shift([-2], cross=False).to(nose, cross=False)
            >>> velocity = displacement.divide_dt()
            >>> track = np.array([[[0.0, 0.0]], [[1.0, 0.0]], [[6.0, 8.0]]])
            >>> inputs = InputData().add("nose", track)
            >>> velocity.finalize_shift(0.0).compile().compute(inputs)[2].tolist()
            [[3.0, 4.0]]
        """
        ...
    def flatten(self) -> ShiftedScalar:
        """Return the dx and dy components as separate scalar features.

        The order is ``[dx0, dy0, dx1, dy1, ..., dx_{N-1}, dy_{N-1}]``. The
        names of the features end in ``.dx`` and ``.dy``. The result keeps the
        shift.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with two features per vector.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Vector
            >>> body = Layout().entry("head").entry("tail")
            >>> shifted = Vector("heading", body).shift([-1], cross=False)
            >>> shifted.flatten().cardinality
            4
        """
        ...

class Scalar(UnshiftedExpression):
    """Temporal expression for one-dimensional values.

    Each output :term:`feature <Feature>`, a named value at every timestamp, is
    one number. Arithmetic between scalars returns a scalar, and so do some
    methods of a :class:`~vassi.postural_features.expressions.temporal.Vector`, for
    example :meth:`~vassi.postural_features.expressions.temporal.Vector.magnitude`.
    For a quantity that is not a coordinate pair, such as a body length or a
    confidence score, declare a scalar with the name of its source.

    Methods that take a second expression accept unshifted and static ones. A
    static expression has the same value at every timestamp. A
    :term:`shifted expression <Shifted expression>`, which reads its source at
    an offset from the timestamp being computed, raises :exc:`TypeError`. To
    combine this expression with a shifted one, call the method on the shifted
    one or shift this one by ``0`` first.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    turns a shifted expression into an unshifted one, which is accepted too.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import Scalar
        >>> body = Layout().entry("A").entry("B").entry("C")
        >>> length = Scalar("length", body)
        >>> length.cardinality
        3
        >>> length.mean().cardinality
        1
    """

    def __init__(self, name: str, cardinality: int | Layout) -> None:
        """Declare scalars that are read from a named source.

        The :term:`kernel <Kernel>`, the compiled form of the expression, reads
        the array that you added under ``name`` with
        :meth:`InputData.add_scalar <vassi.postural_features.InputData.add_scalar>`.
        Its shape is ``(timestamps, features)``.

        With an integer ``cardinality``,
        :meth:`names() <vassi.postural_features.expressions.Expression.names>`
        returns ``"<name>.0"``, ``"<name>.1"`` and so on. With a
        :class:`~vassi.postural_features.Layout`, the names of its entries replace
        the numbers, and
        :meth:`~vassi.postural_features.expressions.temporal.Scalar.select` accepts
        these names.

        Args:
            name: Name of the source, for example ``"body_length"``.
            cardinality: Number of values, or a
                :class:`~vassi.postural_features.Layout` that names them.

        Raises:
            ValueError: If ``cardinality`` is below ``1`` or a
                :class:`~vassi.postural_features.Layout` without entries.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> Scalar("body_length", 3).names()
            ['body_length.0', 'body_length.1', 'body_length.2']
            >>> neighbors = Layout().entry("near_a").entry("near_b")
            >>> Scalar("distance", neighbors).names()
            ['distance.near_a', 'distance.near_b']
        """
        ...
    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> Scalar:
        """Select scalars by position, by name or with a slice.

        A :class:`slice` works as on a list. A negative start or stop counts
        from the end, a slice that goes beyond either end stops there, and a
        negative step reverses the order.

        Names work if the source was declared with a
        :class:`~vassi.postural_features.Layout` and each feature still stands for
        one of its entries. :class:`~vassi.postural_features.Layout` describes which
        steps keep the names.

        Args:
            indices: A list of positions in ``[0, cardinality)``, a list of
                entry names, or a slice. The result has the features in this
                order. If the selection is empty, compiling the kernel raises
                :exc:`RuntimeError`.

        Returns:
            A new :class:`~vassi.postural_features.expressions.temporal.Scalar` with
            the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> neighbors = Layout().entry("near_a").entry("near_b").entry("near_c")
            >>> Scalar("distance", neighbors).select(["near_a", "near_c"]).names()
            ['distance.near_a', 'distance.near_c']
        """
        ...
    @overload
    def add(self, other: Scalar | StaticScalar, *, cross: bool) -> Scalar: ...
    @overload
    def add(self, other: float) -> Scalar:
        """Add another scalar or a number.

        Args:
            other: The value to add, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body)
            >>> length.add(1.0).cardinality
            2
        """
        ...
    @overload
    def subtract(self, other: Scalar | StaticScalar, *, cross: bool) -> Scalar: ...
    @overload
    def subtract(self, other: float) -> Scalar:
        """Subtract another scalar or a number.

        Args:
            other: The value to subtract, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body)
            >>> length.subtract(0.5).cardinality
            2
        """
        ...
    @overload
    def multiply(self, other: Scalar | StaticScalar, *, cross: bool) -> Scalar: ...
    @overload
    def multiply(self, other: float) -> Scalar:
        """Multiply by another scalar or by a number.

        Args:
            other: The factor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body)
            >>> length.multiply(2.0).cardinality
            2
        """
        ...
    @overload
    def divide(self, other: Scalar | StaticScalar, *, cross: bool) -> Scalar: ...
    @overload
    def divide(self, other: float) -> Scalar:
        """Divide by another scalar or by a number.

        A non-zero value divided by zero gives ``inf`` or ``-inf``, and zero
        divided by zero gives ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            other: The divisor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with one
            feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body)
            >>> length.divide(2.0).cardinality
            2
        """
        ...
    # Reductions
    # The overload declaring ``other`` comes first, on min and on max alike.
    # The signature generator merges the overloads in declaration order, and a
    # keyword-only parameter ahead of a positional-or-keyword one is not a valid
    # ``inspect.Signature``. Reordering these makes importing the package raise
    # at patch time.
    @overload
    def min(
        self, other: Scalar | StaticScalar, *, cross: bool, exclude_nan: bool = True
    ) -> Scalar: ...
    @overload
    def min(self, other: float, *, exclude_nan: bool = True) -> Scalar: ...
    @overload
    def min(self, *, exclude_nan: bool = True) -> Scalar:
        """Take the minimum of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the smallest
        value of all features at each timestamp. With ``other``, each feature
        of the result is the smaller value of one pair.

        By default, the result matches :func:`numpy.nanmin` for all features
        and :func:`numpy.fmin` for pairs. With ``exclude_nan=False``, it
        matches :func:`numpy.min` and :func:`numpy.minimum`.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`. Leave it out (the default) to reduce all
                features to one.
            cross: Required if ``other`` is an expression. When ``True``, pair
                every feature of this expression with every feature of
                ``other``. The cardinality of the result is the product of both
                cardinalities. When ``False``, pair the features one to one. A
                single feature on one side is paired with every feature of the
                other. Leave it out for a plain float, where it is ignored with
                a warning, and without ``other``, where it raises
                :exc:`ValueError`.
            exclude_nan: When ``True`` (the default), ignore ``NaN``. The
                result is then ``NaN`` only if all values are. When ``False``,
                the result is ``NaN`` if any of the values is.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with a
            single feature, or with one feature per pair if ``other`` is given.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.min().cardinality
            1
        """
        ...

    # The overload declaring ``other`` comes first, on min and on max alike.
    # The signature generator merges the overloads in declaration order, and a
    # keyword-only parameter ahead of a positional-or-keyword one is not a valid
    # ``inspect.Signature``. Reordering these makes importing the package raise
    # at patch time.
    @overload
    def max(
        self, other: Scalar | StaticScalar, *, cross: bool, exclude_nan: bool = True
    ) -> Scalar: ...
    @overload
    def max(self, other: float, *, exclude_nan: bool = True) -> Scalar: ...
    @overload
    def max(self, *, exclude_nan: bool = True) -> Scalar:
        """Take the maximum of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the largest
        value of all features at each timestamp. With ``other``, each feature
        of the result is the larger value of one pair.

        By default, the result matches :func:`numpy.nanmax` for all features
        and :func:`numpy.fmax` for pairs. With ``exclude_nan=False``, it
        matches :func:`numpy.max` and :func:`numpy.maximum`.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`. Leave it out (the default) to reduce all
                features to one.
            cross: Required if ``other`` is an expression. When ``True``, pair
                every feature of this expression with every feature of
                ``other``. The cardinality of the result is the product of both
                cardinalities. When ``False``, pair the features one to one. A
                single feature on one side is paired with every feature of the
                other. Leave it out for a plain float, where it is ignored with
                a warning, and without ``other``, where it raises
                :exc:`ValueError`.
            exclude_nan: When ``True`` (the default), ignore ``NaN``. The
                result is then ``NaN`` only if all values are. When ``False``,
                the result is ``NaN`` if any of the values is.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with a
            single feature, or with one feature per pair if ``other`` is given.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.max().cardinality
            1
        """
        ...
    def sum(self) -> Scalar:
        """Sum all features at each timestamp.

        You can use this, for example, to add up the distances of all limbs. If
        any feature is ``NaN``, the result is ``NaN``. To add another scalar,
        call :meth:`~vassi.postural_features.expressions.temporal.Scalar.add`.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with a
            single feature.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.sum().cardinality
            1
        """
        ...
    @overload
    def mean(self, other: Scalar | StaticScalar, *, cross: bool) -> Scalar: ...
    @overload
    def mean(self, other: float) -> Scalar: ...
    @overload
    def mean(self) -> Scalar:
        """Take the mean of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the arithmetic
        mean of all features at each timestamp. With ``other``, each feature of
        the result is the mean of one pair. If any of the values is ``NaN``,
        the result is ``NaN``.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`. Leave it out (the default) to reduce all
                features to one.
            cross: Required if ``other`` is an expression. When ``True``, pair
                every feature of this expression with every feature of
                ``other``. The cardinality of the result is the product of both
                cardinalities. When ``False``, pair the features one to one. A
                single feature on one side is paired with every feature of the
                other. Leave it out for a plain float, where it is ignored with
                a warning, and without ``other``, where it raises
                :exc:`ValueError`.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with a
            single feature, or with one feature per pair if ``other`` is given.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.mean().cardinality
            1
        """
        ...
    # Concatenation
    @overload
    def concatenate(self, other: Scalar | StaticScalar) -> Scalar: ...
    @overload
    def concatenate(self, other: float) -> Scalar:
        """Concatenate the features of this scalar and another.

        The features of ``other`` follow those of this scalar. Use this to put
        different features, for example distances, angles and speeds, into one
        expression that compiles to one kernel.

        Args:
            other: The scalar to append, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar` or
                a :class:`float`.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` whose
            cardinality is the sum of both cardinalities. A float counts as one
            feature.

        Raises:
            TypeError: If ``other`` is a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.concatenate(length).cardinality
            6
        """
        ...
    def shift(self, shifts: Sequence[int], *, cross: bool) -> ShiftedScalar:
        """Shift the scalars in time by one or more offsets.

        A feature with the offset ``-2`` has, at each timestamp, the value from
        two timestamps earlier. A positive offset reads later timestamps. Where
        a shift reads outside the series, for example at the first two
        timestamps with ``-2``, the values are ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        Args:
            shifts: Offsets in timestamps, as integers. ``0`` is the timestamp
                itself.
            cross: When ``True``, return every feature at every offset: all
                offsets of the first feature, then all offsets of the second,
                and so on. The cardinality is multiplied by ``len(shifts)``.
                When ``False``, pair features and offsets one to one. A single
                offset then applies to every feature, and a single feature is
                returned at every offset.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with the shifted features.

        Raises:
            ValueError: If ``shifts`` is empty or contains a shift by more than
                ``16777216`` timestamps in either direction.
            ValueError: If ``cross=False`` and ``len(shifts)`` differs from the
                cardinality, unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.shift([0, 1], cross=True).cardinality
            6
        """
        ...
    def flatten(self) -> Scalar:
        """Return this scalar unchanged.

        A scalar already has a single value per feature. The method exists so
        that the same code can call ``flatten()`` on points, vectors and
        scalars.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar` with the
            same features.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body)
            >>> length.flatten().cardinality
            3
        """
        ...

class ShiftedScalar(ShiftedExpression[Scalar]):
    """Temporal scalars with a shift in time.

    :meth:`Scalar.shift <vassi.postural_features.expressions.temporal.Scalar.shift>`
    returns this :term:`shifted expression <Shifted expression>`, which reads
    its source at an offset from the timestamp being computed. Some methods of
    a :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` return it
    too, for example
    :meth:`~vassi.postural_features.expressions.temporal.ShiftedVector.magnitude`.
    Each output :term:`feature <Feature>`, a named value at every timestamp, is
    one number.
    :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.divide_dt`
    turns the difference between two timestamps into a rate.

    Where a shift reads outside the series, the values are ``NaN``.
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
    fills them and returns the unshifted
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import Scalar
        >>> body = Layout().entry("nose").entry("tail")
        >>> length = Scalar("length", body)
        >>> shifted_length = length.shift([0, 1], cross=True)
        >>> shifted_length.cardinality
        4
    """

    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> ShiftedScalar:
        """Select scalars by position, by name or with a slice.

        A :class:`slice` works as on a list. A negative start or stop counts
        from the end, a slice that goes beyond either end stops there, and a
        negative step reverses the order.

        Names work if the source was declared with a
        :class:`~vassi.postural_features.Layout` and each feature still stands for
        one of its entries. :class:`~vassi.postural_features.Layout` describes which
        steps keep the names. Each selected feature keeps its shift.

        Args:
            indices: A list of positions in ``[0, cardinality)``, a list of
                entry names, or a slice. The result has the features in this
                order. If the selection is empty, compiling the kernel raises
                :exc:`RuntimeError`.

        Returns:
            A new
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` with
            the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> neighbors = Layout().entry("near_a").entry("near_b")
            >>> shifted = Scalar("distance", neighbors).shift([-1], cross=False)
            >>> shifted.select(["near_b"]).names()
            ['distance.near_b.t(-1)']
        """
        ...
    @overload
    def add(
        self, other: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedScalar: ...
    @overload
    def add(self, other: float) -> ShiftedScalar:
        """Add another scalar or a number.

        Args:
            other: The value to add, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.add(1.0).cardinality
            2
        """
        ...
    @overload
    def subtract(
        self, other: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedScalar: ...
    @overload
    def subtract(self, other: float) -> ShiftedScalar:
        """Subtract another scalar or a number.

        Args:
            other: The value to subtract, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.subtract(0.5).cardinality
            2
        """
        ...
    @overload
    def multiply(
        self, other: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedScalar: ...
    @overload
    def multiply(self, other: float) -> ShiftedScalar:
        """Multiply by another scalar or by a number.

        Args:
            other: The factor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.multiply(2.0).cardinality
            2
        """
        ...
    @overload
    def divide(
        self, other: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedScalar: ...
    @overload
    def divide(self, other: float) -> ShiftedScalar:
        """Divide by another scalar or by a number.

        A non-zero value divided by zero gives ``inf`` or ``-inf``, and zero
        divided by zero gives ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            other: The divisor, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with one feature per pair.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.divide(2.0).cardinality
            2
        """
        ...
    def shift(self, shifts: Sequence[int], *, cross: bool) -> ShiftedScalar:
        """Shift the scalars in time by one or more further offsets.

        Each new offset is added to the shift that a feature already has. A
        feature with the offset ``-2`` has, at each timestamp, the value from
        two timestamps earlier. A positive offset reads later timestamps. Where
        a shift reads outside the series, for example at the first two
        timestamps with ``-2``, the values are ``NaN`` until
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        fills them.

        Args:
            shifts: Offsets in timestamps, as integers. ``0`` is the timestamp
                itself.
            cross: When ``True``, return every feature at every offset: all
                offsets of the first feature, then all offsets of the second,
                and so on. The cardinality is multiplied by ``len(shifts)``.
                When ``False``, pair features and offsets one to one. A single
                offset then applies to every feature, and a single feature is
                returned at every offset.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with the shifted features.

        Raises:
            ValueError: If ``shifts`` is empty or contains a shift by more than
                ``16777216`` timestamps in either direction.
            ValueError: If ``cross=False`` and ``len(shifts)`` differs from the
                cardinality, unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.shift([-1, 1], cross=True).cardinality
            4
        """
        ...
    def flatten(self) -> ShiftedScalar:
        """Return this scalar unchanged.

        A scalar already has a single value per feature. The method exists so
        that the same code can call ``flatten()`` on points, vectors and
        scalars.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with the same features.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.flatten().cardinality
            3
        """
        ...
    def divide_dt(self) -> ShiftedScalar:
        """Divide each feature by the time between the values that it reads.

        The result is a rate per timestamp. The distance that a point covers
        between two timestamps, for example, becomes its speed. Multiply by the
        number of timestamps per second for a rate per second.

        Call ``divide_dt()`` before
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`,
        which returns an unshifted expression without this method.
        :func:`~vassi.postural_features.common.speed` and, for the change of a
        scalar, :func:`~vassi.postural_features.common.gradient` do all of these
        steps in one call, over a window that is centered on the timestamp.

        A feature reads each value at one timestamp. The time of a feature runs
        from the earliest to the latest value that it combines. With values at
        the offsets ``-2`` and ``1``, it is ``3`` timestamps. With a single
        value, it is the size of the shift. The offset of a value follows from
        these rules:

        - Several shifts in a row add up.
        - An operand without a shift has the offset ``0``.
        - After
          :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`,
          a feature that reads a single timestamp keeps its offset. A feature
          that combines several timestamps, such as a difference, has the
          offset ``0``.
        - Numbers and static operands do not count.

        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.sum`,
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.min`,
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.max` and
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.mean` are
        reductions, the last three also with ``other``. The result of a
        reduction has the time of the shifted features that were reduced. This
        time has to be the same for all of them. A later shift or operand is
        combined with each reduced feature separately, including the unshifted
        ones, and can make their times differ. If the times differ, call
        ``divide_dt()`` before the reduction.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with the same cardinality.

        Raises:
            RuntimeError: When the kernel is compiled, if the time of a feature
                is zero, for example with a shift of ``0``, or if a reduction
                combines features with different times.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> nose = Point("nose", 1)
            >>> displacement = nose.shift([-2], cross=False).to(nose, cross=False)
            >>> speed = displacement.magnitude().divide_dt()
            >>> track = np.array([[[0.0, 0.0]], [[1.0, 0.0]], [[6.0, 8.0]]])
            >>> inputs = InputData().add("nose", track)
            >>> speed.finalize_shift(0.0).compile().compute(inputs)[2].tolist()
            [[5.0]]
        """
        ...
    # Reductions
    # The overload declaring ``other`` comes first, on min and on max alike.
    # The signature generator merges the overloads in declaration order, and a
    # keyword-only parameter ahead of a positional-or-keyword one is not a valid
    # ``inspect.Signature``. Reordering these makes importing the package raise
    # at patch time.
    @overload
    def min(
        self,
        other: Scalar | ShiftedScalar | StaticScalar,
        *,
        cross: bool,
        exclude_nan: bool = True,
    ) -> ShiftedScalar: ...
    @overload
    def min(self, *, exclude_nan: bool = True) -> ShiftedScalar: ...
    @overload
    def min(self, other: float, *, exclude_nan: bool = True) -> ShiftedScalar:
        """Take the minimum of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the smallest
        value of all features at each timestamp. With ``other``, each feature
        of the result is the smaller value of one pair.

        By default, the result matches :func:`numpy.nanmin` for all features
        and :func:`numpy.fmin` for pairs. With ``exclude_nan=False``, it
        matches :func:`numpy.min` and :func:`numpy.minimum`.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`. Leave it out (the default) to reduce all
                features to one.
            cross: Required if ``other`` is an expression. When ``True``, pair
                every feature of this expression with every feature of
                ``other``. The cardinality of the result is the product of both
                cardinalities. When ``False``, pair the features one to one. A
                single feature on one side is paired with every feature of the
                other. Leave it out for a plain float, where it is ignored with
                a warning, and without ``other``, where it raises
                :exc:`ValueError`.
            exclude_nan: When ``True`` (the default), ignore ``NaN``. The
                result is then ``NaN`` only if all values are. When ``False``,
                the result is ``NaN`` if any of the values is. Where a shift
                reads outside the series, the result stays ``NaN`` with either
                setting until
                :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
                fills it.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with a single feature, or with one feature per pair if ``other`` is
            given.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.min().cardinality
            1
        """
        ...

    # The overload declaring ``other`` comes first, on min and on max alike.
    # The signature generator merges the overloads in declaration order, and a
    # keyword-only parameter ahead of a positional-or-keyword one is not a valid
    # ``inspect.Signature``. Reordering these makes importing the package raise
    # at patch time.
    @overload
    def max(
        self,
        other: Scalar | ShiftedScalar | StaticScalar,
        *,
        cross: bool,
        exclude_nan: bool = True,
    ) -> ShiftedScalar: ...
    @overload
    def max(self, *, exclude_nan: bool = True) -> ShiftedScalar: ...
    @overload
    def max(self, other: float, *, exclude_nan: bool = True) -> ShiftedScalar:
        """Take the maximum of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the largest
        value of all features at each timestamp. With ``other``, each feature
        of the result is the larger value of one pair.

        By default, the result matches :func:`numpy.nanmax` for all features
        and :func:`numpy.fmax` for pairs. With ``exclude_nan=False``, it
        matches :func:`numpy.max` and :func:`numpy.maximum`.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`. Leave it out (the default) to reduce all
                features to one.
            cross: Required if ``other`` is an expression. When ``True``, pair
                every feature of this expression with every feature of
                ``other``. The cardinality of the result is the product of both
                cardinalities. When ``False``, pair the features one to one. A
                single feature on one side is paired with every feature of the
                other. Leave it out for a plain float, where it is ignored with
                a warning, and without ``other``, where it raises
                :exc:`ValueError`.
            exclude_nan: When ``True`` (the default), ignore ``NaN``. The
                result is then ``NaN`` only if all values are. When ``False``,
                the result is ``NaN`` if any of the values is. Where a shift
                reads outside the series, the result stays ``NaN`` with either
                setting until
                :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
                fills it.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with a single feature, or with one feature per pair if ``other`` is
            given.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.max().cardinality
            1
        """
        ...
    def sum(self) -> ShiftedScalar:
        """Sum all features at each timestamp.

        You can use this, for example, to add up the distances of all limbs. If
        any feature is ``NaN``, the result is ``NaN``. The result keeps the
        shift. To add another scalar, call
        :meth:`~vassi.postural_features.expressions.temporal.ShiftedScalar.add`.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with a single feature.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.sum().cardinality
            1
        """
        ...
    @overload
    def mean(self) -> ShiftedScalar: ...
    @overload
    def mean(
        self, other: Scalar | ShiftedScalar | StaticScalar, *, cross: bool
    ) -> ShiftedScalar: ...
    @overload
    def mean(self, other: float) -> ShiftedScalar:
        """Take the mean of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the arithmetic
        mean of all features at each timestamp. With ``other``, each feature of
        the result is the mean of one pair. If any of the values is ``NaN``,
        the result is ``NaN``.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`,
                a :class:`~vassi.postural_features.expressions.static.StaticScalar`
                or a :class:`float`. Leave it out (the default) to reduce all
                features to one.
            cross: Required if ``other`` is an expression. When ``True``, pair
                every feature of this expression with every feature of
                ``other``. The cardinality of the result is the product of both
                cardinalities. When ``False``, pair the features one to one. A
                single feature on one side is paired with every feature of the
                other. Leave it out for a plain float, where it is ignored with
                a warning, and without ``other``, where it raises
                :exc:`ValueError`.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            with a single feature, or with one feature per pair if ``other`` is
            given.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.mean().cardinality
            1
        """
        ...
    # Concatenation (only with other ShiftedScalar)
    def concatenate(self, other: ShiftedScalar) -> ShiftedScalar:
        """Concatenate the features of this scalar and another.

        The features of ``other`` follow those of this scalar.

        To put shifted and unshifted features into one kernel, call
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        on the shifted scalar and concatenate the result.

        Args:
            other: The
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                to append.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
            whose cardinality is the sum of both cardinalities.

        Raises:
            TypeError: If ``other`` is not a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.temporal import Scalar
            >>> body = Layout().entry("A").entry("B").entry("C")
            >>> length = Scalar("length", body).shift([-1], cross=False)
            >>> length.concatenate(length).cardinality
            6
        """
        ...

def cached_scalar(name: str, cardinality: int | Layout) -> Scalar:
    """Create a reference to a cached scalar expression by name.

    The returned :class:`~vassi.postural_features.expressions.temporal.Scalar` stands
    for the expression that you stored under ``name`` with
    :meth:`~vassi.postural_features.expressions.UnshiftedExpression.cache`. Both have
    to be part of the same :term:`kernel <Kernel>`, the compiled form of a
    feature expression.

    Use a reference where you cannot use the expression itself, for example
    because it is defined further down in the file or in another function. If
    the expression is in a variable, use the variable again. The compiler can
    then compute it once for all uses, as
    :meth:`~vassi.postural_features.expressions.Expression.compile` describes.

    With a :class:`~vassi.postural_features.Layout` as ``cardinality``,
    :meth:`~vassi.postural_features.expressions.temporal.Scalar.select` accepts the
    entry names. With an integer, it accepts positions only. In both cases,
    :meth:`names() <vassi.postural_features.expressions.Expression.names>` of an
    expression that contains the reference and the cache returns the names of
    the cached expression. For the reference alone, it returns ``"<name>.0"``,
    ``"<name>.1"`` and so on.

    Args:
        name: Name under which the scalar is cached.
        cardinality: Number of features in the cached expression, or a
            :class:`~vassi.postural_features.Layout` with an entry for each. If the
            number is not that of the cached expression, compiling the kernel
            raises :exc:`RuntimeError`.

    Returns:
        A :class:`~vassi.postural_features.expressions.temporal.Scalar` with the
        values of the cached expression.

    Raises:
        ValueError: If ``name`` is the empty string.
        ValueError: If ``cardinality`` is below ``1`` or a
            :class:`~vassi.postural_features.Layout` without entries.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import cached_scalar
        >>> speed_ref = cached_scalar("speed", Layout().entry("mean").entry("peak"))
        >>> speed_ref.cardinality
        2
        >>> speed_ref.select(["peak"]).names()
        ['speed.1']
    """
    ...

def cached_vector(name: str, cardinality: int | Layout) -> Vector:
    """Create a reference to a cached vector expression by name.

    The returned :class:`~vassi.postural_features.expressions.temporal.Vector` stands
    for the expression that you stored under ``name`` with
    :meth:`~vassi.postural_features.expressions.UnshiftedExpression.cache`. Both have
    to be part of the same :term:`kernel <Kernel>`, the compiled form of a
    feature expression.

    Use a reference where you cannot use the expression itself, for example
    because it is defined further down in the file or in another function. If
    the expression is in a variable, use the variable again. The compiler can
    then compute it once for all uses, as
    :meth:`~vassi.postural_features.expressions.Expression.compile` describes.

    With a :class:`~vassi.postural_features.Layout` as ``cardinality``,
    :meth:`~vassi.postural_features.expressions.temporal.Vector.select` accepts the
    entry names. With an integer, it accepts positions only. In both cases,
    :meth:`names() <vassi.postural_features.expressions.Expression.names>` of an
    expression that contains the reference and the cache returns the names of
    the cached expression. For the reference alone, it returns ``"<name>.0"``,
    ``"<name>.1"`` and so on.

    Args:
        name: Name under which the vector is cached.
        cardinality: Number of features in the cached expression, or a
            :class:`~vassi.postural_features.Layout` with an entry for each. If the
            number is not that of the cached expression, compiling the kernel
            raises :exc:`RuntimeError`.

    Returns:
        A :class:`~vassi.postural_features.expressions.temporal.Vector` with the
        values of the cached expression.

    Raises:
        ValueError: If ``name`` is the empty string.
        ValueError: If ``cardinality`` is below ``1`` or a
            :class:`~vassi.postural_features.Layout` without entries.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import cached_vector
        >>> velocity = cached_vector("velocity", Layout().entry("head").entry("tail"))
        >>> velocity.cardinality
        2
        >>> velocity.select(["tail"]).names()
        ['velocity.1']
    """
    ...

def cached_point(name: str, cardinality: int | Layout) -> Point:
    """Create a reference to a cached point expression by name.

    The returned :class:`~vassi.postural_features.expressions.temporal.Point` stands
    for the expression that you stored under ``name`` with
    :meth:`~vassi.postural_features.expressions.UnshiftedExpression.cache`. Both have
    to be part of the same :term:`kernel <Kernel>`, the compiled form of a
    feature expression.

    Use a reference where you cannot use the expression itself, for example
    because it is defined further down in the file or in another function. If
    the expression is in a variable, use the variable again. The compiler can
    then compute it once for all uses, as
    :meth:`~vassi.postural_features.expressions.Expression.compile` describes.

    With a :class:`~vassi.postural_features.Layout` as ``cardinality``,
    :meth:`~vassi.postural_features.expressions.temporal.Point.select` accepts the
    entry names. With an integer, it accepts positions only. In both cases,
    :meth:`names() <vassi.postural_features.expressions.Expression.names>` of an
    expression that contains the reference and the cache returns the names of
    the cached expression. For the reference alone, it returns ``"<name>.0"``,
    ``"<name>.1"`` and so on.

    Args:
        name: Name under which the point is cached.
        cardinality: Number of features in the cached expression, or a
            :class:`~vassi.postural_features.Layout` with an entry for each. If the
            number is not that of the cached expression, compiling the kernel
            raises :exc:`RuntimeError`.

    Returns:
        A :class:`~vassi.postural_features.expressions.temporal.Point` with the
        values of the cached expression.

    Raises:
        ValueError: If ``name`` is the empty string.
        ValueError: If ``cardinality`` is below ``1`` or a
            :class:`~vassi.postural_features.Layout` without entries.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import cached_point
        >>> keypoints = cached_point("smoothed", Layout().entry("nose").entry("tail"))
        >>> keypoints.cardinality
        2
        >>> keypoints.select(["tail"]).names()
        ['smoothed.1']
    """
    ...
