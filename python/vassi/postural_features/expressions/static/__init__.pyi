"""Static expressions for features derived from values that do not change over time.

An expression of this module describes :term:`features <Feature>`, named values
that are the same at every :term:`timestamp <Timestamp>`, one time index of the
series. Such a value is called static, for example a body length or the
position of a nest. :class:`~vassi.postural_features.expressions.static.StaticPoint`
stands for positions,
:class:`~vassi.postural_features.expressions.static.StaticVector` for displacements
and :class:`~vassi.postural_features.expressions.static.StaticScalar` for single
numbers. Their sources, the input arrays that they read, do not have a time
axis.
:func:`~vassi.postural_features.expressions.static.cached_static_point`,
:func:`~vassi.postural_features.expressions.static.cached_static_vector` and
:func:`~vassi.postural_features.expressions.static.cached_static_scalar` refer to a
cached expression by name.

To start, declare a :class:`~vassi.postural_features.expressions.static.StaticPoint`,
for example for the landmarks of an arena, and pass it to a method of a
temporal expression, such as
:meth:`Point.to <vassi.postural_features.expressions.temporal.Point.to>`. Use
:meth:`StaticScalar.constant <vassi.postural_features.expressions.static.StaticScalar.constant>`
for values that you know when you write the expression. The package page
:mod:`~vassi.postural_features.expressions` describes how the features of two
expressions are paired.
"""

from collections.abc import Sequence
from typing import overload

from ... import Layout
from .. import StaticExpression
from ..temporal import (
    Point,
    Scalar,
    ShiftedScalar,
    ShiftedVector,
    Vector,
)

class StaticPoint(StaticExpression):
    """Static expression for 2-D positions.

    A static point expression stands for x and y coordinates that do not change
    over time, for example the corners of an arena or a calibration point of an
    individual. Each point is one output :term:`feature <Feature>`, a named
    value. In a computation with a temporal expression, the points have the
    same position at every :term:`timestamp <Timestamp>`, one time index of the
    series. Static points cannot be shifted in time.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions.static import StaticPoint
        >>> layout = layout_three_keypoints()
        >>> reference = StaticPoint("reference", layout)
        >>> reference.cardinality
        3
        >>> reference.names()
        ['reference.nose', 'reference.left_ear', 'reference.right_ear']
        >>> StaticPoint("p", 2).names()
        ['p.0', 'p.1']
    """

    def __init__(self, name: str, cardinality: int | Layout) -> None:
        """Declare points that are read from a named source.

        The :term:`kernel <Kernel>`, the compiled form of the expression, reads
        the array that you added under ``name`` with
        :meth:`InputData.add_static <vassi.postural_features.InputData.add_static>`.
        Its shape is ``(points, 2)``.

        With an integer ``cardinality``,
        :meth:`names() <vassi.postural_features.expressions.Expression.names>`
        returns ``"<name>.0"``, ``"<name>.1"`` and so on. With a
        :class:`~vassi.postural_features.Layout`, the names of its entries replace
        the numbers, and
        :meth:`~vassi.postural_features.expressions.static.StaticPoint.select`
        accepts these names.

        Args:
            name: Name of the source, for example ``"arena"``.
            cardinality: Number of points, or a
                :class:`~vassi.postural_features.Layout` that names them.

        Raises:
            ValueError: If ``cardinality`` is below ``1`` or a
                :class:`~vassi.postural_features.Layout` without entries.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> reference = StaticPoint("reference", layout)
            >>> reference.cardinality
            3
        """
        ...
    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> StaticPoint:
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
            A new :class:`~vassi.postural_features.expressions.static.StaticPoint`
            with the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> reference = StaticPoint("reference", layout)
            >>> reference.select(["nose", "right_ear"]).names()
            ['reference.nose', 'reference.right_ear']
        """
        ...
    @overload
    def to(self, target: StaticPoint, *, cross: bool) -> StaticVector: ...
    @overload
    def to(self, target: Point, *, cross: bool) -> Vector:
        """Compute the displacement vectors from these points to target points.

        Each vector is the position of the target point minus the position of
        this point.

        A :class:`~vassi.postural_features.expressions.temporal.ShiftedPoint` as
        ``target`` raises :exc:`TypeError`. Call
        :meth:`ShiftedPoint.to <vassi.postural_features.expressions.temporal.ShiftedPoint.to>`
        on the shifted points and pass these points as its ``target``. The
        vectors then point in the opposite direction.
        :func:`~vassi.postural_features.common.segment` accepts shifted points too
        and returns segments from these points to the shifted ones.

        Args:
            target: The target points, a
                :class:`~vassi.postural_features.expressions.static.StaticPoint` or a
                :class:`~vassi.postural_features.expressions.temporal.Point`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``target``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one displacement per pair of points. If ``target`` is temporal, the
            result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> src = StaticPoint("body", layout)
            >>> target = StaticPoint("anchors", layout)
            >>> edges = src.to(target, cross=False)
            >>> edges.cardinality
            3
        """
        ...
    def flatten(self) -> StaticScalar:
        """Return the x and y coordinates as separate scalar features.

        The order is ``[x0, y0, x1, y1, ..., x_{N-1}, y_{N-1}]``. The names of
        the features end in ``.x`` and ``.y``.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            two features per point.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> reference = StaticPoint("reference", layout)
            >>> reference.flatten().names()[:2]
            ['reference.nose.x', 'reference.nose.y']
        """
        ...

class StaticVector(StaticExpression):
    """Static expression for 2-D displacement vectors.

    Each output :term:`feature <Feature>`, a named value, is a pair
    ``(dx, dy)`` that does not change over time.
    :meth:`StaticPoint.to <vassi.postural_features.expressions.static.StaticPoint.to>`
    returns the vectors between static points. If your data already contain
    displacements, such as axes that are aligned with the arena, declare a
    static vector with the name of their source.

    Methods that take a second expression accept static, unshifted and shifted
    ones. With a static expression or a number, the result is static. With a
    temporal expression, the static vector has the same value at every
    :term:`timestamp <Timestamp>`, one time index of the series, and the result
    is temporal. The result is shifted if the second expression is a
    :term:`shifted expression <Shifted expression>`, which reads its source at
    an offset from the timestamp being computed.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions.static import StaticPoint
        >>> layout = layout_three_keypoints()
        >>> src = StaticPoint("source", layout)
        >>> target = StaticPoint("target", layout)
        >>> edges = src.to(target, cross=False)
        >>> edges.cardinality
        3
    """

    def __init__(self, name: str, cardinality: int | Layout) -> None:
        """Declare vectors that are read from a named source.

        The :term:`kernel <Kernel>`, the compiled form of the expression, reads
        the array that you added under ``name`` with
        :meth:`InputData.add_static <vassi.postural_features.InputData.add_static>`.
        Its shape is ``(features, 2)``, as for a
        :class:`~vassi.postural_features.expressions.static.StaticPoint`, but each
        pair is a displacement.

        With an integer ``cardinality``,
        :meth:`names() <vassi.postural_features.expressions.Expression.names>`
        returns ``"<name>.0"``, ``"<name>.1"`` and so on. With a
        :class:`~vassi.postural_features.Layout`, the names of its entries replace
        the numbers, and
        :meth:`~vassi.postural_features.expressions.static.StaticVector.select`
        accepts these names.

        Args:
            name: Name of the source, for example ``"arena_axis"``.
            cardinality: Number of vectors, or a
                :class:`~vassi.postural_features.Layout` that names them.

        Raises:
            ValueError: If ``cardinality`` is below ``1`` or a
                :class:`~vassi.postural_features.Layout` without entries.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> arena_axis = StaticVector("arena_axis", 2)
            >>> arena_axis.cardinality
            2
        """
        ...
    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> StaticVector:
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
            A new :class:`~vassi.postural_features.expressions.static.StaticVector`
            with the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axes = Layout().entry("major").entry("minor")
            >>> StaticVector("arena_axis", axes).select(["minor"]).names()
            ['arena_axis.minor']
        """
        ...
    def magnitude(self) -> StaticScalar:
        """Compute the Euclidean length of each vector.

        The length is :math:`\\sqrt{dx^2 + dy^2}`.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one length per vector.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> edges = StaticPoint("source", layout).to(
            ...     StaticPoint("target", layout), cross=False
            ... )
            >>> edges.magnitude().cardinality
            3
        """
        ...
    @overload
    def angle(self, other: StaticVector, *, cross: bool) -> StaticScalar: ...
    @overload
    def angle(self, other: Vector, *, cross: bool) -> Scalar: ...
    @overload
    def angle(self, other: ShiftedVector, *, cross: bool) -> ShiftedScalar:
        """Compute the signed angle from this vector to another.

        The angle is in radians and lies in :math:`[-\\pi, \\pi]`. With the y
        axis pointing up, a positive angle is a counter-clockwise turn from
        this vector to ``other``. In image coordinates the y axis points down,
        and a positive angle appears as a clockwise turn.

        If either vector has zero length, the angle is ``0.0``.

        Args:
            other: The other vector, a
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one signed angle per pair, in radians. If ``other`` is temporal,
            the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axis, reference = StaticVector("axis", 1), StaticVector("reference", 1)
            >>> inputs = InputData().add_static("axis", np.array([[3.0, 4.0]]))
            >>> inputs = inputs.add_static("reference", np.array([[2.0, 0.0]]))
            >>> kernel = axis.angle(reference, cross=False).compile()
            >>> kernel.compute(inputs).round(3).tolist()
            [[-0.927]]
        """
        ...
    @overload
    def alignment(self, other: StaticVector, *, cross: bool) -> StaticScalar: ...
    @overload
    def alignment(self, other: Vector, *, cross: bool) -> Scalar: ...
    @overload
    def alignment(self, other: ShiftedVector, *, cross: bool) -> ShiftedScalar:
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
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one cosine similarity per pair. If ``other`` is temporal, the
            result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axis, reference = StaticVector("axis", 1), StaticVector("reference", 1)
            >>> inputs = InputData().add_static("axis", np.array([[3.0, 4.0]]))
            >>> inputs = inputs.add_static("reference", np.array([[2.0, 0.0]]))
            >>> kernel = axis.alignment(reference, cross=False).compile()
            >>> kernel.compute(inputs).round(3).tolist()
            [[0.6]]
        """
        ...
    @overload
    def project(self, onto: StaticVector, *, cross: bool) -> StaticVector: ...
    @overload
    def project(self, onto: Vector, *, cross: bool) -> Vector: ...
    @overload
    def project(self, onto: ShiftedVector, *, cross: bool) -> ShiftedVector:
        """Project this vector onto another vector.

        The projection is the part of this vector along ``onto``. It is
        ``onto`` multiplied by the coefficient that
        :meth:`~vassi.postural_features.expressions.static.StaticVector.project_scalar`
        returns.
        :meth:`~vassi.postural_features.expressions.static.StaticVector.reject`
        returns the rest of this vector, which is perpendicular to ``onto``.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one projection per pair. If ``onto`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``onto`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axis, reference = StaticVector("axis", 1), StaticVector("reference", 1)
            >>> inputs = InputData().add_static("axis", np.array([[3.0, 4.0]]))
            >>> inputs = inputs.add_static("reference", np.array([[2.0, 0.0]]))
            >>> kernel = axis.project(reference, cross=False).compile()
            >>> kernel.compute(inputs).tolist()
            [[3.0, 0.0]]
        """
        ...
    @overload
    def project_scalar(self, onto: StaticVector, *, cross: bool) -> StaticScalar: ...
    @overload
    def project_scalar(self, onto: Vector, *, cross: bool) -> Scalar: ...
    @overload
    def project_scalar(self, onto: ShiftedVector, *, cross: bool) -> ShiftedScalar:
        """Compute the projection coefficient of this vector onto another.

        The projection of this vector is ``onto`` multiplied by this
        coefficient, :math:`(self \\cdot onto) / (onto \\cdot onto)`. It is
        ``1`` where the projection equals ``onto``, positive where the two
        vectors are less than 90 degrees apart and negative where they are more
        than 90 degrees apart. For the signed length of the projection, take
        the x component of
        :meth:`~vassi.postural_features.expressions.static.StaticVector.project_components`.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one projection coefficient per pair. If ``onto`` is temporal, the
            result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``onto`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axis, reference = StaticVector("axis", 1), StaticVector("reference", 1)
            >>> inputs = InputData().add_static("axis", np.array([[3.0, 4.0]]))
            >>> inputs = inputs.add_static("reference", np.array([[2.0, 0.0]]))
            >>> kernel = axis.project_scalar(reference, cross=False).compile()
            >>> kernel.compute(inputs).tolist()
            [[1.5]]
        """
        ...
    @overload
    def project_components(
        self, onto: StaticVector, *, cross: bool
    ) -> StaticVector: ...
    @overload
    def project_components(self, onto: Vector, *, cross: bool) -> Vector: ...
    @overload
    def project_components(self, onto: ShiftedVector, *, cross: bool) -> ShiftedVector:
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
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one pair of lengths, ``(parallel, perpendicular)``, per pair of
            vectors. If ``onto`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``onto`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axis, reference = StaticVector("axis", 1), StaticVector("reference", 1)
            >>> inputs = InputData().add_static("axis", np.array([[3.0, 4.0]]))
            >>> inputs = inputs.add_static("reference", np.array([[2.0, 0.0]]))
            >>> kernel = axis.project_components(reference, cross=False).compile()
            >>> kernel.compute(inputs).tolist()
            [[3.0, 4.0]]
        """
        ...
    @overload
    def reject(self, onto: StaticVector, *, cross: bool) -> StaticVector: ...
    @overload
    def reject(self, onto: Vector, *, cross: bool) -> Vector: ...
    @overload
    def reject(self, onto: ShiftedVector, *, cross: bool) -> ShiftedVector:
        """Compute the part of this vector that is perpendicular to another.

        This part, the rejection, is this vector minus its projection onto
        ``onto``.
        :meth:`~vassi.postural_features.expressions.static.StaticVector.project`
        returns the projection.

        If ``onto`` has zero length, the result is ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            onto: The vector to project onto, a
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``onto``. The cardinality of the result is the
                product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one perpendicular part per pair. If ``onto`` is temporal, the
            result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``onto`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.expressions.static import StaticVector
            >>> axis, reference = StaticVector("axis", 1), StaticVector("reference", 1)
            >>> inputs = InputData().add_static("axis", np.array([[3.0, 4.0]]))
            >>> inputs = inputs.add_static("reference", np.array([[2.0, 0.0]]))
            >>> kernel = axis.reject(reference, cross=False).compile()
            >>> kernel.compute(inputs).tolist()
            [[0.0, 4.0]]
        """
        ...
    @overload
    def add(self, other: StaticVector, *, cross: bool) -> StaticVector: ...
    @overload
    def add(self, other: Vector, *, cross: bool) -> Vector: ...
    @overload
    def add(self, other: ShiftedVector, *, cross: bool) -> ShiftedVector:
        """Add another vector.

        The dx and dy components are added separately.

        Args:
            other: The vector to add, a
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one feature per pair. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> src = StaticPoint("source", layout)
            >>> target = StaticPoint("target", layout)
            >>> edges = src.to(target, cross=False)
            >>> edges.add(edges, cross=False).cardinality
            3
        """
        ...
    @overload
    def subtract(self, other: StaticVector, *, cross: bool) -> StaticVector: ...
    @overload
    def subtract(self, other: Vector, *, cross: bool) -> Vector: ...
    @overload
    def subtract(self, other: ShiftedVector, *, cross: bool) -> ShiftedVector:
        """Subtract another vector.

        The dx and dy components are subtracted separately.

        Args:
            other: The vector to subtract, a
                :class:`~vassi.postural_features.expressions.static.StaticVector`, a
                :class:`~vassi.postural_features.expressions.temporal.Vector` or a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one feature per pair. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> src = StaticPoint("source", layout)
            >>> target = StaticPoint("target", layout)
            >>> edges = src.to(target, cross=False)
            >>> edges.subtract(edges, cross=False).cardinality
            3
        """
        ...
    @overload
    def multiply(self, scalar: StaticScalar, *, cross: bool) -> StaticVector: ...
    @overload
    def multiply(self, scalar: float) -> StaticVector: ...
    @overload
    def multiply(self, scalar: Scalar, *, cross: bool) -> Vector: ...
    @overload
    def multiply(self, scalar: ShiftedScalar, *, cross: bool) -> ShiftedVector:
        """Multiply each vector by a scalar.

        The dx and dy components are multiplied by the same value.

        Args:
            scalar: The factor, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``scalar``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one feature per pair. If ``scalar`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``scalar`` is shifted.

        Raises:
            TypeError: If ``scalar`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import (
            ...     StaticPoint, StaticScalar
            ... )
            >>> layout = layout_three_keypoints()
            >>> src = StaticPoint("source", layout)
            >>> target = StaticPoint("target", layout)
            >>> edges = src.to(target, cross=False)
            >>> scale = StaticScalar.constant([2.0, 2.0, 2.0])
            >>> edges.multiply(scale, cross=False).cardinality
            3
        """
        ...
    @overload
    def divide(self, scalar: StaticScalar, *, cross: bool) -> StaticVector: ...
    @overload
    def divide(self, scalar: float) -> StaticVector: ...
    @overload
    def divide(self, scalar: Scalar, *, cross: bool) -> Vector: ...
    @overload
    def divide(self, scalar: ShiftedScalar, *, cross: bool) -> ShiftedVector:
        """Divide each vector by a scalar.

        The dx and dy components are divided by the same value. A non-zero
        value divided by zero gives ``inf`` or ``-inf``, and zero divided by
        zero gives ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            scalar: The divisor, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``scalar``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticVector` with
            one feature per pair. If ``scalar`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Vector`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
            ``scalar`` is shifted.

        Raises:
            TypeError: If ``scalar`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> src = StaticPoint("source", layout)
            >>> target = StaticPoint("target", layout)
            >>> edges = src.to(target, cross=False)
            >>> edges.divide(2.0).cardinality
            3
        """
        ...
    def flatten(self) -> StaticScalar:
        """Return the dx and dy components as separate scalar features.

        The order is ``[dx0, dy0, dx1, dy1, ..., dx_{N-1}, dy_{N-1}]``. The
        names of the features end in ``.dx`` and ``.dy``.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            two features per vector.

        Example:
            >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
            >>> from vassi.postural_features.expressions.static import StaticPoint
            >>> layout = layout_three_keypoints()
            >>> edges = StaticPoint("source", layout).to(
            ...     StaticPoint("target", layout), cross=False
            ... )
            >>> edges.flatten().cardinality
            6
        """
        ...

class StaticScalar(StaticExpression):
    """Static expression for one-dimensional values.

    Each output :term:`feature <Feature>`, a named value, is one number that
    does not change over time, for example a threshold or the body length of an
    individual.
    :meth:`~vassi.postural_features.expressions.static.StaticScalar.constant` creates
    a static scalar from numbers that you know when you write the expression.
    If the numbers are part of your data, declare a static scalar with the name
    of their source. Arithmetic between static scalars returns a static scalar,
    and so do some methods of a
    :class:`~vassi.postural_features.expressions.static.StaticVector`, for example
    :meth:`~vassi.postural_features.expressions.static.StaticVector.magnitude`.

    Methods that take a second expression accept static, unshifted and shifted
    ones. Only
    :meth:`~vassi.postural_features.expressions.static.StaticScalar.concatenate` does
    not accept shifted ones. With a static expression or a number, the result
    is static. With a temporal expression, the static scalar has the same value
    at every :term:`timestamp <Timestamp>`, one time index of the series, and
    the result is temporal. The result is shifted if the second expression is a
    :term:`shifted expression <Shifted expression>`, which reads its source at
    an offset from the timestamp being computed.

    Example:
        >>> from vassi.postural_features.expressions.static import StaticScalar
        >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
        >>> values.cardinality
        3
        >>> values.sum().cardinality
        1
    """

    def __init__(self, name: str, cardinality: int | Layout) -> None:
        """Declare scalars that are read from a named source.

        The :term:`kernel <Kernel>`, the compiled form of the expression, reads
        the array that you added under ``name`` with
        :meth:`InputData.add_static_scalar <vassi.postural_features.InputData.add_static_scalar>`.
        Its shape is ``(features,)``.

        With an integer ``cardinality``,
        :meth:`names() <vassi.postural_features.expressions.Expression.names>`
        returns ``"<name>.0"``, ``"<name>.1"`` and so on. With a
        :class:`~vassi.postural_features.Layout`, the names of its entries replace
        the numbers, and
        :meth:`~vassi.postural_features.expressions.static.StaticScalar.select`
        accepts these names.

        If you know the values when you write the expression, use
        :meth:`~vassi.postural_features.expressions.static.StaticScalar.constant`
        instead.

        Args:
            name: Name of the source, for example ``"body_length"``.
            cardinality: Number of values, or a
                :class:`~vassi.postural_features.Layout` that names them.

        Raises:
            ValueError: If ``cardinality`` is below ``1`` or a
                :class:`~vassi.postural_features.Layout` without entries.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> size_prior = StaticScalar("size_prior", 3)
            >>> size_prior.cardinality
            3
            >>> size_prior.names()
            ['size_prior.0', 'size_prior.1', 'size_prior.2']
        """
        ...
    def select(self, indices: Sequence[int] | Sequence[str] | slice) -> StaticScalar:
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
            A new :class:`~vassi.postural_features.expressions.static.StaticScalar`
            with the selected features.

        Raises:
            ValueError: If a position in the list is out of bounds, if a name
                is not an entry of the layout, or if names are passed for an
                expression without a layout.
            ValueError: If ``indices`` contains both positions and names.
            ValueError: If the step of a slice is zero.

        Example:
            >>> from vassi.postural_features import Layout
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> neighbors = Layout().entry("near_a").entry("near_b")
            >>> StaticScalar("rank", neighbors).select(["near_b"]).names()
            ['rank.near_b']
        """
        ...
    @staticmethod
    def constant(values: Sequence[float]) -> StaticScalar:
        """Create a static scalar from a sequence of numbers.

        The numbers are part of the expression, and the kernel does not need a
        source for them. Each number is one feature. In arithmetic with another
        expression, a single number is paired with every feature of the other.
        For several numbers, ``cross`` sets how they are paired, as
        :meth:`~vassi.postural_features.expressions.static.StaticScalar.add`
        describes.

        Args:
            values: The numbers, at least one.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one feature per number.

        Raises:
            ValueError: If ``values`` is empty.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> StaticScalar.constant([1.0, 2.0, 3.0]).cardinality
            3
            >>> StaticScalar.constant([5.0]).cardinality
            1
        """
        ...
    @overload
    def add(self, other: StaticScalar, *, cross: bool) -> StaticScalar: ...
    @overload
    def add(self, other: float) -> StaticScalar: ...
    @overload
    def add(self, other: Scalar, *, cross: bool) -> Scalar: ...
    @overload
    def add(self, other: ShiftedScalar, *, cross: bool) -> ShiftedScalar:
        """Add another scalar or a number.

        Args:
            other: The value to add, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one feature per pair. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
            >>> values.add(0.5).cardinality
            3
        """
        ...
    @overload
    def subtract(self, other: StaticScalar, *, cross: bool) -> StaticScalar: ...
    @overload
    def subtract(self, other: float) -> StaticScalar: ...
    @overload
    def subtract(self, other: Scalar, *, cross: bool) -> Scalar: ...
    @overload
    def subtract(self, other: ShiftedScalar, *, cross: bool) -> ShiftedScalar:
        """Subtract another scalar or a number.

        Args:
            other: The value to subtract, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one feature per pair. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
            >>> values.subtract(values, cross=False).cardinality
            3
        """
        ...
    @overload
    def multiply(self, other: StaticScalar, *, cross: bool) -> StaticScalar: ...
    @overload
    def multiply(self, other: float) -> StaticScalar: ...
    @overload
    def multiply(self, other: Scalar, *, cross: bool) -> Scalar: ...
    @overload
    def multiply(self, other: ShiftedScalar, *, cross: bool) -> ShiftedScalar:
        """Multiply by another scalar or by a number.

        Args:
            other: The factor, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one feature per pair. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> a = StaticScalar.constant([1.0, 2.0])
            >>> b = StaticScalar.constant([10.0, 20.0, 30.0])
            >>> a.multiply(b, cross=True).cardinality
            6
        """
        ...
    @overload
    def divide(self, other: StaticScalar, *, cross: bool) -> StaticScalar: ...
    @overload
    def divide(self, other: float) -> StaticScalar: ...
    @overload
    def divide(self, other: Scalar, *, cross: bool) -> Scalar: ...
    @overload
    def divide(self, other: ShiftedScalar, *, cross: bool) -> ShiftedScalar:
        """Divide by another scalar or by a number.

        A non-zero value divided by zero gives ``inf`` or ``-inf``, and zero
        divided by zero gives ``NaN``.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Args:
            other: The divisor, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
                or a :class:`float`.
            cross: When ``True``, pair every feature of this expression with
                every feature of ``other``. The cardinality of the result is
                the product of both cardinalities. When ``False``, pair the
                features one to one. A single feature on one side is paired
                with every feature of the other. Leave it out for a plain
                float, where it is ignored with a warning.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            one feature per pair. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            TypeError: If ``other`` is an expression and ``cross`` is missing.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([2.0, 4.0, 6.0])
            >>> values.divide(2.0).cardinality
            3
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
        self, other: StaticScalar, *, cross: bool, exclude_nan: bool = True
    ) -> StaticScalar: ...
    @overload
    def min(self, *, exclude_nan: bool = True) -> StaticScalar: ...
    @overload
    def min(self, other: float, *, exclude_nan: bool = True) -> StaticScalar: ...
    @overload
    def min(
        self, other: Scalar, *, cross: bool, exclude_nan: bool = True
    ) -> Scalar: ...
    @overload
    def min(
        self, other: ShiftedScalar, *, cross: bool, exclude_nan: bool = True
    ) -> ShiftedScalar:
        """Take the minimum of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the smallest
        value of all features. With ``other``, each feature of the result is
        the smaller value of one pair.

        By default, the result matches :func:`numpy.nanmin` for all features
        and :func:`numpy.fmin` for pairs. With ``exclude_nan=False``, it
        matches :func:`numpy.min` and :func:`numpy.minimum`.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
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
                the result is ``NaN`` if any of the values is.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            a single feature, or with one feature per pair if ``other`` is
            given. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
            >>> values.min().cardinality
            1
            >>> other = StaticScalar.constant([0.5, 2.5, 1.5])
            >>> values.min(other, cross=False).cardinality
            3
        """
        ...

    # The overload declaring ``other`` comes first, on min and on max alike.
    # The signature generator merges the overloads in declaration order, and a
    # keyword-only parameter ahead of a positional-or-keyword one is not a valid
    # ``inspect.Signature``. Reordering these makes importing the package raise
    # at patch time.
    @overload
    def max(
        self, other: StaticScalar, *, cross: bool, exclude_nan: bool = True
    ) -> StaticScalar: ...
    @overload
    def max(self, *, exclude_nan: bool = True) -> StaticScalar: ...
    @overload
    def max(self, other: float, *, exclude_nan: bool = True) -> StaticScalar: ...
    @overload
    def max(
        self, other: Scalar, *, cross: bool, exclude_nan: bool = True
    ) -> Scalar: ...
    @overload
    def max(
        self, other: ShiftedScalar, *, cross: bool, exclude_nan: bool = True
    ) -> ShiftedScalar:
        """Take the maximum of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the largest
        value of all features. With ``other``, each feature of the result is
        the larger value of one pair.

        By default, the result matches :func:`numpy.nanmax` for all features
        and :func:`numpy.fmax` for pairs. With ``exclude_nan=False``, it
        matches :func:`numpy.max` and :func:`numpy.maximum`.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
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
                the result is ``NaN`` if any of the values is.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            a single feature, or with one feature per pair if ``other`` is
            given. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
            >>> values.max().cardinality
            1
        """
        ...
    def sum(self) -> StaticScalar:
        """Sum all features.

        If any feature is ``NaN``, the result is ``NaN``. To add another
        scalar, call
        :meth:`~vassi.postural_features.expressions.static.StaticScalar.add`.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            a single feature.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0, 4.0])
            >>> values.sum().cardinality
            1
        """
        ...
    @overload
    def mean(self) -> StaticScalar: ...
    @overload
    def mean(self, other: StaticScalar, *, cross: bool) -> StaticScalar: ...
    @overload
    def mean(self, other: float) -> StaticScalar: ...
    @overload
    def mean(self, other: Scalar, *, cross: bool) -> Scalar: ...
    @overload
    def mean(self, other: ShiftedScalar, *, cross: bool) -> ShiftedScalar:
        """Take the mean of all features, or of this scalar and another.

        Without ``other``, the result has a single feature with the arithmetic
        mean of all features. With ``other``, each feature of the result is the
        mean of one pair. If any of the values is ``NaN``, the result is
        ``NaN``.

        Args:
            other: The second operand, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar`, a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`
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
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            a single feature, or with one feature per pair if ``other`` is
            given. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`, or a
            :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar` if
            ``other`` is shifted.

        Raises:
            ValueError: If ``cross`` is passed without ``other``.
            ValueError: If ``cross=False`` and the two cardinalities differ,
                unless one of them is ``1``.
            TypeError: If ``other`` is an expression and ``cross`` is missing.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
            >>> values.mean().cardinality
            1
        """
        ...
    # Concatenation (not with ShiftedScalar)
    @overload
    def concatenate(self, other: StaticScalar) -> StaticScalar: ...
    @overload
    def concatenate(self, other: float) -> StaticScalar: ...
    @overload
    def concatenate(self, other: Scalar) -> Scalar:
        """Concatenate the features of this scalar and another.

        The features of ``other`` follow those of this scalar. Use this to put
        different features, for example distances and angles, into one
        expression that compiles to one kernel.

        To put static and shifted features into one kernel, call
        :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift`
        on the shifted scalar and concatenate the result.

        Args:
            other: The scalar to append, a
                :class:`~vassi.postural_features.expressions.static.StaticScalar`, a
                :class:`~vassi.postural_features.expressions.temporal.Scalar` or a
                :class:`float`.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` whose
            cardinality is the sum of both cardinalities. A float counts as one
            feature. If ``other`` is temporal, the result is a
            :class:`~vassi.postural_features.expressions.temporal.Scalar`.

        Raises:
            TypeError: If ``other`` is a
                :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> a = StaticScalar.constant([1.0, 2.0])
            >>> b = StaticScalar.constant([10.0])
            >>> a.concatenate(b).cardinality
            3
        """
        ...
    def flatten(self) -> StaticScalar:
        """Return this scalar unchanged.

        A scalar already has a single value per feature. The method exists so
        that the same code can call ``flatten()`` on points, vectors and
        scalars.

        Returns:
            A :class:`~vassi.postural_features.expressions.static.StaticScalar` with
            the same features.

        Example:
            >>> from vassi.postural_features.expressions.static import StaticScalar
            >>> values = StaticScalar.constant([1.0, 2.0, 3.0])
            >>> values.flatten().cardinality == values.cardinality
            True
        """
        ...

def cached_static_scalar(name: str, cardinality: int | Layout) -> StaticScalar:
    """Create a reference to a cached static scalar expression by name.

    The returned :class:`~vassi.postural_features.expressions.static.StaticScalar`
    stands for the expression that you stored under ``name`` with
    :meth:`~vassi.postural_features.expressions.StaticExpression.cache`. Both have to
    be part of the same :term:`kernel <Kernel>`, the compiled form of a feature
    expression.

    Use a reference where you cannot use the expression itself, for example
    because it is defined further down in the file or in another function. If
    the expression is in a variable, use the variable again. The compiler can
    then compute it once for all uses, as
    :meth:`~vassi.postural_features.expressions.Expression.compile` describes.

    With a :class:`~vassi.postural_features.Layout` as ``cardinality``,
    :meth:`~vassi.postural_features.expressions.static.StaticScalar.select` accepts
    the entry names. With an integer, it accepts positions only. In both cases,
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
        A :class:`~vassi.postural_features.expressions.static.StaticScalar` with the
        values of the cached expression.

    Raises:
        ValueError: If ``name`` is the empty string.
        ValueError: If ``cardinality`` is below ``1`` or a
            :class:`~vassi.postural_features.Layout` without entries.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.static import cached_static_scalar
        >>> parts = Layout().entry("body").entry("tail")
        >>> sizes = cached_static_scalar("sizes", parts)
        >>> sizes.cardinality
        2
        >>> sizes.select(["tail"]).names()
        ['sizes.1']
    """
    ...

def cached_static_vector(name: str, cardinality: int | Layout) -> StaticVector:
    """Create a reference to a cached static vector expression by name.

    The returned :class:`~vassi.postural_features.expressions.static.StaticVector`
    stands for the expression that you stored under ``name`` with
    :meth:`~vassi.postural_features.expressions.StaticExpression.cache`. Both have to
    be part of the same :term:`kernel <Kernel>`, the compiled form of a feature
    expression.

    Use a reference where you cannot use the expression itself, for example
    because it is defined further down in the file or in another function. If
    the expression is in a variable, use the variable again. The compiler can
    then compute it once for all uses, as
    :meth:`~vassi.postural_features.expressions.Expression.compile` describes.

    With a :class:`~vassi.postural_features.Layout` as ``cardinality``,
    :meth:`~vassi.postural_features.expressions.static.StaticVector.select` accepts
    the entry names. With an integer, it accepts positions only. In both cases,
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
        A :class:`~vassi.postural_features.expressions.static.StaticVector` with the
        values of the cached expression.

    Raises:
        ValueError: If ``name`` is the empty string.
        ValueError: If ``cardinality`` is below ``1`` or a
            :class:`~vassi.postural_features.Layout` without entries.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions.static import cached_static_vector
        >>> layout = layout_three_keypoints()
        >>> edges_back = cached_static_vector("edges_cache", layout)
        >>> edges_back.cardinality
        3
        >>> edges_back.select(["right_ear"]).names()
        ['edges_cache.2']
    """
    ...

def cached_static_point(name: str, cardinality: int | Layout) -> StaticPoint:
    """Create a reference to a cached static point expression by name.

    The returned :class:`~vassi.postural_features.expressions.static.StaticPoint`
    stands for the expression that you stored under ``name`` with
    :meth:`~vassi.postural_features.expressions.StaticExpression.cache`. Both have to
    be part of the same :term:`kernel <Kernel>`, the compiled form of a feature
    expression.

    Use a reference where you cannot use the expression itself, for example
    because it is defined further down in the file or in another function. If
    the expression is in a variable, use the variable again. The compiler can
    then compute it once for all uses, as
    :meth:`~vassi.postural_features.expressions.Expression.compile` describes.

    With a :class:`~vassi.postural_features.Layout` as ``cardinality``,
    :meth:`~vassi.postural_features.expressions.static.StaticPoint.select` accepts
    the entry names. With an integer, it accepts positions only. In both cases,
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
        A :class:`~vassi.postural_features.expressions.static.StaticPoint` with the
        values of the cached expression.

    Raises:
        ValueError: If ``name`` is the empty string.
        ValueError: If ``cardinality`` is below ``1`` or a
            :class:`~vassi.postural_features.Layout` without entries.

    Example:
        >>> from vassi.doc_fixtures.postural_features import layout_three_keypoints
        >>> from vassi.postural_features.expressions.static import cached_static_point
        >>> layout = layout_three_keypoints()
        >>> ref_back = cached_static_point("ref_cache", layout)
        >>> ref_back.select(["nose", "right_ear"]).names()
        ['ref_cache.0', 'ref_cache.2']
    """
    ...
