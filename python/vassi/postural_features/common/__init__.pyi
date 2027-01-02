"""Functions for common postural features, such as distances, speeds and angles.

Each function except :func:`~vassi.postural_features.common.segment` returns an
expression for one kind of :term:`feature <Feature>`, a named value that is
computed for each :term:`timestamp <Timestamp>` (one time index of the series).
The functions combine the expressions of :mod:`~vassi.postural_features.expressions`.

Several functions compare points or directions at the same timestamp. These are
:func:`~vassi.postural_features.common.distance`,
:func:`~vassi.postural_features.common.segment_distance`,
:func:`~vassi.postural_features.common.angle`,
:func:`~vassi.postural_features.common.alignment`,
:func:`~vassi.postural_features.common.target_angles` and
:func:`~vassi.postural_features.common.clamped_projection`. Others compare two
timestamps and describe a movement. These are
:func:`~vassi.postural_features.common.velocity`,
:func:`~vassi.postural_features.common.speed`,
:func:`~vassi.postural_features.common.angular_change`,
:func:`~vassi.postural_features.common.angular_velocity`,
:func:`~vassi.postural_features.common.angular_speed` and
:func:`~vassi.postural_features.common.projected_velocity`.
:func:`~vassi.postural_features.common.gradient` computes the change over time of any
other temporal expression.

:func:`~vassi.postural_features.common.segment` joins two sets of points into
directed segments. The functions that need a direction accept a segment in
place of a vector, except :func:`~vassi.postural_features.common.clamped_projection`.

Start with :func:`~vassi.postural_features.common.distance`, which explains how two
sets of points are paired. Continue with
:func:`~vassi.postural_features.common.segment` for the body axis that most features
with a direction need, and with :func:`~vassi.postural_features.common.speed` for the
windows and the timestamps at the ends of the series.
"""

from collections.abc import Sequence
from typing import Generic, Literal, TypeVar, overload, override

from ..expressions.static import (
    StaticPoint,
    StaticScalar,
    StaticVector,
)
from ..expressions.temporal import (
    Point,
    Scalar,
    ShiftedPoint,
    ShiftedScalar,
    ShiftedVector,
    Vector,
)

# =============================================================================
# Segment class hierarchy
# =============================================================================

_TF = TypeVar("_TF", bound=Point | StaticPoint, covariant=True)
_TT = TypeVar("_TT", bound=Point | StaticPoint, covariant=True)
_SF = TypeVar("_SF", bound=Point | StaticPoint | ShiftedPoint, covariant=True)
_ST = TypeVar("_ST", bound=Point | StaticPoint | ShiftedPoint, covariant=True)

class BaseSegment:
    """Directed line segments from one set of points to another.

    This is the base class of :class:`~vassi.postural_features.common.Segment`,
    :class:`~vassi.postural_features.common.ShiftedSegment` and
    :class:`~vassi.postural_features.common.StaticSegment`.
    :func:`~vassi.postural_features.common.segment` selects one of them according to
    the types of the two endpoints.

    :attr:`~vassi.postural_features.common.BaseSegment.origin` and
    :attr:`~vassi.postural_features.common.BaseSegment.target` return the endpoints,
    and :attr:`~vassi.postural_features.common.BaseSegment.cardinality` the number of
    segments. The direction of a segment is the unit vector from its origin to
    its target.
    """
    @property
    def origin(self) -> Point | StaticPoint | ShiftedPoint:
        """Points at which the segments start, as passed to
        :func:`~vassi.postural_features.common.segment`.
        """
        ...
    @property
    def target(self) -> Point | StaticPoint | ShiftedPoint:
        """Points at which the segments end, as passed to
        :func:`~vassi.postural_features.common.segment`.
        """
        ...
    @property
    def cardinality(self) -> int:
        """Number of segments, the :term:`cardinality <Cardinality>` (number of
        output features) of their direction and magnitude.
        """
        ...

class StaticSegment(BaseSegment):
    """Directed segments between static points.

    Returned by :func:`~vassi.postural_features.common.segment` if both endpoints are
    static expressions. The direction and the length are the same at every
    timestamp.
    """
    def direction(self) -> StaticVector:
        """The :class:`~vassi.postural_features.common.StaticSegment` counterpart of
        :meth:`~vassi.postural_features.common.Segment.direction`, returning a
        :class:`~vassi.postural_features.expressions.static.StaticVector`.
        """
        ...
    @property
    @override
    def origin(self) -> StaticPoint: ...
    @property
    @override
    def target(self) -> StaticPoint: ...
    def magnitude(self) -> StaticScalar:
        """The :class:`~vassi.postural_features.common.StaticSegment` counterpart of
        :meth:`~vassi.postural_features.common.Segment.magnitude`, returning a
        :class:`~vassi.postural_features.expressions.static.StaticScalar`.
        """
        ...

class Segment(BaseSegment, Generic[_TF, _TT]):
    """Directed segments with at least one endpoint that changes over time.

    Returned by :func:`~vassi.postural_features.common.segment` if at least one
    endpoint is temporal and neither is shifted. A static endpoint stays in
    place while the other one moves.
    """
    def direction(self) -> Vector:
        """Compute the unit vectors that point from origin to target.

        The vectors have a length of ``1``.
        :meth:`~vassi.postural_features.common.Segment.magnitude` gives the length of
        the segments. Multiplied by this length, the direction gives the
        displacement, which
        :meth:`~vassi.postural_features.expressions.temporal.Point.to` computes from
        the two endpoints. Each feature name has the form
        ``direction(<origin_name, target_name>)``.

        Both components are ``NaN`` where the two endpoints coincide.
        :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite`
        replaces such values with a finite number.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Vector`
            expression with one direction per segment.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.common import segment
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> pose = Point("pose", 2)
            >>> body_axis = segment(pose.select([0]), pose.select([1]), cross=False)
            >>> data = np.array([[[0.0, 0.0], [3.0, 4.0]]])
            >>> kernel = body_axis.direction().compile()
            >>> kernel.compute(InputData().add("pose", data))[0].tolist()
            [[0.6, 0.8]]
        """
        ...
    @property
    @override
    def origin(self) -> _TF: ...
    @property
    @override
    def target(self) -> _TT: ...
    def magnitude(self) -> Scalar:
        """Compute the length of the segments, the distance from origin to target.

        Returns:
            A :class:`~vassi.postural_features.expressions.temporal.Scalar`
            expression with one length per segment, in the unit of the
            coordinates.

        Example:
            >>> import numpy as np
            >>> from vassi.postural_features import InputData
            >>> from vassi.postural_features.common import segment
            >>> from vassi.postural_features.expressions.temporal import Point
            >>> pose = Point("pose", 2)
            >>> body_axis = segment(pose.select([0]), pose.select([1]), cross=False)
            >>> data = np.array([[[0.0, 0.0], [3.0, 4.0]]])
            >>> kernel = body_axis.magnitude().compile()
            >>> kernel.compute(InputData().add("pose", data))[0].tolist()
            [[5.0]]
        """
        ...

class ShiftedSegment(BaseSegment, Generic[_SF, _ST]):
    """Directed segments with at least one endpoint that is read at another timestamp.

    Returned by :func:`~vassi.postural_features.common.segment` if at least one
    endpoint is a shifted expression. For the direction at timestamp ``t``,
    each endpoint is read at its offset from ``t``. The result is ``NaN`` at
    timestamps where an offset points outside the series. Call
    :meth:`~vassi.postural_features.expressions.ShiftedExpression.finalize_shift` on
    the direction or the magnitude to fill them.
    """
    def direction(self) -> ShiftedVector:
        """The :class:`~vassi.postural_features.common.ShiftedSegment` counterpart of
        :meth:`~vassi.postural_features.common.Segment.direction`, returning a
        :class:`~vassi.postural_features.expressions.temporal.ShiftedVector`.
        """
        ...
    @property
    @override
    def origin(self) -> _SF: ...
    @property
    @override
    def target(self) -> _ST: ...
    def magnitude(self) -> ShiftedScalar:
        """The :class:`~vassi.postural_features.common.ShiftedSegment` counterpart of
        :meth:`~vassi.postural_features.common.Segment.magnitude`, returning a
        :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`.
        """
        ...

# --- segment ---
@overload
def segment(  # pyright: ignore[reportOverlappingOverload]
    from_: StaticPoint,
    to: StaticPoint,
    *,
    cross: bool = False,
) -> StaticSegment: ...
@overload
def segment(
    from_: _TF,
    to: _TT,
    *,
    cross: bool = False,
) -> Segment[_TF, _TT]: ...
@overload
def segment(
    from_: _SF,
    to: _ST,
    *,
    cross: bool = False,
) -> ShiftedSegment[_SF, _ST]:
    """Build directed line segments from one set of points to another.

    The type of the result depends on the points. Two static points, which are
    the same at every timestamp, give a
    :class:`~vassi.postural_features.common.StaticSegment`. The result is a
    :class:`~vassi.postural_features.common.ShiftedSegment` if at least one point is
    shifted (read at an offset in time). Every other combination gives a
    :class:`~vassi.postural_features.common.Segment`.

    Args:
        from_: Points at which the segments start.
        to: Points at which the segments end.
        cross: When ``True``, pair every point in ``from_`` with every point in
            ``to``. When ``False``, pair them one to one, in order. Both then
            need the same :term:`cardinality <Cardinality>` (the number of
            output features), except that a single point on one side is paired
            with every point on the other.

    Returns:
        The segments, one per pair of points. With ``cross=True``, all pairs of
        the first point in ``from_`` come first.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.

    Example:
        >>> from vassi.postural_features.common import segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]),
        ...     pose.select(["neck"]),
        ...     cross=False,
        ... )
        >>> body_axis.cardinality
        1
    """
    ...

# --- distance ---
# Overloads ordered narrow-to-broad: Static -> Temporal -> Shifted.
@overload
def distance(  # pyright: ignore[reportOverlappingOverload]
    from_: StaticPoint,
    to: StaticPoint,
    *,
    cross: bool,
) -> StaticScalar: ...
@overload
def distance(
    from_: Point | StaticPoint,
    to: Point | StaticPoint,
    *,
    cross: bool,
) -> Scalar: ...
@overload
def distance(
    from_: Point | ShiftedPoint | StaticPoint,
    to: Point | ShiftedPoint | StaticPoint,
    *,
    cross: bool,
) -> ShiftedScalar:
    """Compute the Euclidean distance between points.

    Each output :term:`feature <Feature>`, a named scalar value, is the length
    of the straight line from a point in ``from_`` to a point in ``to``. Its
    name has the form ``"distance(<pose.0, pose.2>)"``.

    The type of the result depends on the inputs. Two static inputs give a
    :class:`~vassi.postural_features.expressions.static.StaticScalar`, at least one
    shifted input gives a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`, and every
    other combination gives a
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Args:
        from_: Points to measure from.
        to: Points to measure to.
        cross: When ``True``, pair every point in ``from_`` with every point in
            ``to``. When ``False``, pair them one to one, in order. Both then
            need the same :term:`cardinality <Cardinality>` (the number of
            output features), except that a single point on one side is paired
            with every point on the other. This argument is required.

    Returns:
        A scalar expression with one distance per pair, in the unit of the
        coordinates. With ``cross=True``, all pairs of the first point in
        ``from_`` come first.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.

    Example:
        >>> from vassi.postural_features.common import distance
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> ear_to_nose = distance(
        ...     pose.select(["left_ear", "right_ear"]),
        ...     pose.select(["nose", "nose"]),
        ...     cross=False,
        ... )
        >>> ear_to_nose.cardinality
        2
    """
    ...

# --- velocity ---
def velocity(
    point: Point,
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> Vector:
    """Compute the velocity of points as a vector.

    The velocity is computed over each :term:`window <Window>` ``w``, an odd
    number of :term:`timestamps <Timestamp>` (time indices of the series)
    centered on the current one. It is the displacement between the two
    positions at the ends of the window, :math:`(|w| - 1) / 2` timestamps before
    and after the center, divided by the time between them, :math:`|w| - 1`
    timesteps.

    The sign of ``w`` sets the direction of the displacement. A negative ``w``
    gives the displacement from the earlier position to the later one, and the
    velocity points in the direction of the movement. A positive ``w`` gives
    the negation. The name of the :term:`feature <Feature>`, a named vector
    value, shows the time span with this sign: ``"velocity(pose.0.dt(2))"`` for
    ``w = -3`` and ``"velocity(pose.0.dt(-2))"`` for ``w = 3``.

    Args:
        point: Points that change over time.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two positions. The sign sets
            their order, and ``-15`` and ``15`` give results of opposite sign.
        fill: Value for the timestamps near the start and the end of the series
            where the window does not fit. ``"edge"`` copies the value of the
            nearest timestamp with a complete window, or gives ``NaN`` if no
            window fits into the series. A number is written to both components
            at these timestamps. It is not used to compute other timestamps.
        cross: When ``True``, pair every point with every window. When
            ``False``, pair points and windows one to one, in order. The
            :term:`cardinality <Cardinality>` of ``point`` (the number of its
            features) and the number of windows must then be equal, except that
            a single point is paired with every window and a single window with
            every point. This argument is required.

    Returns:
        A vector expression with one velocity per pair, in coordinate units per
        timestamp. Multiply by the number of timestamps per second for a rate
        per second. With ``cross=True``, all windows of the first point come
        first.

    Raises:
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of points and windows
            differ, unless one of them is ``1``.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If ``point`` is static or shifted.

    Example:
        >>> from vassi.postural_features.common import velocity
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> vel = velocity(
        ...     pose.select(["nose", "neck", "tail_base"]),
        ...     windows=[-5, -15, -31],
        ...     fill="edge",
        ...     cross=True,
        ... )
        >>> vel.cardinality
        9
    """
    ...

# --- speed ---
def speed(
    point: Point,
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> Scalar:
    """Compute how fast points move, without the direction of the movement.

    The speed is the length of the :func:`~vassi.postural_features.common.velocity`
    vector. It is computed over each :term:`window <Window>` ``w``, an odd
    number of :term:`timestamps <Timestamp>` (time indices of the series)
    centered on the current one. It is the straight-line distance between the
    two positions at the ends of the window, :math:`(|w| - 1) / 2` timestamps
    before and after the center, divided by the time between them,
    :math:`|w| - 1` timesteps.

    The speed is the same for ``w`` and ``-w``. The sign appears only in the
    name of the :term:`feature <Feature>`, a named scalar value:
    ``"speed(pose.0.dt(2))"`` for ``w = -3`` and ``"speed(pose.0.dt(-2))"`` for
    ``w = 3``.

    Args:
        point: Points that change over time.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two positions. The sign
            changes only the name of the feature.
        fill: Value for the timestamps near the start and the end of the series
            where the window does not fit. ``"edge"`` copies the value of the
            nearest timestamp with a complete window, or gives ``NaN`` if no
            window fits into the series. A number is written to these
            timestamps. It is not used to compute other timestamps.
        cross: When ``True``, pair every point with every window. When
            ``False``, pair points and windows one to one, in order. The
            :term:`cardinality <Cardinality>` of ``point`` (the number of its
            features) and the number of windows must then be equal, except that
            a single point is paired with every window and a single window with
            every point. This argument is required.

    Returns:
        A scalar expression with one speed per pair, in coordinate units per
        timestamp. Multiply by the number of timestamps per second for a rate
        per second. With ``cross=True``, all windows of the first point come
        first.

    Raises:
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of points and windows
            differ, unless one of them is ``1``.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If ``point`` is static or shifted.

    Example:
        >>> from vassi.postural_features.common import speed
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> spd = speed(
        ...     pose.select(["nose", "neck", "tail_base"]),
        ...     windows=[-5, -15, -31],
        ...     fill="edge",
        ...     cross=True,
        ... )
        >>> spd.cardinality
        9
    """
    ...

# --- alignment ---
@overload
def alignment(  # pyright: ignore[reportOverlappingOverload]
    left: StaticVector | StaticSegment,
    right: StaticVector | StaticSegment,
    *,
    cross: bool,
) -> StaticScalar: ...
@overload
def alignment(
    left: Vector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | StaticSegment,
    right: Vector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | StaticSegment,
    *,
    cross: bool,
) -> Scalar: ...
@overload
def alignment(
    left: Vector
    | ShiftedVector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    right: Vector
    | ShiftedVector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    *,
    cross: bool,
) -> ShiftedScalar:
    """Compute how well two directions agree, as the cosine of the angle between them.

    The result is ``1`` if the directions are the same, ``0`` if they are
    perpendicular and ``-1`` if they are opposite. It is also called cosine
    similarity. For a segment, the direction from its origin to its target is
    used.

    The result is ``NaN`` where one of the directions has zero length.
    :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite` replaces
    such values with a finite number.

    The type of the result depends on the inputs. Two static inputs give a
    :class:`~vassi.postural_features.expressions.static.StaticScalar`, at least one
    shifted input gives a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`, and every
    other combination gives a
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Args:
        left: First direction, a vector or a segment.
        right: Second direction, a vector or a segment.
        cross: When ``True``, pair every direction in ``left`` with every
            direction in ``right``. When ``False``, pair them one to one, in
            order. Both then need the same :term:`cardinality <Cardinality>`
            (the number of output features), except that a single direction on
            one side is paired with every direction on the other. This argument
            is required.

    Returns:
        A scalar expression with one alignment :term:`feature <Feature>`, a
        named scalar value, per pair. The values are in :math:`[-1, 1]` up to
        rounding. With ``cross=True``, all pairs of the first direction in
        ``left`` come first.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.

    Example:
        >>> from vassi.postural_features.common import alignment, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> head_axis = segment(
        ...     pose.select(["neck"]), pose.select(["nose"]), cross=False,
        ... )
        >>> alignment(body_axis, head_axis, cross=False).cardinality
        1
    """
    ...

# --- angle ---
@overload
def angle(  # pyright: ignore[reportOverlappingOverload]
    left: StaticVector | StaticSegment,
    right: StaticVector | StaticSegment,
    *,
    cross: bool,
) -> StaticScalar: ...
@overload
def angle(
    left: Vector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | StaticSegment,
    right: Vector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | StaticSegment,
    *,
    cross: bool,
) -> Scalar: ...
@overload
def angle(
    left: Vector
    | ShiftedVector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    right: Vector
    | ShiftedVector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    *,
    cross: bool,
) -> ShiftedScalar:
    """Compute the signed angle from one direction to another, in radians.

    The angle is the turn from ``left`` to ``right`` and lies in
    :math:`[-\\pi, \\pi]`. It is positive for a counter-clockwise turn with the y
    axis pointing up. In image coordinates the y axis points down, and a
    positive angle appears as a clockwise turn. For a segment, the direction
    from its origin to its target is used. The name of each
    :term:`feature <Feature>`, a named scalar value, has the form
    ``"angle(...)"``.

    The angle is ``0.0`` where one of the vectors or segments has zero length.
    A unit vector from :meth:`~vassi.postural_features.common.Segment.direction` is
    ``NaN`` where its segment has zero length, and every angle computed from it
    is ``NaN`` too.

    The type of the result depends on the inputs. Two static inputs give a
    :class:`~vassi.postural_features.expressions.static.StaticScalar`, at least one
    shifted input gives a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`, and every
    other combination gives a
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Args:
        left: First direction, a vector or a segment.
        right: Second direction, a vector or a segment.
        cross: When ``True``, pair every direction in ``left`` with every
            direction in ``right``. When ``False``, pair them one to one, in
            order. Both then need the same :term:`cardinality <Cardinality>`
            (the number of output features), except that a single direction on
            one side is paired with every direction on the other. This argument
            is required.

    Returns:
        A scalar expression with one angle per pair. With ``cross=True``, all
        pairs of the first direction in ``left`` come first.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.

    Example:
        >>> from vassi.postural_features.common import angle, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> head_axis = segment(
        ...     pose.select(["neck"]), pose.select(["nose"]), cross=False,
        ... )
        >>> angle(body_axis, head_axis, cross=False).cardinality
        1
    """
    ...

# --- clamped_projection ---
@overload
def clamped_projection(  # pyright: ignore[reportOverlappingOverload]
    target: StaticVector,
    onto: StaticVector,
    *,
    cross: bool,
) -> StaticScalar: ...
@overload
def clamped_projection(
    target: Vector | StaticVector,
    onto: Vector | StaticVector,
    *,
    cross: bool,
) -> Scalar: ...
@overload
def clamped_projection(
    target: Vector | ShiftedVector | StaticVector,
    onto: Vector | ShiftedVector | StaticVector,
    *,
    cross: bool,
) -> ShiftedScalar:
    """Compute how far one vector extends along another, as a fraction from 0 to 1.

    The value for each pair is the projection coefficient
    :math:`(target \\cdot onto) / (onto \\cdot onto)`, the signed length of
    ``target`` along ``onto`` divided by the length of ``onto``. Values below
    ``0`` become ``0`` and values above ``1`` become ``1``. For example,
    ``onto`` can run from the origin of a segment to its target, and ``target``
    from the same origin to a point.
    :meth:`~vassi.postural_features.expressions.temporal.Point.to` computes both
    vectors. The result is then the position on the segment that is nearest to
    the point, ``0`` at the origin and ``1`` at the target.

    The result is ``NaN`` where ``onto`` has zero length, as in
    :meth:`~vassi.postural_features.expressions.temporal.Vector.project_scalar`.
    :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite` replaces
    such values with a finite number.

    The type of the result depends on the inputs. Two static inputs give a
    :class:`~vassi.postural_features.expressions.static.StaticScalar`, at least one
    shifted input gives a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`, and every
    other combination gives a
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Args:
        target: Vectors to project.
        onto: Vectors to project onto.
        cross: When ``True``, pair every vector in ``target`` with every vector
            in ``onto``. When ``False``, pair them one to one, in order. Both
            then need the same :term:`cardinality <Cardinality>` (the number of
            output features), except that a single vector on one side is paired
            with every vector on the other. This argument is required.

    Returns:
        A scalar expression with one clamped projection coefficient per pair.
        With ``cross=True``, all pairs of the first vector in ``target`` come
        first.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.
        TypeError: If ``target`` or ``onto`` is not a vector, for example if it
            is a segment.

    Example:
        >>> from vassi.postural_features.common import clamped_projection
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = pose.select(["tail_base"]).to(pose.select(["neck"]), cross=False)
        >>> nose_offset = pose.select(["tail_base"]).to(pose.select(["nose"]), cross=False)
        >>> clamped_projection(nose_offset, body_axis, cross=False).cardinality
        1
    """
    ...

# --- segment_distance ---
@overload
def segment_distance(  # pyright: ignore[reportOverlappingOverload]
    point: StaticPoint,
    segment: StaticSegment,
    *,
    cross: bool,
) -> StaticScalar: ...
@overload
def segment_distance(
    point: Point | StaticPoint,
    segment: Segment[Point | StaticPoint, Point | StaticPoint] | StaticSegment,
    *,
    cross: bool,
) -> Scalar: ...
@overload
def segment_distance(
    point: Point | ShiftedPoint | StaticPoint,
    segment: Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    *,
    cross: bool,
) -> ShiftedScalar:
    """Compute the distance from points to the nearest position on segments.

    Each point is projected onto the line through its segment. A projection
    beyond one end of the segment is moved to this end, as in
    :func:`~vassi.postural_features.common.clamped_projection`. The result is the
    Euclidean distance from the point to this position. If the two endpoints of
    a segment coincide, it is the distance to this one point.

    With ``cross=True``, all points of the first segment come first, and then
    all points of the second one. The name of a feature lists the origin of the
    segment, the point and the target of the segment:
    ``"segment_distance(pose.0, pose.2, pose.1)"``.

    The type of the result depends on the inputs. Two static inputs give a
    :class:`~vassi.postural_features.expressions.static.StaticScalar`, at least one
    shifted input gives a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`, and every
    other combination gives a
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Args:
        point: Points to measure from.
        segment: Segments to measure to, from
            :func:`~vassi.postural_features.common.segment`.
        cross: When ``True``, pair every point with every segment. When
            ``False``, pair them one to one, in order. Both then need the same
            :term:`cardinality <Cardinality>` (the number of output features),
            except that a single point is paired with every segment and a
            single segment with every point. This argument is required.

    Returns:
        A scalar expression with one distance per pair, in the unit of the
        coordinates.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.

    Example:
        >>> from vassi.postural_features.common import segment, segment_distance
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> segment_distance(
        ...     pose.select(["left_hip"]), body_axis, cross=False,
        ... ).cardinality
        1
    """
    ...

# --- angular_change ---
def angular_change(
    direction: Vector | Segment[Point | StaticPoint, Point | StaticPoint],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> Scalar:
    """Compute the signed angle by which a direction turns within a window.

    The angle is computed over each :term:`window <Window>` ``w``, an odd
    number of :term:`timestamps <Timestamp>` (time indices of the series)
    centered on the current one. It is the turn between the two directions at
    the ends of the window, :math:`(|w| - 1) / 2` timestamps before and after
    the center. A negative ``w`` measures from the earlier direction to the
    later one, and a counter-clockwise turn is positive, with the y axis
    pointing up as in :func:`~vassi.postural_features.common.angle`. A positive
    ``w`` gives the negation.

    The angle lies in :math:`[-\\pi, \\pi]`. A turn of more than half a circle
    within one window is measured the short way round. The angle is not divided
    by the time between the two directions. Use
    :func:`~vassi.postural_features.common.angular_velocity` for the rate per
    timestamp, or :func:`~vassi.postural_features.common.angular_speed` for this
    rate without a sign.

    The result is ``0.0`` where the vector or segment has zero length at one end
    of the window. A unit vector from
    :meth:`~vassi.postural_features.common.Segment.direction` is ``NaN`` where its
    segment has zero length, and every angle computed from it is ``NaN`` too.

    Args:
        direction: Vector or segment that changes over time. For a segment, the
            direction from its origin to its target is used.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two directions. The sign sets
            their order, and ``-15`` and ``15`` give results of opposite sign.
        fill: Value for the timestamps near the start and the end of the series
            where the window does not fit. ``"edge"`` copies the value of the
            nearest timestamp with a complete window, or gives ``NaN`` if no
            window fits into the series. A number is written to these
            timestamps. It is not used to compute other timestamps.
        cross: When ``True``, pair every direction with every window. When
            ``False``, pair directions and windows one to one, in order. The
            :term:`cardinality <Cardinality>` of ``direction`` (the number of
            its features) and the number of windows must then be equal, except
            that a single direction is paired with every window and a single
            window with every direction. This argument is required.

    Returns:
        A scalar expression with one :term:`feature <Feature>`, a named scalar
        value, per pair, in radians. With ``cross=True``, all windows of the
        first direction come first.

    Raises:
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of directions and
            windows differ, unless one of them is ``1``.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If ``direction`` is static or shifted.

    Example:
        >>> from vassi.postural_features.common import angular_change, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> angular_change(
        ...     body_axis, windows=[-5, -15, -31], fill="edge", cross=True,
        ... ).cardinality
        3
    """
    ...

# --- angular_velocity ---
def angular_velocity(
    direction: Vector | Segment[Point | StaticPoint, Point | StaticPoint],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> Scalar:
    """Compute how fast a direction turns, with a sign for the side of the turn.

    The result is the :func:`~vassi.postural_features.common.angular_change` over
    each :term:`window <Window>` ``w``, an odd number of
    :term:`timestamps <Timestamp>` (time indices of the series) centered on the
    current one. This angle is divided by the time between the two directions at
    the ends of the window, :math:`|w| - 1` timesteps. With a negative ``w``, a
    counter-clockwise turn is positive, with the y axis pointing up as in
    :func:`~vassi.postural_features.common.angle`. A positive ``w`` gives the
    negation. A turn of more than half a circle within one window is measured
    the short way round. Use
    :func:`~vassi.postural_features.common.angular_speed` for the rate without a
    sign.

    The result is ``0.0`` where the vector or segment has zero length at one end
    of the window. A unit vector from
    :meth:`~vassi.postural_features.common.Segment.direction` is ``NaN`` where its
    segment has zero length, and every angle computed from it is ``NaN`` too.

    Args:
        direction: Vector or segment that changes over time. For a segment, the
            direction from its origin to its target is used.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two directions. The sign sets
            their order, and ``-15`` and ``15`` give results of opposite sign.
        fill: Value for the timestamps near the start and the end of the series
            where the window does not fit. ``"edge"`` copies the value of the
            nearest timestamp with a complete window, or gives ``NaN`` if no
            window fits into the series. A number is written to these
            timestamps. It is not used to compute other timestamps.
        cross: When ``True``, pair every direction with every window. When
            ``False``, pair directions and windows one to one, in order. The
            :term:`cardinality <Cardinality>` of ``direction`` (the number of
            its features) and the number of windows must then be equal, except
            that a single direction is paired with every window and a single
            window with every direction. This argument is required.

    Returns:
        A scalar expression with one :term:`feature <Feature>`, a named scalar
        value, per pair, in radians per timestamp. Multiply by the number of
        timestamps per second for a rate per second. With ``cross=True``, all
        windows of the first direction come first.

    Raises:
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of directions and
            windows differ, unless one of them is ``1``.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If ``direction`` is static or shifted.

    Example:
        >>> from vassi.postural_features.common import angular_velocity, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> angular_velocity(
        ...     body_axis, windows=[-5, -15, -31], fill="edge", cross=True,
        ... ).cardinality
        3
    """
    ...

# --- angular_speed ---
def angular_speed(
    direction: Vector | Segment[Point | StaticPoint, Point | StaticPoint],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> Scalar:
    """Compute how fast a direction turns, without a sign for the side of the turn.

    The result is the magnitude of the
    :func:`~vassi.postural_features.common.angular_velocity`. It is computed over
    each :term:`window <Window>` ``w``, an odd number of
    :term:`timestamps <Timestamp>` (time indices of the series) centered on the
    current one. The angle between the two directions at the ends of the window,
    :math:`(|w| - 1) / 2` timestamps before and after the center, is divided by
    the time between them, :math:`|w| - 1` timesteps. A turn of more than half a
    circle within one window is measured the short way round.

    The angular speed is the same for ``w`` and ``-w``. The sign appears only
    in the name of the :term:`feature <Feature>`, a named scalar value:
    ``"angular_speed(<pose.0.dt(2), pose.1.dt(2)>)"`` for ``w = -3`` and
    ``"angular_speed(<pose.0.dt(-2), pose.1.dt(-2)>)"`` for ``w = 3``.

    The result is ``0.0`` where the vector or segment has zero length at one end
    of the window. A unit vector from
    :meth:`~vassi.postural_features.common.Segment.direction` is ``NaN`` where its
    segment has zero length, and every angle computed from it is ``NaN`` too.

    Args:
        direction: Vector or segment that changes over time. For a segment, the
            direction from its origin to its target is used.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two directions. The sign
            changes only the name of the feature.
        fill: Value for the timestamps near the start and the end of the series
            where the window does not fit. ``"edge"`` copies the value of the
            nearest timestamp with a complete window, or gives ``NaN`` if no
            window fits into the series. A number is written to these
            timestamps. It is not used to compute other timestamps.
        cross: When ``True``, pair every direction with every window. When
            ``False``, pair directions and windows one to one, in order. The
            :term:`cardinality <Cardinality>` of ``direction`` (the number of
            its features) and the number of windows must then be equal, except
            that a single direction is paired with every window and a single
            window with every direction. This argument is required.

    Returns:
        A scalar expression with one angular speed per pair, in radians per
        timestamp. Multiply by the number of timestamps per second for a rate
        per second. With ``cross=True``, all windows of the first direction
        come first.

    Raises:
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of directions and
            windows differ, unless one of them is ``1``.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If ``direction`` is static or shifted.

    Example:
        >>> from vassi.postural_features.common import angular_speed, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> angular_speed(
        ...     body_axis, windows=[-5, -15, -31], fill="edge", cross=True,
        ... ).cardinality
        3
    """
    ...

# --- projected_velocity ---
@overload
def projected_velocity(  # pyright: ignore[reportOverlappingOverload]
    point: Point,
    direction: Vector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | StaticSegment,
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> Vector: ...
@overload
def projected_velocity(
    point: Point,
    direction: Vector
    | ShiftedVector
    | StaticVector
    | Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    cross: bool,
) -> ShiftedVector:
    """Compute the velocity of points along and across a reference direction.

    The result is a vector. Its ``x`` is the velocity along the direction
    (forward or backward), and its ``y`` is the velocity perpendicular to it
    (sideways). The :func:`~vassi.postural_features.common.velocity` is computed
    first, over each :term:`window <Window>` ``w``, an odd number of
    :term:`timestamps <Timestamp>` (time indices of the series) centered on the
    current one. It is then projected onto the direction at this timestamp.

    With a negative ``w``, ``x`` is positive for a movement along the
    direction, and ``y`` is positive for a movement to its left
    (counter-clockwise), with the y axis pointing up as in
    :func:`~vassi.postural_features.common.angle`. A positive ``w`` gives the
    negation of both.

    The result is a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedVector` if
    ``direction`` is shifted, and a
    :class:`~vassi.postural_features.expressions.temporal.Vector` otherwise.

    Both components are ``NaN`` where ``direction`` has zero length, as in
    :meth:`~vassi.postural_features.expressions.temporal.Vector.project_components`.
    :meth:`~vassi.postural_features.expressions.Expression.fill_non_finite` replaces
    such values with a finite number.

    Args:
        point: Points that change over time.
        direction: Reference direction, a vector or a segment. For a segment,
            the direction from its origin to its target is used.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two positions. The sign sets
            their order, and ``-15`` and ``15`` give results of opposite sign.
        fill: Velocity for the timestamps near the start and the end of the
            series where the window does not fit. ``"edge"`` copies the
            velocity of the nearest timestamp with a complete window, or gives
            ``NaN`` if no window fits into the series. A number is used for
            both components of the velocity. The filled velocity is then
            projected onto the direction at the filled timestamp. ``0.0`` and
            ``NaN`` stay as they are, and any other number is projected like a
            velocity.
        cross: When ``True``, pair every point with every window and every
            direction. The number of output features is the
            :term:`cardinality <Cardinality>` of ``point`` (the number of its
            features) times ``len(windows)`` times the cardinality of
            ``direction``. In the output, the direction changes fastest and the
            point slowest. When ``False``, pair points, windows and directions
            one to one, in order. Their numbers must then be equal, except that
            a single point, window or direction is used for every output
            feature. This argument is required.

    Returns:
        A vector expression with one :term:`feature <Feature>`, a named vector
        value, per combination of point, window and direction, in coordinate
        units per timestamp. Multiply by the number of timestamps per second
        for a rate per second.

    Raises:
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of points, windows and
            directions differ. A number of ``1`` fits every other number.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If ``point`` is static or shifted.

    Example:
        >>> from vassi.postural_features.common import projected_velocity, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> projected_velocity(
        ...     pose.select(["nose", "neck", "tail_base"]),
        ...     body_axis, windows=[-5, -15], fill="edge", cross=True,
        ... ).cardinality
        6
    """
    ...

# --- target_angles ---
@overload
def target_angles(  # pyright: ignore[reportOverlappingOverload]
    segment: StaticSegment,
    target: StaticPoint,
    *,
    cross: bool,
) -> StaticScalar: ...
@overload
def target_angles(
    segment: Segment[Point | StaticPoint, Point | StaticPoint] | StaticSegment,
    target: Point | StaticPoint,
    *,
    cross: bool,
) -> Scalar: ...
@overload
def target_angles(
    segment: Segment[Point | StaticPoint, Point | StaticPoint]
    | ShiftedSegment[
        Point | StaticPoint | ShiftedPoint, Point | StaticPoint | ShiftedPoint
    ]
    | StaticSegment,
    target: Point | ShiftedPoint | StaticPoint,
    *,
    cross: bool,
) -> ShiftedScalar:
    """Compute the signed angle from the direction of a segment to a target point.

    The angle is measured at the end of the segment, its
    :attr:`~vassi.postural_features.common.BaseSegment.target`. It is the turn from
    the direction of the segment to the direction from this end to the point,
    and ``0`` means that the point is straight ahead. As in
    :func:`~vassi.postural_features.common.angle`, it lies in :math:`[-\\pi, \\pi]` and
    is positive for a counter-clockwise turn with the y axis pointing up.

    The angle is also ``0.0`` where the segment has zero length or the point
    coincides with the end of the segment.

    The type of the result depends on the inputs. Two static inputs give a
    :class:`~vassi.postural_features.expressions.static.StaticScalar`, at least one
    shifted input gives a
    :class:`~vassi.postural_features.expressions.temporal.ShiftedScalar`, and every
    other combination gives a
    :class:`~vassi.postural_features.expressions.temporal.Scalar`.

    Args:
        segment: Segments that give the reference direction, from
            :func:`~vassi.postural_features.common.segment`.
        target: Points to which the angles are measured.
        cross: When ``True``, pair every segment with every target. When
            ``False``, pair them one to one, in order. Both then need the same
            :term:`cardinality <Cardinality>` (the number of output features),
            except that a single segment is paired with every target and a
            single target with every segment. This argument is required.

    Returns:
        A scalar expression with one :term:`feature <Feature>`, a named scalar
        value, per pair, in radians. With ``cross=True``, all targets of the
        first segment come first.

    Raises:
        ValueError: If ``cross=False`` and the two cardinalities differ, unless
            one of them is ``1``.

    Example:
        >>> from vassi.postural_features.common import segment, target_angles
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> target_angles(
        ...     body_axis, pose.select(["left_hip"]), cross=False,
        ... ).cardinality
        1
    """
    ...

# --- gradient ---
@overload
def gradient(
    expression: Point,
    metric: Literal["displacement"],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    mode: Literal["derivative", "change"] = "derivative",
    order: int = 1,
    cross: bool = False,
) -> Vector: ...
@overload
def gradient(
    expression: Vector | Segment[Point | StaticPoint, Point | StaticPoint],
    metric: Literal["angle"],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    mode: Literal["derivative", "change"] = "derivative",
    order: int = 1,
    cross: bool = False,
) -> Scalar: ...
@overload
def gradient(
    expression: Scalar,
    metric: Literal["diff"] | Literal["wrapped_diff"],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    mode: Literal["derivative", "change"] = "derivative",
    order: int = 1,
    cross: bool = False,
) -> Scalar: ...
@overload
def gradient(
    expression: Vector,
    metric: Literal["diff"],
    *,
    windows: Sequence[int],
    fill: Literal["edge"] | float,
    mode: Literal["derivative", "change"] = "derivative",
    order: int = 1,
    cross: bool = False,
) -> Vector:
    """Compute the change over time of a point, vector, segment or scalar.

    This is the general form of :func:`~vassi.postural_features.common.velocity`,
    :func:`~vassi.postural_features.common.angular_change` and
    :func:`~vassi.postural_features.common.angular_velocity`.
    :func:`~vassi.postural_features.common.speed` and
    :func:`~vassi.postural_features.common.angular_speed` are magnitudes of such
    gradients. Use this function for other quantities, for example for the
    change of a distance. The argument ``metric`` sets how the change is
    measured:

    - ``"displacement"`` takes a temporal
      :class:`~vassi.postural_features.expressions.temporal.Point` and returns the
      displacement as a
      :class:`~vassi.postural_features.expressions.temporal.Vector`.
    - ``"angle"`` takes a temporal
      :class:`~vassi.postural_features.expressions.temporal.Vector` or
      :class:`~vassi.postural_features.common.Segment` and returns a
      :class:`~vassi.postural_features.expressions.temporal.Scalar`, the signed
      angle in :math:`[-\\pi, \\pi]` between the two values. For a segment, the
      direction from its origin to its target is used.
    - ``"diff"`` takes a temporal
      :class:`~vassi.postural_features.expressions.temporal.Scalar` or
      :class:`~vassi.postural_features.expressions.temporal.Vector` and returns the
      difference as an expression of the same type.
    - ``"wrapped_diff"`` takes a temporal
      :class:`~vassi.postural_features.expressions.temporal.Scalar`, for example an
      angle in radians, and returns a
      :class:`~vassi.postural_features.expressions.temporal.Scalar`, the difference
      wrapped to :math:`[-\\pi, \\pi)`.

    The gradient is computed over each :term:`window <Window>` ``w``, an odd
    number of :term:`timestamps <Timestamp>` (time indices of the series)
    centered on the current one. It compares the two values at the ends of the
    window, :math:`(|w| - 1) / 2` timestamps before and after the center. A
    negative ``w`` subtracts the earlier value from the later one, and a
    quantity that grows over time has a positive gradient. A positive ``w``
    gives the negation.

    The name of a :term:`feature <Feature>`, the label of an output column,
    shows the order of the subtraction. With ``mode="derivative"``, it contains
    one time span with a sign, ``dt(2)`` for ``w = -3`` and ``dt(-2)`` for
    ``w = 3``. Each order adds one, as in ``dt(2).dt(2)`` for ``order=2``. With
    ``mode="change"``, the name lists the offsets of both values, ``t(+1)`` and
    ``t(-1)``. The offset of the subtracted value comes first for
    ``"displacement"`` and ``"angle"`` and last for ``"diff"`` and
    ``"wrapped_diff"``. If a feature is computed from several points, the name
    lists all offsets in both modes for ``"diff"``, for ``"wrapped_diff"`` and
    for every ``order`` above ``1``. By default,
    :meth:`~vassi.postural_features.expressions.Expression.names` shortens a list
    of more than four entries (``max_args``). After a reduction such as
    ``sum()``, the name does not show the time and is the same for every window.

    Args:
        expression: Temporal expression or segment of a type that fits
            ``metric``, see the list above.
        metric: One of ``"displacement"``, ``"angle"``, ``"diff"`` and
            ``"wrapped_diff"``.
        windows: Sizes of the centered windows, in timestamps. Each must be
            odd, with a magnitude of at least ``3`` (:math:`|w| \\geq 3`). The
            magnitude sets the time between the two values. The sign sets their
            order, and ``-15`` and ``15`` give results of opposite sign.
        fill: Value for the timestamps near the start and the end of the series
            where the window does not fit. ``"edge"`` copies the value of the
            nearest timestamp with a complete window, or gives ``NaN`` if no
            window fits into the series. A number is written to these
            timestamps, for a vector to both components. With an ``order``
            above ``1``, the next gradient is computed from the filled values.
        mode: ``"derivative"``, the default, divides the change by the time
            between the two values, :math:`|w| - 1` timesteps, and gives a rate
            per timestamp. ``"change"`` gives the change itself.
        order: How often the gradient is computed, at least ``1``. ``2`` gives
            the gradient of the first gradient, for example an acceleration,
            with the same ``windows``, ``mode`` and ``fill``. ``metric``
            applies to the first order, and later ones subtract plain values.
            With ``mode="change"``, an ``"angle"`` or a ``"wrapped_diff"`` of
            second order can therefore lie outside the range in the list above.
            With ``cross=True``, each order multiplies the number of features
            by ``len(windows)``.
        cross: When ``True``, pair every feature with every window. When
            ``False``, pair features and windows one to one, in order. The
            :term:`cardinality <Cardinality>` of ``expression`` (the number of
            its features) and the number of windows must then be equal, except
            that a single feature is paired with every window and a single
            window with every feature.

    Returns:
        An expression of the type in the list above. With ``cross=True``, all
        windows of the first feature come first.

    Raises:
        ValueError: If ``metric`` or ``mode`` is not one of the supported
            strings, or if ``order`` is below ``1``.
        ValueError: If ``windows`` is empty, or if a window is even or has a
            magnitude below ``3``.
        ValueError: If ``cross=False`` and the numbers of features and windows
            differ, unless one of them is ``1``.
        ValueError: If ``fill`` is a string other than ``"edge"``.
        TypeError: If the type of ``expression`` does not fit ``metric``.

    Example:
        >>> from vassi.postural_features.common import gradient, segment
        >>> from vassi.doc_fixtures.postural_features import point_six_keypoints
        >>> pose = point_six_keypoints()
        >>> body_axis = segment(
        ...     pose.select(["tail_base"]), pose.select(["neck"]), cross=False,
        ... )
        >>> gradient(
        ...     body_axis.direction(), "angle",
        ...     windows=[-5, -15, -31], fill="edge",
        ...     mode="derivative", order=1, cross=True,
        ... ).cardinality
        3
    """
    ...
