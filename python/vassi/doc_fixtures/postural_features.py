"""Small example expressions for the reference of :mod:`vassi.postural_features`.

:func:`~vassi.doc_fixtures.postural_features.layout_three_keypoints` builds a
:class:`~vassi.postural_features.Layout`, the names of the keypoints of an
animal. :func:`~vassi.doc_fixtures.postural_features.point_six_keypoints` builds
a :class:`~vassi.postural_features.expressions.temporal.Point`, the expression
for the positions of keypoints. Neither contains tracking data.

Both functions have an example with the code that builds the same object. Copy
this code to start from the same keypoints in a script of your own. Each call
returns a new object with the same content. The functions do not read files.
"""

from __future__ import annotations

from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point


def layout_three_keypoints() -> Layout:
    """Build a layout with the names of three keypoints.

    The :term:`keypoints <Keypoint>`, tracked points of the body, are
    ``"nose"``, ``"left_ear"`` and ``"right_ear"``, in this order. An expression
    for a source with three keypoints can take the layout and select the
    keypoints by name.

    Returns:
        A new :class:`~vassi.postural_features.Layout`. Its
        :attr:`~vassi.postural_features.Layout.cardinality` is 3.

    Example:
        >>> from vassi.postural_features import Layout
        >>> layout = Layout().entry("nose").entry("left_ear").entry("right_ear")
        >>> layout.cardinality
        3
        >>> layout.entry_names
        ['nose', 'left_ear', 'right_ear']
    """
    return Layout().entry("nose").entry("left_ear").entry("right_ear")


def point_six_keypoints() -> Point:
    """Build an expression for the positions of six keypoints of a mouse.

    The source is called ``"pose"``. Its :term:`keypoints <Keypoint>`, tracked
    points of the body, are ``"nose"``, ``"left_ear"``, ``"right_ear"``,
    ``"neck"``, ``"tail_base"`` and ``"left_hip"``, in this order. They are
    points on the head, the trunk and the hindquarters that are often tracked in
    rodents. For your own data, use the keypoints of your tracking.

    Returns:
        A new :class:`~vassi.postural_features.expressions.temporal.Point`. Its
        :attr:`~vassi.postural_features.expressions.temporal.Point.cardinality`
        is 6, one feature per keypoint. The names of the features start with the
        name of the source, for example ``"pose.nose"``.

    Example:
        >>> from vassi.postural_features import Layout
        >>> from vassi.postural_features.expressions.temporal import Point
        >>> layout = (
        ...     Layout()
        ...     .entry("nose")
        ...     .entry("left_ear")
        ...     .entry("right_ear")
        ...     .entry("neck")
        ...     .entry("tail_base")
        ...     .entry("left_hip")
        ... )
        >>> pose = Point("pose", layout)
        >>> pose.cardinality
        6
        >>> pose.names()
        ['pose.nose', 'pose.left_ear', 'pose.right_ear', 'pose.neck', 'pose.tail_base', 'pose.left_hip']
    """
    layout = (
        Layout()
        .entry("nose")
        .entry("left_ear")
        .entry("right_ear")
        .entry("neck")
        .entry("tail_base")
        .entry("left_hip")
    )
    return Point("pose", layout)
