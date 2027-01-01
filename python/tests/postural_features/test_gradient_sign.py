"""The sign convention of every centered-window derivation.

A derivation reads two samples half a window either side of the timestamp
being computed and takes `to - from`. The sign of the window decides which
sample is which: a negative window makes `to` the later one, so a quantity
that grows over time comes out positive, and a positive window swaps them and
negates the result. Every test here runs both signs and expects them to differ
by exactly that factor, apart from `speed` and `angular_speed`, which take a
magnitude and so expect the two signs to agree.

Every expectation is computed by hand from the closed-form trajectory below
rather than from another library expression, so the tests cannot agree with a
wrong convention by sharing it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vassi.postural_features import InputData, Layout
from vassi.postural_features.common import (
    Segment,
    angle,
    angular_change,
    angular_speed,
    angular_velocity,
    distance,
    gradient,
    segment,
    speed,
    velocity,
)
from vassi.postural_features.expressions import UnshiftedExpression
from vassi.postural_features.expressions.temporal import Point, Scalar, Vector

TIMESTAMPS = 7
HALF = 1  # (|w| - 1) / 2 for a window of 3
SPAN = 2 * HALF
INTERIOR = list(range(HALF, TIMESTAMPS - HALF))
TURN_PER_TIMESTAMP = math.pi / 6
BOTH_SIGNS = pytest.mark.parametrize("window", [3, -3])

LAYOUT = Layout().entry("mover").entry("hub").entry("tip").entry("east")


def trajectory() -> np.ndarray:
    """Four keypoints with closed-form motion, shaped ``(timestamp, keypoint, 2)``.

    ``mover`` runs along +x as :math:`t^2`, so the difference between the two
    samples one step either side of ``t`` is exactly :math:`4t`. ``hub``
    stands still at the origin and ``tip`` circles it counter-clockwise at a
    fixed angle per timestamp, so the ``hub -> tip`` direction turns by a
    constant positive amount. ``east`` stands still at ``(1, 0)``. The angle
    from ``hub -> east`` to ``hub -> tip`` starts at ``2`` and jumps by
    :math:`-2\\pi` where it crosses :math:`\\pi`, between two interior timestamps.
    """
    t = np.arange(TIMESTAMPS, dtype=np.float64)
    heading = 2.0 + t * TURN_PER_TIMESTAMP
    return np.ascontiguousarray(
        np.stack(
            [
                np.stack([t**2, np.zeros(TIMESTAMPS)], axis=1),
                np.zeros((TIMESTAMPS, 2)),
                np.stack([np.cos(heading), np.sin(heading)], axis=1),
                np.tile([1.0, 0.0], (TIMESTAMPS, 1)),
            ],
            axis=1,
        )
    )


def evaluate(expression: UnshiftedExpression) -> np.ndarray:
    """Compute one expression over the trajectory, keeping the interior only."""
    result = expression.compile().compute(InputData().add("pose", trajectory()))
    return result[INTERIOR, 0, :]


def orientation(window: int) -> float:
    """The factor the window's sign applies to a signed derivation.

    A negative window designates the later sample as ``to``, so the difference
    runs forward in time. A positive window designates the earlier one, which
    negates every signed result.
    """
    return -1.0 if window > 0 else 1.0


def pose() -> Point:
    return Point("pose", LAYOUT)


def body_axis() -> Segment[Point, Point]:
    return segment(pose().select(["hub"]), pose().select(["tip"]), cross=False)


def mover_displacement() -> Vector:
    """The ``hub -> mover`` displacement, which grows along +x as :math:`t^2`.

    A segment's ``direction()`` is a unit vector, whose components do not
    change as the mover recedes. The diff below needs a vector that does, so
    it takes the raw displacement.
    """
    return pose().select(["hub"]).to(pose().select(["mover"]), cross=False)


def mover_distance() -> Scalar:
    """Distance from the origin to ``mover``: exactly :math:`t^2`."""
    return distance(pose().select(["hub"]), pose().select(["mover"]), cross=False)


def body_angle() -> Scalar:
    """Angle from ``hub -> east`` to the body axis, in :math:`[-\\pi, \\pi]`."""
    x_axis = segment(pose().select(["hub"]), pose().select(["east"]), cross=False)
    return angle(x_axis, body_axis(), cross=False)


def growth_rate() -> np.ndarray:
    """Hand-computed rate of :math:`t^2` over a window of 3: :math:`2t`."""
    return np.array([2.0 * t for t in INTERIOR])


class TestVelocity:
    """A negative window gives forward motion a positive velocity."""

    @BOTH_SIGNS
    def test_velocity_matches_the_hand_computed_rate(self, window: int) -> None:
        result = evaluate(
            velocity(
                pose().select(["mover"]), windows=[window], fill="edge", cross=False
            )
        )
        assert_allclose(result[:, 0], orientation(window) * growth_rate(), atol=1e-12)
        assert_allclose(result[:, 1], 0.0, atol=1e-12)

    @BOTH_SIGNS
    def test_speed_is_the_unsigned_magnitude(self, window: int) -> None:
        result = evaluate(
            speed(pose().select(["mover"]), windows=[window], fill="edge", cross=False)
        )
        assert_allclose(result[:, 0], np.abs(growth_rate()), atol=1e-12)

    def test_the_feature_name_records_the_signed_span(self) -> None:
        forward = velocity(
            pose().select(["mover"]), windows=[-3], fill="edge", cross=False
        )
        reversed_ = velocity(
            pose().select(["mover"]), windows=[3], fill="edge", cross=False
        )
        assert forward.names() == ["velocity(pose.mover.dt(2))"]
        assert reversed_.names() == ["velocity(pose.mover.dt(-2))"]


class TestAngular:
    """A negative window gives a counter-clockwise turn a positive angle."""

    @BOTH_SIGNS
    def test_angular_change_matches_the_hand_computed_turn(self, window: int) -> None:
        result = evaluate(
            angular_change(body_axis(), windows=[window], fill="edge", cross=False)
        )
        expected = orientation(window) * SPAN * TURN_PER_TIMESTAMP
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_angular_velocity_is_the_turn_per_timestamp(self, window: int) -> None:
        result = evaluate(
            angular_velocity(body_axis(), windows=[window], fill="edge", cross=False)
        )
        expected = orientation(window) * TURN_PER_TIMESTAMP
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_angular_speed_is_the_unsigned_magnitude(self, window: int) -> None:
        result = evaluate(
            angular_speed(body_axis(), windows=[window], fill="edge", cross=False)
        )
        assert_allclose(result[:, 0], abs(TURN_PER_TIMESTAMP), atol=1e-12)


class TestGradientMetrics:
    """Every metric the gradient supports, in both of its modes."""

    @BOTH_SIGNS
    def test_displacement_derivative_is_the_hand_computed_rate(
        self, window: int
    ) -> None:
        result = evaluate(
            gradient(
                pose().select(["mover"]),
                "displacement",
                windows=[window],
                fill="edge",
                mode="derivative",
            )
        )
        assert_allclose(result[:, 0], orientation(window) * growth_rate(), atol=1e-12)

    @BOTH_SIGNS
    def test_displacement_change_is_the_undivided_difference(self, window: int) -> None:
        result = evaluate(
            gradient(
                pose().select(["mover"]),
                "displacement",
                windows=[window],
                fill="edge",
                mode="change",
            )
        )
        expected = orientation(window) * SPAN * growth_rate()
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_angle_derivative_is_the_hand_computed_turn_rate(self, window: int) -> None:
        result = evaluate(
            gradient(
                body_axis().direction(),
                "angle",
                windows=[window],
                fill="edge",
                mode="derivative",
            )
        )
        expected = orientation(window) * TURN_PER_TIMESTAMP
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_angle_change_is_the_undivided_turn(self, window: int) -> None:
        result = evaluate(
            gradient(
                body_axis().direction(),
                "angle",
                windows=[window],
                fill="edge",
                mode="change",
            )
        )
        expected = orientation(window) * SPAN * TURN_PER_TIMESTAMP
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_scalar_diff_derivative_is_the_hand_computed_rate(
        self, window: int
    ) -> None:
        result = evaluate(
            gradient(
                mover_distance(),
                "diff",
                windows=[window],
                fill="edge",
                mode="derivative",
            )
        )
        assert_allclose(result[:, 0], orientation(window) * growth_rate(), atol=1e-12)

    @BOTH_SIGNS
    def test_scalar_diff_change_is_the_undivided_difference(self, window: int) -> None:
        result = evaluate(
            gradient(
                mover_distance(), "diff", windows=[window], fill="edge", mode="change"
            )
        )
        expected = orientation(window) * SPAN * growth_rate()
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_vector_diff_derivative_is_the_hand_computed_rate(
        self, window: int
    ) -> None:
        result = evaluate(
            gradient(
                mover_displacement(),
                "diff",
                windows=[window],
                fill="edge",
                mode="derivative",
            )
        )
        assert_allclose(result[:, 0], orientation(window) * growth_rate(), atol=1e-12)

    @BOTH_SIGNS
    def test_vector_diff_change_is_the_undivided_difference(self, window: int) -> None:
        result = evaluate(
            gradient(
                mover_displacement(),
                "diff",
                windows=[window],
                fill="edge",
                mode="change",
            )
        )
        expected = orientation(window) * SPAN * growth_rate()
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_wrapped_diff_derivative_is_the_hand_computed_rate(
        self, window: int
    ) -> None:
        result = evaluate(
            gradient(
                body_angle(),
                "wrapped_diff",
                windows=[window],
                fill="edge",
                mode="derivative",
            )
        )
        expected = orientation(window) * TURN_PER_TIMESTAMP
        assert_allclose(result[:, 0], expected, atol=1e-12)

    @BOTH_SIGNS
    def test_wrapped_diff_change_is_the_undivided_difference(self, window: int) -> None:
        result = evaluate(
            gradient(
                body_angle(),
                "wrapped_diff",
                windows=[window],
                fill="edge",
                mode="change",
            )
        )
        expected = orientation(window) * SPAN * TURN_PER_TIMESTAMP
        assert_allclose(result[:, 0], expected, atol=1e-12)
