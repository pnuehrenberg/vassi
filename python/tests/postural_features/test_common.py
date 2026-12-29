"""Tests for common convenience functions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from tests.postural_features.conftest import normalized
from vassi.postural_features import InputData, Layout, concatenate
from vassi.postural_features.common import (
    Segment,
    alignment,
    angle,
    angular_change,
    angular_speed,
    angular_velocity,
    clamped_projection,
    distance,
    gradient,
    projected_velocity,
    segment,
    segment_distance,
    speed,
    target_angles,
    velocity,
)
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    ShiftedScalar,
    Vector,
)


def unit_segment_inputs() -> tuple[Segment[Point, Point], InputData]:
    """A segment over a (3, 4) displacement, and the data that realizes it."""
    p = Point("field", 2)
    data = np.array([[[0.0, 0.0], [3.0, 4.0]]])
    return segment(p.select([0]), p.select([1])), InputData().add("field", data)


# ============================================================================
# distance()
# ============================================================================


class TestDistance:
    """Test the distance() convenience function."""

    def test_elementwise(self):
        p = Point("pose", 4)
        d = distance(p.select([0, 1]), p.select([2, 3]), cross=False)
        assert d.names() == [
            "distance(<pose.0, pose.2>)",
            "distance(<pose.1, pose.3>)",
        ]

    def test_cross(self):
        p = Point("pose", 4)
        d = distance(p.select([0, 1]), p.select([2, 3]), cross=True)
        assert d.names() == [
            "distance(<pose.0, pose.2>)",
            "distance(<pose.0, pose.3>)",
            "distance(<pose.1, pose.2>)",
            "distance(<pose.1, pose.3>)",
        ]

    def test_expanded_names(self):
        p = Point("pose", 3)
        d = distance(p.select([0]), p.select([1]), cross=False)
        assert d.names() == ["distance(<pose.0, pose.1>)"]
        assert d.names(depth=None) == ["magnitude(displacement(pose.0, pose.1))"]

    def test_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        d = distance(
            p.select(["nose"]), p.select(["left_eye", "right_eye"]), cross=True
        )
        assert d.names() == [
            "distance(<pose.nose, pose.left_eye>)",
            "distance(<pose.nose, pose.right_eye>)",
        ]

    def test_static_points(self):
        sp = StaticPoint("ref", 3)
        d = distance(sp.select([0]), sp.select([1]), cross=False)
        assert d.names() == ["distance(<ref.0, ref.1>)"]

    def test_mixed_temporal_static(self):
        p = Point("pose", 2)
        sp = StaticPoint("ref", 2)
        d = distance(p, sp, cross=False)
        assert d.names() == [
            "distance(<pose.0, ref.0>)",
            "distance(<pose.1, ref.1>)",
        ]

    def test_cardinality_mismatch(self):
        p = Point("pose", 4)
        with pytest.raises(ValueError):
            _ = distance(p.select([0, 1]), p.select([2, 3, 0]), cross=False)

    def test_elementwise_broadcasts_a_cardinality_one_operand(self):
        # cross=False pairs with NumPy-style broadcasting, so a single
        # reference point spreads over all five keypoints and gives what
        # cross=True gives.
        pose = Point("pose", 5)
        reference = StaticPoint("ref", 1)
        broadcast = distance(pose, reference, cross=False)
        paired = distance(pose, reference, cross=True)
        assert broadcast.cardinality == 5
        assert broadcast.names() == paired.names()

        rng = np.random.default_rng(0)
        inputs = (
            InputData()
            .add("pose", rng.normal(size=(4, 5, 2)))
            .add_static("ref", np.array([[1.0, -2.0]]))
        )
        assert_allclose(
            broadcast.compile().compute(inputs), paired.compile().compute(inputs)
        )

    def test_compiles_and_computes(self):
        data = np.array(
            [
                [[0.0, 0.0], [3.0, 4.0]],
                [[1.0, 1.0], [4.0, 5.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        d = distance(p.select([0]), p.select([1]), cross=False)
        kernel = d.compile()
        result = kernel.compute(inputs)
        assert_allclose(result[0, 0, 0], 5.0)  # sqrt(9+16)
        assert_allclose(result[1, 0, 0], 5.0)  # sqrt(9+16)


# ============================================================================
# velocity()
# ============================================================================


class TestVelocity:
    """Test the velocity() convenience function."""

    def test_single_shift(self):
        p = Point("pose", 3)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        assert v.names() == [
            "velocity(pose.0.dt(2))",
            "velocity(pose.1.dt(2))",
            "velocity(pose.2.dt(2))",
        ]

    def test_cross_multi_shift(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3, -5], fill="edge", cross=True)
        assert v.names() == [
            "velocity(pose.0.dt(2))",
            "velocity(pose.0.dt(4))",
            "velocity(pose.1.dt(2))",
            "velocity(pose.1.dt(4))",
        ]

    def test_elementwise_multi_shift(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3, -7], fill="edge", cross=False)
        assert v.names() == [
            "velocity(pose.0.dt(2))",
            "velocity(pose.1.dt(6))",
        ]

    def test_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye")
        p = Point("pose", layout)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        assert v.names() == [
            "velocity(pose.nose.dt(2))",
            "velocity(pose.left_eye.dt(2))",
        ]

    def test_expanded_names_contain_displacement(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        expanded = v.names(depth=None)
        assert len(expanded) == 2
        for name in expanded:
            assert "displacement" in name

    def test_compiles_and_computes(self):
        # 3 timesteps, 2 points
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[1.0, 0.0], [2.0, 0.0]],
                [[3.0, 0.0], [4.0, 0.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        kernel = v.compile()
        result = kernel.compute(inputs)
        assert result.shape == (3, 2, 2)  # T=3, K=2, D=2 (vector)

    def test_fill_constant(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill=0.0, cross=False)
        kernel = v.compile()
        assert kernel.num_features == 2


def test_one_feature_takes_every_window_without_cross():
    rng = np.random.default_rng(0)
    inputs = InputData().add("pose", rng.normal(size=(20, 3, 2)))
    nose = Point("pose", 3).select([1])
    heading = Vector("pose", 3).select([1])

    def values(cross: bool):
        features = concatenate(
            [
                speed(nose, windows=[-3, -5], fill="edge", cross=cross),
                angular_change(heading, windows=[-3, -5], fill="edge", cross=cross),
            ]
        )
        return features.compile().compute(inputs)

    assert_array_equal(values(cross=False), values(cross=True))


# ============================================================================
# speed()
# ============================================================================


class TestSpeed:
    """Test the speed() convenience function."""

    def test_single_shift(self):
        p = Point("pose", 3)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        assert s.names() == [
            "speed(pose.0.dt(2))",
            "speed(pose.1.dt(2))",
            "speed(pose.2.dt(2))",
        ]

    def test_cross_multi_shift(self):
        p = Point("pose", 2)
        s = speed(p, windows=[-3, -5], fill="edge", cross=True)
        assert s.names() == [
            "speed(pose.0.dt(2))",
            "speed(pose.0.dt(4))",
            "speed(pose.1.dt(2))",
            "speed(pose.1.dt(4))",
        ]

    def test_with_layout(self):
        layout = Layout().entry("nose").entry("hip")
        p = Point("pose", layout)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        assert s.names() == [
            "speed(pose.nose.dt(2))",
            "speed(pose.hip.dt(2))",
        ]

    def test_expanded_names_contain_magnitude(self):
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        expanded = s.names(depth=None)
        assert len(expanded) == 2
        for name in expanded:
            assert "magnitude" in name

    def test_compiles_and_computes(self):
        # 3 timesteps, 2 points
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[1.0, 0.0], [2.0, 0.0]],
                [[3.0, 0.0], [4.0, 0.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        kernel = s.compile()
        result = kernel.compute(inputs)
        assert result.shape == (3, 2, 1)  # T=3, K=2, D=1 (scalar)

    def test_kernel_names(self):
        p = Point("pose", 3)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        kernel = s.compile()
        assert kernel.names() == [
            "speed(pose.0.dt(2))",
            "speed(pose.1.dt(2))",
            "speed(pose.2.dt(2))",
        ]


# ============================================================================
# Composition: functions work together
# ============================================================================


class TestComposition:
    """Test that common functions compose with other operations."""

    def test_distance_concatenate_with_speed(self):
        from vassi.postural_features import concatenate

        p = Point("pose", 3)
        d = distance(p.select([0]), p.select([1]), cross=False)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        combined = concatenate([d, s])
        names = combined.names()
        assert names[0] == "distance(<pose.0, pose.1>)"
        assert names[1] == "speed(pose.0.dt(2))"
        assert names[2] == "speed(pose.1.dt(2))"
        assert names[3] == "speed(pose.2.dt(2))"


# ============================================================================
# angle()
# ============================================================================


class TestAngle:
    """Test the angle() convenience function."""

    def test_elementwise(self):
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0]), cross=False)
        v2 = p.select([1]).to(p.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        # Name shows two displacement vectors from vertex
        assert a.names() == [
            "angle(<pose.1, pose.0>, <pose.1, pose.2>)",
        ]

    def test_cross(self):
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0, 2]), cross=True)
        v2 = p.select([1]).to(p.select([3, 4]), cross=True)
        a = angle(v1, v2, cross=False)
        assert a.cardinality == 2

    def test_expanded_names(self):
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0]), cross=False)
        v2 = p.select([1]).to(p.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        expanded = a.names(depth=None)
        assert len(expanded) == 1
        assert "angle(" in expanded[0]

    def test_with_layout(self):
        layout = Layout().entry("shoulder").entry("elbow").entry("wrist")
        p = Point("pose", layout)
        v1 = p.select(["elbow"]).to(p.select(["shoulder"]), cross=False)
        v2 = p.select(["elbow"]).to(p.select(["wrist"]), cross=False)
        a = angle(v1, v2, cross=False)
        assert a.names() == [
            "angle(<pose.elbow, pose.shoulder>, <pose.elbow, pose.wrist>)",
        ]

    def test_static_points(self):
        sp = StaticPoint("ref", 3)
        v1 = sp.select([1]).to(sp.select([0]), cross=False)
        v2 = sp.select([1]).to(sp.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        assert a.names() == [
            "angle(<ref.1, ref.0>, <ref.1, ref.2>)",
        ]

    def test_mixed_temporal_static(self):
        p = Point("pose", 3)
        sp = StaticPoint("ref", 3)
        v1 = sp.select([1]).to(p.select([0]), cross=False)
        v2 = sp.select([1]).to(p.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        assert a.names() == [
            "angle(<ref.1, pose.0>, <ref.1, pose.2>)",
        ]

    def test_cardinality_mismatch(self):
        p = Point("pose", 5)
        v1 = p.select([2]).to(p.select([0, 1]), cross=True)  # 2 vectors
        v2 = p.select([2]).to(p.select([3, 4, 0]), cross=True)  # 3 vectors
        with pytest.raises(ValueError):
            _ = angle(v1, v2, cross=False)

    def test_compiles_and_computes(self):
        # Right angle: (0,0) at vertex (1,0) to (1,1)
        # vertex→from = (-1, 0), vertex→to = (0, 1), angle = pi/2
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 3)
        v1 = p.select([1]).to(p.select([0]), cross=False)
        v2 = p.select([1]).to(p.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        kernel = a.compile()
        result = kernel.compute(inputs)
        assert result.shape == (1, 1, 1)  # T=1, K=1, D=1
        assert_allclose(abs(result[0, 0, 0]), np.pi / 2, atol=1e-10)


# ============================================================================
# alignment()
# ============================================================================


class TestAlignment:
    """Test the alignment() convenience function."""

    def test_elementwise(self):
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0]), cross=False)
        v2 = p.select([1]).to(p.select([2]), cross=False)
        a = alignment(v1, v2, cross=False)
        assert a.names() == [
            "alignment(<pose.1, pose.0>, <pose.1, pose.2>)",
        ]

    def test_cross(self):
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0, 2]), cross=True)
        v2 = p.select([1]).to(p.select([3, 4]), cross=True)
        a = alignment(v1, v2, cross=False)
        assert a.cardinality == 2

    def test_static_points(self):
        sp = StaticPoint("ref", 3)
        v1 = sp.select([1]).to(sp.select([0]), cross=False)
        v2 = sp.select([1]).to(sp.select([2]), cross=False)
        a = alignment(v1, v2, cross=False)
        assert a.names() == [
            "alignment(<ref.1, ref.0>, <ref.1, ref.2>)",
        ]

    def test_cardinality_mismatch(self):
        p = Point("pose", 5)
        v1 = p.select([2]).to(p.select([0, 1]), cross=True)
        v2 = p.select([2]).to(p.select([3, 4, 0]), cross=True)
        with pytest.raises(ValueError):
            _ = alignment(v1, v2, cross=False)

    def test_segment_inputs(self):
        p = Point("pose", 5)
        seg1 = segment(p.select([0]), p.select([1]))
        seg2 = segment(p.select([0]), p.select([2]))
        a = alignment(seg1, seg2, cross=False)
        assert a.cardinality == 1

    def test_compiles_and_computes(self):
        # v1 = (1, 0), v2 = (0, 1) -> perpendicular -> alignment = cos(pi/2) = 0.0
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 3)
        v1 = p.select([0]).to(p.select([1]), cross=False)
        v2 = p.select([0]).to(p.select([2]), cross=False)
        a = alignment(v1, v2, cross=False)
        kernel = a.compile()
        result = kernel.compute(inputs)
        assert result.shape == (1, 1, 1)
        assert_allclose(result[0, 0, 0], 0.0, atol=1e-10)


# ============================================================================
# segment()
# ============================================================================


class TestSegment:
    """Test the segment() convenience function."""

    def test_elementwise(self):
        p = Point("field", 4)
        s = segment(p.select([0, 1]), p.select([2, 3]))
        assert s.direction().names() == [
            "direction(<field.0, field.2>)",
            "direction(<field.1, field.3>)",
        ]

    def test_cross(self):
        p = Point("field", 4)
        s = segment(p.select([0, 1]), p.select([2, 3]), cross=True)
        assert s.direction().names() == [
            "direction(<field.0, field.2>)",
            "direction(<field.0, field.3>)",
            "direction(<field.1, field.2>)",
            "direction(<field.1, field.3>)",
        ]

    def test_expanded_names(self):
        p = Point("field", 3)
        s = segment(p.select([0]), p.select([1]))
        assert s.direction().names() == ["direction(<field.0, field.1>)"]
        assert s.direction().names(depth=None) == [
            normalized("displacement(field.0, field.1)")
        ]

    def test_with_layout(self):
        layout = Layout().entry("bottom_left").entry("bottom_right").entry("top_right")
        p = Point("field", layout)
        s = segment(
            p.select(["bottom_left"]),
            p.select(["bottom_right"]),
        )
        assert s.direction().names() == [
            "direction(<field.bottom_left, field.bottom_right>)",
        ]

    def test_static_points(self):
        sp = StaticPoint("ref", 3)
        s = segment(sp.select([0]), sp.select([1]))
        assert s.direction().names() == ["direction(<ref.0, ref.1>)"]

    def test_mixed_temporal_static(self):
        p = Point("pose", 2)
        sp = StaticPoint("ref", 2)
        s = segment(p, sp)
        assert s.direction().names() == [
            "direction(<pose.0, ref.0>)",
            "direction(<pose.1, ref.1>)",
        ]

    def test_cardinality_mismatch(self):
        p = Point("field", 4)
        with pytest.raises(ValueError):
            _ = segment(p.select([0, 1]), p.select([2, 3, 0]))

    def test_compiles_and_computes(self):
        data = np.array(
            [
                [[0.0, 0.0], [3.0, 4.0]],
                [[1.0, 1.0], [4.0, 5.0]],
            ]
        )
        inputs = InputData().add("field", data)
        p = Point("field", 2)
        s = segment(p.select([0]), p.select([1])).direction()
        kernel = s.compile()
        result = kernel.compute(inputs)
        assert result.shape == (2, 1, 2)  # T=2, K=1, D=2 (vector)
        # The displacement is (3, 4), length 5, so the unit direction is
        # (0.6, 0.8) at both timestamps.
        assert_allclose(result[0, 0, :], [0.6, 0.8])
        assert_allclose(result[1, 0, :], [0.6, 0.8])

    def test_direction_has_unit_magnitude(self):
        s, inputs = unit_segment_inputs()
        assert_allclose(
            s.direction().magnitude().compile().compute(inputs)[0, 0, 0], 1.0
        )
        assert_allclose(s.magnitude().compile().compute(inputs)[0, 0, 0], 5.0)

    def test_direction_of_a_zero_length_segment_is_nan(self):
        data = np.array([[[1.0, 1.0], [4.0, 5.0]]])
        inputs = InputData().add("field", data)
        p = Point("field", 2)
        s = segment(p.select([0]), p.select([0]))
        result = s.direction().compile().compute(inputs)
        assert np.isnan(result[0, 0, :]).all()

    def test_origin_to_target_gives_the_raw_displacement(self):
        s, inputs = unit_segment_inputs()
        displacement = s.origin.to(s.target, cross=False)
        result = displacement.compile().compute(inputs)
        assert_allclose(result[0, 0, :], [3.0, 4.0])


# ============================================================================
# clamped_projection()
# ============================================================================


class TestClampedProjection:
    """Test the clamped_projection() convenience function."""

    def test_elementwise(self):
        p = Point("pose", 4)
        v1 = p.select([0]).to(p.select([1]), cross=False)
        v2 = p.select([2]).to(p.select([3]), cross=False)
        t = clamped_projection(v1, v2, cross=False)
        names = t.names()
        assert len(names) == 1
        assert names[0].startswith("clamped_projection(")

    def test_cross(self):
        p = Point("pose", 6)
        v1 = p.select([0, 1]).to(p.select([2, 3]), cross=False)
        v2 = p.select([4]).to(p.select([5]), cross=False)
        t = clamped_projection(v1, v2, cross=True)
        assert t.cardinality == 2  # 2 × 1 cross

    def test_expanded_names(self):
        p = Point("pose", 4)
        v1 = p.select([0]).to(p.select([1]), cross=False)
        v2 = p.select([2]).to(p.select([3]), cross=False)
        t = clamped_projection(v1, v2, cross=False)
        expanded = t.names(depth=None)
        assert len(expanded) == 1
        assert "clamped_projection" not in expanded[0]

    def test_compiles_and_computes_clamped(self):
        # v1 = (2, 0), v2 = (1, 0) -> projection = 2.0, clamped to 1.0
        data = np.array(
            [
                [[0.0, 0.0], [2.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 4)
        v1 = p.select([0]).to(p.select([1]), cross=False)
        v2 = p.select([2]).to(p.select([3]), cross=False)
        t = clamped_projection(v1, v2, cross=False)
        kernel = t.compile()
        result = kernel.compute(inputs)
        assert result.shape == (1, 1, 1)
        assert_allclose(result[0, 0, 0], 1.0)  # clamped

    def test_compiles_and_computes_negative_clamped(self):
        # v1 = (-1, 0), v2 = (1, 0) -> projection = -1.0, clamped to 0.0
        data = np.array(
            [
                [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 4)
        v1 = p.select([0]).to(p.select([1]), cross=False)
        v2 = p.select([2]).to(p.select([3]), cross=False)
        t = clamped_projection(v1, v2, cross=False)
        kernel = t.compile()
        result = kernel.compute(inputs)
        assert_allclose(result[0, 0, 0], 0.0)  # clamped

    def test_onto_zero_length_reports_nan(self):
        # v2 is a keypoint to itself, so the coefficient is 0/0. The clamp
        # keeps it NaN rather than reporting a genuine 0.0.
        data = np.array([[[1.0, 1.0], [4.0, 5.0]]])
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        v1 = p.select([0]).to(p.select([1]), cross=False)
        v2 = p.select([0]).to(p.select([0]), cross=False)
        t = clamped_projection(v1, v2, cross=False)
        result = t.compile().compute(inputs)
        assert np.isnan(result[0, 0, 0])


# ============================================================================
# segment_distance()
# ============================================================================


class TestSegmentDistance:
    """Test the segment_distance() convenience function."""

    def test_cross(self):
        field = Point("field", 4)
        player = Point("player", 1)
        starts = field.select([0, 1, 2, 3])
        ends = field.select([1, 2, 3, 0])
        seg = segment(starts, ends)
        d = segment_distance(player, seg, cross=True)
        assert d.cardinality == 4  # 1 player × 4 segments

    def test_elementwise(self):
        p = Point("pose", 4)
        points = p.select([0, 1])
        starts = p.select([2, 3])
        ends = p.select([0, 1])
        seg = segment(starts, ends)
        d = segment_distance(points, seg, cross=False)
        assert d.cardinality == 2

    def test_zero_length_segment_gives_the_point_to_point_distance(self):
        # A segment whose endpoints coincide is a point: (1,1) to (4,5) is 5.0.
        data = np.array([[[1.0, 1.0], [1.0, 1.0], [4.0, 5.0]]])
        inputs = InputData().add("pose", data)
        p = Point("pose", 3)
        degenerate = segment(p.select([0]), p.select([1]))
        d = segment_distance(p.select([2]), degenerate, cross=False)
        result = d.compile().compute(inputs)
        assert_allclose(result[0, 0, 0], 5.0)

    def test_names(self):
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        names = d.names()
        assert len(names) == 1
        assert names[0].startswith("segment_distance(")

    def test_expanded_names(self):
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        expanded = d.names(depth=None)
        assert len(expanded) == 1
        assert "magnitude(" in expanded[0]

    def test_multiple_edges_cross(self):
        field = Point("field", 4)
        player = Point("player", 2)
        starts = field.select([0, 1, 2])
        ends = field.select([1, 2, 3])
        seg = segment(starts, ends)
        d = segment_distance(player, seg, cross=True)
        assert d.cardinality == 6  # 3 segments × 2 players

    def test_with_layout(self):
        field_layout = Layout().entry("A").entry("B")
        player_layout = Layout().entry("head")
        field = Point("field", field_layout)
        player = Point("player", player_layout)
        seg = segment(field.select(["A"]), field.select(["B"]))
        d = segment_distance(player, seg, cross=True)
        names = d.names()
        assert len(names) == 1
        assert names[0].startswith("segment_distance(")

    def test_compiles_and_computes(self):
        # Point at (0, 1), edge from (0, 0) to (2, 0)
        # Closest point on edge is (0, 0), distance = 1.0
        field_data = np.array(
            [
                [[0.0, 0.0], [2.0, 0.0]],
            ]
        )
        player_data = np.array(
            [
                [[0.0, 1.0]],
            ]
        )
        inputs = InputData().add("field", field_data).add("player", player_data)
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        kernel = d.compile()
        result = kernel.compute(inputs)
        assert result.shape == (1, 1, 1)
        assert_allclose(result[0, 0, 0], 1.0)

    def test_compiles_midpoint(self):
        # Point at (1, 1), edge from (0, 0) to (2, 0)
        # Projection t = 0.5 (midpoint), closest = (1, 0), distance = 1.0
        field_data = np.array(
            [
                [[0.0, 0.0], [2.0, 0.0]],
            ]
        )
        player_data = np.array(
            [
                [[1.0, 1.0]],
            ]
        )
        inputs = InputData().add("field", field_data).add("player", player_data)
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        kernel = d.compile()
        result = kernel.compute(inputs)
        assert_allclose(result[0, 0, 0], 1.0)

    def test_compiles_past_endpoint(self):
        # Point at (3, 0), edge from (0, 0) to (2, 0)
        # Projection t = 1.5, clamped to 1.0, closest = (2, 0), distance = 1.0
        field_data = np.array(
            [
                [[0.0, 0.0], [2.0, 0.0]],
            ]
        )
        player_data = np.array(
            [
                [[3.0, 0.0]],
            ]
        )
        inputs = InputData().add("field", field_data).add("player", player_data)
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        kernel = d.compile()
        result = kernel.compute(inputs)
        assert_allclose(result[0, 0, 0], 1.0)

    def test_compiles_before_start(self):
        # Point at (-1, 1), edge from (0, 0) to (2, 0)
        # Projection t = -0.25, clamped to 0.0, closest = (0, 0), distance = sqrt(2)
        field_data = np.array(
            [
                [[0.0, 0.0], [2.0, 0.0]],
            ]
        )
        player_data = np.array(
            [
                [[-1.0, 1.0]],
            ]
        )
        inputs = InputData().add("field", field_data).add("player", player_data)
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        kernel = d.compile()
        result = kernel.compute(inputs)
        assert_allclose(result[0, 0, 0], np.sqrt(2.0))


# ============================================================================
# ShiftedPoint integration
# ============================================================================


class TestShiftedPointIntegration:
    """Test that convenience functions accept ShiftedPoint inputs."""

    def test_distance_with_shifted_points(self):
        p = Point("pose", 2)
        sp = p.shift(shifts=[-1], cross=False)
        d = distance(sp, sp, cross=False)
        assert isinstance(d, ShiftedScalar)
        assert d.cardinality == 2

    def test_angle_with_shifted_points(self):
        p = Point("pose", 3)
        sp = p.shift(shifts=[-1], cross=False)
        v1 = sp.select([1]).to(sp.select([0]), cross=False)
        v2 = sp.select([1]).to(sp.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        assert isinstance(a, ShiftedScalar)

    def test_edge_distance_with_shifted_point(self):
        """Shifted point measured against static edges."""
        p = Point("pose", 1)
        sp = p.shift(shifts=[-1], cross=False)
        field = StaticPoint("field", 2)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(sp, seg, cross=True)
        assert isinstance(d, ShiftedScalar)


# ============================================================================
# angular_change()
# ============================================================================


class TestAngularChange:
    """Test the angular_change() convenience function."""

    def test_single_shift(self):
        p = Point("pose", 3)
        oc = angular_change(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        names = oc.names()
        assert len(names) == 1
        assert names[0].startswith("angular_change(")

    def test_cross_multi_shift(self):
        p = Point("pose", 3)
        oc = angular_change(
            segment(p.select([0]), p.select([1])),
            windows=[-3, -5],
            fill="edge",
            cross=True,
        )
        assert oc.cardinality == 2  # 1 segment × 2 windows

    def test_expanded_names(self):
        p = Point("pose", 3)
        oc = angular_change(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        expanded = oc.names(depth=None)
        assert len(expanded) == 1
        assert "angular_change" not in expanded[0]

    def test_compiles_and_computes(self):
        # Edge rotates 90° counterclockwise each timestep
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0]],  # edge = (1,0)
                [[0.0, 0.0], [0.0, 1.0]],  # edge = (0,1)
                [[0.0, 0.0], [-1.0, 0.0]],  # edge = (-1,0)
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        oc = angular_change(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill=0.0,
            cross=False,
        )
        kernel = oc.compile()
        result = kernel.compute(inputs)
        assert result.shape == (3, 1, 1)


# ============================================================================
# angular_velocity()
# ============================================================================


class TestAngularVelocity:
    """Test the angular_velocity() convenience function."""

    def test_single_shift(self):
        p = Point("pose", 3)
        a = angular_velocity(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        names = a.names()
        assert len(names) == 1
        assert names[0].startswith("angular_velocity(")

    def test_cross_multi_shift(self):
        p = Point("pose", 3)
        a = angular_velocity(
            segment(p.select([0]), p.select([1])),
            windows=[-3, -5],
            fill="edge",
            cross=True,
        )
        assert a.cardinality == 2  # 1 segment × 2 windows

    def test_compiles_and_computes(self):
        # window=-5 (from_shift=-2, to_shift=2): angle from t-2 to t+2, dt=4
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0], [-1.0, 0.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        a = angular_velocity(
            segment(p.select([0]), p.select([1])),
            windows=[-5],
            fill=0.0,
            cross=False,
        )
        kernel = a.compile()
        result = kernel.compute(inputs)
        assert result.shape == (3, 1, 1)


# ============================================================================
# angular_speed()
# ============================================================================


class TestAngularSpeed:
    """Test the angular_speed() convenience function (unsigned, absolute)."""

    def test_single_shift(self):
        p = Point("pose", 3)
        a = angular_speed(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        names = a.names()
        assert len(names) == 1
        assert names[0].startswith("angular_speed(")

    def test_compiles_and_computes(self):
        """Verify computed values are non-negative (absolute of angular_velocity)."""
        # Edge rotates 90° counterclockwise each timestep
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0], [-1.0, 0.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 2)
        a = angular_speed(
            segment(p.select([0]), p.select([1])),
            windows=[-5],
            fill=0.0,
            cross=False,
        )
        kernel = a.compile()
        result = kernel.compute(inputs)
        assert result.shape == (3, 1, 1)
        # All values should be non-negative (absolute)
        assert np.all(result >= 0.0)


# ============================================================================
# projected_velocity()
# ============================================================================


class TestAngularFunctionsRefuseOtherDirections:
    """The angular functions take what ``gradient`` takes for ``"angle"``."""

    @pytest.mark.parametrize(
        "function", [angular_change, angular_velocity, angular_speed]
    )
    def test_static_and_shifted_directions_raise(
        self, function: Callable[..., Scalar]
    ) -> None:
        pose = Point("pose", 2)
        origin, target = pose.select([0]), pose.select([1])
        reference = StaticPoint("reference", 2)
        still = segment(reference.select([0]), reference.select([1]), cross=False)
        shifted = segment(origin.shift([1], cross=False), target, cross=False)
        for direction in (still, still.direction(), shifted, shifted.direction()):
            with pytest.raises(TypeError, match=f"{function.__name__}.*temporal"):
                _ = function(direction, windows=[3], fill="edge", cross=False)
            with pytest.raises(TypeError, match="gradient.*temporal"):
                _ = gradient(direction, "angle", windows=[3], fill="edge")  # pyright: ignore[reportCallIssue,reportArgumentType]


class TestProjectedVelocity:
    """Test the projected_velocity() convenience function."""

    def test_names(self):
        p = Point("pose", 3)
        pv = projected_velocity(
            p.select([0]),
            p.select([1]).to(p.select([2]), cross=False),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        names = pv.names()
        assert len(names) == 1
        assert names[0].startswith("projected_velocity(")

    def test_expanded_names(self):
        p = Point("pose", 3)
        pv = projected_velocity(
            p.select([0]),
            p.select([1]).to(p.select([2]), cross=False),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        expanded = pv.names(depth=None)
        assert len(expanded) == 1
        assert "projected_velocity" not in expanded[0]

    def test_compiles_and_computes(self):
        # kp0 moving right, kp1→kp2 pointing up
        data = np.array(
            [
                [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
                [[2.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
                [[4.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 3)
        pv = projected_velocity(
            p.select([0]),
            p.select([1]).to(p.select([2]), cross=False),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        kernel = pv.compile()
        result = kernel.compute(inputs)
        assert result.shape == (3, 1, 2)  # T=3, K=1, D=2 (vector)

    def test_mixed_temporal_static(self):
        p = Point("pose", 2)
        sp = StaticPoint("ref", 2)
        pv = projected_velocity(
            p.select([0]),
            sp.select([0]).to(sp.select([1]), cross=False),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        names = pv.names()
        assert len(names) == 1
        assert names[0].startswith("projected_velocity(")

    def test_cross_multi_shift(self):
        """cross=True: windows cross with points, projection cross."""
        p = Point("pose", 4)
        pv = projected_velocity(
            p.select([0, 1, 2]),  # 3 velocity points
            p.select([3]).to(p.select([0]), cross=False),  # 1 direction
            windows=[-3, -5],
            fill="edge",
            cross=True,
        )
        # vel: 3*2=6 (Cross window), direction: 1, projection: 6*1=6
        assert pv.cardinality == 6
        names = pv.names()
        assert len(names) == 6
        assert all(n.startswith("projected_velocity(") for n in names)


# ============================================================================
# target_angles()
# ============================================================================


class TestTargetAngles:
    """Test the target_angles() convenience function."""

    def test_elementwise(self):
        p = Point("pose", 3)
        seg = segment(p.select([0]), p.select([1]))
        ta = target_angles(seg, p.select([2]), cross=False)
        names = ta.names()
        assert len(names) == 1
        assert names[0].startswith("target_angle(")

    def test_cross(self):
        p = Point("pose", 5)
        seg = segment(p.select([0, 1]), p.select([2, 3]))
        ta = target_angles(seg, p.select([4]), cross=True)
        assert ta.cardinality == 2  # 2 segments × 1 target

    def test_cross_multiple_targets(self):
        p = Point("pose", 7)
        seg = segment(p.select([0, 1]), p.select([2, 3]))
        ta = target_angles(seg, p.select([4, 5, 6]), cross=True)
        assert ta.cardinality == 6  # 2 segments × 3 targets

    def test_cross_reads_every_segment_that_shares_an_endpoint(self):
        data = np.random.default_rng(0).random((3, 6, 2))
        inputs = InputData().add("pose", data)
        p = Point("pose", 6)
        targets = p.select([4, 5])

        def angles(cross: bool) -> NDArray[np.float64]:
            seg = segment(p.select([1, 2, 3]), p.select([0]), cross=cross)
            return target_angles(seg, targets, cross=True).compile().compute(inputs)

        assert angles(cross=False).shape == (3, 6, 1)
        assert_allclose(angles(cross=False), angles(cross=True))

    def test_expanded_names(self):
        p = Point("pose", 3)
        seg = segment(p.select([0]), p.select([1]))
        ta = target_angles(seg, p.select([2]), cross=False)
        expanded = ta.names(depth=None)
        assert len(expanded) == 1
        assert "target_angle" not in expanded[0]

    def test_static_points(self):
        sp = StaticPoint("ref", 3)
        seg = segment(sp.select([0]), sp.select([1]))
        ta = target_angles(seg, sp.select([2]), cross=False)
        names = ta.names()
        assert len(names) == 1
        assert names[0].startswith("target_angle(")

    def test_compiles_and_computes(self):
        # Edge (0,0)→(1,0) with target (1,1): angle = π/2
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            ]
        )
        inputs = InputData().add("pose", data)
        p = Point("pose", 3)
        seg = segment(p.select([0]), p.select([1]))
        ta = target_angles(seg, p.select([2]), cross=False)
        kernel = ta.compile()
        result = kernel.compute(inputs)
        assert result.shape == (1, 1, 1)
        assert_allclose(abs(result[0, 0, 0]), np.pi / 2, atol=1e-10)
