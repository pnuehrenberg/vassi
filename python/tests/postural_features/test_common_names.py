"""Tests that predefined common functions produce correct auto-generated names.

The common convenience functions use .define("name") to auto-generate per-feature
names. This module verifies the generated names at various depth levels and checks
layout propagation.
"""

from tests.postural_features.conftest import normalized
from vassi.postural_features import Layout
from vassi.postural_features.common import (
    alignment,
    angle,
    angular_change,
    angular_speed,
    angular_velocity,
    distance,
    gradient,
    segment,
    segment_distance,
    speed,
    target_angles,
    velocity,
)
from vassi.postural_features.expressions.temporal import Point, ShiftedScalar

# ============================================================================
# distance: auto-generated names
# ============================================================================


class TestDistanceNames:
    """Verify distance() auto-generates correct names."""

    def test_elementwise_depth_0(self):
        p = Point("pose", 3)
        d = distance(p.select([0]), p.select([1]), cross=False)
        assert d.names() == ["distance(<pose.0, pose.1>)"]

    def test_elementwise_depth_none(self):
        p = Point("pose", 3)
        d = distance(p.select([0]), p.select([1]), cross=False)
        assert d.names(depth=None) == ["magnitude(displacement(pose.0, pose.1))"]

    def test_elementwise_depth_1_equals_depth_none(self):
        """Distance has one Named layer, so depth=1 fully expands."""
        p = Point("pose", 3)
        d = distance(p.select([0]), p.select([1]), cross=False)
        assert d.names(depth=1) == d.names(depth=None)

    def test_cross_depth_none(self):
        p = Point("pose", 4)
        d = distance(p.select([0, 1]), p.select([2, 3]), cross=True)
        assert d.names(depth=None) == [
            "magnitude(displacement(pose.0, pose.2))",
            "magnitude(displacement(pose.0, pose.3))",
            "magnitude(displacement(pose.1, pose.2))",
            "magnitude(displacement(pose.1, pose.3))",
        ]


# ============================================================================
# velocity: auto-generated names
# ============================================================================


class TestVelocityNames:
    """Verify velocity() auto-generates correct names."""

    def test_single_shift_depth_0(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        assert v.names() == [
            "velocity(pose.0.dt(2))",
            "velocity(pose.1.dt(2))",
        ]

    def test_single_shift_depth_none(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        expanded = v.names(depth=None)
        assert len(expanded) == 2
        for name in expanded:
            assert "displacement" in name
            assert "velocity" not in name

    def test_single_shift_depth_1_shows_gradient(self):
        """Velocity has two Named layers, so depth=1 shows gradient."""
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        depth_1 = v.names(depth=1)
        assert len(depth_1) == 2
        for name in depth_1:
            assert "gradient" in name
            assert "velocity" not in name

    def test_single_shift_depth_2_equals_depth_none(self):
        """Velocity has two Named layers, so depth=2 fully expands."""
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        assert v.names(depth=2) == v.names(depth=None)

    def test_cross_multi_shift_depth_none(self):
        p = Point("pose", 2)
        v = velocity(p, windows=[-3, -5], fill="edge", cross=True)
        expanded = v.names(depth=None)
        assert len(expanded) == 4
        for name in expanded:
            assert "velocity" not in name


# ============================================================================
# speed: auto-generated names
# ============================================================================


class TestSpeedNames:
    """Verify speed() auto-generates correct names.

    Speed has two nested Named layers (speed wraps velocity), making
    depth=1 a distinct intermediate level.
    """

    def test_single_shift_depth_0(self):
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        assert s.names() == [
            "speed(pose.0.dt(2))",
            "speed(pose.1.dt(2))",
        ]

    def test_single_shift_depth_1(self):
        """depth=1 expands speed's Named, stops at velocity's."""
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        depth_1 = s.names(depth=1)
        assert len(depth_1) == 2
        for name in depth_1:
            assert "magnitude" in name

    def test_single_shift_depth_none(self):
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        expanded = s.names(depth=None)
        assert len(expanded) == 2
        for name in expanded:
            assert "magnitude" in name
            assert "speed" not in name

    def test_single_shift_depth_2_shows_gradient(self):
        """Speed has three Named layers, so depth=2 shows gradient."""
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        depth_2 = s.names(depth=2)
        assert len(depth_2) == 2
        for name in depth_2:
            assert "magnitude" in name
            assert "gradient" in name
            assert "speed" not in name

    def test_single_shift_depth_3_equals_depth_none(self):
        """Speed has three Named layers, so depth=3 fully expands."""
        p = Point("pose", 2)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        assert s.names(depth=3) == s.names(depth=None)

    def test_cross_multi_shift_depth_1(self):
        """depth=1 reveals magnitude(velocity(...)) for cross-product case."""
        p = Point("pose", 2)
        s = speed(p, windows=[-3, -5], fill="edge", cross=True)
        depth_1 = s.names(depth=1)
        assert len(depth_1) == 4
        for name in depth_1:
            assert "magnitude" in name

    def test_cross_multi_shift_depth_none(self):
        p = Point("pose", 2)
        s = speed(p, windows=[-3, -5], fill="edge", cross=True)
        expanded = s.names(depth=None)
        assert len(expanded) == 4
        for name in expanded:
            assert "speed" not in name


# ============================================================================
# Layout propagation
# ============================================================================


class TestCommonNamesWithLayout:
    """Verify layout propagation works correctly with auto-generated names."""

    def test_distance_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye").entry("right_eye")
        p = Point("pose", layout)
        d = distance(
            p.select(["nose"]),
            p.select(["left_eye", "right_eye"]),
            cross=True,
        )
        assert d.names() == [
            "distance(<pose.nose, pose.left_eye>)",
            "distance(<pose.nose, pose.right_eye>)",
        ]
        assert d.names(depth=None) == [
            "magnitude(displacement(pose.nose, pose.left_eye))",
            "magnitude(displacement(pose.nose, pose.right_eye))",
        ]

    def test_speed_with_layout(self):
        layout = Layout().entry("nose").entry("left_eye")
        p = Point("pose", layout)
        s = speed(p, windows=[-3], fill="edge", cross=False)
        assert s.names() == [
            "speed(pose.nose.dt(2))",
            "speed(pose.left_eye.dt(2))",
        ]

    def test_alignment_with_layout(self):
        layout = Layout().entry("shoulder").entry("elbow").entry("wrist")
        p = Point("pose", layout)
        v1 = p.select(["elbow"]).to(p.select(["shoulder"]), cross=False)
        v2 = p.select(["elbow"]).to(p.select(["wrist"]), cross=False)
        a = alignment(v1, v2, cross=False)
        assert a.names() == [
            "alignment(<pose.elbow, pose.shoulder>, <pose.elbow, pose.wrist>)",
        ]

    def test_segment_with_layout(self):
        layout = Layout().entry("bottom_left").entry("bottom_right")
        p = Point("field", layout)
        s = segment(
            p.select(["bottom_left"]),
            p.select(["bottom_right"]),
        )
        assert s.direction().names() == [
            "direction(<field.bottom_left, field.bottom_right>)",
        ]


# ============================================================================
# angle: auto-generated names
# ============================================================================


class TestAngleNames:
    """Verify angle() auto-generates correct names."""

    def test_elementwise_depth_none(self):
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0]), cross=False)
        v2 = p.select([1]).to(p.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        expanded = a.names(depth=None)
        assert len(expanded) == 1
        assert "angle(" in expanded[0]
        # Fully expanded should not contain "angle(<" wrapper
        assert "angle(<" not in expanded[0]

    def test_elementwise_depth_1_equals_depth_none(self):
        """Angle has one Named layer, so depth=1 fully expands."""
        p = Point("pose", 5)
        v1 = p.select([1]).to(p.select([0]), cross=False)
        v2 = p.select([1]).to(p.select([2]), cross=False)
        a = angle(v1, v2, cross=False)
        assert a.names(depth=1) == a.names(depth=None)


# ============================================================================
# segment: auto-generated names
# ============================================================================


class TestSegmentNames:
    """Verify segment() auto-generates correct names."""

    def test_elementwise_depth_none(self):
        p = Point("field", 3)
        s = segment(p.select([0]), p.select([1]))
        assert s.direction().names(depth=None) == [
            normalized("displacement(field.0, field.1)")
        ]

    def test_the_segment_layer_is_one_level_below_the_direction_name(self):
        """Pins the name format for a labeled segment: flat for magnitude(),
        one level down for direction().
        """
        p = Point("field", 3)
        s = segment(p.select([0]), p.select([1]))
        assert s.direction().names() == ["direction(<field.0, field.1>)"]
        assert s.direction().names(depth=1) == [
            normalized("segment(<field.0, field.1>)")
        ]
        assert s.magnitude().names() == ["magnitude(segment(<field.0, field.1>))"]

    def test_cross_depth_none(self):
        p = Point("field", 4)
        s = segment(p.select([0, 1]), p.select([2, 3]), cross=True)
        assert s.direction().names(depth=None) == [
            normalized("displacement(field.0, field.2)"),
            normalized("displacement(field.0, field.3)"),
            normalized("displacement(field.1, field.2)"),
            normalized("displacement(field.1, field.3)"),
        ]


class TestComposedDirectionNames:
    """A published direction keeps its endpoint pair in composed names."""

    def test_angle_alignment_and_angular_change_keep_the_pair(self):
        p = Point("pose", 4)
        first = segment(p.select([0]), p.select([1])).direction()
        second = segment(p.select([2]), p.select([3])).direction()
        assert angle(first, second, cross=False).names() == [
            "angle(<pose.0, pose.1>, <pose.2, pose.3>)"
        ]
        assert alignment(first, second, cross=False).names() == [
            "alignment(<pose.0, pose.1>, <pose.2, pose.3>)"
        ]
        assert angular_change(
            first, windows=[-3], fill="edge", cross=False
        ).names() == [
            "angular_change(<pose.0.t(-1), pose.1.t(-1)>, <pose.0.t(+1), pose.1.t(+1)>)"
        ]


# ============================================================================
# segment_distance: auto-generated names
# ============================================================================


class TestSegmentDistanceNames:
    """Verify segment_distance() auto-generates correct names."""

    def test_depth_1_shows_composition(self):
        """depth=1 reveals segment() and clamped_projection() in the structure."""
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        depth_1 = d.names(depth=1)
        assert len(depth_1) == 1
        assert "segment(" in depth_1[0]
        assert "clamped_projection(" in depth_1[0]

    def test_depth_none(self):
        field = Point("field", 2)
        player = Point("player", 1)
        seg = segment(field.select([0]), field.select([1]))
        d = segment_distance(player, seg, cross=True)
        expanded = d.names(depth=None)
        assert len(expanded) == 1
        assert "magnitude(" in expanded[0]
        assert "segment_distance" not in expanded[0]

    def test_multiple_edges_cross(self):
        field = Point("field", 4)
        player = Point("player", 2)
        starts = field.select([0, 1, 2])
        ends = field.select([1, 2, 3])
        seg = segment(starts, ends)
        d = segment_distance(player, seg, cross=True)
        names = d.names()
        assert len(names) == 6  # 3 segments × 2 players


# ============================================================================
# angular_change: auto-generated names
# ============================================================================


class TestAngularChangeNames:
    """Verify angular_change() auto-generates correct names."""

    def test_depth_none(self):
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
        assert "angle(" in expanded[0]

    def test_cross_multi_shift_depth_0(self):
        p = Point("pose", 3)
        oc = angular_change(
            segment(p.select([0]), p.select([1])),
            windows=[-3, -5],
            fill="edge",
            cross=True,
        )
        names = oc.names()
        assert len(names) == 2  # 1 segment × 2 windows
        for name in names:
            assert name.startswith("angular_change(")


# ============================================================================
# angular_velocity: auto-generated names
# ============================================================================


class TestAngularVelocityNames:
    """Verify angular_velocity() auto-generates correct names."""

    def test_depth_none(self):
        p = Point("pose", 3)
        a = angular_velocity(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        expanded = a.names(depth=None)
        assert len(expanded) == 1
        assert "angular_velocity" not in expanded[0]

    def test_cross_multi_shift_depth_0(self):
        p = Point("pose", 3)
        a = angular_velocity(
            segment(p.select([0]), p.select([1])),
            windows=[-3, -5],
            fill="edge",
            cross=True,
        )
        names = a.names()
        assert len(names) == 2  # 1 segment × 2 windows
        for name in names:
            assert name.startswith("angular_velocity(")


# ============================================================================
# angular_speed: auto-generated names
# ============================================================================


class TestAngularSpeedNames:
    """Verify angular_speed() auto-generates correct names (unsigned)."""

    def test_depth_none(self):
        p = Point("pose", 3)
        a = angular_speed(
            segment(p.select([0]), p.select([1])),
            windows=[-3],
            fill="edge",
            cross=False,
        )
        expanded = a.names(depth=None)
        assert len(expanded) == 1
        assert "angular_speed" not in expanded[0]


# ============================================================================
# target_angles: auto-generated names
# ============================================================================


class TestTargetAnglesNames:
    """Verify target_angles() auto-generates correct names."""

    def test_depth_none(self):
        p = Point("pose", 3)
        seg = segment(p.select([0]), p.select([1]))
        ta = target_angles(seg, p.select([2]), cross=False)
        expanded = ta.names(depth=None)
        assert len(expanded) == 1
        assert "target_angle" not in expanded[0]
        assert "angle(" in expanded[0]

    def test_cross_depth_0(self):
        p = Point("pose", 5)
        seg = segment(p.select([0, 1]), p.select([2, 3]))
        ta = target_angles(seg, p.select([4]), cross=True)
        names = ta.names()
        assert len(names) == 2  # 2 segments × 1 target
        for name in names:
            assert name.startswith("target_angle(")


# ============================================================================
# Time tokens on an argument: one per operation, in the order applied
# ============================================================================


def _actor() -> Point:
    """A one-entry layout, so the token chain is the only part of a name that varies."""
    return Point("actor", Layout().entry("centroid"))


def _speeds():
    """Speeds over two windows, the source of every multi-window case below."""
    return speed(_actor(), windows=[-3, -9], fill="edge", cross=True).define("speed")


def _neighbouring_speeds():
    """The previous and the next sample of one speed, one shift node each."""
    base = speed(_actor(), windows=[-3], fill="edge", cross=True)
    return base.shift([-1], cross=True), base.shift([1], cross=True)


def _later_minus_earlier():
    """The next sample of a speed minus its previous one, later sample on the left."""
    earlier, later = _neighbouring_speeds()
    return later.subtract(earlier, cross=False)


def _earlier_minus_later():
    """The same difference swapped, running to the earlier of the two samples."""
    earlier, later = _neighbouring_speeds()
    return earlier.subtract(later, cross=False)


def _earlier_to_later():
    """The numerator of a speed, which names the sample it runs from first."""
    earlier = _actor().shift([-1], cross=True)
    later = _actor().shift([1], cross=True)
    return earlier.to(later, cross=False).magnitude()


def _rate_names(difference: ShiftedScalar):
    """The names of a difference divided by its time delta.

    The compiled kernel carries the same names.
    """
    rate = difference.divide_dt().finalize_shift(fill="edge").define("rate")
    names = rate.names()
    assert rate.compile().names() == names
    return names


class TestArgumentTimeTokens:
    """Verify a derived name records every window and shift that produced it."""

    def test_a_window_divided_by_dt_reads_as_one_signed_span(self):
        forward = speed(_actor(), windows=[-3], fill="edge", cross=True).define("speed")
        reversed_ = speed(_actor(), windows=[3], fill="edge", cross=True).define(
            "speed"
        )
        assert forward.names() == ["speed(actor.centroid.dt(2))"]
        assert reversed_.names() == ["speed(actor.centroid.dt(-2))"]
        assert forward.names(depth=4) == [
            (
                "magnitude(displacement(actor.centroid.t(-1), "
                "actor.centroid.t(+1)) / dt(2))"
            )
        ]

    def test_each_speed_window_keeps_its_own_span(self):
        assert _speeds().names() == [
            "speed(actor.centroid.dt(2))",
            "speed(actor.centroid.dt(8))",
        ]

    def test_a_gradient_of_a_speed_appends_its_own_span(self):
        accel = gradient(
            _speeds(), "diff", windows=[-3], fill="edge", cross=True
        ).define("accel")
        names = accel.names()
        assert names == [
            "accel(actor.centroid.dt(2).dt(2))",
            "accel(actor.centroid.dt(8).dt(2))",
        ]
        assert names[0] != names[1]
        assert accel.names(depth=1) == [
            "gradient(actor.centroid.dt(2).dt(2))",
            "gradient(actor.centroid.dt(8).dt(2))",
        ]
        assert accel.names(depth=2)[0] == (
            "(speed(actor.centroid.dt(2)).t(+1) - "
            "speed(actor.centroid.dt(2)).t(-1)) / dt(2)"
        )

    def test_a_reversed_window_negates_the_span_it_appends(self):
        forward_then_back = gradient(
            speed(_actor(), windows=[3], fill="edge", cross=True).define("speed"),
            "diff",
            windows=[-3],
            fill="edge",
            cross=True,
        ).define("accel")
        back_then_forward = gradient(
            speed(_actor(), windows=[-3], fill="edge", cross=True).define("speed"),
            "diff",
            windows=[3],
            fill="edge",
            cross=True,
        ).define("accel")
        assert forward_then_back.names() == ["accel(actor.centroid.dt(-2).dt(2))"]
        assert back_then_forward.names() == ["accel(actor.centroid.dt(2).dt(-2))"]

    def test_a_second_order_gradient_appends_one_span_per_order(self):
        jerk = gradient(
            _speeds(), "diff", windows=[-5], fill="edge", cross=True, order=2
        ).define("jerk")
        names = jerk.names()
        assert names == [
            "jerk(actor.centroid.dt(2).dt(4).dt(4))",
            "jerk(actor.centroid.dt(8).dt(4).dt(4))",
        ]
        assert names[0] != names[1]

    def test_a_shift_of_a_defined_expression_appends_a_shift_token(self):
        lagged = (
            _speeds()
            .shift([-2], cross=True)
            .finalize_shift(fill="edge")
            .define("lagged")
        )
        names = lagged.names()
        assert names == [
            "lagged(actor.centroid.dt(2).t(-2))",
            "lagged(actor.centroid.dt(8).t(-2))",
        ]
        assert names[0] != names[1]

        accel = gradient(lagged, "diff", windows=[-3], fill="edge", cross=True).define(
            "accel"
        )
        assert accel.names() == [
            "accel(actor.centroid.dt(2).t(-2).dt(2))",
            "accel(actor.centroid.dt(8).t(-2).dt(2))",
        ]

    def test_a_shift_of_a_source_reads_as_a_shift_not_a_span(self):
        previous = (
            _actor().shift([-2], cross=True).finalize_shift(fill="edge").define("prev")
        )
        assert previous.names() == ["prev(actor.centroid.t(-2))"]

    def test_a_swapped_difference_divides_by_the_span_it_runs_across(self):
        assert _rate_names(_later_minus_earlier()) == [
            "rate(actor.centroid.dt(2).dt(2))"
        ]
        assert _rate_names(_earlier_minus_later()) == [
            "rate(actor.centroid.dt(2).dt(-2))"
        ]

    def test_a_gather_before_the_divide_keeps_the_span_sign(self):
        difference = _later_minus_earlier()
        assert _rate_names(difference.select([0])) == [
            "rate(actor.centroid.dt(2).dt(2))"
        ]

    def test_a_concatenation_before_the_divide_resolves_each_leg_on_its_own(self):
        both = _later_minus_earlier().concatenate(_earlier_minus_later())
        assert _rate_names(both) == [
            "rate(actor.centroid.dt(2).dt(2))",
            "rate(actor.centroid.dt(2).dt(-2))",
        ]

    def test_a_gather_over_a_concatenation_follows_each_leg(self):
        both = _later_minus_earlier().concatenate(_earlier_minus_later())
        assert _rate_names(both.select([1, 0])) == [
            "rate(actor.centroid.dt(2).dt(-2))",
            "rate(actor.centroid.dt(2).dt(2))",
        ]
        assert _rate_names(both.select([0, 0])) == [
            "rate(actor.centroid.dt(2).dt(2))",
            "rate(actor.centroid.dt(2).dt(2))",
        ]
        assert _rate_names(both.select([1])) == ["rate(actor.centroid.dt(2).dt(-2))"]

    def test_a_concatenation_reads_each_legs_own_operand_order(self):
        mixed = _earlier_to_later().concatenate(_later_minus_earlier())
        assert _rate_names(mixed) == [
            "rate(actor.centroid.dt(2))",
            "rate(actor.centroid.dt(2).dt(2))",
        ]
        assert _rate_names(mixed.select([1, 0])) == [
            "rate(actor.centroid.dt(2).dt(2))",
            "rate(actor.centroid.dt(2))",
        ]

    def test_two_shifts_differenced_without_a_divide_stay_two_operands(self):
        before = _actor().shift([-1], cross=True).finalize_shift(fill="edge")
        after = _actor().shift([1], cross=True).finalize_shift(fill="edge")
        displaced = before.to(after, cross=False).define("displacement")
        assert displaced.names() == [
            "displacement(actor.centroid.t(-1), actor.centroid.t(+1))"
        ]
