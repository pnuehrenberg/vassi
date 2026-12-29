"""Tests for the Python expression type hierarchy (isinstance checks)."""

from vassi.postural_features.expressions import (
    Expression,
    ShiftedExpression,
    StaticExpression,
    UnshiftedExpression,
)
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import Point


class TestIsinstanceUnshiftedExpression:
    """Point, Vector, Scalar should be instances of UnshiftedExpression."""

    def test_point(self):
        p = Point("pose", 3)
        assert isinstance(p, UnshiftedExpression)

    def test_vector(self):
        p = Point("pose", 3)
        v = p.to(p, cross=False)
        assert isinstance(v, UnshiftedExpression)

    def test_scalar(self):
        p = Point("pose", 3)
        v = p.to(p, cross=False)
        s = v.magnitude()
        assert isinstance(s, UnshiftedExpression)

    def test_shifted_is_not_unshifted(self):
        p = Point("pose", 3)
        sp = p.shift([-1], cross=False)
        assert not isinstance(sp, UnshiftedExpression)

    def test_static_is_not_unshifted(self):
        sp = StaticPoint("ref", 3)
        assert not isinstance(sp, UnshiftedExpression)


class TestIsinstanceShiftedExpression:
    """Shifted types should be instances of ShiftedExpression."""

    def test_shifted_point(self):
        p = Point("pose", 3)
        sp = p.shift([-1], cross=False)
        assert isinstance(sp, ShiftedExpression)

    def test_shifted_vector(self):
        p = Point("pose", 3)
        v = p.to(p, cross=False)
        sv = v.shift([-1], cross=False)
        assert isinstance(sv, ShiftedExpression)

    def test_shifted_scalar(self):
        p = Point("pose", 3)
        v = p.to(p, cross=False)
        s = v.magnitude()
        ss = s.shift([-1], cross=False)
        assert isinstance(ss, ShiftedExpression)

    def test_unshifted_is_not_shifted(self):
        p = Point("pose", 3)
        assert not isinstance(p, ShiftedExpression)

    def test_static_is_not_shifted(self):
        sp = StaticPoint("ref", 3)
        assert not isinstance(sp, ShiftedExpression)


class TestIsinstanceStaticExpression:
    """Static types should be instances of StaticExpression."""

    def test_static_point(self):
        sp = StaticPoint("ref", 3)
        assert isinstance(sp, StaticExpression)

    def test_static_vector(self):
        sp = StaticPoint("ref", 3)
        sv = sp.to(sp, cross=False)
        assert isinstance(sv, StaticExpression)

    def test_static_scalar(self):
        sp = StaticPoint("ref", 3)
        sv = sp.to(sp, cross=False)
        ss = sv.magnitude()
        assert isinstance(ss, StaticExpression)

    def test_temporal_is_not_static(self):
        p = Point("pose", 3)
        assert not isinstance(p, StaticExpression)

    def test_shifted_is_not_static(self):
        p = Point("pose", 3)
        sp = p.shift([-1], cross=False)
        assert not isinstance(sp, StaticExpression)


class TestIsinstanceExpressionBase:
    """All 9 expression types should be instances of Expression."""

    def test_point(self):
        assert isinstance(Point("p", 3), Expression)

    def test_vector(self):
        p = Point("p", 3)
        assert isinstance(p.to(p, cross=False), Expression)

    def test_scalar(self):
        p = Point("p", 3)
        v = p.to(p, cross=False)
        assert isinstance(v.magnitude(), Expression)

    def test_shifted_point(self):
        p = Point("p", 3)
        assert isinstance(p.shift([-1], cross=False), Expression)

    def test_shifted_vector(self):
        p = Point("p", 3)
        v = p.to(p, cross=False)
        assert isinstance(v.shift([-1], cross=False), Expression)

    def test_shifted_scalar(self):
        p = Point("p", 3)
        v = p.to(p, cross=False)
        s = v.magnitude()
        assert isinstance(s.shift([-1], cross=False), Expression)

    def test_static_point(self):
        assert isinstance(StaticPoint("r", 3), Expression)

    def test_static_vector(self):
        sp = StaticPoint("r", 3)
        assert isinstance(sp.to(sp, cross=False), Expression)

    def test_static_scalar(self):
        sp = StaticPoint("r", 3)
        sv = sp.to(sp, cross=False)
        assert isinstance(sv.magnitude(), Expression)
