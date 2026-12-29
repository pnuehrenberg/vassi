import pytest

from vassi.trajectory import TimestampTransform


class TestTimestampTransform:
    def test_new(self):
        t = TimestampTransform(offset=10.0, scale=2.0)
        assert t.offset == 10.0
        assert t.scale == 2.0

    def test_identity(self):
        t = TimestampTransform.identity()
        assert t.apply(5.0) == 5.0

    def test_grid(self):
        t = TimestampTransform.grid(start=0.0, timestep=0.1)
        assert t.apply(0.0) == 0.0
        assert t.apply(0.1) == pytest.approx(1.0)

    def test_apply(self):
        t = TimestampTransform(offset=10.0, scale=2.0)
        assert t.apply(15.0) == 10.0  # (15 - 10) * 2

    def test_apply_inverse(self):
        t = TimestampTransform(offset=10.0, scale=2.0)
        assert t.apply_inverse(10.0) == 15.0  # 10 / 2 + 10

    def test_then(self):
        t1 = TimestampTransform(offset=10.0, scale=1.0)
        t2 = TimestampTransform(offset=0.0, scale=2.0)
        t3 = t1.then(t2)
        assert t3.apply(15.0) == 10.0  # (15-10)*1 -> 5, then (5-0)*2 -> 10

    def test_repr(self):
        t = TimestampTransform(offset=1.0, scale=2.0)
        assert "TimestampTransform" in repr(t)

    def test_eq(self):
        a = TimestampTransform(offset=1.0, scale=2.0)
        b = TimestampTransform(offset=1.0, scale=2.0)
        c = TimestampTransform(offset=0.0, scale=1.0)
        assert a == b
        assert a != c
