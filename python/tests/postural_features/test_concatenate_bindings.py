"""Tests for concatenate Python bindings."""

import numpy as np
import pytest

from vassi.postural_features import InputData, concatenate
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar, ShiftedScalar


class TestScalarConcatenate:
    """Test Scalar.concatenate() method."""

    def test_concatenate_two_scalars(self):
        """Scalar + Scalar concatenation."""
        p = Point("pose", 3)
        t = Point("target", 1)
        d1 = p.to(t, cross=True).magnitude()  # cardinality 3
        d2 = p.to(t, cross=True).magnitude()  # cardinality 3

        result = d1.concatenate(d2)
        kernel = result.compile()
        assert kernel.num_features == 6

    def test_concatenate_with_static_scalar(self):
        """Scalar + StaticScalar concatenation returns Scalar."""
        p = Point("pose", 2)
        t = Point("target", 1)
        d1 = p.to(t, cross=True).magnitude()  # cardinality 2

        sp = StaticPoint("ref", 2)
        d2 = sp.to(StaticPoint("origin", 1), cross=True).magnitude()  # cardinality 2

        result = d1.concatenate(d2)
        assert isinstance(result, Scalar)
        kernel = result.compile()
        assert kernel.num_features == 4

    def test_concatenate_with_float(self):
        """Scalar + float concatenation."""
        p = Point("pose", 2)
        t = Point("target", 1)
        distances = p.to(t, cross=True).magnitude()

        result = distances.concatenate(42.0)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_concatenate_chained(self):
        """Chained concatenation."""
        s1 = StaticScalar.constant([1.0])
        s2 = StaticScalar.constant([2.0])
        s3 = StaticScalar.constant([3.0])

        result = s1.concatenate(s2).concatenate(s3)
        kernel = result.compile()
        assert kernel.num_features == 3


class TestShiftedScalarConcatenate:
    """Test ShiftedScalar.concatenate() method."""

    def test_concatenate_two_shifted(self):
        """ShiftedScalar + ShiftedScalar concatenation."""
        p = Point("pose", 3)
        shifted = p.shift([-1], cross=False)
        speed1 = shifted.to(p, cross=False).magnitude()  # ShiftedScalar, cardinality 3
        speed2 = shifted.to(p, cross=False).magnitude()  # ShiftedScalar, cardinality 3

        result = speed1.concatenate(speed2)
        assert isinstance(result, ShiftedScalar)
        kernel = result.finalize_shift("edge").compile()
        assert kernel.num_features == 6

    def test_shifted_cannot_concatenate_scalar(self):
        """ShiftedScalar cannot concatenate with Scalar."""
        p = Point("pose", 3)
        shifted = p.shift([-1], cross=False)
        speed = shifted.to(p, cross=False).magnitude()  # ShiftedScalar
        distance = p.to(Point("target", 1), cross=True).magnitude()  # Scalar

        # ShiftedScalar.concatenate only accepts ShiftedScalar
        with pytest.raises(TypeError):
            _ = speed.concatenate(distance)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


class TestStaticScalarConcatenate:
    """Test StaticScalar.concatenate() method."""

    def test_concatenate_two_static(self):
        """StaticScalar + StaticScalar returns StaticScalar."""
        sp = StaticPoint("ref", 2)
        origin = StaticPoint("origin", 1)
        d1 = sp.to(origin, cross=True).magnitude()
        d2 = sp.to(origin, cross=True).magnitude()

        result = d1.concatenate(d2)
        assert isinstance(result, StaticScalar)
        kernel = result.compile()
        assert kernel.num_features == 4

    def test_concatenate_with_float(self):
        """StaticScalar + float returns StaticScalar."""
        sp = StaticPoint("ref", 2)
        distances = sp.to(StaticPoint("origin", 1), cross=True).magnitude()

        result = distances.concatenate(1.23)
        assert isinstance(result, StaticScalar)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_concatenate_with_scalar(self):
        """StaticScalar + Scalar returns Scalar."""
        sp = StaticPoint("ref", 2)
        static_d = sp.to(StaticPoint("origin", 1), cross=True).magnitude()

        p = Point("pose", 2)
        temporal_d = p.to(Point("target", 1), cross=True).magnitude()

        result = static_d.concatenate(temporal_d)
        assert isinstance(result, Scalar)
        kernel = result.compile()
        assert kernel.num_features == 4


class TestConcatenateFunction:
    """Test standalone concatenate() function."""

    def test_concatenate_scalars(self):
        """Concatenate multiple StaticScalars."""
        s1 = StaticScalar.constant([1.0])
        s2 = StaticScalar.constant([2.0])
        s3 = StaticScalar.constant([3.0])

        result = concatenate([s1, s2, s3])
        assert isinstance(result, StaticScalar)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_concatenate_shifted_scalars(self):
        """Concatenate multiple ShiftedScalars."""
        p = Point("pose", 2)
        shifted = p.shift([-1], cross=False)
        s1 = shifted.to(p, cross=False).magnitude()
        s2 = shifted.to(p, cross=False).magnitude()

        result = concatenate([s1, s2])
        assert isinstance(result, ShiftedScalar)
        kernel = result.finalize_shift("edge").compile()
        assert kernel.num_features == 4

    def test_concatenate_static_scalars(self):
        """Concatenate multiple StaticScalars returns StaticScalar."""
        sp = StaticPoint("ref", 2)
        d1 = sp.to(StaticPoint("origin", 1), cross=True).magnitude()
        d2 = sp.to(StaticPoint("origin", 1), cross=True).magnitude()

        result = concatenate([d1, d2])
        assert isinstance(result, StaticScalar)
        kernel = result.compile()
        assert kernel.num_features == 4

    def test_concatenate_floats(self):
        """Concatenate multiple floats returns StaticScalar."""
        result = concatenate([1.0, 2.0, 3.0])
        assert isinstance(result, StaticScalar)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_concatenate_mixed_temporal_static(self):
        """Concatenate Scalar + StaticScalar returns Scalar."""
        p = Point("p", 1)
        temporal = p.flatten().select([0])  # genuinely temporal, cardinality 1
        static = StaticScalar.constant([2.0])

        result = concatenate([temporal, static])
        assert isinstance(result, Scalar)
        kernel = result.compile()
        assert kernel.num_features == 2

    def test_concatenate_mixed_scalar_float(self):
        """Concatenate Scalar + float returns Scalar."""
        p = Point("p", 1)
        scalar = p.flatten().select([0])  # genuinely temporal, cardinality 1

        result = concatenate([scalar, 2.0, 3.0])
        assert isinstance(result, Scalar)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_concatenate_empty_raises(self):
        """Empty sequence raises ValueError."""
        with pytest.raises(ValueError, match="at least one"):
            _ = concatenate([])

    def test_concatenate_mixed_shifted_unshifted_raises(self):
        """Mixing ShiftedScalar with Scalar raises TypeError."""
        p = Point("pose", 2)
        shifted = p.shift([-1], cross=False)
        shifted_scalar = shifted.to(p, cross=False).magnitude()
        unshifted_scalar = p.flatten().select([0])  # genuinely temporal, cardinality 1

        with pytest.raises(TypeError, match=r"[Cc]annot mix.*finalize_shift\(\)"):
            # pyright correctly catches this type error - the runtime also validates
            _ = concatenate([shifted_scalar, unshifted_scalar])  # pyright: ignore[reportCallIssue,reportArgumentType]

    @pytest.mark.parametrize("other", [StaticScalar("scale", 1), 2.0])
    @pytest.mark.parametrize("shifted_first", [True, False])
    def test_concatenate_shifted_with_static_or_float_raises(
        self, other: StaticScalar | float, shifted_first: bool
    ):
        """A shifted scalar goes with shifted scalars only, in either order."""
        shifted = Scalar("s", 2).shift([1], cross=False)
        items = [shifted, other] if shifted_first else [other, shifted]
        with pytest.raises(TypeError, match="Cannot mix"):
            _ = concatenate(items)  # pyright: ignore[reportCallIssue,reportArgumentType]

    def test_concatenate_invalid_type_raises(self):
        """Non-scalar type raises TypeError."""
        p = Point("pose", 3)  # Point, not Scalar

        with pytest.raises(TypeError):
            _ = concatenate([p])  # pyright: ignore[reportCallIssue,reportArgumentType]


class TestConcatenateExecution:
    """Test concatenate computation produces correct values."""

    def test_concatenate_values(self):
        """Verify concatenated values are correct."""
        data = (
            InputData()
            .add("pose", np.array([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]]))
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 3)
        t = Point("target", 1)
        d1 = p.select([0]).to(t, cross=True).magnitude()  # distance 1.0
        d2 = p.select([1]).to(t, cross=True).magnitude()  # distance 2.0

        combined = d1.concatenate(d2)
        kernel = combined.compile()
        output = kernel.compute(data)

        assert output.shape == (1, 2, 1)
        assert output[0, 0, 0] == pytest.approx(1.0)
        assert output[0, 1, 0] == pytest.approx(2.0)

    def test_concatenate_with_constant_values(self):
        """Verify constant values in concatenation."""
        data = (
            InputData()
            .add("pose", np.array([[[3.0, 4.0]]]))  # distance 5.0 from origin
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 1)
        distance = p.to(Point("target", 1), cross=True).magnitude()

        combined = distance.concatenate(42.0)
        kernel = combined.compile()
        output = kernel.compute(data)

        assert output.shape == (1, 2, 1)
        assert output[0, 0, 0] == pytest.approx(5.0)  # distance
        assert output[0, 1, 0] == pytest.approx(42.0)  # constant

    def test_concatenate_then_reduce(self):
        """Concatenate then reduce produces correct result."""
        data = (
            InputData()
            .add("pose", np.array([[[1.0, 0.0], [5.0, 0.0]]]))
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 2)
        t = Point("target", 1)
        d1 = p.select([0]).to(t, cross=True).magnitude()  # distance 1.0
        d2 = p.select([1]).to(t, cross=True).magnitude()  # distance 5.0

        combined = d1.concatenate(d2)
        min_dist = combined.min()

        kernel = min_dist.compile()
        output = kernel.compute(data)

        assert output.shape == (1, 1, 1)
        assert output[0, 0, 0] == pytest.approx(1.0)  # min(1.0, 5.0)

    def test_concatenate_function_values(self):
        """Verify Concatenate function produces correct values."""
        d1 = StaticScalar.constant([10.0])
        d2 = StaticScalar.constant([20.0])
        d3 = StaticScalar.constant([30.0])

        combined = concatenate([d1, d2, d3])
        assert isinstance(combined, StaticScalar)
        kernel = combined.compile()
        output = kernel.compute(InputData())

        assert output.shape == (3, 1)
        assert output[0, 0] == pytest.approx(10.0)
        assert output[1, 0] == pytest.approx(20.0)
        assert output[2, 0] == pytest.approx(30.0)
