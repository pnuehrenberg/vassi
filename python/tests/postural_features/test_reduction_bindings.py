"""Tests for reduction Python bindings."""

import numpy as np
import pytest

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, ShiftedScalar


class TestUnaryReductions:
    """Test unary reduction bindings."""

    def test_min_unary_basic(self):
        """Unary min reduces N features to 1."""
        p = Point("pose", 4)
        t = Point("target", 1)
        distances = p.to(t, cross=True).magnitude()

        result = distances.min()
        kernel = result.compile()
        assert kernel.num_features == 1

    def test_max_unary_basic(self):
        """Unary max reduces N features to 1."""
        p = Point("pose", 4)
        t = Point("target", 1)
        distances = p.to(t, cross=True).magnitude()

        result = distances.max()
        kernel = result.compile()
        assert kernel.num_features == 1

    def test_sum_basic(self):
        """Sum reduces N features to 1."""
        p = Point("pose", 3)
        t = Point("target", 1)
        distances = p.to(t, cross=True).magnitude()

        result = distances.sum()
        kernel = result.compile()
        assert kernel.num_features == 1

    def test_mean_basic(self):
        """Mean reduces N features to 1."""
        p = Point("pose", 4)
        t = Point("target", 1)
        distances = p.to(t, cross=True).magnitude()

        result = distances.mean()
        kernel = result.compile()
        assert kernel.num_features == 1

    def test_min_cardinality_1(self):
        """Min of cardinality-1 expression is unchanged."""
        c = StaticScalar.constant([42.0])
        result = c.min()
        kernel = result.compile()
        assert kernel.num_features == 1


class TestBinaryReductions:
    """Test binary reduction bindings."""

    def test_min_binary_elementwise(self):
        """Binary min with cross=False is element-wise."""
        d1 = Point("a", 3).to(Point("b", 1), cross=True).magnitude()
        d2 = Point("c", 3).to(Point("d", 1), cross=True).magnitude()

        result = d1.min(d2, cross=False)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_min_binary_cross(self):
        """Binary min with cross=True creates cross-product."""
        d1 = Point("a", 2).to(Point("b", 1), cross=True).magnitude()
        d2 = Point("c", 3).to(Point("d", 1), cross=True).magnitude()

        result = d1.min(d2, cross=True)
        kernel = result.compile()
        assert kernel.num_features == 6  # 2 * 3

    def test_max_binary_elementwise(self):
        """Binary max with cross=False is element-wise."""
        d1 = Point("a", 3).to(Point("b", 1), cross=True).magnitude()
        d2 = Point("c", 3).to(Point("d", 1), cross=True).magnitude()

        result = d1.max(d2, cross=False)
        kernel = result.compile()
        assert kernel.num_features == 3

    def test_binary_requires_cross(self):
        """Binary min/max requires cross parameter."""
        d1 = Point("a", 1).to(Point("b", 1), cross=False).magnitude()
        d2 = Point("c", 1).to(Point("d", 1), cross=False).magnitude()

        with pytest.raises(TypeError):
            _ = d1.min(d2)  # pyright: ignore[reportArgumentType]

        with pytest.raises(TypeError):
            _ = d1.max(d2)  # pyright: ignore[reportArgumentType]


class TestReductionExecution:
    """Test reduction computation produces correct values."""

    def test_min_execution(self):
        """Verify min computes correct value."""
        # Points at distances 10, 3, 7
        data = (
            InputData()
            .add("pose", np.array([[[6.0, 8.0], [0.0, 3.0], [0.0, 7.0]]]))
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 3)
        distances = p.to(Point("target", 1), cross=True).magnitude()
        result = distances.min().compile()
        output = result.compute(data)

        assert output[0, 0, 0] == pytest.approx(3.0)

    def test_max_execution(self):
        """Verify max computes correct value."""
        data = (
            InputData()
            .add("pose", np.array([[[6.0, 8.0], [0.0, 3.0], [0.0, 7.0]]]))
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 3)
        distances = p.to(Point("target", 1), cross=True).magnitude()
        result = distances.max().compile()
        output = result.compute(data)

        assert output[0, 0, 0] == pytest.approx(10.0)

    def test_sum_execution(self):
        """Verify sum computes correct value."""
        data = (
            InputData()
            .add("pose", np.array([[[6.0, 8.0], [0.0, 3.0], [0.0, 7.0]]]))
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 3)
        distances = p.to(Point("target", 1), cross=True).magnitude()
        result = distances.sum().compile()
        output = result.compute(data)

        assert output[0, 0, 0] == pytest.approx(20.0)  # 10 + 3 + 7

    def test_mean_execution(self):
        """Verify mean computes correct value."""
        data = (
            InputData()
            .add("pose", np.array([[[6.0, 8.0], [0.0, 3.0], [0.0, 6.0], [0.0, 1.0]]]))
            .add("target", np.array([[[0.0, 0.0]]]))
        )

        p = Point("pose", 4)
        distances = p.to(Point("target", 1), cross=True).magnitude()
        result = distances.mean().compile()
        output = result.compute(data)

        assert output[0, 0, 0] == pytest.approx(5.0)  # (10 + 3 + 6 + 1) / 4


class TestStaticScalarReductions:
    """Test reductions on StaticScalar."""

    def test_static_min_unary(self):
        """StaticScalar.min() returns StaticScalar."""
        sp = StaticPoint("ref", 3)
        distances = sp.to(StaticPoint("origin", 1), cross=True).magnitude()
        result = distances.min()
        kernel = result.compile()
        # StaticKernel should be returned
        assert kernel.num_features == 1

    def test_static_sum_unary(self):
        """StaticScalar.sum() returns StaticScalar."""
        sp = StaticPoint("ref", 3)
        distances = sp.to(StaticPoint("origin", 1), cross=True).magnitude()
        result = distances.sum()
        kernel = result.compile()
        assert kernel.num_features == 1

    def test_static_mean_unary(self):
        """StaticScalar.mean() returns StaticScalar."""
        sp = StaticPoint("ref", 4)
        distances = sp.to(StaticPoint("origin", 1), cross=True).magnitude()
        result = distances.mean()
        kernel = result.compile()
        assert kernel.num_features == 1


class TestShiftedScalarReductions:
    """Test reductions preserve shift state."""

    def test_shifted_min_preserves_state(self):
        """ShiftedScalar.min() returns ShiftedScalar."""
        p = Point("pose", 3)
        shifted = p.shift([-1], cross=False)
        velocity = shifted.to(p, cross=False).magnitude()
        # velocity is ShiftedScalar

        result = velocity.min()
        # Should still be ShiftedScalar
        assert isinstance(result, ShiftedScalar)
        kernel = result.finalize_shift("edge").compile()
        assert kernel.num_features == 1

    def test_shifted_sum_preserves_state(self):
        """ShiftedScalar.sum() returns ShiftedScalar."""
        p = Point("pose", 3)
        shifted = p.shift([-1], cross=False)
        velocity = shifted.to(p, cross=False).magnitude()

        result = velocity.sum()
        assert isinstance(result, ShiftedScalar)
        kernel = result.finalize_shift("edge").compile()
        assert kernel.num_features == 1


class TestErrorHandling:
    """Test error cases."""

    def test_unary_with_cross_raises(self):
        """Passing cross to unary reduction raises error."""
        d = Point("a", 3).to(Point("b", 1), cross=True).magnitude()

        with pytest.raises(
            ValueError, match="cross is only allowed together with other"
        ):
            _ = d.min(  # pyright: ignore[reportCallIssue]
                cross=False
            )  # cross without other

    def test_cardinality_mismatch(self):
        """Binary min with mismatched cardinalities raises error."""
        d1 = Point("a", 3).to(Point("b", 1), cross=True).magnitude()
        d2 = Point("c", 5).to(Point("d", 1), cross=True).magnitude()

        with pytest.raises(ValueError, match="cannot be paired"):
            _ = d1.min(d2, cross=False)
