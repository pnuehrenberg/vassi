"""Tests for generalized shift() and noop flatten() on all expression types."""

import numpy as np
from numpy.testing import assert_array_almost_equal

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    ShiftedPoint,
    ShiftedScalar,
    ShiftedVector,
)

# ============================================================================
# Vector.shift()
# ============================================================================


class TestVectorShift:
    """Tests for Vector.shift()."""

    def test_returns_shifted_vector(self):
        """Vector.shift() returns a ShiftedVector."""
        p = Point("pose", 2)
        vec = p.to(p, cross=False)
        shifted = vec.shift([-1], cross=False)
        assert isinstance(shifted, ShiftedVector)

    def test_compiles_and_executes(self):
        """Vector.shift() compiles and produces correct output."""
        p1 = Point("a", 2)
        p2 = Point("b", 2)
        vec = p1.to(p2, cross=False)
        # Elementwise: 2 shifts on cardinality 2. Feature 0 gets shift -1,
        # feature 1 gets shift 0.
        shifted = vec.shift([-1, 0], cross=False)
        kernel = shifted.compile()

        # 3 timesteps, 2 features, 2 dims. Both features have the same data.
        a = np.zeros((3, 2, 2))
        b = np.array(
            [
                [[1.0, 2.0], [1.0, 2.0]],
                [[3.0, 4.0], [3.0, 4.0]],
                [[5.0, 6.0], [5.0, 6.0]],
            ]
        )
        inputs = InputData().add("a", a).add("b", b)
        result = kernel.compute(inputs)

        # Displacement = b - a = b. Elementwise shift:
        # feat0=shift(-1)=look at t-1, feat1=shift(0)=current
        assert result.shape == (3, 2, 2)
        # t=1: feat0=disp_t0=(1,2), feat1=disp_t1=(3,4)
        assert_array_almost_equal(result[1, 0, :], [1.0, 2.0])
        assert_array_almost_equal(result[1, 1, :], [3.0, 4.0])

    def test_cross_mode(self):
        """Vector.shift() with cross=True produces cross product of shifts."""
        p1 = Point("a", 1)
        p2 = Point("b", 1)
        vec = p1.to(p2, cross=False)
        shifted = vec.shift([-1, 0], cross=True)
        kernel = shifted.compile()
        assert kernel.num_features == 2  # cross: 2 shifts


# ============================================================================
# Scalar.shift()
# ============================================================================


class TestScalarShift:
    """Tests for Scalar.shift()."""

    def test_returns_shifted_scalar(self):
        """Scalar.shift() returns a ShiftedScalar."""
        p = Point("pose", 2)
        mag = p.to(p, cross=False).magnitude()
        assert isinstance(mag, Scalar)
        shifted = mag.shift([-1], cross=False)
        assert isinstance(shifted, ShiftedScalar)

    def test_compiles_and_executes(self):
        """Scalar.shift() compiles and produces correct output."""
        p1 = Point("a", 2)
        p2 = Point("b", 2)
        vec = p1.to(p2, cross=False)
        mag = vec.magnitude()
        # Elementwise: 2 shifts on cardinality 2
        shifted = mag.shift([-1, 0], cross=False)
        kernel = shifted.compile()

        # 3 timesteps, 2 features, magnitude of displacement:
        # Both features same data: t=0: |(3,4)|=5, t=1: |(6,8)|=10, t=2: |(9,12)|=15
        a = np.zeros((3, 2, 2))
        b = np.array(
            [
                [[3.0, 4.0], [3.0, 4.0]],
                [[6.0, 8.0], [6.0, 8.0]],
                [[9.0, 12.0], [9.0, 12.0]],
            ]
        )
        inputs = InputData().add("a", a).add("b", b)
        result = kernel.compute(inputs)

        # feat0=shift(-1), feat1=shift(0)
        assert result.shape == (3, 2, 1)
        # t=1: feat0=mag_t0=5, feat1=mag_t1=10
        assert_array_almost_equal(result[1, 0, :], [5.0])
        assert_array_almost_equal(result[1, 1, :], [10.0])
        # t=2: feat0=mag_t1=10, feat1=mag_t2=15
        assert_array_almost_equal(result[2, 0, :], [10.0])
        assert_array_almost_equal(result[2, 1, :], [15.0])


# ============================================================================
# ShiftedPoint.shift()
# ============================================================================


class TestShiftedPointShift:
    """Tests for ShiftedPoint.shift(), which stacks shifts."""

    def test_returns_shifted_point(self):
        """ShiftedPoint.shift() returns ShiftedPoint."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        assert isinstance(sp, ShiftedPoint)
        sp2 = sp.shift([0, 1], cross=False)
        assert isinstance(sp2, ShiftedPoint)

    def test_compiles(self):
        """Stacked shifts compile successfully."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        sp2 = sp.shift([0, 1], cross=False)
        kernel = sp2.compile()
        assert kernel.num_features == 2


# ============================================================================
# ShiftedVector.shift()
# ============================================================================


class TestShiftedVectorShift:
    """Tests for ShiftedVector.shift(), which stacks shifts."""

    def test_returns_shifted_vector(self):
        """ShiftedVector.shift() returns ShiftedVector."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        vec = sp.to(p, cross=False)
        assert isinstance(vec, ShiftedVector)
        vec2 = vec.shift([0, 1], cross=False)
        assert isinstance(vec2, ShiftedVector)

    def test_compiles(self):
        """Stacked shifts on ShiftedVector compile successfully."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        vec = sp.to(p, cross=False)
        vec2 = vec.shift([0, 1], cross=False)
        kernel = vec2.compile()
        assert kernel.num_features == 2


# ============================================================================
# ShiftedScalar.shift()
# ============================================================================


class TestShiftedScalarShift:
    """Tests for ShiftedScalar.shift(), which stacks shifts."""

    def test_returns_shifted_scalar(self):
        """ShiftedScalar.shift() returns ShiftedScalar."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        vec = sp.to(p, cross=False)
        mag = vec.magnitude()
        assert isinstance(mag, ShiftedScalar)
        mag2 = mag.shift([0, 1], cross=False)
        assert isinstance(mag2, ShiftedScalar)

    def test_compiles(self):
        """Stacked shifts on ShiftedScalar compile successfully."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        vec = sp.to(p, cross=False)
        mag = vec.magnitude()
        mag2 = mag.shift([0, 1], cross=False)
        kernel = mag2.compile()
        assert kernel.num_features == 2


# ============================================================================
# Scalar.flatten() returns the same values
# ============================================================================


class TestScalarFlatten:
    """Tests for Scalar.flatten() (noop)."""

    def test_returns_scalar(self):
        """Scalar.flatten() returns Scalar."""
        p1 = Point("a", 1)
        p2 = Point("b", 1)
        mag = p1.to(p2, cross=False).magnitude()
        flat = mag.flatten()
        assert isinstance(flat, Scalar)

    def test_noop_execution(self):
        """Scalar.flatten() produces identical output."""
        p1 = Point("a", 2)
        p2 = Point("b", 2)
        mag = p1.to(p2, cross=False).magnitude()
        kernel_orig = mag.compile()
        kernel_flat = mag.flatten().compile()

        a = np.array([[[0.0, 0.0], [0.0, 0.0]]])
        b = np.array([[[3.0, 4.0], [6.0, 8.0]]])
        inputs = InputData().add("a", a).add("b", b)

        result_orig = kernel_orig.compute(inputs)
        result_flat = kernel_flat.compute(inputs)
        assert_array_almost_equal(result_orig, result_flat)


# ============================================================================
# ShiftedScalar.flatten() returns the same values
# ============================================================================


class TestShiftedScalarFlatten:
    """Tests for ShiftedScalar.flatten() (noop)."""

    def test_returns_shifted_scalar(self):
        """ShiftedScalar.flatten() returns ShiftedScalar."""
        p = Point("pose", 2)
        sp = p.shift([-1], cross=False)
        vec = sp.to(p, cross=False)
        mag = vec.magnitude()
        assert isinstance(mag, ShiftedScalar)
        flat = mag.flatten()
        assert isinstance(flat, ShiftedScalar)


# ============================================================================
# StaticScalar.flatten() returns the same values
# ============================================================================


class TestStaticScalarFlatten:
    """Tests for StaticScalar.flatten() (noop)."""

    def test_returns_static_scalar(self):
        """StaticScalar.flatten() returns StaticScalar."""
        p1 = StaticPoint("a", 2)
        p2 = StaticPoint("b", 2)
        mag = p1.to(p2, cross=False).magnitude()
        assert isinstance(mag, StaticScalar)
        flat = mag.flatten()
        assert isinstance(flat, StaticScalar)

    def test_noop_execution(self):
        """StaticScalar.flatten() produces identical output."""
        p1 = StaticPoint("a", 1)
        p2 = StaticPoint("b", 1)
        mag = p1.to(p2, cross=False).magnitude()
        kernel_orig = mag.compile()
        kernel_flat = mag.flatten().compile()

        a = np.array([[0.0, 0.0]])
        b = np.array([[3.0, 4.0]])
        inputs = InputData().add_static("a", a).add_static("b", b)

        result_orig = kernel_orig.compute(inputs)
        result_flat = kernel_flat.compute(inputs)
        assert_array_almost_equal(result_orig, result_flat)
