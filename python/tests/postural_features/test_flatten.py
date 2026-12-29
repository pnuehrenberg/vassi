"""Tests for the flatten feature."""

import numpy as np
from numpy.testing import assert_array_almost_equal

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint, StaticVector
from vassi.postural_features.expressions.temporal import Point, ShiftedVector


class TestPointFlatten:
    """Tests for Point.flatten()."""

    def test_flatten_returns_scalar(self):
        """flatten() on Point returns Scalar."""
        from vassi.postural_features.expressions.temporal import Scalar

        coords = Point("pose", 3)
        flat = coords.flatten()
        assert isinstance(flat, Scalar)

    def test_flatten_compiles(self):
        """Flattened expression compiles successfully."""
        from vassi.postural_features.kernel import Kernel

        coords = Point("pose", 2)
        flat = coords.flatten()
        kernel = flat.compile()
        assert isinstance(kernel, Kernel)
        assert kernel.num_features == 4  # 2 points * 2 components
        assert kernel.dimensionality == 1  # Scalar output

    def test_flatten_execution(self):
        """Flatten correctly interleaves x and y components."""
        coords = Point("pose", 2)
        flat = coords.flatten()
        kernel = flat.compile()

        # Input: 2 points: (1, 2), (3, 4)
        pose_data = np.array([[[1.0, 2.0], [3.0, 4.0]]])  # T=1, N=2, D=2
        inputs = InputData().add("pose", pose_data)

        result = kernel.compute(inputs)
        # Expected: [x0, y0, x1, y1] = [1, 2, 3, 4]
        assert result.shape == (1, 4, 1)
        expected = np.array([[[1.0], [2.0], [3.0], [4.0]]])
        assert_array_almost_equal(result, expected)

    def test_flatten_multi_timestep(self):
        """Flatten works correctly across multiple timesteps."""
        coords = Point("pose", 2)
        flat = coords.flatten()
        kernel = flat.compile()

        # Two timesteps
        pose_data = np.array(
            [
                [[1.0, 2.0], [3.0, 4.0]],  # t=0
                [[5.0, 6.0], [7.0, 8.0]],  # t=1
            ]
        )
        inputs = InputData().add("pose", pose_data)

        result = kernel.compute(inputs)
        assert result.shape == (2, 4, 1)
        expected = np.array(
            [
                [[1.0], [2.0], [3.0], [4.0]],  # t=0
                [[5.0], [6.0], [7.0], [8.0]],  # t=1
            ]
        )
        assert_array_almost_equal(result, expected)


class TestShiftedPointFlatten:
    """Tests for ShiftedPoint.flatten()."""

    def test_flatten_returns_shifted_scalar(self):
        """flatten() on ShiftedPoint returns ShiftedScalar."""
        from vassi.postural_features.expressions.temporal import ShiftedScalar

        coords = Point("pose", 2)
        shifted = coords.shift([-1], cross=False)
        flat = shifted.flatten()
        assert isinstance(flat, ShiftedScalar)

    def test_flatten_compiles(self):
        """ShiftedPoint.flatten() compiles successfully."""
        from vassi.postural_features.kernel import Kernel

        coords = Point("pose", 2)
        shifted = coords.shift([-1], cross=False)
        flat = shifted.flatten()
        kernel = flat.compile()
        assert isinstance(kernel, Kernel)
        assert kernel.num_features == 4  # 2 points * 2 components


class TestVectorFlatten:
    """Tests for Vector.flatten()."""

    def test_flatten_returns_scalar(self):
        """flatten() on Vector returns Scalar."""
        from vassi.postural_features.expressions.temporal import Scalar

        p1 = Point("a", 2)
        p2 = Point("b", 2)
        vec = p1.to(p2, cross=False)
        flat = vec.flatten()
        assert isinstance(flat, Scalar)

    def test_flatten_execution(self):
        """Vector.flatten() correctly flattens displacement vectors."""
        p1 = Point("a", 2)
        p2 = Point("b", 2)
        vec = p1.to(p2, cross=False)
        flat = vec.flatten()
        kernel = flat.compile()

        # Points: a=(0,0), (0,0); b=(1,2), (3,4)
        # Displacements: (1,2), (3,4)
        # Flattened: [1, 2, 3, 4]
        a_data = np.array([[[0.0, 0.0], [0.0, 0.0]]])
        b_data = np.array([[[1.0, 2.0], [3.0, 4.0]]])
        inputs = InputData().add("a", a_data).add("b", b_data)

        result = kernel.compute(inputs)
        assert result.shape == (1, 4, 1)
        expected = np.array([[[1.0], [2.0], [3.0], [4.0]]])
        assert_array_almost_equal(result, expected)


class TestShiftedVectorFlatten:
    """Tests for ShiftedVector.flatten()."""

    def test_flatten_returns_shifted_scalar(self):
        """flatten() on ShiftedVector returns ShiftedScalar."""
        from vassi.postural_features.expressions.temporal import ShiftedScalar

        coords = Point("pose", 2)
        shifted = coords.shift([-1], cross=False)
        vec = shifted.to(coords, cross=False)
        assert isinstance(vec, ShiftedVector)
        flat = vec.flatten()
        assert isinstance(flat, ShiftedScalar)


class TestStaticPointFlatten:
    """Tests for StaticPoint.flatten()."""

    def test_flatten_returns_static_scalar(self):
        """flatten() on StaticPoint returns StaticScalar."""
        from vassi.postural_features.expressions.static import StaticScalar

        ref = StaticPoint("ref", 2)
        flat = ref.flatten()
        assert isinstance(flat, StaticScalar)

    def test_flatten_execution(self):
        """StaticPoint.flatten() correctly flattens static coordinates."""
        from vassi.postural_features.kernel import StaticKernel

        ref = StaticPoint("ref", 2)
        flat = ref.flatten()
        kernel = flat.compile()
        assert isinstance(kernel, StaticKernel)
        assert kernel.num_features == 4  # 2 points * 2 components

        # Input: 2 static points: (1, 2), (3, 4)
        ref_data = np.array([[1.0, 2.0], [3.0, 4.0]])  # N=2, D=2
        inputs = InputData().add_static("ref", ref_data)

        result = kernel.compute(inputs)
        # Expected: [x0, y0, x1, y1] = [1, 2, 3, 4]
        assert result.shape == (4, 1)
        expected = np.array([[1.0], [2.0], [3.0], [4.0]])
        assert_array_almost_equal(result, expected)


class TestStaticVectorFlatten:
    """Tests for StaticVector.flatten()."""

    def test_flatten_returns_static_scalar(self):
        """flatten() on StaticVector returns StaticScalar."""
        from vassi.postural_features.expressions.static import StaticScalar

        p1 = StaticPoint("a", 2)
        p2 = StaticPoint("b", 2)
        vec = p1.to(p2, cross=False)
        assert isinstance(vec, StaticVector)
        flat = vec.flatten()
        assert isinstance(flat, StaticScalar)
