"""Tests for absolute() method on Scalar types."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vassi.postural_features import InputData, validate_config_str
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar, ShiftedScalar


class TestScalarAbsoluteBasic:
    """Test basic absolute() functionality on Scalar."""

    def test_absolute_all(self):
        """absolute(None) applies abs to all components."""
        # Use single source with select to avoid ordering issues
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()  # 4 scalars (2 vectors × 2 components)
        abs_all = flattened.absolute()

        # T=1, N=4 points: p1=(0,0), p1=(5,5), p2=(10,-3), p2=(2,8)
        data = np.array([[[0.0, 0.0], [5.0, 5.0], [10.0, -3.0], [2.0, 8.0]]])
        inputs = InputData().add("coords", data)

        kernel = abs_all.compile()
        result = kernel.compute(inputs)

        # Displacements: (0,0)->(10,-3)=[10,-3], (5,5)->(2,8)=[-3,3]
        # Flattened: [10, -3, -3, 3]
        # After abs: [10, 3, 3, 3]
        assert result.shape == (1, 4, 1)
        assert_allclose(result[0, :, 0], [10.0, 3.0, 3.0, 3.0])

    def test_absolute_selective(self):
        """absolute(indices) applies abs only to specified indices."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()
        abs_selective = flattened.absolute([1, 2])

        data = np.array([[[0.0, 0.0], [5.0, 5.0], [10.0, -3.0], [2.0, 8.0]]])
        inputs = InputData().add("coords", data)

        result = abs_selective.compile().compute(inputs)

        # Flattened: [10, -3, -3, 3]
        # After selective abs (indices 1, 2): [10, 3, 3, 3]
        assert result.shape == (1, 4, 1)
        assert_allclose(result[0, :, 0], [10.0, 3.0, 3.0, 3.0])

    def test_absolute_single_index(self):
        """absolute([i]) applies abs to a single index."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()
        abs_single = flattened.absolute([1])

        data = np.array([[[0.0, 0.0], [5.0, 5.0], [10.0, -3.0], [2.0, 8.0]]])
        inputs = InputData().add("coords", data)

        result = abs_single.compile().compute(inputs)

        # Flattened: [10, -3, -3, 3]
        # After abs at index 1: [10, 3, -3, 3]
        assert result.shape == (1, 4, 1)
        assert_allclose(result[0, :, 0], [10.0, 3.0, -3.0, 3.0])

    def test_absolute_empty_indices_noop(self):
        """absolute([]) is a no-op."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()
        abs_empty = flattened.absolute([])

        data = np.array([[[0.0, 0.0], [5.0, 5.0], [10.0, -3.0], [2.0, 8.0]]])
        inputs = InputData().add("coords", data)

        result = abs_empty.compile().compute(inputs)

        # Unchanged: [10, -3, -3, 3]
        assert result.shape == (1, 4, 1)
        assert_allclose(result[0, :, 0], [10.0, -3.0, -3.0, 3.0])


class TestScalarAbsoluteEdgeCases:
    """Test IEEE 754 edge cases for absolute()."""

    def test_absolute_negative_zero(self):
        """abs(-0.0) returns +0.0."""
        # Use Point to provide temporal context for constant
        coords = Point("p", 1)
        neg_zero = StaticScalar.constant([-0.0])
        result_expr = coords.flatten().add(neg_zero, cross=False).absolute()

        data = np.array([[[0.0, 0.0]]])
        inputs = InputData().add("p", data)

        result = result_expr.compile().compute(inputs)

        # [0, 0] + (-0.0) -> [0, 0], abs -> [0, 0]
        # Check first value
        assert result[0, 0, 0] == 0.0
        # Check it's positive zero
        assert not math.copysign(1.0, result[0, 0, 0]) < 0

    def test_absolute_nan_preserved(self):
        """abs(NaN) returns NaN."""
        coords = Point("p", 1)
        nan_const = StaticScalar.constant([float("nan")])
        result_expr = coords.flatten().add(nan_const, cross=False).absolute()

        data = np.array([[[0.0, 0.0]]])
        inputs = InputData().add("p", data)

        result = result_expr.compile().compute(inputs)

        # 0.0 + NaN = NaN, abs(NaN) = NaN
        assert np.isnan(result[0, 0, 0])

    def test_absolute_infinity(self):
        """abs(±∞) returns +∞."""
        coords = Point("p", 1)

        # Test negative infinity
        neg_inf = StaticScalar.constant([float("-inf")])
        result_expr = coords.flatten().add(neg_inf, cross=False).absolute()

        data = np.array([[[0.0, 0.0]]])
        inputs = InputData().add("p", data)

        result = result_expr.compile().compute(inputs)
        # 0.0 + (-inf) = -inf, abs(-inf) = inf
        assert result[0, 0, 0] == float("inf")


class TestScalarAbsoluteMultiTimestep:
    """Test absolute() across multiple timesteps."""

    def test_multi_timestep(self):
        """Absolute value is computed correctly for each timestep."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()
        abs_all = flattened.absolute()

        # 3 timesteps
        data = np.array(
            [
                [[0.0, 0.0], [5.0, 5.0], [10.0, -3.0], [2.0, 8.0]],  # t=0
                [[1.0, 1.0], [6.0, 6.0], [-5.0, 4.0], [3.0, -2.0]],  # t=1
                [[2.0, 2.0], [7.0, 7.0], [0.0, 0.0], [10.0, 10.0]],  # t=2
            ]
        )
        inputs = InputData().add("coords", data)

        result = abs_all.compile().compute(inputs)

        assert result.shape == (3, 4, 1)

        # t=0: displacements [10,-3], [-3,3] -> flattened [10,-3,-3,3] -> abs [10,3,3,3]
        assert_allclose(result[0, :, 0], [10.0, 3.0, 3.0, 3.0])

        # t=1: displacements [-6,3], [-3,-8] -> flattened [-6,3,-3,-8] -> abs [6,3,3,8]
        assert_allclose(result[1, :, 0], [6.0, 3.0, 3.0, 8.0])

        # t=2: displacements [-2,-2], [3,3] -> flattened [-2,-2,3,3] -> abs [2,2,3,3]
        assert_allclose(result[2, :, 0], [2.0, 2.0, 3.0, 3.0])


class TestScalarAbsoluteChained:
    """Test chained absolute operations."""

    def test_chained_absolute(self):
        """Chained absolute operations work correctly."""
        coords = Point("coords", 2)
        p1 = coords.select([0])
        p2 = coords.select([1])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()

        # Chain: abs(abs(x)) = abs(x)
        chained = flattened.absolute().absolute()

        data = np.array([[[0.0, 0.0], [-5.0, -3.0]]])
        inputs = InputData().add("coords", data)

        result = chained.compile().compute(inputs)

        # abs(abs([-5, -3])) = abs([5, 3]) = [5, 3]
        assert_allclose(result[0, :, 0], [5.0, 3.0])

    def test_absolute_then_arithmetic(self):
        """Absolute followed by arithmetic operations."""
        coords = Point("coords", 2)
        p1 = coords.select([0])
        p2 = coords.select([1])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()

        # abs(x) * 2
        result_expr = flattened.absolute().multiply(2.0)

        data = np.array([[[0.0, 0.0], [-5.0, 3.0]]])
        inputs = InputData().add("coords", data)

        result = result_expr.compile().compute(inputs)

        # abs([-5, 3]) * 2 = [5, 3] * 2 = [10, 6]
        assert_allclose(result[0, :, 0], [10.0, 6.0])


class TestScalarAbsoluteKContext:
    """Test absolute() with K-context transformations."""

    def test_absolute_after_flatten(self):
        """Absolute after flatten with multiple points."""
        coords = Point("coords", 6)
        p1 = coords.select([0, 1, 2])
        p2 = coords.select([3, 4, 5])
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()  # 6 components
        abs_all = flattened.absolute()

        data = np.array(
            [[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [-1.0, 1.0], [3.0, -2.0], [0.0, 5.0]]]
        )
        inputs = InputData().add("coords", data)

        result = abs_all.compile().compute(inputs)

        # Displacements: [-1, 1], [2, -3], [-2, 3]
        # Flattened: [-1, 1, 2, -3, -2, 3]
        # After abs: [1, 1, 2, 3, 2, 3]
        assert result.shape == (1, 6, 1)
        assert_allclose(result[0, :, 0], [1.0, 1.0, 2.0, 3.0, 2.0, 3.0])

    def test_absolute_after_concatenate(self):
        """Absolute after concatenating scalars."""
        coords = Point("coords", 3)
        p1 = coords.select([0])
        p2 = coords.select([1])
        target = coords.select([2])

        d1 = p1.to(target, cross=False).flatten()  # 2 components
        d2 = p2.to(target, cross=False).flatten()  # 2 components
        combined = d1.concatenate(d2)  # 4 components
        abs_all = combined.absolute()

        data = np.array([[[0.0, 0.0], [5.0, 5.0], [-3.0, 2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_all.compile().compute(inputs)

        # d1 = [-3, 2], d2 = [-8, -3]
        # concatenated: [-3, 2, -8, -3]
        # after abs: [3, 2, 8, 3]
        assert result.shape == (1, 4, 1)
        assert_allclose(result[0, :, 0], [3.0, 2.0, 8.0, 3.0])

    def test_absolute_after_cross_product(self):
        """Absolute after cross-product flatten."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=True)  # 4 vectors (2×2)
        flattened = vec.flatten()  # 8 scalars
        abs_all = flattened.absolute()

        data = np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [-3.0, 4.0]]])
        inputs = InputData().add("coords", data)

        result = abs_all.compile().compute(inputs)

        # Cross produces 4 vectors:
        # p1[0] -> p2[0]: [2, -1]
        # p1[0] -> p2[1]: [-3, 4]
        # p1[1] -> p2[0]: [1, -2]
        # p1[1] -> p2[1]: [-4, 3]
        # Flattened: [2, -1, -3, 4, 1, -2, -4, 3]
        # After abs: [2, 1, 3, 4, 1, 2, 4, 3]
        assert result.shape == (1, 8, 1)
        assert_allclose(result[0, :, 0], [2.0, 1.0, 3.0, 4.0, 1.0, 2.0, 4.0, 3.0])


class TestScalarAbsoluteErrors:
    """Test error handling for absolute()."""

    def test_out_of_bounds_index(self):
        """Out of bounds index raises ValueError."""
        coords = Point("coords", 2)
        vec = coords.select([0]).to(coords.select([1]), cross=False)
        flattened = vec.flatten()  # 2 components

        with pytest.raises(ValueError):
            _ = flattened.absolute([0, 2])  # Index 2 is out of bounds


class TestShiftedScalarAbsolute:
    """Test absolute() on ShiftedScalar."""

    def test_shifted_absolute_preserves_shift(self):
        """Absolute on shifted scalar preserves shift state."""
        p = Point("p", 2)
        shifted = p.shift([-1], cross=False)
        # Use shifted.to(p) to get velocity
        vec = shifted.to(p, cross=False)
        speed = vec.magnitude()  # ShiftedScalar

        # Multiply by -1 to get negative values, then absolute
        neg_speed = speed.multiply(-1.0)
        abs_speed = neg_speed.absolute()

        # Should still be ShiftedScalar (requires finalize)
        assert isinstance(abs_speed, ShiftedScalar)
        finalized = abs_speed.finalize_shift("edge")

        data = np.array(
            [
                [[0.0, 0.0], [10.0, 0.0]],  # t=0
                [[1.0, 0.0], [11.0, 0.0]],  # t=1
                [[3.0, 0.0], [13.0, 0.0]],  # t=2
            ]
        )
        inputs = InputData().add("p", data)

        result = finalized.compile().compute(inputs)

        assert result.shape == (3, 2, 1)
        # t=0: edge fill from t=1
        # t=1: speed = 1.0 for both points
        # t=2: speed = 2.0 for both points
        assert_allclose(result[1, :, 0], [1.0, 1.0])
        assert_allclose(result[2, :, 0], [2.0, 2.0])


class TestStaticScalarAbsolute:
    """Test absolute() on StaticScalar."""

    def test_static_absolute_all(self):
        """Static scalar absolute applies to all components."""
        sp = StaticPoint("sp", 3)
        p1 = sp.select([0])
        p2 = sp.select([1])
        target = sp.select([2])

        d1 = p1.to(target, cross=False).flatten()  # 2 components
        d2 = p2.to(target, cross=False).flatten()  # 2 components
        combined = d1.concatenate(d2)  # 4 components
        abs_all = combined.absolute()

        data = np.array([[0.0, 0.0], [5.0, 5.0], [-3.0, 2.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_all.compile().compute(inputs)

        # Displacements: d1 = [-3, 2], d2 = [-8, -3]
        # Concatenated: [-3, 2, -8, -3]
        # After abs: [3, 2, 8, 3]
        assert result.shape == (4, 1)
        assert_allclose(result[:, 0], [3.0, 2.0, 8.0, 3.0])

    def test_static_absolute_selective(self):
        """Static scalar selective absolute."""
        sp = StaticPoint("sp", 3)
        p1 = sp.select([0])
        p2 = sp.select([1])
        target = sp.select([2])

        d1 = p1.to(target, cross=False).flatten()
        d2 = p2.to(target, cross=False).flatten()
        combined = d1.concatenate(d2)
        abs_selective = combined.absolute([0, 2])  # Only indices 0 and 2

        data = np.array([[0.0, 0.0], [5.0, 5.0], [-3.0, 2.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_selective.compile().compute(inputs)

        # Concatenated: [-3, 2, -8, -3]
        # After selective abs (indices 0, 2): [3, 2, 8, -3]
        assert result.shape == (4, 1)
        assert_allclose(result[:, 0], [3.0, 2.0, 8.0, -3.0])

    def test_static_absolute_single_index(self):
        """Static scalar absolute with single index."""
        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        flattened = vec.flatten()  # 2 components
        abs_single = flattened.absolute([0])  # Only index 0

        data = np.array([[0.0, 0.0], [-5.0, -3.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_single.compile().compute(inputs)

        # Flattened: [-5, -3]
        # After abs at index 0: [5, -3]
        assert result.shape == (2, 1)
        assert_allclose(result[:, 0], [5.0, -3.0])

    def test_static_absolute_empty_indices_noop(self):
        """Static scalar absolute with empty indices is a no-op."""
        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        flattened = vec.flatten()
        abs_empty = flattened.absolute([])

        data = np.array([[0.0, 0.0], [-5.0, -3.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_empty.compile().compute(inputs)

        # Unchanged: [-5, -3]
        assert result.shape == (2, 1)
        assert_allclose(result[:, 0], [-5.0, -3.0])

    def test_static_absolute_chained(self):
        """Chained absolute on static scalar."""
        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        flattened = vec.flatten()
        chained = flattened.absolute().absolute()

        data = np.array([[0.0, 0.0], [-5.0, -3.0]])
        inputs = InputData().add_static("sp", data)

        result = chained.compile().compute(inputs)

        # abs(abs([-5, -3])) = [5, 3]
        assert result.shape == (2, 1)
        assert_allclose(result[:, 0], [5.0, 3.0])

    def test_static_absolute_then_arithmetic(self):
        """Static scalar absolute followed by arithmetic."""
        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        flattened = vec.flatten()
        result_expr = flattened.absolute().multiply(2.0)

        data = np.array([[0.0, 0.0], [-5.0, 3.0]])
        inputs = InputData().add_static("sp", data)

        result = result_expr.compile().compute(inputs)

        # abs([-5, 3]) * 2 = [5, 3] * 2 = [10, 6]
        assert result.shape == (2, 1)
        assert_allclose(result[:, 0], [10.0, 6.0])

    def test_static_absolute_constant(self):
        """Static scalar constant with absolute."""
        const = StaticScalar.constant([-42.0])
        abs_const = const.absolute()

        # StaticScalar needs no temporal data
        inputs = InputData()

        result = abs_const.compile().compute(inputs)

        assert result.shape == (1, 1)
        assert_allclose(result[0, 0], 42.0)

    def test_static_absolute_out_of_bounds(self):
        """Static scalar absolute with out of bounds index raises error."""
        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        flattened = vec.flatten()  # 2 components

        with pytest.raises(ValueError):
            _ = flattened.absolute([0, 2])  # Index 2 is out of bounds

    def test_static_absolute_cross_product(self):
        """Static scalar absolute after cross-product."""
        sp = StaticPoint("sp", 4)
        p1 = sp.select([0, 1])
        p2 = sp.select([2, 3])
        vec = p1.to(p2, cross=True)  # 4 vectors (2×2)
        flattened = vec.flatten()  # 8 scalars
        abs_all = flattened.absolute()

        data = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, -1.0], [-3.0, 4.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_all.compile().compute(inputs)

        # Cross produces 4 vectors:
        # p1[0] -> p2[0]: [2, -1]
        # p1[0] -> p2[1]: [-3, 4]
        # p1[1] -> p2[0]: [1, -2]
        # p1[1] -> p2[1]: [-4, 3]
        # Flattened: [2, -1, -3, 4, 1, -2, -4, 3]
        # After abs: [2, 1, 3, 4, 1, 2, 4, 3]
        assert result.shape == (8, 1)
        assert_allclose(result[:, 0], [2.0, 1.0, 3.0, 4.0, 1.0, 2.0, 4.0, 3.0])


class TestVectorAbsoluteDim0:
    """Test absolute(dim=0) on Vector/ShiftedVector, the K axis."""

    def test_vector_abs_dim0_all(self):
        """absolute(dim=0) on Vector applies fabs to both components for all K."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)  # 2 vectors
        abs_vec = vec.absolute()  # default dim=0, indices=None

        data = np.array([[[0.0, 0.0], [1.0, 1.0], [-3.0, 5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_vec.compile().compute(inputs)
        # vec[0] = (-3, 5), vec[1] = (3, -3)
        # abs all K: |(-3,5)| -> (3,5), |(3,-3)| -> (3,3)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [3.0, 5.0])
        assert_allclose(result[0, 1, :], [3.0, 3.0])

    def test_vector_abs_dim0_selective(self):
        """absolute([0], dim=0) applies fabs only to K=0."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        abs_vec = vec.absolute([0], dim=0)

        data = np.array([[[0.0, 0.0], [1.0, 1.0], [-3.0, 5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_vec.compile().compute(inputs)
        # vec[0] = (-3, 5), vec[1] = (3, -3)
        # selective K=0: abs((-3,5)) -> (3,5), K=1 unchanged: (3,-3)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [3.0, 5.0])
        assert_allclose(result[0, 1, :], [3.0, -3.0])


class TestVectorAbsoluteDim1:
    """Test absolute(dim=1) on Vector, the D axis (spatial components)."""

    def test_vector_abs_dim1_x_only(self):
        """absolute([0], dim=1) applies fabs to x component only."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        abs_vec = vec.absolute([0], dim=1)

        data = np.array([[[0.0, 0.0], [1.0, 1.0], [-3.0, 5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_vec.compile().compute(inputs)
        # vec[0] = (-3, 5), vec[1] = (3, -3)
        # abs x only: (|-3|, 5)=(3, 5), (|3|, -3)=(3, -3)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [3.0, 5.0])
        assert_allclose(result[0, 1, :], [3.0, -3.0])

    def test_vector_abs_dim1_y_only(self):
        """absolute([1], dim=1) applies fabs to y component only."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        abs_vec = vec.absolute([1], dim=1)

        data = np.array([[[0.0, 0.0], [1.0, 1.0], [-3.0, 5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_vec.compile().compute(inputs)
        # vec[0] = (-3, 5), vec[1] = (3, -3)
        # abs y only: (-3, |5|)=(-3, 5), (3, |-3|)=(3, 3)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [-3.0, 5.0])
        assert_allclose(result[0, 1, :], [3.0, 3.0])

    def test_vector_abs_dim1_both(self):
        """absolute(dim=1) with no indices applies fabs to both components."""
        coords = Point("coords", 4)
        p1 = coords.select([0, 1])
        p2 = coords.select([2, 3])
        vec = p1.to(p2, cross=False)
        abs_vec = vec.absolute(dim=1)

        data = np.array([[[0.0, 0.0], [1.0, 1.0], [-3.0, 5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_vec.compile().compute(inputs)
        # vec[0] = (-3, 5), vec[1] = (3, -3)
        # abs both: (3, 5), (3, 3)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [3.0, 5.0])
        assert_allclose(result[0, 1, :], [3.0, 3.0])


class TestPointAbsolute:
    """Test absolute() on Point types."""

    def test_point_abs_dim0_all(self):
        """absolute(dim=0) on Point applies fabs to all features."""
        coords = Point("coords", 2)
        abs_pt = coords.absolute()  # default dim=0

        data = np.array([[[-3.0, 5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_pt.compile().compute(inputs)
        # abs all K: (3,5), (4,2)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [3.0, 5.0])
        assert_allclose(result[0, 1, :], [4.0, 2.0])

    def test_point_abs_dim1_x_only(self):
        """absolute([0], dim=1) on Point applies fabs to x component."""
        coords = Point("coords", 2)
        abs_pt = coords.absolute([0], dim=1)

        data = np.array([[[-3.0, -5.0], [4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_pt.compile().compute(inputs)
        # abs x only: (3, -5), (4, -2)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [3.0, -5.0])
        assert_allclose(result[0, 1, :], [4.0, -2.0])

    def test_point_abs_dim0_selective(self):
        """absolute([1], dim=0) on Point applies fabs to K=1 only."""
        coords = Point("coords", 2)
        abs_pt = coords.absolute([1], dim=0)

        data = np.array([[[-3.0, -5.0], [-4.0, -2.0]]])
        inputs = InputData().add("coords", data)

        result = abs_pt.compile().compute(inputs)
        # K=0 unchanged: (-3, -5), K=1 abs: (4, 2)
        assert result.shape == (1, 2, 2)
        assert_allclose(result[0, 0, :], [-3.0, -5.0])
        assert_allclose(result[0, 1, :], [4.0, 2.0])


class TestAbsoluteErrors:
    """Test error handling for absolute() with dim parameter."""

    def test_dim1_on_scalar_raises(self):
        """dim=1 on Scalar raises ValueError."""
        coords = Point("coords", 2)
        vec = coords.select([0]).to(coords.select([1]), cross=False)
        flattened = vec.flatten()

        with pytest.raises(
            ValueError, match="dim=1 selects x or y, which a scalar does not have"
        ):
            _ = flattened.absolute(dim=1)

    def test_a_negative_index_reads_the_same_in_python_and_in_a_config(self):
        """A negative index is out of bounds, as it is for select()."""
        message = "absolute index -1 is out of bounds for cardinality 3"
        with pytest.raises(ValueError, match=message):
            _ = Scalar("s", 3).absolute([-1])
        source = (
            "from vassi.postural_features.expressions.temporal import Scalar\n"
            'Scalar("s", 3).absolute([-1]).compile()\n'
        )
        with pytest.raises(ValueError, match=message):
            _ = validate_config_str(source)

    def test_dim2_raises(self):
        """dim>=2 raises ValueError."""
        coords = Point("coords", 2)
        vec = coords.select([0]).to(coords.select([1]), cross=False)

        with pytest.raises(ValueError):
            _ = vec.absolute(dim=2)

    def test_dim1_index_oob(self):
        """dim=1 with index >= 2 raises ValueError."""
        coords = Point("coords", 2)
        vec = coords.select([0]).to(coords.select([1]), cross=False)

        with pytest.raises(ValueError):
            _ = vec.absolute([2], dim=1)


class TestStaticVectorAbsolute:
    """Test absolute() on StaticVector."""

    def test_static_vector_abs_dim0(self):
        """absolute(dim=0) on StaticVector."""
        from vassi.postural_features.expressions.static import StaticPoint

        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        abs_vec = vec.absolute()

        data = np.array([[0.0, 0.0], [-3.0, -5.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_vec.compile().compute(inputs)
        # vec = (-3, -5), abs -> (3, 5)
        assert result.shape == (1, 2)
        assert_allclose(result[0, :], [3.0, 5.0])

    def test_static_vector_abs_dim1_y_only(self):
        """absolute([1], dim=1) on StaticVector applies fabs to y only."""
        from vassi.postural_features.expressions.static import StaticPoint

        sp = StaticPoint("sp", 2)
        vec = sp.select([0]).to(sp.select([1]), cross=False)
        abs_vec = vec.absolute([1], dim=1)

        data = np.array([[0.0, 0.0], [-3.0, -5.0]])
        inputs = InputData().add_static("sp", data)

        result = abs_vec.compile().compute(inputs)
        # vec = (-3, -5), abs y only -> (-3, 5)
        assert result.shape == (1, 2)
        assert_allclose(result[0, :], [-3.0, 5.0])


class TestLargeCardinality:
    """Test absolute() with large cardinality."""

    def test_large_cardinality(self):
        """Absolute works correctly with many features."""
        n_points = 100
        coords = Point("coords", n_points * 2)
        p1 = coords.select(list(range(n_points)))
        p2 = coords.select(list(range(n_points, n_points * 2)))
        vec = p1.to(p2, cross=False)
        flattened = vec.flatten()  # 200 components
        abs_all = flattened.absolute()

        # Create data where half the components will be negative
        coords_data = np.zeros((1, n_points * 2, 2))
        for i in range(n_points):
            coords_data[0, i, 0] = float(i)
            coords_data[0, i, 1] = float(i)
            coords_data[0, n_points + i, 0] = float(i) + (1.0 if i % 2 == 0 else -1.0)
            coords_data[0, n_points + i, 1] = float(i) + (-1.0 if i % 2 == 0 else 1.0)

        inputs = InputData().add("coords", coords_data)

        result = abs_all.compile().compute(inputs)

        assert result.shape == (1, 200, 1)
        # All values should be positive
        assert np.all(result >= 0.0)
        # All values should be 1.0 (the absolute difference)
        assert_allclose(result[0, :, 0], np.ones(200))
