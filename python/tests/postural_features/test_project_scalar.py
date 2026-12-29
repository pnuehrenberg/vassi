"""Tests for project_scalar operation."""

import numpy as np
from numpy.testing import assert_allclose

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.expressions.temporal import Point, Scalar, ShiftedScalar


class TestProjectScalarBasic:
    """Test basic project_scalar functionality."""

    def test_basic_projection(self) -> None:
        """Project (3,4) onto (1,0) should give coefficient 3."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (1, 0)
        coeff = target.project_scalar(onto, cross=False)

        kernel = coeff.compile()
        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 1, 1)
        assert_allclose(result[0, 0, 0], 3.0, rtol=1e-10)

    def test_perpendicular_vectors(self) -> None:
        """Projecting perpendicular vectors should give 0."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (1, 0)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (0, 1)
        coeff = target.project_scalar(onto, cross=False)

        kernel = coeff.compile()
        data = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert_allclose(result[0, 0, 0], 0.0, atol=1e-10)

    def test_onto_zero_vector(self) -> None:
        """Projecting onto a zero-length vector divides 0 by 0, giving NaN."""
        coords = Point("p", 2)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([0]), cross=False)  # (0, 0)
        coeff = target.project_scalar(onto, cross=False)

        kernel = coeff.compile()
        data = np.array([[[0.0, 0.0], [3.0, 4.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert np.isnan(result[0, 0, 0])

    def test_returns_scalar(self) -> None:
        """project_scalar should return a Scalar type."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)
        onto = coords.select([0]).to(coords.select([2]), cross=False)
        coeff = target.project_scalar(onto, cross=False)

        assert isinstance(coeff, Scalar)


class TestProjectScalarCrossMode:
    """Test cross mode for project_scalar."""

    def test_cross_mode_cardinality(self) -> None:
        """Cross mode should produce N*M features."""
        coords = Point("p", 4)
        target = coords.select([0, 0]).to(
            coords.select([1, 2]), cross=False
        )  # 2 vectors
        onto = coords.select([0, 0]).to(coords.select([2, 3]), cross=False)  # 2 vectors
        coeff = target.project_scalar(onto, cross=True)

        kernel = coeff.compile()
        assert kernel.num_features == 4  # 2 x 2

    def test_cross_mode_values(self) -> None:
        """Verify cross mode computes all pairwise projections."""
        coords = Point("p", 4)
        # targets: (3,4), (1,0)
        target = coords.select([0, 0]).to(coords.select([1, 2]), cross=False)
        # onto: (1,0), (0,1)
        onto = coords.select([0, 0]).to(coords.select([2, 3]), cross=False)
        coeff = target.project_scalar(onto, cross=True)

        kernel = coeff.compile()
        # Points: 0=(0,0), 1=(3,4), 2=(1,0), 3=(0,1)
        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 4, 1)
        # k=0: (3,4) onto (1,0) -> 3
        assert_allclose(result[0, 0, 0], 3.0, rtol=1e-10)
        # k=1: (3,4) onto (0,1) -> 4
        assert_allclose(result[0, 1, 0], 4.0, rtol=1e-10)
        # k=2: (1,0) onto (1,0) -> 1
        assert_allclose(result[0, 2, 0], 1.0, rtol=1e-10)
        # k=3: (1,0) onto (0,1) -> 0
        assert_allclose(result[0, 3, 0], 0.0, atol=1e-10)


class TestShiftedVectorProjectScalar:
    """Test project_scalar on ShiftedVector."""

    def test_shifted_returns_shifted_scalar(self) -> None:
        """ShiftedVector.project_scalar should return ShiftedScalar."""
        coords = Point("p", 3)
        current = coords.select([0])
        shifted = current.shift([-1], cross=False)
        target = shifted.to(
            current, cross=False
        )  # ShiftedVector (from shifted to current)
        onto = coords.select([0]).to(coords.select([1]), cross=False)  # Vector

        coeff = target.project_scalar(onto, cross=False)
        assert isinstance(coeff, ShiftedScalar)

    def test_shifted_execution(self) -> None:
        """ShiftedVector.project_scalar should compute correctly."""
        coords = Point("p", 3)
        current = coords.select([0])
        shifted = current.shift([-1], cross=False)
        target = shifted.to(current, cross=False)  # displacement from prev to current
        # Use a constant reference direction by computing from fixed static-like points
        onto = coords.select([1]).to(coords.select([2]), cross=False)

        coeff = target.project_scalar(onto, cross=False)
        finalized = coeff.finalize_shift("edge")
        kernel = finalized.compile()

        # Point 0: moving along x-axis, Point 1,2: constant at origin and (1,0)
        data = np.array(
            [
                [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]],  # t=0
                [[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]],  # t=1
                [[4.0, 0.0], [0.0, 0.0], [1.0, 0.0]],  # t=2
            ]
        )
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        # t=1: displacement = current(2,0) - prev(0,0) = (2,0)
        #      onto = p2(1,0) - p1(0,0) = (1,0)
        #      projection = 2.0
        assert_allclose(result[1, 0, 0], 2.0, rtol=1e-10)


class TestStaticVectorProjectScalar:
    """Test project_scalar on StaticVector."""

    def test_static_static_returns_static_scalar(self) -> None:
        """StaticVector.project_scalar(StaticVector) should return StaticScalar."""
        static_coords = StaticPoint("ref", 3)
        target = static_coords.select([0]).to(static_coords.select([1]), cross=False)
        onto = static_coords.select([0]).to(static_coords.select([2]), cross=False)

        coeff = target.project_scalar(onto, cross=False)
        assert isinstance(coeff, StaticScalar)

    def test_static_execution(self) -> None:
        """StaticVector.project_scalar should compute correctly."""
        static_coords = StaticPoint("ref", 3)
        target = static_coords.select([0]).to(static_coords.select([1]), cross=False)
        onto = static_coords.select([0]).to(static_coords.select([2]), cross=False)

        coeff = target.project_scalar(onto, cross=False)
        kernel = coeff.compile()

        # (3,4) projected onto (1,0) -> 3
        data = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
        inputs = InputData().add_static("ref", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 1)
        assert_allclose(result[0, 0], 3.0, rtol=1e-10)


class TestProjectScalarVsProject:
    """Test that project_scalar * onto == project (vector projection)."""

    def test_equivalence(self) -> None:
        """project_scalar(target, onto) * onto should equal project(target, onto)."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (1, 0)

        # Method 1: project_scalar * onto
        coeff = target.project_scalar(onto, cross=False)
        scaled = onto.multiply(coeff, cross=False)
        kernel1 = scaled.compile()

        # Method 2: project
        proj = target.project(onto, cross=False)
        kernel2 = proj.compile()

        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)

        result1 = kernel1.compute(inputs)
        result2 = kernel2.compute(inputs)

        # Both should give (3, 0)
        assert_allclose(result1, result2, rtol=1e-10)
