"""Tests for alignment (cosine similarity) operation."""

import numpy as np
from numpy.testing import assert_allclose

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import Point, Scalar


class TestAlignmentBasic:
    """Test basic alignment functionality."""

    def test_parallel_vectors(self) -> None:
        """Parallel vectors → alignment = 1.0."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)  # (6, 8)
        a = v1.alignment(v2, cross=False)

        kernel = a.compile()
        data = np.array([[[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 1, 1)
        assert_allclose(result[0, 0, 0], 1.0, atol=1e-10)

    def test_perpendicular_vectors(self) -> None:
        """Perpendicular vectors → alignment = 0.0."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)  # (1, 0)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)  # (0, 1)
        a = v1.alignment(v2, cross=False)

        kernel = a.compile()
        data = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert_allclose(result[0, 0, 0], 0.0, atol=1e-10)

    def test_anti_parallel_vectors(self) -> None:
        """Anti-parallel vectors → alignment = -1.0."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)  # (1, 0)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)  # (-1, 0)
        a = v1.alignment(v2, cross=False)

        kernel = a.compile()
        data = np.array([[[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert_allclose(result[0, 0, 0], -1.0, atol=1e-10)

    def test_known_angle(self) -> None:
        """(1,0) and (1,1) → cos(45°) = 1/sqrt(2)."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)
        a = v1.alignment(v2, cross=False)

        kernel = a.compile()
        data = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        expected = 1.0 / np.sqrt(2.0)
        assert_allclose(result[0, 0, 0], expected, atol=1e-10)

    def test_returns_scalar(self) -> None:
        """alignment() should return a Scalar type."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)
        a = v1.alignment(v2, cross=False)

        assert isinstance(a, Scalar)


class TestAlignmentEdgeCases:
    """Test edge cases for alignment."""

    def test_zero_vector_returns_nan(self) -> None:
        """A zero-length operand divides 0 by 0, so the cosine is NaN."""
        coords = Point("p", 2)
        v1 = coords.select([0]).to(coords.select([0]), cross=False)  # zero vec
        v2 = coords.select([0]).to(coords.select([1]), cross=False)  # (1, 0)
        a = v1.alignment(v2, cross=False)

        kernel = a.compile()
        data = np.array([[[0.0, 0.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert np.isnan(result[0, 0, 0])


class TestAlignmentProperties:
    """Test mathematical properties of alignment."""

    def test_symmetry(self) -> None:
        """alignment(a, b) == alignment(b, a)."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)  # (1, 0)

        ab = v1.alignment(v2, cross=False)
        ba = v2.alignment(v1, cross=False)

        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)

        result_ab = ab.compile().compute(inputs)
        result_ba = ba.compile().compute(inputs)
        assert_allclose(result_ab, result_ba, atol=1e-10)

    def test_magnitude_independent(self) -> None:
        """Scaling a vector doesn't change alignment."""
        coords = Point("p", 4)
        x_axis = coords.select([0]).to(coords.select([1]), cross=False)  # (1, 0)
        v_short = coords.select([0]).to(coords.select([2]), cross=False)  # (3, 4)
        v_long = coords.select([0]).to(coords.select([3]), cross=False)  # (6, 8)

        a_short = v_short.alignment(x_axis, cross=False)
        a_long = v_long.alignment(x_axis, cross=False)

        data = np.array([[[0.0, 0.0], [1.0, 0.0], [3.0, 4.0], [6.0, 8.0]]])
        inputs = InputData().add("p", data)

        result_short = a_short.compile().compute(inputs)
        result_long = a_long.compile().compute(inputs)
        assert_allclose(result_short, result_long, atol=1e-10)

    def test_bounded(self) -> None:
        """-1 <= alignment <= 1 for any non-zero input."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)
        a = v1.alignment(v2, cross=False)

        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, -2.0]]])
        inputs = InputData().add("p", data)
        result = a.compile().compute(inputs)

        assert result[0, 0, 0] >= -1.0 - 1e-10
        assert result[0, 0, 0] <= 1.0 + 1e-10


class TestAlignmentCrossMode:
    """Test cross mode for alignment."""

    def test_cross_mode_cardinality(self) -> None:
        """Cross mode: 2 x 2 → 4 features."""
        coords = Point("p", 5)
        origins = coords.select([0, 0])
        v1 = origins.to(coords.select([1, 2]), cross=False)  # 2 vectors
        v2 = origins.to(coords.select([3, 4]), cross=False)  # 2 vectors
        a = v1.alignment(v2, cross=True)

        kernel = a.compile()
        assert kernel.num_features == 4

    def test_cross_mode_values(self) -> None:
        """Cross mode produces correct pairwise cosine similarities."""
        coords = Point("p", 4)
        origins = coords.select([0, 0])
        v1 = origins.to(coords.select([1, 2]), cross=False)  # [(3,4), (1,0)]
        v2 = origins.to(coords.select([2, 3]), cross=False)  # [(1,0), (0,1)]
        a = v1.alignment(v2, cross=True)

        kernel = a.compile()
        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 4, 1)
        assert_allclose(result[0, 0, 0], 0.6, atol=1e-10)  # (3,4)·(1,0)/(5*1)
        assert_allclose(result[0, 1, 0], 0.8, atol=1e-10)  # (3,4)·(0,1)/(5*1)
        assert_allclose(result[0, 2, 0], 1.0, atol=1e-10)  # (1,0)·(1,0)/(1*1)
        assert_allclose(result[0, 3, 0], 0.0, atol=1e-10)  # (1,0)·(0,1)/(1*1)


class TestAlignmentNames:
    """Test name generation for alignment."""

    def test_names_start_with_alignment(self) -> None:
        """Feature names should start with 'alignment('."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)
        a = v1.alignment(v2, cross=False)

        names = a.names(depth=None)
        assert len(names) == 1
        assert all(n.startswith("alignment(") for n in names)


class TestAlignmentShiftedVector:
    """Test alignment on ShiftedVector."""

    def test_shifted_alignment_returns_shifted_scalar(self) -> None:
        """ShiftedVector.alignment should return ShiftedScalar."""
        from vassi.postural_features.expressions.temporal import ShiftedScalar

        coords = Point("p", 3)
        current = coords.select([0])
        shifted = current.shift([-1], cross=False)
        target = shifted.to(current, cross=False)
        onto = coords.select([0]).to(coords.select([1]), cross=False)

        a = target.alignment(onto, cross=False)
        assert isinstance(a, ShiftedScalar)


class TestAlignmentStaticVector:
    """Test alignment on StaticVector."""

    def test_static_alignment_execution(self) -> None:
        """StaticVector alignment should compute correctly."""
        sc = StaticPoint("ref", 3)
        v1 = sc.select([0]).to(sc.select([1]), cross=False)  # (1, 0)
        v2 = sc.select([0]).to(sc.select([2]), cross=False)  # (0, 1)

        a = v1.alignment(v2, cross=False)
        kernel = a.compile()

        data = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        inputs = InputData().add_static("ref", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 1)
        assert_allclose(result[0, 0], 0.0, atol=1e-10)

    def test_static_mixed_with_temporal_returns_scalar(self) -> None:
        """StaticVector.alignment(Vector) should return Scalar."""
        sc = StaticPoint("ref", 3)
        tc = Point("p", 3)
        v_static = sc.select([0]).to(sc.select([1]), cross=False)
        v_temporal = tc.select([0]).to(tc.select([2]), cross=False)

        a = v_static.alignment(v_temporal, cross=False)
        assert isinstance(a, Scalar)


class TestAlignmentVaryingData:
    """Test alignment with time-varying data."""

    def test_varying_alignment_over_time(self) -> None:
        """Alignment should vary per timestep."""
        coords = Point("p", 3)
        v1 = coords.select([0]).to(coords.select([1]), cross=False)
        v2 = coords.select([0]).to(coords.select([2]), cross=False)
        a = v1.alignment(v2, cross=False)

        kernel = a.compile()
        data = np.array(
            [
                [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],  # t=0: parallel → 1.0
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],  # t=1: perpendicular → 0.0
                [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]],  # t=2: anti-parallel → -1.0
            ]
        )
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (3, 1, 1)
        assert_allclose(result[0, 0, 0], 1.0, atol=1e-10)
        assert_allclose(result[1, 0, 0], 0.0, atol=1e-10)
        assert_allclose(result[2, 0, 0], -1.0, atol=1e-10)
