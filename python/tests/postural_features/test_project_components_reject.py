"""Tests for project_components and reject operations."""

import numpy as np
from numpy.testing import assert_allclose

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint, StaticVector
from vassi.postural_features.expressions.temporal import Point, ShiftedVector, Vector


class TestProjectComponentsBasic:
    """Test basic project_components functionality."""

    def test_axis_aligned(self) -> None:
        """project_components of (3,4) onto (1,0) -> proj=3, rej=4.

        proj = dot((3,4),(1,0)) / |(1,0)| = 3
        rej  = cross((1,0),(3,4)) / |(1,0)| = (1*4 - 0*3) / 1 = 4
        """
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (1, 0)
        pc = target.project_components(onto, cross=False)

        kernel = pc.compile()
        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        # Output is Vector with x=proj, y=rej (cardinality 1, dim 2)
        assert result.shape == (1, 1, 2)
        assert_allclose(result[0, 0, 0], 3.0, rtol=1e-10)  # proj component
        assert_allclose(result[0, 0, 1], 4.0, rtol=1e-10)  # rej component (signed)

    def test_perpendicular_vectors(self) -> None:
        """project_components of (0,5) onto (1,0) -> proj=0, rej=5.

        proj = dot((0,5),(1,0)) / 1 = 0
        rej  = cross((1,0),(0,5)) / 1 = (1*5 - 0*0) / 1 = 5
        """
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)
        onto = coords.select([0]).to(coords.select([2]), cross=False)
        pc = target.project_components(onto, cross=False)

        kernel = pc.compile()
        data = np.array([[[0.0, 0.0], [0.0, 5.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert_allclose(result[0, 0, 0], 0.0, atol=1e-10)
        assert_allclose(result[0, 0, 1], 5.0, rtol=1e-10)

    def test_returns_vector(self) -> None:
        """project_components should return a Vector type."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)
        onto = coords.select([0]).to(coords.select([2]), cross=False)
        pc = target.project_components(onto, cross=False)

        assert isinstance(pc, Vector)

    def test_names_start_with_project_components(self) -> None:
        """Feature names should start with 'project_components('."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)
        onto = coords.select([0]).to(coords.select([2]), cross=False)
        pc = target.project_components(onto, cross=False)

        names = pc.names(depth=None)
        assert all(n.startswith("project_components(") for n in names)


class TestProjectComponentsCrossMode:
    """Test cross mode for project_components."""

    def test_cross_mode_cardinality(self) -> None:
        """Cross mode should produce N*M features."""
        coords = Point("p", 4)
        target = coords.select([0, 0]).to(
            coords.select([1, 2]), cross=False
        )  # 2 vectors
        onto = coords.select([0, 0]).to(coords.select([2, 3]), cross=False)  # 2 vectors
        pc = target.project_components(onto, cross=True)

        kernel = pc.compile()
        assert kernel.num_features == 4  # 2 x 2


class TestRejectBasic:
    """Test basic reject functionality."""

    def test_axis_aligned(self) -> None:
        """reject of (3,4) from (1,0) should give (0,4)."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (1, 0)
        rej = target.reject(onto, cross=False)

        kernel = rej.compile()
        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 1, 2)
        assert_allclose(result[0, 0, 0], 0.0, atol=1e-10)  # x component
        assert_allclose(result[0, 0, 1], 4.0, rtol=1e-10)  # y component

    def test_parallel_vectors(self) -> None:
        """reject of parallel vector should give zero vector."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (5, 0)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (3, 0)
        rej = target.reject(onto, cross=False)

        kernel = rej.compile()
        data = np.array([[[0.0, 0.0], [5.0, 0.0], [3.0, 0.0]]])
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert_allclose(result[0, 0, 0], 0.0, atol=1e-10)
        assert_allclose(result[0, 0, 1], 0.0, atol=1e-10)

    def test_returns_vector(self) -> None:
        """reject should return a Vector type."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)
        onto = coords.select([0]).to(coords.select([2]), cross=False)
        rej = target.reject(onto, cross=False)

        assert isinstance(rej, Vector)

    def test_names_start_with_reject(self) -> None:
        """Feature names should start with 'reject('."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)
        onto = coords.select([0]).to(coords.select([2]), cross=False)
        rej = target.reject(onto, cross=False)

        names = rej.names(depth=None)
        assert all(n.startswith("reject(") for n in names)


class TestRejectCrossMode:
    """Test cross mode for reject."""

    def test_cross_mode_cardinality(self) -> None:
        """Cross mode should produce N*M features."""
        coords = Point("p", 4)
        target = coords.select([0, 0]).to(coords.select([1, 2]), cross=False)
        onto = coords.select([0, 0]).to(coords.select([2, 3]), cross=False)
        rej = target.reject(onto, cross=True)

        kernel = rej.compile()
        assert kernel.num_features == 4  # 2 x 2


class TestProjectRejectRelationship:
    """Test that project + reject == original vector."""

    def test_project_plus_reject_equals_original(self) -> None:
        """project(v, onto) + reject(v, onto) should equal v."""
        coords = Point("p", 3)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([2]), cross=False)  # (1, 0)

        proj = target.project(onto, cross=False)
        rej = target.reject(onto, cross=False)
        reconstructed = proj.add(rej, cross=False)

        kernel_orig = target.compile()
        kernel_recon = reconstructed.compile()

        data = np.array([[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]])
        inputs = InputData().add("p", data)

        result_orig = kernel_orig.compute(inputs)
        result_recon = kernel_recon.compute(inputs)

        assert_allclose(result_recon, result_orig, rtol=1e-10)


class TestShiftedVectorProjectComponentsReject:
    """Test project_components and reject on ShiftedVector."""

    def test_shifted_project_components_returns_shifted_vector(self) -> None:
        """ShiftedVector.project_components should return ShiftedVector."""
        coords = Point("p", 3)
        current = coords.select([0])
        shifted = current.shift([-1], cross=False)
        target = shifted.to(current, cross=False)
        onto = coords.select([0]).to(coords.select([1]), cross=False)

        pc = target.project_components(onto, cross=False)
        assert isinstance(pc, ShiftedVector)

    def test_shifted_project_components_execution(self) -> None:
        """ShiftedVector.project_components pins the counter-clockwise sign.

        kp0 moves east by 2 per timestamp, so the one-step displacement is
        (2,0). The reference direction kp1 -> kp2 is (0,1), so
        proj = dot((2,0),(0,1)) / |(0,1)| = 0 and
        rej  = cross((0,1),(2,0)) / |(0,1)| = (0*0 - 1*2) / 1 = -2, negative
        because moving east is a clockwise turn from north.
        """
        coords = Point("p", 3)
        current = coords.select([0])
        shifted = current.shift([-1], cross=False)
        target = shifted.to(current, cross=False)
        onto = coords.select([1]).to(coords.select([2]), cross=False)

        pc = target.project_components(onto, cross=False)
        kernel = pc.compile()

        data = np.array(
            [
                [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
                [[2.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
                [[4.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
            ]
        )
        inputs = InputData().add("p", data)
        result = kernel.compute(inputs)

        assert result.shape == (3, 1, 2)
        # t=0 has no earlier timestamp to read, so the shift fills it with NaN.
        assert np.isnan(result[0, 0, 1])
        for t in (1, 2):
            assert_allclose(result[t, 0, 0], 0.0, atol=1e-10)
            assert_allclose(result[t, 0, 1], -2.0, rtol=1e-10)

    def test_shifted_reject_returns_shifted_vector(self) -> None:
        """ShiftedVector.reject should return ShiftedVector."""
        coords = Point("p", 3)
        current = coords.select([0])
        shifted = current.shift([-1], cross=False)
        target = shifted.to(current, cross=False)
        onto = coords.select([0]).to(coords.select([1]), cross=False)

        rej = target.reject(onto, cross=False)
        assert isinstance(rej, ShiftedVector)


class TestStaticVectorProjectComponentsReject:
    """Test project_components and reject on StaticVector."""

    def test_static_project_components_returns_static_vector(self) -> None:
        """StaticVector.project_components(StaticVector) should return StaticVector."""
        sc = StaticPoint("ref", 3)
        target = sc.select([0]).to(sc.select([1]), cross=False)
        onto = sc.select([0]).to(sc.select([2]), cross=False)

        pc = target.project_components(onto, cross=False)
        assert isinstance(pc, StaticVector)

    def test_static_reject_returns_static_vector(self) -> None:
        """StaticVector.reject(StaticVector) should return StaticVector."""
        sc = StaticPoint("ref", 3)
        target = sc.select([0]).to(sc.select([1]), cross=False)
        onto = sc.select([0]).to(sc.select([2]), cross=False)

        rej = target.reject(onto, cross=False)
        assert isinstance(rej, StaticVector)

    def test_static_project_components_execution(self) -> None:
        """StaticVector.project_components should compute correctly."""
        sc = StaticPoint("ref", 3)
        target = sc.select([0]).to(sc.select([1]), cross=False)
        onto = sc.select([0]).to(sc.select([2]), cross=False)

        pc = target.project_components(onto, cross=False)
        kernel = pc.compile()

        # (3,4) against (1,0) -> proj=3, rej=4 (signed cross product)
        data = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
        inputs = InputData().add_static("ref", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 2)
        assert_allclose(result[0, 0], 3.0, rtol=1e-10)
        assert_allclose(result[0, 1], 4.0, rtol=1e-10)

    def test_static_reject_execution(self) -> None:
        """StaticVector.reject should compute correctly."""
        sc = StaticPoint("ref", 3)
        target = sc.select([0]).to(sc.select([1]), cross=False)
        onto = sc.select([0]).to(sc.select([2]), cross=False)

        rej = target.reject(onto, cross=False)
        kernel = rej.compile()

        # reject of (3,4) from (1,0) -> (0,4)
        data = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
        inputs = InputData().add_static("ref", data)
        result = kernel.compute(inputs)

        assert result.shape == (1, 2)
        assert_allclose(result[0, 0], 0.0, atol=1e-10)
        assert_allclose(result[0, 1], 4.0, rtol=1e-10)

    def test_static_mixed_with_temporal_returns_vector(self) -> None:
        """StaticVector.project_components(Vector) should return Vector."""
        sc = StaticPoint("ref", 3)
        tc = Point("p", 3)
        target = sc.select([0]).to(sc.select([1]), cross=False)
        onto = tc.select([0]).to(tc.select([2]), cross=False)

        pc = target.project_components(onto, cross=False)
        assert isinstance(pc, Vector)
