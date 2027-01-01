"""Tests for gradient() function."""

from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from vassi.postural_features import InputData
from vassi.postural_features.common import (
    angular_velocity,
    distance,
    gradient,
    segment,
    velocity,
)
from vassi.postural_features.expressions.temporal import Point


class TestGradientDisplacement:
    """Test gradient() with metric='displacement'."""

    def test_basic_shape(self):
        p = Point("pose", 2)
        g = gradient(p, "displacement", windows=[-3], fill="edge")
        kernel = g.compile()
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape == (20, 2, 2)  # T=20, K=2, D=2 (vector)

    def test_matches_velocity(self):
        """gradient(displacement, derivative) should equal velocity."""
        p = Point("pose", 2)
        v = velocity(p, windows=[-3], fill="edge", cross=False)
        g = gradient(p, "displacement", windows=[-3], fill="edge", mode="derivative")
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        v_result = v.compile().compute(inputs)
        g_result = g.compile().compute(inputs)
        assert_allclose(v_result, g_result, atol=1e-10)

    def test_naming(self):
        p = Point("pose", 2)
        g = gradient(p, "displacement", windows=[-3], fill="edge")
        kernel = g.compile()
        for name in kernel.names():
            assert name.startswith("gradient(")


class TestGradientAngle:
    """Test gradient() with metric='angle'."""

    def test_basic_shape(self):
        p = Point("pose", 2)
        direction = p.select([0]).to(p.select([1]), cross=False)
        g = gradient(direction, "angle", windows=[-3], fill="edge")
        kernel = g.compile()
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape[2] == 1  # scalar output

    def test_matches_angular_velocity(self):
        """gradient(angle, derivative) should equal angular_velocity."""
        p = Point("pose", 2)
        direction = p.select([0]).to(p.select([1]), cross=False)
        av = angular_velocity(direction, windows=[-3], fill="edge", cross=False)
        g = gradient(direction, "angle", windows=[-3], fill="edge", mode="derivative")
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        av_result = av.compile().compute(inputs)
        g_result = g.compile().compute(inputs)
        assert_allclose(av_result, g_result, atol=1e-10)

    def test_a_segment_stands_for_its_direction(self):
        p = Point("pose", 2)
        body = segment(p.select([0]), p.select([1]), cross=False)
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        of_segment = gradient(body, "angle", windows=[-3], fill="edge")
        of_direction = gradient(body.direction(), "angle", windows=[-3], fill="edge")
        assert_allclose(
            of_segment.compile().compute(inputs),
            of_direction.compile().compute(inputs),
        )


class TestGradientDiff:
    """Test gradient() with metric='diff' (scalar and vector)."""

    def test_diff_scalar(self):
        p = Point("pose", 2)
        dist = p.select([0]).to(p.select([1]), cross=False).magnitude()
        g = gradient(dist, "diff", windows=[-3], fill="edge")
        kernel = g.compile()
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape[2] == 1  # scalar output

    def test_diff_vector(self):
        p = Point("pose", 2)
        vec = p.select([0]).to(p.select([1]), cross=False)
        g = gradient(vec, "diff", windows=[-3], fill="edge")
        kernel = g.compile()
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape[2] == 2  # vector output


class TestGradientModes:
    """Test mode and order parameters."""

    def test_change_mode(self):
        p = Point("pose", 2)
        g = gradient(p, "displacement", windows=[-3], fill="edge", mode="change")
        kernel = g.compile()
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape == (20, 2, 2)

    def test_order_2(self):
        p = Point("pose", 2)
        g = gradient(p, "displacement", windows=[-3], fill="edge", order=2)
        kernel = g.compile()
        data = np.random.default_rng(42).standard_normal((20, 2, 2))
        inputs = InputData().add("pose", data)
        result = kernel.compute(inputs)
        assert result.shape == (20, 2, 2)  # still vector output

    def test_order_2_naming(self):
        """Order 2 should produce nested gradient names."""
        p = Point("pose", 2)
        g = gradient(p, "displacement", windows=[-3], fill="edge", order=2)
        kernel = g.compile()
        for name in kernel.names():
            assert "gradient" in name


class TestGradientFill:
    """Test the rows near the start and the end of the series."""

    @pytest.mark.parametrize("metric", ["diff", "wrapped_diff"])
    def test_the_first_and_last_row_get_the_fill(
        self, metric: Literal["diff", "wrapped_diff"]
    ) -> None:
        p = Point("pose", 2)
        dist = distance(p.select([0]), p.select([1]), cross=False)
        inputs = InputData().add(
            "pose", np.random.default_rng(42).standard_normal((20, 2, 2))
        )

        def compute(fill: Literal["edge"] | float) -> np.ndarray:
            changes = gradient(dist, metric, windows=[-3], fill=fill)
            return changes.compile().compute(inputs)[:, 0, 0]

        inner = compute("edge")[1:-1]
        assert_array_equal(compute("edge"), [inner[0], *inner, inner[-1]])
        assert_array_equal(compute(7.0), [7.0, *inner, 7.0])


class TestGradientErrors:
    """Test error cases."""

    def test_invalid_metric(self):
        p = Point("pose", 2)
        with pytest.raises(ValueError, match="[Ii]nvalid metric"):
            gradient(p, "invalid", windows=[-3], fill="edge")  # pyright: ignore[reportCallIssue,reportArgumentType]

    def test_type_metric_mismatch_point_angle(self):
        p = Point("pose", 2)
        with pytest.raises(TypeError):
            gradient(p, "angle", windows=[-3], fill="edge")  # pyright: ignore[reportCallIssue,reportArgumentType]

    def test_type_metric_mismatch_point_diff(self):
        p = Point("pose", 2)
        with pytest.raises(TypeError):
            gradient(p, "diff", windows=[-3], fill="edge")  # pyright: ignore[reportCallIssue,reportArgumentType]
