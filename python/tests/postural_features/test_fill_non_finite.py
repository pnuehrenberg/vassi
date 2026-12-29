"""Tests for the fill_non_finite() method on every expression type."""

import numpy as np
import pytest

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import (
    StaticPoint,
    StaticScalar,
    StaticVector,
)
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    ShiftedPoint,
    ShiftedScalar,
    ShiftedVector,
    Vector,
)


class TestFillNonFiniteExecution:
    """Values a compiled kernel returns after a fill."""

    def test_replaces_nan_and_both_infinities_per_component(self) -> None:
        """NaN, +inf and -inf are replaced one component at a time."""
        kernel = Point("p", 3).fill_non_finite(-1.0).compile()
        data = np.array(
            [[[1.0, 2.0], [np.nan, 3.0], [np.inf, -np.inf]]],
        )
        result = kernel.compute(InputData().add("p", data))

        assert result[0, 0, 0] == 1.0
        assert result[0, 0, 1] == 2.0
        # The finite component of a partly non-finite keypoint is left alone.
        assert result[0, 1, 0] == -1.0
        assert result[0, 1, 1] == 3.0
        assert result[0, 2, 0] == -1.0
        assert result[0, 2, 1] == -1.0

    def test_repairs_a_degenerate_projection(self) -> None:
        """Projecting onto a zero-length vector gives NaN, which the fill replaces."""
        coords = Point("p", 2)
        target = coords.select([0]).to(coords.select([1]), cross=False)  # (3, 4)
        onto = coords.select([0]).to(coords.select([0]), cross=False)  # (0, 0)
        kernel = target.project_scalar(onto, cross=False).fill_non_finite(0.0).compile()

        data = np.array([[[0.0, 0.0], [3.0, 4.0]]])
        result = kernel.compute(InputData().add("p", data))

        assert result[0, 0, 0] == 0.0


class TestFillNonFiniteTypes:
    """The receiver's concrete type and feature axis survive the call."""

    def test_preserves_cardinality_and_names(self) -> None:
        """The feature axis is untouched."""
        keypoints = Point("p", 2)
        filled = keypoints.fill_non_finite(0.0)

        assert filled.cardinality == keypoints.cardinality
        assert filled.names() == keypoints.names()

    def test_preserves_the_receiver_type(self) -> None:
        """Every expression type comes back as itself."""
        keypoints = Point("p", 2)
        reference = StaticPoint("r", 2)
        shifted = keypoints.shift([1], cross=False)
        receivers = [
            keypoints,
            keypoints.to(keypoints, cross=False),
            keypoints.flatten(),
            shifted,
            shifted.to(shifted, cross=False),
            shifted.flatten(),
            reference,
            reference.to(reference, cross=False),
            reference.flatten(),
        ]
        expected = [
            Point,
            Vector,
            Scalar,
            ShiftedPoint,
            ShiftedVector,
            ShiftedScalar,
            StaticPoint,
            StaticVector,
            StaticScalar,
        ]
        for receiver, expected_type in zip(receivers, expected, strict=True):
            assert type(receiver.fill_non_finite(0.0)) is expected_type


class TestFillNonFiniteValidation:
    """Construction rejects a fill value that is itself non-finite."""

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_a_non_finite_value(self, value: float) -> None:
        """A non-finite fill would leave the values it claims to repair."""
        with pytest.raises(ValueError, match="finite"):
            _ = Point("p", 1).fill_non_finite(value)
