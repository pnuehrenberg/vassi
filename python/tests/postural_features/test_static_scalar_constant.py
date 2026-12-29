"""Tests for StaticScalar.constant() with single and multi-value sequences."""

import numpy as np
import pytest

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticPoint, StaticScalar


class TestStaticScalarConstant:
    """StaticScalar.constant() constructor tests."""

    def test_single_value(self):
        """Single-element list creates cardinality-1 constant."""
        c = StaticScalar.constant([42.0])
        pts = StaticPoint("pts", 2)
        # Multiply broadcasts the cardinality-1 constant across cardinality-2
        result_expr = pts.flatten().multiply(c, cross=True)
        kernel = result_expr.compile()

        # StaticPoint("pts", 2) expects shape (N, 2), here 2 points
        data = InputData().add_static("pts", np.array([[1.0, 2.0], [3.0, 4.0]]))
        output = kernel.compute(data)
        # flatten gives [1, 2, 3, 4], each * 42
        expected = np.array([[42.0], [84.0], [126.0], [168.0]])
        np.testing.assert_allclose(output, expected)

    def test_single_value_cross_irrelevant(self):
        """Cardinality-1 constant broadcasts the same with either cross mode."""
        c = StaticScalar.constant([42.0])
        pts = StaticPoint("pts", 2)
        flat = pts.flatten()  # cardinality 4

        result_cross = flat.multiply(c, cross=True).compile()
        result_elem = flat.multiply(c, cross=False).compile()

        data = InputData().add_static("pts", np.array([[1.0, 2.0], [3.0, 4.0]]))
        out_cross = result_cross.compute(data)
        out_elem = result_elem.compute(data)
        np.testing.assert_allclose(out_cross, out_elem)

    def test_multi_value(self):
        """Multi-element list creates cardinality-N constant."""
        c = StaticScalar.constant([10.0, 20.0, 30.0])
        # Concatenate with a point-derived scalar so we have an input source
        pts = StaticPoint("pts", 1)
        expr = pts.flatten().concatenate(c)  # cardinality 2 + 3 = 5
        kernel = expr.compile()

        data = InputData().add_static("pts", np.array([[5.0, 6.0]]))
        output = kernel.compute(data)
        assert output.shape == (5, 1)
        np.testing.assert_allclose(output[:, 0], [5.0, 6.0, 10.0, 20.0, 30.0])

    def test_multi_value_in_arithmetic(self):
        """Multi-value constant used in element-wise arithmetic."""
        c = StaticScalar.constant([2.0, 3.0])
        pts = StaticPoint("pts", 2)
        magnitudes = pts.flatten()  # cardinality 4 (2 points * 2 dims)
        # Fails, because neither cardinality 2 nor cardinality 4 is 1
        with pytest.raises(ValueError, match="cannot be paired"):
            _ = magnitudes.multiply(c, cross=False)

    def test_empty_raises(self):
        """Empty list raises ValueError."""
        with pytest.raises(ValueError, match="at least one value"):
            _ = StaticScalar.constant([])

    def test_scalar_constant_removed(self):
        """Scalar does not have a constant() static method."""
        from vassi.postural_features.expressions.temporal import Scalar

        with pytest.raises((AttributeError, TypeError)):
            Scalar.constant([1.0])  # pyright: ignore[reportAttributeAccessIssue]
