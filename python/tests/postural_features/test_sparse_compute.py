"""Tests for sparse computation (at parameter)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vassi.postural_features import InputData
from vassi.postural_features.common import distance, speed
from vassi.postural_features.expressions.temporal import Point


def make_inputs(t_len: int = 100, n_points: int = 5) -> InputData:
    rng = np.random.default_rng(42)
    data = rng.standard_normal((t_len, n_points, 2))
    return InputData().add("pose", data)


class TestSparseCompute:
    """Tests for Kernel.compute(inputs, at=...)."""

    def test_basic(self):
        """Sparse result matches dense indexing."""
        inputs = make_inputs()
        p = Point("pose", 5)
        d = distance(p.select([0, 1]), p.select([2, 3]), cross=False)
        kernel = d.compile()

        dense = kernel.compute(inputs)
        indices = np.array([0, 5, 99], dtype=np.intp)
        sparse = kernel.compute(inputs, at=indices)

        assert sparse.shape == (3, 2, 1)
        assert_allclose(sparse, dense[indices])

    def test_none(self):
        """at=None is identical to current behavior."""
        inputs = make_inputs()
        p = Point("pose", 5)
        d = distance(p.select([0]), p.select([1]), cross=False)
        kernel = d.compile()

        result_default = kernel.compute(inputs)
        result_none = kernel.compute(inputs, at=None)
        assert_allclose(result_none, result_default)

    def test_empty(self):
        """Empty array gives zero-row output."""
        inputs = make_inputs()
        p = Point("pose", 5)
        d = distance(p.select([0]), p.select([1]), cross=False)
        kernel = d.compile()

        result = kernel.compute(inputs, at=np.array([], dtype=np.intp))
        assert result.shape == (0, 1, 1)

    def test_invalid_index(self):
        """Out-of-range index raises ValueError."""
        inputs = make_inputs(t_len=50)
        p = Point("pose", 5)
        d = distance(p.select([0]), p.select([1]), cross=False)
        kernel = d.compile()

        with pytest.raises(ValueError, match="out of range"):
            _ = kernel.compute(inputs, at=np.array([0, 50], dtype=np.intp))

    def test_negative_index(self):
        """Negative value raises ValueError."""
        inputs = make_inputs()
        p = Point("pose", 5)
        d = distance(p.select([0]), p.select([1]), cross=False)
        kernel = d.compile()

        with pytest.raises(ValueError, match="^at contains the negative index -1$"):
            _ = kernel.compute(inputs, at=np.array([0, -1], dtype=np.intp))

    def test_with_shift(self):
        """Shift operations are correct at sparse indices."""
        inputs = make_inputs()
        p = Point("pose", 5)
        s = speed(p.select([0, 1]), windows=[-3], fill="edge", cross=False)
        kernel = s.compile()

        dense = kernel.compute(inputs)
        indices = np.array([0, 1, 50, 99], dtype=np.intp)
        sparse = kernel.compute(inputs, at=indices)

        assert sparse.shape == (4, 2, 1)
        assert_allclose(sparse, dense[indices])
