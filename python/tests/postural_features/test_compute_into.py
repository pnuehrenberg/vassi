"""Tests for compute_into / aggregate_into (out= parameter)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vassi.postural_features import InputData
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.kernel import Kernel
from vassi.postural_features.window import WindowAggregator, WindowedKernel


def make_inputs(t_len: int = 50, n_points: int = 4) -> InputData:
    rng = np.random.default_rng(42)
    data = rng.standard_normal((t_len, n_points, 2))
    return InputData().add("pose", data)


# ============================================================================
# Kernel.compute(out=)
# ============================================================================


@pytest.fixture()
def kernel_inputs() -> tuple[Kernel, InputData]:
    inputs = make_inputs()
    p = Point("pose", 4)
    d = distance(p.select([0, 1]), p.select([2, 3]), cross=False)
    kernel = d.compile()
    return kernel, inputs


class TestKernelComputeInto:
    def test_matches_compute_dense(
        self, kernel_inputs: tuple[Kernel, InputData]
    ) -> None:
        kernel, inputs = kernel_inputs
        expected = kernel.compute(inputs)
        buf = np.empty_like(expected)
        result = kernel.compute(inputs, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_matches_compute_sparse(
        self, kernel_inputs: tuple[Kernel, InputData]
    ) -> None:
        kernel, inputs = kernel_inputs
        at = np.array([0, 10, 49], dtype=np.intp)
        expected = kernel.compute(inputs, at=at)
        buf = np.empty_like(expected)
        result = kernel.compute(inputs, at=at, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_wrong_shape_raises(self, kernel_inputs: tuple[Kernel, InputData]) -> None:
        kernel, inputs = kernel_inputs
        buf = np.empty((50, 999, 1))
        with pytest.raises(ValueError, match="shape"):
            _ = kernel.compute(inputs, out=buf)

    def test_wrong_dtype_raises(self, kernel_inputs: tuple[Kernel, InputData]) -> None:
        kernel, inputs = kernel_inputs
        expected = kernel.compute(inputs)
        buf = np.empty(expected.shape, dtype=np.float32)
        with pytest.raises(
            TypeError,
            match=(
                r"^out must be a 3-D array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = kernel.compute(inputs, out=buf)  # pyright: ignore[reportArgumentType]

    def test_fortran_order_raises(
        self, kernel_inputs: tuple[Kernel, InputData]
    ) -> None:
        kernel, inputs = kernel_inputs
        expected = kernel.compute(inputs)
        buf = np.asfortranarray(np.empty(expected.shape))
        with pytest.raises(ValueError, match="contiguous"):
            _ = kernel.compute(inputs, out=buf)

    def test_transposed_raises(self, kernel_inputs: tuple[Kernel, InputData]) -> None:
        kernel, inputs = kernel_inputs
        expected = kernel.compute(inputs)
        buf = np.empty(expected.shape[::-1]).T  # non-contiguous view
        with pytest.raises(ValueError, match="contiguous"):
            _ = kernel.compute(inputs, out=buf)

    def test_identity_check(self, kernel_inputs: tuple[Kernel, InputData]) -> None:
        kernel, inputs = kernel_inputs
        expected = kernel.compute(inputs)
        buf = np.empty_like(expected)
        result = kernel.compute(inputs, out=buf)
        assert result is buf

    def test_row_slice_pattern(self, kernel_inputs: tuple[Kernel, InputData]) -> None:
        kernel, inputs = kernel_inputs
        expected = kernel.compute(inputs)
        t = expected.shape[0]
        # Allocate double the timesteps and write into slices
        out = np.empty((2 * t, *expected.shape[1:]))
        _ = kernel.compute(inputs, out=out[:t])
        _ = kernel.compute(inputs, out=out[t:])
        assert_allclose(out[:t], expected)
        assert_allclose(out[t:], expected)


# ============================================================================
# WindowAggregator.aggregate(out=)
# ============================================================================


@pytest.fixture()
def wa_and_data() -> tuple[
    WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
]:
    rng = np.random.default_rng(42)
    data = rng.standard_normal((30, 3, 2))
    wa = WindowAggregator(5, ["min", "max", "mean"])
    return wa, data


class TestWindowAggregateInto:
    def test_matches_aggregate_c(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        expected = wa.aggregate(data, order="C")
        buf = np.empty_like(expected)
        result = wa.aggregate(data, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_matches_aggregate_f_order_out(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        expected = wa.aggregate(data, order="F")
        buf = np.asfortranarray(np.empty(expected.shape))
        result = wa.aggregate(data, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_wrong_shape_raises(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        buf = np.empty((30, 999, 2))
        with pytest.raises(ValueError, match="shape"):
            _ = wa.aggregate(data, out=buf)

    def test_wrong_dtype_raises(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        buf = np.empty(wa.aggregate(data, order="C").shape, dtype=np.float32)
        with pytest.raises(
            TypeError,
            match=(
                r"^out must be a 3-D array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = wa.aggregate(data, out=buf)  # pyright: ignore[reportArgumentType]

    def test_identity_check(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        expected = wa.aggregate(data, order="C")
        buf = np.empty_like(expected)
        result = wa.aggregate(data, out=buf)
        assert result is buf

    def test_order_out_mutual_exclusivity(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        expected = wa.aggregate(data, order="C")
        buf = np.empty_like(expected)
        with pytest.raises(ValueError, match="order='C' cannot be combined with out"):
            _ = wa.aggregate(data, order="C", out=buf)  # pyright: ignore[reportCallIssue]

    def test_sparse_with_out(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        at = np.array([0, 10, 29], dtype=np.intp)
        expected = wa.aggregate(data, at=at, order="C")
        buf = np.empty_like(expected)
        result = wa.aggregate(data, at=at, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_row_slice_pattern(
        self,
        wa_and_data: tuple[
            WindowAggregator, np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
        ],
    ) -> None:
        wa, data = wa_and_data
        expected = wa.aggregate(data, order="C")
        t = expected.shape[0]
        out = np.empty((2 * t, *expected.shape[1:]))
        _ = wa.aggregate(data, out=out[:t])
        _ = wa.aggregate(data, out=out[t:])
        assert_allclose(out[:t], expected)
        assert_allclose(out[t:], expected)


# ============================================================================
# WindowAggregator.aggregate_2d(out=)
# ============================================================================


class TestWindowAggregate2dInto:
    def test_matches_aggregate_2d(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.standard_normal((20, 4))
        wa = WindowAggregator(3, ["min", "mean"])
        expected = wa.aggregate_2d(data, order="C")
        buf = np.empty_like(expected)
        result = wa.aggregate_2d(data, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_order_out_mutual_exclusivity(self) -> None:
        data = np.random.default_rng(42).standard_normal((20, 4))
        wa = WindowAggregator(3, ["min"])
        _ = wa.aggregate_2d(data, order="C")
        buf = np.empty_like(_)
        with pytest.raises(ValueError, match="order='C' cannot be combined with out"):
            _ = wa.aggregate_2d(data, order="C", out=buf)  # pyright: ignore[reportCallIssue]

    def test_wrong_dtype_raises(self) -> None:
        data = np.random.default_rng(42).standard_normal((20, 4))
        wa = WindowAggregator(3, ["min"])
        buf = np.empty(wa.aggregate_2d(data, order="C").shape, dtype=np.float32)
        with pytest.raises(
            TypeError,
            match=(
                r"^out must be a 2-D array of dtype float64, "
                r"got a 2-D array of dtype float32$"
            ),
        ):
            _ = wa.aggregate_2d(data, out=buf)  # pyright: ignore[reportArgumentType]


# ============================================================================
# WindowAggregator.aggregate_1d(out=)
# ============================================================================


class TestWindowAggregate1dInto:
    def test_matches_aggregate_1d(self) -> None:
        data = np.arange(20, dtype=np.float64)
        wa = WindowAggregator(3, ["min", "max"])
        expected = wa.aggregate_1d(data, order="C")
        buf = np.empty_like(expected)
        result = wa.aggregate_1d(data, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_order_out_mutual_exclusivity(self) -> None:
        data = np.arange(20, dtype=np.float64)
        wa = WindowAggregator(3, ["min"])
        _ = wa.aggregate_1d(data, order="C")
        buf = np.empty_like(_)
        with pytest.raises(ValueError, match="order='C' cannot be combined with out"):
            _ = wa.aggregate_1d(data, order="C", out=buf)  # pyright: ignore[reportCallIssue]

    def test_wrong_dtype_raises(self) -> None:
        data = np.arange(20, dtype=np.float64)
        wa = WindowAggregator(3, ["min"])
        buf = np.empty(wa.aggregate_1d(data, order="C").shape, dtype=np.float32)
        with pytest.raises(
            TypeError,
            match=(
                r"^out must be a 2-D array of dtype float64, "
                r"got a 2-D array of dtype float32$"
            ),
        ):
            _ = wa.aggregate_1d(data, out=buf)  # pyright: ignore[reportArgumentType]


# ============================================================================
# WindowedKernel.compute(out=)
# ============================================================================


@pytest.fixture()
def wk_and_inputs() -> tuple[WindowedKernel, InputData]:
    inputs = make_inputs()
    p = Point("pose", 4)
    d = distance(p.select([0]), p.select([1]), cross=False)
    kernel = d.compile()
    wa = WindowAggregator(5, ["min", "max"])
    wk = WindowedKernel(kernel, wa)
    return wk, inputs


class TestWindowedKernelComputeInto:
    def test_matches_compute_dense(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        expected = wk.compute(inputs, order="C")
        buf = np.empty_like(expected)
        result = wk.compute(inputs, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_matches_compute_sparse(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        at = np.array([0, 10, 49], dtype=np.intp)
        expected = wk.compute(inputs, at=at, order="C")
        buf = np.empty_like(expected)
        result = wk.compute(inputs, at=at, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_f_order_out(self, wk_and_inputs: tuple[WindowedKernel, InputData]) -> None:
        wk, inputs = wk_and_inputs
        expected = wk.compute(inputs, order="F")
        buf = np.asfortranarray(np.empty(expected.shape))
        result = wk.compute(inputs, out=buf)
        assert result is buf
        assert_allclose(result, expected)

    def test_wrong_shape_raises(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        buf = np.empty((50, 999, 1))
        with pytest.raises(ValueError, match="shape"):
            _ = wk.compute(inputs, out=buf)

    def test_order_out_mutual_exclusivity(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        expected = wk.compute(inputs, order="C")
        buf = np.empty_like(expected)
        with pytest.raises(ValueError, match="order='C' cannot be combined with out"):
            _ = wk.compute(inputs, order="C", out=buf)  # pyright: ignore[reportCallIssue]

    def test_identity_check(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        expected = wk.compute(inputs, order="C")
        buf = np.empty_like(expected)
        result = wk.compute(inputs, out=buf)
        assert result is buf

    def test_wrong_dtype_raises(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        expected = wk.compute(inputs, order="C")
        buf = np.empty(expected.shape, dtype=np.float32)
        with pytest.raises(
            TypeError,
            match=(
                r"^out must be a 3-D array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = wk.compute(inputs, out=buf)  # pyright: ignore[reportArgumentType]


# ============================================================================
# Requests that are refused
# ============================================================================


class TestReadOnlyOut:
    """A read-only ``out`` is refused by every method that takes one."""

    def test_kernel(self, kernel_inputs: tuple[Kernel, InputData]) -> None:
        kernel, inputs = kernel_inputs
        buf = kernel.compute(inputs)
        buf.flags.writeable = False
        with pytest.raises(ValueError, match="out is read-only"):
            _ = kernel.compute(inputs, out=buf)

    def test_windowed_kernel(
        self, wk_and_inputs: tuple[WindowedKernel, InputData]
    ) -> None:
        wk, inputs = wk_and_inputs
        buf = wk.compute(inputs, order="C")
        buf.flags.writeable = False
        with pytest.raises(ValueError, match="out is read-only"):
            _ = wk.compute(inputs, out=buf)

    def test_aggregator(self) -> None:
        aggregator = WindowAggregator(5, ["mean"])
        data = np.zeros((20, 3, 2))
        out_3d, out_2d, out_1d = (
            np.zeros((20, 3, 2)),
            np.zeros((20, 3)),
            np.zeros((20, 1)),
        )
        for out in (out_3d, out_2d, out_1d):
            out.flags.writeable = False
        with pytest.raises(ValueError, match="out is read-only"):
            _ = aggregator.aggregate(data, out=out_3d)
        with pytest.raises(ValueError, match="out is read-only"):
            _ = aggregator.aggregate_2d(data[:, :, 0], out=out_2d)
        with pytest.raises(ValueError, match="out is read-only"):
            _ = aggregator.aggregate_1d(data[:, 0, 0], out=out_1d)

    def test_out_that_is_also_the_data(self) -> None:
        data = np.zeros((20, 3, 2))
        with pytest.raises(ValueError, match="out"):
            _ = WindowAggregator(5, ["mean"]).aggregate(data, out=data)


class TestWindowedKernelSparseRequest:
    @pytest.mark.parametrize("rows", [1, 5])
    def test_wrong_number_of_rows_raises(
        self, wk_and_inputs: tuple[WindowedKernel, InputData], rows: int
    ) -> None:
        wk, inputs = wk_and_inputs
        buf = np.full((8, wk.num_features, wk.dimensionality), -7.0)
        with pytest.raises(ValueError, match="shape"):
            _ = wk.compute(inputs, at=np.array([1, 2, 3]), out=buf[:rows])
        assert np.all(buf == -7.0)

    @pytest.mark.parametrize("index", [50, 1000])
    def test_index_outside_the_data_raises(
        self, wk_and_inputs: tuple[WindowedKernel, InputData], index: int
    ) -> None:
        wk, inputs = wk_and_inputs
        with pytest.raises(ValueError, match=str(index)):
            _ = wk.compute(inputs, at=np.array([3, index]))
