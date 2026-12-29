"""Tests for WindowAggregator Python bindings."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from vassi.postural_features.kernel import BaseKernel, Kernel
from vassi.postural_features.window import WindowAggregator, WindowedKernel


class TestWindowConstruction:
    def test_basic_construction(self):
        wa = WindowAggregator(5, ["min", "max", "mean"])
        assert wa.window_size == 5
        assert wa.num_output_features(3) == 9

    def test_with_slices(self):
        wa = WindowAggregator(5, ["min", "max"], slices=[(0.0, 0.5), (0.5, 1.0)])
        assert wa.num_output_features(2) == 8

    def test_with_quantile(self):
        wa = WindowAggregator(5, ["min", ("quantile", 0.25), "max"])
        assert wa.num_output_features(1) == 3

    def test_median(self):
        wa = WindowAggregator(5, ["median"])
        assert wa.num_output_features(1) == 1


class TestWindowValidation:
    def test_even_window_rejected(self):
        with pytest.raises(ValueError, match="odd"):
            _ = WindowAggregator(10, ["min"])

    def test_empty_aggregations_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            _ = WindowAggregator(5, [])

    def test_invalid_quantile(self):
        with pytest.raises(ValueError, match="quantile"):
            _ = WindowAggregator(5, [("quantile", 1.5)])

    def test_invalid_slice_bounds(self):
        with pytest.raises(ValueError, match="slice"):
            _ = WindowAggregator(5, ["min"], slices=[(0.5, 0.3)])

    @pytest.mark.parametrize("passthrough", [False, True])
    def test_empty_slices_rejected(self, passthrough: bool):
        with pytest.raises(ValueError, match="slice list must not be empty"):
            _ = WindowAggregator(5, ["min"], slices=[], passthrough=passthrough)

    def test_invalid_aggregation_string(self):
        with pytest.raises(ValueError, match="Unknown"):
            _ = WindowAggregator(5, ["invalid"])


class TestWindowAggregate:
    def test_shape(self):
        wa = WindowAggregator(5, ["min", "max", "mean"])
        data = np.zeros((20, 4, 1))
        result = wa.aggregate(data)
        assert result.shape == (20, 12, 1)

    def test_correctness(self):
        data = np.arange(1, 6, dtype=np.float64).reshape(5, 1, 1)
        wa = WindowAggregator(3, ["min", "max", "mean"])
        result = wa.aggregate(data)

        # t=2: window [1,2,3] → values [2,3,4]
        assert_allclose(result[2, 0, 0], 2.0)  # min
        assert_allclose(result[2, 1, 0], 4.0)  # max
        assert_allclose(result[2, 2, 0], 3.0)  # mean

    def test_nan_handling(self):
        data = np.array([[[np.nan], [2.0], [3.0], [np.nan], [5.0]]])
        data = data.reshape(5, 1, 1)
        wa = WindowAggregator(3, ["min", "max", "mean"])
        result = wa.aggregate(data)

        # t=1: window [NaN, 2, 3]
        assert_allclose(result[1, 0, 0], 2.0)
        assert_allclose(result[1, 1, 0], 3.0)
        assert_allclose(result[1, 2, 0], 2.5)

    def test_mixed_aggregations(self):
        data = np.arange(1, 8, dtype=np.float64).reshape(7, 1, 1)
        wa = WindowAggregator(5, ["min", ("quantile", 0.5), "max", "mean"])
        result = wa.aggregate(data)

        # t=3: window [2,3,4,5,6]
        assert_allclose(result[3, 0, 0], 2.0)  # min
        assert_allclose(result[3, 1, 0], 4.0)  # median
        assert_allclose(result[3, 2, 0], 6.0)  # max
        assert_allclose(result[3, 3, 0], 4.0)  # mean

    def test_d2_vector_output(self):
        data = np.zeros((5, 1, 2))
        for t in range(5):
            data[t, 0, 0] = t
            data[t, 0, 1] = 10.0 - t
        wa = WindowAggregator(3, ["min", "max"])
        result = wa.aggregate(data)
        assert result.shape == (5, 2, 2)

    def test_sparse_at(self):
        data = np.zeros((20, 3, 1))
        for t in range(20):
            for k in range(3):
                data[t, k, 0] = t * 3 + k

        wa = WindowAggregator(5, ["min", "max", "mean"])
        dense = wa.aggregate(data)

        at = np.array([0, 5, 10, 15, 19], dtype=np.intp)
        sparse = wa.aggregate(data, at=at)

        assert sparse.shape == (5, 9, 1)
        for i, t in enumerate(at):
            assert_allclose(sparse[i], dense[t], atol=1e-12)

    def test_at_out_of_bounds(self):
        data = np.zeros((10, 2, 1))
        wa = WindowAggregator(3, ["min"])
        with pytest.raises(ValueError, match="out of range for an input with"):
            _ = wa.aggregate(data, at=np.array([5, 10], dtype=np.intp))

    def test_at_empty(self):
        data = np.zeros((10, 3, 2))
        wa = WindowAggregator(5, ["min", "max"], slices=[(0.0, 0.5), (0.5, 1.0)])
        result = wa.aggregate(data, at=np.array([], dtype=np.intp))
        assert result.shape == (0, 12, 2)


class TestWindowPassthrough:
    """passthrough=True prepends each feature's value at the output timestamp."""

    def test_default_is_off(self):
        wa = WindowAggregator(5, ["min", "max"])
        assert wa.num_output_features(3) == 6
        assert wa.aggregate(np.zeros((20, 3, 1))).shape == (20, 6, 1)

    def test_output_feature_count(self):
        wa = WindowAggregator(5, ["min", "max"], slices=[(0.0, 0.5), (0.5, 1.0)])
        raw_first = WindowAggregator(
            5, ["min", "max"], slices=[(0.0, 0.5), (0.5, 1.0)], passthrough=True
        )
        assert wa.num_output_features(3) == 12
        assert raw_first.num_output_features(3) == 15
        assert raw_first.aggregate(np.zeros((20, 3, 2))).shape == (20, 15, 2)

    def test_raw_channel_is_the_input_value(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((30, 3, 2))
        raw_first = WindowAggregator(5, ["min", "max", "mean"], passthrough=True)
        result = raw_first.aggregate(data)

        # Column 0 of each feature's four-channel group. The raw channel is
        # the input value at every timestamp, timestamps 0, 1, 28 and 29
        # included, where the five-timestamp window is clipped.
        for feature in range(3):
            assert_array_equal(result[:, feature * 4, :], data[:, feature, :])

    def test_aggregation_channels_are_unchanged(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((30, 3, 2))
        aggregations: list[str | tuple[str, float]] = ["min", "max", "mean"]
        slices = [(0.0, 0.5), (0.5, 1.0)]
        plain = WindowAggregator(7, aggregations, slices=slices)
        raw_first = WindowAggregator(7, aggregations, slices=slices, passthrough=True)

        plain_result = plain.aggregate(data)
        raw_result = raw_first.aggregate(data)

        num_agg_slices = len(aggregations) * len(slices)
        for feature in range(3):
            raw_start = feature * (num_agg_slices + 1) + 1
            plain_start = feature * num_agg_slices
            assert_array_equal(
                raw_result[:, raw_start : raw_start + num_agg_slices, :],
                plain_result[:, plain_start : plain_start + num_agg_slices, :],
            )

    def test_raw_channel_at_sparse_timestamps(self):
        data = np.arange(60, dtype=np.float64).reshape(20, 3, 1)
        raw_first = WindowAggregator(5, ["mean"], passthrough=True)
        at = np.array([0, 4, 5, 12, 19], dtype=np.intp)

        result = raw_first.aggregate(data, at=at)

        assert result.shape == (5, 6, 1)
        for feature in range(3):
            assert_array_equal(result[:, feature * 2, 0], data[at, feature, 0])

    def test_aggregate_2d_and_1d(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((30, 3))
        raw_first = WindowAggregator(5, ["min", "max"], passthrough=True)

        result_2d = raw_first.aggregate_2d(data)
        assert result_2d.shape == (30, 9)
        for feature in range(3):
            assert_array_equal(result_2d[:, feature * 3], data[:, feature])

        result_1d = raw_first.aggregate_1d(data[:, 0].copy())
        assert result_1d.shape == (30, 3)
        assert_array_equal(result_1d[:, 0], data[:, 0])

    def test_repr_tells_close_quantiles_apart(self):
        aggregator = WindowAggregator(
            5, ["mean", ("quantile", 0.25), ("quantile", 0.251)]
        )
        assert 'aggregations=["mean", "q0.250", "q0.251"]' in repr(aggregator)

    def test_repr_reports_passthrough(self):
        assert "passthrough=False" in repr(WindowAggregator(5, ["mean"]))
        assert "passthrough=True" in repr(
            WindowAggregator(5, ["mean"], passthrough=True)
        )


class TestWindowAggregate2d:
    def test_shape_and_values(self):
        data_2d = np.zeros((10, 3))
        for t in range(10):
            for k in range(3):
                data_2d[t, k] = t * 3 + k

        wa = WindowAggregator(3, ["min", "max", "mean"])
        result = wa.aggregate_2d(data_2d)
        assert result.shape == (10, 9)

        # Verify equivalence with 3D
        data_3d = data_2d[:, :, np.newaxis]
        result_3d = wa.aggregate(data_3d)
        assert_allclose(result, result_3d[:, :, 0], atol=1e-12)


class TestWindowAggregate1d:
    def test_shape_and_values(self):
        data_1d = np.arange(20, dtype=np.float64)

        wa = WindowAggregator(5, ["min", "max"])
        result = wa.aggregate_1d(data_1d)
        assert result.shape == (20, 2)

        # Verify equivalence with 3D
        data_3d = data_1d[:, np.newaxis, np.newaxis]
        result_3d = wa.aggregate(data_3d)
        assert_allclose(result, result_3d[:, :, 0], atol=1e-12)


class TestWindowCompute:
    def test_dense_compute(self):
        from vassi.postural_features import InputData
        from vassi.postural_features.expressions.temporal import Point

        data = np.random.rand(30, 5, 2)
        inputs = InputData().add("pose", data)

        coords = Point("pose", 5)
        dist = coords.select([0]).to(coords.select([1]), cross=False).magnitude()
        kernel = dist.compile()

        wa = WindowAggregator(7, ["min", "max"])
        result = WindowedKernel(kernel, wa).compute(inputs)
        assert result.shape == (30, 2, 1)

        # Min <= Max for all timesteps
        assert np.all(result[:, 0, 0] <= result[:, 1, 0])

    def test_sparse_compute(self):
        from vassi.postural_features import InputData
        from vassi.postural_features.expressions.temporal import Point

        data = np.random.rand(50, 5, 2)
        inputs = InputData().add("pose", data)

        coords = Point("pose", 5)
        speed = coords.select([0]).to(coords.select([1]), cross=False).magnitude()
        kernel = speed.compile()

        wa = WindowAggregator(5, ["min", "max", "mean"])

        # Dense
        dense = WindowedKernel(kernel, wa).compute(inputs)

        # Sparse
        at = np.array([0, 10, 25, 49], dtype=np.intp)
        sparse = WindowedKernel(kernel, wa).compute(inputs, at=at)

        assert sparse.shape == (4, 3, 1)

        # Sparse should match dense at the same indices
        for i, t in enumerate(at):
            assert_allclose(sparse[i], dense[t], atol=1e-12)

    def test_windowed_kernel_type(self):
        wa = WindowAggregator(5, ["min", "max"])

        from vassi.postural_features import InputData
        from vassi.postural_features.expressions.temporal import Point

        data = np.random.rand(10, 3, 2)
        inputs = InputData().add("pose", data)

        coords = Point("pose", 3)
        dist = coords.select([0]).to(coords.select([1]), cross=False).magnitude()
        kernel = dist.compile()

        wk = WindowedKernel(kernel, wa)
        assert isinstance(wk, WindowedKernel)
        result = wk.compute(inputs)
        assert result.shape[0] == 10


# ============================================================================
# Fixtures for API and naming tests
# ============================================================================


@pytest.fixture()
def kernel() -> Kernel:
    from vassi.postural_features.expressions.temporal import Point

    coords = Point("pose", 5)
    dist = coords.select([0, 1]).to(coords.select([2, 3]), cross=False).magnitude()
    return dist.compile()


@pytest.fixture()
def wa_no_slices() -> WindowAggregator:
    return WindowAggregator(7, ["min", "max", "mean"])


@pytest.fixture()
def wa_with_slices() -> WindowAggregator:
    return WindowAggregator(7, ["min", "max"], slices=[(0.0, 0.5), (0.5, 1.0)])


# ============================================================================
# WindowedKernel full API
# ============================================================================


class TestWindowedKernelAPI:
    """Test WindowedKernel implements full Kernel API."""

    def test_isinstance_base_kernel(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        assert isinstance(wk, BaseKernel)

    def test_num_features(self, kernel: Kernel, wa_no_slices: WindowAggregator) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        # K * A * S = kernel.num_features * 3 * 1
        assert wk.num_features == kernel.num_features * 3

    def test_dimensionality(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        assert wk.dimensionality == kernel.dimensionality

    def test_output_shape(self, kernel: Kernel, wa_no_slices: WindowAggregator) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        t_len = 100
        shape = wk.output_shape(t_len)
        assert shape == (t_len, wk.num_features, wk.dimensionality)

    def test_required_sources(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        assert wk.required_sources == kernel.required_sources

    def test_required_static_sources(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        assert wk.required_static_sources == kernel.required_static_sources

    def test_aggregator_roundtrip(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        assert wk.aggregator.window_size == wa_no_slices.window_size

    def test_kernel_accessor(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        k = wk.kernel
        assert isinstance(k, Kernel)
        assert k.num_features == kernel.num_features

    def test_repr(self, kernel: Kernel, wa_no_slices: WindowAggregator) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        r = repr(wk)
        assert "WindowedKernel" in r
        assert "num_features=" in r
        assert "dimensionality=" in r
        assert "window_size=7" in r
        assert "required_sources=" in r

    def test_num_features_with_slices(
        self, kernel: Kernel, wa_with_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_with_slices)
        # K * A * S = kernel.num_features * 2 * 2
        assert wk.num_features == kernel.num_features * 4


# ============================================================================
# WindowedKernel naming scheme
# ============================================================================


class TestWindowedKernelNames:
    """Test window aggregation naming scheme."""

    def test_names_no_slices(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        names = wk.names()
        # All should have window= but no slice coordinates
        for name in names:
            assert "[window=7]" in name
            assert ":" not in name.split("[window=")[1].split("]")[0]

    def test_names_with_slices(
        self, kernel: Kernel, wa_with_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_with_slices)
        names = wk.names()
        # All should have window= and slice coordinates
        for name in names:
            assert "[window=7," in name

    def test_names_quantile(self, kernel: Kernel) -> None:
        wa = WindowAggregator(5, ["median", ("quantile", 0.25)])
        wk = WindowedKernel(kernel, wa)
        names = wk.names()
        median_names = [n for n in names if n.startswith("median[")]
        q25_names = [n for n in names if n.startswith("q0.25[")]
        assert len(median_names) == kernel.num_features
        assert len(q25_names) == kernel.num_features

    def test_names_depth(self, kernel: Kernel, wa_no_slices: WindowAggregator) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        names_default = wk.names()
        names_expanded = wk.names(depth=None)
        # Expanded names should differ from default (alias) names
        assert len(names_default) == len(names_expanded)
        # At minimum, both should have the right count
        assert len(names_default) == wk.num_features

    def test_names_count_matches_num_features(
        self, kernel: Kernel, wa_no_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_no_slices)
        assert len(wk.names()) == wk.num_features

    def test_names_count_with_slices(
        self, kernel: Kernel, wa_with_slices: WindowAggregator
    ) -> None:
        wk = WindowedKernel(kernel, wa_with_slices)
        assert len(wk.names()) == wk.num_features

    def test_names_passthrough_keeps_inner_name_first(self, kernel: Kernel) -> None:
        plain_names = WindowedKernel(
            kernel, WindowAggregator(7, ["min", "max"])
        ).names()
        wk = WindowedKernel(
            kernel, WindowAggregator(7, ["min", "max"], passthrough=True)
        )
        names = wk.names()
        inner_names = kernel.names()

        assert len(names) == wk.num_features == kernel.num_features * 3
        for feature in range(kernel.num_features):
            assert names[feature * 3] == inner_names[feature]
            assert (
                names[feature * 3 + 1 : (feature + 1) * 3]
                == plain_names[feature * 2 : (feature + 1) * 2]
            )


# ============================================================================
# Non-contiguous input handling
# ============================================================================


class TestNonContiguousInput:
    """aggregate_1d on non-contiguous numpy column views must match aggregate_2d."""

    def test_aggregate_1d_numpy_column_view(self):
        rng = np.random.default_rng(42)
        data = rng.random((20, 3))  # C-order, shape (20, 3)

        agg = WindowAggregator(5, ["min", "max", "mean"])
        result_2d = agg.aggregate_2d(data)

        # Each column is a non-contiguous view (stride 3).
        for j in range(3):
            col = data[:, j]
            assert not col.flags["C_CONTIGUOUS"], (
                "column slice should be non-contiguous"
            )
            result_1d = agg.aggregate_1d(col)

            num_aggs = 3  # min, max, mean
            expected = result_2d[:, j * num_aggs : (j + 1) * num_aggs]
            assert_allclose(result_1d, expected, atol=1e-12)


# ============================================================================
# sliding_metric free function
# ============================================================================


class TestSlidingMetric:
    """sliding_metric: single-aggregation 1D → 1D convenience."""

    def test_returns_1d(self):
        from vassi.postural_features.window import sliding_metric

        data = np.arange(20, dtype=np.float64)
        result = sliding_metric(data, window_size=5, aggregation="mean")
        assert result.ndim == 1
        assert result.shape == (20,)

    def test_matches_aggregate_1d(self):
        from vassi.postural_features.window import sliding_metric

        data = np.arange(20, dtype=np.float64)
        result = sliding_metric(data, window_size=5, aggregation="mean")

        agg = WindowAggregator(5, ["mean"])
        expected = agg.aggregate_1d(data).ravel()
        assert_allclose(result, expected, atol=1e-12)

    def test_quantile(self):
        from vassi.postural_features.window import sliding_metric

        data = np.arange(20, dtype=np.float64)
        result = sliding_metric(data, window_size=5, aggregation=("quantile", 0.5))
        assert result.ndim == 1

        agg = WindowAggregator(5, [("quantile", 0.5)])
        expected = agg.aggregate_1d(data).ravel()
        assert_allclose(result, expected, atol=1e-12)

    def test_non_contiguous_input(self):
        from vassi.postural_features.window import sliding_metric

        data_2d = np.random.default_rng(42).random((20, 3))
        col = data_2d[:, 1]  # non-contiguous
        assert not col.flags["C_CONTIGUOUS"]

        result = sliding_metric(col, window_size=5, aggregation="mean")
        assert result.ndim == 1

        expected = sliding_metric(
            np.ascontiguousarray(col), window_size=5, aggregation="mean"
        )
        assert_allclose(result, expected, atol=1e-12)

    def test_rejects_2d_input(self):
        from vassi.postural_features.window import sliding_metric

        data = np.zeros((20, 3))
        with pytest.raises(
            TypeError,
            match=(
                r"^data must be a 1-D array of dtype float64, "
                r"got a 2-D array of dtype float64$"
            ),
        ):
            _ = sliding_metric(data, window_size=5, aggregation="mean")

    def test_sparse_at(self):
        from vassi.postural_features.window import sliding_metric

        data = np.arange(30, dtype=np.float64)
        at = np.array([0, 5, 10, 20, 29], dtype=np.intp)
        result = sliding_metric(data, window_size=5, aggregation="mean", at=at)
        assert result.ndim == 1
        assert result.shape == (5,)

        dense = sliding_metric(data, window_size=5, aggregation="mean")
        assert_allclose(result, dense[at], atol=1e-12)

    def test_functools_partial(self):
        """functools.partial with pre-bound window_size and aggregation."""
        from functools import partial

        from vassi.postural_features.window import sliding_metric

        smooth_mean = partial(sliding_metric, window_size=31, aggregation="mean")

        data = np.arange(50, dtype=np.float64)
        result = smooth_mean(data)
        assert result.ndim == 1
        assert result.shape == (50,)

        expected = sliding_metric(data, window_size=31, aggregation="mean")
        assert_allclose(result, expected, atol=1e-12)


class TestWindowDtypeErrors:
    """A rejected array names the parameter, the dtype wanted, and what arrived."""

    def test_aggregate_wrong_dtype(self):
        wa = WindowAggregator(5, ["mean"])
        with pytest.raises(
            TypeError,
            match=(
                r"^data must be a 3-D array of dtype float64, "
                r"got a 3-D array of dtype float32$"
            ),
        ):
            _ = wa.aggregate(np.zeros((30, 3, 2), dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_aggregate_2d_wrong_dtype(self):
        wa = WindowAggregator(3, ["mean"])
        with pytest.raises(
            TypeError,
            match=(
                r"^data must be a 2-D array of dtype float64, "
                r"got a 2-D array of dtype float32$"
            ),
        ):
            _ = wa.aggregate_2d(np.zeros((20, 4), dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_aggregate_1d_wrong_dtype(self):
        wa = WindowAggregator(3, ["mean"])
        with pytest.raises(
            TypeError,
            match=(
                r"^data must be a 1-D array of dtype float64, "
                r"got a 1-D array of dtype int64$"
            ),
        ):
            _ = wa.aggregate_1d(np.arange(20, dtype=np.int64))  # pyright: ignore[reportArgumentType]

    def test_aggregate_wrong_at_dtype(self):
        wa = WindowAggregator(5, ["mean"])
        with pytest.raises(
            TypeError,
            match=(
                r"^at must be a 1-D array of dtype int64 or uint64, "
                r"got a 1-D array of dtype float64$"
            ),
        ):
            _ = wa.aggregate(np.zeros((30, 3, 2)), at=np.array([0.0, 1.0]))

    def test_sliding_metric_wrong_dtype(self):
        from vassi.postural_features.window import sliding_metric

        with pytest.raises(
            TypeError,
            match=(
                r"^data must be a 1-D array of dtype float64, "
                r"got a 1-D array of dtype float32$"
            ),
        ):
            _ = sliding_metric(
                np.zeros(30, dtype=np.float32),  # pyright: ignore[reportArgumentType]
                window_size=5,
                aggregation="mean",
            )
