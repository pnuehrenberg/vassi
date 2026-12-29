"""Arrays with unaligned elements, such as a field of a packed record array."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.typing import NDArray

from tests._columns import as_record_field
from vassi.postural_features import InputData
from vassi.postural_features.window import WindowAggregator, sliding_metric


@pytest.fixture
def aggregator() -> WindowAggregator:
    return WindowAggregator(5, ["mean", "max"])


@pytest.fixture
def values() -> NDArray[np.float64]:
    return np.random.default_rng(0).random((20, 3, 2))


def test_aggregate(aggregator: WindowAggregator, values: NDArray[np.float64]):
    expected = aggregator.aggregate(values)
    assert_array_equal(aggregator.aggregate(as_record_field(values)), expected)
    out = np.empty_like(expected)
    _ = aggregator.aggregate(as_record_field(values), out=out)
    assert_array_equal(out, expected)


def test_aggregate_2d(aggregator: WindowAggregator, values: NDArray[np.float64]):
    values = values[:, :, 0]
    expected = aggregator.aggregate_2d(values)
    assert_array_equal(aggregator.aggregate_2d(as_record_field(values)), expected)


def test_aggregate_1d(aggregator: WindowAggregator, values: NDArray[np.float64]):
    values = values[:, 0, 0]
    expected = aggregator.aggregate_1d(values)
    assert_array_equal(aggregator.aggregate_1d(as_record_field(values)), expected)


def test_sliding_metric(values: NDArray[np.float64]):
    values = values[:, 0, 0]
    assert_array_equal(
        sliding_metric(as_record_field(values), window_size=5, aggregation="mean"),
        sliding_metric(values, window_size=5, aggregation="mean"),
    )


def test_output_array_is_refused(
    aggregator: WindowAggregator, values: NDArray[np.float64]
):
    out = as_record_field(np.zeros_like(aggregator.aggregate(values)))
    with pytest.raises(ValueError, match=r"^out cannot be written in place: "):
        _ = aggregator.aggregate(values, out=out)
    assert not out.any()


def test_source_is_refused(values: NDArray[np.float64]):
    with pytest.raises(
        ValueError,
        match=r"^data for source 'p' cannot .*aligned.*\.copy\(\)\) instead$",
    ):
        _ = InputData().add("p", as_record_field(values))


def test_source_with_negative_strides_is_refused(values: NDArray[np.float64]):
    with pytest.raises(
        ValueError,
        match=r"^data for source 'p' cannot .*negative strides.*\.copy\(\)\) instead$",
    ):
        _ = InputData().add("p", values[::-1])
